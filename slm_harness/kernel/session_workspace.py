"""
Ephemeral Session-Scoped Workspace Manager (`SessionWorkspaceManager`).

Stores harness-built applications, temporary coding workspaces, and generated ZIP archives
strictly inside per-session temporary directories (`<tempdir>/slm_session_workspaces/<session_id>/`)
rather than accumulating files in permanent machine folders (`SLMAgents_Projects`).

Automatic cleanup triggers (zero disk leak guarantee):
  1. Explicit session end / delete / clear (`cleanup_session`, `cleanup_all`)
  2. Tab/window close via `sendBeacon` with refresh-safe grace window (`mark_session_ending`)
  3. Background idle TTL reaper (`SLM_SESSION_TTL_SECONDS`: 30m hosted / 60m local)
  4. Hard disk quota & max-session LRU eviction (`SLM_SESSION_MAX_DISK_MB`: 150MB hosted / 512MB local)
  5. Startup orphan sweep (cleans crashed-PID leftovers) + `atexit` clean shutdown
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


def _safe_session_dirname(session_id: str) -> str:
    raw = (session_id or "default").strip() or "default"
    clean = re.sub(r"[^A-Za-z0-9_.\-]", "_", raw)[:48].strip("._") or "sess"
    digest = hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{clean}_{digest}"


def _safe_slug(slug: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.\-]", "_", (slug or "app").strip()).strip("._")
    return clean[:64] or "app"


def _dir_size_bytes(path: str) -> int:
    total = 0
    if not path or not os.path.exists(path):
        return 0
    if os.path.isfile(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@dataclass
class _SessionWorkspaceRecord:
    session_id: str
    dir_name: str
    root_dir: str
    created_at: float = field(default_factory=time.time)
    last_touched_at: float = field(default_factory=time.time)
    ending_at: Optional[float] = None
    project_dirs: List[str] = field(default_factory=list)
    project_slugs: Set[str] = field(default_factory=set)
    artifact_dirs: Set[str] = field(default_factory=set)
    latest_project_dir: str = ""


class SessionWorkspaceManager:
    """Thread-safe lifecycle manager for ephemeral per-session code & artifact workspaces."""

    def __init__(
        self,
        root_dir: Optional[str] = None,
        ttl_seconds: Optional[float] = None,
        max_disk_mb: Optional[float] = None,
        max_sessions: Optional[int] = None,
        start_reaper: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        is_hosted = bool(os.environ.get("SPACE_ID"))

        base_root = root_dir or os.environ.get("SLM_SESSION_WORKSPACES_DIR") or os.path.join(
            tempfile.gettempdir(), "slm_session_workspaces"
        )
        os.makedirs(base_root, exist_ok=True)
        self.root_real = os.path.realpath(base_root)

        if ttl_seconds is not None:
            self.ttl_seconds = max(10.0, float(ttl_seconds))
        else:
            env_ttl = os.environ.get("SLM_SESSION_TTL_SECONDS", "").strip()
            self.ttl_seconds = float(env_ttl) if env_ttl else (1800.0 if is_hosted else 3600.0)

        if max_disk_mb is not None:
            self.max_disk_bytes = max(1, int(float(max_disk_mb) * 1024 * 1024))
        else:
            env_mb = os.environ.get("SLM_SESSION_MAX_DISK_MB", "").strip()
            mb_val = float(env_mb) if env_mb else (150.0 if is_hosted else 512.0)
            self.max_disk_bytes = max(1, int(mb_val * 1024 * 1024))

        if max_sessions is not None:
            self.max_sessions = max(1, int(max_sessions))
        else:
            env_max = os.environ.get("SLM_SESSION_MAX_COUNT", "").strip()
            self.max_sessions = int(env_max) if env_max else (15 if is_hosted else 30)

        self._sessions: Dict[str, _SessionWorkspaceRecord] = {}
        self._slug_map: Dict[str, Tuple[str, str]] = {}  # slug -> (session_id, project_dir)
        self._stop_event = threading.Event()
        self._reaper_thread: Optional[threading.Thread] = None

        self._sweep_stale_orphans_on_startup()
        if start_reaper:
            self._start_reaper()

    # ------------------------------------------------------------------
    # Safety Fence & Startup Orphan Sweep
    # ------------------------------------------------------------------

    def is_ephemeral_path(self, path_str: str) -> bool:
        """Ironclad fence: returns True ONLY for paths strictly inside `self.root_real`."""
        raw = (path_str or "").strip()
        if not raw:
            return False
        try:
            abs_p = os.path.abspath(os.path.expanduser(raw))
            real_p = os.path.realpath(abs_p) if os.path.exists(abs_p) else os.path.join(
                os.path.realpath(os.path.dirname(abs_p)), os.path.basename(abs_p)
            )
        except OSError:
            return False
        return real_p != self.root_real and real_p.startswith(self.root_real + os.sep)

    def _sweep_stale_orphans_on_startup(self) -> None:
        """Removes leftover session directories from previous crashed processes or expired runs."""
        if not os.path.isdir(self.root_real):
            return
        now = time.time()
        cur_pid = os.getpid()
        try:
            for entry in list(os.scandir(self.root_real)):
                if not entry.is_dir():
                    continue
                meta_path = os.path.join(entry.path, ".slm_session_meta.json")
                should_remove = False
                if os.path.isfile(meta_path):
                    try:
                        with open(meta_path, "r", encoding="utf-8") as mf:
                            meta = json.load(mf)
                        owner_pid = int(meta.get("pid") or 0)
                        last_ts = float(meta.get("last_touched_at") or meta.get("created_at") or 0.0)
                        if owner_pid and owner_pid != cur_pid and not _pid_is_alive(owner_pid):
                            should_remove = True
                        elif (now - last_ts) > self.ttl_seconds:
                            should_remove = True
                    except Exception:
                        should_remove = True
                else:
                    try:
                        if (now - entry.stat().st_mtime) > self.ttl_seconds:
                            should_remove = True
                    except OSError:
                        pass
                if should_remove and self.is_ephemeral_path(entry.path):
                    shutil.rmtree(entry.path, ignore_errors=True)
        except OSError:
            pass

    def _start_reaper(self) -> None:
        def _loop() -> None:
            while not self._stop_event.wait(timeout=30.0):
                try:
                    self.reap_expired_and_enforce_quota()
                except Exception:
                    pass

        t = threading.Thread(target=_loop, daemon=True, name="slm-session-workspace-reaper")
        t.start()
        self._reaper_thread = t

    def _write_meta(self, rec: _SessionWorkspaceRecord) -> None:
        meta_path = os.path.join(rec.root_dir, ".slm_session_meta.json")
        try:
            os.makedirs(rec.root_dir, exist_ok=True)
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(
                    {
                        "session_id": rec.session_id,
                        "pid": os.getpid(),
                        "created_at": rec.created_at,
                        "last_touched_at": rec.last_touched_at,
                    },
                    mf,
                )
        except OSError:
            pass

    def _get_or_create_record(self, session_id: str) -> _SessionWorkspaceRecord:
        sid = (session_id or "default").strip() or "default"
        now = time.time()
        rec = self._sessions.get(sid)
        if rec is None:
            dname = _safe_session_dirname(sid)
            sroot = os.path.realpath(os.path.join(self.root_real, dname))
            os.makedirs(sroot, exist_ok=True)
            rec = _SessionWorkspaceRecord(
                session_id=sid,
                dir_name=dname,
                root_dir=sroot,
                created_at=now,
                last_touched_at=now,
            )
            self._sessions[sid] = rec
        else:
            rec.last_touched_at = now
            rec.ending_at = None
            os.makedirs(rec.root_dir, exist_ok=True)
        self._write_meta(rec)
        return rec

    # ------------------------------------------------------------------
    # Allocation & Resolution API
    # ------------------------------------------------------------------

    def preview_project_dir(self, session_id: str, project_slug: str) -> str:
        """Returns the ephemeral session directory path for `project_slug` without writing files yet."""
        sid = (session_id or "default").strip() or "default"
        dname = _safe_session_dirname(sid)
        slug = _safe_slug(project_slug)
        return os.path.join(self.root_real, dname, slug)

    def allocate_project_dir(
        self,
        session_id: str,
        project_slug: str,
        project_name: str = "",
    ) -> Tuple[str, str]:
        """
        Allocates an ephemeral project folder strictly scoped to `session_id` under `<tempdir>/slm_session_workspaces/`.
        Grants in-memory ephemeral permission (never persisted to disk) and returns `(project_dir, effective_slug)`.
        """
        from ..governance.policy import get_folder_permission_manager

        with self._lock:
            rec = self._get_or_create_record(session_id)
            base_slug = _safe_slug(project_slug)
            eff_slug = base_slug

            existing = self._slug_map.get(eff_slug)
            if existing is not None and existing[0] != rec.session_id:
                sid_tag = hashlib.sha256(rec.session_id.encode("utf-8", errors="ignore")).hexdigest()[:6]
                eff_slug = f"{base_slug}_{sid_tag}"

            proj_dir = os.path.realpath(os.path.join(rec.root_dir, eff_slug))
            os.makedirs(proj_dir, exist_ok=True)

            if proj_dir not in rec.project_dirs:
                rec.project_dirs.append(proj_dir)
            rec.project_slugs.add(eff_slug)
            rec.latest_project_dir = proj_dir
            self._slug_map[eff_slug] = (rec.session_id, proj_dir)

            perm_mgr = get_folder_permission_manager()
            perm_mgr.grant_permission(
                folder_path=proj_dir,
                permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
                project_name=project_name or eff_slug.replace("_", " ").title(),
                project_slug=eff_slug,
                set_active=False,
                create_if_missing=True,
                ephemeral=True,
            )
            perm_mgr.register_project_location(
                project_slug=eff_slug,
                project_dir=proj_dir,
                project_name=project_name or eff_slug.replace("_", " ").title(),
                ephemeral=True,
            )

            evict_list = self._enforce_quota_locked(protect_session_id=rec.session_id)
        for ev_sid in evict_list:
            self.cleanup_session(ev_sid)
        return proj_dir, eff_slug

    def get_session_coding_dir(self, session_id: str) -> str:
        """Allocates an ephemeral coding workspace (`.../workspace`) for ReAct file tools in `session_id`."""
        from ..governance.policy import get_folder_permission_manager

        with self._lock:
            rec = self._get_or_create_record(session_id)
            ws_dir = os.path.realpath(os.path.join(rec.root_dir, "workspace"))
            os.makedirs(ws_dir, exist_ok=True)
            if ws_dir not in rec.project_dirs:
                rec.project_dirs.append(ws_dir)
            perm_mgr = get_folder_permission_manager()
            perm_mgr.grant_permission(
                folder_path=ws_dir,
                permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
                project_name="Session Coding Workspace",
                project_slug=f"ws_{rec.dir_name[-8:]}",
                set_active=False,
                create_if_missing=True,
                ephemeral=True,
            )
            evict_list = self._enforce_quota_locked(protect_session_id=rec.session_id)
        for ev_sid in evict_list:
            self.cleanup_session(ev_sid)
        return ws_dir

    def register_session_artifact_dir(self, session_id: str, artifact_dir: str) -> None:
        """Tracks a generated ZIP/download folder so it is removed automatically when `session_id` ends."""
        if not session_id or not artifact_dir:
            return
        with self._lock:
            rec = self._get_or_create_record(session_id)
            rec.artifact_dirs.add(os.path.realpath(artifact_dir))

    def resolve_slug(self, project_slug: str) -> Optional[str]:
        """Resolves an active ephemeral project directory by slug and refreshes its session TTL."""
        clean_slug = re.sub(r"[^A-Za-z0-9_.\-]", "", project_slug or "")
        if not clean_slug:
            return None
        with self._lock:
            hit = self._slug_map.get(clean_slug)
            if hit is None:
                return None
            sid, proj_dir = hit
            if not os.path.isdir(proj_dir):
                self._slug_map.pop(clean_slug, None)
                return None
            rec = self._sessions.get(sid)
            if rec is not None:
                rec.last_touched_at = time.time()
                rec.ending_at = None
            return proj_dir

    def get_session_latest_project_dir(self, session_id: str) -> Optional[str]:
        """Returns the latest active ephemeral project directory belonging strictly to `session_id`."""
        sid = (session_id or "").strip()
        if not sid:
            return None
        with self._lock:
            rec = self._sessions.get(sid)
            if rec is None:
                return None
            if rec.latest_project_dir and os.path.isdir(rec.latest_project_dir):
                return rec.latest_project_dir
            for cand in reversed(rec.project_dirs):
                if os.path.isdir(cand):
                    return cand
            return None

    # ------------------------------------------------------------------
    # Session Lifecycle: Touch, Graceful End, Immediate Cleanup & Quota
    # ------------------------------------------------------------------

    def touch(self, session_id: str) -> None:
        """Refreshes `last_touched_at` and cancels any pending unload grace-period deletion."""
        sid = (session_id or "").strip()
        if not sid:
            return
        with self._lock:
            rec = self._sessions.get(sid)
            if rec is not None:
                rec.last_touched_at = time.time()
                rec.ending_at = None
                self._write_meta(rec)

    def mark_session_ending(self, session_id: str, grace_seconds: float = 90.0) -> Dict[str, Any]:
        """
        Marks `session_id` for automatic deletion after `grace_seconds` (refresh-safe on tab unload).
        If `grace_seconds <= 0`, purges immediately.
        """
        sid = (session_id or "").strip()
        if not sid:
            return {"status": "ignored", "session_id": ""}
        if grace_seconds <= 0:
            return self.cleanup_session(sid)
        with self._lock:
            rec = self._sessions.get(sid)
            if rec is None:
                return {"status": "not_found", "session_id": sid}
            rec.ending_at = time.time() + float(grace_seconds)
            return {
                "status": "scheduled",
                "session_id": sid,
                "grace_seconds": float(grace_seconds),
            }

    def cleanup_session(self, session_id: str) -> Dict[str, Any]:
        """
        Immediately stops any running ephemeral app servers, revokes ephemeral permissions,
        and removes ALL ephemeral workspace files & tracked ZIP downloads for `session_id`.
        NEVER touches persistent user-chosen project folders outside `self.root_real`.
        """
        sid = (session_id or "").strip()
        if not sid:
            return {"status": "ignored", "removed_dirs": 0, "freed_bytes": 0}

        with self._lock:
            rec = self._sessions.pop(sid, None)
            # Also handle disk-only directory if not tracked in RAM
            fallback_dir = os.path.realpath(os.path.join(self.root_real, _safe_session_dirname(sid)))
            if rec is None and not os.path.isdir(fallback_dir):
                return {"status": "clean", "session_id": sid, "removed_dirs": 0, "freed_bytes": 0}

            dirs_to_stop = list(rec.project_dirs) if rec else [fallback_dir]
            slugs_to_drop = set(rec.project_slugs) if rec else set()
            artifacts_to_drop = set(rec.artifact_dirs) if rec else set()
            root_to_delete = rec.root_dir if rec else fallback_dir

            for sl in slugs_to_drop:
                cur = self._slug_map.get(sl)
                if cur and cur[0] == sid:
                    self._slug_map.pop(sl, None)

        # Stop running dev servers outside the lock to avoid lock inversion
        try:
            from ..tools.app_runner import get_app_runner

            runner = get_app_runner()
            for pdir in dirs_to_stop:
                try:
                    runner.stop_app(pdir)
                except Exception:
                    pass
        except Exception:
            pass

        # Revoke ephemeral in-memory permissions & slug map entries
        try:
            from ..governance.policy import get_folder_permission_manager

            perm_mgr = get_folder_permission_manager()
            for pdir in dirs_to_stop:
                perm_mgr.unregister_ephemeral_folder(pdir)
            for sl in slugs_to_drop:
                perm_mgr.unregister_ephemeral_slug(sl)
        except Exception:
            pass

        freed_bytes = 0
        removed_dirs = 0

        # Delete session workspace root (strictly fenced inside self.root_real!)
        if self.is_ephemeral_path(root_to_delete) and os.path.exists(root_to_delete):
            freed_bytes += _dir_size_bytes(root_to_delete)
            shutil.rmtree(root_to_delete, ignore_errors=True)
            removed_dirs += 1

        # Delete tracked ZIP/download dirs (strictly fenced inside _downloads_root!)
        try:
            from ..tools.file_exporter import _downloads_root

            dl_root_real = os.path.realpath(_downloads_root())
            for art_dir in artifacts_to_drop:
                art_real = os.path.realpath(art_dir)
                if art_real != dl_root_real and art_real.startswith(dl_root_real + os.sep) and os.path.exists(art_real):
                    freed_bytes += _dir_size_bytes(art_real)
                    shutil.rmtree(art_real, ignore_errors=True)
                    removed_dirs += 1
        except Exception:
            pass

        return {
            "status": "cleaned",
            "session_id": sid,
            "removed_dirs": removed_dirs,
            "freed_bytes": freed_bytes,
        }

    def cleanup_all(self) -> Dict[str, Any]:
        """Purges ALL active ephemeral session workspaces and tracked ZIPs."""
        with self._lock:
            sids = list(self._sessions.keys())
        total_freed = 0
        total_removed = 0
        for sid in sids:
            res = self.cleanup_session(sid)
            total_freed += int(res.get("freed_bytes") or 0)
            total_removed += int(res.get("removed_dirs") or 0)
        # Sweep any remaining subdirectories inside self.root_real
        if os.path.isdir(self.root_real):
            try:
                for entry in list(os.scandir(self.root_real)):
                    if entry.is_dir() and self.is_ephemeral_path(entry.path):
                        total_freed += _dir_size_bytes(entry.path)
                        shutil.rmtree(entry.path, ignore_errors=True)
                        total_removed += 1
            except OSError:
                pass
        return {
            "status": "cleaned_all",
            "sessions_cleaned": len(sids),
            "removed_dirs": total_removed,
            "freed_bytes": total_freed,
        }

    def _enforce_quota_locked(self, protect_session_id: Optional[str] = None) -> List[str]:
        """Identifies oldest sessions to evict when exceeding disk quota or max session count."""
        evict_sids: List[str] = []
        ordered = sorted(self._sessions.values(), key=lambda r: r.last_touched_at)
        candidates = [r for r in ordered if r.session_id != protect_session_id]

        # 1. Max session count cap
        excess_count = max(0, len(self._sessions) - self.max_sessions)
        for rec in candidates[:excess_count]:
            evict_sids.append(rec.session_id)

        # 2. Disk quota cap
        remaining = [r for r in candidates if r.session_id not in evict_sids]
        total_bytes = sum(_dir_size_bytes(r.root_dir) for r in self._sessions.values() if r.session_id not in evict_sids)
        for rec in remaining:
            if total_bytes <= self.max_disk_bytes:
                break
            sz = _dir_size_bytes(rec.root_dir)
            evict_sids.append(rec.session_id)
            total_bytes -= sz

        return evict_sids

    def reap_expired_and_enforce_quota(self, protect_session_id: Optional[str] = None) -> Dict[str, Any]:
        """Reaps ended/idle-expired sessions and enforces disk/count quotas."""
        now = time.time()
        to_clean: List[str] = []
        with self._lock:
            for sid, rec in list(self._sessions.items()):
                if sid == protect_session_id:
                    continue
                if rec.ending_at is not None and now >= rec.ending_at:
                    to_clean.append(sid)
                elif (now - rec.last_touched_at) >= self.ttl_seconds:
                    to_clean.append(sid)
            for sid in self._enforce_quota_locked(protect_session_id=protect_session_id):
                if sid not in to_clean:
                    to_clean.append(sid)

        freed = 0
        for sid in to_clean:
            res = self.cleanup_session(sid)
            freed += int(res.get("freed_bytes") or 0)
        return {"reaped_sessions": to_clean, "freed_bytes": freed}

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            active_list = []
            total_bytes = 0
            for sid, rec in self._sessions.items():
                sz = _dir_size_bytes(rec.root_dir)
                total_bytes += sz
                active_list.append({
                    "session_id": sid,
                    "slugs": sorted(rec.project_slugs),
                    "size_bytes": sz,
                    "idle_seconds": round(max(0.0, time.time() - rec.last_touched_at), 1),
                    "ending_scheduled": rec.ending_at is not None,
                })
        return {
            "root_dir": self.root_real,
            "active_sessions": len(active_list),
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "max_disk_mb": round(self.max_disk_bytes / (1024 * 1024), 1),
            "ttl_seconds": self.ttl_seconds,
            "max_sessions": self.max_sessions,
            "sessions": active_list,
        }

    def shutdown(self) -> None:
        self._stop_event.set()
        try:
            self.cleanup_all()
        except Exception:
            pass


_GLOBAL_SESSION_WS_MGR: Optional[SessionWorkspaceManager] = None
_GLOBAL_SESSION_WS_LOCK = threading.Lock()


def get_session_workspace_manager() -> SessionWorkspaceManager:
    global _GLOBAL_SESSION_WS_MGR
    if _GLOBAL_SESSION_WS_MGR is None:
        with _GLOBAL_SESSION_WS_LOCK:
            if _GLOBAL_SESSION_WS_MGR is None:
                mgr = SessionWorkspaceManager()
                atexit.register(mgr.shutdown)
                _GLOBAL_SESSION_WS_MGR = mgr
    return _GLOBAL_SESSION_WS_MGR
