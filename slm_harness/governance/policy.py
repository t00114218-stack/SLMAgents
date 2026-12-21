"""
Plane 8: Capability Risk Governance (`L0`-`L4`), Realpath Workspace Jail & POSIX `rlimit` Sandbox.
"""

from __future__ import annotations

import json
import os
import platform
import re
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Union

from ..config import ApprovalPolicy, HarnessConfig, get_config
from ..runtime.arena import CancellationToken, RunCancelledError


ALL_FOLDER_PERMISSIONS = ("create", "edit", "delete", "run", "execute")

# Canonical root of the SLMAgents engine repository (`.../SLMAgents`)
_SLM_PACKAGE_REPO_ROOT = os.path.realpath(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)


def get_slm_engine_roots() -> List[str]:
    """
    Returns all normalized directory paths belonging to the SLMAgents engine itself
    (source repository, central sync mirror, and macOS `.app` bundle).
    User-requested projects and builds MUST NEVER be created inside any of these roots.
    """
    roots = [_SLM_PACKAGE_REPO_ROOT]
    try:
        ws = os.path.realpath(os.path.abspath(os.path.expanduser(get_config().workspace_dir)))
        if os.path.isdir(os.path.join(ws, "slm_harness")) and os.path.isfile(os.path.join(ws, "main.py")):
            if ws not in roots:
                roots.append(ws)
    except Exception:
        pass
    for extra in (
        os.path.expanduser("~/.slm_harness/central_sync"),
        "/Applications/SLMAgents.app",
    ):
        real_extra = os.path.realpath(os.path.abspath(extra))
        if real_extra not in roots:
            roots.append(real_extra)
    return roots


def is_inside_slm_engine_folder(target_path: str) -> bool:
    """
    Returns `True` if `target_path` resolves to the SLMAgents engine folder itself
    or ANY subdirectory inside it.
    """
    raw = (target_path or "").strip()
    if not raw:
        return False
    expanded = os.path.expanduser(raw)
    abs_p = os.path.abspath(expanded)
    parent = os.path.dirname(abs_p)
    if os.path.exists(abs_p):
        norm = os.path.realpath(abs_p)
    elif os.path.exists(parent):
        norm = os.path.join(os.path.realpath(parent), os.path.basename(abs_p))
    else:
        norm = abs_p

    for eng_root in get_slm_engine_roots():
        if norm == eng_root or norm.startswith(eng_root + os.sep):
            return True
    return False


def get_default_external_projects_root() -> str:
    """
    Returns the default external workspace folder for user projects/builds,
    guaranteed to be strictly OUTSIDE the `SLMAgents` repository directory
    (e.g. `~/Documents/SLMAgents_Projects` or `~/SLMAgents_Projects`).
    """
    env_override = (os.environ.get("SLM_EXTERNAL_PROJECTS_DIR") or "").strip()
    if env_override:
        cand_env = os.path.realpath(os.path.abspath(os.path.expanduser(env_override)))
        if not is_inside_slm_engine_folder(cand_env):
            return cand_env

    home_dir = os.path.expanduser("~")
    repo_parent = os.path.dirname(_SLM_PACKAGE_REPO_ROOT)
    candidates: List[str] = []

    if (
        repo_parent
        and repo_parent != "/"
        and not is_inside_slm_engine_folder(repo_parent)
        and os.path.isdir(repo_parent)
        and os.access(repo_parent, os.W_OK)
    ):
        candidates.append(os.path.join(repo_parent, "SLMAgents_Projects"))

    docs_dir = os.path.join(home_dir, "Documents")
    if os.path.isdir(docs_dir) and not is_inside_slm_engine_folder(docs_dir) and os.access(docs_dir, os.W_OK):
        candidates.append(os.path.join(docs_dir, "SLMAgents_Projects"))

    if os.path.isdir(home_dir) and not is_inside_slm_engine_folder(home_dir) and os.access(home_dir, os.W_OK):
        candidates.append(os.path.join(home_dir, "SLMAgents_Projects"))

    candidates.append(os.path.join(tempfile.gettempdir(), "SLMAgents_Projects"))

    for cand in candidates:
        if not is_inside_slm_engine_folder(cand):
            return os.path.abspath(cand)

    return os.path.abspath(os.path.join(tempfile.gettempdir(), "SLMAgents_Projects"))


class FolderPermissionManager:
    """
    Consent-gated folder permission registry for Project Builder Studio.
    Allows the user to grant explicit permissions under any chosen EXTERNAL folder path
    (strictly outside the `SLMAgents` engine folder) to create, edit, delete, run, and execute files/commands.
    """

    def __init__(self, store_path: Optional[str] = None) -> None:
        self._lock = threading.RLock()
        default_dir = get_config().data_dir
        try:
            os.makedirs(default_dir, exist_ok=True)
            probe_p = os.path.join(default_dir, ".perm_write_probe")
            with open(probe_p, "w", encoding="utf-8") as pf:
                pf.write("ok")
            os.remove(probe_p)
        except OSError:
            default_dir = os.path.join(tempfile.gettempdir(), ".slm_harness")
            os.makedirs(default_dir, exist_ok=True)
        self.store_path = store_path or os.path.join(default_dir, "project_permissions.json")
        self._state: Dict[str, Any] = {
            "active_folder": None,
            "folders": {},
            "project_slug_map": {},
        }
        self._ephemeral_slug_map: Dict[str, str] = {}
        self._load()
        self._migrate_legacy_repo_projects_outside()

    def _migrate_legacy_repo_projects_outside(self) -> None:
        """
        One-time automatic cleanup: if any legacy `<SLMAgents>/projects/<slug>` folders exist inside
        the SLMAgents repository, moves them safely into `get_default_external_projects_root()`
        and updates `project_slug_map` so the `SLMAgents` repo remains 100% free of user project builds.
        """
        import shutil as _shutil

        legacy_dir = os.path.join(_SLM_PACKAGE_REPO_ROOT, "projects")
        if not os.path.isdir(legacy_dir):
            return
        ext_root = get_default_external_projects_root()
        if is_inside_slm_engine_folder(ext_root):
            return
        try:
            os.makedirs(ext_root, exist_ok=True)
        except OSError:
            return

        changed = False
        try:
            for entry in list(os.scandir(legacy_dir)):
                if not entry.is_dir():
                    continue
                dest = os.path.join(ext_root, entry.name)
                if not os.path.exists(dest):
                    try:
                        _shutil.move(entry.path, dest)
                        real_dest = os.path.realpath(dest)
                        with self._lock:
                            self._state.setdefault("project_slug_map", {})[entry.name] = real_dest
                            legacy_real = os.path.realpath(entry.path)
                            folders = self._state.setdefault("folders", {})
                            if legacy_real in folders and real_dest not in folders:
                                migrated_entry = dict(folders.pop(legacy_real))
                                migrated_entry["folder_path"] = real_dest
                                folders[real_dest] = migrated_entry
                            if self._state.get("active_folder") in (entry.path, legacy_real):
                                self._state["active_folder"] = real_dest
                        changed = True
                    except OSError:
                        pass
            if os.path.isdir(legacy_dir) and not os.listdir(legacy_dir):
                os.rmdir(legacy_dir)
        except OSError:
            pass
        if changed:
            self._save()

    def _load(self) -> None:
        with self._lock:
            if not os.path.isfile(self.store_path):
                return
            try:
                with open(self.store_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    raw_map = dict(raw.get("project_slug_map") or {})
                    ext_root = get_default_external_projects_root()
                    clean_map: Dict[str, str] = {}
                    pruned = False
                    for slug, p in raw_map.items():
                        if p and not is_inside_slm_engine_folder(str(p)):
                            if os.path.isdir(str(p)):
                                clean_map[slug] = os.path.realpath(str(p))
                            else:
                                pruned = True
                        elif slug:
                            cand_ext = os.path.join(ext_root, slug)
                            if os.path.isdir(cand_ext):
                                clean_map[slug] = os.path.realpath(cand_ext)
                            pruned = True
                    self._state["project_slug_map"] = clean_map

                    af = raw.get("active_folder")
                    if af and is_inside_slm_engine_folder(str(af)):
                        slug_cand = os.path.basename(os.path.normpath(str(af)))
                        remapped = clean_map.get(slug_cand)
                        if not remapped and slug_cand:
                            cand_ext = os.path.join(ext_root, slug_cand)
                            if os.path.isdir(cand_ext):
                                remapped = os.path.realpath(cand_ext)
                        self._state["active_folder"] = remapped or None
                        pruned = True
                    elif af and not os.path.isdir(str(af)):
                        self._state["active_folder"] = None
                        pruned = True
                    else:
                        self._state["active_folder"] = af

                    raw_folders = dict(raw.get("folders") or {})
                    clean_folders: Dict[str, Any] = {}
                    for k, v in raw_folders.items():
                        if not is_inside_slm_engine_folder(k) and not is_inside_slm_engine_folder(str((v or {}).get("folder_path") or "")):
                            if os.path.isdir(str((v or {}).get("folder_path") or k)):
                                clean_folders[k] = v
                            else:
                                pruned = True
                        else:
                            slug_k = os.path.basename(os.path.normpath(k))
                            dest_k = clean_map.get(slug_k)
                            if dest_k and os.path.isdir(dest_k) and isinstance(v, dict):
                                nv = dict(v)
                                nv["folder_path"] = dest_k
                                clean_folders[dest_k] = nv
                            pruned = True
                    self._state["folders"] = clean_folders
                    if pruned:
                        self._save()
            except Exception:
                pass

    def _save(self) -> None:
        with self._lock:
            try:
                os.makedirs(os.path.dirname(self.store_path), exist_ok=True)
                persist_folders = {
                    k: v
                    for k, v in (self._state.get("folders") or {}).items()
                    if isinstance(v, dict) and not v.get("ephemeral")
                }
                af = self._state.get("active_folder")
                if af and isinstance((self._state.get("folders") or {}).get(af), dict) and self._state["folders"][af].get("ephemeral"):
                    af = None
                persist_state = {
                    "active_folder": af,
                    "folders": persist_folders,
                    "project_slug_map": dict(self._state.get("project_slug_map") or {}),
                }
                tmp = self.store_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(persist_state, f, indent=2)
                os.replace(tmp, self.store_path)
            except Exception:
                pass

    def normalize_folder_path(self, raw_path: str) -> str:
        cleaned = (raw_path or "").strip()
        if not cleaned:
            return get_default_external_projects_root()
        expanded = os.path.expanduser(cleaned)
        if not os.path.isabs(expanded):
            expanded = os.path.join(get_default_external_projects_root(), expanded)
        abs_p = os.path.abspath(expanded)
        parent = os.path.dirname(abs_p)
        if os.path.exists(abs_p):
            return os.path.realpath(abs_p)
        if os.path.exists(parent):
            return os.path.join(os.path.realpath(parent), os.path.basename(abs_p))
        return abs_p

    def find_matching_grant(self, target_path: str) -> Optional[Dict[str, Any]]:
        """
        Finds the most specific granted folder entry that contains `target_path`
        (either exact folder match or any child path under that folder).
        """
        if not target_path:
            return None
        norm_target = self.normalize_folder_path(target_path)
        with self._lock:
            best_match: Optional[Dict[str, Any]] = None
            best_len = -1
            for folder_key, entry in self._state.get("folders", {}).items():
                if not isinstance(entry, dict) or not entry.get("granted_by_user"):
                    continue
                folder_real = self.normalize_folder_path(entry.get("folder_path") or folder_key)
                if norm_target == folder_real or norm_target.startswith(folder_real + os.sep):
                    if len(folder_real) > best_len:
                        best_len = len(folder_real)
                        best_match = dict(entry)
                        best_match["folder_path"] = folder_real
            return best_match

    def check_permission(self, folder_path: str, operation: str = "all") -> Dict[str, Any]:
        norm_path = self.normalize_folder_path(folder_path)
        if is_inside_slm_engine_folder(norm_path):
            ext_default = get_default_external_projects_root()
            return {
                "permitted": False,
                "requires_consent": True,
                "forbidden_engine_path": True,
                "folder_path": norm_path,
                "granted_root": None,
                "permissions": {k: False for k in ALL_FOLDER_PERMISSIONS},
                "full_access": False,
                "message": (
                    f"Projects and builds must be created outside the SLMAgents folder. "
                    f"Please choose an external workspace (for example '{ext_default}')."
                ),
            }
        grant = self.find_matching_grant(norm_path)
        if not grant:
            return {
                "permitted": False,
                "requires_consent": True,
                "folder_path": norm_path,
                "granted_root": None,
                "permissions": {k: False for k in ALL_FOLDER_PERMISSIONS},
                "full_access": False,
                "message": (
                    f"Permission required for '{norm_path}'. Please grant SLMAgents permission "
                    "under this folder to create, edit, delete, run, and execute files."
                ),
            }

        perms = dict(grant.get("permissions") or {})
        full = bool(perms.get("full_access") or all(perms.get(k, False) for k in ALL_FOLDER_PERMISSIONS))
        op_low = (operation or "all").lower()
        if op_low in ("all", "full", "full_access"):
            allowed = full or all(bool(perms.get(k, False)) for k in ALL_FOLDER_PERMISSIONS)
        elif op_low in ("write", "create_or_edit"):
            allowed = full or bool(perms.get("create")) or bool(perms.get("edit"))
        elif op_low == "read":
            allowed = True
        else:
            allowed = full or bool(perms.get(op_low, False))

        return {
            "permitted": allowed,
            "requires_consent": not allowed,
            "folder_path": norm_path,
            "granted_root": grant.get("folder_path"),
            "permissions": {
                "create": bool(perms.get("create", full)),
                "edit": bool(perms.get("edit", full)),
                "delete": bool(perms.get("delete", full)),
                "run": bool(perms.get("run", full)),
                "execute": bool(perms.get("execute", full)),
                "full_access": full,
            },
            "full_access": full,
            "granted_at": grant.get("granted_at"),
            "project_name": grant.get("project_name", ""),
            "project_slug": grant.get("project_slug", ""),
            "message": (
                f"Full permissions active under '{grant.get('folder_path')}' (Create, Edit, Delete, Run, Execute)."
                if allowed
                else f"Missing '{operation}' permission under '{norm_path}'."
            ),
        }

    def is_operation_allowed(self, target_path: str, operation: str = "write") -> bool:
        info = self.check_permission(target_path, operation=operation)
        return bool(info.get("permitted"))

    def grant_permission(
        self,
        folder_path: str,
        permissions: Optional[Dict[str, bool]] = None,
        project_name: str = "",
        project_slug: str = "",
        set_active: bool = True,
        create_if_missing: bool = True,
        ephemeral: bool = False,
    ) -> Dict[str, Any]:
        norm_path = self.normalize_folder_path(folder_path)
        for forbidden_dir in ("/.ssh", "/.aws", "/.gnupg"):
            if forbidden_dir in (norm_path + "/"):
                raise SecurityViolationError(f"Cannot grant permission to protected credential path: {norm_path}")
        if is_inside_slm_engine_folder(norm_path):
            raise SecurityViolationError(
                f"Projects and builds must be created outside the SLMAgents folder (rejected '{norm_path}'; "
                f"use '{get_default_external_projects_root()}' or another external directory)."
            )

        req_perms = permissions or {}
        create_ok = bool(req_perms.get("create", True))
        edit_ok = bool(req_perms.get("edit", True))
        delete_ok = bool(req_perms.get("delete", True))
        run_ok = bool(req_perms.get("run", True))
        exec_ok = bool(req_perms.get("execute", True))
        full_ok = bool(req_perms.get("full_access", create_ok and edit_ok and delete_ok and run_ok and exec_ok))

        if create_if_missing and create_ok:
            os.makedirs(norm_path, exist_ok=True)
            norm_path = os.path.realpath(norm_path)

        # Defense-in-depth: any path under SessionWorkspaceManager is ALWAYS ephemeral
        # (never persisted to project_permissions.json and never promoted to global active_folder).
        if not ephemeral:
            try:
                from ..kernel.session_workspace import get_session_workspace_manager

                if get_session_workspace_manager().is_ephemeral_path(norm_path):
                    ephemeral = True
                    set_active = False
            except Exception:
                pass

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        entry = {
            "folder_path": norm_path,
            "project_name": project_name or os.path.basename(norm_path) or "Local Project",
            "project_slug": project_slug or re.sub(r"[^a-zA-Z0-9_\-]", "_", os.path.basename(norm_path).lower()),
            "permissions": {
                "create": create_ok,
                "edit": edit_ok,
                "delete": delete_ok,
                "run": run_ok,
                "execute": exec_ok,
                "full_access": full_ok,
            },
            "granted_by_user": True,
            "granted_at": now_iso,
            "ephemeral": bool(ephemeral),
        }
        with self._lock:
            self._state.setdefault("folders", {})[norm_path] = entry
            if set_active and not ephemeral:
                self._state["active_folder"] = norm_path
            if project_slug:
                if ephemeral:
                    self._ephemeral_slug_map[project_slug] = norm_path
                else:
                    self._state.setdefault("project_slug_map", {})[project_slug] = norm_path
            if not ephemeral:
                self._save()
        return self.check_permission(norm_path, operation="all")

    def unregister_ephemeral_folder(self, folder_path: str) -> None:
        if not folder_path:
            return
        norm_path = self.normalize_folder_path(folder_path)
        with self._lock:
            folders = self._state.get("folders", {})
            ent = folders.get(norm_path)
            if isinstance(ent, dict) and ent.get("ephemeral"):
                folders.pop(norm_path, None)
            for sl, p in list(self._ephemeral_slug_map.items()):
                if p == norm_path:
                    self._ephemeral_slug_map.pop(sl, None)

    def unregister_ephemeral_slug(self, project_slug: str) -> None:
        clean_slug = re.sub(r"[^A-Za-z0-9_.\-]", "", project_slug or "")
        if not clean_slug:
            return
        with self._lock:
            self._ephemeral_slug_map.pop(clean_slug, None)

    def revoke_permission(self, folder_path: str) -> Dict[str, Any]:
        norm_path = self.normalize_folder_path(folder_path)
        with self._lock:
            folders = self._state.get("folders", {})
            removed = folders.pop(norm_path, None)
            if not removed:
                for k in list(folders.keys()):
                    if self.normalize_folder_path(k) == norm_path:
                        removed = folders.pop(k, None)
            if self._state.get("active_folder") == norm_path:
                remaining = [k for k, v in folders.items() if not (isinstance(v, dict) and v.get("ephemeral"))]
                self._state["active_folder"] = remaining[-1] if remaining else None
            self._save()
        return {
            "revoked": bool(removed),
            "folder_path": norm_path,
            "active_folder": self._state.get("active_folder"),
        }

    def register_project_location(
        self,
        project_slug: str,
        project_dir: str,
        project_name: str = "",
        ephemeral: bool = False,
    ) -> None:
        clean_slug = re.sub(r"[^A-Za-z0-9_.\-]", "", project_slug or "")
        if not clean_slug or not project_dir:
            return
        norm_dir = self.normalize_folder_path(project_dir)
        if is_inside_slm_engine_folder(norm_dir):
            raise SecurityViolationError(
                f"Refusing to register project '{clean_slug}' inside the SLMAgents folder ('{norm_dir}')."
            )
        if not ephemeral:
            try:
                from ..kernel.session_workspace import get_session_workspace_manager

                if get_session_workspace_manager().is_ephemeral_path(norm_dir):
                    ephemeral = True
            except Exception:
                pass
        with self._lock:
            if ephemeral:
                self._ephemeral_slug_map[clean_slug] = norm_dir
            else:
                self._state.setdefault("project_slug_map", {})[clean_slug] = norm_dir
            if norm_dir in self._state.get("folders", {}):
                self._state["folders"][norm_dir]["project_slug"] = clean_slug
                if project_name:
                    self._state["folders"][norm_dir]["project_name"] = project_name
            if not ephemeral:
                self._save()

    def resolve_project_dir(self, project_slug: str, default_ws_dir: Optional[str] = None) -> str:
        clean_slug = re.sub(r"[^A-Za-z0-9_.\-]", "", project_slug or "")
        try:
            from ..kernel.session_workspace import get_session_workspace_manager

            sess_hit = get_session_workspace_manager().resolve_slug(clean_slug)
            if sess_hit and os.path.isdir(sess_hit) and not is_inside_slm_engine_folder(sess_hit):
                return os.path.abspath(sess_hit)
        except Exception:
            pass
        with self._lock:
            mapped = self._ephemeral_slug_map.get(clean_slug) or (self._state.get("project_slug_map") or {}).get(clean_slug)
        if mapped and os.path.isdir(mapped) and not is_inside_slm_engine_folder(mapped):
            return os.path.abspath(mapped)
        ext_root = get_default_external_projects_root()
        return os.path.abspath(os.path.join(ext_root, clean_slug))

    def list_granted_folders(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = [
                v
                for v in (self._state.get("folders") or {}).values()
                if isinstance(v, dict)
                and not v.get("ephemeral")
                and not is_inside_slm_engine_folder(str(v.get("folder_path") or ""))
                and os.path.isdir(str(v.get("folder_path") or ""))
            ]
        items.sort(key=lambda x: str(x.get("granted_at") or ""), reverse=True)
        return items

    def get_active_folder(self) -> Optional[str]:
        with self._lock:
            af = self._state.get("active_folder")
            if af:
                ent = (self._state.get("folders") or {}).get(af)
                if isinstance(ent, dict) and ent.get("ephemeral"):
                    return None
            if (
                af
                and not is_inside_slm_engine_folder(str(af))
                and os.path.isdir(str(af))
                and self.check_permission(af).get("permitted")
            ):
                return af
            return None

    def set_active_folder(self, folder_path: Optional[str]) -> Optional[str]:
        with self._lock:
            if not folder_path:
                self._state["active_folder"] = None
            else:
                norm_af = self.normalize_folder_path(folder_path)
                if is_inside_slm_engine_folder(norm_af):
                    raise SecurityViolationError(
                        f"Cannot set SLMAgents folder ('{norm_af}') as project build workspace."
                    )
                self._state["active_folder"] = norm_af
            self._save()
            return self._state["active_folder"]


_FOLDER_PERM_MANAGER: Optional[FolderPermissionManager] = None


def get_folder_permission_manager() -> FolderPermissionManager:
    global _FOLDER_PERM_MANAGER
    if _FOLDER_PERM_MANAGER is None:
        _FOLDER_PERM_MANAGER = FolderPermissionManager()
    return _FOLDER_PERM_MANAGER



class RiskLevel(IntEnum):
    L0_PURE = 0              # Math, pure string/JSON transform, memory recall
    L1_WORKSPACE_READ = 1    # fs.read, fs.glob, fs.grep, sqlite SELECT, rag search
    L2_SANDBOX_COMPUTE = 2   # Sandboxed Python DataFrame/math execution in temp scratchpad
    L3_WORKSPACE_MUTATE = 3  # fs.write, fs.edit, git commit inside workspace
    L4_SYSTEM_OR_NET = 4     # Arbitrary shell, package install, destructive rm, external web mutation


class SecurityViolationError(PermissionError):
    """Raised when a tool attempts to escape the workspace jail or violates active policy."""


_SENSITIVE_BASENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
}

_DESTRUCTIVE_SHELL_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:sudo\b|rm\s+-[a-zA-Z]*r[a-zA-Z]*f?\b|mkfs\b|dd\s+if=|chmod\s+-R\s+777|chown\s+-R|shutdown\b|reboot\b|:\(\)\{)"
    r"|(?:curl|wget)\b[^|]*\|\s*(?:sh|bash|zsh)\b",
    re.IGNORECASE,
)

_READONLY_SHELL_CMDS = {
    "ls",
    "pwd",
    "whoami",
    "date",
    "uname",
    "cat",
    "head",
    "tail",
    "wc",
    "grep",
    "rg",
    "find",
    "which",
    "du",
    "df",
    "echo",
    "stat",
}


class WorkspaceJail:
    """Enforces `os.path.realpath` containment within workspace & harness scratchpad roots."""

    def __init__(self, config: Optional[HarnessConfig | str] = None) -> None:
        if isinstance(config, str):
            self.workspace_real = os.path.realpath(config)
            try:
                self.data_real = os.path.realpath(get_config().data_dir)
            except Exception:
                self.data_real = os.path.realpath(os.path.join(config, ".slm"))
        else:
            cfg = config or get_config()
            self.workspace_real = os.path.realpath(cfg.workspace_dir)
            self.data_real = os.path.realpath(cfg.data_dir)
        self.tmp_real = os.path.realpath(tempfile.gettempdir())

    def resolve_path(
        self,
        user_path: str,
        for_write: bool = False,
        allow_temp: bool = True,
        operation: str = "",
    ) -> str:
        expanded = os.path.expanduser(user_path.strip())
        if not os.path.isabs(expanded):
            expanded = os.path.join(self.workspace_real, expanded)
        real = os.path.realpath(expanded)

        base = os.path.basename(real)
        if base in _SENSITIVE_BASENAMES and for_write:
            raise SecurityViolationError(f"Write blocked to sensitive secret file: {base}")

        for forbidden_dir in ("/.ssh/", "/.aws/", "/.gnupg/"):
            if forbidden_dir in (real + "/"):
                raise SecurityViolationError(f"Access denied to protected credential path: {user_path}")

        if for_write and (real.endswith("/.git/config") or "/.git/hooks/" in real):
            raise SecurityViolationError("Write denied to .git/config or .git/hooks")

        in_ws = real == self.workspace_real or real.startswith(self.workspace_real + os.sep)
        in_data = real == self.data_real or real.startswith(self.data_real + os.sep)
        in_tmp = allow_temp and (real == self.tmp_real or real.startswith(self.tmp_real + os.sep))

        eff_op = operation or ("write" if for_write else "read")
        in_permitted_folder = get_folder_permission_manager().is_operation_allowed(real, operation=eff_op)

        if for_write:
            if not (in_ws or in_data or in_tmp or in_permitted_folder):
                raise SecurityViolationError(
                    f"Write outside workspace jail denied: {real} (workspace={self.workspace_real}). "
                    f"Grant folder permission in Project Builder Studio to allow access."
                )
        else:
            if not (in_ws or in_data or in_tmp or in_permitted_folder):
                raise SecurityViolationError(
                    f"Read outside workspace jail denied: {real} (workspace={self.workspace_real}). "
                    f"Grant folder permission in Project Builder Studio to allow access."
                )
        return real


def classify_shell_command_risk(command: str) -> RiskLevel:
    cmd = command.strip()
    if not cmd:
        return RiskLevel.L0_PURE
    if _DESTRUCTIVE_SHELL_RE.search(cmd):
        return RiskLevel.L4_SYSTEM_OR_NET
    if any(op in cmd for op in ("&&", "||", ";", "|", ">", ">>", "$(", "`")):
        # Chained or redirected shell commands default to L3 or L4
        if ">" in cmd or "rm " in cmd or "mv " in cmd:
            return RiskLevel.L3_WORKSPACE_MUTATE
        return RiskLevel.L3_WORKSPACE_MUTATE
    parts = cmd.split()
    prog = os.path.basename(parts[0])
    if prog == "git" and len(parts) >= 2 and parts[1] in ("status", "log", "diff", "branch", "show"):
        return RiskLevel.L1_WORKSPACE_READ
    if prog in _READONLY_SHELL_CMDS:
        return RiskLevel.L1_WORKSPACE_READ
    if prog in ("pip", "npm", "brew", "apt", "curl", "wget", "ssh", "scp", "docker"):
        return RiskLevel.L4_SYSTEM_OR_NET
    return RiskLevel.L3_WORKSPACE_MUTATE


def evaluate_capability(
    risk: RiskLevel,
    policy: ApprovalPolicy,
    command_hint: str = "",
) -> str:
    """Returns `'allow'`, `'ask'`, or `'deny'` based on active `ApprovalPolicy`."""
    effective_risk = risk
    if command_hint and _DESTRUCTIVE_SHELL_RE.search(command_hint):
        effective_risk = RiskLevel.L4_SYSTEM_OR_NET

    if policy == ApprovalPolicy.STRICT_READONLY:
        return "allow" if effective_risk <= RiskLevel.L1_WORKSPACE_READ else "deny"

    if policy == ApprovalPolicy.ASK_ALL:
        return "allow" if effective_risk <= RiskLevel.L1_WORKSPACE_READ else "ask"

    if policy == ApprovalPolicy.AUTONOMOUS:
        return "allow" if effective_risk <= RiskLevel.L3_WORKSPACE_MUTATE else "ask"

    # Default: ApprovalPolicy.AUTO_SAFE
    if effective_risk <= RiskLevel.L2_SANDBOX_COMPUTE:
        return "allow"
    return "ask"


@dataclass
class SubprocessResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float


_SECRET_ENV_SUBSTRINGS = ("SECRET", "TOKEN", "API_KEY", "PASSWORD", "PRIVATE_KEY", "CREDENTIAL")


def run_sandboxed_subprocess(
    cmd: Union[str, Sequence[str]],
    cwd: Optional[str] = None,
    timeout_sec: float = 15.0,
    cpu_seconds_limit: int = 15,
    memory_limit_mb: int = 768,
    max_output_bytes: int = 65536,
    shell: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
    cancel_token: Optional[CancellationToken] = None,
) -> SubprocessResult:
    """
    Runs a child process inside a POSIX process-group + `rlimit` sandbox with secret env scrubbing
    and `<50ms` cooperative cancellation support.
    """
    cfg = get_config()
    work_dir = cwd or cfg.workspace_dir

    clean_env: Dict[str, str] = {}
    for k, v in os.environ.items():
        if any(sub in k.upper() for sub in _SECRET_ENV_SUBSTRINGS):
            continue
        clean_env[k] = v
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
    clean_env["TOKENIZERS_PARALLELISM"] = "false"
    if extra_env:
        clean_env.update(extra_env)

    is_linux = platform.system() == "Linux"

    def _preexec() -> None:
        os.setsid()
        try:
            import resource

            cpu_lim = max(2, int(cpu_seconds_limit))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim + 1))
            resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
            # Apply RLIMIT_AS only on Linux (macOS arm64 reserves multi-GB virtual space for dyld/accelerate)
            if is_linux and memory_limit_mb > 0:
                mem_bytes = int(memory_limit_mb) * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except Exception:
            pass

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=work_dir,
        env=clean_env,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=_preexec if os.name == "posix" else None,
    )

    timed_out = False
    deadline = time.time() + max(0.5, float(timeout_sec))

    try:
        while proc.poll() is None:
            if cancel_token is not None and cancel_token.is_cancelled:
                _kill_proc_group(proc)
                raise RunCancelledError(cancel_token.reason or "Subprocess cancelled")
            if time.time() >= deadline:
                timed_out = True
                _kill_proc_group(proc)
                break
            time.sleep(0.03)

        out_b, err_b = proc.communicate(timeout=1.0)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_proc_group(proc)
        out_b, err_b = b"", b"Process timed out"

    dur_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    out_str = (out_b or b"")[:max_output_bytes].decode("utf-8", errors="replace")
    err_str = (err_b or b"")[:max_output_bytes].decode("utf-8", errors="replace")
    if len(out_b or b"") > max_output_bytes:
        out_str += f"\n... [stdout truncated at {max_output_bytes} bytes]"
    if len(err_b or b"") > max_output_bytes:
        err_str += f"\n... [stderr truncated at {max_output_bytes} bytes]"

    return SubprocessResult(
        returncode=proc.returncode if proc.returncode is not None else -9,
        stdout=out_str,
        stderr=err_str,
        timed_out=timed_out,
        duration_ms=dur_ms,
    )


def _kill_proc_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
