"""
Real-Time Ecosystem Download Hub & Cloud Write-Through Broadcaster.

Provides:
  1. Sub-second Server-Sent Events (SSE) pub/sub hub (`subscribe_downloads()` / `notify_download_change()`)
     so every open browser tab sees OS/Agent installer downloads, GitHub clones, Hugging Face pulls,
     and PyPI installs tick up live without page refresh.
  2. Background 45-second live poller for GitHub Clones/Releases (via encrypted `SLM_GITHUB_TRAFFIC_PAT`
     & `SLM_SURYA_TRAFFIC_PAT` Space secrets), Hugging Face Hub API, and PyPI.
  3. Debounced REST write-through (`8s` debounce) directly to GitHub `SLMAgentsLab/SLMAgents`
     (`traffic-data/badge_downloads.json`, `traffic-data/traffic_history.json`, and top-right repo `About`
     description) whenever the unified download count advances.
"""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import hashlib
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Set

CANONICAL_GITHUB_REPO = "SLMAgentsLab/SLMAgents"
BASE_REPO_ABOUT = (
    "Run 27 autonomous local AI agents 100% offline on standard CPUs "
    "(0 GPU, $0 API cost) — llama.cpp GGUF, INT4/INT8 ONNX, HSPNet CPU RAG, Text-to-SQL & MCP server."
)

_SUBSCRIBERS_LOCK = threading.Lock()
_SUBSCRIBER_QUEUES: Set["queue.Queue[Dict[str, Any]]"] = set()

_LIVE_GITHUB_LOCK = threading.Lock()
_LIVE_GITHUB_STATE: Dict[str, Any] = {
    "initialized": False,
    "source_daily_clones": {},
    "source_release_downloads": {},
    "total_clones": 0,
    "release_downloads": 0,
    "github_total": 0,
    "downloads_30d": 0,
    "downloads_24h": 0,
    "last_pushed_unified_total": 0,
}

_GH_WRITE_LOCK = threading.Lock()
_GH_WRITE_STATE: Dict[str, Any] = {
    "dirty": False,
    "worker_running": False,
    "latest_snapshot": None,
}

_POLLER_STARTED = False
_POLLER_START_LOCK = threading.Lock()


_LEGACY_REPO_SOURCE_ALIASES: Dict[str, str] = {
    "slmagentslab/slmagents": "src_ce18019ff1b7",
    "t00114218-stack/slmagents": "src_ce18019ff1b7",
    "slmagentslab/slmagentsportal": "src_1a26637c5cd9",
    "t00114218-stack/slmagentsportal": "src_1a26637c5cd9",
}


def is_slm_repo(full_name: str) -> bool:
    parts = [p.strip().lower() for p in str(full_name or "").split("/") if p.strip()]
    if len(parts) == 2 and parts[0] == parts[1]:
        return False
    repo_short = parts[-1] if parts else ""
    return "slm" in repo_short


def repo_source_id(full_name: str) -> str:
    raw = str(full_name or "").strip().lower()
    if raw.startswith("src_") and len(raw) == 16:
        return raw
    if raw in _LEGACY_REPO_SOURCE_ALIASES:
        return _LEGACY_REPO_SOURCE_ALIASES[raw]
    return "src_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _merge_daily_clones_map(
    existing: Dict[str, Dict[str, int]], incoming_list: List[Dict[str, Any]]
) -> Dict[str, Dict[str, int]]:
    merged = {
        str(k): {"count": int(v.get("count", 0)), "uniques": int(v.get("uniques", 0))}
        for k, v in (existing or {}).items()
        if isinstance(v, dict)
    }
    for row in incoming_list or []:
        ts = str((row or {}).get("timestamp") or "")
        day = ts[:10]
        if len(day) != 10:
            continue
        cnt = max(0, int((row or {}).get("count") or 0))
        uni = max(0, int((row or {}).get("uniques") or 0))
        prev = merged.get(day) or {"count": 0, "uniques": 0}
        merged[day] = {
            "count": max(int(prev.get("count", 0)), cnt),
            "uniques": max(int(prev.get("uniques", 0)), uni),
        }
    return dict(sorted(merged.items()))


def _gh_api_request(
    path: str,
    token: str = "",
    method: str = "GET",
    body: Optional[Dict[str, Any]] = None,
    timeout: int = 12,
) -> Any:
    headers: Dict[str, str] = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "SLMAgents-Realtime-Telemetry/2.1",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data_bytes = None
    if body is not None:
        data_bytes = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"https://api.github.com{path}", data=data_bytes, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def seed_live_github_state_from_history(gh_hist: Dict[str, Any]) -> None:
    if not isinstance(gh_hist, dict):
        return
    with _LIVE_GITHUB_LOCK:
        sdc = dict(_LIVE_GITHUB_STATE["source_daily_clones"])
        for sid, dmap in (gh_hist.get("source_daily_clones") or {}).items():
            if isinstance(dmap, dict):
                cur = dict(sdc.get(str(sid)) or {})
                for d_str, row in dmap.items():
                    if isinstance(row, dict) and len(str(d_str)) == 10:
                        prev = cur.get(str(d_str)) or {"count": 0, "uniques": 0}
                        cur[str(d_str)] = {
                            "count": max(int(prev.get("count", 0)), int(row.get("count", 0))),
                            "uniques": max(int(prev.get("uniques", 0)), int(row.get("uniques", 0))),
                        }
                sdc[str(sid)] = dict(sorted(cur.items()))
        srd = dict(_LIVE_GITHUB_STATE["source_release_downloads"])
        for sid, val in (gh_hist.get("source_release_downloads") or {}).items():
            srd[str(sid)] = max(int(srd.get(str(sid), 0)), int(val or 0))
        _LIVE_GITHUB_STATE["source_daily_clones"] = sdc
        _LIVE_GITHUB_STATE["source_release_downloads"] = srd
        _recompute_live_github_totals_locked()
        totals = gh_hist.get("totals") if isinstance(gh_hist.get("totals"), dict) else {}
        _LIVE_GITHUB_STATE["last_pushed_unified_total"] = max(
            int(_LIVE_GITHUB_STATE.get("last_pushed_unified_total") or 0),
            int(totals.get("unified_total_downloads") or 0),
        )
        _LIVE_GITHUB_STATE["initialized"] = True


def _recompute_live_github_totals_locked() -> None:
    sdc = _LIVE_GITHUB_STATE["source_daily_clones"]
    srd = _LIVE_GITHUB_STATE["source_release_downloads"]
    total_clones = sum(
        int(row.get("count", 0))
        for dm in sdc.values()
        if isinstance(dm, dict)
        for row in dm.values()
        if isinstance(row, dict)
    )
    rel_dl = sum(int(v or 0) for v in srd.values())
    today_u = dt.datetime.now(dt.timezone.utc).date()
    c30 = (today_u - dt.timedelta(days=30)).isoformat()
    c24 = (today_u - dt.timedelta(days=1)).isoformat()
    dl_30d = sum(
        int(row.get("count", 0))
        for dm in sdc.values()
        if isinstance(dm, dict)
        for d_str, row in dm.items()
        if isinstance(row, dict) and str(d_str) >= c30
    )
    dl_24h = sum(
        int(row.get("count", 0))
        for dm in sdc.values()
        if isinstance(dm, dict)
        for d_str, row in dm.items()
        if isinstance(row, dict) and str(d_str) >= c24
    )
    _LIVE_GITHUB_STATE["total_clones"] = total_clones
    _LIVE_GITHUB_STATE["release_downloads"] = rel_dl
    _LIVE_GITHUB_STATE["github_total"] = total_clones + rel_dl
    _LIVE_GITHUB_STATE["downloads_30d"] = dl_30d + rel_dl
    _LIVE_GITHUB_STATE["downloads_24h"] = dl_24h


def poll_live_github_clones_and_releases() -> Dict[str, Any]:
    """Polls live GitHub Traffic & Releases APIs using configured tokens if present."""
    if os.environ.get("SLM_OFFLINE") == "1":
        with _LIVE_GITHUB_LOCK:
            return dict(_LIVE_GITHUB_STATE)

    t_main = (os.environ.get("SLM_GITHUB_TRAFFIC_PAT") or os.environ.get("TRAFFIC_PAT") or "").strip()
    t_surya = (os.environ.get("SLM_SURYA_TRAFFIC_PAT") or os.environ.get("SURYAPRAKASH_PAT") or "").strip()
    tokens = [t for t in (t_main, t_surya) if t]
    if not tokens:
        with _LIVE_GITHUB_LOCK:
            return dict(_LIVE_GITHUB_STATE)

    slm_repos = [
        "SLMAgentsLab/SLMAgents",
        "SLMAgentsLab/SLMAgentsPortal",
        "SuryaprakashCV/SLMAgents",
        "SuryaprakashCV/SLM-RAG",
        "SuryaprakashCV/SLM---Orchestrator",
    ]

    from slm_harness.telemetry.ide_plugin_stats import split_github_release_downloads

    new_clones: Dict[str, List[Dict[str, Any]]] = {}
    new_rels: Dict[str, int] = {}
    for repo_name in slm_repos:
        sid = repo_source_id(repo_name)
        for tok in tokens:
            try:
                c_resp = _gh_api_request(f"/repos/{repo_name}/traffic/clones", token=tok, timeout=8)
                if isinstance(c_resp, dict) and isinstance(c_resp.get("clones"), list):
                    new_clones[sid] = c_resp["clones"]
                    break
            except Exception:
                pass
        try:
            rels = _gh_api_request(f"/repos/{repo_name}/releases?per_page=30", token=tokens[0], timeout=8)
            non_plug, _ = split_github_release_downloads(rels)
            new_rels[sid] = non_plug
        except Exception:
            pass

    with _LIVE_GITHUB_LOCK:
        sdc = dict(_LIVE_GITHUB_STATE["source_daily_clones"])
        for sid, clist in new_clones.items():
            sdc[sid] = _merge_daily_clones_map(sdc.get(sid) or {}, clist)
        srd = dict(_LIVE_GITHUB_STATE["source_release_downloads"])
        for sid, rcnt in new_rels.items():
            srd[sid] = max(int(srd.get(sid, 0)), int(rcnt))
        _LIVE_GITHUB_STATE["source_daily_clones"] = sdc
        _LIVE_GITHUB_STATE["source_release_downloads"] = srd
        _recompute_live_github_totals_locked()
        return dict(_LIVE_GITHUB_STATE)


def get_live_github_state() -> Dict[str, Any]:
    with _LIVE_GITHUB_LOCK:
        return dict(_LIVE_GITHUB_STATE)


def subscribe_downloads() -> "queue.Queue[Dict[str, Any]]":
    q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=16)
    with _SUBSCRIBERS_LOCK:
        _SUBSCRIBER_QUEUES.add(q)
    return q


def unsubscribe_downloads(q: "queue.Queue[Dict[str, Any]]") -> None:
    with _SUBSCRIBERS_LOCK:
        _SUBSCRIBER_QUEUES.discard(q)


def broadcast_downloads_snapshot(snapshot: Dict[str, Any]) -> None:
    if not isinstance(snapshot, dict):
        return
    with _SUBSCRIBERS_LOCK:
        targets = list(_SUBSCRIBER_QUEUES)
    for q in targets:
        try:
            while q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            q.put_nowait(snapshot)
        except Exception:
            pass

    # If unified total increased, schedule real-time GitHub badge & About write-through
    unified = int(snapshot.get("ecosystem_total_with_mirrors") or 0)
    with _LIVE_GITHUB_LOCK:
        prev_pushed = int(_LIVE_GITHUB_STATE.get("last_pushed_unified_total") or 0)
    if unified > prev_pushed > 0:
        schedule_github_badge_writethrough(snapshot)


def _put_github_tag_files(repo: str, tag_name: str, files_map: Dict[str, str], message: str, token: str) -> None:
    """
    Atomically updates files on `refs/tags/<tag_name>` via the GitHub Git Data API.
    Using a Git tag instead of `refs/heads/<branch>` serves the exact same
    `raw.githubusercontent.com/<repo>/traffic-data/<file>` URLs while preventing GitHub
    from showing yellow 'had recent pushes — Compare & pull request' branch banners.
    """
    parent_sha: Optional[str] = None
    base_tree_sha: Optional[str] = None
    tag_exists = False
    try:
        ref_obj = _gh_api_request(f"/repos/{repo}/git/ref/tags/{tag_name}", token=token, timeout=10)
        if isinstance(ref_obj, dict) and isinstance(ref_obj.get("object"), dict):
            parent_sha = str(ref_obj["object"].get("sha") or "") or None
            tag_exists = bool(parent_sha)
    except Exception:
        parent_sha = None

    if parent_sha:
        try:
            commit_obj = _gh_api_request(f"/repos/{repo}/git/commits/{parent_sha}", token=token, timeout=10)
            if isinstance(commit_obj, dict) and isinstance(commit_obj.get("tree"), dict):
                base_tree_sha = str(commit_obj["tree"].get("sha") or "") or None
        except Exception:
            base_tree_sha = None

    tree_entries = [
        {"path": rel_path, "mode": "100644", "type": "blob", "content": content_str}
        for rel_path, content_str in files_map.items()
    ]
    tree_body: Dict[str, Any] = {"tree": tree_entries}
    if base_tree_sha:
        tree_body["base_tree"] = base_tree_sha
    new_tree = _gh_api_request(f"/repos/{repo}/git/trees", token=token, method="POST", body=tree_body, timeout=15)
    if not isinstance(new_tree, dict) or not new_tree.get("sha"):
        return

    commit_body: Dict[str, Any] = {
        "message": message,
        "tree": new_tree["sha"],
        "parents": [parent_sha] if parent_sha else [],
    }
    new_commit = _gh_api_request(f"/repos/{repo}/git/commits", token=token, method="POST", body=commit_body, timeout=15)
    if not isinstance(new_commit, dict) or not new_commit.get("sha"):
        return

    if tag_exists:
        _gh_api_request(
            f"/repos/{repo}/git/refs/tags/{tag_name}",
            token=token,
            method="PATCH",
            body={"sha": new_commit["sha"], "force": True},
            timeout=12,
        )
    else:
        _gh_api_request(
            f"/repos/{repo}/git/refs",
            token=token,
            method="POST",
            body={"ref": f"refs/tags/{tag_name}", "sha": new_commit["sha"]},
            timeout=12,
        )


def _github_writethrough_worker() -> None:
    try:
        while True:
            time.sleep(8.0)
            with _GH_WRITE_LOCK:
                if not _GH_WRITE_STATE["dirty"]:
                    _GH_WRITE_STATE["worker_running"] = False
                    return
                _GH_WRITE_STATE["dirty"] = False
                snap = _GH_WRITE_STATE["latest_snapshot"]

            token = (os.environ.get("SLM_GITHUB_TRAFFIC_PAT") or os.environ.get("TRAFFIC_PAT") or "").strip()
            if not token or not isinstance(snap, dict) or os.environ.get("SLM_OFFLINE") == "1":
                continue

            unified = int(snap.get("ecosystem_total_with_mirrors") or 0)
            with _LIVE_GITHUB_LOCK:
                if unified <= int(_LIVE_GITHUB_STATE.get("last_pushed_unified_total") or 0):
                    continue

            try:
                # 1. Prepare badge_downloads.json + updated traffic_history.json for refs/tags/traffic-data
                badge_json = json.dumps(
                    {
                        "schemaVersion": 1,
                        "label": "Downloads",
                        "message": f"{unified:,}",
                        "color": "059669",
                    },
                    indent=2,
                ) + "\n"
                files_to_publish: Dict[str, str] = {"badge_downloads.json": badge_json}

                try:
                    cur_file = _gh_api_request(
                        f"/repos/{CANONICAL_GITHUB_REPO}/contents/traffic_history.json?ref=traffic-data",
                        token=token,
                        timeout=12,
                    )
                    if isinstance(cur_file, dict) and cur_file.get("content"):
                        hist_obj = json.loads(base64.b64decode(cur_file["content"]).decode("utf-8"))
                        if isinstance(hist_obj, dict):
                            hist_obj["updated_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                            hist_obj["refresh_cadence"] = "real-time"
                            totals = hist_obj.setdefault("totals", {})
                            totals["unified_total_downloads"] = max(int(totals.get("unified_total_downloads") or 0), unified)
                            if isinstance(snap.get("website_installers"), dict):
                                hist_obj["website_installers"] = snap["website_installers"]
                                totals["website_installers_total"] = int(snap["website_installers"].get("total_downloads") or 0)
                            if isinstance(snap.get("ide_plugins"), dict):
                                hist_obj["ide_plugins"] = snap["ide_plugins"]
                                totals["ide_plugins_total"] = max(
                                    int(totals.get("ide_plugins_total") or 0),
                                    int(snap["ide_plugins"].get("total_downloads") or 0),
                                )
                            if isinstance(snap.get("github"), dict):
                                totals["github_total"] = max(int(totals.get("github_total") or 0), int(snap["github"].get("total_downloads") or 0))
                                totals["total_clones"] = max(int(totals.get("total_clones") or 0), int(snap["github"].get("total_clones") or 0))
                            if isinstance(snap.get("huggingface"), dict):
                                totals["huggingface_all_time"] = max(int(totals.get("huggingface_all_time") or 0), int(snap["huggingface"].get("total_downloads") or 0))
                            if isinstance(snap.get("pypi"), dict) and isinstance(snap["pypi"].get("totals"), dict):
                                totals["pypi_with_mirrors"] = max(int(totals.get("pypi_with_mirrors") or 0), int(snap["pypi"]["totals"].get("with_mirrors") or 0))
                            try:
                                from slm_harness.telemetry.downloads_db import export_github_daily_clones_from_db

                                db_sdc = export_github_daily_clones_from_db()
                                if db_sdc:
                                    hist_obj["source_daily_clones"] = db_sdc
                            except Exception:
                                with _LIVE_GITHUB_LOCK:
                                    if _LIVE_GITHUB_STATE["source_daily_clones"]:
                                        hist_obj["source_daily_clones"] = _LIVE_GITHUB_STATE["source_daily_clones"]
                            files_to_publish["traffic_history.json"] = json.dumps(hist_obj, indent=2) + "\n"
                except Exception:
                    pass

                _put_github_tag_files(
                    repo=CANONICAL_GITHUB_REPO,
                    tag_name="traffic-data",
                    files_map=files_to_publish,
                    message=f"chore(telemetry): real-time download update ({unified:,})",
                    token=token,
                )

                # 3. Update top-right GitHub About description (only show count prefix when SLM_SHOW_PUBLIC_DOWNLOAD_COUNTS=1)
                show_public_dl = os.environ.get("SLM_SHOW_PUBLIC_DOWNLOAD_COUNTS", "0") == "1"
                about_text = f"📥 {unified:,} Downloads · {BASE_REPO_ABOUT}" if show_public_dl else BASE_REPO_ABOUT
                try:
                    _gh_api_request(
                        f"/repos/{CANONICAL_GITHUB_REPO}",
                        token=token,
                        method="PATCH",
                        body={"description": about_text},
                        timeout=10,
                    )
                except Exception:
                    pass

                with _LIVE_GITHUB_LOCK:
                    _LIVE_GITHUB_STATE["last_pushed_unified_total"] = max(
                        int(_LIVE_GITHUB_STATE.get("last_pushed_unified_total") or 0), unified
                    )
            except Exception:
                pass
    finally:
        with _GH_WRITE_LOCK:
            _GH_WRITE_STATE["worker_running"] = False


def schedule_github_badge_writethrough(snapshot: Dict[str, Any]) -> None:
    token = (os.environ.get("SLM_GITHUB_TRAFFIC_PAT") or os.environ.get("TRAFFIC_PAT") or "").strip()
    if not token or os.environ.get("SLM_OFFLINE") == "1":
        return
    with _GH_WRITE_LOCK:
        _GH_WRITE_STATE["latest_snapshot"] = snapshot
        _GH_WRITE_STATE["dirty"] = True
        if not _GH_WRITE_STATE["worker_running"]:
            _GH_WRITE_STATE["worker_running"] = True
            threading.Thread(target=_github_writethrough_worker, daemon=True, name="slm-gh-writethrough").start()


def ensure_realtime_poller_started(refresh_callback: Callable[[], Dict[str, Any]], interval_sec: float = 45.0) -> None:
    """Starts a single daemon thread that refreshes upstream registries every 45s and broadcasts any increase via SSE."""
    global _POLLER_STARTED
    if os.environ.get("SLM_OFFLINE") == "1" or os.environ.get("SLM_DISABLE_REALTIME_POLLER") == "1":
        return
    with _POLLER_START_LOCK:
        if _POLLER_STARTED:
            return
        _POLLER_STARTED = True

    def _loop() -> None:
        last_total = 0
        last_rev = 0
        try:
            from slm_harness.telemetry.downloads_db import get_dashboard_snapshot_from_db

            init_snap = get_dashboard_snapshot_from_db()
            last_total = int(init_snap.get("ecosystem_total_with_mirrors") or 0)
            last_rev = int(init_snap.get("db_revision") or 0)
            with _LIVE_GITHUB_LOCK:
                _LIVE_GITHUB_STATE["last_pushed_unified_total"] = max(
                    int(_LIVE_GITHUB_STATE.get("last_pushed_unified_total") or 0),
                    last_total,
                )
        except Exception:
            pass

        while True:
            try:
                snap = refresh_callback()
                if isinstance(snap, dict):
                    cur_total = int(snap.get("ecosystem_total_with_mirrors") or 0)
                    cur_rev = int(snap.get("db_revision") or 0)
                    if (cur_total > last_total or cur_rev > last_rev) and last_total > 0:
                        broadcast_downloads_snapshot(snap)
                    last_total = max(last_total, cur_total)
                    last_rev = max(last_rev, cur_rev)
            except Exception:
                pass
            time.sleep(interval_sec)

    threading.Thread(target=_loop, daemon=True, name="slm-realtime-downloads-poller").start()
