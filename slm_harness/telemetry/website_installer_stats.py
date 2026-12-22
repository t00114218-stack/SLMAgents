"""
Real-Time Website OS & Agent Installer Download Telemetry (`www.slmagents.ai`).

Tracks every installer download served from the SLMAgents website across all 30+ pages:
  1. macOS Standalone Suite (`GET /api/installers/download/macos-dmg`, `/macos`, `POST /api/installers/install-local`)
  2. Windows 10 / 11 Setup (`GET /api/installers/download/windows`)
  3. Linux Standalone AppImage (`GET /api/installers/download/linux`)
  4. Individual Agent + 10-Plane Harness OS Installers (`GET /api/installers/download/agent-macos`, `/agent-windows`, `/agent-linux`)

Uses an atomic per-`instance_id` session ledger (`sessions[instance_id]`) so that:
  - Daily syncs into GitHub `traffic-data/traffic_history.json` are 100% idempotent (zero double-counting).
  - Ephemeral container rebuilds/restarts on Hugging Face Spaces never reset or stall historical download counts.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional

DEFAULT_PORTAL_WEBSITE_STATS_URL = "https://www.slmagents.ai/api/stats/website-downloads"
DEFAULT_HF_TELEMETRY_DATASET = "slmagents/slm-website-telemetry"
DEFAULT_HF_TELEMETRY_FILENAME = "website_installer_downloads.json"

_PROCESS_INSTANCE_ID = uuid.uuid4().hex[:12]
_WEBSITE_COUNTER_LOCK = threading.Lock()
_CLOUD_SYNC_LOCK = threading.Lock()
_CLOUD_SYNC_STATE: Dict[str, Any] = {
    "hydrated": False,
    "last_pull_ts": 0.0,
    "dirty": False,
    "worker_running": False,
    "cached_remote_sessions": {},
}
_PROBE_UA_SUBSTRINGS = (
    "slmagents-check",
    "slmagents-daily-downloads-tracker",
    "slmagents-plugin-telemetry",
    "uptimerobot",
    "pingdom",
    "statuscake",
)


def _website_stats_path() -> str:
    override = (os.environ.get("SLM_WEBSITE_DOWNLOADS_FILE") or "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    preferred_dir = os.path.expanduser("~/.slm_harness")
    try:
        os.makedirs(preferred_dir, exist_ok=True)
        if os.access(preferred_dir, os.W_OK):
            return os.path.join(preferred_dir, "website_installer_downloads.json")
    except Exception:
        pass
    fallback_dir = os.path.join(tempfile.gettempdir(), "slm_harness")
    os.makedirs(fallback_dir, exist_ok=True)
    return os.path.join(fallback_dir, "website_installer_downloads.json")


def _empty_bucket() -> Dict[str, Any]:
    return {
        "macos_installer": 0,
        "windows_installer": 0,
        "linux_installer": 0,
        "agent_macos": 0,
        "agent_windows": 0,
        "agent_linux": 0,
        "by_agent": {},
        "by_page": {},
        "daily": {},
    }


def _sanitize_int_map(raw: Any) -> Dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, int] = {}
    for k, v in raw.items():
        key = str(k or "").strip()
        if not key:
            continue
        try:
            iv = max(0, int(v or 0))
        except (TypeError, ValueError):
            iv = 0
        if iv > 0:
            out[key] = iv
    return out


def _sanitize_bucket(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return _empty_bucket()
    return {
        "macos_installer": max(0, int(raw.get("macos_installer") or 0)),
        "windows_installer": max(0, int(raw.get("windows_installer") or 0)),
        "linux_installer": max(0, int(raw.get("linux_installer") or 0)),
        "agent_macos": max(0, int(raw.get("agent_macos") or 0)),
        "agent_windows": max(0, int(raw.get("agent_windows") or 0)),
        "agent_linux": max(0, int(raw.get("agent_linux") or 0)),
        "by_agent": _sanitize_int_map(raw.get("by_agent")),
        "by_page": _sanitize_int_map(raw.get("by_page")),
        "daily": _sanitize_int_map(raw.get("daily")),
    }


def _merge_two_buckets_max(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    sa = _sanitize_bucket(a)
    sb = _sanitize_bucket(b)
    merged: Dict[str, Any] = {
        "macos_installer": max(sa["macos_installer"], sb["macos_installer"]),
        "windows_installer": max(sa["windows_installer"], sb["windows_installer"]),
        "linux_installer": max(sa["linux_installer"], sb["linux_installer"]),
        "agent_macos": max(sa["agent_macos"], sb["agent_macos"]),
        "agent_windows": max(sa["agent_windows"], sb["agent_windows"]),
        "agent_linux": max(sa["agent_linux"], sb["agent_linux"]),
        "by_agent": {},
        "by_page": {},
        "daily": {},
    }
    for map_key in ("by_agent", "by_page", "daily"):
        keys = set(sa[map_key].keys()) | set(sb[map_key].keys())
        merged[map_key] = {
            k: max(int(sa[map_key].get(k, 0)), int(sb[map_key].get(k, 0)))
            for k in sorted(keys)
            if max(int(sa[map_key].get(k, 0)), int(sb[map_key].get(k, 0))) > 0
        }
    return merged


def _bucket_total(bucket: Dict[str, Any]) -> int:
    return sum(
        int(bucket.get(k) or 0)
        for k in ("macos_installer", "windows_installer", "linux_installer", "agent_macos", "agent_windows", "agent_linux")
    )


def merge_session_ledgers(*session_maps: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Idempotently merges per-`instance_id` download ledgers across restarts and daily syncs (omitting empty 0-count sessions)."""
    merged: Dict[str, Dict[str, Any]] = {}
    for smap in session_maps:
        if not isinstance(smap, dict):
            continue
        for inst_id, bucket in smap.items():
            iid = re.sub(r"[^a-zA-Z0-9_-]", "", str(inst_id or ""))[:40]
            if not iid or not isinstance(bucket, dict):
                continue
            clean_b = _sanitize_bucket(bucket)
            if iid in merged:
                merged[iid] = _merge_two_buckets_max(merged[iid], clean_b)
            elif _bucket_total(clean_b) > 0:
                merged[iid] = clean_b
    return {k: v for k, v in sorted(merged.items()) if _bucket_total(v) > 0}


def should_count_download_request(range_header: str = "", user_agent: str = "") -> bool:
    """
    Deduplicates multi-chunk HTTP Range requests and filters synthetic health-check probes.
    Counts full GET downloads and initial `Range: bytes=0-...` downloads (excluding tiny <=128B probes).
    """
    ua_low = (user_agent or "").strip().lower()
    if any(probe in ua_low for probe in _PROBE_UA_SUBSTRINGS):
        return False

    rng = (range_header or "").strip().lower()
    if not rng:
        return True
    if not rng.startswith("bytes="):
        return True
    spec = rng[len("bytes=") :].split(",", 1)[0].strip()
    if not spec.startswith("0-"):
        # Continuation chunk (e.g. bytes=65536-131071) — already counted on byte 0
        return False
    end_part = spec[2:].strip()
    if end_part.isdigit() and int(end_part) <= 127:
        # Tiny header probe (e.g. bytes=0-63)
        return False
    return True


def normalize_referer_page(referer: str) -> str:
    raw = (referer or "").strip()
    if not raw:
        return "direct"
    try:
        parsed = urllib.parse.urlparse(raw)
        path = (parsed.path or "/").strip()
        if path in ("", "/"):
            return "index.html"
        seg = path.rstrip("/").split("/")[-1]
        clean = re.sub(r"[^a-zA-Z0-9._-]", "", seg)[:48]
        return clean or "index.html"
    except Exception:
        return "direct"


def read_local_website_downloads() -> Dict[str, Any]:
    path = _website_stats_path()
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                inst_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(loaded.get("instance_id") or ""))[:40]
                if not inst_id:
                    inst_id = _PROCESS_INSTANCE_ID
                sessions = merge_session_ledgers(loaded.get("sessions"))
                return {
                    "instance_id": inst_id,
                    "sessions": sessions,
                    "updated_at": str(loaded.get("updated_at") or ""),
                }
        except Exception:
            pass

    return {
        "instance_id": _PROCESS_INSTANCE_ID,
        "sessions": {},
        "updated_at": "",
    }


def classify_installer_target(target_id: str, agent: str = "") -> Optional[str]:
    tid = (target_id or "").strip().lower()
    ag = (agent or "").strip().lower()
    if tid in ("agent-macos",) or (ag and tid == "macos"):
        return "agent_macos"
    if tid in ("agent-windows",) or (ag and tid == "windows"):
        return "agent_windows"
    if tid in ("agent-linux",) or (ag and tid == "linux"):
        return "agent_linux"
    if tid in ("macos-dmg", "macos", "install-local"):
        return "macos_installer"
    if tid in ("windows", "windows-exe"):
        return "windows_installer"
    if tid in ("linux", "linux-appimage"):
        return "linux_installer"
    return None


def _pull_hf_telemetry_sessions() -> Dict[str, Dict[str, Any]]:
    """Hydrates persisted website download sessions from private HF dataset store across Space container rebuilds & replicas."""
    if os.environ.get("SLM_OFFLINE") == "1":
        return {}
    token = (os.environ.get("SLM_TELEMETRY_HF_TOKEN") or "").strip()
    if not token:
        return {}
    repo_id = (os.environ.get("SLM_TELEMETRY_HF_DATASET") or DEFAULT_HF_TELEMETRY_DATASET).strip()
    try:
        from huggingface_hub import hf_hub_download

        local_f = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=DEFAULT_HF_TELEMETRY_FILENAME,
            token=token,
            force_download=True,
        )
        with open(local_f, "r", encoding="utf-8") as rf:
            payload = json.load(rf)
        if isinstance(payload, dict) and isinstance(payload.get("sessions"), dict):
            return merge_session_ledgers(payload["sessions"])
    except Exception:
        url = f"https://huggingface.co/datasets/{repo_id}/raw/main/{DEFAULT_HF_TELEMETRY_FILENAME}?t={int(time.time())}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "User-Agent": "SLMAgents-Telemetry-Store/2.1",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("sessions"), dict):
                return merge_session_ledgers(payload["sessions"])
        except Exception:
            pass
    return {}


def flush_hf_telemetry_now() -> bool:
    """Synchronously flushes merged website download sessions to the private HF dataset store (safe on SIGTERM shutdown)."""
    token = (os.environ.get("SLM_TELEMETRY_HF_TOKEN") or "").strip()
    if not token or os.environ.get("SLM_OFFLINE") == "1":
        return False
    repo_id = (os.environ.get("SLM_TELEMETRY_HF_DATASET") or DEFAULT_HF_TELEMETRY_DATASET).strip()
    try:
        from huggingface_hub import HfApi

        remote_sessions = _pull_hf_telemetry_sessions()
        local_state = read_local_website_downloads()
        merged = merge_session_ledgers(
            _CLOUD_SYNC_STATE.get("cached_remote_sessions"),
            remote_sessions,
            local_state.get("sessions"),
        )
        with _CLOUD_SYNC_LOCK:
            _CLOUD_SYNC_STATE["cached_remote_sessions"] = merged
            _CLOUD_SYNC_STATE["last_pull_ts"] = time.time()
            _CLOUD_SYNC_STATE["hydrated"] = True
        body = json.dumps(
            {
                "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "sessions": merged,
            },
            indent=2,
        ).encode("utf-8")
        HfApi(token=token).upload_file(
            path_or_fileobj=body,
            path_in_repo=DEFAULT_HF_TELEMETRY_FILENAME,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="chore(telemetry): persist live website installer download ledger",
        )
        return True
    except Exception:
        return False


def _flush_hf_telemetry_worker() -> None:
    """Flushes immediately on the first download (0.1s), then coalesces rapid follow-up bursts (1.5s)."""
    first_pass = True
    try:
        while True:
            time.sleep(0.1 if first_pass else 1.5)
            first_pass = False
            with _CLOUD_SYNC_LOCK:
                if not _CLOUD_SYNC_STATE["dirty"]:
                    _CLOUD_SYNC_STATE["worker_running"] = False
                    return
                _CLOUD_SYNC_STATE["dirty"] = False
            flush_hf_telemetry_now()
    finally:
        with _CLOUD_SYNC_LOCK:
            _CLOUD_SYNC_STATE["worker_running"] = False


def _schedule_hf_telemetry_flush() -> None:
    if not (os.environ.get("SLM_TELEMETRY_HF_TOKEN") or "").strip() or os.environ.get("SLM_OFFLINE") == "1":
        return
    with _CLOUD_SYNC_LOCK:
        _CLOUD_SYNC_STATE["dirty"] = True
        if not _CLOUD_SYNC_STATE["worker_running"]:
            _CLOUD_SYNC_STATE["worker_running"] = True
            threading.Thread(target=_flush_hf_telemetry_worker, daemon=True, name="slm-telemetry-flush").start()


def record_website_installer_download(
    target_id: str,
    agent: str = "",
    referer: str = "",
    range_header: str = "",
    user_agent: str = "",
) -> Optional[Dict[str, Any]]:
    """Atomically records a website OS or individual-agent installer download."""
    bucket_field = classify_installer_target(target_id, agent=agent)
    if not bucket_field:
        return None
    if not should_count_download_request(range_header=range_header, user_agent=user_agent):
        return None

    with _WEBSITE_COUNTER_LOCK:
        state = read_local_website_downloads()
        inst_id = state["instance_id"]
        sessions = state["sessions"]
        bucket = _sanitize_bucket(sessions.get(inst_id))

        bucket[bucket_field] = int(bucket.get(bucket_field) or 0) + 1

        if bucket_field.startswith("agent_"):
            clean_agent = re.sub(r"[^a-z0-9_-]", "", (agent or "harness").strip().lower())[:40] or "harness"
            by_agent = dict(bucket.get("by_agent") or {})
            by_agent[clean_agent] = int(by_agent.get(clean_agent) or 0) + 1
            bucket["by_agent"] = by_agent

        page_key = normalize_referer_page(referer)
        by_page = dict(bucket.get("by_page") or {})
        by_page[page_key] = int(by_page.get(page_key) or 0) + 1
        bucket["by_page"] = by_page

        today = dt.datetime.now(dt.timezone.utc).date().isoformat()
        daily = dict(bucket.get("daily") or {})
        daily[today] = int(daily.get(today) or 0) + 1
        bucket["daily"] = daily

        sessions[inst_id] = bucket
        state["sessions"] = sessions
        state["updated_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        path = _website_stats_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as wf:
            json.dump(state, wf, indent=2)
        os.replace(tmp_path, path)
    _schedule_hf_telemetry_flush()
    return state


def fetch_remote_portal_website_stats(
    url: str = DEFAULT_PORTAL_WEBSITE_STATS_URL,
    timeout: int = 10,
) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "SLMAgents-Daily-Downloads-Tracker/2.1",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict):
            return {"live": True, **data}
    except Exception:
        pass
    return {"live": False}


def _extract_sessions_from_stats_dict(stats_obj: Optional[Dict[str, Any]], fallback_key: str) -> Dict[str, Dict[str, Any]]:
    if not isinstance(stats_obj, dict):
        return {}
    if isinstance(stats_obj.get("sessions"), dict) and stats_obj["sessions"]:
        return merge_session_ledgers(stats_obj["sessions"])
    # Support legacy flat snapshot if sessions map was omitted
    legacy_total = sum(
        int(stats_obj.get(k) or 0)
        for k in ("macos_installer", "windows_installer", "linux_installer", "agent_macos", "agent_windows", "agent_linux")
    )
    if legacy_total > 0:
        return {fallback_key: _sanitize_bucket(stats_obj)}
    return {}


def collect_website_installer_download_stats(
    prev_stats: Optional[Dict[str, Any]] = None,
    include_local: bool = True,
    fetch_remote_portal: bool = False,
    remote_portal_url: str = DEFAULT_PORTAL_WEBSITE_STATS_URL,
) -> Dict[str, Any]:
    """
    Aggregates website OS & agent installer downloads across local disk, persisted
    `traffic_history.json` (`prev_stats`), and (when running from GitHub Actions) live `www.slmagents.ai`.
    """
    local_state = read_local_website_downloads() if include_local else {"instance_id": "", "sessions": {}, "updated_at": ""}
    prev_sessions = _extract_sessions_from_stats_dict(prev_stats, fallback_key="persisted_baseline")

    hf_store_sessions: Dict[str, Dict[str, Any]] = {}
    if include_local and (os.environ.get("SLM_TELEMETRY_HF_TOKEN") or "").strip() and os.environ.get("SLM_OFFLINE") != "1":
        now_ts = time.time()
        with _CLOUD_SYNC_LOCK:
            need_hydrate = (not _CLOUD_SYNC_STATE["hydrated"]) or (now_ts - float(_CLOUD_SYNC_STATE.get("last_pull_ts") or 0.0) > 15.0)
        if need_hydrate:
            pulled = _pull_hf_telemetry_sessions()
            with _CLOUD_SYNC_LOCK:
                _CLOUD_SYNC_STATE["cached_remote_sessions"] = merge_session_ledgers(
                    _CLOUD_SYNC_STATE.get("cached_remote_sessions"), pulled
                )
                _CLOUD_SYNC_STATE["hydrated"] = True
                _CLOUD_SYNC_STATE["last_pull_ts"] = now_ts
        with _CLOUD_SYNC_LOCK:
            hf_store_sessions = dict(_CLOUD_SYNC_STATE.get("cached_remote_sessions") or {})

    remote_live = False
    remote_sessions: Dict[str, Dict[str, Any]] = {}
    if fetch_remote_portal and os.environ.get("SLM_OFFLINE") != "1":
        remote_payload = fetch_remote_portal_website_stats(url=remote_portal_url)
        remote_live = bool(remote_payload.get("live"))
        remote_sessions = _extract_sessions_from_stats_dict(remote_payload, fallback_key="portal_remote")

    db_sessions: Dict[str, Dict[str, Any]] = {}
    if include_local and not (os.environ.get("SLM_WEBSITE_DOWNLOADS_FILE") or "").strip():
        try:
            from slm_harness.telemetry.downloads_db import get_website_installer_stats_from_db

            db_web = get_website_installer_stats_from_db()
            if isinstance(db_web.get("sessions"), dict):
                db_sessions = merge_session_ledgers(db_web["sessions"])
        except Exception:
            pass

    merged_sessions = merge_session_ledgers(
        prev_sessions,
        hf_store_sessions,
        remote_sessions,
        db_sessions,
        local_state.get("sessions"),
    )

    macos_suite = 0
    windows_suite = 0
    linux_suite = 0
    agent_mac = 0
    agent_win = 0
    agent_lin = 0
    by_agent: Dict[str, int] = {}
    by_page: Dict[str, int] = {}
    daily: Dict[str, int] = {}

    for bucket in merged_sessions.values():
        macos_suite += int(bucket.get("macos_installer") or 0)
        windows_suite += int(bucket.get("windows_installer") or 0)
        linux_suite += int(bucket.get("linux_installer") or 0)
        agent_mac += int(bucket.get("agent_macos") or 0)
        agent_win += int(bucket.get("agent_windows") or 0)
        agent_lin += int(bucket.get("agent_linux") or 0)
        for k, v in (bucket.get("by_agent") or {}).items():
            by_agent[k] = by_agent.get(k, 0) + int(v or 0)
        for k, v in (bucket.get("by_page") or {}).items():
            by_page[k] = by_page.get(k, 0) + int(v or 0)
        for d_str, v in (bucket.get("daily") or {}).items():
            daily[d_str] = daily.get(d_str, 0) + int(v or 0)

    agent_total = agent_mac + agent_win + agent_lin
    total_dl = macos_suite + windows_suite + linux_suite + agent_total

    today_utc = dt.datetime.now(dt.timezone.utc).date()
    c30 = (today_utc - dt.timedelta(days=30)).isoformat()
    c24 = (today_utc - dt.timedelta(days=1)).isoformat()
    dl_30d = sum(v for d_str, v in daily.items() if str(d_str) >= c30)
    dl_24h = sum(v for d_str, v in daily.items() if str(d_str) >= c24)

    channels: List[Dict[str, Any]] = [
        {
            "id": "macos-installer",
            "name": "macOS Standalone Installer",
            "slug": ".dmg / .command · Apple Silicon & Intel",
            "downloads": macos_suite,
            "url": "#os-installers",
        },
        {
            "id": "windows-installer",
            "name": "Windows 10 / 11 Setup",
            "slug": ".exe · 64-bit Portable Runtime",
            "downloads": windows_suite,
            "url": "#os-installers",
        },
        {
            "id": "linux-installer",
            "name": "Linux Standalone AppImage",
            "slug": ".AppImage · Ubuntu / Debian / Fedora",
            "downloads": linux_suite,
            "url": "#os-installers",
        },
        {
            "id": "agent-installers",
            "name": "Individual Agent + Harness Bundles",
            "slug": f"macOS ({agent_mac}) · Win ({agent_win}) · Linux ({agent_lin})",
            "downloads": agent_total,
            "url": "#os-installers",
        },
    ]

    return {
        "live": bool(include_local or remote_live or bool(prev_sessions)),
        "instance_id": local_state.get("instance_id") or "",
        "updated_at": local_state.get("updated_at") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_downloads": total_dl,
        "downloads_30d": dl_30d,
        "downloads_24h": dl_24h,
        "macos_installer": macos_suite,
        "windows_installer": windows_suite,
        "linux_installer": linux_suite,
        "agent_installers": agent_total,
        "agent_macos": agent_mac,
        "agent_windows": agent_win,
        "agent_linux": agent_lin,
        "by_agent": dict(sorted(by_agent.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_page": dict(sorted(by_page.items(), key=lambda kv: (-kv[1], kv[0]))),
        "daily": dict(sorted(daily.items())),
        "sessions": merged_sessions,
        "channels": channels,
    }
