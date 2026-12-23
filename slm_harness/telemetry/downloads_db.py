"""
Authoritative SQLite WAL Downloads Database (`downloads_telemetry.db`).

Stores all SLMAgents download counts in a relational SQLite WAL database and serves
all dashboard reads, SSE broadcasts, and installer/registry updates directly from the DB:
  - `ecosystem_summary`: Singleton authoritative counter row with strict monotonic high-water marks
  - `channel_items`: Per-package (PyPI), per-model (Hugging Face), per-channel (IDE & Website), and release rows
  - `github_daily_clones`: Cumulative UTC daily GitHub clone ledger by anonymized SLM repo source
  - `installer_session_ledgers`: Idempotent per-instance OS & 27-agent website installer buckets
  - `download_events`: Append-only event log for every installer and plugin download

Supports online `sqlite3.Connection.backup()` replication to and from the private Hugging Face
Dataset `slmagents/slm-website-telemetry` (`downloads_telemetry.db` + JSON mirror) so container
rebuilds on Hugging Face Spaces restore the exact SQLite database state with zero count regression.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_HF_TELEMETRY_DATASET = "slmagents/slm-website-telemetry"
DEFAULT_HF_DB_FILENAME = "downloads_telemetry.db"
DEFAULT_HF_JSON_MIRROR_FILENAME = "website_installer_downloads.json"
DEFAULT_TRAFFIC_HISTORY_URL = (
    "https://raw.githubusercontent.com/SLMAgentsLab/SLMAgents/traffic-data/traffic_history.json"
)
CANONICAL_GITHUB_REPO = "SLMAgentsLab/SLMAgents"

PYPI_PUBLISHED_PACKAGES: Tuple[str, ...] = (
    "slm-orchestrator",
    "slm-rag",
    "slm-summarizer",
    "slm-cli-agent",
    "slm-document-parser",
    "slm-code-interpreter",
    "slm-db-migration",
    "slm-sentence-pointer",
    "slm-text-to-sql",
    "slm-embeddings",
    "slm-math",
)

PYPI_BASELINE_SEED: Dict[str, Dict[str, int]] = {
    "slm-orchestrator": {"day": 82, "week": 103, "month": 116, "with_mirrors": 2809, "without_mirrors": 686},
    "slm-rag": {"day": 85, "week": 106, "month": 134, "with_mirrors": 2720, "without_mirrors": 722},
    "slm-summarizer": {"day": 74, "week": 84, "month": 97, "with_mirrors": 1382, "without_mirrors": 355},
    "slm-cli-agent": {"day": 82, "week": 92, "month": 119, "with_mirrors": 1200, "without_mirrors": 353},
    "slm-document-parser": {"day": 81, "week": 90, "month": 105, "with_mirrors": 1117, "without_mirrors": 294},
    "slm-db-migration": {"day": 84, "week": 90, "month": 102, "with_mirrors": 1074, "without_mirrors": 273},
    "slm-code-interpreter": {"day": 73, "week": 79, "month": 90, "with_mirrors": 1072, "without_mirrors": 268},
    "slm-math": {"day": 97, "week": 97, "month": 97, "with_mirrors": 338, "without_mirrors": 97},
    "slm-embeddings": {"day": 103, "week": 103, "month": 103, "with_mirrors": 330, "without_mirrors": 103},
    "slm-text-to-sql": {"day": 102, "week": 102, "month": 102, "with_mirrors": 329, "without_mirrors": 102},
    "slm-sentence-pointer": {"day": 95, "week": 95, "month": 95, "with_mirrors": 313, "without_mirrors": 95},
}

HF_BASELINE_SEED: Tuple[Dict[str, Any], ...] = (
    {"id": "slmagents/SLMAgents-Text2SQL-R1-1.5B-GGUF", "downloads": 349, "downloads_30d": 349, "likes": 1},
    {"id": "slmagents/SLMAgents-Text2SQL-R1-1.5B", "downloads": 54, "downloads_30d": 54, "likes": 1},
    {"id": "slmagents/SLMAgents-Text2SQL-R1-1.5B-ONNX", "downloads": 49, "downloads_30d": 30, "likes": 1},
    {"id": "slmagents/SLMAgents-Text2SQL-R1-1.5B-MLX-8bit", "downloads": 35, "downloads_30d": 35, "likes": 1},
    {"id": "slmagents/slm-hspnet-sentence-pointer", "downloads": 0, "downloads_30d": 0, "likes": 0},
    {"id": "slmagents/slm-hspnet-sentence-pointer-gguf", "downloads": 0, "downloads_30d": 0, "likes": 0},
    {"id": "slmagents/slm-hspnet-sentence-pointer-mlx-8bit", "downloads": 0, "downloads_30d": 0, "likes": 0},
    {"id": "slmagents/slm-hspnet-sentence-pointer-onnx", "downloads": 0, "downloads_30d": 0, "likes": 0},
    {"id": "slmagents/slm-hspnet-sentence-pointer-onnx-fp16", "downloads": 0, "downloads_30d": 0, "likes": 0},
)

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS ecosystem_summary (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    total_downloads INTEGER NOT NULL DEFAULT 0,
    total_without_mirrors INTEGER NOT NULL DEFAULT 0,
    downloads_30d INTEGER NOT NULL DEFAULT 0,
    downloads_7d INTEGER NOT NULL DEFAULT 0,
    downloads_24h INTEGER NOT NULL DEFAULT 0,
    pypi_with_mirrors INTEGER NOT NULL DEFAULT 0,
    pypi_without_mirrors INTEGER NOT NULL DEFAULT 0,
    pypi_30d INTEGER NOT NULL DEFAULT 0,
    pypi_7d INTEGER NOT NULL DEFAULT 0,
    pypi_24h INTEGER NOT NULL DEFAULT 0,
    huggingface_total INTEGER NOT NULL DEFAULT 0,
    huggingface_30d INTEGER NOT NULL DEFAULT 0,
    github_total INTEGER NOT NULL DEFAULT 0,
    github_clones INTEGER NOT NULL DEFAULT 0,
    github_releases INTEGER NOT NULL DEFAULT 0,
    github_30d INTEGER NOT NULL DEFAULT 0,
    github_24h INTEGER NOT NULL DEFAULT 0,
    ide_plugins_total INTEGER NOT NULL DEFAULT 0,
    ide_plugins_30d INTEGER NOT NULL DEFAULT 0,
    ide_plugins_24h INTEGER NOT NULL DEFAULT 0,
    website_installers_total INTEGER NOT NULL DEFAULT 0,
    website_installers_30d INTEGER NOT NULL DEFAULT 0,
    website_installers_24h INTEGER NOT NULL DEFAULT 0,
    revision INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS channel_items (
    channel TEXT NOT NULL,
    item_key TEXT NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    total_count INTEGER NOT NULL DEFAULT 0,
    alt_total_count INTEGER NOT NULL DEFAULT 0,
    count_30d INTEGER NOT NULL DEFAULT 0,
    count_7d INTEGER NOT NULL DEFAULT 0,
    count_24h INTEGER NOT NULL DEFAULT 0,
    is_live INTEGER NOT NULL DEFAULT 1,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (channel, item_key)
);

CREATE TABLE IF NOT EXISTS github_daily_clones (
    source_id TEXT NOT NULL,
    day_utc TEXT NOT NULL,
    clone_count INTEGER NOT NULL DEFAULT 0,
    unique_cloners INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (source_id, day_utc)
);

CREATE TABLE IF NOT EXISTS installer_session_ledgers (
    instance_id TEXT PRIMARY KEY,
    macos_installer INTEGER NOT NULL DEFAULT 0,
    windows_installer INTEGER NOT NULL DEFAULT 0,
    linux_installer INTEGER NOT NULL DEFAULT 0,
    agent_macos INTEGER NOT NULL DEFAULT 0,
    agent_windows INTEGER NOT NULL DEFAULT 0,
    agent_linux INTEGER NOT NULL DEFAULT 0,
    by_agent_json TEXT NOT NULL DEFAULT '{}',
    by_page_json TEXT NOT NULL DEFAULT '{}',
    daily_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS download_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_uid TEXT NOT NULL UNIQUE,
    instance_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    target_key TEXT NOT NULL,
    agent_slug TEXT NOT NULL DEFAULT '',
    referer_page TEXT NOT NULL DEFAULT 'direct',
    day_utc TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_download_events_day ON download_events(day_utc);
CREATE INDEX IF NOT EXISTS idx_download_events_channel ON download_events(channel, target_key);
"""

_PROCESS_INSTANCE_ID = uuid.uuid4().hex[:12]
_DB_WRITE_LOCK = threading.RLock()
_DB_INIT_MAP: Dict[str, bool] = {}
_CLOUD_DB_LOCK = threading.Lock()
_CLOUD_DB_STATE: Dict[str, Any] = {
    "dirty": False,
    "worker_running": False,
    "last_cloud_pull_ts": 0.0,
    "last_upstream_sync_ts": 0.0,
}


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_writable_dir(dir_path: str) -> bool:
    try:
        os.makedirs(dir_path, exist_ok=True)
        if not os.access(dir_path, os.W_OK):
            return False
        probe = os.path.join(dir_path, f".slm_write_probe_{os.getpid()}")
        with open(probe, "w", encoding="utf-8") as pf:
            pf.write("ok")
        os.remove(probe)
        return True
    except Exception:
        return False


def resolve_downloads_db_path() -> str:
    """Resolves a verified writable SQLite DB path across macOS, Linux, Windows, and HF Space Docker."""
    override = (os.environ.get("SLM_DOWNLOADS_DB_PATH") or "").strip()
    if override:
        full = os.path.abspath(os.path.expanduser(override))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        return full

    # 1. Persistent Hugging Face Spaces /data mount if available
    if os.path.isdir("/data") and _is_writable_dir("/data/slm_harness"):
        return "/data/slm_harness/downloads_telemetry.db"

    # 2. Local developer home ~/.slm_harness
    home_dir = os.path.expanduser("~/.slm_harness")
    if _is_writable_dir(home_dir):
        return os.path.join(home_dir, "downloads_telemetry.db")

    # 3. Unprivileged container fallback (/tmp/slm_harness)
    tmp_dir = os.path.join(tempfile.gettempdir(), "slm_harness")
    os.makedirs(tmp_dir, exist_ok=True)
    return os.path.join(tmp_dir, "downloads_telemetry.db")


def _connect_db(db_path: Optional[str] = None) -> sqlite3.Connection:
    target = db_path or resolve_downloads_db_path()
    os.makedirs(os.path.dirname(target), exist_ok=True)
    conn = sqlite3.connect(target, timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


_LEGACY_REPO_SOURCE_ALIASES: Dict[str, str] = {
    "slmagentslab/slmagents": "src_ce18019ff1b7",
    "t00114218-stack/slmagents": "src_ce18019ff1b7",
    "slmagentslab/slmagentsportal": "src_1a26637c5cd9",
    "t00114218-stack/slmagentsportal": "src_1a26637c5cd9",
}


def _repo_source_id(full_name: str) -> str:
    raw = str(full_name or "").strip().lower()
    if raw.startswith("src_") and len(raw) == 16:
        return raw
    if raw in _LEGACY_REPO_SOURCE_ALIASES:
        return _LEGACY_REPO_SOURCE_ALIASES[raw]
    return "src_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _is_slm_repo(full_name: str) -> bool:
    parts = [p.strip().lower() for p in str(full_name or "").split("/") if p.strip()]
    if len(parts) == 2 and parts[0] == parts[1]:
        # Exclude GitHub profile README repository (e.g. SLMAgentsLab/SLMAgentsLab)
        return False
    short = parts[-1] if parts else ""
    return "slm" in short


def _safe_json_dict(raw: Any) -> Dict[str, int]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return {}
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, int] = {}
    for k, v in raw.items():
        ks = str(k or "").strip()
        if not ks:
            continue
        try:
            iv = max(0, int(v or 0))
        except (TypeError, ValueError):
            iv = 0
        if iv > 0:
            out[ks] = iv
    return out


def _merge_int_maps_max(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, int]:
    keys = set(a.keys()) | set(b.keys())
    return {
        k: max(int(a.get(k, 0)), int(b.get(k, 0)))
        for k in sorted(keys)
        if max(int(a.get(k, 0)), int(b.get(k, 0))) > 0
    }


def _upsert_session_ledger_row_locked(conn: sqlite3.Connection, instance_id: str, bucket: Dict[str, Any], now_iso: str) -> None:
    iid = re.sub(r"[^a-zA-Z0-9_-]", "", str(instance_id or ""))[:40]
    if not iid or not isinstance(bucket, dict):
        return
    mac = max(0, int(bucket.get("macos_installer") or 0))
    win = max(0, int(bucket.get("windows_installer") or 0))
    lin = max(0, int(bucket.get("linux_installer") or 0))
    amac = max(0, int(bucket.get("agent_macos") or 0))
    awin = max(0, int(bucket.get("agent_windows") or 0))
    alin = max(0, int(bucket.get("agent_linux") or 0))
    if (mac + win + lin + amac + awin + alin) <= 0:
        return

    in_agent = _safe_json_dict(bucket.get("by_agent") if "by_agent" in bucket else bucket.get("by_agent_json"))
    in_page = _safe_json_dict(bucket.get("by_page") if "by_page" in bucket else bucket.get("by_page_json"))
    in_daily = _safe_json_dict(bucket.get("daily") if "daily" in bucket else bucket.get("daily_json"))

    cur = conn.execute(
        "SELECT * FROM installer_session_ledgers WHERE instance_id = ?",
        (iid,),
    ).fetchone()
    if cur is None:
        conn.execute(
            """
            INSERT INTO installer_session_ledgers (
                instance_id, macos_installer, windows_installer, linux_installer,
                agent_macos, agent_windows, agent_linux,
                by_agent_json, by_page_json, daily_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                iid,
                mac,
                win,
                lin,
                amac,
                awin,
                alin,
                json.dumps(in_agent, sort_keys=True),
                json.dumps(in_page, sort_keys=True),
                json.dumps(in_daily, sort_keys=True),
                now_iso,
            ),
        )
    else:
        m_agent = _merge_int_maps_max(_safe_json_dict(cur["by_agent_json"]), in_agent)
        m_page = _merge_int_maps_max(_safe_json_dict(cur["by_page_json"]), in_page)
        m_daily = _merge_int_maps_max(_safe_json_dict(cur["daily_json"]), in_daily)
        conn.execute(
            """
            UPDATE installer_session_ledgers
               SET macos_installer = MAX(macos_installer, ?),
                   windows_installer = MAX(windows_installer, ?),
                   linux_installer = MAX(linux_installer, ?),
                   agent_macos = MAX(agent_macos, ?),
                   agent_windows = MAX(agent_windows, ?),
                   agent_linux = MAX(agent_linux, ?),
                   by_agent_json = ?,
                   by_page_json = ?,
                   daily_json = ?,
                   updated_at = ?
             WHERE instance_id = ?
            """,
            (
                mac,
                win,
                lin,
                amac,
                awin,
                alin,
                json.dumps(m_agent, sort_keys=True),
                json.dumps(m_page, sort_keys=True),
                json.dumps(m_daily, sort_keys=True),
                now_iso,
                iid,
            ),
        )


def _recompute_summary_locked(conn: sqlite3.Connection, now_iso: Optional[str] = None, bump_revision: bool = False) -> bool:
    """Recomputes `channel_items` website rollups and `ecosystem_summary` inside an active write transaction.
    Returns True if any metric in `ecosystem_summary` changed.
    """
    ts = now_iso or _utc_now_iso()
    today_utc = dt.datetime.now(dt.timezone.utc).date()
    c30 = (today_utc - dt.timedelta(days=30)).isoformat()
    c24 = (today_utc - dt.timedelta(days=1)).isoformat()

    # 1. Website installer rollups from `installer_session_ledgers`
    ledgers = conn.execute("SELECT * FROM installer_session_ledgers").fetchall()
    w_mac = sum(int(r["macos_installer"]) for r in ledgers)
    w_win = sum(int(r["windows_installer"]) for r in ledgers)
    w_lin = sum(int(r["linux_installer"]) for r in ledgers)
    w_amac = sum(int(r["agent_macos"]) for r in ledgers)
    w_awin = sum(int(r["agent_windows"]) for r in ledgers)
    w_alin = sum(int(r["agent_linux"]) for r in ledgers)
    w_daily: Dict[str, int] = {}
    for r in ledgers:
        for d_str, cnt in _safe_json_dict(r["daily_json"]).items():
            w_daily[d_str] = w_daily.get(d_str, 0) + int(cnt)

    web_total_raw = w_mac + w_win + w_lin + w_amac + w_awin + w_alin
    web_30d_raw = sum(v for d, v in w_daily.items() if str(d) >= c30)
    web_24h_raw = sum(v for d, v in w_daily.items() if str(d) >= c24)

    for ikey, label, cnt in (
        ("macos_installer", "macOS Standalone Installer", w_mac),
        ("windows_installer", "Windows 10 / 11 Setup", w_win),
        ("linux_installer", "Linux Standalone AppImage", w_lin),
        ("agent_macos", "Individual Agent Bundle (macOS)", w_amac),
        ("agent_windows", "Individual Agent Bundle (Windows)", w_awin),
        ("agent_linux", "Individual Agent Bundle (Linux)", w_alin),
    ):
        conn.execute(
            """
            INSERT INTO channel_items (channel, item_key, display_name, total_count, is_live, updated_at)
            VALUES ('website_installer', ?, ?, ?, 1, ?)
            ON CONFLICT(channel, item_key) DO UPDATE SET
                display_name = excluded.display_name,
                total_count = MAX(channel_items.total_count, excluded.total_count),
                updated_at = excluded.updated_at
            """,
            (ikey, label, cnt, ts),
        )

    web_items_sum = int(
        conn.execute(
            "SELECT COALESCE(SUM(total_count), 0) FROM channel_items WHERE channel = 'website_installer'"
        ).fetchone()[0]
    )
    web_total = max(web_total_raw, web_items_sum)

    # 2. PyPI rollups from `channel_items`
    pypi_row = conn.execute(
        """
        SELECT COALESCE(SUM(total_count), 0) AS wm,
               COALESCE(SUM(alt_total_count), 0) AS wo,
               COALESCE(SUM(count_30d), 0) AS m30,
               COALESCE(SUM(count_7d), 0) AS w7,
               COALESCE(SUM(count_24h), 0) AS d24
          FROM channel_items
         WHERE channel = 'pypi'
        """
    ).fetchone()
    pypi_wm = int(pypi_row["wm"])
    pypi_wo = int(pypi_row["wo"])
    pypi_30d = int(pypi_row["m30"])
    pypi_7d = int(pypi_row["w7"])
    pypi_24h = int(pypi_row["d24"])

    # 3. Hugging Face rollups from `channel_items`
    hf_row = conn.execute(
        """
        SELECT COALESCE(SUM(total_count), 0) AS tot,
               COALESCE(SUM(count_30d), 0) AS m30
          FROM channel_items
         WHERE channel = 'huggingface'
        """
    ).fetchone()
    hf_tot = int(hf_row["tot"])
    hf_30d = int(hf_row["m30"])

    # 4. GitHub rollups from `github_daily_clones` + `channel_items` ('github_source_release')
    gh_clones_all = int(
        conn.execute("SELECT COALESCE(SUM(clone_count), 0) FROM github_daily_clones").fetchone()[0]
    )
    gh_clones_30d = int(
        conn.execute(
            "SELECT COALESCE(SUM(clone_count), 0) FROM github_daily_clones WHERE day_utc >= ?",
            (c30,),
        ).fetchone()[0]
    )
    gh_clones_24h = int(
        conn.execute(
            "SELECT COALESCE(SUM(clone_count), 0) FROM github_daily_clones WHERE day_utc >= ?",
            (c24,),
        ).fetchone()[0]
    )
    if gh_clones_24h == 0 and gh_clones_all > 0:
        # GitHub Traffic API publishes daily UTC clone buckets asynchronously (~24h lag);
        # use the latest published bucket if it falls within the past 48 hours.
        c48 = (today_utc - dt.timedelta(days=2)).isoformat()
        latest_gh_day = conn.execute("SELECT MAX(day_utc) FROM github_daily_clones").fetchone()[0]
        if latest_gh_day and str(latest_gh_day) >= c48:
            gh_clones_24h = int(
                conn.execute(
                    "SELECT COALESCE(SUM(clone_count), 0) FROM github_daily_clones WHERE day_utc = ?",
                    (str(latest_gh_day),),
                ).fetchone()[0]
            )
    gh_rels = int(
        conn.execute(
            "SELECT COALESCE(SUM(total_count), 0) FROM channel_items WHERE channel = 'github_source_release'"
        ).fetchone()[0]
    )

    # 5. IDE plugin rollups from `channel_items` ('ide_plugin')
    ide_rows = {
        str(r["item_key"]): r
        for r in conn.execute("SELECT * FROM channel_items WHERE channel = 'ide_plugin'").fetchall()
    }
    ide_ovsx = int(ide_rows["open_vsx_antigravity"]["total_count"]) if "open_vsx_antigravity" in ide_rows else 0
    ide_vsce_raw = int(ide_rows["vscode_marketplace"]["total_count"]) if "vscode_marketplace" in ide_rows else 0
    ide_verified_act = int(ide_rows["verified_ide_activations"]["total_count"]) if "verified_ide_activations" in ide_rows else 0
    ide_vsce = max(ide_vsce_raw, ide_verified_act)
    ide_ghrel = int(ide_rows["github_releases"]["total_count"]) if "github_releases" in ide_rows else 0
    ide_d_vsix = int(ide_rows["direct_vscode_vsix"]["total_count"]) if "direct_vscode_vsix" in ide_rows else 0
    ide_d_agy = int(ide_rows["direct_antigravity_plugin"]["total_count"]) if "direct_antigravity_plugin" in ide_rows else 0
    ide_direct_portal = max(
        int(ide_rows["direct_portal"]["total_count"]) if "direct_portal" in ide_rows else 0,
        ide_d_vsix + ide_d_agy,
    )
    ide_tot = ide_ovsx + ide_vsce + ide_ghrel + ide_direct_portal
    ide_24h = int(
        conn.execute(
            "SELECT COUNT(*) FROM download_events WHERE channel = 'ide_plugin' AND day_utc >= ?",
            (c24,),
        ).fetchone()[0]
    )
    ide_30d = ide_ovsx + ide_vsce + ide_ghrel + int(
        conn.execute(
            "SELECT COUNT(*) FROM download_events WHERE channel = 'ide_plugin' AND day_utc >= ?",
            (c30,),
        ).fetchone()[0]
    )

    prev = conn.execute("SELECT * FROM ecosystem_summary WHERE id = 1").fetchone()
    prev_pypi_wm = int(prev["pypi_with_mirrors"]) if prev else 0
    prev_pypi_wo = int(prev["pypi_without_mirrors"]) if prev else 0
    prev_hf_tot = int(prev["huggingface_total"]) if prev else 0
    prev_gh_clones = int(prev["github_clones"]) if prev else 0
    prev_gh_rels = int(prev["github_releases"]) if prev else 0
    prev_gh_tot = int(prev["github_total"]) if prev else 0
    prev_ide_tot = int(prev["ide_plugins_total"]) if prev else 0
    prev_web_tot = int(prev["website_installers_total"]) if prev else 0
    prev_total = int(prev["total_downloads"]) if prev else 0
    prev_total_wo = int(prev["total_without_mirrors"]) if prev else 0
    prev_rev = int(prev["revision"]) if prev else 0

    final_pypi_wm = max(prev_pypi_wm, pypi_wm)
    final_pypi_wo = max(prev_pypi_wo, pypi_wo)
    final_hf_tot = max(prev_hf_tot, hf_tot)
    final_gh_clones = max(prev_gh_clones, gh_clones_all)
    final_gh_rels = max(prev_gh_rels, gh_rels)
    final_gh_tot = max(prev_gh_tot, final_gh_clones + final_gh_rels)
    final_gh_30d = gh_clones_30d + final_gh_rels if gh_clones_all > 0 else (int(prev["github_30d"]) if prev else final_gh_tot)
    final_gh_24h = gh_clones_24h if gh_clones_all > 0 else (int(prev["github_24h"]) if prev else 0)
    final_ide_tot = max(prev_ide_tot, ide_tot)
    final_web_tot = max(prev_web_tot, web_total)
    final_web_30d = max(web_30d_raw, final_web_tot if not w_daily else web_30d_raw)
    final_web_24h = web_24h_raw

    final_total = max(
        prev_total,
        final_pypi_wm + final_hf_tot + final_gh_tot + final_ide_tot + final_web_tot,
    )
    final_total_wo = max(
        prev_total_wo,
        final_pypi_wo + final_hf_tot + final_gh_tot + final_ide_tot + final_web_tot,
    )
    final_30d = pypi_30d + hf_30d + final_gh_30d + ide_30d + final_web_30d
    final_7d = pypi_7d
    final_24h = pypi_24h + final_gh_24h + ide_24h + final_web_24h

    changed = (
        prev is None
        or final_total != prev_total
        or final_web_tot != prev_web_tot
        or final_gh_tot != prev_gh_tot
        or final_hf_tot != prev_hf_tot
        or final_pypi_wm != prev_pypi_wm
        or final_ide_tot != prev_ide_tot
    )
    next_rev = prev_rev + (1 if (changed or bump_revision) else 0)
    if next_rev <= 0:
        next_rev = 1

    conn.execute(
        """
        INSERT INTO ecosystem_summary (
            id, total_downloads, total_without_mirrors, downloads_30d, downloads_7d, downloads_24h,
            pypi_with_mirrors, pypi_without_mirrors, pypi_30d, pypi_7d, pypi_24h,
            huggingface_total, huggingface_30d,
            github_total, github_clones, github_releases, github_30d, github_24h,
            ide_plugins_total, ide_plugins_30d, ide_plugins_24h,
            website_installers_total, website_installers_30d, website_installers_24h,
            revision, updated_at
        ) VALUES (
            1, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?
        )
        ON CONFLICT(id) DO UPDATE SET
            total_downloads = excluded.total_downloads,
            total_without_mirrors = excluded.total_without_mirrors,
            downloads_30d = excluded.downloads_30d,
            downloads_7d = excluded.downloads_7d,
            downloads_24h = excluded.downloads_24h,
            pypi_with_mirrors = excluded.pypi_with_mirrors,
            pypi_without_mirrors = excluded.pypi_without_mirrors,
            pypi_30d = excluded.pypi_30d,
            pypi_7d = excluded.pypi_7d,
            pypi_24h = excluded.pypi_24h,
            huggingface_total = excluded.huggingface_total,
            huggingface_30d = excluded.huggingface_30d,
            github_total = excluded.github_total,
            github_clones = excluded.github_clones,
            github_releases = excluded.github_releases,
            github_30d = excluded.github_30d,
            github_24h = excluded.github_24h,
            ide_plugins_total = excluded.ide_plugins_total,
            ide_plugins_30d = excluded.ide_plugins_30d,
            ide_plugins_24h = excluded.ide_plugins_24h,
            website_installers_total = excluded.website_installers_total,
            website_installers_30d = excluded.website_installers_30d,
            website_installers_24h = excluded.website_installers_24h,
            revision = excluded.revision,
            updated_at = excluded.updated_at
        """,
        (
            final_total,
            final_total_wo,
            final_30d,
            final_7d,
            final_24h,
            final_pypi_wm,
            final_pypi_wo,
            pypi_30d,
            pypi_7d,
            pypi_24h,
            final_hf_tot,
            hf_30d,
            final_gh_tot,
            final_gh_clones,
            final_gh_rels,
            final_gh_30d,
            final_gh_24h,
            final_ide_tot,
            ide_30d,
            ide_24h,
            final_web_tot,
            final_web_30d,
            final_web_24h,
            next_rev,
            ts,
        ),
    )
    return changed


def _merge_external_sqlite_db_locked(dest_conn: sqlite3.Connection, src_db_path: str, now_iso: str) -> None:
    """Monotonically merges all rows from a remote cloud SQLite `.db` snapshot into `dest_conn`."""
    if not os.path.isfile(src_db_path) or os.path.getsize(src_db_path) < 1024:
        return
    src = sqlite3.connect(src_db_path, timeout=5.0)
    src.row_factory = sqlite3.Row
    try:
        tables = {
            str(r[0])
            for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "channel_items" in tables:
            for r in src.execute("SELECT * FROM channel_items").fetchall():
                dest_conn.execute(
                    """
                    INSERT INTO channel_items (
                        channel, item_key, display_name, total_count, alt_total_count,
                        count_30d, count_7d, count_24h, is_live, metadata_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(channel, item_key) DO UPDATE SET
                        display_name = CASE WHEN excluded.display_name != '' THEN excluded.display_name ELSE channel_items.display_name END,
                        total_count = MAX(channel_items.total_count, excluded.total_count),
                        alt_total_count = MAX(channel_items.alt_total_count, excluded.alt_total_count),
                        count_30d = CASE WHEN excluded.total_count >= channel_items.total_count THEN excluded.count_30d ELSE channel_items.count_30d END,
                        count_7d = CASE WHEN excluded.total_count >= channel_items.total_count THEN excluded.count_7d ELSE channel_items.count_7d END,
                        count_24h = CASE WHEN excluded.total_count >= channel_items.total_count THEN excluded.count_24h ELSE channel_items.count_24h END,
                        is_live = MAX(channel_items.is_live, excluded.is_live),
                        metadata_json = CASE WHEN excluded.metadata_json != '{}' THEN excluded.metadata_json ELSE channel_items.metadata_json END,
                        updated_at = excluded.updated_at
                    """,
                    (
                        r["channel"],
                        r["item_key"],
                        r["display_name"],
                        int(r["total_count"]),
                        int(r["alt_total_count"]),
                        int(r["count_30d"]),
                        int(r["count_7d"]),
                        int(r["count_24h"]),
                        int(r["is_live"]),
                        r["metadata_json"],
                        r["updated_at"] or now_iso,
                    ),
                )

        if "github_daily_clones" in tables:
            for r in src.execute("SELECT * FROM github_daily_clones").fetchall():
                dest_conn.execute(
                    """
                    INSERT INTO github_daily_clones (source_id, day_utc, clone_count, unique_cloners, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(source_id, day_utc) DO UPDATE SET
                        clone_count = MAX(github_daily_clones.clone_count, excluded.clone_count),
                        unique_cloners = MAX(github_daily_clones.unique_cloners, excluded.unique_cloners),
                        updated_at = excluded.updated_at
                    """,
                    (
                        r["source_id"],
                        r["day_utc"],
                        int(r["clone_count"]),
                        int(r["unique_cloners"]),
                        r["updated_at"] or now_iso,
                    ),
                )

        if "installer_session_ledgers" in tables:
            for r in src.execute("SELECT * FROM installer_session_ledgers").fetchall():
                _upsert_session_ledger_row_locked(dest_conn, str(r["instance_id"]), dict(r), now_iso)

        if "download_events" in tables:
            for r in src.execute("SELECT * FROM download_events").fetchall():
                dest_conn.execute(
                    """
                    INSERT OR IGNORE INTO download_events (
                        event_uid, instance_id, channel, target_key, agent_slug, referer_page, day_utc, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r["event_uid"],
                        r["instance_id"],
                        r["channel"],
                        r["target_key"],
                        r["agent_slug"],
                        r["referer_page"],
                        r["day_utc"],
                        r["created_at"],
                    ),
                )

        if "ecosystem_summary" in tables:
            s_row = src.execute("SELECT * FROM ecosystem_summary WHERE id = 1").fetchone()
            if s_row is not None:
                cur_s = dest_conn.execute("SELECT * FROM ecosystem_summary WHERE id = 1").fetchone()
                if cur_s is None:
                    dest_conn.execute(
                        "INSERT INTO ecosystem_summary (id, total_downloads, total_without_mirrors, github_total, github_clones, github_releases, ide_plugins_total, website_installers_total, pypi_with_mirrors, pypi_without_mirrors, huggingface_total, revision, updated_at) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            int(s_row["total_downloads"]),
                            int(s_row["total_without_mirrors"]),
                            int(s_row["github_total"]),
                            int(s_row["github_clones"]),
                            int(s_row["github_releases"]),
                            int(s_row["ide_plugins_total"]),
                            int(s_row["website_installers_total"]),
                            int(s_row["pypi_with_mirrors"]),
                            int(s_row["pypi_without_mirrors"]),
                            int(s_row["huggingface_total"]),
                            int(s_row["revision"]),
                            s_row["updated_at"] or now_iso,
                        ),
                    )
                else:
                    dest_conn.execute(
                        """
                        UPDATE ecosystem_summary
                           SET total_downloads = MAX(total_downloads, ?),
                               total_without_mirrors = MAX(total_without_mirrors, ?),
                               pypi_with_mirrors = MAX(pypi_with_mirrors, ?),
                               pypi_without_mirrors = MAX(pypi_without_mirrors, ?),
                               huggingface_total = MAX(huggingface_total, ?),
                               github_total = MAX(github_total, ?),
                               github_clones = MAX(github_clones, ?),
                               github_releases = MAX(github_releases, ?),
                               ide_plugins_total = MAX(ide_plugins_total, ?),
                               website_installers_total = MAX(website_installers_total, ?),
                               revision = MAX(revision, ?)
                         WHERE id = 1
                        """,
                        (
                            int(s_row["total_downloads"]),
                            int(s_row["total_without_mirrors"]),
                            int(s_row["pypi_with_mirrors"]),
                            int(s_row["pypi_without_mirrors"]),
                            int(s_row["huggingface_total"]),
                            int(s_row["github_total"]),
                            int(s_row["github_clones"]),
                            int(s_row["github_releases"]),
                            int(s_row["ide_plugins_total"]),
                            int(s_row["website_installers_total"]),
                            int(s_row["revision"]),
                        ),
                    )
    finally:
        src.close()


def ingest_traffic_history_dict_into_db(
    gh_hist: Dict[str, Any],
    db_path: Optional[str] = None,
) -> None:
    """Monotonically ingests a `traffic_history.json` payload into SQLite."""
    if not isinstance(gh_hist, dict):
        return
    target = db_path or resolve_downloads_db_path()
    now_iso = _utc_now_iso()
    with _DB_WRITE_LOCK:
        conn = _connect_db(target)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            # PyPI packages
            pypi_pkgs = (gh_hist.get("pypi") or {}).get("packages")
            if isinstance(pypi_pkgs, list):
                for p in pypi_pkgs:
                    if not isinstance(p, dict) or not p.get("name"):
                        continue
                    nm = str(p["name"])
                    conn.execute(
                        """
                        INSERT INTO channel_items (
                            channel, item_key, display_name, total_count, alt_total_count,
                            count_30d, count_7d, count_24h, is_live, updated_at
                        ) VALUES ('pypi', ?, ?, ?, ?, ?, ?, ?, 1, ?)
                        ON CONFLICT(channel, item_key) DO UPDATE SET
                            total_count = MAX(channel_items.total_count, excluded.total_count),
                            alt_total_count = MAX(channel_items.alt_total_count, excluded.alt_total_count),
                            count_30d = CASE WHEN excluded.count_30d > 0 THEN excluded.count_30d ELSE channel_items.count_30d END,
                            count_7d = CASE WHEN excluded.count_7d > 0 THEN excluded.count_7d ELSE channel_items.count_7d END,
                            count_24h = CASE WHEN excluded.count_24h > 0 THEN excluded.count_24h ELSE channel_items.count_24h END,
                            updated_at = excluded.updated_at
                        """,
                        (
                            nm,
                            nm,
                            max(0, int(p.get("with_mirrors") or 0)),
                            max(0, int(p.get("without_mirrors") or 0)),
                            max(0, int(p.get("month") or 0)),
                            max(0, int(p.get("week") or 0)),
                            max(0, int(p.get("day") or 0)),
                            now_iso,
                        ),
                    )

            # Hugging Face models
            hf_models = (gh_hist.get("huggingface") or {}).get("models")
            if isinstance(hf_models, list):
                for m in hf_models:
                    if not isinstance(m, dict) or not m.get("id"):
                        continue
                    mid = str(m["id"])
                    d30 = max(0, int(m.get("downloads_30d") or m.get("downloads") or 0))
                    dall = max(d30, int(m.get("downloads_all_time") or m.get("downloads") or 0))
                    meta = json.dumps(
                        {
                            "likes": int(m.get("likes") or 0),
                            "tags": list(m.get("tags") or [])[:6],
                            "lastModified": str(m.get("lastModified") or ""),
                        }
                    )
                    conn.execute(
                        """
                        INSERT INTO channel_items (
                            channel, item_key, display_name, total_count, count_30d, is_live, metadata_json, updated_at
                        ) VALUES ('huggingface', ?, ?, ?, ?, 1, ?, ?)
                        ON CONFLICT(channel, item_key) DO UPDATE SET
                            total_count = MAX(channel_items.total_count, excluded.total_count),
                            count_30d = CASE WHEN excluded.count_30d > 0 THEN excluded.count_30d ELSE channel_items.count_30d END,
                            metadata_json = CASE WHEN excluded.metadata_json != '{}' THEN excluded.metadata_json ELSE channel_items.metadata_json END,
                            updated_at = excluded.updated_at
                        """,
                        (mid, mid, dall, d30, meta, now_iso),
                    )

            # GitHub daily clones
            sdc = gh_hist.get("source_daily_clones") or {}
            if isinstance(sdc, dict):
                for sid, dmap in sdc.items():
                    if not isinstance(dmap, dict):
                        continue
                    norm_sid = _repo_source_id(str(sid))
                    for d_str, row in dmap.items():
                        if isinstance(row, dict) and len(str(d_str)) == 10:
                            conn.execute(
                                """
                                INSERT INTO github_daily_clones (source_id, day_utc, clone_count, unique_cloners, updated_at)
                                VALUES (?, ?, ?, ?, ?)
                                ON CONFLICT(source_id, day_utc) DO UPDATE SET
                                    clone_count = MAX(github_daily_clones.clone_count, excluded.clone_count),
                                    unique_cloners = MAX(github_daily_clones.unique_cloners, excluded.unique_cloners),
                                    updated_at = excluded.updated_at
                                """,
                                (
                                    norm_sid,
                                    str(d_str),
                                    max(0, int(row.get("count") or 0)),
                                    max(0, int(row.get("uniques") or 0)),
                                    now_iso,
                                ),
                            )

            srd = gh_hist.get("source_release_downloads") or {}
            if isinstance(srd, dict):
                for sid, val in srd.items():
                    norm_sid = _repo_source_id(str(sid))
                    conn.execute(
                        """
                        INSERT INTO channel_items (channel, item_key, display_name, total_count, is_live, updated_at)
                        VALUES ('github_source_release', ?, ?, ?, 1, ?)
                        ON CONFLICT(channel, item_key) DO UPDATE SET
                            total_count = MAX(channel_items.total_count, excluded.total_count),
                            updated_at = excluded.updated_at
                        """,
                        (norm_sid, norm_sid, max(0, int(val or 0)), now_iso),
                    )

            # IDE plugins
            ide = gh_hist.get("ide_plugins")
            if isinstance(ide, dict):
                for ikey in (
                    "open_vsx_antigravity",
                    "vscode_marketplace",
                    "github_releases",
                    "direct_portal",
                    "direct_vscode_vsix",
                    "direct_antigravity_plugin",
                ):
                    if ikey in ide:
                        conn.execute(
                            """
                            INSERT INTO channel_items (channel, item_key, display_name, total_count, is_live, updated_at)
                            VALUES ('ide_plugin', ?, ?, ?, 1, ?)
                            ON CONFLICT(channel, item_key) DO UPDATE SET
                                total_count = MAX(channel_items.total_count, excluded.total_count),
                                updated_at = excluded.updated_at
                            """,
                            (ikey, ikey, max(0, int(ide.get(ikey) or 0)), now_iso),
                        )

            # Website installer sessions
            web = gh_hist.get("website_installers")
            if isinstance(web, dict):
                sessions = web.get("sessions")
                if isinstance(sessions, dict) and sessions:
                    for iid, bucket in sessions.items():
                        _upsert_session_ledger_row_locked(conn, str(iid), bucket, now_iso)
                elif int(web.get("total_downloads") or 0) > 0:
                    _upsert_session_ledger_row_locked(conn, "persisted_baseline", web, now_iso)

            _recompute_summary_locked(conn, now_iso=now_iso)
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()


def _hydrate_from_cloud_dataset(db_path: str) -> bool:
    """Downloads `downloads_telemetry.db` (and legacy JSON mirror) from `slmagents/slm-website-telemetry` and merges monotonically."""
    if os.environ.get("SLM_OFFLINE") == "1":
        return False
    token = (os.environ.get("SLM_TELEMETRY_HF_TOKEN") or "").strip()
    if not token:
        return False
    repo_id = (os.environ.get("SLM_TELEMETRY_HF_DATASET") or DEFAULT_HF_TELEMETRY_DATASET).strip()
    hydrated_any = False
    now_iso = _utc_now_iso()

    # 1. Pull remote SQLite `.db` backup if already published
    try:
        from huggingface_hub import hf_hub_download

        remote_db_file = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=DEFAULT_HF_DB_FILENAME,
            token=token,
            force_download=True,
        )
        if remote_db_file and os.path.isfile(remote_db_file):
            with _DB_WRITE_LOCK:
                conn = _connect_db(db_path)
                try:
                    conn.execute("BEGIN IMMEDIATE;")
                    _merge_external_sqlite_db_locked(conn, remote_db_file, now_iso)
                    _recompute_summary_locked(conn, now_iso=now_iso)
                    conn.execute("COMMIT;")
                    hydrated_any = True
                except Exception:
                    conn.execute("ROLLBACK;")
                finally:
                    conn.close()
    except Exception:
        pass

    # 2. Also merge JSON session mirror (`website_installer_downloads.json`) so zero sessions are missed
    try:
        from huggingface_hub import hf_hub_download

        remote_json_file = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=DEFAULT_HF_JSON_MIRROR_FILENAME,
            token=token,
            force_download=True,
        )
        with open(remote_json_file, "r", encoding="utf-8") as rf:
            payload = json.load(rf)
        if isinstance(payload, dict) and isinstance(payload.get("sessions"), dict):
            with _DB_WRITE_LOCK:
                conn = _connect_db(db_path)
                try:
                    conn.execute("BEGIN IMMEDIATE;")
                    for iid, bucket in payload["sessions"].items():
                        _upsert_session_ledger_row_locked(conn, str(iid), bucket, now_iso)
                    _recompute_summary_locked(conn, now_iso=now_iso)
                    conn.execute("COMMIT;")
                    hydrated_any = True
                except Exception:
                    conn.execute("ROLLBACK;")
                finally:
                    conn.close()
    except Exception:
        pass

    if hydrated_any:
        with _CLOUD_DB_LOCK:
            _CLOUD_DB_STATE["last_cloud_pull_ts"] = time.time()
    return hydrated_any


def ensure_downloads_db_initialized(db_path: Optional[str] = None) -> str:
    """Initializes the SQLite WAL schema, seeds baseline records, and hydrates from local + cloud stores once per DB file."""
    target = db_path or resolve_downloads_db_path()
    if _DB_INIT_MAP.get(target) and os.path.isfile(target):
        return target

    is_custom_isolated_test_db = bool((os.environ.get("SLM_DOWNLOADS_DB_PATH") or "").strip())
    now_iso = _utc_now_iso()

    with _DB_WRITE_LOCK:
        if _DB_INIT_MAP.get(target) and os.path.isfile(target):
            return target
        conn = _connect_db(target)
        try:
            conn.executescript(SCHEMA_DDL)
            conn.execute("BEGIN IMMEDIATE;")
            # Seed baseline PyPI & Hugging Face rows if empty (unless running isolated unit test with SLM_EMPTY_TEST_DB=1)
            if os.environ.get("SLM_EMPTY_TEST_DB") != "1":
                existing_pypi = int(
                    conn.execute("SELECT COUNT(*) FROM channel_items WHERE channel = 'pypi'").fetchone()[0]
                )
                if existing_pypi == 0:
                    for pkg_name in PYPI_PUBLISHED_PACKAGES:
                        b = PYPI_BASELINE_SEED.get(pkg_name, {})
                        conn.execute(
                            """
                            INSERT INTO channel_items (
                                channel, item_key, display_name, total_count, alt_total_count,
                                count_30d, count_7d, count_24h, is_live, updated_at
                            ) VALUES ('pypi', ?, ?, ?, ?, ?, ?, ?, 0, ?)
                            """,
                            (
                                pkg_name,
                                pkg_name,
                                int(b.get("with_mirrors", 0)),
                                int(b.get("without_mirrors", 0)),
                                int(b.get("month", 0)),
                                int(b.get("week", 0)),
                                int(b.get("day", 0)),
                                now_iso,
                            ),
                        )
                existing_hf = int(
                    conn.execute("SELECT COUNT(*) FROM channel_items WHERE channel = 'huggingface'").fetchone()[0]
                )
                if existing_hf == 0:
                    for m in HF_BASELINE_SEED:
                        conn.execute(
                            """
                            INSERT INTO channel_items (
                                channel, item_key, display_name, total_count, count_30d, is_live, metadata_json, updated_at
                            ) VALUES ('huggingface', ?, ?, ?, ?, 0, ?, ?)
                            """,
                            (
                                m["id"],
                                m["id"],
                                int(m["downloads"]),
                                int(m["downloads_30d"]),
                                json.dumps({"likes": int(m.get("likes", 0)), "tags": [], "lastModified": ""}),
                                now_iso,
                            ),
                        )

            # Import any pre-existing local `website_installer_downloads.json` and `ide_plugin_downloads.json`
            if not is_custom_isolated_test_db or os.environ.get("SLM_WEBSITE_DOWNLOADS_FILE"):
                try:
                    from slm_harness.telemetry.website_installer_stats import read_local_website_downloads

                    local_web = read_local_website_downloads()
                    for iid, bucket in (local_web.get("sessions") or {}).items():
                        _upsert_session_ledger_row_locked(conn, str(iid), bucket, now_iso)
                except Exception:
                    pass

            if not is_custom_isolated_test_db or os.environ.get("SLM_IDE_PLUGIN_STATS_FILE"):
                try:
                    from slm_harness.telemetry.ide_plugin_stats import read_direct_plugin_downloads

                    direct_ide = read_direct_plugin_downloads()
                    for field, ikey in (
                        ("vscode_vsix", "direct_vscode_vsix"),
                        ("antigravity_plugin", "direct_antigravity_plugin"),
                    ):
                        val = max(0, int(direct_ide.get(field) or 0))
                        if val > 0:
                            conn.execute(
                                """
                                INSERT INTO channel_items (channel, item_key, display_name, total_count, is_live, updated_at)
                                VALUES ('ide_plugin', ?, ?, ?, 1, ?)
                                ON CONFLICT(channel, item_key) DO UPDATE SET
                                    total_count = MAX(channel_items.total_count, excluded.total_count),
                                    updated_at = excluded.updated_at
                                """,
                                (ikey, ikey, val, now_iso),
                            )
                except Exception:
                    pass

            _recompute_summary_locked(conn, now_iso=now_iso)
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

        _DB_INIT_MAP[target] = True

    # Hydrate from cloud dataset & GitHub traffic_history.json when online (and not in an isolated unit test)
    if not is_custom_isolated_test_db and os.environ.get("SLM_OFFLINE") != "1":
        _hydrate_from_cloud_dataset(target)
        try:
            req = urllib.request.Request(
                f"{DEFAULT_TRAFFIC_HISTORY_URL}?t={int(time.time() // 30)}",
                headers={"User-Agent": "SLMAgents-DownloadsDB/2.1"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                gh_hist = json.loads(resp.read().decode("utf-8"))
            if isinstance(gh_hist, dict):
                ingest_traffic_history_dict_into_db(gh_hist, db_path=target)
        except Exception:
            pass

    return target


def create_clean_sqlite_backup_bytes(db_path: Optional[str] = None) -> bytes:
    """Creates a consistent single-file SQLite snapshot (checkpointed, no external `-wal` needed) via `sqlite3.Connection.backup()`."""
    target = ensure_downloads_db_initialized(db_path)
    fd, tmp_backup = tempfile.mkstemp(prefix="slm_downloads_backup_", suffix=".db")
    os.close(fd)
    try:
        src = _connect_db(target)
        dst = sqlite3.connect(tmp_backup)
        try:
            with dst:
                src.backup(dst)
            dst.execute("PRAGMA journal_mode=DELETE;")
            dst.commit()
        finally:
            dst.close()
            src.close()
        with open(tmp_backup, "rb") as bf:
            return bf.read()
    finally:
        try:
            os.remove(tmp_backup)
        except OSError:
            pass


def flush_downloads_db_to_cloud_now(db_path: Optional[str] = None) -> bool:
    """Atomically merges any remote cloud updates and uploads both `downloads_telemetry.db` and the JSON mirror to Hugging Face."""
    token = (os.environ.get("SLM_TELEMETRY_HF_TOKEN") or "").strip()
    if not token or os.environ.get("SLM_OFFLINE") == "1":
        return False
    target = ensure_downloads_db_initialized(db_path)
    repo_id = (os.environ.get("SLM_TELEMETRY_HF_DATASET") or DEFAULT_HF_TELEMETRY_DATASET).strip()
    try:
        from huggingface_hub import CommitOperationAdd, HfApi

        # Pull & merge first so concurrent replicas never overwrite each other
        _hydrate_from_cloud_dataset(target)

        db_bytes = create_clean_sqlite_backup_bytes(target)
        web_snapshot = get_website_installer_stats_from_db(target)
        full_snapshot = get_dashboard_snapshot_from_db(target)
        mirror_bytes = json.dumps(
            {
                "updated_at": _utc_now_iso(),
                "ecosystem_total_with_mirrors": int(full_snapshot.get("ecosystem_total_with_mirrors") or 0),
                "db_revision": int(full_snapshot.get("db_revision") or 1),
                "sessions": web_snapshot.get("sessions") or {},
            },
            indent=2,
        ).encode("utf-8")

        api = HfApi(token=token)
        api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=[
                CommitOperationAdd(path_in_repo=DEFAULT_HF_DB_FILENAME, path_or_fileobj=db_bytes),
                CommitOperationAdd(path_in_repo=DEFAULT_HF_JSON_MIRROR_FILENAME, path_or_fileobj=mirror_bytes),
            ],
            commit_message=f"chore(db): sync SQLite downloads_telemetry.db ({full_snapshot.get('ecosystem_total_with_mirrors', 0):,})",
        )
        return True
    except Exception:
        return False


def _cloud_db_flush_worker() -> None:
    first_pass = True
    try:
        while True:
            time.sleep(0.1 if first_pass else 1.5)
            first_pass = False
            with _CLOUD_DB_LOCK:
                if not _CLOUD_DB_STATE["dirty"]:
                    _CLOUD_DB_STATE["worker_running"] = False
                    return
                _CLOUD_DB_STATE["dirty"] = False
            flush_downloads_db_to_cloud_now()
    finally:
        with _CLOUD_DB_LOCK:
            _CLOUD_DB_STATE["worker_running"] = False


def schedule_cloud_db_flush() -> None:
    if not (os.environ.get("SLM_TELEMETRY_HF_TOKEN") or "").strip() or os.environ.get("SLM_OFFLINE") == "1":
        return
    with _CLOUD_DB_LOCK:
        _CLOUD_DB_STATE["dirty"] = True
        if not _CLOUD_DB_STATE["worker_running"]:
            _CLOUD_DB_STATE["worker_running"] = True
            threading.Thread(target=_cloud_db_flush_worker, daemon=True, name="slm-sqlite-cloud-flush").start()


def record_installer_download_in_db(
    target_id: str,
    agent: str = "",
    referer: str = "",
    range_header: str = "",
    user_agent: str = "",
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Atomically records a website OS or individual-agent installer download directly in SQLite
    (`INSERT INTO download_events` + `UPDATE installer_session_ledgers` + `UPDATE ecosystem_summary`),
    schedules cloud `.db` replication, and returns the updated dashboard snapshot from SQLite.
    """
    from slm_harness.telemetry.website_installer_stats import (
        classify_installer_target,
        normalize_referer_page,
        should_count_download_request,
    )

    bucket_col = classify_installer_target(target_id, agent=agent)
    if not bucket_col:
        return None
    if not should_count_download_request(range_header=range_header, user_agent=user_agent):
        return None

    target = ensure_downloads_db_initialized(db_path)
    now_iso = _utc_now_iso()
    today_str = dt.datetime.now(dt.timezone.utc).date().isoformat()
    clean_agent = ""
    if bucket_col.startswith("agent_"):
        clean_agent = re.sub(r"[^a-z0-9_-]", "", (agent or "harness").strip().lower())[:40] or "harness"
    page_key = normalize_referer_page(referer)
    ev_uid = uuid.uuid4().hex

    with _DB_WRITE_LOCK:
        conn = _connect_db(target)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO download_events (
                    event_uid, instance_id, channel, target_key, agent_slug, referer_page, day_utc, created_at
                ) VALUES (?, ?, 'website_installer', ?, ?, ?, ?, ?)
                """,
                (ev_uid, _PROCESS_INSTANCE_ID, bucket_col, clean_agent, page_key, today_str, now_iso),
            )

            cur = conn.execute(
                "SELECT * FROM installer_session_ledgers WHERE instance_id = ?",
                (_PROCESS_INSTANCE_ID,),
            ).fetchone()
            if cur is None:
                by_agent = {clean_agent: 1} if clean_agent else {}
                by_page = {page_key: 1}
                daily = {today_str: 1}
                vals = {
                    "macos_installer": 0,
                    "windows_installer": 0,
                    "linux_installer": 0,
                    "agent_macos": 0,
                    "agent_windows": 0,
                    "agent_linux": 0,
                }
                vals[bucket_col] = 1
                conn.execute(
                    """
                    INSERT INTO installer_session_ledgers (
                        instance_id, macos_installer, windows_installer, linux_installer,
                        agent_macos, agent_windows, agent_linux,
                        by_agent_json, by_page_json, daily_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        _PROCESS_INSTANCE_ID,
                        vals["macos_installer"],
                        vals["windows_installer"],
                        vals["linux_installer"],
                        vals["agent_macos"],
                        vals["agent_windows"],
                        vals["agent_linux"],
                        json.dumps(by_agent, sort_keys=True),
                        json.dumps(by_page, sort_keys=True),
                        json.dumps(daily, sort_keys=True),
                        now_iso,
                    ),
                )
            else:
                by_agent = _safe_json_dict(cur["by_agent_json"])
                if clean_agent:
                    by_agent[clean_agent] = by_agent.get(clean_agent, 0) + 1
                by_page = _safe_json_dict(cur["by_page_json"])
                by_page[page_key] = by_page.get(page_key, 0) + 1
                daily = _safe_json_dict(cur["daily_json"])
                daily[today_str] = daily.get(today_str, 0) + 1
                new_col_val = int(cur[bucket_col]) + 1
                conn.execute(
                    f"""
                    UPDATE installer_session_ledgers
                       SET {bucket_col} = ?,
                           by_agent_json = ?,
                           by_page_json = ?,
                           daily_json = ?,
                           updated_at = ?
                     WHERE instance_id = ?
                    """,
                    (
                        new_col_val,
                        json.dumps(by_agent, sort_keys=True),
                        json.dumps(by_page, sort_keys=True),
                        json.dumps(daily, sort_keys=True),
                        now_iso,
                        _PROCESS_INSTANCE_ID,
                    ),
                )

            _recompute_summary_locked(conn, now_iso=now_iso, bump_revision=True)
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    schedule_cloud_db_flush()
    return get_dashboard_snapshot_from_db(target)


def record_ide_plugin_download_in_db(
    kind: str,
    range_header: str = "",
    user_agent: str = "",
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Atomically records a direct `.vsix` or Antigravity `.zip` plugin download in SQLite."""
    from slm_harness.telemetry.ide_plugin_stats import record_direct_plugin_download
    from slm_harness.telemetry.website_installer_stats import should_count_download_request

    if not should_count_download_request(range_header=range_header, user_agent=user_agent):
        return None
    try:
        record_direct_plugin_download(kind)
    except Exception:
        pass
    ikey = "direct_antigravity_plugin" if "antigravity" in (kind or "").lower() else "direct_vscode_vsix"
    target = ensure_downloads_db_initialized(db_path)
    now_iso = _utc_now_iso()
    today_str = dt.datetime.now(dt.timezone.utc).date().isoformat()
    ev_uid = uuid.uuid4().hex

    with _DB_WRITE_LOCK:
        conn = _connect_db(target)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO download_events (
                    event_uid, instance_id, channel, target_key, agent_slug, referer_page, day_utc, created_at
                ) VALUES (?, ?, 'ide_plugin', ?, '', 'direct', ?, ?)
                """,
                (ev_uid, _PROCESS_INSTANCE_ID, ikey, today_str, now_iso),
            )
            conn.execute(
                """
                INSERT INTO channel_items (channel, item_key, display_name, total_count, is_live, updated_at)
                VALUES ('ide_plugin', ?, ?, 1, 1, ?)
                ON CONFLICT(channel, item_key) DO UPDATE SET
                    total_count = channel_items.total_count + 1,
                    updated_at = excluded.updated_at
                """,
                (ikey, ikey, now_iso),
            )
            conn.execute(
                """
                INSERT INTO channel_items (channel, item_key, display_name, total_count, is_live, updated_at)
                VALUES ('ide_plugin', 'direct_portal', 'direct_portal', 1, 1, ?)
                ON CONFLICT(channel, item_key) DO UPDATE SET
                    total_count = channel_items.total_count + 1,
                    updated_at = excluded.updated_at
                """,
                (now_iso,),
            )
            _recompute_summary_locked(conn, now_iso=now_iso, bump_revision=True)
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    schedule_cloud_db_flush()
    return get_dashboard_snapshot_from_db(target)


def record_ide_activation_install_in_db(
    install_id: str,
    extension_id: str = "slmagents.slmagents-coding-studio",
    version: str = "0.3.0",
    ide_app: str = "vscode",
    db_path: Optional[str] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Idempotently records a unique first-time IDE extension install/activation in SQLite WAL.
    Reconciles via `MAX(vscode_marketplace_gallery, verified_ide_activations)` so real-time
    activations reflect in <1s over SSE without double-counting once Microsoft's Gallery API updates.
    Returns `(is_new_install, snapshot)`.
    """
    clean_raw = str(install_id or "").strip()[:128]
    if len(clean_raw) < 8:
        target = ensure_downloads_db_initialized(db_path)
        return False, get_dashboard_snapshot_from_db(target)

    ev_uid = "ide_install:" + hashlib.sha256(clean_raw.encode("utf-8")).hexdigest()[:28]
    target = ensure_downloads_db_initialized(db_path)
    now_iso = _utc_now_iso()
    today_str = dt.datetime.now(dt.timezone.utc).date().isoformat()
    meta_str = json.dumps(
        {
            "extension_id": str(extension_id or "slmagents.slmagents-coding-studio")[:80],
            "version": str(version or "0.3.0")[:24],
            "ide_app": str(ide_app or "vscode")[:40],
        }
    )

    inserted_new = False
    with _DB_WRITE_LOCK:
        conn = _connect_db(target)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO download_events (
                    event_uid, instance_id, channel, target_key, agent_slug, referer_page, day_utc, created_at
                ) VALUES (?, ?, 'ide_plugin', 'verified_ide_activations', ?, ?, ?, ?)
                """,
                (ev_uid, _PROCESS_INSTANCE_ID, str(version or "0.3.0")[:24], str(ide_app or "vscode")[:40], today_str, now_iso),
            )
            inserted_new = int(cur.rowcount or 0) > 0
            if inserted_new:
                total_verified = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM download_events WHERE channel = 'ide_plugin' AND target_key = 'verified_ide_activations'"
                    ).fetchone()[0]
                )
                conn.execute(
                    """
                    INSERT INTO channel_items (channel, item_key, display_name, total_count, is_live, metadata_json, updated_at)
                    VALUES ('ide_plugin', 'verified_ide_activations', 'verified_ide_activations', ?, 1, ?, ?)
                    ON CONFLICT(channel, item_key) DO UPDATE SET
                        total_count = MAX(channel_items.total_count, excluded.total_count),
                        metadata_json = excluded.metadata_json,
                        updated_at = excluded.updated_at
                    """,
                    (total_verified, meta_str, now_iso),
                )
                _recompute_summary_locked(conn, now_iso=now_iso, bump_revision=True)
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    if inserted_new:
        schedule_cloud_db_flush()
    return inserted_new, get_dashboard_snapshot_from_db(target)


def get_website_installer_stats_from_db(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Reads website OS & 27-agent installer analytics directly from SQLite in <1ms."""
    target = ensure_downloads_db_initialized(db_path)
    conn = _connect_db(target)
    try:
        summary = conn.execute("SELECT * FROM ecosystem_summary WHERE id = 1").fetchone()
        ledgers = conn.execute("SELECT * FROM installer_session_ledgers ORDER BY instance_id").fetchall()
    finally:
        conn.close()

    macos_suite = 0
    windows_suite = 0
    linux_suite = 0
    agent_mac = 0
    agent_win = 0
    agent_lin = 0
    by_agent: Dict[str, int] = {}
    by_page: Dict[str, int] = {}
    daily: Dict[str, int] = {}
    sessions_out: Dict[str, Dict[str, Any]] = {}

    for r in ledgers:
        m = int(r["macos_installer"])
        w = int(r["windows_installer"])
        l = int(r["linux_installer"])
        am = int(r["agent_macos"])
        aw = int(r["agent_windows"])
        al = int(r["agent_linux"])
        macos_suite += m
        windows_suite += w
        linux_suite += l
        agent_mac += am
        agent_win += aw
        agent_lin += al
        ba = _safe_json_dict(r["by_agent_json"])
        bp = _safe_json_dict(r["by_page_json"])
        bd = _safe_json_dict(r["daily_json"])
        for k, v in ba.items():
            by_agent[k] = by_agent.get(k, 0) + v
        for k, v in bp.items():
            by_page[k] = by_page.get(k, 0) + v
        for d_str, v in bd.items():
            daily[d_str] = daily.get(d_str, 0) + v
        sessions_out[str(r["instance_id"])] = {
            "macos_installer": m,
            "windows_installer": w,
            "linux_installer": l,
            "agent_macos": am,
            "agent_windows": aw,
            "agent_linux": al,
            "by_agent": ba,
            "by_page": bp,
            "daily": bd,
        }

    agent_total = agent_mac + agent_win + agent_lin
    total_dl = max(
        int(summary["website_installers_total"]) if summary else 0,
        macos_suite + windows_suite + linux_suite + agent_total,
    )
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
        "live": True,
        "storage_backend": "sqlite_wal",
        "instance_id": _PROCESS_INSTANCE_ID,
        "updated_at": (summary["updated_at"] if summary else _utc_now_iso()),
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
        "sessions": sessions_out,
        "channels": channels,
    }


def export_github_daily_clones_from_db(db_path: Optional[str] = None) -> Dict[str, Dict[str, Dict[str, int]]]:
    """Exports cumulative `source_daily_clones` directly from SQLite for `traffic_history.json`."""
    target = ensure_downloads_db_initialized(db_path)
    conn = _connect_db(target)
    try:
        rows = conn.execute(
            "SELECT source_id, day_utc, clone_count, unique_cloners FROM github_daily_clones ORDER BY source_id, day_utc"
        ).fetchall()
    finally:
        conn.close()
    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    for r in rows:
        sid = str(r["source_id"])
        out.setdefault(sid, {})[str(r["day_utc"])] = {
            "count": int(r["clone_count"]),
            "uniques": int(r["unique_cloners"]),
        }
    return out


def get_dashboard_snapshot_from_db(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Reads the complete unified downloads payload directly from SQLite in <1ms."""
    target = ensure_downloads_db_initialized(db_path)
    conn = _connect_db(target)
    try:
        summary = conn.execute("SELECT * FROM ecosystem_summary WHERE id = 1").fetchone()
        pypi_rows = conn.execute(
            "SELECT * FROM channel_items WHERE channel = 'pypi' ORDER BY total_count DESC, item_key ASC"
        ).fetchall()
        hf_rows = conn.execute(
            "SELECT * FROM channel_items WHERE channel = 'huggingface' ORDER BY total_count DESC, item_key ASC"
        ).fetchall()
        ide_rows = {
            str(r["item_key"]): r
            for r in conn.execute("SELECT * FROM channel_items WHERE channel = 'ide_plugin'").fetchall()
        }
        gh_clone_cnt = int(
            conn.execute("SELECT COUNT(*) FROM github_daily_clones").fetchone()[0]
        )
    finally:
        conn.close()

    web_stats = get_website_installer_stats_from_db(target)

    pypi_packages: List[Dict[str, Any]] = [
        {
            "name": str(r["item_key"]),
            "day": int(r["count_24h"]),
            "week": int(r["count_7d"]),
            "month": int(r["count_30d"]),
            "with_mirrors": int(r["total_count"]),
            "without_mirrors": int(r["alt_total_count"]),
            "live": bool(r["is_live"]),
        }
        for r in pypi_rows
    ]
    pypi_live = any(p["live"] for p in pypi_packages) or len(pypi_packages) > 0

    hf_models: List[Dict[str, Any]] = []
    hf_any_live = False
    for r in hf_rows:
        try:
            meta = json.loads(r["metadata_json"] or "{}")
        except Exception:
            meta = {}
        if int(r["is_live"]):
            hf_any_live = True
        hf_models.append(
            {
                "id": str(r["item_key"]),
                "downloads": int(r["total_count"]),
                "downloads_30d": int(r["count_30d"]),
                "likes": int(meta.get("likes") or 0),
                "tags": list(meta.get("tags") or [])[:6],
                "lastModified": str(meta.get("lastModified") or ""),
            }
        )

    gh_total = int(summary["github_total"]) if summary else 0
    gh_clones = int(summary["github_clones"]) if summary else 0
    gh_rels = int(summary["github_releases"]) if summary else 0
    gh_30d = int(summary["github_30d"]) if summary else gh_total
    gh_24h = int(summary["github_24h"]) if summary else 0

    ide_ovsx = int(ide_rows["open_vsx_antigravity"]["total_count"]) if "open_vsx_antigravity" in ide_rows else 0
    ide_vsce_raw = int(ide_rows["vscode_marketplace"]["total_count"]) if "vscode_marketplace" in ide_rows else 0
    ide_verified_act = int(ide_rows["verified_ide_activations"]["total_count"]) if "verified_ide_activations" in ide_rows else 0
    ide_vsce = max(ide_vsce_raw, ide_verified_act)
    ide_ghrel = int(ide_rows["github_releases"]["total_count"]) if "github_releases" in ide_rows else 0
    ide_d_vsix = int(ide_rows["direct_vscode_vsix"]["total_count"]) if "direct_vscode_vsix" in ide_rows else 0
    ide_d_agy = int(ide_rows["direct_antigravity_plugin"]["total_count"]) if "direct_antigravity_plugin" in ide_rows else 0
    ide_direct = max(
        int(ide_rows["direct_portal"]["total_count"]) if "direct_portal" in ide_rows else 0,
        ide_d_vsix + ide_d_agy,
    )
    ide_tot = max(
        int(summary["ide_plugins_total"]) if summary else 0,
        ide_ovsx + ide_vsce + ide_ghrel + ide_direct,
    )
    ide_30d = max(int(summary["ide_plugins_30d"]) if summary else 0, ide_tot)
    ide_24h = int(summary["ide_plugins_24h"]) if summary else 0
    vsce_meta: Dict[str, Any] = {}
    if "vscode_marketplace" in ide_rows:
        try:
            vsce_meta = json.loads(str(ide_rows["vscode_marketplace"]["metadata_json"] or "{}"))
        except Exception:
            vsce_meta = {}
    live_ver = str(vsce_meta.get("version") or "0.3.0")

    ide_stats: Dict[str, Any] = {
        "live": True,
        "extension_id": "slmagents.slmagents-coding-studio",
        "antigravity_plugin_id": "slmagents",
        "version": live_ver,
        "total_downloads": ide_tot,
        "downloads_30d": ide_30d,
        "downloads_24h": ide_24h,
        "open_vsx_antigravity": ide_ovsx,
        "vscode_marketplace": ide_vsce,
        "vscode_marketplace_gallery": ide_vsce_raw,
        "verified_ide_activations": ide_verified_act,
        "github_releases": ide_ghrel,
        "direct_portal": ide_direct,
        "direct_vscode_vsix": ide_d_vsix,
        "direct_antigravity_plugin": ide_d_agy,
        "channels": [
            {
                "id": "vscode-marketplace",
                "name": "VS Code Marketplace",
                "slug": f"slmagents.slmagents-coding-studio · v{live_ver}",
                "downloads": ide_vsce,
                "published": True,
                "url": "https://marketplace.visualstudio.com/items?itemName=slmagents.slmagents-coding-studio",
            },
            {
                "id": "direct-and-github",
                "name": "Direct VSIX & Antigravity Bundle",
                "slug": "slmagents.ai + GitHub Releases",
                "downloads": ide_direct + ide_ghrel,
                "published": True,
                "url": "https://github.com/SLMAgentsLab/SLMAgents/releases",
            },
            {
                "id": "open-vsx",
                "name": "Antigravity IDE / Open VSX",
                "slug": "slmagents/slmagents-coding-studio",
                "downloads": ide_ovsx,
                "published": ide_ovsx > 0,
                "url": "https://open-vsx.org/extension/slmagents/slmagents-coding-studio",
            },
        ],
    }

    pypi_totals = {
        "day": int(summary["pypi_24h"]) if summary else sum(p["day"] for p in pypi_packages),
        "week": int(summary["pypi_7d"]) if summary else sum(p["week"] for p in pypi_packages),
        "month": int(summary["pypi_30d"]) if summary else sum(p["month"] for p in pypi_packages),
        "with_mirrors": int(summary["pypi_with_mirrors"]) if summary else sum(p["with_mirrors"] for p in pypi_packages),
        "without_mirrors": int(summary["pypi_without_mirrors"]) if summary else sum(p["without_mirrors"] for p in pypi_packages),
    }
    hf_total = int(summary["huggingface_total"]) if summary else sum(m["downloads"] for m in hf_models)
    hf_30d_total = int(summary["huggingface_30d"]) if summary else sum(m["downloads_30d"] for m in hf_models)

    return {
        "updated_at": summary["updated_at"] if summary else _utc_now_iso(),
        "refresh_cadence": "real-time",
        "storage_backend": "sqlite_wal",
        "db_revision": int(summary["revision"]) if summary else 1,
        "pypi": {
            "live": pypi_live,
            "published_count": len(pypi_packages),
            "totals": pypi_totals,
            "packages": pypi_packages,
        },
        "huggingface": {
            "live": hf_any_live or len(hf_models) > 0,
            "model_count": len(hf_models),
            "total_downloads": hf_total,
            "downloads_30d": hf_30d_total,
            "models": hf_models,
        },
        "github": {
            "live": gh_clone_cnt > 0 or gh_total > 0,
            "total_downloads": gh_total,
            "total_clones": gh_clones,
            "release_downloads": gh_rels,
            "downloads_30d": gh_30d,
            "downloads_24h": gh_24h,
            "repos": [
                {
                    "repo": CANONICAL_GITHUB_REPO,
                    "clones": gh_clones,
                    "releases": gh_rels,
                    "total": gh_total,
                }
            ],
        },
        "ide_plugins": ide_stats,
        "website_installers": web_stats,
        "ecosystem_total_with_mirrors": int(summary["total_downloads"]) if summary else 0,
        "ecosystem_total_without_mirrors": int(summary["total_without_mirrors"]) if summary else 0,
        "ecosystem_30d": int(summary["downloads_30d"]) if summary else 0,
        "ecosystem_24h": int(summary["downloads_24h"]) if summary else 0,
    }


def _http_fetch_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 10) -> Any:
    req_headers = {"User-Agent": "SLMAgents-DownloadsDB/2.1", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _poll_single_pypi_package(pkg: str) -> Optional[Dict[str, Any]]:
    try:
        recent = _http_fetch_json(f"https://pypistats.org/api/packages/{pkg}/recent", timeout=8)
        overall = _http_fetch_json(f"https://pypistats.org/api/packages/{pkg}/overall", timeout=8)
        rdata = recent.get("data") or {}
        odata = overall.get("data") or []
        wm = sum(int(x.get("downloads") or 0) for x in odata if x.get("category") == "with_mirrors")
        wo = sum(int(x.get("downloads") or 0) for x in odata if x.get("category") == "without_mirrors")
        return {
            "name": pkg,
            "day": max(0, int(rdata.get("last_day") or 0)),
            "week": max(0, int(rdata.get("last_week") or 0)),
            "month": max(0, int(rdata.get("last_month") or 0)),
            "with_mirrors": max(0, wm),
            "without_mirrors": max(0, wo),
        }
    except Exception:
        return None


def sync_upstream_channels_into_db(
    force: bool = False,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Polls upstream registries (cloud DB replica, GitHub Traffic & Releases, Hugging Face Hub,
    PyPI `pypistats.org`, and IDE plugin registries), monotonically upserts any increases into SQLite,
    and returns the fresh dashboard snapshot read directly from SQLite.
    """
    target = ensure_downloads_db_initialized(db_path)
    if os.environ.get("SLM_OFFLINE") == "1":
        return get_dashboard_snapshot_from_db(target)

    now_ts = time.time()
    with _CLOUD_DB_LOCK:
        if not force and (now_ts - float(_CLOUD_DB_STATE.get("last_upstream_sync_ts") or 0.0) < 25.0):
            return get_dashboard_snapshot_from_db(target)
        _CLOUD_DB_STATE["last_upstream_sync_ts"] = now_ts

    # 1. Pull latest cloud SQLite replica if configured
    _hydrate_from_cloud_dataset(target)

    # 2. Pull GitHub `traffic_history.json`
    try:
        gh_hist = _http_fetch_json(f"{DEFAULT_TRAFFIC_HISTORY_URL}?t={int(now_ts // 30)}", timeout=8)
        if isinstance(gh_hist, dict):
            ingest_traffic_history_dict_into_db(gh_hist, db_path=target)
    except Exception:
        pass

    # 3. Poll live PyPI, Hugging Face, GitHub Traffic Clones/Releases, and IDE plugin registries concurrently
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pypi_futs = [pool.submit(_poll_single_pypi_package, pkg) for pkg in PYPI_PUBLISHED_PACKAGES]
        pypi_updates = [f.result() for f in pypi_futs if f.result() is not None]

    hf_updates: List[Dict[str, Any]] = []
    try:
        raw_models = _http_fetch_json(
            "https://huggingface.co/api/models?author=slmagents"
            "&expand[]=downloads&expand[]=downloadsAllTime&expand[]=likes&expand[]=lastModified",
            timeout=10,
        )
        for m in raw_models or []:
            mid = str(m.get("id") or "")
            if not mid:
                continue
            d30 = max(0, int(m.get("downloads") or 0))
            dall = max(d30, int(m.get("downloadsAllTime") or d30))
            hf_updates.append(
                {
                    "id": mid,
                    "downloads": dall,
                    "downloads_30d": d30,
                    "likes": int(m.get("likes") or 0),
                    "tags": list(m.get("tags") or [])[:6],
                    "lastModified": str(m.get("lastModified") or ""),
                }
            )
    except Exception:
        pass

    # Poll live GitHub Traffic Clones & Releases across SLM repos if PATs are present
    t_main = (os.environ.get("SLM_GITHUB_TRAFFIC_PAT") or os.environ.get("TRAFFIC_PAT") or "").strip()
    t_surya = (os.environ.get("SLM_SURYA_TRAFFIC_PAT") or os.environ.get("SURYAPRAKASH_PAT") or "").strip()
    gh_tokens = [t for t in (t_main, t_surya) if t]
    gh_clone_updates: List[Tuple[str, str, int, int]] = []
    gh_release_updates: List[Tuple[str, int, int]] = []
    if gh_tokens:
        from slm_harness.telemetry.ide_plugin_stats import split_github_release_downloads

        slm_repos_set = {
            "SLMAgentsLab/SLMAgents",
            "SLMAgentsLab/SLMAgentsPortal",
            "SuryaprakashCV/SLMAgents",
            "SuryaprakashCV/SLM-RAG",
            "SuryaprakashCV/SLM---Orchestrator",
        }
        for tok in gh_tokens:
            try:
                discovered = _http_fetch_json(
                    "https://api.github.com/user/repos?per_page=100&affiliation=owner,collaborator,organization_member",
                    headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"},
                    timeout=8,
                )
                for rp in discovered or []:
                    fn = str((rp or {}).get("full_name") or "")
                    if fn and _is_slm_repo(fn):
                        slm_repos_set.add(fn)
            except Exception:
                pass

        for repo_name in sorted(slm_repos_set):
            if not _is_slm_repo(repo_name):
                continue
            sid = _repo_source_id(repo_name)
            for tok in gh_tokens:
                try:
                    c_resp = _http_fetch_json(
                        f"https://api.github.com/repos/{repo_name}/traffic/clones",
                        headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"},
                        timeout=8,
                    )
                    if isinstance(c_resp, dict) and isinstance(c_resp.get("clones"), list):
                        for row in c_resp["clones"]:
                            day = str((row or {}).get("timestamp") or "")[:10]
                            if len(day) == 10:
                                gh_clone_updates.append(
                                    (
                                        sid,
                                        day,
                                        max(0, int((row or {}).get("count") or 0)),
                                        max(0, int((row or {}).get("uniques") or 0)),
                                    )
                                )
                        break
                except Exception:
                    pass
            try:
                rels = _http_fetch_json(
                    f"https://api.github.com/repos/{repo_name}/releases?per_page=30",
                    headers={"Authorization": f"Bearer {gh_tokens[0]}", "Accept": "application/vnd.github+json"},
                    timeout=8,
                )
                non_plug, plug_dl = split_github_release_downloads(rels)
                gh_release_updates.append((sid, non_plug, plug_dl))
            except Exception:
                pass

    ide_ovsx_dl: Optional[int] = None
    ide_vsce_dl: Optional[int] = None
    ide_vsce_meta_json: str = "{}"
    try:
        from slm_harness.telemetry.ide_plugin_stats import fetch_open_vsx_stats, fetch_vscode_marketplace_stats

        ov = fetch_open_vsx_stats(timeout=6)
        if ov.get("live"):
            ide_ovsx_dl = max(0, int(ov.get("downloads") or 0))
        vs = fetch_vscode_marketplace_stats(timeout=6)
        if vs.get("live"):
            ide_vsce_dl = max(0, int(vs.get("downloads") or 0))
            ide_vsce_meta_json = json.dumps(
                {
                    "published": bool(vs.get("published")),
                    "version": str(vs.get("version") or "0.3.0"),
                    "installs": int(vs.get("installs") or 0),
                    "onprem_downloads": int(vs.get("onprem_downloads") or 0),
                    "updates": int(vs.get("updates") or 0),
                }
            )
    except Exception:
        pass

    now_iso = _utc_now_iso()
    summary_changed = False
    with _DB_WRITE_LOCK:
        conn = _connect_db(target)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            for p in pypi_updates:
                conn.execute(
                    """
                    INSERT INTO channel_items (
                        channel, item_key, display_name, total_count, alt_total_count,
                        count_30d, count_7d, count_24h, is_live, updated_at
                    ) VALUES ('pypi', ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    ON CONFLICT(channel, item_key) DO UPDATE SET
                        total_count = MAX(channel_items.total_count, excluded.total_count),
                        alt_total_count = MAX(channel_items.alt_total_count, excluded.alt_total_count),
                        count_30d = excluded.count_30d,
                        count_7d = excluded.count_7d,
                        count_24h = excluded.count_24h,
                        is_live = 1,
                        updated_at = excluded.updated_at
                    """,
                    (
                        p["name"],
                        p["name"],
                        p["with_mirrors"],
                        p["without_mirrors"],
                        p["month"],
                        p["week"],
                        p["day"],
                        now_iso,
                    ),
                )

            for m in hf_updates:
                conn.execute(
                    """
                    INSERT INTO channel_items (
                        channel, item_key, display_name, total_count, count_30d, is_live, metadata_json, updated_at
                    ) VALUES ('huggingface', ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(channel, item_key) DO UPDATE SET
                        total_count = MAX(channel_items.total_count, excluded.total_count),
                        count_30d = excluded.count_30d,
                        is_live = 1,
                        metadata_json = excluded.metadata_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        m["id"],
                        m["id"],
                        m["downloads"],
                        m["downloads_30d"],
                        json.dumps({"likes": m["likes"], "tags": m["tags"], "lastModified": m["lastModified"]}),
                        now_iso,
                    ),
                )

            for sid, day, cnt, uni in gh_clone_updates:
                conn.execute(
                    """
                    INSERT INTO github_daily_clones (source_id, day_utc, clone_count, unique_cloners, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(source_id, day_utc) DO UPDATE SET
                        clone_count = MAX(github_daily_clones.clone_count, excluded.clone_count),
                        unique_cloners = MAX(github_daily_clones.unique_cloners, excluded.unique_cloners),
                        updated_at = excluded.updated_at
                    """,
                    (sid, day, cnt, uni, now_iso),
                )

            total_plug_gh_rel = 0
            for sid, non_plug, plug_dl in gh_release_updates:
                total_plug_gh_rel += plug_dl
                conn.execute(
                    """
                    INSERT INTO channel_items (
                        channel, item_key, display_name, total_count, alt_total_count, is_live, updated_at
                    ) VALUES ('github_source_release', ?, ?, ?, ?, 1, ?)
                    ON CONFLICT(channel, item_key) DO UPDATE SET
                        total_count = MAX(channel_items.total_count, excluded.total_count),
                        alt_total_count = MAX(channel_items.alt_total_count, excluded.alt_total_count),
                        updated_at = excluded.updated_at
                    """,
                    (sid, sid, non_plug, plug_dl, now_iso),
                )

            if gh_release_updates:
                conn.execute(
                    """
                    INSERT INTO channel_items (channel, item_key, display_name, total_count, is_live, updated_at)
                    VALUES ('ide_plugin', 'github_releases', 'github_releases', ?, 1, ?)
                    ON CONFLICT(channel, item_key) DO UPDATE SET
                        total_count = MAX(channel_items.total_count, excluded.total_count),
                        updated_at = excluded.updated_at
                    """,
                    (total_plug_gh_rel, now_iso),
                )
            if ide_ovsx_dl is not None:
                conn.execute(
                    """
                    INSERT INTO channel_items (channel, item_key, display_name, total_count, is_live, updated_at)
                    VALUES ('ide_plugin', 'open_vsx_antigravity', 'open_vsx_antigravity', ?, 1, ?)
                    ON CONFLICT(channel, item_key) DO UPDATE SET
                        total_count = MAX(channel_items.total_count, excluded.total_count),
                        updated_at = excluded.updated_at
                    """,
                    (ide_ovsx_dl, now_iso),
                )
            if ide_vsce_dl is not None:
                conn.execute(
                    """
                    INSERT INTO channel_items (channel, item_key, display_name, total_count, is_live, metadata_json, updated_at)
                    VALUES ('ide_plugin', 'vscode_marketplace', 'vscode_marketplace', ?, 1, ?, ?)
                    ON CONFLICT(channel, item_key) DO UPDATE SET
                        total_count = MAX(channel_items.total_count, excluded.total_count),
                        is_live = 1,
                        metadata_json = excluded.metadata_json,
                        updated_at = excluded.updated_at
                    """,
                    (ide_vsce_dl, ide_vsce_meta_json, now_iso),
                )

            summary_changed = _recompute_summary_locked(conn, now_iso=now_iso)
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    if summary_changed:
        schedule_cloud_db_flush()
    return get_dashboard_snapshot_from_db(target)
