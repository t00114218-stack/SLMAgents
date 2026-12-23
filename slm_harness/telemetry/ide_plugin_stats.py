"""
Real-Time Download Telemetry for SLMAgents VS Code & Antigravity Plugins.

Aggregates downloads across all 4 plugin distribution surfaces:
  1. Open VSX Registry (`open-vsx.org` — powers Antigravity IDE Marketplace, Cursor, VSCodium)
  2. Visual Studio Code Marketplace (`marketplace.visualstudio.com` Gallery API)
  3. GitHub Releases (`.vsix` and `slmagents-antigravity-plugin-*.zip` release assets)
  4. Direct Portal Downloads (`GET /api/installers/download/vscode-vsix` and `/antigravity-plugin`)
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_PUBLISHER = "slmagents"
DEFAULT_EXTENSION_NAME = "slmagents-coding-studio"
DEFAULT_EXTENSION_ID = f"{DEFAULT_PUBLISHER}.{DEFAULT_EXTENSION_NAME}"
DEFAULT_AGY_PLUGIN_ID = "slmagents"
DEFAULT_PLUGIN_VERSION = "0.3.0"

_PORTAL_COUNTER_LOCK = threading.Lock()


def _portal_stats_path() -> str:
    override = (os.environ.get("SLM_IDE_PLUGIN_STATS_FILE") or "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.expanduser("~/.slm_harness/ide_plugin_downloads.json")


def read_direct_plugin_downloads() -> Dict[str, Any]:
    path = _portal_stats_path()
    default_state: Dict[str, Any] = {
        "vscode_vsix": 0,
        "antigravity_plugin": 0,
        "daily": {},
        "updated_at": "",
    }
    if not os.path.isfile(path):
        return default_state
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            return default_state
        return {
            "vscode_vsix": max(0, int(loaded.get("vscode_vsix") or 0)),
            "antigravity_plugin": max(0, int(loaded.get("antigravity_plugin") or 0)),
            "daily": loaded.get("daily") if isinstance(loaded.get("daily"), dict) else {},
            "updated_at": str(loaded.get("updated_at") or ""),
        }
    except Exception:
        return default_state


def record_direct_plugin_download(kind: str) -> Dict[str, Any]:
    """Atomically increments `vscode_vsix` or `antigravity_plugin` direct download count."""
    key = "antigravity_plugin" if "antigravity" in (kind or "").lower() else "vscode_vsix"
    with _PORTAL_COUNTER_LOCK:
        state = read_direct_plugin_downloads()
        state[key] = int(state.get(key) or 0) + 1
        today = dt.datetime.now(dt.timezone.utc).date().isoformat()
        daily = dict(state.get("daily") or {})
        daily[today] = int(daily.get(today) or 0) + 1
        state["daily"] = daily
        state["updated_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        path = _portal_stats_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as wf:
            json.dump(state, wf, indent=2)
        os.replace(tmp_path, path)
        return state


def is_ide_plugin_release_asset(asset_name: str) -> bool:
    low = (asset_name or "").strip().lower()
    return low.endswith(".vsix") or "antigravity-plugin" in low or "slmagents-coding-studio" in low


def split_github_release_downloads(releases_payload: Any) -> Tuple[int, int]:
    """Returns `(non_plugin_release_downloads, ide_plugin_release_downloads)` across a repo's releases list."""
    other_dl = 0
    plugin_dl = 0
    if not isinstance(releases_payload, list):
        return 0, 0
    for rel in releases_payload:
        if not isinstance(rel, dict):
            continue
        for asset in rel.get("assets") or []:
            if not isinstance(asset, dict):
                continue
            cnt = max(0, int(asset.get("download_count") or 0))
            if is_ide_plugin_release_asset(str(asset.get("name") or "")):
                plugin_dl += cnt
            else:
                other_dl += cnt
    return other_dl, plugin_dl


def parse_open_vsx_response(payload: Any) -> Dict[str, Any]:
    """Parses `GET https://open-vsx.org/api/<publisher>/<extension>` JSON response."""
    if not isinstance(payload, dict) or payload.get("error"):
        return {"published": False, "downloads": 0, "version": ""}
    dl = max(0, int(payload.get("downloadCount") or 0))
    ver = str(payload.get("version") or "")
    return {
        "published": bool(ver or "downloadCount" in payload),
        "downloads": dl,
        "version": ver,
    }


def parse_vscode_marketplace_response(payload: Any) -> Dict[str, Any]:
    """Parses `POST https://marketplace.visualstudio.com/_apis/public/gallery/extensionquery` JSON response."""
    if not isinstance(payload, dict):
        return {"published": False, "installs": 0, "updates": 0, "downloads": 0, "version": ""}
    results = payload.get("results") or []
    if not results or not isinstance(results[0], dict):
        return {"published": False, "installs": 0, "updates": 0, "downloads": 0, "version": ""}
    exts = results[0].get("extensions") or []
    if not exts or not isinstance(exts[0], dict):
        return {"published": False, "installs": 0, "updates": 0, "downloads": 0, "version": ""}

    ext = exts[0]
    stats_map: Dict[str, float] = {}
    for row in ext.get("statistics") or []:
        if isinstance(row, dict) and row.get("statisticName"):
            try:
                stats_map[str(row["statisticName"])] = float(row.get("value") or 0)
            except (TypeError, ValueError):
                pass
    installs = max(0, int(stats_map.get("install", 0)))
    onprem = max(0, int(stats_map.get("onpremDownloads", 0)))
    updates = max(0, int(stats_map.get("updateCount", 0)))
    versions = ext.get("versions") or []
    ver = str(versions[0].get("version") or "") if versions and isinstance(versions[0], dict) else ""
    return {
        "published": True,
        "installs": installs,
        "onprem_downloads": onprem,
        "updates": updates,
        "downloads": installs + onprem + updates,
        "version": ver,
    }


def fetch_open_vsx_stats(
    publisher: str = DEFAULT_PUBLISHER,
    name: str = DEFAULT_EXTENSION_NAME,
    timeout: int = 8,
) -> Dict[str, Any]:
    url = f"https://open-vsx.org/api/{publisher}/{name}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "SLMAgents-Plugin-Telemetry/0.2", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {"live": True, **parse_open_vsx_response(data)}
    except urllib.error.HTTPError as he:
        if he.code == 404:
            return {"live": True, "published": False, "downloads": 0, "version": ""}
        return {"live": False, "published": False, "downloads": 0, "version": ""}
    except Exception:
        return {"live": False, "published": False, "downloads": 0, "version": ""}


def fetch_vscode_marketplace_stats(
    extension_id: str = DEFAULT_EXTENSION_ID,
    timeout: int = 8,
) -> Dict[str, Any]:
    url = "https://marketplace.visualstudio.com/_apis/public/gallery/extensionquery"
    body = json.dumps(
        {
            "filters": [
                {
                    "criteria": [{"filterType": 7, "value": extension_id}],
                    "pageNumber": 1,
                    "pageSize": 1,
                }
            ],
            "flags": 914,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "User-Agent": "SLMAgents-Plugin-Telemetry/0.2",
            "Accept": "application/json;api-version=3.0-preview.1",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {"live": True, **parse_vscode_marketplace_response(data)}
    except Exception:
        return {"live": False, "published": False, "installs": 0, "updates": 0, "downloads": 0, "version": ""}


def fetch_github_plugin_release_downloads(
    repos: Sequence[str] = ("SLMAgentsLab/SLMAgents", "t00114218-stack/SLMAgents"),
    token: str = "",
    timeout: int = 8,
) -> Dict[str, Any]:
    total_plugin_dl = 0
    any_live = False
    seen_release_ids: set = set()
    headers = {
        "User-Agent": "SLMAgents-Plugin-Telemetry/0.3",
        "Accept": "application/vnd.github+json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for repo in repos:
        try:
            req = urllib.request.Request(
                f"https://api.github.com/repos/{repo}/releases?per_page=30",
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                rels = json.loads(resp.read().decode("utf-8"))
            unique_rels = []
            for rel in (rels if isinstance(rels, list) else []):
                rid = rel.get("id") if isinstance(rel, dict) else None
                if rid is not None and rid in seen_release_ids:
                    continue
                if rid is not None:
                    seen_release_ids.add(rid)
                unique_rels.append(rel)
            _, plug_cnt = split_github_release_downloads(unique_rels)
            total_plugin_dl += plug_cnt
            any_live = True
        except Exception:
            pass
    return {"live": any_live, "downloads": total_plugin_dl}


def collect_ide_plugin_download_stats(
    github_plugin_releases_override: Optional[int] = None,
    prev_stats: Optional[Dict[str, Any]] = None,
    token: str = "",
    offline: bool = False,
) -> Dict[str, Any]:
    """Collects unified download metrics across Open VSX (Antigravity), VS Code Marketplace, GitHub Releases, and Direct Portal."""
    prev = prev_stats if isinstance(prev_stats, dict) else {}
    direct = read_direct_plugin_downloads()
    direct_vsix = int(direct.get("vscode_vsix") or 0)
    direct_agy = int(direct.get("antigravity_plugin") or 0)
    direct_total = max(int(prev.get("direct_portal") or 0), direct_vsix + direct_agy)

    today_utc = dt.datetime.now(dt.timezone.utc).date()
    c30 = (today_utc - dt.timedelta(days=30)).isoformat()
    c24 = (today_utc - dt.timedelta(days=1)).isoformat()
    daily_map = direct.get("daily") if isinstance(direct.get("daily"), dict) else {}
    direct_30d = sum(int(v or 0) for d, v in daily_map.items() if str(d) >= c30)
    direct_24h = sum(int(v or 0) for d, v in daily_map.items() if str(d) >= c24)

    if offline or os.environ.get("SLM_OFFLINE") == "1":
        ovsx = {"live": False, "published": False, "downloads": 0, "version": ""}
        vsce = {"live": False, "published": False, "installs": 0, "updates": 0, "downloads": 0, "version": ""}
        gh_plug = {"live": False, "downloads": int(github_plugin_releases_override or 0)}
    else:
        ovsx = fetch_open_vsx_stats()
        vsce = fetch_vscode_marketplace_stats()
        if github_plugin_releases_override is not None:
            gh_plug = {"live": True, "downloads": max(0, int(github_plugin_releases_override))}
        else:
            gh_plug = fetch_github_plugin_release_downloads(token=token)

    open_vsx_dl = max(int(prev.get("open_vsx_antigravity") or 0), int(ovsx.get("downloads") or 0))
    vscode_dl = max(int(prev.get("vscode_marketplace") or 0), int(vsce.get("downloads") or 0))
    gh_rel_dl = max(int(prev.get("github_releases") or 0), int(gh_plug.get("downloads") or 0))

    total_dl = open_vsx_dl + vscode_dl + gh_rel_dl + direct_total
    channels: List[Dict[str, Any]] = [
        {
            "id": "vscode-marketplace",
            "name": "VS Code Marketplace",
            "slug": DEFAULT_EXTENSION_ID,
            "downloads": vscode_dl,
            "published": bool(vsce.get("published", True)),
            "url": f"https://marketplace.visualstudio.com/items?itemName={DEFAULT_EXTENSION_ID}",
        },
        {
            "id": "open-vsx",
            "name": "Antigravity IDE / Open VSX",
            "slug": f"{DEFAULT_PUBLISHER}/{DEFAULT_EXTENSION_NAME}",
            "downloads": open_vsx_dl,
            "published": bool(ovsx.get("published")),
            "url": f"https://open-vsx.org/extension/{DEFAULT_PUBLISHER}/{DEFAULT_EXTENSION_NAME}",
        },
        {
            "id": "direct-and-github",
            "name": "Direct VSIX & Antigravity Bundle",
            "slug": "slmagents.ai + GitHub Releases",
            "downloads": direct_total + gh_rel_dl,
            "published": True,
            "url": "https://github.com/SLMAgentsLab/SLMAgents/releases",
        },
    ]
    return {
        "live": bool(ovsx.get("live") or vsce.get("live") or gh_plug.get("live")),
        "extension_id": DEFAULT_EXTENSION_ID,
        "antigravity_plugin_id": DEFAULT_AGY_PLUGIN_ID,
        "version": str(ovsx.get("version") or vsce.get("version") or DEFAULT_PLUGIN_VERSION),
        "total_downloads": total_dl,
        "downloads_30d": max(direct_30d, open_vsx_dl + vscode_dl + gh_rel_dl + direct_30d),
        "downloads_24h": direct_24h,
        "open_vsx_antigravity": open_vsx_dl,
        "vscode_marketplace": vscode_dl,
        "github_releases": gh_rel_dl,
        "direct_portal": direct_total,
        "direct_vscode_vsix": direct_vsix,
        "direct_antigravity_plugin": direct_agy,
        "channels": channels,
    }
