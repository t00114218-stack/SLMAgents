#!/usr/bin/env python3
"""
Daily Unified Download & Git Clone Refresh for SLMAgents.

Aggregates total downloads across all distribution channels into a single
daily-refreshed count:
  1. PyPI package downloads (all 11 published `slm-*` packages via pypistats.org)
  2. Hugging Face Hub model downloads (all `slmagents/*` models, all-time & 30d)
  3. GitHub clones (rolling 14-day windows merged idempotently by UTC date so
     historical clones are never lost) + GitHub Release asset downloads.

Writes to `--out-dir` (published to the `traffic-data` branch):
  - `traffic_history.json`  (full cumulative daily state & latest snapshot)
  - `badge_downloads.json`  (Shields.io endpoint badge for GitHub README)
  - `TRAFFIC_SUMMARY.md`    (human-readable daily-refreshed unified summary)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slm_harness.telemetry.ide_plugin_stats import (
    collect_ide_plugin_download_stats,
    split_github_release_downloads,
)
from slm_harness.telemetry.website_installer_stats import (
    collect_website_installer_download_stats,
)

PYPI_PACKAGES = [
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
]

HF_AUTHOR = "slmagents"
GITHUB_USERS_TO_SCAN = ["SLMAgentsLab", "SuryaprakashCV"]
REMOTE_TRAFFIC_URLS = [
    "https://raw.githubusercontent.com/SLMAgentsLab/SLMAgents/traffic-data/traffic_history.json",
]
PUBLIC_RELEASE_REPOS = [
    "SLMAgentsLab/SLMAgents",
]
BASE_REPO_ABOUT = (
    "Run 27 autonomous local AI agents 100% offline on standard CPUs "
    "(0 GPU, $0 API cost) — llama.cpp GGUF, INT4/INT8 ONNX, HSPNet CPU RAG, Text-to-SQL & MCP server."
)


CANONICAL_GITHUB_REPO = "SLMAgentsLab/SLMAgents"


_LEGACY_REPO_SOURCE_ALIASES: Dict[str, str] = {
    "slmagentslab/slmagents": "src_ce18019ff1b7",
    "t00114218-stack/slmagents": "src_ce18019ff1b7",
    "slmagentslab/slmagentsportal": "src_1a26637c5cd9",
    "t00114218-stack/slmagentsportal": "src_1a26637c5cd9",
}


def is_slm_repo(full_name: str) -> bool:
    """Keep strictly SLMAgents / SLM ecosystem repositories (exclude profile README repo and unrelated repos)."""
    parts = [p.strip().lower() for p in str(full_name or "").split("/") if p.strip()]
    if len(parts) == 2 and parts[0] == parts[1]:
        return False
    repo_short = parts[-1] if parts else ""
    return "slm" in repo_short


def repo_source_id(full_name: str) -> str:
    """Deterministic anonymized source key so all SLM clones roll up under `SLMAgentsLab/SLMAgents` without exposing mirror repo names."""
    raw = str(full_name or "").strip().lower()
    if raw.startswith("src_") and len(raw) == 16:
        return raw
    if raw in _LEGACY_REPO_SOURCE_ALIASES:
        return _LEGACY_REPO_SOURCE_ALIASES[raw]
    return "src_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 20) -> Any:
    req_headers = {"User-Agent": "SLMAgents-Daily-Downloads-Tracker/2.1"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def gh_get(path: str, token: str = "") -> Any:
    headers: Dict[str, str] = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return http_get_json(f"https://api.github.com{path}", headers=headers)


def merge_daily(existing: Dict[str, Dict[str, int]], incoming: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    merged = {k: {"count": int(v.get("count", 0)), "uniques": int(v.get("uniques", 0))} for k, v in existing.items()}
    for row in incoming or []:
        ts = str(row.get("timestamp") or "")
        day = ts[:10]
        if len(day) != 10:
            continue
        cnt = int(row.get("count") or 0)
        uni = int(row.get("uniques") or 0)
        prev = merged.get(day) or {"count": 0, "uniques": 0}
        merged[day] = {
            "count": max(int(prev.get("count") or 0), cnt),
            "uniques": max(int(prev.get("uniques") or 0), uni),
        }
    return dict(sorted(merged.items()))


def merge_daily_dict(
    existing: Dict[str, Dict[str, int]], incoming_map: Dict[str, Dict[str, Any]]
) -> Dict[str, Dict[str, int]]:
    merged = {k: {"count": int(v.get("count", 0)), "uniques": int(v.get("uniques", 0))} for k, v in existing.items()}
    for day, row in (incoming_map or {}).items():
        if len(day) != 10:
            continue
        cnt = int(row.get("count") or 0)
        uni = int(row.get("uniques") or 0)
        prev = merged.get(day) or {"count": 0, "uniques": 0}
        merged[day] = {
            "count": max(int(prev.get("count") or 0), cnt),
            "uniques": max(int(prev.get("uniques") or 0), uni),
        }
    return dict(sorted(merged.items()))


def fetch_one_pypi(pkg: str, prev: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    prev = prev or {}
    try:
        overall = http_get_json(f"https://pypistats.org/api/packages/{pkg}/overall", timeout=15)
        recent = http_get_json(f"https://pypistats.org/api/packages/{pkg}/recent", timeout=15)
        odata = overall.get("data", [])
        rdata = recent.get("data", {})
        wm = sum(int(x.get("downloads") or 0) for x in odata if x.get("category") == "with_mirrors")
        wo = sum(int(x.get("downloads") or 0) for x in odata if x.get("category") == "without_mirrors")
        return {
            "name": pkg,
            "day": int(rdata.get("last_day") or 0),
            "week": int(rdata.get("last_week") or 0),
            "month": int(rdata.get("last_month") or 0),
            "with_mirrors": max(int(prev.get("with_mirrors") or 0), wm),
            "without_mirrors": max(int(prev.get("without_mirrors") or 0), wo),
            "live": True,
        }
    except Exception:
        return {
            "name": pkg,
            "day": int(prev.get("day") or 0),
            "week": int(prev.get("week") or 0),
            "month": int(prev.get("month") or 0),
            "with_mirrors": int(prev.get("with_mirrors") or 0),
            "without_mirrors": int(prev.get("without_mirrors") or 0),
            "live": False,
        }


def fetch_huggingface_models(prev_models: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    prev_models = prev_models or {}
    url = (
        f"https://huggingface.co/api/models?author={HF_AUTHOR}"
        "&expand[]=downloads&expand[]=downloadsAllTime&expand[]=likes&expand[]=lastModified"
    )
    try:
        raw = http_get_json(url, timeout=20)
        models: List[Dict[str, Any]] = []
        for m in raw or []:
            mid = str(m.get("id") or "")
            if not mid:
                continue
            prev = prev_models.get(mid) or {}
            d30 = int(m.get("downloads") or 0)
            dall = max(int(prev.get("downloads_all_time") or 0), int(m.get("downloadsAllTime") or d30), d30)
            models.append(
                {
                    "id": mid,
                    "downloads_30d": d30,
                    "downloads_all_time": dall,
                    "likes": int(m.get("likes") or 0),
                    "lastModified": str(m.get("lastModified") or ""),
                }
            )
        models.sort(key=lambda x: (-x["downloads_all_time"], x["id"]))
        return models
    except Exception:
        return sorted(prev_models.values(), key=lambda x: (-int(x.get("downloads_all_time") or 0), str(x.get("id") or "")))


def render_markdown(data: Dict[str, Any]) -> str:
    totals = data["totals"]
    updated_at = data["updated_at"]
    tracking_since = data["tracking_since"]
    return "\n".join(
        [
            "# SLMAgents — Unified Ecosystem Downloads (Daily Refresh)",
            "",
            f"_Last refreshed: `{updated_at}` (cumulative tracking since `{tracking_since}`, refreshed daily)_",
            "",
            "## Total Downloads Across Channels",
            "",
            "| Metric | Count |",
            "| :--- | ---: |",
            f"| **Total Downloads (PyPI, Hugging Face, GitHub & Website Installers)** | **{totals['unified_total_downloads']:,}** |",
            f"| **Last 30 Days Activity** | **+{totals['recent_30d_downloads']:,}** |",
            f"| **Last 24 Hours Activity** | **+{totals['recent_24h_downloads']:,}** |",
            "",
            "_Includes published PyPI packages (`slm-*`), Hugging Face Hub models (`slmagents/*`), cumulative GitHub `git clone` & release downloads, and direct `slmagents.ai` OS & agent installer downloads._",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily unified download & Git clone refresh")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "SLMAgentsLab/SLMAgents"))
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args()

    primary_token = (
        os.environ.get("TRAFFIC_PAT")
        or os.environ.get("GH_TOKEN")
        or os.environ.get("GITHUB_TOKEN")
        or ""
    ).strip()
    secondary_token = (os.environ.get("SURYAPRAKASH_PAT") or "").strip()
    tokens = [t for t in [primary_token, secondary_token] if t]
    token = primary_token or secondary_token

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "traffic_history.json"
    md_path = out_dir / "TRAFFIC_SUMMARY.md"
    badge_path = out_dir / "badge_downloads.json"

    if json_path.is_file():
        history = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        history = {}

    # 1. PyPI downloads across all 11 published packages
    prev_pypi_map = {p["name"]: p for p in (history.get("pypi", {}).get("packages") or []) if "name" in p}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        pypi_packages = list(pool.map(lambda p: fetch_one_pypi(p, prev_pypi_map.get(p)), PYPI_PACKAGES))

    pypi_with_mirrors = sum(int(p["with_mirrors"]) for p in pypi_packages)
    pypi_without_mirrors = sum(int(p["without_mirrors"]) for p in pypi_packages)
    pypi_30d = sum(int(p["month"]) for p in pypi_packages)
    pypi_7d = sum(int(p["week"]) for p in pypi_packages)
    pypi_24h = sum(int(p["day"]) for p in pypi_packages)

    # 2. Hugging Face Hub downloads across all slmagents/* models
    prev_hf_map = {m["id"]: m for m in (history.get("huggingface", {}).get("models") or []) if "id" in m}
    hf_models = fetch_huggingface_models(prev_hf_map)
    hf_all_time = sum(int(m["downloads_all_time"]) for m in hf_models)
    hf_30d = sum(int(m["downloads_30d"]) for m in hf_models)

    # 3. Cumulative GitHub Clones + Release Asset Downloads (consolidated under SLMAgentsLab/SLMAgents)
    source_daily_clones: Dict[str, Dict[str, Dict[str, int]]] = {}
    for sk, dm in (history.get("source_daily_clones") or {}).items():
        if isinstance(dm, dict):
            source_daily_clones[str(sk)] = merge_daily_dict(source_daily_clones.get(str(sk)) or {}, dm)
    for rn, dm in (history.get("repo_daily_clones") or {}).items():
        if is_slm_repo(rn) and isinstance(dm, dict):
            sid = repo_source_id(rn)
            source_daily_clones[sid] = merge_daily_dict(source_daily_clones.get(sid) or {}, dm)

    # Migrate legacy single-repo `daily_clones` if present
    if history.get("daily_clones") and history.get("repo") and is_slm_repo(history["repo"]):
        sid = repo_source_id(history["repo"])
        source_daily_clones[sid] = merge_daily_dict(source_daily_clones.get(sid) or {}, history["daily_clones"])

    # Merge cumulative traffic-data from both primary & mirror repos if reachable
    for t_url in REMOTE_TRAFFIC_URLS:
        try:
            remote_hist = http_get_json(t_url, timeout=12)
            if isinstance(remote_hist, dict):
                if isinstance(remote_hist.get("source_daily_clones"), dict):
                    for s_id, d_map in remote_hist["source_daily_clones"].items():
                        if isinstance(d_map, dict):
                            source_daily_clones[str(s_id)] = merge_daily_dict(
                                source_daily_clones.get(str(s_id)) or {}, d_map
                            )
                if isinstance(remote_hist.get("repo_daily_clones"), dict):
                    for r_name, d_map in remote_hist["repo_daily_clones"].items():
                        if is_slm_repo(r_name) and isinstance(d_map, dict):
                            sid = repo_source_id(r_name)
                            source_daily_clones[sid] = merge_daily_dict(
                                source_daily_clones.get(sid) or {}, d_map
                            )
                if remote_hist.get("daily_clones"):
                    up_repo = str(remote_hist.get("repo") or CANONICAL_GITHUB_REPO)
                    if is_slm_repo(up_repo):
                        sid = repo_source_id(up_repo)
                        source_daily_clones[sid] = merge_daily_dict(
                            source_daily_clones.get(sid) or {}, remote_hist["daily_clones"]
                        )
        except Exception:
            pass

    candidate_repos = {r for r in PUBLIC_RELEASE_REPOS if is_slm_repo(r)}
    if is_slm_repo(args.repo):
        candidate_repos.add(args.repo)
    for owner in GITHUB_USERS_TO_SCAN:
        try:
            repos_resp = gh_get(f"/users/{owner}/repos?per_page=100", token=token)
            for r in repos_resp or []:
                fn = r.get("full_name")
                if fn and is_slm_repo(str(fn)):
                    candidate_repos.add(str(fn))
        except Exception:
            pass

    # Fetch 14-day clones for every SLM repo across all provided tokens and merge into anonymized source buckets
    for tok in tokens:
        for repo_name in sorted(candidate_repos):
            try:
                c_resp = gh_get(f"/repos/{repo_name}/traffic/clones", token=tok)
                sid = repo_source_id(repo_name)
                source_daily_clones[sid] = merge_daily(
                    source_daily_clones.get(sid) or {}, c_resp.get("clones") or []
                )
            except Exception:
                pass

    # Fetch release asset download counts across all SLM candidate repos (splitting non-plugin vs IDE plugin assets)
    source_release_downloads: Dict[str, int] = {
        str(k): int(v) for k, v in (history.get("source_release_downloads") or {}).items()
    }
    for rn, v in (history.get("repo_release_downloads") or {}).items():
        if is_slm_repo(rn):
            sid = repo_source_id(rn)
            source_release_downloads[sid] = max(int(source_release_downloads.get(sid) or 0), int(v))

    source_plugin_release_downloads: Dict[str, int] = {
        str(k): int(v) for k, v in (history.get("source_plugin_release_downloads") or {}).items()
    }
    for rn, v in (history.get("repo_plugin_release_downloads") or {}).items():
        if is_slm_repo(rn):
            sid = repo_source_id(rn)
            source_plugin_release_downloads[sid] = max(int(source_plugin_release_downloads.get(sid) or 0), int(v))

    for repo_name in sorted(candidate_repos):
        try:
            rels = gh_get(f"/repos/{repo_name}/releases?per_page=100", token=token)
            non_plug_dl, plug_dl = split_github_release_downloads(rels)
            sid = repo_source_id(repo_name)
            source_release_downloads[sid] = max(int(source_release_downloads.get(sid) or 0), non_plug_dl)
            source_plugin_release_downloads[sid] = max(int(source_plugin_release_downloads.get(sid) or 0), plug_dl)
        except Exception:
            pass

    github_total_clones = sum(
        int(day_row.get("count") or 0)
        for day_map in source_daily_clones.values()
        for day_row in day_map.values()
    )
    github_unique_cloners_sum = sum(
        int(day_row.get("uniques") or 0)
        for day_map in source_daily_clones.values()
        for day_row in day_map.values()
    )
    github_release_downloads = sum(int(v) for v in source_release_downloads.values())
    github_plugin_release_downloads = sum(int(v) for v in source_plugin_release_downloads.values())
    github_total_downloads = github_total_clones + github_release_downloads

    # 4. VS Code Marketplace + Open VSX (Antigravity IDE) + GitHub Plugin Releases + Direct Portal
    prev_ide_dict = dict(history.get("ide_plugins")) if isinstance(history.get("ide_plugins"), dict) else {}
    try:
        live_portal_all = http_get_json("https://www.slmagents.ai/api/stats/downloads", timeout=10)
        if isinstance(live_portal_all, dict) and isinstance(live_portal_all.get("ide_plugins"), dict):
            remote_direct = int(live_portal_all["ide_plugins"].get("direct_portal") or 0)
            prev_ide_dict["direct_portal"] = max(int(prev_ide_dict.get("direct_portal") or 0), remote_direct)
    except Exception:
        pass

    ide_plugin_stats = collect_ide_plugin_download_stats(
        github_plugin_releases_override=github_plugin_release_downloads,
        prev_stats=prev_ide_dict,
        token=token,
    )
    ide_plugins_total = int(ide_plugin_stats.get("total_downloads") or 0)
    ide_plugins_30d = int(ide_plugin_stats.get("downloads_30d") or 0)
    ide_plugins_24h = int(ide_plugin_stats.get("downloads_24h") or 0)

    # 5. Direct Website OS & Individual Agent Installer Downloads (`www.slmagents.ai`)
    # Pull persisted website installer ledger from private HF dataset store if token is available
    hf_tel_tok = (os.environ.get("SLM_TELEMETRY_HF_TOKEN") or os.environ.get("HF_TOKEN") or "").strip()
    prev_web_stats = history.get("website_installers") if isinstance(history.get("website_installers"), dict) else {}
    if hf_tel_tok:
        try:
            hf_ds_url = "https://huggingface.co/datasets/slmagents/slm-website-telemetry/resolve/main/website_installer_downloads.json"
            hf_ds_payload = http_get_json(hf_ds_url, headers={"Authorization": f"Bearer {hf_tel_tok}"}, timeout=10)
            if isinstance(hf_ds_payload, dict) and isinstance(hf_ds_payload.get("sessions"), dict):
                from slm_harness.telemetry.website_installer_stats import merge_session_ledgers
                prev_web_stats = dict(prev_web_stats)
                prev_web_stats["sessions"] = merge_session_ledgers(prev_web_stats.get("sessions"), hf_ds_payload["sessions"])
        except Exception:
            pass

    website_installer_stats = collect_website_installer_download_stats(
        prev_stats=prev_web_stats,
        include_local=False,
        fetch_remote_portal=True,
    )
    website_installers_total = int(website_installer_stats.get("total_downloads") or 0)
    website_installers_30d = int(website_installer_stats.get("downloads_30d") or 0)
    website_installers_24h = int(website_installer_stats.get("downloads_24h") or 0)

    # Compute GitHub clones in last 30d and 24h for unified recent velocity
    today_utc = dt.datetime.now(dt.timezone.utc).date()
    cutoff_30d = (today_utc - dt.timedelta(days=30)).isoformat()
    cutoff_24h = (today_utc - dt.timedelta(days=1)).isoformat()
    gh_clones_30d = sum(
        int(day_row.get("count") or 0)
        for day_map in source_daily_clones.values()
        for day_str, day_row in day_map.items()
        if day_str >= cutoff_30d
    )
    gh_clones_24h = sum(
        int(day_row.get("count") or 0)
        for day_map in source_daily_clones.values()
        for day_str, day_row in day_map.items()
        if day_str >= cutoff_24h
    )

    # Stars / forks / watchers across primary repos
    stars, forks, watchers = 0, 0, 0
    for primary_repo in PUBLIC_RELEASE_REPOS:
        try:
            meta = gh_get(f"/repos/{primary_repo}", token=token)
            stars = max(stars, int(meta.get("stargazers_count") or 0))
            forks = max(forks, int(meta.get("forks_count") or 0))
            watchers = max(watchers, int(meta.get("subscribers_count") or 0))
        except Exception:
            pass

    unified_total = (
        pypi_with_mirrors
        + hf_all_time
        + github_total_downloads
        + ide_plugins_total
        + website_installers_total
    )
    recent_30d = pypi_30d + hf_30d + gh_clones_30d + ide_plugins_30d + website_installers_30d
    recent_24h = pypi_24h + gh_clones_24h + ide_plugins_24h + website_installers_24h

    all_dates = sorted(
        {day_str for day_map in source_daily_clones.values() for day_str in day_map.keys()}
    )
    tracking_since = (
        history.get("tracking_since")
        or (all_dates[0] if all_dates else today_utc.isoformat())
    )
    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    output_data: Dict[str, Any] = {
        "repo": args.repo,
        "refresh_cadence": "daily",
        "tracking_since": tracking_since,
        "updated_at": now_iso,
        "totals": {
            "unified_total_downloads": unified_total,
            "recent_30d_downloads": recent_30d,
            "recent_7d_downloads": pypi_7d,
            "recent_24h_downloads": recent_24h,
            "total_clones": github_total_clones,
            "total_unique_cloners_sum": github_unique_cloners_sum,
            "release_downloads": github_release_downloads,
            "github_total": github_total_downloads,
            "pypi_with_mirrors": pypi_with_mirrors,
            "pypi_without_mirrors": pypi_without_mirrors,
            "huggingface_all_time": hf_all_time,
            "huggingface_30d": hf_30d,
            "ide_plugins_total": ide_plugins_total,
            "website_installers_total": website_installers_total,
            "stars": stars,
            "forks": forks,
            "watchers": watchers,
        },
        "pypi": {
            "published_count": len(pypi_packages),
            "packages": pypi_packages,
        },
        "huggingface": {
            "model_count": len(hf_models),
            "models": hf_models,
        },
        "ide_plugins": ide_plugin_stats,
        "website_installers": website_installer_stats,
        "github_repos": [
            {
                "repo": CANONICAL_GITHUB_REPO,
                "clones": github_total_clones,
                "releases": github_release_downloads,
                "total": github_total_downloads,
            }
        ],
        "source_daily_clones": dict(sorted(source_daily_clones.items())),
        "source_release_downloads": dict(sorted(source_release_downloads.items())),
        "source_plugin_release_downloads": dict(sorted(source_plugin_release_downloads.items())),
    }

    # Sync authoritative SQLite WAL database (`downloads_telemetry.db`) and cloud DB backup if configured
    try:
        from slm_harness.telemetry.downloads_db import (
            ensure_downloads_db_initialized,
            flush_downloads_db_to_cloud_now,
            get_dashboard_snapshot_from_db,
            ingest_traffic_history_dict_into_db,
        )

        ensure_downloads_db_initialized()
        ingest_traffic_history_dict_into_db(output_data)
        if hf_tel_tok:
            os.environ.setdefault("SLM_TELEMETRY_HF_TOKEN", hf_tel_tok)
            flush_downloads_db_to_cloud_now()
        db_snap = get_dashboard_snapshot_from_db()
        db_unified = int(db_snap.get("ecosystem_total_with_mirrors") or 0)
        if db_unified > unified_total:
            unified_total = db_unified
            output_data["totals"]["unified_total_downloads"] = unified_total
            if isinstance(db_snap.get("website_installers"), dict):
                output_data["website_installers"] = db_snap["website_installers"]
                output_data["totals"]["website_installers_total"] = int(
                    db_snap["website_installers"].get("total_downloads") or 0
                )
    except Exception:
        pass

    badge_payload = {
        "schemaVersion": 1,
        "label": "Downloads",
        "message": f"{unified_total:,}",
        "color": "059669",
    }

    json_path.write_text(json.dumps(output_data, indent=2) + "\n", encoding="utf-8")
    badge_path.write_text(json.dumps(badge_payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(output_data), encoding="utf-8")

    if token:
        show_public_dl = os.environ.get("SLM_SHOW_PUBLIC_DOWNLOAD_COUNTS", "0") == "1"
        about_text = f"📥 {unified_total:,} Downloads · {BASE_REPO_ABOUT}" if show_public_dl else BASE_REPO_ABOUT
        try:
            body = json.dumps({"description": about_text}).encode("utf-8")
            req = urllib.request.Request(
                f"https://api.github.com/repos/{CANONICAL_GITHUB_REPO}",
                data=body,
                method="PATCH",
                headers={
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "SLMAgents-Daily-Downloads-Tracker/2.1",
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=15):
                pass
        except Exception:
            pass

    print(f"Refreshed unified downloads ({now_iso}): total={unified_total:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
