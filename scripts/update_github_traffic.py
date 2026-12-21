#!/usr/bin/env python3
"""
Cumulative GitHub Traffic Logger for SLMAgents.

GitHub only retains rolling 14-day clone/view traffic. This script fetches the
current 14-day windows from the GitHub REST API, merges them idempotently by
UTC date into `traffic_history.json`, and regenerates `TRAFFIC_SUMMARY.md`
with cumulative all-time totals.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


def gh_get(path: str, token: str) -> Any:
    req = urllib.request.Request(
        f"https://api.github.com{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "SLMAgents-Traffic-Logger",
            "Authorization": f"Bearer {token}",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def merge_daily(existing: Dict[str, Dict[str, int]], incoming: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    merged = {k: dict(v) for k, v in existing.items()}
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


def render_markdown(data: Dict[str, Any]) -> str:
    repo = data["repo"]
    totals = data["totals"]
    clones_days = data.get("daily_clones") or {}
    views_days = data.get("daily_views") or {}
    all_days = sorted(set(clones_days.keys()) | set(views_days.keys()), reverse=True)

    lines = [
        f"# Cumulative GitHub Traffic — `{repo}`",
        "",
        f"_Last updated: `{data['updated_at']}` (tracking since `{data['tracking_since']}`)_",
        "",
        "## All-Time Logged Totals",
        "",
        "| Metric | Cumulative Total |",
        "| :--- | ---: |",
        f"| **Total Git Clones** | **{totals['total_clones']:,}** |",
        f"| **Daily Unique Cloners (sum)** | **{totals['total_unique_cloners_sum']:,}** |",
        f"| **Total Web Views** | **{totals['total_views']:,}** |",
        f"| **Daily Unique Visitors (sum)** | **{totals['total_unique_visitors_sum']:,}** |",
        f"| **Release Asset Downloads** | **{totals['release_downloads']:,}** |",
        f"| **Stars / Forks / Watchers** | **{totals['stars']:,} / {totals['forks']:,} / {totals['watchers']:,}** |",
        "",
        "## Daily History (Most Recent 60 Days)",
        "",
        "| Date (UTC) | Clones | Unique Cloners | Web Views | Unique Visitors |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for day in all_days[:60]:
        c = clones_days.get(day) or {"count": 0, "uniques": 0}
        v = views_days.get(day) or {"count": 0, "uniques": 0}
        lines.append(f"| {day} | {c['count']} | {c['uniques']} | {v['count']} | {v['uniques']} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge GitHub 14-day traffic into cumulative history")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "t00114218-stack/SLMAgents"))
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args()

    token = (os.environ.get("TRAFFIC_PAT") or os.environ.get("GH_TOKEN") or "").strip()
    if not token:
        print(
            "::error::TRAFFIC_PAT secret is not set. Create a fine-grained PAT for this repo "
            "with Repository Permissions -> Administration: Read-only and add it as Actions secret TRAFFIC_PAT.",
            file=sys.stderr,
        )
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "traffic_history.json"
    md_path = out_dir / "TRAFFIC_SUMMARY.md"

    if json_path.is_file():
        history = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        history = {
            "repo": args.repo,
            "tracking_since": "",
            "updated_at": "",
            "daily_clones": {},
            "daily_views": {},
            "totals": {},
        }

    try:
        repo_meta = gh_get(f"/repos/{args.repo}", token)
        clones_resp = gh_get(f"/repos/{args.repo}/traffic/clones", token)
        views_resp = gh_get(f"/repos/{args.repo}/traffic/views", token)
        releases_resp = gh_get(f"/repos/{args.repo}/releases?per_page=100", token)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")[:300]
        print(f"::error::GitHub API error HTTP {exc.code}: {body}", file=sys.stderr)
        return 1

    daily_clones = merge_daily(history.get("daily_clones") or {}, clones_resp.get("clones") or [])
    daily_views = merge_daily(history.get("daily_views") or {}, views_resp.get("views") or [])

    release_downloads = sum(
        int(asset.get("download_count") or 0)
        for rel in (releases_resp or [])
        for asset in (rel.get("assets") or [])
    )

    all_dates = sorted(set(daily_clones.keys()) | set(daily_views.keys()))
    tracking_since = history.get("tracking_since") or (all_dates[0] if all_dates else dt.datetime.now(dt.timezone.utc).date().isoformat())

    history["repo"] = args.repo
    history["tracking_since"] = tracking_since
    history["updated_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    history["daily_clones"] = daily_clones
    history["daily_views"] = daily_views
    history["totals"] = {
        "total_clones": sum(int(v["count"]) for v in daily_clones.values()),
        "total_unique_cloners_sum": sum(int(v["uniques"]) for v in daily_clones.values()),
        "total_views": sum(int(v["count"]) for v in daily_views.values()),
        "total_unique_visitors_sum": sum(int(v["uniques"]) for v in daily_views.values()),
        "release_downloads": release_downloads,
        "stars": int(repo_meta.get("stargazers_count") or 0),
        "forks": int(repo_meta.get("forks_count") or 0),
        "watchers": int(repo_meta.get("subscribers_count") or 0),
    }

    json_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(history), encoding="utf-8")
    print(f"Updated {args.repo} cumulative traffic: {history['totals']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
