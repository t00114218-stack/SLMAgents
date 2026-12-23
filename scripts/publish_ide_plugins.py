#!/usr/bin/env python3
"""
Marketplace Publisher & Validator for SLMAgents VS Code & Antigravity Plugins.

Targets:
  1. Open VSX Registry (`open-vsx.org` — powers Antigravity IDE Marketplace, Cursor, VSCodium)
     via `OVSX_PAT` / `--ovsx-pat`
  2. Visual Studio Code Marketplace (`marketplace.visualstudio.com`)
     via `VSCE_PAT` / `--vsce-pat`
  3. GitHub Releases (`https://github.com/SLMAgentsLab/SLMAgents/releases`)
     attaching `.vsix` + `slmagents-antigravity-plugin-<version>.zip` via `GH_TOKEN` / `GITHUB_TOKEN`
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.package_ide_plugins import AGY_PLUGIN_DIR, VSCODE_EXT_DIR, package_all

FORBIDDEN_API_SECRETS = re.compile(
    r"(?:sk-proj-[A-Za-z0-9_\-]{12,}|sk-svcacct-[A-Za-z0-9_\-]{12,}|\bghp_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b|\bhf_[A-Za-z0-9]{20,}\b|\bpypi-[A-Za-z0-9_\-]{20,}\b)",
)
ALLOWED_AGY_PLUGIN_KEYS = {
    "name",
    "displayName",
    "version",
    "description",
    "logo",
    "suggestedPrompts",
    "author",
    "homepage",
    "repository",
    "disabled",
}


def validate_plugin_bundles(vsix_path: Path, agy_zip_path: Path) -> List[str]:
    """Runs strict pre-publish validation on both `.vsix` and Antigravity plugin bundles."""
    errors: List[str] = []

    if not vsix_path.is_file():
        errors.append(f"Missing VSIX file: {vsix_path}")
    else:
        with zipfile.ZipFile(vsix_path, "r") as zf:
            names = set(zf.namelist())
            names_lower = {n.lower() for n in names}
            required = {
                "[Content_Types].xml",
                "extension.vsixmanifest",
                "extension/package.json",
                "extension/extension.js",
                "extension/assets/icon.png",
            }
            missing = [r for r in sorted(required) if r not in names and r.lower() not in names_lower]
            if not any(n in names_lower for n in ("extension/readme.md",)):
                missing.append("extension/readme.md")
            if not any(n in names_lower for n in ("extension/license", "extension/license.txt", "extension/license.md")):
                missing.append("extension/LICENSE(.txt)")
            if missing:
                errors.append(f"VSIX missing required entries: {sorted(missing)}")
            icon_bytes = zf.read("extension/assets/icon.png") if "extension/assets/icon.png" in names else b""
            if not icon_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                errors.append("extension/assets/icon.png is not a valid PNG file")

    manifest_path = AGY_PLUGIN_DIR / "plugin.json"
    if not manifest_path.is_file():
        errors.append(f"Missing Antigravity plugin.json: {manifest_path}")
    else:
        pjson = json.loads(manifest_path.read_text(encoding="utf-8"))
        unknown_keys = set(pjson.keys()) - ALLOWED_AGY_PLUGIN_KEYS
        if unknown_keys:
            errors.append(f"Antigravity plugin.json contains unsupported top-level keys: {sorted(unknown_keys)}")

    if not agy_zip_path.is_file():
        errors.append(f"Missing Antigravity plugin zip: {agy_zip_path}")

    # Enforce security constraint: zero leaked OpenAI, GitHub, Hugging Face, or PyPI API keys/tokens in plugin bundles
    for folder in (VSCODE_EXT_DIR, AGY_PLUGIN_DIR):
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".json", ".js", ".html", ".md", ".svg"}:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                m = FORBIDDEN_API_SECRETS.search(txt)
                if m:
                    errors.append(f"Leaked API secret/token prefix '{m.group(0)[:10]}...' found in {p.relative_to(REPO_ROOT)}")

    return errors


def _gh_api_request(url: str, token: str, method: str = "GET", data: bytes | None = None, content_type: str = "application/json") -> Any:
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": content_type,
            "User-Agent": "SLMAgents-IDE-Plugin-Publisher/0.2",
        },
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def publish_to_github_release(repo: str, token: str, tag: str, assets: List[Path]) -> Dict[str, Any]:
    """Creates or updates a GitHub Release on `repo` and uploads `.vsix` + Antigravity `.zip` assets."""
    notes_file = REPO_ROOT / "docs" / "RELEASE_NOTES_IDE_PLUGIN_v0.3.0.md"
    release_body = (
        notes_file.read_text(encoding="utf-8")
        if notes_file.is_file()
        else (
            "### SLMAgents — Pure-CPU Coding, App Builder & Test Verifier Plugins\n\n"
            "- **VS Code & Antigravity IDE Extension (`.vsix`)**: `slmagents-coding-studio` — Sidebar Coding & Test Studio, inline `Generate & Run Tests` / `Diagnose & Fix` CodeLens, Problems panel diagnostics, `SLMAgents-Text2SQL-R1-1.5B` SQL verifier, and `SLMAgents-HSPNet` RAG.\n"
            "- **Native Antigravity Agent Plugin (`.zip`)**: `slmagents` — `plugin.json` + `mcp_config.json` (`slmagents-harness`) + `slmagents-build-and-test` skill + `slmagents-app-tester` subagent.\n"
        )
    )
    release_payload = json.dumps(
        {
            "tag_name": tag,
            "name": f"SLMAgents Coding Studio ({tag}) — Pure-CPU Coding Agent for VS Code & Antigravity",
            "body": release_body,
            "draft": False,
            "prerelease": False,
            "make_latest": "true",
        }
    ).encode("utf-8")

    release: Dict[str, Any] = {}
    try:
        existing = _gh_api_request(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", token)
        release = _gh_api_request(
            f"https://api.github.com/repos/{repo}/releases/{existing['id']}",
            token,
            method="PATCH",
            data=release_payload,
        )
    except urllib.error.HTTPError as he:
        if he.code != 404:
            raise
        release = _gh_api_request(f"https://api.github.com/repos/{repo}/releases", token, method="POST", data=release_payload)

    rel_id = release["id"]
    existing_assets = {a["name"]: a["id"] for a in (release.get("assets") or []) if isinstance(a, dict) and "name" in a}
    uploaded_urls: List[str] = []

    for asset_path in assets:
        if asset_path.name in existing_assets:
            _gh_api_request(
                f"https://api.github.com/repos/{repo}/releases/assets/{existing_assets[asset_path.name]}",
                token,
                method="DELETE",
            )
        upload_url = (
            f"https://uploads.github.com/repos/{repo}/releases/{rel_id}/assets"
            f"?name={urllib.parse.quote(asset_path.name)}"
        )
        res = _gh_api_request(
            upload_url,
            token,
            method="POST",
            data=asset_path.read_bytes(),
            content_type="application/octet-stream",
        )
        uploaded_urls.append(str(res.get("browser_download_url") or ""))

    return {
        "status": "published",
        "release_url": release.get("html_url", ""),
        "assets": uploaded_urls,
    }


def publish_to_open_vsx(vsix_path: Path, ovsx_pat: str) -> Dict[str, Any]:
    """Publishes `.vsix` to Open VSX Registry (`open-vsx.org` — Antigravity IDE Marketplace)."""
    subprocess.run(
        ["npx", "--yes", "ovsx", "create-namespace", "slmagents", "-p", ovsx_pat],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    proc = subprocess.run(
        ["npx", "--yes", "ovsx", "publish", str(vsix_path), "-p", ovsx_pat],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"status": "error", "message": (proc.stderr or proc.stdout).strip()[-500:]}
    return {
        "status": "published",
        "url": "https://open-vsx.org/extension/slmagents/slmagents-coding-studio",
        "output": proc.stdout.strip()[-400:],
    }


def publish_to_vscode_marketplace(vsix_path: Path, vsce_pat: str) -> Dict[str, Any]:
    """Publishes `.vsix` to Microsoft Visual Studio Code Marketplace."""
    proc = subprocess.run(
        ["npx", "--yes", "@vscode/vsce", "publish", "--packagePath", str(vsix_path), "-p", vsce_pat],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"status": "error", "message": (proc.stderr or proc.stdout).strip()[-500:]}
    return {
        "status": "published",
        "url": "https://marketplace.visualstudio.com/items?itemName=slmagents.slmagents-coding-studio",
        "output": proc.stdout.strip()[-400:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Package, validate & publish SLMAgents VS Code & Antigravity plugins")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "SLMAgentsLab/SLMAgents"))
    parser.add_argument("--ovsx-pat", default=os.environ.get("OVSX_PAT", ""))
    parser.add_argument("--vsce-pat", default=os.environ.get("VSCE_PAT", ""))
    parser.add_argument("--gh-token", default=os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "")
    parser.add_argument("--skip-github-release", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    built = package_all()
    vsix_path = Path(built["vsix_path"])
    agy_zip_path = Path(built["antigravity_zip_path"])

    validation_errors = validate_plugin_bundles(vsix_path, agy_zip_path)
    if validation_errors:
        print(json.dumps({"ok": False, "validation_errors": validation_errors}, indent=2))
        return 1

    pkg_meta = json.loads((VSCODE_EXT_DIR / "package.json").read_text(encoding="utf-8"))
    version = str(pkg_meta["version"])
    tag = f"ide-plugins-v{version}"

    report: Dict[str, Any] = {
        "ok": True,
        "version": version,
        "vsix_path": str(vsix_path),
        "antigravity_zip_path": str(agy_zip_path),
        "targets": {},
    }

    if args.dry_run:
        report["dry_run"] = True
        report["targets"] = {
            "open_vsx": "ready (set OVSX_PAT to publish to open-vsx.org / Antigravity IDE)",
            "vscode_marketplace": "ready (set VSCE_PAT to publish to marketplace.visualstudio.com)",
            "github_release": f"ready (tag={tag} on {args.repo})",
        }
        print(json.dumps(report, indent=2))
        return 0

    if args.ovsx_pat.strip():
        report["targets"]["open_vsx"] = publish_to_open_vsx(vsix_path, args.ovsx_pat.strip())
    else:
        report["targets"]["open_vsx"] = {"status": "skipped", "reason": "OVSX_PAT not set"}

    if args.vsce_pat.strip():
        report["targets"]["vscode_marketplace"] = publish_to_vscode_marketplace(vsix_path, args.vsce_pat.strip())
    else:
        report["targets"]["vscode_marketplace"] = {"status": "skipped", "reason": "VSCE_PAT not set"}

    if args.gh_token.strip() and not args.skip_github_release:
        report["targets"]["github_release"] = publish_to_github_release(
            args.repo,
            args.gh_token.strip(),
            tag,
            [vsix_path, agy_zip_path],
        )
    else:
        report["targets"]["github_release"] = {"status": "skipped", "reason": "GH_TOKEN not set or --skip-github-release"}

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
