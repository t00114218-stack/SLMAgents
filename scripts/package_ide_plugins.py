#!/usr/bin/env python3
"""
Deterministic Offline Packager for SLMAgents IDE & Antigravity Plugins.

Produces:
  1. `dist/ide_plugins/slmagents-coding-studio-<version>.vsix`
     Standards-compliant Open Packaging Convention (`.vsix`) bundle installable in:
       - Visual Studio Code (`code --install-extension ...` & VS Code Marketplace)
       - Antigravity IDE (`agy --install-extension ...` & Open VSX Registry)
       - Cursor / Windsurf / VSCodium
  2. `dist/ide_plugins/slmagents-antigravity-plugin-<version>.zip`
     Native Antigravity Agent Plugin bundle (`plugin.json` + `mcp_config.json` +
     `skills/` + `agents/` + `rules/AGENTS.md` + `assets/logo.svg`).
"""

from __future__ import annotations

import json
import os
import struct
import xml.sax.saxutils as saxutils
import zipfile
import zlib
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
VSCODE_EXT_DIR = REPO_ROOT / "ide_extensions" / "vscode-slmagents"
AGY_PLUGIN_DIR = REPO_ROOT / "ide_extensions" / "antigravity-plugin" / "slmagents"
OUT_DIR = REPO_ROOT / "dist" / "ide_plugins"


def generate_extension_icon_png(target_path: Path, size: int = 128) -> Path:
    """Renders a crisp 128x128 RGBA PNG icon (emerald CPU chip motif on slate navy) using pure stdlib."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    margin = int(size * 0.10)
    chip_min = int(size * 0.27)
    chip_max = int(size * 0.73)
    core_min = int(size * 0.40)
    core_max = int(size * 0.60)
    pin_positions = [int(size * 0.36), int(size * 0.50), int(size * 0.64)]

    for y in range(size):
        row = bytearray([0])  # filter type 0 (None)
        for x in range(size):
            # Transparent 10% outer margin with rounded dark badge
            in_badge = (margin <= x < size - margin) and (margin <= y < size - margin)
            if not in_badge:
                row.extend((0, 0, 0, 0))
                continue

            # Corner rounding
            r_rad = 18
            cx = min(max(x, margin + r_rad), size - margin - 1 - r_rad)
            cy = min(max(y, margin + r_rad), size - margin - 1 - r_rad)
            if (x - cx) ** 2 + (y - cy) ** 2 > r_rad ** 2:
                row.extend((0, 0, 0, 0))
                continue

            # Base badge color (#0f172a)
            r, g, b, a = 15, 23, 42, 255

            # Emerald CPU pins
            is_pin = False
            for p in pin_positions:
                if abs(x - p) <= 2 and ((margin + 10 <= y <= chip_min) or (chip_max <= y <= size - margin - 10)):
                    is_pin = True
                if abs(y - p) <= 2 and ((margin + 10 <= x <= chip_min) or (chip_max <= x <= size - margin - 10)):
                    is_pin = True

            # Outer chip frame
            on_chip_border = (
                chip_min <= x <= chip_max
                and chip_min <= y <= chip_max
                and (
                    abs(x - chip_min) <= 3
                    or abs(x - chip_max) <= 3
                    or abs(y - chip_min) <= 3
                    or abs(y - chip_max) <= 3
                )
            )
            # Inner glowing core (#10b981 / #34d399)
            in_core = core_min <= x <= core_max and core_min <= y <= core_max

            if in_core:
                r, g, b = 16, 185, 129
            elif on_chip_border or is_pin:
                r, g, b = 52, 211, 153
            elif chip_min < x < chip_max and chip_min < y < chip_max:
                r, g, b = 22, 36, 62

            row.extend((r, g, b, a))
        rows.append(bytes(row))

    raw_data = b"".join(rows)

    def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw_data, level=9)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    target_path.write_bytes(png_bytes)
    return target_path


def _build_content_types_xml() -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="json" ContentType="application/json"/>\n'
        '  <Default Extension="js" ContentType="application/javascript"/>\n'
        '  <Default Extension="html" ContentType="text/html"/>\n'
        '  <Default Extension="md" ContentType="text/markdown"/>\n'
        '  <Default Extension="png" ContentType="image/png"/>\n'
        '  <Default Extension="svg" ContentType="image/svg+xml"/>\n'
        '  <Default Extension="vsixmanifest" ContentType="text/xml"/>\n'
        '  <Default Extension="xml" ContentType="text/xml"/>\n'
        '  <Override PartName="/extension/LICENSE" ContentType="text/plain"/>\n'
        "</Types>\n"
    )


def _build_vsix_manifest(pkg: Dict[str, object]) -> str:
    name = saxutils.escape(str(pkg["name"]))
    publisher = saxutils.escape(str(pkg["publisher"]))
    version = saxutils.escape(str(pkg["version"]))
    display_name = saxutils.escape(str(pkg.get("displayName") or name))
    description = saxutils.escape(str(pkg.get("description") or ""))
    categories = saxutils.escape(",".join(pkg.get("categories") or ["AI", "Testing"]))
    tags = saxutils.escape(",".join(pkg.get("keywords") or ["slmagents", "antigravity"]))
    engine = saxutils.escape(str((pkg.get("engines") or {}).get("vscode", "^1.85.0")))
    repo_url = saxutils.escape(str((pkg.get("repository") or {}).get("url", "https://github.com/t00114218-stack/SLMAgents")))
    homepage = saxutils.escape(str(pkg.get("homepage") or "https://www.slmagents.ai"))

    return f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="{name}" Version="{version}" Publisher="{publisher}" />
    <DisplayName>{display_name}</DisplayName>
    <Description xml:space="preserve">{description}</Description>
    <Tags>{tags}</Tags>
    <Categories>{categories}</Categories>
    <GalleryFlags>Public</GalleryFlags>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{engine}" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionDependencies" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionPack" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="workspace" />
      <Property Id="Microsoft.VisualStudio.Services.Links.Source" Value="{repo_url}" />
      <Property Id="Microsoft.VisualStudio.Services.Links.Getstarted" Value="{homepage}" />
      <Property Id="Microsoft.VisualStudio.Services.Links.GitHub" Value="{repo_url}" />
    </Properties>
    <License>extension/LICENSE</License>
    <Icon>extension/assets/icon.png</Icon>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code" />
  </Installation>
  <Dependencies />
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.Changelog" Path="extension/CHANGELOG.md" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.License" Path="extension/LICENSE" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Icons.Default" Path="extension/assets/icon.png" Addressable="true" />
  </Assets>
</PackageManifest>
"""


def build_vscode_vsix(out_dir: Path = OUT_DIR) -> Tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    icon_path = VSCODE_EXT_DIR / "assets" / "icon.png"
    if not icon_path.is_file():
        generate_extension_icon_png(icon_path)

    pkg = json.loads((VSCODE_EXT_DIR / "package.json").read_text(encoding="utf-8"))
    version = str(pkg["version"])
    vsix_name = f"{pkg['name']}-{version}.vsix"
    vsix_path = out_dir / vsix_name

    with zipfile.ZipFile(vsix_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _build_content_types_xml())
        zf.writestr("extension.vsixmanifest", _build_vsix_manifest(pkg))
        for root, dirs, files in os.walk(VSCODE_EXT_DIR):
            dirs[:] = [d for d in sorted(dirs) if d not in {"node_modules", ".git", "__pycache__"}]
            for fn in sorted(files):
                if fn.startswith(".") or fn.endswith(".vsix"):
                    continue
                full_p = Path(root) / fn
                rel_p = full_p.relative_to(VSCODE_EXT_DIR).as_posix()
                zf.write(full_p, arcname=f"extension/{rel_p}")

    return vsix_path, vsix_name


def build_antigravity_plugin_zip(out_dir: Path = OUT_DIR) -> Tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = AGY_PLUGIN_DIR / "plugin.json"
    version = "0.2.0"
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        version = str(manifest.get("version") or "0.2.0")

    zip_name = f"slmagents-antigravity-plugin-{version}.zip"
    zip_path = out_dir / zip_name

    if AGY_PLUGIN_DIR.is_dir():
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(AGY_PLUGIN_DIR):
                dirs[:] = [d for d in sorted(dirs) if d not in {".git", "__pycache__"}]
                for fn in sorted(files):
                    if fn.startswith("."):
                        continue
                    full_p = Path(root) / fn
                    rel_p = full_p.relative_to(AGY_PLUGIN_DIR).as_posix()
                    zf.write(full_p, arcname=f"slmagents/{rel_p}")

    return zip_path, zip_name


def package_all(out_dir: Path = OUT_DIR) -> Dict[str, str]:
    vsix_path, vsix_name = build_vscode_vsix(out_dir)
    result = {
        "vsix_path": str(vsix_path),
        "vsix_name": vsix_name,
    }
    if AGY_PLUGIN_DIR.is_dir():
        zip_path, zip_name = build_antigravity_plugin_zip(out_dir)
        result["antigravity_zip_path"] = str(zip_path)
        result["antigravity_zip_name"] = zip_name
    return result


if __name__ == "__main__":
    info = package_all()
    print(json.dumps(info, indent=2))
