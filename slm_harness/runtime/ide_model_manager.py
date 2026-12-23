"""
IDE Pure-CPU Model Selector, On-Demand Downloader & Custom Hugging Face URL Importer.

Supports:
  1. `orchestrator` ("SLM Orchestrator — Auto"): uses SLMAgents' <35ms Cascade Router & 27 specialists
     to select the optimal local CPU model per task automatically.
  2. Built-in Pure-CPU SLMAgents engines & custom models (`SLM Nano Engine`, `SLM Fast Coder Engine`,
     `SLM Coder Engine`, `SLM Core Engine`, `SLM Power Engine`, `SLMAgents-Text2SQL-R1-1.5B`,
     `SLMAgents-HSPNet`), downloading quantized GGUF / ONNX CPU weights on demand when selected.
  3. User-added Hugging Face CPU models (`add_huggingface_cpu_model`): accepts any Hugging Face
     repository URL, `.gguf` file URL, or `owner/repo` slug, verifies CPU GGUF / ONNX weights,
     downloads them locally into `<models_dir>/custom/`, and registers them into `MODEL_CATALOG`.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..config import MODEL_CATALOG, USER_MODELS_DIR, ModelSpec, get_config
from . import get_runtime

_CUSTOM_MODELS_LOCK = threading.Lock()

BUILTIN_CPU_MODEL_OPTIONS: List[Dict[str, Any]] = [
    {
        "id": "orchestrator",
        "catalog_id": "orchestrator",
        "label": "SLM Orchestrator (Auto)",
        "description": "Auto-routes each task across the best CPU model (Coder, Planner, SLMAgents-Text2SQL-R1-1.5B, SLMAgents-HSPNet)",
        "size_label": "Auto",
        "backend": "orchestrator",
        "custom": False,
    },
    {
        "id": "qwen3.5-0.8b-gguf",
        "catalog_id": "qwen3.5-0.8b-gguf",
        "label": "Qwen3.5-0.8B (Q8_0 GGUF · CPU)",
        "description": "Ultra-fast ~40 tok/s lightweight CPU model for instant Web UIs, coding & Q&A",
        "size_label": "774 MB",
        "backend": "gguf",
        "custom": False,
    },
    {
        "id": "qwen2.5-coder-1.5b-onnx",
        "catalog_id": "qwen2.5-coder-1.5b-onnx",
        "label": "Qwen2.5-Coder-1.5B-Instruct (INT8 ONNX · CPU)",
        "description": "Fast low-RAM quantized CPU coding, Web UI & unit-test model",
        "size_label": "1.4 GB",
        "backend": "onnx",
        "custom": False,
    },
    {
        "id": "qwen2.5-coder-3b-onnx",
        "catalog_id": "qwen2.5-coder-3b-onnx",
        "label": "Qwen2.5-Coder-3B-Instruct (INT4 ONNX · CPU)",
        "description": "Balanced multi-file CPU coding, refactoring & AST repair model",
        "size_label": "1.9 GB",
        "backend": "onnx",
        "custom": False,
    },
    {
        "id": "qwen3-4b-gguf",
        "catalog_id": "qwen3-4b-gguf",
        "label": "Qwen3-4B-Instruct-2507 (Q4_K_M GGUF · CPU)",
        "description": "Strong local CPU architecture planning, reasoning & full-stack coding model",
        "size_label": "2.5 GB",
        "backend": "gguf",
        "custom": False,
    },
    {
        "id": "qwen3-8b-gguf",
        "catalog_id": "qwen3-8b-gguf",
        "label": "Qwen3-8B (Q4_K_M GGUF · CPU)",
        "description": "Deepest local CPU reasoning & complex codebase refactoring (8 GB+ RAM)",
        "size_label": "4.9 GB",
        "backend": "gguf",
        "custom": False,
    },
    {
        "id": "slmagents-text2sql-r1-1.5b",
        "catalog_id": "qwen2.5-text2sql-onnx",
        "label": "SLMAgents-Text2SQL-R1-1.5B (INT4 ONNX · CPU)",
        "description": "Custom SLMAgents relational SQL synthesis & SQLite EXPLAIN verifier",
        "size_label": "850 MB",
        "backend": "onnx",
        "custom": False,
    },
    {
        "id": "slmagents-hspnet",
        "catalog_id": "slm-hspnet-rag",
        "label": "SLMAgents-HSPNet (INT8 ONNX · CPU)",
        "description": "Custom SLMAgents generation-free sentence-pointer RAG (`slm-hspnet-sentence-pointer`)",
        "size_label": "353 MB",
        "backend": "onnx_pointer",
        "rel_dir": "slm-hsp-nano-onnx",
        "custom": False,
    },
]

_PUBLIC_ALIAS_TO_CATALOG: Dict[str, str] = {
    item["id"]: item["catalog_id"] for item in BUILTIN_CPU_MODEL_OPTIONS
}
_PUBLIC_ALIAS_TO_CATALOG.update({
    "slm-fast-lite-cpu": "qwen3.5-0.8b-gguf",
    "slm-fast-engine": "qwen2.5-coder-1.5b-onnx",
    "slm-coder-engine": "qwen2.5-coder-3b-onnx",
    "slm-core-engine": "qwen3-4b-gguf",
    "slm-core-xl-engine": "qwen3-8b-gguf",
    "slm-hspnet-sentence-pointer": "slm-hspnet-rag",
    "slm-hspnet-rag": "slm-hspnet-rag",
    "qwen2.5-text2sql-onnx": "qwen2.5-text2sql-onnx",
})

_IDE_ACTUAL_MODEL_DISPLAY: Dict[str, str] = {
    "orchestrator": "SLM Orchestrator",
    "qwen3.5-0.8b-gguf": "Qwen3.5-0.8B (Q8_0 GGUF)",
    "qwen3.5-0.8b-onnx": "Qwen3.5-0.8B (INT4 ONNX)",
    "qwen2.5-coder-1.5b-onnx": "Qwen2.5-Coder-1.5B-Instruct (INT8 ONNX)",
    "qwen2.5-coder-3b-onnx": "Qwen2.5-Coder-3B-Instruct (INT4 ONNX)",
    "qwen2.5-1.5b-onnx": "Qwen2.5-1.5B-Instruct (INT4 ONNX)",
    "qwen2.5-math-1.5b-onnx": "Qwen2.5-Math-1.5B-Instruct (INT4 ONNX)",
    "qwen3-4b-gguf": "Qwen3-4B-Instruct-2507 (Q4_K_M GGUF)",
    "qwen3-8b-gguf": "Qwen3-8B (Q4_K_M GGUF)",
    "qwen2.5-text2sql-onnx": "SLMAgents-Text2SQL-R1-1.5B",
    "slmagents-text2sql-r1-1.5b": "SLMAgents-Text2SQL-R1-1.5B",
    "slm-hspnet-rag": "SLMAgents-HSPNet",
    "slmagents-hspnet": "SLMAgents-HSPNet",
    "slm-hsp-nano-onnx": "SLMAgents-HSPNet",
    "slm-hspnet-sentence-pointer": "SLMAgents-HSPNet",
    "qwen2-vl-2b-onnx": "Qwen2-VL-2B-Instruct (INT4 ONNX)",
    "slm-image_file-intelligence": "Qwen2-VL-2B-Instruct (INT4 ONNX)",
}


def resolve_ide_model_id(model_id: Optional[str]) -> str:
    """Resolves a public/catalog IDE model ID or custom `hf:...` ID to its runtime catalog ID."""
    raw = (model_id or "orchestrator").strip() or "orchestrator"
    if raw in _PUBLIC_ALIAS_TO_CATALOG:
        return _PUBLIC_ALIAS_TO_CATALOG[raw]
    low = raw.lower()
    if low in _PUBLIC_ALIAS_TO_CATALOG:
        return _PUBLIC_ALIAS_TO_CATALOG[low]
    return raw


def ide_display_model_name(model_id: Optional[str], via_orchestrator: bool = False) -> str:
    """
    Returns the actual model name for IDE display:
      - Custom SLMAgents models: `SLMAgents-Text2SQL-R1-1.5B`, `SLMAgents-HSPNet`
      - Third-party CPU models: actual model name (e.g. `Qwen3.5-0.8B (Q8_0 GGUF)`, `Qwen2.5-Coder-3B-Instruct (INT4 ONNX)`)
      - Custom Hugging Face models: `<owner>/<repo> (<file>)`
    """
    raw = (model_id or "").strip()
    if not raw:
        return "SLM Orchestrator"
    if raw.startswith("hf:"):
        parts = raw[3:].split(":", 1)
        base = f"{parts[0]} ({parts[1]})" if len(parts) == 2 else parts[0]
        return f"SLM Orchestrator → {base}" if via_orchestrator else base
    resolved = resolve_ide_model_id(raw)
    actual = _IDE_ACTUAL_MODEL_DISPLAY.get(resolved) or _IDE_ACTUAL_MODEL_DISPLAY.get(raw.lower()) or raw
    if via_orchestrator and actual != "SLM Orchestrator":
        return f"SLM Orchestrator → {actual}"
    return actual


def _custom_models_store_path() -> str:
    override = (os.environ.get("SLM_IDE_CUSTOM_MODELS_FILE") or "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.expanduser("~/.slm_harness/ide_custom_models.json")


def _read_custom_models_raw() -> List[Dict[str, Any]]:
    path = _custom_models_store_path()
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict) and x.get("id")]
    except Exception:
        pass
    return []


def _write_custom_models_raw(entries: List[Dict[str, Any]]) -> None:
    path = _custom_models_store_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as wf:
        json.dump(entries, wf, indent=2)
    os.replace(tmp, path)


def register_persisted_custom_models() -> List[Dict[str, Any]]:
    """Loads persisted user-added Hugging Face CPU models into `MODEL_CATALOG`."""
    entries = _read_custom_models_raw()
    for item in entries:
        mid = str(item.get("id") or "").strip()
        backend = str(item.get("backend") or "gguf").strip()
        local_path = str(item.get("local_path") or "").strip()
        if not mid or not local_path:
            continue
        MODEL_CATALOG[mid] = ModelSpec(
            role="custom_cpu",
            model_id=mid,
            backend=backend,
            rel_path=local_path,
            est_ram_mb=max(256, int(item.get("est_ram_mb") or 1600)),
            context_length=max(2048, int(item.get("context_length") or 4096)),
            quantization=str(item.get("quantization") or "CPU"),
            fallback_model_id="qwen3.5-0.8b-gguf",
        )
    return entries


def _is_hspnet_installed(models_dir: str) -> bool:
    roots = [models_dir]
    if USER_MODELS_DIR and os.path.abspath(USER_MODELS_DIR) != os.path.abspath(models_dir):
        roots.append(USER_MODELS_DIR)
    for r in roots:
        for dname in ("slm-hsp-nano-onnx", "slm-hsp-wsp-concise-onnx", "slm-hsp-wsp-enterprise-onnx"):
            cand = os.path.join(r, dname)
            if os.path.isdir(cand) and any(f.endswith(".onnx") for f in os.listdir(cand)):
                return True
    return False


def list_ide_cpu_models() -> Dict[str, Any]:
    """Returns all selectable CPU models (Orchestrator + Built-in CPU engines + Custom HF models) with live `installed` status."""
    cfg = get_config()
    rt = get_runtime()
    custom_entries = register_persisted_custom_models()

    out_models: List[Dict[str, Any]] = []
    for item in BUILTIN_CPU_MODEL_OPTIONS:
        mid = item["id"]
        cat_id = item["catalog_id"]
        if cat_id == "orchestrator":
            installed = True
        elif cat_id == "slm-hspnet-rag":
            installed = _is_hspnet_installed(cfg.models_dir)
        else:
            spec = MODEL_CATALOG.get(cat_id)
            installed = bool(spec and rt._is_model_on_disk(spec))
        out_models.append(
            {
                "id": mid,
                "label": item["label"],
                "description": item["description"],
                "size_label": item["size_label"],
                "backend": item["backend"],
                "installed": installed,
                "custom": False,
            }
        )

    for citem in custom_entries:
        mid = str(citem["id"])
        spec = MODEL_CATALOG.get(mid)
        installed = bool(spec and rt._is_model_on_disk(spec))
        out_models.append(
            {
                "id": mid,
                "label": str(citem.get("label") or mid),
                "description": str(citem.get("description") or f"Custom Hugging Face CPU model ({citem.get('hf_repo', '')})"),
                "size_label": str(citem.get("size_label") or "CPU"),
                "backend": str(citem.get("backend") or "gguf"),
                "hf_url": str(citem.get("hf_url") or ""),
                "installed": installed,
                "custom": True,
            }
        )

    return {
        "ok": True,
        "default_model": "orchestrator",
        "models": out_models,
    }


def _download_single_hf_file(repo_id: str, filename: str, dest_dir: str) -> str:
    """Downloads a single file from Hugging Face Hub using `huggingface_hub` or direct HTTPS fallback."""
    os.makedirs(dest_dir, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=repo_id, filename=filename, local_dir=dest_dir)
    except ImportError:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(filename)}"
        out_path = os.path.join(dest_dir, os.path.basename(filename))
        req = urllib.request.Request(url, headers={"User-Agent": "SLMAgents-CPU-Model-Manager/0.2"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(out_path, "wb") as wf:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                wf.write(chunk)
        return out_path


def select_or_download_cpu_model(
    model_id: str,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Validates or downloads a selected CPU model on demand and returns its ready metadata.
    """
    register_persisted_custom_models()
    raw_mid = (model_id or "orchestrator").strip() or "orchestrator"
    cat_id = resolve_ide_model_id(raw_mid)
    public_mid = next((m["id"] for m in BUILTIN_CPU_MODEL_OPTIONS if m["catalog_id"] == cat_id or m["id"] == raw_mid), raw_mid)
    cfg = get_config()
    rt = get_runtime()

    if cat_id == "orchestrator":
        return {
            "ok": True,
            "selected_model": "orchestrator",
            "label": "SLM Orchestrator (Auto)",
            "installed": True,
            "downloaded_now": False,
            "models": list_ide_cpu_models()["models"],
        }

    if cat_id == "slm-hspnet-rag":
        was_installed = _is_hspnet_installed(cfg.models_dir)
        if not was_installed:
            if cfg.offline_only or os.environ.get("SLM_OFFLINE") == "1":
                return {"ok": False, "error": "Cannot download SLMAgents-HSPNet while SLM_OFFLINE=1."}
            from huggingface_hub import snapshot_download

            dest = os.path.join(cfg.models_dir, "slm-hsp-nano-onnx")
            os.makedirs(dest, exist_ok=True)
            if progress_callback:
                progress_callback("Downloading SLMAgents-HSPNet (353 MB INT8 CPU)...")
            snapshot_download(
                repo_id="slmagents/slm-hspnet-sentence-pointer-onnx",
                local_dir=dest,
                allow_patterns=["*.json", "*.onnx", "README.md"],
            )
        return {
            "ok": _is_hspnet_installed(cfg.models_dir),
            "selected_model": public_mid,
            "label": "SLMAgents-HSPNet (Pointer RAG CPU · 353 MB)",
            "installed": _is_hspnet_installed(cfg.models_dir),
            "downloaded_now": not was_installed,
            "models": list_ide_cpu_models()["models"],
        }

    spec = MODEL_CATALOG.get(cat_id)
    if spec is None:
        return {"ok": False, "error": f"Unknown CPU model ID: '{raw_mid}'"}

    was_on_disk = rt._is_model_on_disk(spec)
    if not was_on_disk:
        if cfg.offline_only or os.environ.get("SLM_OFFLINE") == "1":
            return {"ok": False, "error": f"Model '{public_mid}' is not installed locally and offline mode is active."}
        if cat_id == "qwen3.5-0.8b-gguf":
            _download_single_hf_file(
                "unsloth/Qwen3.5-0.8B-GGUF",
                "Qwen3.5-0.8B-Q8_0.gguf",
                os.path.join(cfg.models_dir, "gguf"),
            )
        else:
            rt._ensure_model_downloaded(
                spec,
                progress_callback=progress_callback,
                explicit_user_request=True,
            )

    now_on_disk = rt._is_model_on_disk(spec)
    if not now_on_disk:
        detail = getattr(rt, "_last_download_error", "") or "check internet connection to huggingface.co"
        return {
            "ok": False,
            "error": f"Could not download '{public_mid}': {detail}",
        }

    catalog_snapshot = list_ide_cpu_models()["models"]
    matched = next((m for m in catalog_snapshot if m["id"] == public_mid), None)
    return {
        "ok": True,
        "selected_model": public_mid,
        "label": (matched or {}).get("label") or public_mid,
        "installed": True,
        "downloaded_now": not was_on_disk,
        "models": catalog_snapshot,
    }


def parse_huggingface_model_input(raw_input: str) -> Tuple[str, str]:
    """
    Parses a Hugging Face model URL or `owner/repo` string into `(repo_id, optional_explicit_filename)`.
    Examples:
      - `https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF` -> `('bartowski/Llama-3.2-1B-Instruct-GGUF', '')`
      - `https://huggingface.co/unsloth/Qwen3-4B-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf` -> `('unsloth/Qwen3-4B-GGUF', 'Qwen3-4B-Q4_K_M.gguf')`
      - `slmagents/SLMAgents-Text2SQL-R1-1.5B-GGUF` -> `('slmagents/SLMAgents-Text2SQL-R1-1.5B-GGUF', '')`
    """
    s = (raw_input or "").strip()
    if not s:
        raise ValueError("Please provide a Hugging Face model URL or 'owner/repo' ID.")

    explicit_file = ""
    if s.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(s)
        if "huggingface.co" not in parsed.netloc.lower():
            raise ValueError("URL must be a huggingface.co model URL (e.g. https://huggingface.co/owner/model-GGUF).")
        parts = [urllib.parse.unquote(p) for p in parsed.path.strip("/").split("/") if p]
        if len(parts) < 2:
            raise ValueError("Hugging Face URL must include owner and repository name (https://huggingface.co/owner/repo).")
        repo_id = f"{parts[0]}/{parts[1]}"
        if len(parts) >= 5 and parts[2] in ("blob", "resolve"):
            cand_file = "/".join(parts[4:])
            if cand_file.lower().endswith((".gguf", ".onnx")):
                explicit_file = cand_file
        return repo_id, explicit_file

    cleaned = s.strip("/")
    parts = [p for p in cleaned.split("/") if p]
    if len(parts) == 2 and re.match(r"^[A-Za-z0-9_.\-]+$", parts[0]) and re.match(r"^[A-Za-z0-9_.\-]+$", parts[1]):
        return f"{parts[0]}/{parts[1]}", ""
    if len(parts) >= 3 and parts[-1].lower().endswith(".gguf"):
        return f"{parts[0]}/{parts[1]}", "/".join(parts[2:])
    raise ValueError("Invalid Hugging Face identifier. Paste a full https://huggingface.co/owner/repo URL or 'owner/repo'.")


def choose_best_cpu_gguf_file(siblings: List[Dict[str, Any]], explicit_file: str = "") -> Optional[Dict[str, Any]]:
    """Picks the most CPU-optimal quantized `.gguf` artifact (`Q4_K_M` preferred) from HF repo siblings."""
    ggufs = [
        sib
        for sib in (siblings or [])
        if isinstance(sib, dict)
        and str(sib.get("rfilename") or "").lower().endswith(".gguf")
        and "mmproj" not in str(sib.get("rfilename") or "").lower()
    ]
    if not ggufs:
        return None

    if explicit_file:
        for g in ggufs:
            rf = str(g.get("rfilename") or "")
            if rf == explicit_file or os.path.basename(rf) == os.path.basename(explicit_file):
                return g

    # Filter out multi-shard split files like `-00001-of-00003.gguf` when single-file options exist
    single_files = [
        g for g in ggufs if not re.search(r"-\d{5}-of-\d{5}\.gguf$", str(g.get("rfilename") or ""), re.IGNORECASE)
    ]
    pool = single_files or ggufs

    quant_priority = [
        "q4_k_m",
        "q4_k_s",
        "iq4_xs",
        "q4_0",
        "q5_k_m",
        "q5_k_s",
        "q5_0",
        "q8_0",
        "q6_k",
        "q3_k_m",
        "q2_k",
        "f16",
    ]

    def _rank(entry: Dict[str, Any]) -> Tuple[int, int]:
        low_name = str(entry.get("rfilename") or "").lower()
        for idx, qtag in enumerate(quant_priority):
            if qtag in low_name:
                return (idx, len(low_name))
        return (len(quant_priority), len(low_name))

    pool.sort(key=_rank)
    return pool[0]


def _fetch_hf_repo_metadata(repo_id: str, timeout: int = 20) -> Dict[str, Any]:
    url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    headers = {"User-Agent": "SLMAgents-CPU-Model-Manager/0.2", "Accept": "application/json"}
    tok = (os.environ.get("HF_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _suggest_gguf_alternatives(repo_id: str) -> List[str]:
    base_name = repo_id.split("/")[-1]
    query = urllib.parse.quote(f"{base_name} GGUF")
    try:
        req = urllib.request.Request(
            f"https://huggingface.co/api/models?search={query}&limit=4",
            headers={"User-Agent": "SLMAgents-CPU-Model-Manager/0.2"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        return [f"https://huggingface.co/{m['id']}" for m in (items or []) if isinstance(m, dict) and m.get("id")][:3]
    except Exception:
        return []


def add_huggingface_cpu_model(
    hf_url_or_repo: str,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Validates, downloads, and registers a CPU-compatible (`.gguf` or `.onnx`) model from a Hugging Face URL.
    """
    try:
        repo_id, explicit_file = parse_huggingface_model_input(hf_url_or_repo)
    except ValueError as ve:
        return {"ok": False, "error": str(ve)}

    cfg = get_config()
    rt = get_runtime()
    if cfg.offline_only or os.environ.get("SLM_OFFLINE") == "1":
        return {"ok": False, "error": "Cannot download from Hugging Face while SLM_OFFLINE=1 is active."}

    try:
        meta = _fetch_hf_repo_metadata(repo_id)
    except urllib.error.HTTPError as he:
        if he.code == 404:
            return {"ok": False, "error": f"Hugging Face repository '{repo_id}' was not found (HTTP 404)."}
        if he.code in (401, 403):
            return {"ok": False, "error": f"Repository '{repo_id}' is gated/private (HTTP {he.code})."}
        return {"ok": False, "error": f"Hugging Face API error (HTTP {he.code}) for '{repo_id}'."}
    except Exception as exc:
        return {"ok": False, "error": f"Failed to reach Hugging Face Hub: {exc}"}

    siblings = meta.get("siblings") if isinstance(meta.get("siblings"), list) else []
    safe_slug = re.sub(r"[^A-Za-z0-9_.\-]+", "__", repo_id)
    custom_dir = os.path.join(cfg.models_dir, "custom", safe_slug)

    # 1. Check GGUF CPU format first (works universally with llama.cpp on CPU)
    chosen_gguf = choose_best_cpu_gguf_file(siblings, explicit_file=explicit_file)
    if chosen_gguf is not None:
        rfilename = str(chosen_gguf["rfilename"])
        size_bytes = int(chosen_gguf.get("size") or 0)
        size_mb = max(256, int(size_bytes / (1024 * 1024))) if size_bytes > 0 else 1800
        avail_mb = rt.topology.available_ram_mb if rt.topology.available_ram_mb > 0 else 8192
        if size_bytes > 0 and size_mb > (avail_mb + 4096):
            return {
                "ok": False,
                "error": (
                    f"'{os.path.basename(rfilename)}' requires ~{size_mb} MB RAM, exceeding available CPU RAM "
                    f"({avail_mb} MB). Paste a smaller quantized GGUF (e.g. 0.5B–4B Q4_K_M)."
                ),
            }

        if progress_callback:
            progress_callback(f"Downloading {repo_id} ({os.path.basename(rfilename)})...")
        local_gguf = _download_single_hf_file(repo_id=repo_id, filename=rfilename, dest_dir=custom_dir)

        m_quant = re.search(r"(Q[2-8]_[A-Z0-9_]+|IQ[1-4]_[A-Z0-9_]+|F16)", os.path.basename(rfilename), re.IGNORECASE)
        quant_str = m_quant.group(1).upper() if m_quant else "GGUF"
        size_lbl = f"{round(size_mb / 1024, 1)} GB" if size_mb >= 1024 else f"{size_mb} MB"
        short_repo = repo_id.split("/")[-1]
        custom_id = f"hf:{repo_id}:{os.path.basename(rfilename)}"
        label = f"HF: {short_repo} ({quant_str} CPU)"

        record = {
            "id": custom_id,
            "label": label,
            "description": f"{repo_id} · {os.path.basename(rfilename)} ({size_lbl})",
            "size_label": size_lbl,
            "backend": "gguf",
            "local_path": os.path.abspath(local_gguf),
            "est_ram_mb": int(size_mb * 1.15),
            "quantization": quant_str,
            "hf_repo": repo_id,
            "hf_url": f"https://huggingface.co/{repo_id}",
        }
        with _CUSTOM_MODELS_LOCK:
            existing = [x for x in _read_custom_models_raw() if x.get("id") != custom_id]
            existing.append(record)
            _write_custom_models_raw(existing)
        register_persisted_custom_models()
        return {
            "ok": True,
            "selected_model": custom_id,
            "label": label,
            "installed": True,
            "downloaded_now": True,
            "models": list_ide_cpu_models()["models"],
        }

    # 2. Check ONNX CPU format (`*.onnx` + `tokenizer.json`)
    rfiles = [str(s.get("rfilename") or "") for s in siblings if isinstance(s, dict)]
    onnx_files = [f for f in rfiles if f.lower().endswith(".onnx")]
    has_tokenizer = any(os.path.basename(f) == "tokenizer.json" for f in rfiles)
    if onnx_files and has_tokenizer:
        from huggingface_hub import snapshot_download

        quant_onnx = [
            f for f in onnx_files if any(tag in f.lower() for tag in ("q4", "int4", "int8", "quantized", "uint8"))
        ]
        allow_pats = ["*.json", "*.jinja", "*.txt"]
        if quant_onnx:
            for qf in quant_onnx:
                allow_pats.append(f"{qf}*")
        else:
            allow_pats.append("*.onnx*")

        os.makedirs(custom_dir, exist_ok=True)
        if progress_callback:
            progress_callback(f"Downloading ONNX CPU model {repo_id}...")
        snapshot_download(repo_id=repo_id, local_dir=custom_dir, allow_patterns=allow_pats)

        short_repo = repo_id.split("/")[-1]
        custom_id = f"hf:{repo_id}"
        label = f"HF: {short_repo} (ONNX CPU)"
        record = {
            "id": custom_id,
            "label": label,
            "description": f"{repo_id} · Quantized ONNX CPU Runtime",
            "size_label": "ONNX CPU",
            "backend": "onnx",
            "local_path": os.path.abspath(custom_dir),
            "est_ram_mb": 1600,
            "quantization": "ONNX",
            "hf_repo": repo_id,
            "hf_url": f"https://huggingface.co/{repo_id}",
        }
        with _CUSTOM_MODELS_LOCK:
            existing = [x for x in _read_custom_models_raw() if x.get("id") != custom_id]
            existing.append(record)
            _write_custom_models_raw(existing)
        register_persisted_custom_models()
        return {
            "ok": True,
            "selected_model": custom_id,
            "label": label,
            "installed": True,
            "downloaded_now": True,
            "models": list_ide_cpu_models()["models"],
        }

    # 3. Unquantized PyTorch / Safetensors-only repo -> explain and suggest matching GGUF CPU repos!
    alts = _suggest_gguf_alternatives(repo_id)
    alt_hint = f" Try one of these CPU-quantized GGUF versions instead: {', '.join(alts)}" if alts else " Look for a `-GGUF` or `-ONNX` version on Hugging Face."
    return {
        "ok": False,
        "error": f"'{repo_id}' does not contain CPU-ready GGUF or ONNX weights (only raw GPU/PyTorch weights found).{alt_hint}",
        "suggested_cpu_urls": alts,
    }
