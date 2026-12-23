"""
Unified Pure-CPU Harness Runtime Facade (`HarnessRuntime`).

Mediates all LLM, Embedding, Reranker, Whisper STT, and Vision OCR/VLM requests through
the watermark `MemoryArena`, `CPUTopology` thread auto-tuner, and `CancellationRegistry`.
"""

from __future__ import annotations

import contextlib
import os
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..config import MODEL_CATALOG, USER_MODELS_DIR, HarnessConfig, ModelSpec, get_config, set_active_profile
from .arena import (
    CancellationRegistry,
    CancellationToken,
    MemoryArena,
    RunCancelledError,
    get_arena,
    get_cancellation_registry,
)
from .constrained import (
    GrammarSpec,
    ONNXPrefixEnumMasker,
    extract_and_repair_json,
    strip_thinking_blocks,
)
from .cpu_topology import (
    CPUTopology,
    configure_cpu_environment,
    detect_cpu_topology,
    get_cpu_topology,
    get_process_rss_mb,
)
from .gguf_cpu import GGUFCPUBackend
from .multimodal_cpu import (
    CPUEmbeddingEngine,
    CPURerankerEngine,
    CPUVisionEngine,
    CPUWhisperEngine,
)
from .onnx_cpu import (
    GenerationChunk,
    GenerationRequest,
    GenerationResult,
    ONNXCPUBackend,
)


class HarnessRuntime:
    """Central CPU inference scheduler & model lifecycle manager."""

    def __init__(self, config: Optional[HarnessConfig] = None) -> None:
        self.config = config or get_config()
        self.topology = configure_cpu_environment(
            override_threads=self.config.n_threads,
            pure_cpu=self.config.pure_cpu,
        )
        self.arena = MemoryArena(self.config)
        self.cancellations = get_cancellation_registry()
        self._fast_tokenizer: Any = None
        self._tok_lock = threading.Lock()
        self._override_tls = threading.local()

    @contextlib.contextmanager
    def override_model(self, model_id: Optional[str]):
        """Thread-locally pins all generative CPU LLM calls inside the `with` block to `model_id`."""
        prev = getattr(self._override_tls, "model_id", None)
        cleaned = (model_id or "").strip()
        if cleaned in ("", "orchestrator", "auto"):
            self._override_tls.model_id = None
        else:
            self._override_tls.model_id = cleaned
        try:
            yield
        finally:
            self._override_tls.model_id = prev

    def get_pinned_model_override(self) -> Optional[str]:
        return getattr(self._override_tls, "model_id", None)

    def switch_profile(self, profile_name: str, preferred_backend: Optional[str] = None) -> Dict[str, Any]:
        set_active_profile(profile_name, preferred_backend=preferred_backend)
        evicted = self.arena.purge_unpinned()
        return {
            "profile": self.config.profile.value,
            "preferred_backend": self.config.preferred_backend,
            "evicted_models": evicted,
            "status": self.arena.status(),
        }

    @staticmethod
    def _onnx_file_has_weights(path: str, min_bytes: int = 5 * 1024 * 1024) -> bool:
        if not os.path.isfile(path):
            return False
        for ext_data in (path + "_data", path + ".data"):
            if os.path.isfile(ext_data) and os.path.getsize(ext_data) > min_bytes:
                return True
        return os.path.getsize(path) > min_bytes

    def _is_model_at_root(self, spec: ModelSpec, models_root: str) -> bool:
        if not models_root:
            return False
        target_path = spec.abs_path(models_root)
        if spec.backend == "gguf":
            return os.path.isfile(target_path) and os.path.getsize(target_path) > 5 * 1024 * 1024
        onnx_sub = os.path.join(target_path, "onnx")
        if spec.backend == "onnx_whisper":
            if not os.path.isdir(onnx_sub):
                return False
            files = os.listdir(onnx_sub)
            has_enc = any(f.startswith("encoder_model") and f.endswith(".onnx") for f in files)
            has_dec = any(f.startswith("decoder_model") and f.endswith(".onnx") for f in files)
            has_past = any(f.startswith("decoder_with_past_model") and f.endswith(".onnx") for f in files)
            return has_enc and has_dec and has_past
        if spec.backend == "onnx_vision":
            if not os.path.isdir(onnx_sub):
                return False
            files = os.listdir(onnx_sub)
            has_vis = any(f.startswith("vision_encoder") and self._onnx_file_has_weights(os.path.join(onnx_sub, f)) for f in files)
            has_dec = any(f.startswith("decoder_model") and self._onnx_file_has_weights(os.path.join(onnx_sub, f)) for f in files)
            return has_vis and has_dec
        for search_dir in (onnx_sub, target_path):
            if os.path.isdir(search_dir):
                for fname in os.listdir(search_dir):
                    if fname.endswith(".onnx") and self._onnx_file_has_weights(os.path.join(search_dir, fname)):
                        return True
        return False

    def _resolve_spec_on_disk(self, spec: ModelSpec) -> Optional[ModelSpec]:
        from dataclasses import replace as _dc_replace

        roots = [self.config.models_dir]
        if USER_MODELS_DIR and os.path.abspath(USER_MODELS_DIR) != os.path.abspath(self.config.models_dir):
            roots.append(USER_MODELS_DIR)
        for root in roots:
            if self._is_model_at_root(spec, root):
                if os.path.abspath(root) == os.path.abspath(self.config.models_dir) or os.path.isabs(spec.rel_path):
                    return spec
                return _dc_replace(spec, rel_path=spec.abs_path(root))
        return None

    def _is_model_on_disk(self, spec: ModelSpec) -> bool:
        return self._resolve_spec_on_disk(spec) is not None

    def _ensure_model_downloaded(
        self,
        spec: ModelSpec,
        progress_callback: Optional[Callable[[str], None]] = None,
        explicit_user_request: bool = False,
    ) -> bool:
        self._last_download_error = ""
        if self._is_model_on_disk(spec):
            return True
        if self.config.offline_only:
            self._last_download_error = "Offline mode (SLM_OFFLINE=1) is enabled."
            return False

        target_path = spec.abs_path(self.config.models_dir)
        topo = detect_cpu_topology(override_threads=self.config.n_threads)
        # On macOS/Linux, `available_ram_mb` excludes reclaimable page cache; for explicit user model
        # selection check total physical RAM + swap headroom so 8B Q4_K_M (~4.9 GB) downloads cleanly on 16 GB Macs.
        if explicit_user_request:
            if topo.total_ram_mb > 0 and spec.est_ram_mb > (topo.total_ram_mb + 2048):
                self._last_download_error = (
                    f"Model requires ~{spec.est_ram_mb} MB RAM, exceeding system RAM ({int(topo.total_ram_mb)} MB)."
                )
                return False
        else:
            eff_ram_limit = max(topo.available_ram_mb + 2048, topo.total_ram_mb * 0.55)
            if topo.available_ram_mb > 0 and spec.est_ram_mb > eff_ram_limit:
                self._last_download_error = (
                    f"Model requires ~{spec.est_ram_mb} MB RAM (current free headroom: {int(topo.available_ram_mb)} MB)."
                )
                return False

        try:
            import sys
            from huggingface_hub import hf_hub_download, snapshot_download
            from ..config import public_model_label
            import download_models

            pub_name = public_model_label(spec.model_id) or "SLM Core Engine"
            if spec.model_id == "qwen3.5-0.8b-gguf":
                dest_dir = os.path.dirname(target_path)
                os.makedirs(dest_dir, exist_ok=True)
                msg = (
                    f"Auto-downloading '{pub_name}' ({spec.est_ram_mb} MB) "
                    f"calibrated for {topo.available_ram_mb} MB available RAM & {topo.recommended_inference_threads} CPU threads..."
                )
                print(f"[HarnessRuntime] {msg}", file=sys.stderr, flush=True)
                if progress_callback:
                    progress_callback(msg)
                hf_hub_download(
                    repo_id="unsloth/Qwen3.5-0.8B-GGUF",
                    filename="Qwen3.5-0.8B-Q8_0.gguf",
                    local_dir=dest_dir,
                )
                return self._is_model_on_disk(spec)

            for item in download_models.AGENT_MODELS:
                if spec.backend == "gguf" and item.get("kind") == "gguf_file":
                    rel_match = os.path.join(item["dir"], item["filename"])
                    if os.path.normpath(spec.rel_path) == os.path.normpath(rel_match):
                        dest_dir = os.path.dirname(target_path)
                        os.makedirs(dest_dir, exist_ok=True)
                        msg = (
                            f"Auto-downloading '{pub_name}' ({spec.est_ram_mb} MB) "
                            f"calibrated for {topo.available_ram_mb} MB available RAM & {topo.recommended_inference_threads} CPU threads..."
                        )
                        print(f"[HarnessRuntime] {msg}", file=sys.stderr, flush=True)
                        if progress_callback:
                            progress_callback(msg)
                        hf_hub_download(repo_id=item["repo"], filename=item["filename"], local_dir=dest_dir)
                        return self._is_model_on_disk(spec)
                elif item.get("dir") == spec.rel_path or os.path.basename(target_path) == item.get("dir"):
                    os.makedirs(target_path, exist_ok=True)
                    msg = (
                        f"Auto-downloading '{pub_name}' ({spec.est_ram_mb} MB) "
                        f"calibrated for {topo.available_ram_mb} MB available RAM & {topo.recommended_inference_threads} CPU threads..."
                    )
                    print(f"[HarnessRuntime] {msg}", file=sys.stderr, flush=True)
                    if progress_callback:
                        progress_callback(msg)
                    snapshot_download(
                        repo_id=item["repo"],
                        local_dir=target_path,
                        allow_patterns=item.get("allow_patterns"),
                    )
                    return self._is_model_on_disk(spec)
        except Exception as exc:
            import sys
            from ..config import public_model_label
            self._last_download_error = str(exc)
            print(f"[HarnessRuntime] On-demand model download note for {public_model_label(spec.model_id)}: {exc}", file=sys.stderr, flush=True)
        return self._is_model_on_disk(spec)

    def ensure_capability_model(
        self,
        role: str = "primary",
        reasoning_effort: Optional[str] = None,
        model_id: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> ModelSpec:
        """
        Selects the optimal CPU model for (role, reasoning_effort) that fits available RAM & CPU.
        If the required model for a specialist capability is not yet present on disk, downloads it on-demand.
        """
        topo = self.topology
        avail_mb = topo.available_ram_mb if topo.available_ram_mb > 0 else 4000

        def _finalize(chosen: ModelSpec) -> ModelSpec:
            resolved = self._resolve_spec_on_disk(chosen) or chosen
            self.arena.check_memory_pressure(keep_model_id=resolved.model_id)
            return resolved

        try:
            from .ide_model_manager import register_persisted_custom_models

            register_persisted_custom_models()
        except Exception:
            pass

        pinned_override = self.get_pinned_model_override()
        if not model_id and pinned_override and role not in ("embeddings", "reranker", "stt", "vision"):
            model_id = pinned_override

        if model_id and model_id in MODEL_CATALOG:
            explicit_spec = MODEL_CATALOG[model_id]
            if self._is_model_on_disk(explicit_spec) or self._ensure_model_downloaded(
                explicit_spec,
                progress_callback,
                explicit_user_request=True,
            ):
                return _finalize(explicit_spec)

        effort = (reasoning_effort or self.config.default_reasoning_effort.value or "medium").lower().strip()
        is_hosted_2vcpu = bool(os.environ.get("SPACE_ID") or self.config.profile.value == "lite" or topo.physical_cores <= 2)
        if is_hosted_2vcpu:
            if role in ("embeddings", "reranker", "stt"):
                spec = self.config.resolve_model_spec(role)
                if not self._is_model_on_disk(spec):
                    self._ensure_model_downloaded(spec, progress_callback=progress_callback)
                return _finalize(spec)
            fast_spec = MODEL_CATALOG["qwen2.5-coder-1.5b-onnx"]
            if self._is_model_on_disk(fast_spec) or self._ensure_model_downloaded(fast_spec, progress_callback=progress_callback):
                return _finalize(fast_spec)
            fb_spec = MODEL_CATALOG["qwen3.5-0.8b-onnx"]
            self._ensure_model_downloaded(fb_spec, progress_callback=progress_callback)
            return _finalize(fb_spec)

        candidates = list(self.config.preferred_candidates_for_reasoning(role, effort, avail_mb))
        if role not in ("embeddings", "reranker", "stt", "vision"):
            for custom_id, custom_spec in list(MODEL_CATALOG.items()):
                if custom_spec.role == "custom_cpu" and custom_id not in candidates:
                    candidates.append(custom_id)

        ram_budget_mb = max(1200, avail_mb + 2048)

        # 1. Prefer the strongest already-downloaded candidate in the reasoning tier priority list that fits RAM (0ms network wait!)
        for cand_id in candidates:
            spec = MODEL_CATALOG.get(cand_id)
            if spec and spec.est_ram_mb <= ram_budget_mb and self._is_model_on_disk(spec):
                return _finalize(spec)

        # 1b. Orchestrator Zero-Hang Guard: if ANY local generative CPU model is already installed on disk,
        # use it immediately rather than stalling a chat/coding turn trying to download multi-GB weights over HTTP!
        if role not in ("embeddings", "reranker", "stt", "vision"):
            any_installed_order = [
                "qwen3-8b-gguf",
                "qwen3-4b-gguf",
                "qwen2.5-coder-3b-onnx",
                "qwen2.5-coder-1.5b-onnx",
                *(["qwen2.5-text2sql-onnx"] if role == "sql" else []),
                *(["qwen2.5-math-1.5b-onnx"] if role == "math" else []),
                "qwen2.5-1.5b-onnx",
                "qwen3.5-0.8b-gguf",
                "qwen3.5-0.8b-onnx",
                *[cid for cid, cs in MODEL_CATALOG.items() if cs.role == "custom_cpu"],
            ]
            for inst_id in any_installed_order:
                inst_spec = MODEL_CATALOG.get(inst_id)
                if inst_spec and inst_spec.est_ram_mb <= ram_budget_mb and self._is_model_on_disk(inst_spec):
                    return _finalize(inst_spec)

        # 2. Only when ZERO local models for this capability exist on disk, auto-download a fast CPU model fitting RAM
        download_order = (
            ["qwen3.5-0.8b-gguf", *candidates]
            if role not in ("embeddings", "reranker", "stt", "vision")
            else candidates
        )
        seen_dl = set()
        for cand_id in download_order:
            if cand_id in seen_dl:
                continue
            seen_dl.add(cand_id)
            spec = MODEL_CATALOG.get(cand_id)
            if spec and spec.est_ram_mb <= ram_budget_mb:
                if self._ensure_model_downloaded(spec, progress_callback=progress_callback):
                    return _finalize(spec)

        return _finalize(self.config.resolve_model_for_reasoning(role, effort, avail_mb))

    def _load_spec_instance(self, spec: ModelSpec) -> Any:
        spec = self._resolve_spec_on_disk(spec) or spec
        if not self._is_model_on_disk(spec):
            self._ensure_model_downloaded(spec)
            spec = self._resolve_spec_on_disk(spec) or spec
        if spec.backend == "gguf":
            return GGUFCPUBackend(spec, self.config)
        if spec.backend == "onnx":
            return ONNXCPUBackend(spec, self.config)
        if spec.backend == "onnx_embed":
            return CPUEmbeddingEngine(spec, self.config)
        if spec.backend == "onnx_rerank":
            return CPURerankerEngine(spec, self.config)
        if spec.backend == "onnx_whisper":
            return CPUWhisperEngine(spec, self.config)
        if spec.backend == "onnx_vision":
            return CPUVisionEngine(spec, self.config)
        raise ValueError(f"Unsupported backend '{spec.backend}' for {spec.model_id}")

    def get_llm(
        self,
        role: str = "primary",
        model_id: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Union[GGUFCPUBackend, ONNXCPUBackend]:
        from .gguf_cpu import Llama

        explicit_req_id = model_id or (
            self.get_pinned_model_override()
            if role not in ("embeddings", "reranker", "stt", "vision")
            else None
        )
        spec = self.ensure_capability_model(
            role=role,
            reasoning_effort=reasoning_effort,
            model_id=explicit_req_id,
            progress_callback=progress_callback,
        )

        if not explicit_req_id:
            if spec.backend == "gguf" and (self.config.preferred_backend == "onnx" or Llama is None):
                coder_spec = MODEL_CATALOG["qwen2.5-coder-3b-onnx"]
                if os.path.isdir(coder_spec.abs_path(self.config.models_dir)):
                    spec = coder_spec
                else:
                    spec = MODEL_CATALOG["qwen2.5-coder-1.5b-onnx"]
            elif self.config.preferred_backend == "gguf" and spec.backend == "onnx" and role in ("primary", "coding") and Llama is not None and (reasoning_effort or "medium") != "low":
                gguf_spec = MODEL_CATALOG["qwen3-4b-gguf"]
                if os.path.exists(gguf_spec.abs_path(self.config.models_dir)):
                    spec = gguf_spec
        elif spec.backend == "gguf" and Llama is None:
            spec = MODEL_CATALOG["qwen2.5-coder-1.5b-onnx"]

        try:
            return self.arena.acquire(spec, self._load_spec_instance, allow_stepdown=not bool(explicit_req_id))
        except Exception:
            fallback_order = [
                spec.fallback_model_id,
                "qwen3.5-0.8b-gguf",
                "qwen2.5-coder-3b-onnx",
                "qwen2.5-coder-1.5b-onnx",
                "qwen3.5-0.8b-onnx",
                "qwen3-4b-gguf",
                "qwen2.5-1.5b-onnx",
                "qwen2.5-math-1.5b-onnx",
            ]
            if role == "sql":
                fallback_order.append("qwen2.5-text2sql-onnx")
            seen = {spec.model_id}
            # First pass: try only verified on-disk models so we don't choke on stubs
            for fb_id in fallback_order:
                if fb_id and fb_id in MODEL_CATALOG and fb_id not in seen:
                    seen.add(fb_id)
                    fb = MODEL_CATALOG[fb_id]
                    if (fb.backend != "gguf" or Llama is not None) and self._is_model_on_disk(fb):
                        try:
                            return self.arena.acquire(fb, self._load_spec_instance)
                        except Exception:
                            pass
            raise

    def stream(
        self,
        messages: Optional[List[Dict[str, str]]] = None,
        prompt: Optional[str] = None,
        role: str = "primary",
        model_id: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.05,
        stop: Optional[List[str]] = None,
        grammar: Optional[GrammarSpec] = None,
        enable_thinking: bool = False,
        cancel_token: Optional[CancellationToken] = None,
    ) -> Iterator[GenerationChunk]:
        llm = self.get_llm(
            role=role,
            model_id=model_id,
            reasoning_effort=reasoning_effort,
            progress_callback=progress_callback,
        )
        req = GenerationRequest(
            messages=messages,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop=stop or [],
            grammar=grammar,
            enable_thinking=enable_thinking,
            cancel_token=cancel_token,
        )
        return llm.stream(req)

    def generate(
        self,
        messages: Optional[List[Dict[str, str]]] = None,
        prompt: Optional[str] = None,
        role: str = "primary",
        model_id: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.05,
        stop: Optional[List[str]] = None,
        grammar: Optional[GrammarSpec] = None,
        enable_thinking: bool = False,
        cancel_token: Optional[CancellationToken] = None,
    ) -> GenerationResult:
        llm = self.get_llm(
            role=role,
            model_id=model_id,
            reasoning_effort=reasoning_effort,
            progress_callback=progress_callback,
        )
        req = GenerationRequest(
            messages=messages,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop=stop or [],
            grammar=grammar,
            enable_thinking=enable_thinking,
            cancel_token=cancel_token,
        )
        return llm.generate(req)

    def get_embedder(self) -> CPUEmbeddingEngine:
        spec = self.config.resolve_model_spec("embeddings")
        candidates = [spec]
        if spec.fallback_model_id and spec.fallback_model_id in MODEL_CATALOG:
            candidates.append(MODEL_CATALOG[spec.fallback_model_id])
        if MODEL_CATALOG.get("minilm-embed-onnx") not in candidates:
            candidates.append(MODEL_CATALOG["minilm-embed-onnx"])
        # Prefer already-present embedder on disk first
        for cand in candidates:
            if self._is_model_on_disk(cand):
                try:
                    return self.arena.acquire(cand, self._load_spec_instance)
                except Exception:
                    pass
        last_err: Optional[Exception] = None
        for cand in candidates:
            try:
                return self.arena.acquire(cand, self._load_spec_instance)
            except Exception as exc:
                last_err = exc
        raise last_err or FileNotFoundError("No usable ONNX embedding model found")

    def embed_query(self, text: str) -> np.ndarray:
        return self.get_embedder().embed_query(text)

    def embed_batch(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        return self.get_embedder().embed_batch(texts, batch_size=batch_size)

    def get_reranker(self) -> CPURerankerEngine:
        spec = self.config.resolve_model_spec("reranker")
        return self.arena.acquire(spec, self._load_spec_instance)

    def rerank(
        self,
        query: str,
        passages: Sequence[str],
        top_k: int = 6,
    ) -> List[Tuple[int, float]]:
        """Returns `[(original_index, score)]` sorted descending by BGE INT8 cross-encoder score."""
        if not passages:
            return []
        try:
            engine = self.get_reranker()
            scores = engine.score_pairs(query, passages)
            ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
            return ranked[:top_k]
        except Exception:
            # Graceful dense cosine fallback if reranker weights are missing
            q_vec = self.embed_query(query)
            p_vecs = self.embed_batch(passages)
            sims = (p_vecs @ q_vec).tolist()
            ranked = sorted(enumerate(float(s) for s in sims), key=lambda x: x[1], reverse=True)
            return ranked[:top_k]

    def transcribe_audio(self, audio_path: str, language: str = "english") -> Optional[str]:
        spec = self.config.resolve_model_spec("stt")
        engine: CPUWhisperEngine = self.arena.acquire(spec, self._load_spec_instance)
        return engine.transcribe(audio_path, language=language)

    def analyze_image(
        self,
        image_path: str,
        prompt: str = "Describe this image clearly and accurately.",
        ocr_only: bool = False,
    ) -> Dict[str, Any]:
        spec = self.config.resolve_model_spec("vision")
        engine: CPUVisionEngine = self.arena.acquire(spec, self._load_spec_instance)
        return engine.analyze(image_path, prompt=prompt, ocr_only=ocr_only)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        with self._tok_lock:
            if self._fast_tokenizer is None:
                try:
                    from tokenizers import Tokenizer

                    for cand in (
                        "qwen2.5-coder-1.5b-onnx",
                        "qwen3.5-0.8b-onnx",
                        "qwen2.5-coder-3b-onnx",
                        "qwen2.5_coder_text2sql_onnx",
                        "all-minilm-l6-v2-onnx",
                    ):
                        tp = os.path.join(self.config.models_dir, cand, "tokenizer.json")
                        if os.path.isfile(tp):
                            self._fast_tokenizer = Tokenizer.from_file(tp)
                            break
                except Exception:
                    self._fast_tokenizer = False
            if self._fast_tokenizer and self._fast_tokenizer is not False:
                try:
                    return len(self._fast_tokenizer.encode(text).ids)
                except Exception:
                    pass
        return max(1, int(len(text) / 3.7))

    def status(self) -> Dict[str, Any]:
        return {
            "cpu": self.topology.to_dict(),
            "arena": self.arena.status(),
        }


_GLOBAL_RUNTIME: Optional[HarnessRuntime] = None
_RUNTIME_LOCK = threading.Lock()


def get_runtime() -> HarnessRuntime:
    global _GLOBAL_RUNTIME
    if _GLOBAL_RUNTIME is None:
        with _RUNTIME_LOCK:
            if _GLOBAL_RUNTIME is None:
                _GLOBAL_RUNTIME = HarnessRuntime(get_config())
    return _GLOBAL_RUNTIME


__all__ = [
    "CPUEmbeddingEngine",
    "CPURerankerEngine",
    "CPUTopology",
    "CPUVisionEngine",
    "CPUWhisperEngine",
    "CancellationRegistry",
    "CancellationToken",
    "GGUFCPUBackend",
    "GenerationChunk",
    "GenerationRequest",
    "GenerationResult",
    "GrammarSpec",
    "HarnessRuntime",
    "MemoryArena",
    "ONNXCPUBackend",
    "ONNXPrefixEnumMasker",
    "RunCancelledError",
    "configure_cpu_environment",
    "detect_cpu_topology",
    "extract_and_repair_json",
    "get_arena",
    "get_cancellation_registry",
    "get_cpu_topology",
    "get_process_rss_mb",
    "get_runtime",
    "strip_thinking_blocks",
]
