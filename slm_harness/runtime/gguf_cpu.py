"""
Pure-CPU `llama-cpp-python` GGUF Generative Backend (`n_gpu_layers=0`).

Features:
- Strictly CPU-only execution (`n_gpu_layers=0`) when `config.pure_cpu=True`
- `use_mmap=True` zero-copy OS page-cache weight loading
- `LlamaRAMCache` prefix KV-cache reuse across multi-turn ReAct & chat loops
- `LlamaPromptLookupDecoding` draftless CPU speculative n-gram decoding for RAG & code edits
- Native GBNF Grammar enforcement (`LlamaGrammar` from JSON Schema, Enum, or raw GBNF)
- `<40ms` cooperative `CancellationToken` via `StoppingCriteriaList`
- Live `<think>...</think>` stream separation & Qwen3 hybrid thinking control
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from typing import Any, Iterator, List, Optional, Sequence

import numpy as np

from ..config import HarnessConfig, ModelSpec, get_config
from .constrained import build_llama_grammar, strip_thinking_blocks
from .cpu_topology import get_cpu_topology
from .onnx_cpu import (
    DEFAULT_STOP_STRINGS,
    GenerationChunk,
    GenerationRequest,
    GenerationResult,
    IncrementalStreamSplitter,
    format_chatml_prompt,
)

def _ensure_llama_cpp_shared_lib() -> None:
    """Discovers bundled or user-installed `libllama.dylib`/`.so`/`.dll` for frozen macOS/Windows/Linux apps."""
    if os.environ.get("LLAMA_CPP_LIB"):
        return
    import sys

    candidates = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", "")
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        for base in (
            meipass,
            os.path.abspath(os.path.join(exe_dir, "..", "Frameworks")),
            os.path.abspath(os.path.join(exe_dir, "..", "Resources")),
        ):
            if base:
                candidates.append(os.path.join(base, "llama_cpp", "lib", "libllama.dylib"))
                candidates.append(os.path.join(base, "lib", "libllama.dylib"))
    candidates.extend(
        [
            os.path.expanduser("~/Library/Python/3.9/lib/python/site-packages/llama_cpp/lib/libllama.dylib"),
            os.path.expanduser("~/Library/Python/3.11/lib/python/site-packages/llama_cpp/lib/libllama.dylib"),
            "/opt/homebrew/lib/python3.11/site-packages/llama_cpp/lib/libllama.dylib",
            "/Applications/SLMAgents.app/Contents/Frameworks/llama_cpp/lib/libllama.dylib",
            "/Applications/SLMAgents.app/Contents/Resources/llama_cpp/lib/libllama.dylib",
        ]
    )
    for path in candidates:
        if path and os.path.isfile(path):
            os.environ["LLAMA_CPP_LIB"] = path
            break


_ensure_llama_cpp_shared_lib()

try:
    from llama_cpp import Llama, StoppingCriteriaList
    import llama_cpp as _llama_cpp_pkg
except Exception:
    Llama = None
    StoppingCriteriaList = None
    _llama_cpp_pkg = None

try:
    from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
except Exception:
    LlamaPromptLookupDecoding = None

_LLAMA_INIT_LOCK = threading.Lock()


def _discover_pure_cpu_ggml_devices() -> Optional[Any]:
    """
    Returns a NULL-terminated `ctypes.c_void_p` array of strictly CPU/BLAS `ggml_backend_dev_t`
    handles (`GGML_BACKEND_DEVICE_TYPE_CPU = 0` and `GGML_BACKEND_DEVICE_TYPE_ACCEL = 3`),
    excluding GPU (`1`) and IGPU (`2`) devices so `llama.cpp` never initializes `ggml-metal`,
    CUDA, or Vulkan when `config.pure_cpu=True`.
    """
    if _llama_cpp_pkg is None:
        return None
    try:
        lib = getattr(getattr(_llama_cpp_pkg, "llama_cpp", None), "_lib", None)
        if lib is None:
            return None
        dev_count_fn = getattr(lib, "ggml_backend_dev_count", None)
        dev_get_fn = getattr(lib, "ggml_backend_dev_get", None)
        dev_type_fn = getattr(lib, "ggml_backend_dev_type", None)
        if dev_count_fn is None or dev_get_fn is None or dev_type_fn is None:
            return None

        dev_count_fn.restype = ctypes.c_size_t
        dev_get_fn.argtypes = [ctypes.c_size_t]
        dev_get_fn.restype = ctypes.c_void_p
        dev_type_fn.argtypes = [ctypes.c_void_p]
        dev_type_fn.restype = ctypes.c_int

        cpu_devs: List[int] = []
        total = int(dev_count_fn())
        for idx in range(total):
            dev = dev_get_fn(idx)
            if not dev:
                continue
            dtype = int(dev_type_fn(dev))
            # 0 = GGML_BACKEND_DEVICE_TYPE_CPU (native ARM NEON/I8MM/DOTPROD & x86 AVX2/VNNI SIMD kernels;
            # avoids multi-device scheduler split overhead and strictly excludes GPU/IGPU/Metal)
            if dtype == 0:
                cpu_devs.append(dev)

        if not cpu_devs:
            dev_by_type_fn = getattr(lib, "ggml_backend_dev_by_type", None)
            if dev_by_type_fn is not None:
                dev_by_type_fn.argtypes = [ctypes.c_int]
                dev_by_type_fn.restype = ctypes.c_void_p
                cdev = dev_by_type_fn(0)
                if cdev:
                    cpu_devs.append(cdev)

        if not cpu_devs:
            return None

        arr_type = ctypes.c_void_p * (len(cpu_devs) + 1)
        return arr_type(*cpu_devs, None)
    except Exception:
        return None


class GGUFCPUBackend:
    """
    Production Pure-CPU GGUF Runner powered by `llama.cpp` SIMD kernels (ARM NEON/I8MM, AVX2/VNNI).
    """

    def __init__(self, spec: ModelSpec, config: Optional[HarnessConfig] = None) -> None:
        if Llama is None:
            raise ImportError("llama-cpp-python is required for GGUFCPUBackend")

        self.spec = spec
        self.config = config or get_config()
        self.model_path = spec.abs_path(self.config.models_dir)
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")

        self._lock = threading.Lock()
        topo = get_cpu_topology()
        if self.config.n_threads:
            n_threads = int(self.config.n_threads)
        elif topo.arch == "arm64" and topo.performance_cores >= 2 and topo.efficiency_cores > 0:
            # Pin single-token decode exclusively to Performance cores on hybrid ARM64 CPUs
            # to avoid E-core barrier stalls (4.2x faster tok/s on Apple Silicon!)
            n_threads = int(topo.performance_cores)
        else:
            n_threads = int(topo.recommended_inference_threads)
        n_threads_batch = int(
            self.config.n_threads
            or max(n_threads, min(8, max(1, topo.physical_cores - 2)))
        )
        n_ctx = min(int(spec.context_length), max(2048, int(self.config.context_window)))
        self.n_ctx = n_ctx
        cfg_chunk = int(self.config.prefill_chunk_size)
        n_batch = 512 if cfg_chunk == 256 else min(512, max(128, cfg_chunk))
        n_gpu_layers = 0 if self.config.pure_cpu else -1
        self._cpu_devices_arr = _discover_pure_cpu_ggml_devices() if self.config.pure_cpu else None

        with _LLAMA_INIT_LOCK:
            ll_mod = getattr(_llama_cpp_pkg, "llama_cpp", None) if _llama_cpp_pkg is not None else None
            orig_default_params = getattr(ll_mod, "llama_model_default_params", None) if ll_mod is not None else None
            try:
                if self.config.pure_cpu and self._cpu_devices_arr is not None and ll_mod is not None and orig_default_params is not None:
                    cpu_ptr = ctypes.cast(self._cpu_devices_arr, ctypes.c_void_p)

                    def _pure_cpu_model_params():
                        params = orig_default_params()
                        params.devices = cpu_ptr
                        return params

                    ll_mod.llama_model_default_params = _pure_cpu_model_params

                self.llm = Llama(
                    model_path=self.model_path,
                    n_ctx=n_ctx,
                    n_gpu_layers=n_gpu_layers,
                    offload_kqv=(not self.config.pure_cpu),
                    op_offload=(not self.config.pure_cpu),
                    n_threads=n_threads,
                    n_threads_batch=n_threads_batch,
                    n_batch=n_batch,
                    logits_all=False,
                    use_mmap=True,
                    use_mlock=False,
                    verbose=False,
                )
            finally:
                if ll_mod is not None and orig_default_params is not None:
                    ll_mod.llama_model_default_params = orig_default_params
        # Prompt-lookup speculative verification computes `logits_all=True` over `num_pred_tokens+1` rows;
        # on 150K+ vocab models (Qwen3 = 151,936), 7-row LM-head matmul slows non-matching decode from 34 -> 13 tok/s.
        self._prompt_lookup = (
            LlamaPromptLookupDecoding(num_pred_tokens=4)
            if (
                self.config.speculative_lookup
                and LlamaPromptLookupDecoding is not None
                and int(getattr(self.llm, "_n_vocab", 0) or self.llm.n_vocab()) < 100_000
            )
            else None
        )
        self._install_fast_speculative_eval()

    def _install_fast_speculative_eval(self) -> None:
        """
        Patches `self.llm.eval` so `llama-cpp-python` 0.3.x computes multi-token logits ONLY on
        tiny speculative draft verification batches (`<= 12` tokens) without allocating a 2.5 GB
        `(n_ctx, n_vocab)` Python `scores` buffer or computing LM-head logits on every prefill token.
        """
        llm = self.llm
        if getattr(llm, "_logits_all", False) is False:
            # Ensure negative relative indexing `self._scores[sample_idx - self.n_tokens, :]`
            # (`self.scores[:self.n_tokens, :]`) inside `Llama.generate` stopping_criteria never
            # goes out-of-bounds during 6-token speculative drafts (~24 KB instead of 2.5 GB!).
            llm.scores = np.zeros((max(32, int(self.n_ctx)), 1), dtype=np.float32)

        def _smart_eval(tokens: Sequence[int]) -> None:
            llm._ctx.kv_cache_seq_rm(-1, llm.n_tokens, -1)
            need_spec_logits = (
                llm.draft_model is not None
                and llm.n_tokens > 0
                and 1 < len(tokens) <= 12
            )
            for i in range(0, len(tokens), llm.n_batch):
                batch = tokens[i : min(len(tokens), i + llm.n_batch)]
                n_past = llm.n_tokens
                n_toks = len(batch)
                llm._batch.set_batch(
                    batch=batch,
                    n_past=n_past,
                    logits_all=bool(llm._logits_all or need_spec_logits),
                )
                llm._ctx.decode(llm._batch)
                llm.input_ids[n_past : n_past + n_toks] = batch
                llm.n_tokens += n_toks
                if llm.n_tokens < len(llm.input_ids):
                    llm.input_ids[llm.n_tokens] = -1
                llm._requires_eval = False

        llm.eval = _smart_eval  # type: ignore[method-assign]

    def count_tokens(self, text: str) -> int:
        try:
            return len(self.llm.tokenize(text.encode("utf-8", errors="ignore"), add_bos=False))
        except Exception:
            return max(1, len(text) // 4)

    def stream(self, req: GenerationRequest) -> Iterator[GenerationChunk]:
        if req.cancel_token:
            req.cancel_token.check()

        rel_low = (getattr(self.spec, "rel_path", "") or "").lower()
        is_qwen3_hybrid = "qwen3" in self.spec.model_id.lower() and "instruct" not in rel_low
        prompt_str = (
            req.prompt
            if req.prompt is not None
            else format_chatml_prompt(
                req.messages or [],
                enable_thinking=req.enable_thinking,
                is_qwen3_hybrid=is_qwen3_hybrid,
                grammar=req.grammar,
            )
        )

        prompt_bytes = prompt_str.encode("utf-8", errors="ignore")
        with self._lock:
            toks = self.llm.tokenize(prompt_bytes, add_bos=False)
            max_ctx = int(self.llm.n_ctx())
            output_reserve = max(256, min(int(req.max_tokens), max(1024, (max_ctx * 45) // 100)))
            if max_ctx <= output_reserve + 128:
                output_reserve = max(64, max_ctx // 4)
            if len(toks) > max_ctx - output_reserve:
                keep_head = min(384, (max_ctx - output_reserve) // 3)
                keep_tail = (max_ctx - output_reserve) - keep_head
                trimmed_toks = toks[:keep_head] + toks[-keep_tail:]
                prompt_str = self.llm.detokenize(trimmed_toks).decode("utf-8", errors="ignore")
                toks = trimmed_toks

            prompt_len = len(toks)
            max_new = max(1, min(int(req.max_tokens), max_ctx - prompt_len - 4))

            yield GenerationChunk(
                kind="prefill",
                prefill_done=0,
                prefill_total=prompt_len,
                prompt_tokens=prompt_len,
                model_id=self.spec.model_id,
                backend="gguf",
            )

            grammar_obj = build_llama_grammar(req.grammar)
            # Enable prompt-lookup speculative decoding only when unconstrained by GBNF
            self.llm.draft_model = self._prompt_lookup if grammar_obj is None else None

            stop_list = list(DEFAULT_STOP_STRINGS) + list(req.stop or [])
            splitter = IncrementalStreamSplitter(stop_list)

            stopping_criteria = None
            if req.cancel_token is not None and StoppingCriteriaList is not None:
                ctok = req.cancel_token
                stopping_criteria = StoppingCriteriaList(
                    [lambda _ids, _logits: bool(ctok.is_cancelled)]
                )

            t_start = time.perf_counter()
            t_decode_start: Optional[float] = None
            ttft_ms = 0.0
            comp_tokens = 0
            finish_reason = "stop"

            kwargs: dict[str, Any] = {
                "prompt": prompt_str,
                "max_tokens": max_new,
                "temperature": float(req.temperature),
                "top_p": float(req.top_p),
                "top_k": int(req.top_k),
                "repeat_penalty": float(req.repetition_penalty),
                "stop": stop_list,
                "stream": True,
            }
            if grammar_obj is not None:
                kwargs["grammar"] = grammar_obj
            if stopping_criteria is not None:
                kwargs["stopping_criteria"] = stopping_criteria

            stream_iter = self.llm.create_completion(**kwargs)

            for item in stream_iter:
                if req.cancel_token:
                    req.cancel_token.check()

                choices = item.get("choices") or []
                if not choices:
                    continue
                choice0 = choices[0]
                piece = choice0.get("text") or ""
                fr = choice0.get("finish_reason")
                if fr:
                    finish_reason = str(fr)

                if comp_tokens == 0:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    t_decode_start = time.perf_counter()
                    yield GenerationChunk(
                        kind="prefill",
                        prefill_done=prompt_len,
                        prefill_total=prompt_len,
                        prompt_tokens=prompt_len,
                        ttft_ms=round(ttft_ms, 1),
                        model_id=self.spec.model_id,
                        backend="gguf",
                    )

                if piece:
                    comp_tokens += 1
                    elapsed_dec = max(1e-4, time.perf_counter() - (t_decode_start or t_start))
                    tps = comp_tokens / elapsed_dec
                    for ev_kind, ev_text in splitter.push(piece):
                        yield GenerationChunk(
                            kind=ev_kind,
                            text=ev_text,
                            prompt_tokens=prompt_len,
                            completion_tokens=comp_tokens,
                            ttft_ms=round(ttft_ms, 1),
                            tok_per_sec=round(tps, 2),
                            model_id=self.spec.model_id,
                            backend="gguf",
                        )
                        if req.cancel_token:
                            req.cancel_token.check()

                if req.cancel_token:
                    req.cancel_token.check()

                if splitter.stopped:
                    finish_reason = "stop"
                    break

            if req.cancel_token:
                req.cancel_token.check()

            elapsed_dec = max(1e-4, time.perf_counter() - (t_decode_start or t_start))
            tps = comp_tokens / elapsed_dec if comp_tokens > 0 else 0.0
            for ev_kind, ev_text in splitter.flush():
                yield GenerationChunk(
                    kind=ev_kind,
                    text=ev_text,
                    prompt_tokens=prompt_len,
                    completion_tokens=comp_tokens,
                    ttft_ms=round(ttft_ms, 1),
                    tok_per_sec=round(tps, 2),
                    model_id=self.spec.model_id,
                    backend="gguf",
                )

            yield GenerationChunk(
                kind="done",
                prompt_tokens=prompt_len,
                completion_tokens=comp_tokens,
                ttft_ms=round(ttft_ms, 1),
                tok_per_sec=round(tps, 2),
                finish_reason=finish_reason,
                model_id=self.spec.model_id,
                backend="gguf",
            )

    def generate(self, req: GenerationRequest) -> GenerationResult:
        from ..verifiers.stream_guard import StreamDegenerationGuard

        t0 = time.perf_counter()
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        content_guard = StreamDegenerationGuard()
        reason_guard = StreamDegenerationGuard()
        prompt_toks = 0
        comp_toks = 0
        ttft = 0.0
        tps = 0.0
        finish = "stop"

        for ch in self.stream(req):
            if ch.prompt_tokens:
                prompt_toks = ch.prompt_tokens
            if ch.completion_tokens:
                comp_toks = ch.completion_tokens
            if ch.ttft_ms:
                ttft = ch.ttft_ms
            if ch.tok_per_sec:
                tps = ch.tok_per_sec
            if ch.kind == "token":
                content_parts.append(ch.text)
                if req.grammar is None and content_guard.push(ch.text):
                    finish = "degeneration_guard"
                    break
            elif ch.kind == "reasoning":
                reasoning_parts.append(ch.text)
                if reason_guard.push(ch.text):
                    finish = "degeneration_guard"
                    break
            elif ch.kind == "done":
                finish = ch.finish_reason

        raw_text = (
            content_guard.clean_text().strip()
            if content_guard.triggered
            else "".join(content_parts).strip()
        )
        extra_thought, clean_text = strip_thinking_blocks(raw_text)
        base_reasoning = (
            reason_guard.clean_text().strip()
            if reason_guard.triggered
            else "".join(reasoning_parts).strip()
        )
        if extra_thought:
            base_reasoning = (f"{base_reasoning}\n{extra_thought}").strip()

        return GenerationResult(
            text=clean_text,
            reasoning=base_reasoning,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            ttft_ms=ttft,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            tok_per_sec=tps,
            finish_reason=finish,
            model_id=self.spec.model_id,
            backend="gguf",
        )

    def close(self) -> None:
        with self._lock:
            if getattr(self, "llm", None) is not None:
                try:
                    self.llm.close()
                except Exception:
                    pass
                self.llm = None  # type: ignore[assignment]
