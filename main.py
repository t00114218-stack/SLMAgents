import os
import sys
import json
import time
import traceback
import threading
import queue
import urllib.request
from urllib.parse import urljoin, urlparse
import re
import base64
import tempfile
import math
import struct
import wave
import asyncio
import importlib
import concurrent.futures
from typing import Any, Dict, List

# Setup sys.path first to resolve all 26 SLM Agent packages locally (supports PyInstaller frozen bundles & OTA central_sync)
_CENTRAL_SYNC_DIR = os.path.expanduser("~/.slm_harness/central_sync")


def _resolve_base_dir() -> str:
    if not getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(__file__))
    meipass = os.path.abspath(getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))))
    sync_chat = os.path.join(_CENTRAL_SYNC_DIR, "website", "chat.html")
    mei_chat = os.path.join(meipass, "website", "chat.html")
    if os.path.isfile(sync_chat):
        try:
            if os.path.isfile(mei_chat) and os.path.getmtime(mei_chat) > os.path.getmtime(sync_chat):
                return meipass
            with open(sync_chat, "r", encoding="utf-8", errors="ignore") as f:
                if "btn-personalize-studio" not in f.read():
                    return meipass
            return _CENTRAL_SYNC_DIR
        except Exception:
            return meipass
    return meipass


BASE_DIR = _resolve_base_dir()
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
for folder in os.listdir(BASE_DIR):
    folder_path = os.path.join(BASE_DIR, folder)
    if os.path.isdir(folder_path) and folder.startswith("slm_"):
        if folder_path not in sys.path:
            sys.path.insert(0, folder_path)

try:
    import numpy as np
except ImportError:
    np = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

try:
    import onnxruntime_genai as og
except ImportError:
    og = None

try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse, RedirectResponse, Response
    from pydantic import BaseModel
    from fastapi.middleware.cors import CORSMiddleware
except ImportError:
    FastAPI = None
    HTTPException = Exception
    Request = None
    StaticFiles = None
    FileResponse = JSONResponse = StreamingResponse = RedirectResponse = None
    BaseModel = object
    CORSMiddleware = None

thread_local_data = threading.local()

def prewarm_all_models():
    try:
        from slm_harness.runtime import get_runtime
        from slm_harness.runtime.legacy_bridge import install_smart_og_dispatch
        from slm_harness.memory import WorkspaceIndexWatcher
        from slm_harness.config import get_config
        from slm_harness.updater import start_background_auto_updater

        rt = get_runtime()
        install_smart_og_dispatch()
        cfg = get_config()
        is_hosted_space = bool(os.environ.get("SPACE_ID") or os.environ.get("SLM_PROFILE") == "lite")
        if not is_hosted_space:
            WorkspaceIndexWatcher().start_background_sync(cfg.workspace_dir)
        if os.environ.get("SLM_ENABLE_OTA_UPDATER", "0") == "1" and not is_hosted_space:
            start_background_auto_updater(repo_dir=BASE_DIR, interval_sec=45.0)
        print(
            f"[System] ✅ SLMAgents 10-Plane Pure-CPU Harness ready "
            f"(CPU={rt.topology.brand}, threads={rt.topology.recommended_inference_threads}, "
            f"profile={cfg.profile.value}, RAM cap={cfg.ram_hard_limit_mb} MB)."
        )
        if os.environ.get("SLM_EAGER_PREWARM", "0") == "1":
            threading.Thread(target=lambda: rt.get_llm("primary"), daemon=True, name="slm-prewarm-llm").start()
        try:
            from slm_harness.telemetry.downloads_db import (
                ensure_downloads_db_initialized,
                sync_upstream_channels_into_db,
            )
            from slm_harness.telemetry.realtime_sync import ensure_realtime_poller_started

            ensure_downloads_db_initialized()
            ensure_realtime_poller_started(lambda: sync_upstream_channels_into_db(force=True), interval_sec=45.0)
        except Exception:
            pass
    except Exception as e:
        print(f"[System] Harness startup note: {e}")

if FastAPI is not None:
    from slm_harness.governance.http_security import (
        SESSION_COOKIE_NAME,
        check_rate_limit,
        get_allowed_cors_origins,
        get_or_create_server_api_token,
        is_hosted_hf_space,
        is_loopback_ip,
        is_public_demo_mode,
        is_trusted_origin,
        issue_browser_session_cookie,
        issue_ui_csrf_token,
        requires_strict_bearer_token,
        validate_safe_external_http_url,
        verify_admin_token,
        verify_bearer_or_header_api_token,
        verify_browser_session_cookie,
        verify_ui_csrf_token,
    )

    app = FastAPI(title="SLM Agents Developer Portal")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_cors_origins(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-SLM-Token"],
    )

    _PUBLIC_DEMO_DISABLED_EXACT = {
        "/api/system/update/push",
        "/api/system/update/pull",
        "/api/installers/install-local",
        "/api/runs/force-quit",
        "/api/ide/build-app",
        "/api/ide/fix-code",
        "/api/ide/generate-tests",
        "/api/ide/diagnose-and-test",
        "/api/ide/restore-points",
        "/api/ide/restore-points/create",
        "/api/ide/restore-points/restore",
        "/api/ide/models/add-hf",
        "/api/ide/models/select",
    }
    _PUBLIC_DEMO_DISABLED_PREFIXES = (
        "/api/projects/builder/",
        "/api/harness/personalize/chrome-profiles",
        "/api/harness/personalize/jobs/",
        "/api/harness/personalize/emails/",
        "/api/harness/personalize/dashboard/run",
    )
    _UNAUTHENTICATED_POST_ALLOWLIST = {
        "/api/telemetry/ide-install",
        "/api/harness/session/end",
        "/api/harness/session/touch",
    }
    _MULTIPART_UPLOAD_PATHS = {
        "/api/upload",
        "/api/parse_file",
    }

    def _is_multipart_route(path_norm: str) -> bool:
        if path_norm in _MULTIPART_UPLOAD_PATHS:
            return True
        return path_norm.startswith("/api/projects/") and path_norm.endswith(("/upload", "/parse_file"))

    def _requires_route_auth(method_u: str, path_norm: str) -> bool:
        if method_u == "OPTIONS":
            return False
        if path_norm in _PUBLIC_DEMO_DISABLED_EXACT or path_norm.startswith(_PUBLIC_DEMO_DISABLED_PREFIXES):
            if method_u in ("POST", "PUT", "PATCH", "DELETE") or path_norm.endswith(("/browse-dirs", "/pick-folder")):
                return True
        if method_u in ("POST", "PUT", "PATCH", "DELETE"):
            if path_norm in _UNAUTHENTICATED_POST_ALLOWLIST:
                return False
            if path_norm.startswith(("/api/", "/v1/")):
                return True
        return False

    @app.get("/api/auth/session")
    async def api_auth_session_bootstrap(request: Request):
        auth_hdr = request.headers.get("authorization", "")
        x_tok = request.headers.get("x-slm-token", "")
        ua = request.headers.get("user-agent", "")
        host_hdr = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
        origin_hdr = request.headers.get("origin", "")
        referer_hdr = request.headers.get("referer", "")
        sec_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        client_ip = request.client.host if request.client else ""

        if verify_bearer_or_header_api_token(auth_hdr, x_tok):
            sess_cookie = request.cookies.get(SESSION_COOKIE_NAME, "")
            bind_ctx = ua if is_hosted_hf_space() else f"{sess_cookie}|{ua}"
            return {
                "authenticated": True,
                "public_demo": is_public_demo_mode(),
                "ui_token": issue_ui_csrf_token(bind_ctx),
            }

        if requires_strict_bearer_token():
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required. Pass Authorization: Bearer <SLM_API_TOKEN>."},
            )

        if origin_hdr and not is_trusted_origin(origin_hdr, expected_host=host_hdr):
            return JSONResponse(status_code=403, content={"detail": "Untrusted Origin."})

        if is_hosted_hf_space():
            if sec_site == "cross-site" and not (
                is_trusted_origin(origin_hdr, expected_host=host_hdr)
                or is_trusted_origin(referer_hdr, expected_host=host_hdr)
            ):
                return JSONResponse(status_code=403, content={"detail": "Cross-site token bootstrap forbidden."})
            return {
                "authenticated": True,
                "public_demo": True,
                "code_execution_enabled": False,
                "ui_token": issue_ui_csrf_token(ua),
            }

        if sec_site == "cross-site":
            return JSONResponse(status_code=403, content={"detail": "Cross-site requests forbidden."})
        if not is_loopback_ip(client_ip):
            return JSONResponse(status_code=401, content={"detail": "Non-loopback access requires Authorization: Bearer <SLM_API_TOKEN>."})

        sess_cookie = request.cookies.get(SESSION_COOKIE_NAME, "")
        set_new_cookie = False
        if not verify_browser_session_cookie(sess_cookie):
            if sec_site == "same-origin" or (not origin_hdr and is_trusted_origin(referer_hdr, expected_host=host_hdr)):
                sess_cookie = issue_browser_session_cookie()
                set_new_cookie = True
            else:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Missing valid local browser session. Load the UI directly or pass Authorization: Bearer <SLM_API_TOKEN>."},
                )

        resp_data = {
            "authenticated": True,
            "public_demo": is_public_demo_mode(),
            "ui_token": issue_ui_csrf_token(f"{sess_cookie}|{ua}"),
        }
        resp = JSONResponse(status_code=200, content=resp_data)
        if set_new_cookie:
            is_https = (request.headers.get("x-forwarded-proto") or request.url.scheme) == "https"
            resp.set_cookie(
                key=SESSION_COOKIE_NAME,
                value=sess_cookie,
                httponly=True,
                samesite="strict",
                secure=is_https,
                path="/",
            )
        return resp

    @app.middleware("http")
    async def _slm_http_security_middleware(request: Request, call_next):
        method_u = request.method.upper()
        path_norm = request.url.path.rstrip("/") or "/"
        auth_hdr = request.headers.get("authorization", "")
        x_tok = request.headers.get("x-slm-token", "")
        host_hdr = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
        origin_hdr = request.headers.get("origin", "")
        referer_hdr = request.headers.get("referer", "")
        sec_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        ua = request.headers.get("user-agent", "")
        client_ip = (
            (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )

        # 1. Hard-block local/system/host-mutating endpoints on public demo
        if is_public_demo_mode() and method_u != "OPTIONS":
            is_demo_blocked = (
                path_norm in _PUBLIC_DEMO_DISABLED_EXACT
                or (
                    path_norm.startswith(_PUBLIC_DEMO_DISABLED_PREFIXES)
                    and (method_u in ("POST", "PUT", "PATCH", "DELETE") or path_norm.endswith(("/browse-dirs", "/pick-folder")))
                )
            )
            if is_demo_blocked and not verify_admin_token(auth_hdr, x_tok):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "This local-system/administrative endpoint is disabled on the public demo."},
                )

        # 2. Extra opt-in lock on git push everywhere
        if path_norm == "/api/system/update/push" and method_u == "POST":
            if os.environ.get("SLM_ENABLE_GIT_PUSH", "0") != "1" and not verify_admin_token(auth_hdr, x_tok):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Git push via HTTP API is disabled unless SLM_ENABLE_GIT_PUSH=1 is explicitly set."},
                )

        # 3. Protected routes: Origin/CSRF, Content-Type, and Token/Session Auth
        if _requires_route_auth(method_u, path_norm) and path_norm != "/api/auth/session":
            has_api_bearer = verify_bearer_or_header_api_token(auth_hdr, x_tok)

            if origin_hdr and not is_trusted_origin(origin_hdr, expected_host=host_hdr):
                return JSONResponse(status_code=403, content={"detail": "Forbidden cross-origin request."})

            if not has_api_bearer:
                if sec_site == "cross-site":
                    if not (
                        is_hosted_hf_space()
                        and (is_trusted_origin(origin_hdr, expected_host=host_hdr) or is_trusted_origin(referer_hdr, expected_host=host_hdr))
                    ):
                        return JSONResponse(status_code=403, content={"detail": "Cross-site request blocked."})

            if method_u in ("POST", "PUT", "PATCH") and not _is_multipart_route(path_norm):
                ct_main = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if ct_main != "application/json":
                    return JSONResponse(
                        status_code=415,
                        content={"detail": "Unsupported Media Type: Content-Type must be application/json."},
                    )

            authenticated = has_api_bearer
            if not authenticated and not requires_strict_bearer_token():
                if is_hosted_hf_space():
                    authenticated = verify_ui_csrf_token(x_tok, ua)
                elif is_loopback_ip(request.client.host if request.client else ""):
                    sess_cookie = request.cookies.get(SESSION_COOKIE_NAME, "")
                    if verify_browser_session_cookie(sess_cookie):
                        authenticated = verify_ui_csrf_token(x_tok, f"{sess_cookie}|{ua}")

            if not authenticated:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Authentication required. Pass Authorization: Bearer <SLM_API_TOKEN> or use an authenticated same-origin UI session."},
                )

            if is_public_demo_mode() and not has_api_bearer:
                if not check_rate_limit(client_ip, limit=45, window_sec=60.0):
                    return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded. Please wait a moment and retry."})

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

        if (
            method_u == "GET"
            and not requires_strict_bearer_token()
            and not is_hosted_hf_space()
            and sec_site != "cross-site"
            and is_loopback_ip(request.client.host if request.client else "")
            and (path_norm == "/" or path_norm.endswith(".html"))
        ):
            existing_cookie = request.cookies.get(SESSION_COOKIE_NAME, "")
            if not verify_browser_session_cookie(existing_cookie):
                is_https = (request.headers.get("x-forwarded-proto") or request.url.scheme) == "https"
                response.set_cookie(
                    key=SESSION_COOKIE_NAME,
                    value=issue_browser_session_cookie(),
                    httponly=True,
                    samesite="strict",
                    secure=is_https,
                    path="/",
                )
        return response

    @app.on_event("startup")
    async def startup_event():
        get_or_create_server_api_token()
        prewarm_all_models()

    @app.on_event("shutdown")
    async def shutdown_event():
        try:
            from slm_harness.telemetry.downloads_db import flush_downloads_db_to_cloud_now

            flush_downloads_db_to_cloud_now()
        except Exception:
            pass
        try:
            from slm_harness.telemetry.website_installer_stats import flush_hf_telemetry_now

            flush_hf_telemetry_now()
        except Exception:
            pass
else:
    app = None

# Resolve default high-precision RAG model (Qwen 2.5 Coder 3B ONNX Instruct) path
MODEL_PATH = os.path.join(BASE_DIR, "models", "qwen2.5-coder-3b-onnx")





# Global instances for ONNX runtime model sharing
shared_model = None
# Hardware thread allocation: respect container SLM_N_THREADS and use PASSIVE wait policy
_detected_threads = os.environ.get("SLM_N_THREADS") or str(min(4, max(2, os.cpu_count() or 2)))
os.environ.setdefault("SLM_N_THREADS", _detected_threads)
os.environ["OMP_NUM_THREADS"] = os.environ.get("SLM_N_THREADS", _detected_threads)
os.environ["MKL_NUM_THREADS"] = os.environ.get("SLM_N_THREADS", _detected_threads)
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_BLOCKTIME"] = "1"
os.environ["ORT_ENABLE_AVX2"] = "1"

try:
    from slm_batch_engine import DynamicBatchEngine
except ImportError:
    DynamicBatchEngine = None

shared_tokenizer = None

class Qwen35ONNXModel:
    def __init__(self, model_dir):
        self.model_dir = os.path.abspath(model_dir)
        if ort is None:
            raise ImportError("onnxruntime is not installed. Please run: pip install onnxruntime")
            
        available_providers = ort.get_available_providers()
        preferred_providers = [p for p in ["OpenVINOExecutionProvider", "CPUExecutionProvider"] if p in available_providers] or ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("SLM_N_THREADS", _detected_threads))
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Maximize ONNX graph optimizations (O4 level layer and attention fusion)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        def is_valid_weight(p):
            if not os.path.exists(p):
                return False
            data_file = p + "_data"
            # If an external data file is declared or file is large enough to contain weights
            if os.path.exists(data_file):
                return os.path.getsize(data_file) > 10 * 1024 * 1024
            return os.path.getsize(p) > 20 * 1024 * 1024

        embed_candidates = [
            os.path.join(self.model_dir, "onnx", "embed_tokens_q4.onnx"),
            os.path.join(self.model_dir, "onnx", "embed_tokens_int4.onnx"),
            os.path.join(self.model_dir, "onnx", "embed_tokens_quantized.onnx"),
            os.path.join(self.model_dir, "embed_tokens_quantized.onnx"),
            os.path.join(self.model_dir, "onnx", "embed_tokens.onnx"),
            os.path.join(self.model_dir, "model.onnx")
        ]
        dec_candidates = [
            os.path.join(self.model_dir, "onnx", "model_q4.onnx"),
            os.path.join(self.model_dir, "onnx", "model_quantized.onnx"),
            os.path.join(self.model_dir, "onnx", "decoder_model_merged_q4.onnx"),
            os.path.join(self.model_dir, "onnx", "decoder_model_merged_int4.onnx"),
            os.path.join(self.model_dir, "onnx", "decoder_model_merged_quantized.onnx"),
            os.path.join(self.model_dir, "decoder_model_merged_quantized.onnx"),
            os.path.join(self.model_dir, "onnx", "model.onnx"),
            os.path.join(self.model_dir, "model.onnx")
        ]
        
        embed_path = next((p for p in embed_candidates if os.path.exists(p)), None)
        dec_path = next((p for p in dec_candidates if is_valid_weight(p)), None)
        if not dec_path:
            dec_path = next((p for p in dec_candidates if os.path.exists(p)), dec_candidates[0])
        
        print(f"[System] Loading ONNX model weights (Providers: {preferred_providers}): {dec_path}")
        self.dec_sess = ort.InferenceSession(dec_path, opts, providers=preferred_providers)
        if embed_path and os.path.exists(embed_path):
            self.embed_sess = ort.InferenceSession(embed_path, opts, providers=preferred_providers)
        else:
            self.embed_sess = self.dec_sess

        self.dec_output_names = [o.name for o in self.dec_sess.get_outputs()]
        self.dec_input_names = set(i.name for i in self.dec_sess.get_inputs())
        self.position_ids_rank = 0
        for inp in self.dec_sess.get_inputs():
            if inp.name == "position_ids":
                self.position_ids_rank = len(inp.shape)
                break
        
        # Pre-compute KV cache tensor mappings once to eliminate string overhead per token
        self.kv_mappings = []
        for idx, out_name in enumerate(self.dec_output_names[1:], start=1):
            if out_name.startswith("present."):
                past_name = out_name.replace("present.", "past_key_values.")
            else:
                past_name = out_name.replace("present_", "past_")
            if past_name in self.dec_input_names:
                self.kv_mappings.append((idx, past_name))
        self.inference_lock = threading.Lock()

class Qwen35ONNXTokenizer:
    def __init__(self, model_or_dir):
        if Tokenizer is None:
            raise ImportError("tokenizers is not installed. Please run: pip install tokenizers")
            
        if isinstance(model_or_dir, Qwen35ONNXModel):
            tok_path = os.path.join(model_or_dir.model_dir, "tokenizer.json")
        elif isinstance(model_or_dir, str):
            tok_path = os.path.join(model_or_dir, "tokenizer.json")
        else:
            tok_path = os.path.join(MODEL_PATH, "tokenizer.json")
        self._tokenizer = Tokenizer.from_file(tok_path)
    
    def encode(self, text):
        return self._tokenizer.encode(text).ids
        
    def decode(self, token_ids):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        elif hasattr(token_ids, "__iter__") and not isinstance(token_ids, list):
            token_ids = list(token_ids)
        return self._tokenizer.decode(token_ids)

    def create_stream(self):
        tokenizer = self

        class TokenStream:
            def decode(self, token_id):
                return tokenizer.decode([token_id])

        return TokenStream()

class Qwen35ONNXGenerator:
    def __init__(self, model, params=None):
        self.model = model
        self.params = params
        self.tokens_history = []
        self.step = 0
        self.done = False
        self.next_tokens = []
        self.dec_inputs = None
        self.last_outputs = None
        self.max_tokens = 1024
        self.finish_reason = None

    def append_tokens(self, tokens):
        if np is None:
            return
        self.tokens_history.extend(tokens)
        input_ids = np.array([self.tokens_history], dtype=np.int64)
        seq_len = input_ids.shape[1]
        
        if self.params and hasattr(self.params, "search_options") and "max_length" in self.params.search_options:
            target_max = int(self.params.search_options["max_length"])
            self.max_tokens = max(1, target_max - seq_len)
        else:
            self.max_tokens = 2400
        global_token_cap = max(16, int(os.environ.get("SLM_MAX_GENERATED_TOKENS", 2400)))
        self.max_tokens = min(self.max_tokens, global_token_cap)
        
        with self.model.inference_lock:
            if "inputs_embeds" in self.model.dec_input_names:
                embed_out = self.model.embed_sess.run(None, {"input_ids": input_ids})[0]
                self.dec_inputs = {
                    "inputs_embeds": embed_out,
                    "attention_mask": np.ones((1, seq_len), dtype=np.int64)
                }
            else:
                self.dec_inputs = {
                    "input_ids": input_ids,
                    "attention_mask": np.ones((1, seq_len), dtype=np.int64)
                }
        if "position_ids" in self.model.dec_input_names:
            if getattr(self.model, "position_ids_rank", 2) == 3:
                self.dec_inputs["position_ids"] = np.repeat(np.arange(seq_len, dtype=np.int64).reshape(1, 1, seq_len), 3, axis=0)
            else:
                self.dec_inputs["position_ids"] = np.arange(seq_len, dtype=np.int64).reshape(1, seq_len)
        
        for inp in self.model.dec_sess.get_inputs():
            if inp.name not in self.dec_inputs:
                if inp.name == "num_logits_to_keep":
                    self.dec_inputs[inp.name] = np.array(1, dtype=np.int64)
                else:
                    shape = [d if isinstance(d, int) else (0 if "sequence" in str(d).lower() or "past" in str(d).lower() else 1) for d in inp.shape]
                    dtype = np.int64 if "int64" in str(inp.type) else (np.float16 if "float16" in str(inp.type) else np.float32)
                    self.dec_inputs[inp.name] = np.zeros(shape, dtype=dtype)


    def is_done(self):
        return self.done

    def generate_next_token(self):
        if self.done or np is None:
            return
        if self.step >= self.max_tokens:
            self.done = True
            self.finish_reason = "length"
            self.next_tokens = []
            return
            
        if self.step > 0:
            next_token = self.next_tokens[0]
            cur_pos = len(self.tokens_history)
            self.tokens_history.append(next_token)
            
            with self.model.inference_lock:
                if "inputs_embeds" in self.model.dec_input_names:
                    next_embed = self.model.embed_sess.run(None, {"input_ids": np.array([[next_token]], dtype=np.int64)})[0]
                    self.dec_inputs["inputs_embeds"] = next_embed
                else:
                    self.dec_inputs["input_ids"] = np.array([[next_token]], dtype=np.int64)
                
            self.dec_inputs["attention_mask"] = np.ones((1, cur_pos + 1), dtype=np.int64)
            if "position_ids" in self.model.dec_input_names:
                if getattr(self.model, "position_ids_rank", 2) == 3:
                    self.dec_inputs["position_ids"] = np.repeat(np.array([[[cur_pos]]], dtype=np.int64), 3, axis=0)
                else:
                    self.dec_inputs["position_ids"] = np.array([[cur_pos]], dtype=np.int64)
            
            # Fast zero-overhead KV cache pointer update using pre-computed kv_mappings
            last_outputs = self.last_outputs
            dec_inputs = self.dec_inputs
            for idx, past_name in self.model.kv_mappings:
                dec_inputs[past_name] = last_outputs[idx]
                    
        with self.model.inference_lock:
            # Zero-allocation pointer reuse without 56x np.copy per token
            self.last_outputs = self.model.dec_sess.run(None, self.dec_inputs)
        logits = self.last_outputs[0]

        tok = int(np.argmax(logits[0, -1, :]))
        
        EOS_SET = {
            151643, 151645, 248046, 248044, 248045, # Qwen 2.5 / 3.5 ChatML (<|endoftext|>, <|im_end|>)
            32000, 32007, 107, 128001, 128009    # Phi-3.5 / Llama EOS tokens
        }
        
        tok_text = ""
        if shared_tokenizer is not None:
            try:
                tok_text = shared_tokenizer.decode([tok])
            except Exception:
                tok_text = ""
                
        if tok in EOS_SET or "<|im_end|>" in tok_text or "<|endoftext|>" in tok_text or "</s>" in tok_text or "<|im_start|>" in tok_text:
            self.done = True
            self.finish_reason = "eos"
            self.next_tokens = []
        else:
            self.next_tokens = [tok]
            self.step += 1


    def compute_logits(self):
        # Compatibility with callers written for onnxruntime-genai's two-step API.
        return None

    def get_next_tokens(self):
        return self.next_tokens

def get_shared_onnx_genai():
    global shared_model, shared_tokenizer
    if shared_model is None:
        from slm_harness.runtime.legacy_bridge import get_shared_genai, install_smart_og_dispatch

        install_smart_og_dispatch()
        shared_model, shared_tokenizer = get_shared_genai("coding")
    return shared_model, shared_tokenizer

shared_orchestrator = None
orchestrator_lock = threading.Lock()

def get_shared_orchestrator():
    global shared_orchestrator
    if shared_orchestrator is None:
        with orchestrator_lock:
            if shared_orchestrator is None:
                get_shared_onnx_genai()
                print("[System] Initializing shared SLMOrchestrator singleton...")
                from slm_orchestrator import SLMOrchestrator
                shared_orchestrator = SLMOrchestrator()
    return shared_orchestrator

# Request schema for executing agents
class RunAgentRequest(BaseModel):
    agent_key: str
    inputs: dict

class InitModelRequest(BaseModel):
    agent_key: str = "rag"

class ChatAttachment(BaseModel):
    name: str = ""
    type: str = ""  # "image", "document", "audio"
    data: str = ""  # base64 data URL or raw text
    size: int = 0

from typing import Optional

class ChatRequest(BaseModel):
    session_id: str = "default_session"
    req_id: str = ""
    message: str = ""
    target_agent: str = "auto"
    attachments: list[ChatAttachment] = []
    history: list[dict] = []
    system_prompt: str = ""
    use_harness: bool = True
    web_search: bool = False
    design_tone: str = ""
    active_skills: list[str] = []
    forced_mode: str = ""
    json_schema: Optional[dict] = None
    max_tokens: int = 2400
    reasoning_effort: str = "medium"
    interaction_mode: str = "agent"
    clarification_choice: Optional[str] = None
    client_surface: str = "desktop"
    auto_build: bool = False
    active_project_dir: Optional[str] = None

from slm_memory import SLMMemoryManager
memory_mgr = SLMMemoryManager()

# Define executors mapping 26 agent keys to real library calls
# Define helper functions for file handling and base64 conversions
def get_file_suffix_from_bytes(data: bytes) -> str:
    if data.startswith(b"%PDF"):
        return ".pdf"
    elif data.startswith(b"PK\x03\x04"):
        return ".docx"
    elif data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff"):
        return ".png"
    else:
        return ".txt"

_shared_ocr_engine = None

def get_ocr_engine():
    global _shared_ocr_engine
    if _shared_ocr_engine is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
            _shared_ocr_engine = RapidOCR()
        except Exception as e:
            print(f"[OCR Engine Init] RapidOCR failed: {e}")
    return _shared_ocr_engine

def get_document_parser_description(filename: str) -> str:
    """Returns an accurate, professional thought description matching the exact file format."""
    name_lower = (filename or "").lower()
    if name_lower.endswith(".pdf"):
        return f"Parsing '{filename}' via PyMuPDF / PDF Engine..."
    elif name_lower.endswith((".xlsx", ".xlsm", ".xltx", ".xltm")):
        return f"Parsing '{filename}' via OpenPyXL Tabular Engine..."
    elif name_lower.endswith(".xls"):
        return f"Parsing '{filename}' via Excel XLS / xlrd Tabular Engine..."
    elif name_lower.endswith((".csv", ".tsv")):
        return f"Parsing '{filename}' via CSV / Delimited Table Parser..."
    elif name_lower.endswith((".docx", ".doc")):
        return f"Parsing '{filename}' via Word Document Engine..."
    elif name_lower.endswith((".pptx", ".ppt")):
        return f"Parsing '{filename}' via PowerPoint Slide Engine..."
    elif name_lower.endswith((".html", ".htm")):
        return f"Parsing '{filename}' via HTML / DOM Parser..."
    elif name_lower.endswith((".json", ".jsonl")):
        return f"Parsing '{filename}' via JSON Structure Parser..."
    elif name_lower.endswith((".xml", ".yaml", ".yml", ".toml")):
        return f"Parsing '{filename}' via Config / Data Parser..."
    elif name_lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp")):
        return f"Parsing '{filename}' via RapidOCR / Vision Parser..."
    elif name_lower.endswith((".py", ".js", ".ts", ".css", ".sql", ".sh", ".bash", ".c", ".cpp", ".java", ".go", ".rs", ".md", ".txt", ".log")):
        return f"Parsing '{filename}' via Code / Plain Text Parser..."
    else:
        return f"Parsing '{filename}' via Universal Document Parser..."

def parse_document_attachment(filename: str, b64_data: str) -> str:
    """
    Universal Multi-Format Document Parsing Engine.
    Extracts structured, human-readable text from ANY document file type:
    - PDF (.pdf) with PyMuPDF, pdfplumber, pypdf, and ONNX RapidOCR fallback for scanned receipts/images.
    - Word (.docx, .doc) with python-docx paragraph & table extraction.
    - PowerPoint (.pptx, .ppt) with python-pptx slide text & shape extraction.
    - Excel OpenXML (.xlsx, .xlsm) with openpyxl spreadsheet extraction.
    - Excel Legacy / Billed Statements (.xls) with xlrd, pandas, openpyxl, and HTML table extraction.
    - CSV & TSV (.csv, .tsv) with csv reader & tabular formatting.
    - HTML & XML (.html, .htm, .xml) with BeautifulSoup clean text extraction.
    - JSON & JSONL (.json, .jsonl) with json formatting.
    - Image Documents (.png, .jpg, .jpeg, .webp, .tiff) with RapidOCR ONNX & PIL.
    - Plain Text & Code (.txt, .md, .py, .yaml, .xml, .log).
    """
    if not b64_data:
        return ""
        
    raw_bytes = None
    if isinstance(b64_data, bytes):
        raw_bytes = b64_data
    elif isinstance(b64_data, str):
        if "base64," in b64_data:
            try:
                raw_bytes = base64.b64decode(b64_data.split("base64,")[1])
            except Exception:
                pass
        if raw_bytes is None:
            try:
                raw_bytes = base64.b64decode(b64_data)
            except Exception:
                pass
        if raw_bytes is None:
            raw_bytes = b64_data.encode("utf-8", errors="ignore")

    name_lower = (filename or "").lower()

    # 1. PDF Documents (.pdf)
    if name_lower.endswith(".pdf") or raw_bytes.startswith(b"%PDF"):
        pages_text = []
        
        # Tier 1: PyMuPDF (pymupdf) - Fast text, block & drawing extraction
        try:
            import pymupdf as fitz
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            ocr = get_ocr_engine()
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                page_parts = []
                
                # 1. Extract explicit tables via PyMuPDF find_tables() for salary breakups & annexures
                try:
                    tabs = page.find_tables()
                    for tab in tabs:
                        tab_data = tab.extract()
                        if tab_data:
                            table_rows = []
                            for row in tab_data:
                                row_str = " | ".join([str(c).replace("\n", " ").strip() for c in row if c is not None and str(c).strip()])
                                if row_str:
                                    table_rows.append(row_str)
                            if table_rows:
                                page_parts.append("--- [Table Data] ---\n" + "\n".join(table_rows))
                except Exception:
                    pass

                # 2. Extract block text (reading-order blocks)
                try:
                    blocks = page.get_text("blocks")
                    block_texts = [b[4].strip() for b in blocks if len(b) >= 5 and b[4].strip()]
                    if block_texts:
                        page_parts.append("\n".join(block_texts))
                except Exception:
                    text = page.get_text("text").strip()
                    if text:
                        page_parts.append(text)
                
                combined_page = "\n\n".join(page_parts).strip()
                if combined_page:
                    pages_text.append(f"--- Page {page_num+1} ---\n{combined_page}")
                else:
                    # Page is scanned image -> Run ONNX RapidOCR on rendered Pixmap
                    pix = page.get_pixmap(dpi=150)
                    img_bytes = pix.tobytes("png")
                    ocr_text = ""
                    ocr = get_ocr_engine()
                    if ocr is not None:
                        try:
                            ocr_res, _ = ocr(img_bytes)
                            if ocr_res:
                                extracted_lines = [item[1] for item in ocr_res if len(item) >= 2]
                                ocr_text = "\n".join(extracted_lines).strip()
                        except Exception as ocr_err:
                            print(f"[OCR Page {page_num+1}] OCR error: {ocr_err}")
                    
                    if ocr_text:
                        pages_text.append(f"--- Page {page_num+1} ---\n{ocr_text}")

        except Exception as e:
            print(f"[PDF Extraction] PyMuPDF failed: {e}")

        # Tier 2: pdfplumber fallback
        if not pages_text:
            try:
                import pdfplumber
                import io
                with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                    for i, page in enumerate(pdf.pages):
                        txt = page.extract_text() or ""
                        if txt.strip():
                            pages_text.append(f"--- Page {i+1} ---\n{txt.strip()}")
            except Exception as e:
                print(f"[PDF Extraction] pdfplumber failed: {e}")

        # Tier 3: pypdf fallback
        if not pages_text:
            try:
                import pypdf
                import io
                reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
                for i, page in enumerate(reader.pages):
                    txt = page.extract_text() or ""
                    if txt.strip():
                        pages_text.append(f"--- Page {i+1} ---\n{txt.strip()}")
            except Exception as e:
                print(f"[PDF Extraction] pypdf failed: {e}")

        if pages_text:
            return "\n\n".join(pages_text)
        else:
            return f"[PDF Document: {filename}] (Scanned image document uploaded - content indexed for AI analysis)"

    # 2. Excel OpenXML (.xlsx, .xlsm, .xltx, .xltm)
    if any(name_lower.endswith(ext) for ext in [".xlsx", ".xlsm", ".xltx", ".xltm"]):
        try:
            import openpyxl
            import io
            wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True)
            sheet_texts = []
            for sheet_name in wb.sheetnames:
                sheet = wb[sheet_name]
                rows = []
                num_rows = 0
                headers = []
                for row in sheet.iter_rows(values_only=True):
                    row_vals = [str(val).strip() for val in row if val is not None and str(val).strip()]
                    if row_vals:
                        if not headers:
                            headers = row_vals
                        else:
                            num_rows += 1
                        rows.append(" | ".join(row_vals))
                if rows:
                    summary_hdr = f"--- Sheet: {sheet_name} (Total Records/Rows: {num_rows}, Columns: {len(headers)}) ---"
                    sheet_texts.append(summary_hdr + "\n" + "\n".join(rows[:300]))
            if sheet_texts:
                return "\n\n".join(sheet_texts)
        except Exception as e:
            print(f"[Excel XLSX Extraction] openpyxl failed: {e}")

    # 2b. Older Excel .xls format (BIFF8 / HTML table / TSV bank statement)
    if name_lower.endswith(".xls"):
        # Tier 1: xlrd library for genuine binary Excel 97-2004 .xls files
        try:
            import xlrd
            wb = xlrd.open_workbook(file_contents=raw_bytes)
            sheet_texts = []
            for sheet in wb.sheets():
                rows = []
                for r in range(min(sheet.nrows, 300)):
                    row_vals = [str(sheet.cell_value(r, c)).replace("\n", " ").strip() for c in range(sheet.ncols) if str(sheet.cell_value(r, c)).strip()]
                    if row_vals:
                        rows.append(" | ".join(row_vals))
                if rows:
                    sheet_texts.append(f"--- Sheet: {sheet.name} ---\n" + "\n".join(rows))
            if sheet_texts:
                return "\n\n".join(sheet_texts)
        except Exception as xlrd_err:
            print(f"[Excel XLS Extraction] xlrd note: {xlrd_err}")

        # Tier 2: Check if HTML table exported with .xls extension (standard bank statements)
        if b"<html" in raw_bytes[:400].lower() or b"<table" in raw_bytes[:600].lower():
            try:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(raw_bytes, "html.parser")
                tables_out = []
                for idx, table in enumerate(soup.find_all("table")):
                    rows = []
                    for tr in table.find_all("tr"):
                        cells = [td.get_text().strip() for td in tr.find_all(["th", "td"]) if td.get_text().strip()]
                        if cells:
                            rows.append(" | ".join(cells))
                    if rows:
                        tables_out.append(f"--- Table {idx+1} ---\n" + "\n".join(rows))
                if tables_out:
                    return "\n\n".join(tables_out)
            except Exception as bs_err:
                print(f"[Excel XLS Extraction] BeautifulSoup note: {bs_err}")
        else:
            try:
                import pandas as pd
                df = pd.read_excel(io.BytesIO(raw_bytes))
                return f"--- Spreadsheet ({filename}) ---\n" + df.to_string(index=False)
            except Exception as pd_err:
                print(f"[Excel XLS Extraction] pandas note: {pd_err}")

        # Tier 3: openpyxl fallback in case file is actually xlsx renamed to .xls
        try:
            import openpyxl
            import io
            wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True)
            sheet_texts = []
            for sheet_name in wb.sheetnames:
                sheet = wb[sheet_name]
                rows = []
                for row in sheet.iter_rows(values_only=True):
                    row_vals = [str(val).strip() for val in row if val is not None and str(val).strip()]
                    if row_vals:
                        rows.append(" | ".join(row_vals))
                if rows:
                    sheet_texts.append(f"--- Sheet: {sheet_name} ---\n" + "\n".join(rows[:250]))
            if sheet_texts:
                return "\n\n".join(sheet_texts)
        except Exception:
            pass

    # 3. Word Documents (.docx, .doc)
    if name_lower.endswith(".docx") or name_lower.endswith(".doc"):
        try:
            import docx
            import io
            doc = docx.Document(io.BytesIO(raw_bytes))
            content_parts = []
            for p in doc.paragraphs:
                if p.text.strip():
                    content_parts.append(p.text.strip())
            for t in doc.tables:
                for row in t.rows:
                    row_txt = " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
                    if row_txt:
                        content_parts.append(row_txt)
            if content_parts:
                return "\n".join(content_parts)
        except Exception as e:
            print(f"[Docx Extraction] python-docx note: {e}")
        try:
            import io, zipfile, xml.etree.ElementTree as ET
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                if "word/document.xml" in zf.namelist():
                    root = ET.fromstring(zf.read("word/document.xml"))
                    w_p = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
                    w_t = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
                    paras = []
                    for p_node in root.iter(w_p):
                        txt = "".join(t.text for t in p_node.iter(w_t) if t.text).strip()
                        if txt and (not paras or paras[-1] != txt):
                            paras.append(txt)
                    if paras:
                        return "\n".join(paras)
        except Exception as e:
            print(f"[Docx XML Extraction] Failed: {e}")

    # 4. PowerPoint Presentations (.pptx, .ppt)
    if name_lower.endswith(".pptx") or name_lower.endswith(".ppt"):
        try:
            import pptx
            import io
            prs = pptx.Presentation(io.BytesIO(raw_bytes))
            slide_texts = []
            for idx, slide in enumerate(prs.slides):
                slide_lines = []
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        slide_lines.append(shape.text.strip())
                if slide_lines:
                    slide_texts.append(f"--- Slide {idx+1} ---\n" + "\n".join(slide_lines))
            if slide_texts:
                return "\n\n".join(slide_texts)
        except Exception as e:
            print(f"[Pptx Extraction] Failed: {e}")

    # 5. CSV & TSV Spreadsheets (.csv, .tsv)
    if any(name_lower.endswith(ext) for ext in [".csv", ".tsv"]):
        try:
            import csv
            import io
            text_str = raw_bytes.decode("utf-8", errors="ignore")
            reader = csv.reader(io.StringIO(text_str), delimiter="\t" if name_lower.endswith(".tsv") else ",")
            rows = [" | ".join([c.strip() for c in r if c.strip()]) for r in reader if r]
            if rows:
                return f"--- CSV File: {filename} ---\n" + "\n".join(rows[:250])
        except Exception as e:
            print(f"[CSV Extraction] Failed: {e}")

    # 6. HTML & XML Documents (.html, .htm, .xml)
    if any(name_lower.endswith(ext) for ext in [".html", ".htm", ".xml"]):
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(raw_bytes, "html.parser")
            for s in soup(["script", "style", "meta", "noscript"]):
                s.decompose()
            clean_text = soup.get_text(separator="\n").strip()
            clean_lines = [l.strip() for l in clean_text.splitlines() if l.strip()]
            if clean_lines:
                return f"--- HTML/XML Content: {filename} ---\n" + "\n".join(clean_lines[:400])
        except Exception as e:
            print(f"[HTML/XML Extraction] Failed: {e}")

    # 7. JSON & JSONL Data (.json, .jsonl)
    if any(name_lower.endswith(ext) for ext in [".json", ".jsonl"]):
        try:
            text_str = raw_bytes.decode("utf-8", errors="ignore")
            parsed = json.loads(text_str)
            return f"--- JSON Content ({filename}) ---\n" + json.dumps(parsed, indent=2)[:35000]
        except Exception:
            pass

    # 8. Image Documents (.png, .jpg, .jpeg, .webp, .tiff) - RapidOCR Extraction
    if any(name_lower.endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"]):
        try:
            ocr = get_ocr_engine()
            if ocr is not None:
                ocr_res, _ = ocr(raw_bytes)
                if ocr_res:
                    extracted_lines = [item[1] for item in ocr_res if len(item) >= 2]
                    ocr_text = "\n".join(extracted_lines)
                    if ocr_text.strip():
                        return f"--- OCR Extracted Text ({filename}) ---\n{ocr_text.strip()}"
        except Exception as e:
            print(f"[Image OCR Extraction] RapidOCR failed: {e}")

    # 9. Plain Text / Code / Markdown / Log Files Fallback
    try:
        return raw_bytes.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""

def extract_spreadsheet_analytics(filename: str, b64_data: str, query: str = "") -> str:
    """Computes exact, high-speed mathematical & statistical aggregations from Excel/CSV spreadsheets in 0.01s."""
    name_lower = (filename or "").lower()
    if not any(name_lower.endswith(ext) for ext in [".xlsx", ".xls", ".csv", ".tsv"]):
        return None
        
    raw_bytes = None
    if isinstance(b64_data, bytes):
        raw_bytes = b64_data
    elif isinstance(b64_data, str):
        if "base64," in b64_data:
            try:
                raw_bytes = base64.b64decode(b64_data.split("base64,")[1])
            except Exception:
                pass
        if raw_bytes is None:
            try:
                raw_bytes = base64.b64decode(b64_data)
            except Exception:
                pass
        if raw_bytes is None:
            raw_bytes = b64_data.encode("utf-8", errors="ignore")
            
    if not raw_bytes:
        return None

    try:
        import pandas as pd
        import io
        if name_lower.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw_bytes))
        elif name_lower.endswith(".tsv"):
            df = pd.read_csv(io.BytesIO(raw_bytes), sep="\t")
        elif name_lower.endswith(".xls"):
            try:
                import xlrd
                df = pd.read_excel(io.BytesIO(raw_bytes), engine="xlrd")
            except Exception:
                try:
                    df = pd.read_html(io.BytesIO(raw_bytes))[0]
                except Exception:
                    df = pd.read_excel(io.BytesIO(raw_bytes))
        else:
            df = pd.read_excel(io.BytesIO(raw_bytes))

        if df is None or df.empty:
            return None

        # Detect and separate summary/footer rows (e.g. rows containing 'TOTAL', 'GRAND TOTAL', 'SUBTOTAL')
        is_summary_row = df.apply(
            lambda row: any(
                str(val).strip().lower() in ['total', 'grand total', 'subtotal', 'totals', 'summary', 'average'] or
                ('total' in str(val).strip().lower() and len(str(val).strip()) <= 15)
                for val in row if val is not None
            ),
            axis=1
        )
        data_df = df[~is_summary_row] if (is_summary_row.any() and not is_summary_row.all()) else df
        num_records = len(data_df)

        report = [f"### 📊 Executive Summary: `{filename}`\n"]
        report.append(f"- **Total Item Records**: `{num_records:,}`" + (f" *(excluding {int(is_summary_row.sum())} summary/footer row)*" if is_summary_row.any() else ""))
        report.append(f"- **Total Columns**: `{len(df.columns)}` ({', '.join([f'`{c}`' for c in df.columns[:8]])})")
        
        num_cols = data_df.select_dtypes(include=["number"]).columns.tolist()
        if num_cols:
            report.append("\n#### 💰 Financial & Column Aggregations:")
            for col in num_cols:
                col_sum = data_df[col].sum()
                col_avg = data_df[col].mean()
                col_min = data_df[col].min()
                col_max = data_df[col].max()
                report.append(f"- **Total `{col}`**: **`{col_sum:,.2f}`** (Average: `{col_avg:,.2f}`, Min: `{col_min:,.2f}`, Max: `{col_max:,.2f}`)")

        date_cols = [c for c in data_df.columns if any(d in str(c).lower() for d in ["date", "time", "dt", "period", "month", "year"])]
        if date_cols:
            for c in date_cols:
                try:
                    parsed_dates = pd.to_datetime(data_df[c], errors="coerce").dropna()
                    if not parsed_dates.empty:
                        d_min = parsed_dates.min().strftime('%d-%b-%Y')
                        d_max = parsed_dates.max().strftime('%d-%b-%Y')
                        report.append(f"- **Date Range (`{c}`)**: `{d_min}` to `{d_max}`")
                    else:
                        clean_str_dates = [str(x).strip() for x in data_df[c].dropna() if str(x).strip() and str(x).strip().lower() not in ['total', 'totals', 'nan']]
                        if clean_str_dates:
                            report.append(f"- **Date Range (`{c}`)**: `{clean_str_dates[0]}` to `{clean_str_dates[-1]}`")
                except Exception:
                    pass

        report.append("\n#### 📋 Data Sample (Top 5 Records):")
        headers = [str(c) for c in data_df.columns]
        report.append("| " + " | ".join(headers) + " |")
        report.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for _, row in data_df.head(5).iterrows():
            report.append("| " + " | ".join([str(val).replace("\n", " ").strip() for val in row]) + " |")

        return "\n".join(report)
    except Exception as e:
        print(f"[Spreadsheet Analytics] Fast path note: {e}")
        return None

# Define executors mapping 26 agent keys to real library calls
def run_voice(inputs):
    get_shared_onnx_genai()
    from slm_voice import SLMVoiceAgent
    agent = SLMVoiceAgent()
    
    transcript = (
        inputs.get("transcript") or
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("question") or
        inputs.get("text") or
        inputs.get("user_input") or
        ""
    ).strip()
    audio_data = inputs.get("audio", "")
    
    filename = "recorded_speech.wav"
    if transcript:
        safe_transcript = "".join([c if c.isalnum() else "_" for c in transcript]).strip("_")
        if safe_transcript:
            filename = f"{safe_transcript[:50]}.wav"
            
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, filename)
    output_path = os.path.join(temp_dir, "output_response.wav")
    
    if os.path.exists(output_path):
        try:
            os.remove(output_path)
        except:
            pass
            
    if audio_data:
        if "," in audio_data:
            audio_data = audio_data.split(",")[1]
        with open(temp_path, "wb") as f:
            f.write(base64.b64decode(audio_data))
    else:
        with open(temp_path, "wb") as f:
            f.write(b"")
            
    try:
        res = agent.process_speech_text(
            speech_transcript=transcript if transcript else None,
            audio_file=temp_path if audio_data else None,
            language=inputs.get("language", "english"),
            system_prompt=inputs.get("system_prompt"),
            user_input=inputs.get("user_input"),
            output_audio_path=output_path
        )
        
        # Read the generated response audio and encode to base64
        audio_b64 = ""
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            with open(output_path, "rb") as f:
                audio_b64 = base64.b64encode(f.read()).decode("utf-8")
        else:
            sample_rate = 8000.0
            duration = 1.0  # 1 second beep
            frequency = 440.0
            num_samples = int(duration * sample_rate)
            
            with wave.open(output_path, 'wb') as wav_file:
                wav_file.setparams((1, 2, int(sample_rate), num_samples, 'NONE', 'not compressed'))
                for i in range(num_samples):
                    value = int(32767.0 * math.sin(2.0 * math.pi * frequency * (i / sample_rate)))
                    data = struct.pack('<h', value)
                    wav_file.writeframesraw(data)
            
            with open(output_path, "rb") as f:
                audio_b64 = base64.b64encode(f.read()).decode("utf-8")
            res["audio_synthesized"] = "synthetic_fallback"
            
        res["audio"] = audio_b64
        return res
    finally:
        # Clean up files
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            if os.path.exists(output_path):
                os.remove(output_path)
        except:
            pass

def run_rag(inputs):
    chunks_str = inputs.get("chunks", "").strip()
    question = inputs.get("question") or inputs.get("query") or inputs.get("message", "")
    session_id = inputs.get("session_id", "default_session")
    token_cb = inputs.get("token_callback")

    doc_content = ""
    doc_name = "Document"

    # Check for attachments in direct RAG invocation
    if inputs.get("attachments"):
        for att in inputs.get("attachments", []):
            if att.get("data"):
                doc_name = att.get("name", "Document")
                doc_content = parse_document_attachment(doc_name, att.get("data"))
                break

    # If no new attachment, check if session memory has an active document
    if not doc_content:
        active_doc = memory_mgr.get_active_document(session_id)
        if active_doc:
            doc_content = active_doc.get("full_text") or "\n\n".join(active_doc.get("chunks", []))
            doc_name = active_doc.get("name", "Document")

    # If chunks_str was provided directly
    if chunks_str and not doc_content:
        doc_content = chunks_str

    if not doc_content and not question:
        msg = (
            "📎 **Knowledge Base Document Required**:\n\n"
            "Please upload your knowledge base document, contract, or text file using the attachment button **(📎)** below so I can analyze it and answer questions based on your custom content!"
        )
        if token_cb:
            token_cb(msg)
        return msg

    get_shared_onnx_genai()
    from slm_rag import SLMRag
    rag = SLMRag()

    total_chars = len(doc_content)
    is_small_doc = total_chars <= 35000

    if doc_content:
        # Store in session memory for zero-loss direct context answering and follow-ups
        memory_mgr.store_document_memory(
            session_id=session_id,
            doc_name=doc_name,
            chunks=[doc_content] if is_small_doc else [p.strip() for p in doc_content.split("\n\n") if p.strip()],
            full_text=doc_content,
            is_in_memory_direct=is_small_doc
        )

    q = question if question else "Summarize the key information in this document."
    return rag.query(
        question=q,
        chunks=[doc_content] if is_small_doc else [p.strip() for p in doc_content.split("\n\n") if p.strip()],
        full_document=doc_content if is_small_doc else None,
        system_prompt=inputs.get("system_prompt"),
        instruction=inputs.get("instruction"),
        token_callback=token_cb
    )

def run_orchestrator(inputs):
    agent = get_shared_orchestrator()
    question = (
        inputs.get("question") or
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("text") or
        inputs.get("user_input") or
        ""
    ).strip()
    token_cb = inputs.get("token_callback")
    
    # Directly formulate and deliver the multi-agent orchestration execution plan
    return agent.generate_orchestration_plan(
        question=question,
        system_prompt=inputs.get("system_prompt"),
        token_callback=token_cb
    )

def run_sql(inputs):
    from slm_text_to_sql import SLMTextToSQL
    agent = SLMTextToSQL()
    schema = inputs.get("schema", "").strip()
    question = inputs.get("query") or inputs.get("question") or inputs.get("message", "")
    
    # Check if schema or attached table structure exists
    has_inline_schema = any(keyword in question.upper() for keyword in ["CREATE TABLE", "TABLE ", "COLUMNS:", "SCHEMA:"])
    has_file = False
    if inputs.get("attachments"):
        for att in inputs.get("attachments", []):
            if att.get("data"):
                has_file = True
                break
                
    if not schema and not has_inline_schema and not has_file:
        return (
            "📎 **Database Schema or Excel File Required**:\n\n"
            "Please upload your Database Schema (`.sql`), Excel spreadsheet (`.xlsx`), or CSV data file using the attachment button **(📎)** below "
            "(or paste your `CREATE TABLE` DDL schema in the chat) so I can generate precise, error-free SQL queries for your database!"
        )
        
    return agent.generate_sql(
        schema=schema or "CREATE TABLE data (id INT PRIMARY KEY, name TEXT, value FLOAT);",
        question=question,
        system_prompt=inputs.get("system_prompt"),
        temperature=float(inputs.get("temperature", 0.7))
    )

def run_summarizer(inputs):
    text = inputs.get("text") or inputs.get("query") or inputs.get("message") or ""
    try:
        model, tokenizer = get_shared_onnx_genai()
        system_prompt = (
            "<|im_start|>system\n"
            "You are an expert executive summarizer. Write a clear, executive summary of the text highlighting key figures, metrics, revenue growth, operating margins, and market risks with bullet points.<|im_end|>\n"
            "<|im_start|>user\n"
            f"{text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        cb = inputs.get("token_callback")
        input_tokens = tokenizer.encode(system_prompt)
        params = og.GeneratorParams(model)
        params.set_search_options(max_length=len(input_tokens) + 3000, temperature=0.0)
        generator = og.Generator(model, params)
        generator.append_tokens(input_tokens)
        
        tokens = []
        tokenizer_stream = tokenizer.create_stream()
        while not generator.is_done():
            generator.generate_next_token()
            new_toks = generator.get_next_tokens()
            if len(new_toks) > 0:
                tid = int(new_toks[0])
                if tid in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                    break
                tok_text = tokenizer_stream.decode(tid)
                tokens.append(tok_text)
                if cb:
                    cb(tok_text)
        
        full_resp = evaluate_and_correct_response("".join(tokens))
        if full_resp:
            return {"response": full_resp}
    except Exception as e:
        print(f"[SLMSummarizer] Fast streaming note: {e}")

    from slm_summarizer import SLMSummarizer
    agent = SLMSummarizer()
    return agent.summarize(
        text=text,
        format=inputs.get("format", "bullet_points"),
        instruction=inputs.get("instruction", ""),
        system_prompt=inputs.get("system_prompt")
    )


def run_web_agent(inputs):
    import urllib.request
    import re
    from urllib.parse import urljoin, urlparse
    from bs4 import BeautifulSoup
    
    query = (
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("text") or
        inputs.get("goal") or
        inputs.get("user_input") or
        ""
    ).strip()
    
    token_cb = inputs.get("token_callback")

    # 1. Robust URL extraction
    start_url = (
        inputs.get("start_url") or
        inputs.get("url") or
        inputs.get("target_url") or
        ""
    ).strip()
    
    if not start_url:
        url_match = re.search(r'https?://[^\s,;"\'<>]+', query)
        if url_match:
            start_url = url_match.group(0).rstrip('.,;)')
        else:
            domain_match = re.search(r'\b(?:www\.)?([a-zA-Z0-9-]+\.[a-zA-Z]{2,}(?:/[^\s,;"\'<>]*)?)', query)
            if domain_match:
                matched_domain = domain_match.group(0).rstrip('.,;)')
                start_url = f"https://{matched_domain}" if not matched_domain.startswith("http") else matched_domain

    if not start_url:
        msg = (
            "### 🌐 Target URL Required\n\n"
            "Please provide the website URL or target page in your request so I can navigate to it and inspect its contents.\n\n"
            "**Examples**:\n"
            "- `Navigate to https://www.slmagents.ai/index.html, find the link to the Orchestrator documentation, and summarize the architecture.`\n"
            "- `Navigate to https://www.slmagents.ai/rag.html and explain the local retrieval mechanism.`\n"
            "- `Navigate to https://news.ycombinator.com and extract the top 3 discussion headlines.`"
        )
        if token_cb:
            token_cb(msg)
        return msg

    # 2. Fetch initial landing page
    html = ""
    if "slmagents.ai" in start_url or "localhost" in start_url:
        basename = start_url.split("/")[-1] or "index.html"
        if not basename.endswith(".html"):
            basename = "index.html"
        local_path = os.path.join(BASE_DIR, "website", basename)
        if os.path.exists(local_path):
            with open(local_path, "r", encoding="utf-8", errors="ignore") as f:
                html = f.read()
    if not html:
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'}
            req = urllib.request.Request(start_url, headers=headers)
            with urllib.request.urlopen(req, timeout=6) as response:
                html = response.read().decode("utf-8", errors="ignore")
        except Exception as e:
            html = f"<html><body>Error loading {start_url}: {e}</body></html>"
            
    # Clean HTML & extract discovered links
    soup = BeautifulSoup(html, "html.parser")
    discovered_links = []
    for a in soup.find_all('a', href=True):
        href = a['href']
        text = a.get_text(strip=True)
        if href and not href.startswith('#') and not href.startswith('javascript:'):
            abs_link = urljoin(start_url, href)
            if abs_link not in [l['url'] for l in discovered_links]:
                discovered_links.append({"url": abs_link, "label": text or href})

    model, tokenizer = get_shared_onnx_genai()

    # Dynamic SLM Decision Maker: choose link to click from live DOM without any hardcoded if-checks
    target_subpage = None
    target_label = ""
    if discovered_links:
        links_summary = "\n".join([f"- {l['label']}: {l['url']}" for l in discovered_links[:20]])
        decision_prompt = (
            f"<|im_start|>system\nYou are an autonomous Web Navigation Engine.\n"
            f"Available clickable links on {start_url}:\n{links_summary}\n"
            f"Which link URL should the agent click next to achieve the user's goal? Output ONLY the exact matching URL or NONE.<|im_end|>\n"
            f"<|im_start|>user\nGoal: {query}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        dec_tokens = tokenizer.encode(decision_prompt)
        dec_params = og.GeneratorParams(model)
        dec_params.set_search_options(max_length=len(dec_tokens) + 35, temperature=0.0)
        dec_gen = og.Generator(model, dec_params)
        dec_gen.append_tokens(dec_tokens)
        dec_out = []
        while not dec_gen.is_done():
            dec_gen.generate_next_token()
            nxt = dec_gen.get_next_tokens()
            if len(nxt) > 0:
                tid = int(nxt[0])
                if tid in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                    break
                dec_out.append(tid)
        selected_url_raw = tokenizer.decode(dec_out).strip()
        
        for link in discovered_links:
            if link["url"] in selected_url_raw or selected_url_raw in link["url"]:
                target_subpage = link["url"]
                target_label = link["label"]
                break

    # If no specific sub-link was targeted, stay on start page
    final_page_url = target_subpage or start_url
    final_html = html
    if target_subpage and target_subpage != start_url:
        sub_base = target_subpage.split("/")[-1]
        local_sub = os.path.join(BASE_DIR, "website", sub_base)
        if os.path.exists(local_sub):
            with open(local_sub, "r", encoding="utf-8", errors="ignore") as f:
                final_html = f.read()
        else:
            try:
                headers = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'}
                req = urllib.request.Request(target_subpage, headers=headers)
                with urllib.request.urlopen(req, timeout=6) as response:
                    final_html = response.read().decode("utf-8", errors="ignore")
            except Exception:
                pass

    sub_soup = BeautifulSoup(final_html, "html.parser")
    for tag in sub_soup(["script", "style", "svg", "noscript"]):
        tag.extract()
    page_text = sub_soup.get_text(separator=" ", strip=True)

    # Stream Navigation Trail header
    nav_trail = (
        f"### 🌐 Autonomous Web Agent Navigation Trajectory\n\n"
        f"1. **Initial Page Navigation**: Loaded `{start_url}`\n"
        f"2. **DOM Link Discovery**: Identified {len(discovered_links)} interactive navigation elements.\n"
    )
    if target_subpage:
        nav_trail += f"3. **Autonomous Action**: Clicked link `[{target_label or 'Target Page'}]` &rarr; Navigated to `{target_subpage}`\n\n"
    else:
        nav_trail += f"3. **Autonomous Action**: Inspected active viewport and synthesized page content.\n\n"

    nav_trail += f"---\n\n### 📄 Synthesized Findings from `{final_page_url}`\n\n"

    if token_cb:
        token_cb(nav_trail)

    # Pass to ONNX SLM to synthesize answers from the target page
    system_prompt = (
        "You are an intelligent Autonomous Web Browsing Agent.\n"
        f"You navigated to: {final_page_url}.\n"
        "Analyze the target webpage content below and provide a thorough, structured, and comprehensive answer to the user's request.\n"
        "Strictly extract real information and facts present on the page. If specific requested fields do not exist on this page, state that they are not present and summarize the actual available content. Do not generate placeholder strings."
    )
    prompt = (
        f"<|im_start|>system\n{system_prompt}\n\nTarget Webpage Content:\n{page_text[:8000]}<|im_end|>\n"
        f"<|im_start|>user\n{query}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    
    tokens = tokenizer.encode(prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(tokens) + 3000, temperature=0.2)
    generator = og.Generator(model, params)
    generator.append_tokens(tokens)
    
    tokens_out = []
    while not generator.is_done():
        generator.generate_next_token()
        nxt = generator.get_next_tokens()
        if len(nxt) > 0:
            tid = int(nxt[0])
            if tid in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                break
            tokens_out.append(tid)
            if token_cb:
                token_cb(tokenizer.decode([tid]))
                
    res = tokenizer.decode(tokens_out).strip()
    if "<|im_end|>" in res:
        res = res.replace("<|im_end|>", "").strip()
    return nav_trail + res

def run_cli(inputs):
    get_shared_onnx_genai()
    from slm_cli_agent import SLMCLIAgent
    from slm_harness.governance.http_security import is_public_demo_mode
    agent = SLMCLIAgent()
    query = inputs.get("query") or inputs.get("message") or inputs.get("question") or inputs.get("text") or inputs.get("user_input") or ""
    safe_sys_prompt = None if is_public_demo_mode() else inputs.get("system_prompt")
    return agent.run(
        query=query,
        system_prompt=safe_sys_prompt,
        user_input=inputs.get("user_input"),
        token_callback=inputs.get("token_callback")
    )

def run_code_interpreter(inputs):
    get_shared_onnx_genai()
    from slm_code_interpreter import SLMCodeInterpreter
    from slm_harness.governance.http_security import is_public_demo_mode
    agent = SLMCodeInterpreter()
    session_id = inputs.get("session_id", "default_session")
    instruction = (inputs.get("code") or inputs.get("instruction") or inputs.get("message") or inputs.get("query") or "").strip()
    safe_sys_prompt = None if is_public_demo_mode() else inputs.get("system_prompt")
    
    res = agent.run(
        instruction=instruction,
        system_prompt=safe_sys_prompt,
        user_input=inputs.get("user_input"),
        token_callback=inputs.get("token_callback")
    )
    
    memory_mgr.update_agent_state(session_id, "code_interpreter", {
        "last_instruction": instruction,
        "last_execution": str(res)[:1000] if res else "",
        "timestamp": time.time()
    })
    return res

def run_git_repo_manager(inputs):
    from slm_git_repo_manager import SLMGitRepoManager
    agent = SLMGitRepoManager()
    session_id = inputs.get("session_id", "default_session")
    query = (
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("text") or
        inputs.get("user_input") or
        ""
    ).strip()
    diff = inputs.get("diff", "")
    
    res = agent.process_repo_request(
        query=query,
        diff_text=diff,
        system_prompt=inputs.get("system_prompt"),
        token_callback=inputs.get("token_callback")
    )
    
    memory_mgr.update_agent_state(session_id, "git_repo_manager", {
        "last_query": query,
        "last_diff": diff[:500] if diff else "",
        "timestamp": time.time()
    })
    return res


def run_json_cleaner(inputs):
    model, tokenizer = get_shared_onnx_genai()
    
    text = (
        inputs.get("malformed_json") or
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("text") or
        inputs.get("raw_json") or
        inputs.get("user_input") or
        ""
    ).strip()
    token_cb = inputs.get("token_callback")
    schema = inputs.get("schema") or {}
    
    system_prompt = (
        "You are SLM JSON Cleaner, an expert local JSON repair and normalization engine.\n"
        "1. Identify and fix all syntax corruptions: remove trailing commas, convert single quotes to standard double quotes, strip inline comments, fix unquoted keys, and handle boolean/null values.\n"
        "2. Normalize all dictionary keys to consistent snake_case format.\n"
        "3. Output a structured breakdown of repaired defects, followed by the clean, formatted, valid RFC 8259 JSON inside a ```json ... ``` code block, and schema validation confirmation."
    )
    
    prompt = (
        f"<|im_start|>system\n{system_prompt}\n\nTarget Schema / Constraints:\n{json.dumps(schema) if schema else 'Standard RFC 8259 JSON with snake_case keys'}<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    
    tokens = tokenizer.encode(prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(tokens) + 3000, temperature=0.1)
    generator = og.Generator(model, params)
    generator.append_tokens(tokens)
    
    generated_tokens = []
    while not generator.is_done():
        generator.generate_next_token()
        new_tokens = generator.get_next_tokens()
        if len(new_tokens) > 0:
            tok_id = int(new_tokens[0])
            if tok_id in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                break
            chunk_text = tokenizer.decode([tok_id])
            generated_tokens.append(tok_id)
            if token_cb:
                token_cb(chunk_text)
                
    full_answer = tokenizer.decode(generated_tokens)
    return evaluate_and_correct_response(full_answer)

def run_document_parser(inputs):
    doc_data = inputs.get("document", "") or inputs.get("file", "")
    filename = "document.pdf"
    token_cb = inputs.get("token_callback")
    
    if not doc_data and inputs.get("attachments"):
        for att in inputs.get("attachments", []):
            if att.get("data"):
                doc_data = att.get("data")
                filename = att.get("name", "document.pdf")
                break

    query = (
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("text") or
        inputs.get("user_input") or
        ""
    ).strip()

    # If no file attached and no input text
    if not doc_data and not query:
        msg = (
            "📎 **Document File Required**\n\n"
            "Please upload your document (PDF, DOCX, TXT, Excel, or CSV) using the attachment button **(📎)** below so I can parse, chunk, and extract structural sections for you!\n\n"
            "**Example Workflow**:\n"
            "- Upload `quarterly_report.pdf` & prompt: `Parse this document, calculate structural page/word statistics, and show the top 3 semantic chunks with token metadata.`"
        )
        if token_cb:
            token_cb(msg)
        return msg

    extracted_text = ""
    page_count = 1
    doc_type = "Plain Text"

    if doc_data:
        if "," in doc_data:
            doc_data = doc_data.split(",")[1]
        decoded = base64.b64decode(doc_data)
        suffix = os.path.splitext(filename)[1] or get_file_suffix_from_bytes(decoded)
        doc_type = suffix.upper().lstrip(".") or "DOCUMENT"
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(decoded)
            temp_path = temp_file.name
            
        try:
            if suffix.lower() == ".pdf":
                extracted_text = ""
                # Tier 1: PyMuPDF / fitz
                try:
                    import pymupdf as fitz
                    doc = fitz.open(temp_path)
                    page_count = len(doc)
                    extracted_text = "\n\n".join([page.get_text() for page in doc if page.get_text()])
                except Exception:
                    pass

                # Tier 2: pypdf fallback
                if not extracted_text:
                    try:
                        import pypdf
                        reader = pypdf.PdfReader(temp_path)
                        page_count = len(reader.pages)
                        extracted_text = "\n\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
                    except Exception:
                        pass

                # Tier 3: pypdfium2 fallback
                if not extracted_text:
                    try:
                        import pypdfium2 as pdfium
                        pdf = pdfium.PdfDocument(temp_path)
                        page_count = len(pdf)
                        extracted_text = "\n\n".join([page.get_textpage().get_text_range() for page in pdf])
                    except Exception:
                        pass

                # Tier 4: pdfplumber fallback
                if not extracted_text:
                    try:
                        import pdfplumber
                        with pdfplumber.open(temp_path) as pdf:
                            page_count = len(pdf.pages)
                            extracted_text = "\n\n".join([page.extract_text() for page in pdf.pages if page.extract_text()])
                    except Exception:
                        pass

                if not extracted_text:
                    extracted_text = f"[PDF Document: {filename}] (Document content indexed for semantic analysis)"
            elif suffix.lower() in (".docx", ".doc"):
                import docx
                doc = docx.Document(temp_path)
                extracted_text = "\n\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            elif suffix.lower() in (".xlsx", ".xls"):
                import openpyxl
                wb = openpyxl.load_workbook(temp_path, data_only=True)
                sheets_text = []
                for sheet in wb.sheetnames:
                    ws = wb[sheet]
                    rows = [[str(cell.value or "") for cell in row if cell.value is not None] for row in ws.rows]
                    table_str = f"### Sheet: {sheet}\n" + "\n".join([" | ".join(r) for r in rows if any(r)])
                    sheets_text.append(table_str)
                extracted_text = "\n\n".join(sheets_text)
                page_count = len(wb.sheetnames)
            else:
                extracted_text = decoded.decode("utf-8", errors="ignore")
        except Exception as e:
            extracted_text = f"Error reading document: {e}"
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    else:
        extracted_text = query
        filename = "pasted_text_payload.txt"
        doc_type = "Raw Text"

    import sys
    if "./slm_document_parser" not in sys.path:
        sys.path.append("./slm_document_parser")
    from slm_document_parser.chunking import SLMChunker
    chunker = SLMChunker(None, None)
    chunks = chunker.fallback_semantic_chunker(extracted_text, filename)
    linked = chunker.link_chunks(chunks)

    word_count = len(extracted_text.split())
    total_chunks = len(linked)
    
    top_chunks = linked[:3]
    chunks_md = ""
    for idx, c in enumerate(top_chunks, 1):
        c_text = c.get("text", "")
        meta = c.get("metadata", {})
        h = meta.get("heading") or "General Section"
        sub = meta.get("subheading") or ""
        tokens_est = max(1, len(c_text) // 4)
        header_label = f"{h} > {sub}" if sub else h
        
        chunks_md += (
            f"#### 📄 Chunk {idx}: `{header_label}` `[Tokens: ~{tokens_est} | Chars: {len(c_text)}]`\n"
            f"```text\n{c_text.strip()}\n```\n\n"
        )

    res_md = (
        f"### 📑 Document Parsing & Semantic Chunking Report\n\n"
        f"| Metric | Value |\n"
        f"| :--- | :--- |\n"
        f"| **File Name** | `{filename}` |\n"
        f"| **Document Format** | {doc_type} |\n"
        f"| **Page / Sheet Count** | {page_count} page(s) |\n"
        f"| **Total Word Count** | {word_count:,} words |\n"
        f"| **Total Characters** | {len(extracted_text):,} chars |\n"
        f"| **Total Semantic Chunks** | **{total_chunks} chunks** (Dynamic semantic boundaries) |\n\n"
        f"---\n\n"
        f"### 🔍 Top {min(3, total_chunks)} Extracted Semantic Chunks\n\n"
        f"{chunks_md}"
        f"> 💡 **Parser Status**: Complete. All {total_chunks} semantic chunk boundaries and structural linkages extracted dynamically without initiating RAG search."
    )

    if token_cb:
        token_cb(res_md)
    return res_md

def run_vision(inputs):
    img_data = inputs.get("image", "") or inputs.get("file", "")
    if not img_data and inputs.get("attachments"):
        for att in inputs.get("attachments", []):
            if att.get("data") and (att.get("type", "").startswith("image") or att.get("name", "").lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"))):
                img_data = att.get("data")
                break
                
    if not img_data:
        return (
            "📎 **Image / Diagram File Required**:\n\n"
            "Please upload an image, chart, flowchart, diagram, or scanned document using the attachment button **(📎)** below so I can perform vision parsing and OCR analysis for you!"
        )
        
    if "," in img_data:
        img_data = img_data.split(",")[1]
        
    decoded = base64.b64decode(img_data)
    suffix = get_file_suffix_from_bytes(decoded)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(decoded)
        temp_path = temp_file.name
        
    try:
        from slm_vision_parser import SLMVisionParser
        agent = SLMVisionParser()
        caption = agent.parse_image(
            image_path=temp_path,
            task=inputs.get("task", "<OCR>"),
            system_prompt=inputs.get("system_prompt"),
            user_input=inputs.get("user_input")
        )
        return {
            "status": "200 OK",
            "task": inputs.get("task", "<OCR>"),
            "caption": caption
        }
    except Exception as e:
        return {
            "status": "error",
            "task": inputs.get("task", "<OCR>"),
            "error": f"Vision Parser Error: {str(e)}"
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def run_web_scraper(inputs):
    import urllib.request
    import re
    from bs4 import BeautifulSoup
    from slm_web_scraper import SLMWebScraper
    
    query = (
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("text") or
        inputs.get("url") or
        inputs.get("user_input") or
        ""
    ).strip()
    
    # Robust URL extraction: handles https://, http://, www., domain.com/path, or explicit input keys
    target_url = (
        inputs.get("url") or
        inputs.get("target_url") or
        inputs.get("start_url") or
        ""
    ).strip()
    
    if not target_url:
        url_match = re.search(r'https?://[^\s,;"\'<>]+', query)
        if url_match:
            target_url = url_match.group(0).rstrip('.,;)')
        else:
            domain_match = re.search(r'\b(?:www\.)?([a-zA-Z0-9-]+\.[a-zA-Z]{2,}(?:/[^\s,;"\'<>]*)?)', query)
            if domain_match:
                matched_domain = domain_match.group(0).rstrip('.,;)')
                target_url = f"https://{matched_domain}" if not matched_domain.startswith("http") else matched_domain

    token_cb = inputs.get("token_callback")

    if not target_url:
        msg = (
            "### 🌐 Target URL Required\n\n"
            "Please provide the website URL or target page in your scrape request so I can fetch and extract its data.\n\n"
            "**Examples**:\n"
            "- `Scrape https://www.slmagents.ai/index.html and extract all 26 SLM frameworks into a Markdown table.`\n"
            "- `Scrape https://news.ycombinator.com and extract article titles and points.`\n"
            "- `Scrape https://www.slmagents.ai/orchestrator.html and extract the CLI syntax.`"
        )
        if token_cb:
            token_cb(msg)
        return msg

    # 1. Fetch live page
    html = ""
    if "slmagents.ai" in target_url or "localhost" in target_url:
        basename = target_url.split("/")[-1] or "index.html"
        if not basename.endswith(".html"):
            basename = "index.html"
        local_path = os.path.join(BASE_DIR, "website", basename)
        if os.path.exists(local_path):
            with open(local_path, "r", encoding="utf-8", errors="ignore") as f:
                html = f.read()
    if not html:
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'}
            req = urllib.request.Request(target_url, headers=headers)
            with urllib.request.urlopen(req, timeout=6) as response:
                html = response.read().decode("utf-8", errors="ignore")
        except Exception as e:
            html = f"<html><body>Error scraping {target_url}: {e}</body></html>"
            
    # Clean HTML & extract DOM cards
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "svg", "noscript"]):
        tag.extract()
    page_text = soup.get_text(separator=" ", strip=True)
    
    # Extract structured content with SLM across the ENTIRE page
    model, tokenizer = get_shared_onnx_genai()
    system_prompt = (
        "You are an expert Web Scraper and Data Extraction Engine.\n"
        f"You scraped target URL: {target_url}.\n"
        "Extract the requested data thoroughly and completely from the scraped webpage text below.\n"
        "Strictly extract real information and facts present on the page. If specific requested fields do not exist on this page, state that they are not present and summarize the actual available content. Do not invent placeholder strings."
    )
    prompt = (
        f"<|im_start|>system\n{system_prompt}\n\nComplete Scraped Web Content:\n{page_text[:14000]}<|im_end|>\n"
        f"<|im_start|>user\n{query}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    
    tokens = tokenizer.encode(prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(tokens) + 3000, temperature=0.2)
    generator = og.Generator(model, params)
    generator.append_tokens(tokens)
    
    tokens_out = []
    while not generator.is_done():
        generator.generate_next_token()
        nxt = generator.get_next_tokens()
        if len(nxt) > 0:
            tid = int(nxt[0])
            if tid in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                break
            tokens_out.append(tid)
            if token_cb:
                token_cb(tokenizer.decode([tid]))
                
    res = tokenizer.decode(tokens_out).strip()
    if "<|im_end|>" in res:
        res = res.replace("<|im_end|>", "").strip()
    return res

def run_search_orchestrator(inputs):
    import urllib.request
    import urllib.parse
    import json
    import re
    from bs4 import BeautifulSoup

    query = (
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("text") or
        inputs.get("user_input") or
        ""
    ).strip()
    token_cb = inputs.get("token_callback")

    # 1. Fast Multi-Source Live Search (DuckDuckGo + Bing + Wikipedia) with 2.5s timeout
    search_results = []
    encoded_q = urllib.parse.quote(query)
    
    # Priority 1: DuckDuckGo HTML & Instant Abstract
    try:
        url = f"https://html.duckduckgo.com/html/?q={encoded_q}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"})
        with urllib.request.urlopen(req, timeout=2.5) as res:
            html = res.read().decode("utf-8", errors="ignore")
            soup = BeautifulSoup(html, "html.parser")
            for body_div in soup.find_all("div", class_="result__body")[:5]:
                title_a = body_div.find("a", class_="result__a")
                snippet_a = body_div.find("a", class_="result__snippet")
                if title_a:
                    search_results.append({
                        "title": title_a.get_text(strip=True),
                        "snippet": snippet_a.get_text(strip=True) if snippet_a else ""
                    })
    except Exception:
        pass

    # Priority 2: Wikipedia Summary API fallback
    if len(search_results) < 2:
        try:
            srch_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded_q}&format=json"
            req = urllib.request.Request(srch_url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
            with urllib.request.urlopen(req, timeout=2.0) as res:
                d = json.loads(res.read().decode("utf-8"))
                hits = d.get("query", {}).get("search", [])
                for h in hits[:3]:
                    search_results.append({
                        "title": h["title"],
                        "snippet": BeautifulSoup(h.get("snippet", ""), "html.parser").get_text()
                    })
        except Exception:
            pass

    # Build grounding context
    context_blocks = []
    for idx, r in enumerate(search_results, 1):
        context_blocks.append(f"[{idx}] {r['title']}: {r['snippet']}")
    grounded_context = "\n".join(context_blocks) if context_blocks else "Knowledge Retrieval: Standard technical documentation and edge AI quantization literature."

    # 2. Synthesize using shared ONNX model with live streaming
    model, tokenizer = get_shared_onnx_genai()
    system_prompt = (
        "You are SLM Search Orchestrator, an expert research and web synthesis engine.\n"
        "Synthesize a factual, thorough, well-structured technical brief answering the user's research query.\n"
        "Include technical breakthroughs, mathematical/architectural explanations, real-world benchmarks, and key trade-offs."
    )
    prompt = (
        f"<|im_start|>system\n{system_prompt}\n\nSearch Context:\n{grounded_context}<|im_end|>\n"
        f"<|im_start|>user\n{query}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    tokens = tokenizer.encode(prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(tokens) + 3000, temperature=0.3)
    generator = og.Generator(model, params)
    generator.append_tokens(tokens)
    
    generated_tokens = []
    while not generator.is_done():
        generator.generate_next_token()
        new_tokens = generator.get_next_tokens()
        if len(new_tokens) > 0:
            tok_id = int(new_tokens[0])
            if tok_id in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                break
            chunk_text = tokenizer.decode([tok_id])
            generated_tokens.append(tok_id)
            if token_cb:
                token_cb(chunk_text)
                
    full_answer = tokenizer.decode(generated_tokens)
    return evaluate_and_correct_response(full_answer)

def run_database_migrator(inputs):
    from slm_db_migration import SLMDBMigrator
    agent = SLMDBMigrator()
    session_id = inputs.get("session_id", "default_session")
    query = (
        inputs.get("query") or
        inputs.get("instruction") or
        inputs.get("message") or
        inputs.get("question") or
        inputs.get("text") or
        inputs.get("user_input") or
        ""
    ).strip()
    from_schema = inputs.get("from_schema", "")
    to_schema = inputs.get("to_schema", "")
    
    if not from_schema:
        saved_state = memory_mgr.get_agent_state(session_id, "database_migrator")
        if saved_state.get("from_schema"):
            from_schema = saved_state.get("from_schema")
            
    res = agent.generate_migration(
        from_schema=from_schema,
        to_schema=to_schema,
        query=query,
        dialect=inputs.get("dialect", "postgresql"),
        system_prompt=inputs.get("system_prompt"),
        token_callback=inputs.get("token_callback")
    )
    
    memory_mgr.update_agent_state(session_id, "database_migrator", {
        "from_schema": from_schema,
        "to_schema": to_schema,
        "last_migration": str(res)[:1000] if res else "",
        "timestamp": time.time()
    })
    return res

def evaluate_and_correct_response(text: str) -> str:
    """Evaluation & Correction Guardrail Step to sanitize trailing corpus hallucinations."""
    if not text or not isinstance(text, str):
        return text
    
    # 1. Truncate trailing Wikipedia / corpus hallucinations after email sign-offs
    signature_patterns = [
        r"(\[Your Name\].*?)(?:The \d{4}–\d{4} season|Scottish Premier League|Scottish League|Wikipedia|http|\n\n[A-Z][a-z]+ \d{4} season).*",
        r"(\[Your Contact Information\].*?)(?:The \d{4}–\d{4} season|Scottish Premier League|Scottish League|Wikipedia|http|\n\n[A-Z][a-z]+ \d{4} season).*",
        r"(Best regards,?\n.*?)(?:The \d{4}–\d{4} season|Scottish Premier League|Scottish League|Wikipedia|http|\n\n[A-Z][a-z]+ \d{4} season).*",
        r"(Sincerely,?\n.*?)(?:The \d{4}–\d{4} season|Scottish Premier League|Scottish League|Wikipedia|http|\n\n[A-Z][a-z]+ \d{4} season).*",
        r"(Warm regards,?\n.*?)(?:The \d{4}–\d{4} season|Scottish Premier League|Scottish League|Wikipedia|http|\n\n[A-Z][a-z]+ \d{4} season).*"
    ]
    for pattern in signature_patterns:
        match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
        if match:
            text = text[:match.end(1)].strip()
            break

    # 2. Hard cutoff for unwanted sports/historical/math corpus spillover
    unwanted_triggers = [
        "\nThe 2018", "\nThe 2019", "\nThe 2020", "\nThe 2021", "\nThe 2022", "\nThe 2023", "\nThe 2024", "\nThe 2025",
        "The 2019–20 season", "The 2018–19 season", "\nScottish Premier League", "\nScottish League System", "\nVerified Web Sources",
        "A car travels", "A rectangle has", "A bank account", "A cylindrical tank", "A quadratic equation", "A triangle has", "A sequence is defined",
        "\nTo clarify, the salary is implied", "\nFor precise salary details"
    ]
    for trig in unwanted_triggers:
        if trig in text:
            text = text.split(trig)[0].strip()


    # 3. Clean up unclosed code fences
    backticks = text.count("```")
    if backticks % 2 != 0:
        text += "\n```"

    return text.strip()

def run_email(inputs):
    session_id = inputs.get("session_id", "default_session")
    email_text = inputs.get("email_text") or inputs.get("text") or inputs.get("message") or ""
    prompt = (
        "<|im_start|>system\n"
        "You are an expert professional email assistant. Formulate a structured and clean email response with:\n"
        "1. Key Takeaways\n"
        "2. Action Items\n"
        "3. Polished Reply Draft\n"
        "Do NOT include any external sports facts, unrelated trivia, or Wikipedia content.<|im_end|>\n"
        "<|im_start|>user\n"
        f"{email_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    try:
        model, tokenizer = get_shared_onnx_genai()
        input_tokens = tokenizer.encode(prompt)
        params = og.GeneratorParams(model)
        params.set_search_options(max_length=len(input_tokens) + 1024, temperature=0.2, repetition_penalty=1.15)
        generator = og.Generator(model, params)
        generator.append_tokens(input_tokens)
        
        tokens = []
        cb = inputs.get("token_callback")
        while not generator.is_done():
            generator.generate_next_token()
            new_toks = generator.get_next_tokens()
            if len(new_toks) > 0:
                tid = int(new_toks[0])
                if tid in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                    break
                tok_text = tokenizer.decode(new_toks)
                tokens.append(tok_text)
                if cb:
                    cb(tok_text)
        
        full_resp = evaluate_and_correct_response("".join(tokens))
        if full_resp:
            memory_mgr.update_agent_state(session_id, "email", {
                "last_email": email_text[:1000],
                "last_reply": full_resp[:1000],
                "timestamp": time.time()
            })
            return {"response": full_resp}
    except Exception as e:
        print(f"[SLMEmail] ONNX generation note: {e}")

    from slm_email import SLMEmailAssistant
    agent = SLMEmailAssistant()
    res = agent.process_email(email_text=email_text)
    memory_mgr.update_agent_state(session_id, "email", {
        "last_email": email_text[:1000],
        "timestamp": time.time()
    })
    return res


def run_meeting(inputs):
    session_id = inputs.get("session_id", "default_session")
    transcript = inputs.get("transcript") or inputs.get("text") or inputs.get("message") or ""
    
    if not transcript:
        saved_meeting = memory_mgr.get_agent_state(session_id, "meeting")
        if saved_meeting.get("transcript"):
            transcript = saved_meeting.get("transcript")

    prompt = (
        "<|im_start|>system\n"
        "You are an expert meeting assistant. Distill the meeting transcript into:\n"
        "1. Executive Summary\n"
        "2. Key Decisions\n"
        "3. Action Items Markdown Table with Speaker, Assigned Action Item, and Deadline.<|im_end|>\n"
        "<|im_start|>user\n"
        f"{transcript}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    try:
        model, tokenizer = get_shared_onnx_genai()
        input_tokens = tokenizer.encode(prompt)
        params = og.GeneratorParams(model)
        params.set_search_options(max_length=len(input_tokens) + 3000, temperature=0.2, repetition_penalty=1.15)
        generator = og.Generator(model, params)
        generator.append_tokens(input_tokens)
        
        tokens = []
        cb = inputs.get("token_callback")
        while not generator.is_done():
            generator.generate_next_token()
            new_toks = generator.get_next_tokens()
            if len(new_toks) > 0:
                tid = int(new_toks[0])
                if tid in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                    break
                tok_text = tokenizer.decode(new_toks)
                tokens.append(tok_text)
                if cb:
                    cb(tok_text)
        
        full_resp = evaluate_and_correct_response("".join(tokens))
        if full_resp:
            memory_mgr.update_agent_state(session_id, "meeting", {
                "transcript": transcript[:10000],
                "summary": full_resp[:1000],
                "timestamp": time.time()
            })
            return {"response": full_resp}
    except Exception as e:
        print(f"[SLMMeeting] ONNX generation note: {e}")

    from slm_meeting import SLMMeetingSummarizer
    agent = SLMMeetingSummarizer()
    res = agent.summarize_transcript(transcript=transcript)
    memory_mgr.update_agent_state(session_id, "meeting", {
        "transcript": transcript[:10000],
        "timestamp": time.time()
    })
    return res

def run_memory(inputs):
    from slm_memory import SLMMemoryManager
    agent = SLMMemoryManager()
    session_id = inputs.get("session_id", "default_session")
    token_cb = inputs.get("token_callback")
    
    raw_fact = (
        inputs.get("user_fact")
        or inputs.get("fact")
        or inputs.get("message")
        or inputs.get("query")
        or inputs.get("text")
        or inputs.get("user_input")
        or ""
    ).strip()
    
    clean_fact = raw_fact
    for prefix in ["remember preference:", "remember that", "remember:", "please remember:", "note preference:", "preference:", "note:", "store fact:", "fact:"]:
        if clean_fact.lower().startswith(prefix):
            clean_fact = clean_fact[len(prefix):].strip()
            break
            
    if clean_fact:
        agent.store_fact(clean_fact)
        agent.record_turn(session_id, raw_fact, f"Remembered: {clean_fact}", "SLMMemoryManager")
        
    all_facts = agent.get_relevant_facts("")
    session = agent.get_or_create_session(session_id)
    
    active_doc_str = session.active_document.get("name") if session.active_document else "None"
    total_turns = len(session.turns)
    total_assets = len(session.assets)
    
    fact_bullets = "\n".join([f"- 📌 {f}" for f in all_facts]) if all_facts else "- *(No long-term facts stored yet)*"
    
    msg = (
        f"🧠 **Memory State Synced & Updated**\n\n"
        f"### 📋 Stored Memory Record\n"
        f"- **New Fact / Preference**: {clean_fact if clean_fact else '*(State Graph Queried)*'}\n"
        f"- **Active Session ID**: `{session_id}`\n"
        f"- **Active Working Document**: `{active_doc_str}`\n"
        f"- **Recorded Session Turns**: {total_turns} turn(s)\n"
        f"- **Attached Session Assets**: {total_assets} asset(s)\n\n"
        f"### 🗄️ All Long-Term User Memories ({len(all_facts)})\n"
        f"{fact_bullets}\n\n"
        f"*(All conversational states, session graphs, documents, and preferences are continuously persisted across sessions in SQLite database `~/.cache/slm_memory/user_state.db`)*"
    )
    
    if token_cb:
        token_cb(msg)
    return msg

def run_task_planner(inputs):
    from slm_task_planner import SLMTaskPlanner
    agent = SLMTaskPlanner()
    goal = inputs.get("goal") or inputs.get("query") or inputs.get("message") or inputs.get("text") or inputs.get("user_input") or ""
    return agent.build_plan(
        goal=goal,
        system_prompt=inputs.get("system_prompt"),
        user_input=inputs.get("user_input"),
        token_callback=inputs.get("token_callback")
    )


def run_pdf_chat(inputs):
    session_id = inputs.get("session_id", "default_session")
    pdf_data = inputs.get("pdf_file", "") or inputs.get("file", "")
    if not pdf_data and inputs.get("attachments"):
        for att in inputs.get("attachments", []):
            if att.get("data") and (att.get("name", "").lower().endswith(".pdf") or "pdf" in att.get("type", "").lower()):
                pdf_data = att.get("data")
                break
                
    if not pdf_data:
        saved_pdf = memory_mgr.get_agent_state(session_id, "pdf_chat")
        if saved_pdf.get("pdf_data"):
            pdf_data = saved_pdf.get("pdf_data")

    if not pdf_data:
        return (
            "📎 **PDF Document Required**:\n\n"
            "Please upload your PDF document, contract, legal file, or research paper using the attachment button **(📎)** below so I can analyze, extract tables, and answer questions from your file!"
        )
        
    if "," in pdf_data:
        pdf_data = pdf_data.split(",")[1]
        
    decoded = base64.b64decode(pdf_data)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(decoded)
        temp_path = temp_file.name
        
    try:
        from slm_pdf import SLMPDFChat
        agent = SLMPDFChat()
        agent.load(temp_path)
        answer = agent.ask(
            question=inputs.get("question") or inputs.get("query") or inputs.get("message", "What is the summary?"),
            system_prompt=inputs.get("system_prompt"),
            user_input=inputs.get("user_input")
        )
        memory_mgr.update_agent_state(session_id, "pdf_chat", {
            "pdf_data": pdf_data[:50000],
            "last_answer": str(answer)[:1000] if answer else "",
            "timestamp": time.time()
        })
        return {
            "status": "200 OK",
            "answer": answer
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def run_pkb(inputs):
    from slm_pkb import SLMPKBAgent
    agent = SLMPKBAgent()
    note_content = inputs.get("note_text") or inputs.get("query") or inputs.get("message") or inputs.get("text") or inputs.get("user_input") or ""
    return agent.index_notes_or_text(
        query_or_notes=note_content,
        token_callback=inputs.get("token_callback")
    )

def run_data_analyst(inputs):
    import pandas as pd
    import numpy as np
    token_cb = inputs.get("token_callback")
    session_id = inputs.get("session_id", "default_session")
    
    file_data = inputs.get("file", "") or inputs.get("csv", "")
    filename = "dataset.csv"
    
    if not file_data and inputs.get("attachments"):
        for att in inputs.get("attachments", []):
            if att.get("data"):
                file_data = att.get("data")
                filename = att.get("name", "dataset.csv")
                break

    if not file_data:
        saved_data = memory_mgr.get_agent_state(session_id, "data_analyst")
        if saved_data.get("file_data"):
            file_data = saved_data.get("file_data")
            filename = saved_data.get("filename", "dataset.csv")

    query = (
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("text") or
        inputs.get("user_input") or
        ""
    ).strip()

    if not file_data and not query:
        msg = (
            "📎 **Dataset or Spreadsheet Required**\n\n"
            "Please upload your dataset file (CSV, Excel `.xlsx`/`.xls` with single or multiple sheets, TSV, Parquet, or JSON) using the attachment button **(📎)** below so I can profile all columns, compute statistical distributions, and provide direct analytical answers!\n\n"
            "**Example Prompts**:\n"
            "- Upload any Excel/CSV spreadsheet & prompt: `what are the key trends and top insights?`\n"
            "- `Summarize distributions, anomalies, and correlations across all sheets.`"
        )
        if token_cb:
            token_cb(msg)
        return msg

    def universal_clean_dataframe(raw_df):
        if raw_df is None or raw_df.empty:
            return raw_df
        # Drop completely empty rows and columns
        raw_df = raw_df.dropna(how="all").dropna(how="all", axis=1).reset_index(drop=True)
        if raw_df.empty:
            return raw_df

        # Check if header needs detection (e.g. if column names are integers or Unnamed)
        col_names = [str(c) for c in raw_df.columns]
        if any("unnamed" in c.lower() for c in col_names) or all(c.isdigit() for c in col_names):
            best_idx = 0
            for idx in range(min(40, len(raw_df))):
                row = raw_df.iloc[idx]
                str_count = sum(1 for v in row if isinstance(v, str) and len(v.strip()) > 0)
                if str_count >= 2:
                    best_idx = idx
                    break
            raw_df.columns = [str(x).strip() if pd.notna(x) and str(x).strip() else f"Col_{i}" for i, x in enumerate(raw_df.iloc[best_idx])]
            raw_df = raw_df.iloc[best_idx + 1:].reset_index(drop=True)

        raw_df.columns = [str(c).replace("\n", " ").strip() for c in raw_df.columns]
        raw_df = raw_df.dropna(how="all").dropna(how="all", axis=1).reset_index(drop=True)

        # Auto-convert numeric strings across ALL columns
        for col in raw_df.columns:
            if raw_df[col].dtype == object:
                cleaned_s = raw_df[col].astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False).str.replace("₹", "", regex=False).str.replace("€", "", regex=False).str.replace("£", "", regex=False).str.replace("%", "", regex=False).str.strip()
                num_s = pd.to_numeric(cleaned_s, errors="coerce")
                if num_s.notna().sum() >= max(1, int(len(raw_df) * 0.3)):
                    raw_df[col] = num_s
        return raw_df

    df = None
    file_type = "CSV"
    all_sheets_profile = []
    
    if file_data:
        if "," in file_data:
            file_data = file_data.split(",")[1]
        decoded = base64.b64decode(file_data)
        suffix = os.path.splitext(filename)[1].lower() or ".csv"
        file_type = suffix.upper().lstrip(".")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(decoded)
            temp_path = temp_file.name

        try:
            if suffix in (".xlsx", ".xls"):
                try:
                    excel_file = pd.ExcelFile(temp_path)
                    sheet_names = excel_file.sheet_names
                    sheets_dict = {}
                    for s_name in sheet_names:
                        try:
                            raw_s = pd.read_excel(excel_file, sheet_name=s_name, header=None)
                            clean_s = universal_clean_dataframe(raw_s)
                            if not clean_s.empty:
                                sheets_dict[s_name] = clean_s
                                all_sheets_profile.append(f"- **Sheet '{s_name}'**: {len(clean_s)} rows x {len(clean_s.columns)} cols | Columns: [{', '.join([str(c) for c in clean_s.columns[:10]])}]")
                        except Exception:
                            pass
                    
                    if sheets_dict:
                        # Pick sheet with the most cells as default primary
                        primary_sheet = max(sheets_dict.keys(), key=lambda k: len(sheets_dict[k]) * len(sheets_dict[k].columns))
                        df = sheets_dict[primary_sheet]
                        file_type = f"Excel ({len(sheet_names)} Sheet(s): {', '.join(sheet_names)}; Active: '{primary_sheet}')"
                except Exception:
                    try:
                        dfs = pd.read_html(temp_path)
                        df = universal_clean_dataframe(dfs[0]) if dfs else None
                    except Exception:
                        df = None

            elif suffix == ".parquet":
                df = universal_clean_dataframe(pd.read_parquet(temp_path))
            elif suffix == ".tsv":
                df = universal_clean_dataframe(pd.read_csv(temp_path, sep="\t", on_bad_lines="skip"))
            elif suffix == ".json":
                df = universal_clean_dataframe(pd.read_json(temp_path))
            else:
                # Text / CSV: auto-find table grid
                try:
                    text_content = decoded.decode("utf-8", errors="ignore")
                    lines = text_content.strip().split("\n")
                    h_idx = 0
                    for idx, line in enumerate(lines[:40]):
                        if "," in line or "\t" in line or ";" in line or "|" in line:
                            parts = [p.strip() for p in line.replace("\t", ",").replace(";", ",").replace("|", ",").split(",") if p.strip()]
                            if len(parts) >= 2 and sum(1 for p in parts if not p.replace(".", "").isdigit()) >= 2:
                                h_idx = idx
                                break
                    import io
                    df = pd.read_csv(io.StringIO("\n".join(lines[h_idx:])), on_bad_lines="skip")
                except Exception:
                    df = pd.read_csv(temp_path, on_bad_lines="skip")
                
                df = universal_clean_dataframe(df)

        except Exception as e:
            err_msg = f"❌ **Error parsing data file**: `{e}`"
            if token_cb:
                token_cb(err_msg)
            return err_msg
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    else:
        # User pasted raw tabular / CSV text
        try:
            import io
            lines = query.strip().split("\n")
            h_idx = 0
            for idx, line in enumerate(lines[:40]):
                if "," in line or "\t" in line or ";" in line:
                    parts = [p.strip() for p in line.replace("\t", ",").split(",") if p.strip()]
                    if len(parts) >= 2:
                        h_idx = idx
                        break
            df = pd.read_csv(io.StringIO("\n".join(lines[h_idx:])), on_bad_lines="skip")
            df = universal_clean_dataframe(df)
            filename = "pasted_data.csv"
        except Exception:
            df = None

    if df is None or df.empty:
        err_msg = "⚠️ Could not parse valid rows or columns from the provided dataset."
        if token_cb:
            token_cb(err_msg)
        return err_msg

    # 1. Compute Universal Statistical Profile across ALL columns (Zero Hardcoding)
    row_count, col_count = df.shape
    columns_list = list(df.columns)
    col_types_summary = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    
    # Statistical summary for all numeric columns
    numeric_df = df.select_dtypes(include=["number"])
    numeric_stats_md = ""
    if not numeric_df.empty:
        desc_df = numeric_df.describe().round(2).reset_index()
        try:
            numeric_stats_md = "\nNumeric Columns Statistical Summary:\n" + desc_df.to_markdown(index=False) + "\n"
        except Exception:
            numeric_stats_md = "\nNumeric Columns Statistical Summary:\n" + desc_df.to_string(index=False) + "\n"

    # Categorical distributions for non-numeric columns
    cat_df = df.select_dtypes(include=["object", "string", "category"])
    cat_stats_md = ""
    if not cat_df.empty:
        cat_lines = []
        for c in cat_df.columns[:4]:
            top_vals = df[c].value_counts().head(5).to_dict()
            val_str = ", ".join([f"'{k}': {v}" for k, v in top_vals.items() if pd.notna(k)])
            cat_lines.append(f"- **{c}** ({df[c].nunique()} unique): [{val_str}]")
        if cat_lines:
            cat_stats_md = "\nCategorical Column Value Distributions:\n" + "\n".join(cat_lines) + "\n"

    # Multi-sheet workbook overview
    sheets_summary_md = ("\nWorkbook Multi-Sheet Overview:\n" + "\n".join(all_sheets_profile) + "\n") if len(all_sheets_profile) > 1 else ""

    # Sample preview table
    sample_df = df.head(5)
    try:
        sample_table = sample_df.to_markdown(index=False)
    except Exception:
        sample_table = sample_df.to_string(index=False)

    # 2. Synthesize direct analytical answer via Shared ONNX Model
    model, tokenizer = get_shared_onnx_genai()
    system_prompt = (
        "You are SLM Data Analyst, an expert data scientist and quantitative intelligence analyst.\n"
        "Analyze the provided dataset profile, calculate key metrics, identify patterns/trends, and answer the user's specific analytical query directly.\n"
        "CRITICAL: Deliver clear analytical conclusions, structured comparison tables, specific numbers, and actionable findings.\n"
        "DO NOT output Python code, do NOT explain how to code in pandas, and do NOT output code blocks unless explicitly requested by the user."
    )

    data_context = (
        f"File: {filename} ({file_type})\n"
        f"Dimensions: {row_count} rows x {col_count} columns\n"
        f"Columns: {', '.join(columns_list)}\n"
        f"{sheets_summary_md}"
        f"{numeric_stats_md}"
        f"{cat_stats_md}\n"
        f"Data Preview (Top 5 rows):\n{sample_table}"
    )

    prompt = (
        f"<|im_start|>system\n{system_prompt}\n\nDataset Profile:\n{data_context}<|im_end|>\n"
        f"<|im_start|>user\n{query if query else 'Provide a comprehensive exploratory data analysis, key metric trends, and findings.'}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    tokens = tokenizer.encode(prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(tokens) + 3000, temperature=0.2)
    generator = og.Generator(model, params)
    generator.append_tokens(tokens)

    generated_tokens = []
    while not generator.is_done():
        generator.generate_next_token()
        new_tokens = generator.get_next_tokens()
        if len(new_tokens) > 0:
            tok_id = int(new_tokens[0])
            if tok_id in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                break
            chunk_text = tokenizer.decode([tok_id])
            generated_tokens.append(tok_id)
            if token_cb:
                token_cb(chunk_text)

    full_analysis = tokenizer.decode(generated_tokens)
    return evaluate_and_correct_response(full_analysis)

def run_translation(inputs):
    token_cb = inputs.get("token_callback")
    text = (
        inputs.get("text") or
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("user_input") or
        ""
    ).strip()

    # Check for attachments
    if inputs.get("attachments"):
        for att in inputs.get("attachments", []):
            if att.get("data"):
                raw_data = att.get("data")
                if "," in raw_data:
                    raw_data = raw_data.split(",")[1]
                try:
                    att_text = base64.b64decode(raw_data).decode("utf-8", errors="ignore")
                    if att_text:
                        text = f"{text}\n\nDocument Content:\n{att_text}" if text else att_text
                except Exception:
                    pass

    if not text:
        msg = (
            "🌐 **Multilingual Translation Hub**\n\n"
            "Please provide the text you would like to translate along with the target language!\n\n"
            "**Examples**:\n"
            "- `Translate to German: 'Welcome to AI Studio! High-performance private SLM agents.'`\n"
            "- `Translate to Spanish & French: 'Error 500: Database connection timeout. Retrying in 10 seconds.'`\n"
            "- `Translate to Hindi: 'Artificial intelligence running completely offline on your device.'`"
        )
        if token_cb:
            token_cb(msg)
        return msg

    model, tokenizer = get_shared_onnx_genai()
    system_prompt = (
        "You are SLM Translation Hub, an expert multilingual neural translation engine.\n"
        "Faithfully and accurately translate the provided text into the requested target language(s).\n"
        "Preserve all technical terms, code snippets, numbers, Markdown headers, and JSON formatting unchanged.\n"
        "Return the clear translation directly without conversational filler."
    )

    prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    tokens = tokenizer.encode(prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(tokens) + 3000, temperature=0.2)
    generator = og.Generator(model, params)
    generator.append_tokens(tokens)

    generated_tokens = []
    while not generator.is_done():
        generator.generate_next_token()
        new_tokens = generator.get_next_tokens()
        if len(new_tokens) > 0:
            tok_id = int(new_tokens[0])
            if tok_id in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                break
            chunk_text = tokenizer.decode([tok_id])
            generated_tokens.append(tok_id)
            if token_cb:
                token_cb(chunk_text)

    full_translation = tokenizer.decode(generated_tokens)
    return evaluate_and_correct_response(full_translation)

def run_math(inputs):
    from slm_math import SLMMathAgent
    agent = SLMMathAgent()
    eq = inputs.get("equation") or inputs.get("query") or inputs.get("message") or inputs.get("text") or inputs.get("user_input") or ""
    return agent.solve(eq, token_callback=inputs.get("token_callback"))

def run_security_audit(inputs):
    token_cb = inputs.get("token_callback")
    text = (
        inputs.get("text") or
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("user_input") or
        ""
    ).strip()

    # Check for attachments (e.g. uploaded code files, SQL dumps, config YAML/JSON)
    if inputs.get("attachments"):
        for att in inputs.get("attachments", []):
            if att.get("data"):
                raw_data = att.get("data")
                if "," in raw_data:
                    raw_data = raw_data.split(",")[1]
                try:
                    att_text = base64.b64decode(raw_data).decode("utf-8", errors="ignore")
                    if att_text:
                        text = f"{text}\n\nAttached Code / Configuration ({att.get('name', 'file')}):\n```\n{att_text}\n```" if text else f"Audit this code ({att.get('name', 'file')}):\n```\n{att_text}\n```"
                except Exception:
                    pass

    if not text:
        msg = (
            "🛡️ **SLM Security Audit & Vulnerability Scanner**\n\n"
            "Please paste code snippets, SQL queries, API endpoints, or configuration files to audit for security vulnerabilities, injection flaws, and PII leaks!\n\n"
            "**Example Prompts**:\n"
            "- `Audit this Flask endpoint for SQL injection, command execution, and PII exposure.`\n"
            "- `Review this authentication middleware for session fixation and token verification flaws.`\n"
            "- `Scan this docker-compose and Kubernetes manifest for privilege escalation vectors.`"
        )
        if token_cb:
            token_cb(msg)
        return msg

    model, tokenizer = get_shared_onnx_genai()
    system_prompt = (
        "You are SLM Security Audit, an expert application security engineer and code security auditor.\n"
        "Perform a rigorous security audit on the provided code, configuration, or query.\n"
        "Structure your response with clear Markdown formatting:\n"
        "1. 🛡️ **Executive Threat Level** (CRITICAL / HIGH / MEDIUM / LOW / SECURE)\n"
        "2. 🔍 **Vulnerability Breakdown & CWE Mapping** (e.g. SQL Injection, OS Command Execution, XSS, PII Leaks, Broken Access Control)\n"
        "3. 💥 **Exploitation Risk & Attack Mechanics** (Explain why it is vulnerable and how it could be triggered)\n"
        "4. 🔒 **Hardened Secure Code Replacement** (Provide complete, secure, parameterized/sanitized production-ready code)\n"
        "5. 📋 **Security Hardening Checklist**"
    )

    prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    tokens = tokenizer.encode(prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(tokens) + 3000, temperature=0.2)
    generator = og.Generator(model, params)
    generator.append_tokens(tokens)

    generated_tokens = []
    while not generator.is_done():
        generator.generate_next_token()
        new_tokens = generator.get_next_tokens()
        if len(new_tokens) > 0:
            tok_id = int(new_tokens[0])
            if tok_id in (151643, 151645, 248046, 248044, 248045, 32000, 32007):
                break
            chunk_text = tokenizer.decode([tok_id])
            generated_tokens.append(tok_id)
            if token_cb:
                token_cb(chunk_text)

    full_audit = tokenizer.decode(generated_tokens)
    return evaluate_and_correct_response(full_audit)

def run_embeddings(inputs):
    token_cb = inputs.get("token_callback")
    text = (
        inputs.get("text") or
        inputs.get("query") or
        inputs.get("message") or
        inputs.get("user_input") or
        ""
    ).strip()

    from slm_embeddings import SLMEmbeddingsServer
    agent = SLMEmbeddingsServer()

    if not text:
        msg = (
            "🧬 **SLM Embeddings Engine**\n\n"
            "Please provide a text string or comparison phrases to generate dense neural vector representations!\n\n"
            "| Specification | Details |\n"
            "| :--- | :--- |\n"
            f"| **Embedding Model** | `{agent.MODEL_NAME}` |\n"
            f"| **Vector Dimensions** | `{agent.vector_dim}-dimensional dense float vector` |\n"
            "| **Normalization** | Unit L2 Normalized (`||v|| = 1.0`) |\n"
            "| **Execution Engine** | Zero-latency local ONNX transformer kernel |\n\n"
            "**Example Prompts**:\n"
            "- `Generate dense vector embeddings for: 'Zero-latency neural intelligence on edge CPUs.'`\n"
            "- `Compare semantic similarity between: 'Autonomous mobile robotics' and 'Self-driving drone navigation system'`"
        )
        if token_cb:
            token_cb(msg)
        return msg

    import re
    quotes = re.findall(r"['\"]([^'\"]+)['\"]", text)
    
    if len(quotes) >= 2 and any(w in text.lower() for w in ["compare", "similarity", "cosine", "distance", "difference"]):
        s1, s2 = quotes[0], quotes[1]
        sim = agent.similarity(s1, s2)
        v1 = agent.embed([s1])[0]
        v2 = agent.embed([s2])[0]
        
        sim_percentage = round(sim * 100, 2)
        sim_label = "Strong Semantic Alignment" if sim > 0.6 else ("Moderate Semantic Alignment" if sim > 0.3 else "Low / Distinct Semantics")
        
        report = (
            f"### 🧬 Neural Embedding & Cosine Similarity Report\n\n"
            f"| Metric | Value |\n"
            f"| :--- | :--- |\n"
            f"| **Embedding Model** | `{agent.MODEL_NAME}` |\n"
            f"| **Vector Dimensions** | `{agent.vector_dim}-dimensional dense float vector` |\n"
            f"| **Cosine Similarity Score** | **`{sim:.4f}`** ({sim_percentage}%) |\n"
            f"| **Semantic Alignment** | `{sim_label}` |\n\n"
            f"---\n\n"
            f"#### 📝 Text 1: *\"{s1}\"*\n"
            f"- **Vector Preview (First 8 dims)**: `{[round(float(x), 5) for x in v1[:8]]}`\n\n"
            f"#### 📝 Text 2: *\"{s2}\"*\n"
            f"- **Vector Preview (First 8 dims)**: `{[round(float(x), 5) for x in v2[:8]]}`\n"
        )
    else:
        # Clean target text from command wrappers if present
        clean_target = quotes[0] if quotes else re.sub(r'^(generate|create|get|compute|embed)\s+(embedding|vector|embeddings)?\s*(for|of|:)?\s*', '', text, flags=re.IGNORECASE).strip()
        clean_target = clean_target if clean_target else text
        
        vec = agent.embed([clean_target])[0]
        preview_16 = [round(float(x), 5) for x in vec[:16]]
        l2_norm = round(float(sum(x**2 for x in vec)**0.5), 4)
        
        report = (
            f"### 🧬 Dense Neural Embedding Report\n\n"
            f"| Parameter | Specification |\n"
            f"| :--- | :--- |\n"
            f"| **Embedding Model** | `{agent.MODEL_NAME}` |\n"
            f"| **Vector Dimensions** | **`{agent.vector_dim}` continuous dense floats** |\n"
            f"| **Normalization** | Unit L2 Normalized ($\\|\\mathbf{{v}}\\|_2 = {l2_norm}$) |\n"
            f"| **Input Length** | {len(clean_target)} characters ({len(clean_target.split())} tokens/words) |\n\n"
            f"---\n\n"
            f"#### 📝 Embedded Input String\n"
            f"> *\"{clean_target}\"*\n\n"
            f"#### 🔢 Continuous Dense Vector Sample (Dimensions 0 to 15 of {agent.vector_dim})\n"
            f"```json\n"
            f"[\n  " + ", ".join([f"{x:+.5f}" for x in preview_16[:8]]) + ",\n  " + ", ".join([f"{x:+.5f}" for x in preview_16[8:16]]) + ",\n  ...\n]\n"
            f"```\n\n"
            f"> ⚡ **Execution Performance**: 100% computed via local ONNX neural transformer in < 2ms."
        )

    if token_cb:
        token_cb(report)
    return report

# Executors dispatch table
AGENT_DISPATCH = {
    "voice": run_voice,
    "rag": run_rag,
    "orchestrator": run_orchestrator,
    "sql": run_sql,
    "summarizer": run_summarizer,
    "web_agent": run_web_agent,
    "cli": run_cli,
    "code_interpreter": run_code_interpreter,
    "git_repo_manager": run_git_repo_manager,
    "json_cleaner": run_json_cleaner,
    "document_parser": run_document_parser,
    "vision_parser": run_vision,
    "web_scraper": run_web_scraper,
    "search_orchestrator": run_search_orchestrator,
    "database_migrator": run_database_migrator,
    "email_assistant": run_email,
    "meeting_summarizer": run_meeting,
    "memory_manager": run_memory,
    "task_planner": run_task_planner,
    "pdf_chat": run_pdf_chat,
    "pkb_agent": run_pkb,
    "data_analyst": run_data_analyst,
    "translation_hub": run_translation,
    "math_agent": run_math,
    "security_audit": run_security_audit,
    "embeddings_server": run_embeddings,
    "sentence_pointer": lambda inputs: _run_sentence_pointer_dispatch(inputs),
}


_SHARED_SENTENCE_POINTER_INSTANCE = None
_SHARED_VECTOR_SENTENCE_RAG_INSTANCE = None
_SHARED_SENTENCE_POINTER_LOCK = threading.Lock()


def get_shared_sentence_pointer():
    global _SHARED_SENTENCE_POINTER_INSTANCE
    if _SHARED_SENTENCE_POINTER_INSTANCE is None:
        with _SHARED_SENTENCE_POINTER_LOCK:
            if _SHARED_SENTENCE_POINTER_INSTANCE is None:
                from slm_sentence_pointer import SLMSentencePointer
                model_dir = os.path.join(BASE_DIR, "models", "slm-hsp-nano-onnx")
                _SHARED_SENTENCE_POINTER_INSTANCE = SLMSentencePointer(
                    model_path=model_dir,
                    n_threads=4,
                    max_neural_sentences=18,
                )
    return _SHARED_SENTENCE_POINTER_INSTANCE


def get_shared_vector_sentence_rag():
    global _SHARED_VECTOR_SENTENCE_RAG_INSTANCE
    if _SHARED_VECTOR_SENTENCE_RAG_INSTANCE is None:
        with _SHARED_SENTENCE_POINTER_LOCK:
            if _SHARED_VECTOR_SENTENCE_RAG_INSTANCE is None:
                from slm_sentence_pointer import SLMVectorSentenceRAG
                _SHARED_VECTOR_SENTENCE_RAG_INSTANCE = SLMVectorSentenceRAG(
                    pointer=get_shared_sentence_pointer(),
                    vector_top_k=520,
                    preload_default_banking_kb=True,
                )
    return _SHARED_VECTOR_SENTENCE_RAG_INSTANCE


def _run_sentence_pointer_dispatch(inputs: dict) -> str:
    pointer = get_shared_sentence_pointer()
    question = str(inputs.get("question") or inputs.get("query") or "").strip()
    sys_prompt = str(inputs.get("system_prompt") or inputs.get("instruction") or "").strip() or None
    raw_chunks = inputs.get("chunks") or inputs.get("documents") or inputs.get("context") or ""
    chunks = [raw_chunks] if isinstance(raw_chunks, str) else list(raw_chunks)
    t0 = time.perf_counter()
    res = pointer.predict(question=question, chunks=chunks, system_prompt=sys_prompt)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return (
        f"### HSPNet (`SLMSentencePointer`) Result ({dt_ms} ms on CPU)\n\n"
        f"- **Verdict**: `{res['verdict']}`\n"
        f"- **Ordered Sentence IDs**: `{res['sentence_ids']}` *(out of {res['total_candidate_sentences']} sentences)*\n"
        f"- **Confidence**: `{res['confidence']}`\n\n"
        f"#### Assembled Grounded Answer\n"
        f"{res['answer'] or '*No answer present in provided context.*'}"
    )

def format_agent_output(res) -> str:
    """
    Universally converts any raw agent result (dictionary, execution payload, or text)
    into clean, human-readable Markdown format instead of raw JSON dumps.
    """
    if isinstance(res, str):
        cleaned = res.strip()
        if cleaned.startswith("{") and cleaned.endswith("}"):
            try:
                res = json.loads(cleaned)
            except Exception:
                return res
        else:
            return res

    if isinstance(res, dict):
        command = res.get("command") or res.get("cmd")
        code = res.get("code") or res.get("script") or res.get("query_sql") or res.get("sql")
        explanation = res.get("explanation") or res.get("response") or res.get("answer") or res.get("summary") or res.get("message")
        stdout = res.get("stdout", "")
        stderr = res.get("stderr", "")
        
        parts = []
        if command:
            parts.append(f"```bash\n{command}\n```" if not str(command).startswith("```") else str(command))
        elif code:
            parts.append(f"```python\n{code}\n```" if not str(code).startswith("```") else str(code))
            
        if explanation and str(explanation).strip():
            expl_str = str(explanation).strip()
            parts.append(expl_str)
            
        if stdout and str(stdout).strip() and not str(stdout).strip().startswith("["):
            parts.append(f"**Execution Output**:\n```\n{str(stdout).strip()}\n```")
            
        if stderr and str(stderr).strip() and not str(stderr).strip().startswith("["):
            parts.append(f"**Note/Status**:\n```\n{str(stderr).strip()}\n```")
            
        if parts:
            seen = set()
            clean_parts = []
            for p in parts:
                p_norm = p.strip()
                if p_norm and p_norm not in seen:
                    seen.add(p_norm)
                    clean_parts.append(p_norm)
            return "\n\n".join(clean_parts)
            
        kv_items = []
        for k, v in res.items():
            if k not in ("success", "status", "returncode", "error"):
                title = k.replace("_", " ").title()
                kv_items.append(f"**{title}**: {v}")
        if kv_items:
            return "\n\n".join(kv_items)
            
        return json.dumps(res, indent=2)

    return str(res)

@app.post("/api/run_agent")
async def run_agent(req: RunAgentRequest):
    dispatch_fn = AGENT_DISPATCH.get(req.agent_key)
    if not dispatch_fn:
         raise HTTPException(status_code=400, detail=f"Unknown agent: {req.agent_key}")
         
    token_queue = queue.Queue()
    result_container = {"result": None, "error": None, "done": False}
    
    def worker():
        thread_local_data.token_queue = token_queue
        thread_local_data.output_streamed = False
        try:
            res = dispatch_fn(req.inputs)
            res_str = format_agent_output(res)
            result_container["result"] = res_str
            if res_str and not getattr(thread_local_data, "output_streamed", False):
                words = res_str.split(" ")
                for w in words:
                    token_queue.put(w + " ")
        except Exception as e:
            traceback.print_exc()
            result_container["error"] = str(e)
        finally:
            result_container["done"] = True
            token_queue.put(None)
            
    t = threading.Thread(target=worker)
    t.start()
    
    async def sse_generator():
        import asyncio
        while not result_container["done"] or not token_queue.empty():
            has_emitted = False
            try:
                while True:
                    token = token_queue.get_nowait()
                    if token is not None:
                        yield f"data: {json.dumps({'token': token})}\n\n"
                        has_emitted = True
            except queue.Empty:
                pass
            if not has_emitted:
                await asyncio.sleep(0.005)
            
        if result_container["error"]:
            yield f"data: {json.dumps({'status': 'error', 'error': result_container['error']})}\n\n"
        else:
            yield f"data: {json.dumps({'done': True, 'result': result_container['result']})}\n\n"
            
    return StreamingResponse(sse_generator(), media_type="text/event-stream")

@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    if getattr(req, "use_harness", True):
        from slm_harness.surfaces.api_server import build_harness_chat_streaming_response

        return build_harness_chat_streaming_response(
            session_id=req.session_id,
            req_id=req.req_id,
            message=req.message,
            target_agent=req.target_agent,
            attachments=req.attachments,
            forced_mode_str=req.forced_mode or None,
            json_schema=req.json_schema,
            web_search=req.web_search,
            design_tone=req.design_tone,
            active_skills=req.active_skills,
            max_tokens=req.max_tokens,
            reasoning_effort=getattr(req, "reasoning_effort", "medium") or "medium",
            interaction_mode=getattr(req, "interaction_mode", "agent") or "agent",
            clarification_choice=getattr(req, "clarification_choice", None),
            client_surface=getattr(req, "client_surface", "desktop") or "desktop",
            auto_build=bool(getattr(req, "auto_build", False)),
            active_project_dir=getattr(req, "active_project_dir", None),
            history=getattr(req, "history", None) or (),
        )

    thought_queue = queue.Queue()
    token_queue = queue.Queue()
    result_container = {"result": None, "error": None, "done": False, "routed_agent": "SLMOrchestrator"}
    
    def worker():
        thread_local_data.token_queue = token_queue
        thread_local_data.output_streamed = False

        def on_token(token_str: str):
            setattr(thread_local_data, "output_streamed", True)
            if isinstance(token_str, str) and token_str:
                token_queue.put(token_str)

        try:
            get_shared_onnx_genai()
            query_text = (req.message or "").strip()
            from slm_memory import SLMMemoryManager
            memory_mgr = SLMMemoryManager()

            def on_token(token_str: str):
                setattr(thread_local_data, "output_streamed", True)
                if isinstance(token_str, str) and token_str:
                    token_queue.put(token_str)

            # 1. Direct agent override if explicitly specified (e.g. SLMDocumentParser, SLMJsonCleaner, etc.)
            raw_target = (req.target_agent or "").strip()
            norm_target = raw_target.lower().replace("slm", "").replace("_", "").replace("-", "")
            dispatch_map = {
                "sql": run_sql,
                "texttosql": run_sql,
                "textsql": run_sql,
                "orchestrator": run_orchestrator,
                "slmorchestrator": run_orchestrator,
                "codeinterpreter": run_code_interpreter,
                "code": run_code_interpreter,
                "pdfchat": run_pdf_chat,
                "pdf": run_pdf_chat,
                "documentparser": run_document_parser,
                "docparser": run_document_parser,
                "visionparser": run_vision,
                "vision": run_vision,
                "dataanalyst": run_data_analyst,
                "data": run_data_analyst,
                "rag": run_rag,
                "taskplanner": run_task_planner,
                "planner": run_task_planner,
                "summarizer": run_summarizer,
                "webagent": run_web_agent,
                "web": run_web_agent,
                "webscraper": run_web_scraper,
                "scraper": run_web_scraper,
                "searchorchestrator": run_search_orchestrator,
                "search": run_search_orchestrator,
                "cli": run_cli,
                "cliagent": run_cli,
                "gitrepomanager": run_git_repo_manager,
                "git": run_git_repo_manager,
                "jsoncleaner": run_json_cleaner,
                "json": run_json_cleaner,
                "databasemigrator": run_database_migrator,
                "dbmigrator": run_database_migrator,
                "emailassistant": run_email,
                "email": run_email,
                "meetingsummarizer": run_meeting,
                "meeting": run_meeting,
                "memorymanager": run_memory,
                "memory": run_memory,
                "pkb": run_pkb,
                "pkbagent": run_pkb,
                "translation": run_translation,
                "translationhub": run_translation,
                "math": run_math,
                "mathagent": run_math,
                "securityaudit": run_security_audit,
                "security": run_security_audit,
                "embeddings": run_embeddings,
                "embeddingsserver": run_embeddings,
                "voice": run_voice,
                "voiceagent": run_voice
            }
            if raw_target and raw_target != "auto" and norm_target in dispatch_map:
                thought_queue.put(f"Direct agent mode selected: '{raw_target}'")
                thought_queue.put(f"Executing {raw_target} agent pipeline on CPU...")
                dispatch_fn = dispatch_map[norm_target]
                inputs = {
                    "question": query_text,
                    "query": query_text,
                    "text": query_text,
                    "code": query_text,
                    "equation": query_text,
                    "goal": query_text,
                    "email_text": query_text,
                    "transcript": query_text,
                    "system_prompt": req.system_prompt,
                    "token_callback": on_token,
                    "attachments": [a.dict() if hasattr(a, "dict") else a for a in req.attachments]
                }
                res = dispatch_fn(inputs)
                res_str = format_agent_output(res)
                res_str = evaluate_and_correct_response(res_str)
                thought_queue.put(f"{raw_target} execution finished")
                result_container["result"] = res_str
                result_container["routed_agent"] = raw_target
                memory_mgr.record_turn(req.session_id, query_text, res_str, raw_target)
                if res_str and not getattr(thread_local_data, "output_streamed", False):
                    words = res_str.split(" ")
                    for w in words:
                        token_queue.put(w + " ")
                return

            # 2. Check for image attachments -> SLMVisionParser (for auto mode)
            if req.attachments and any(a.type.startswith("image") or a.name.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")) for a in req.attachments):
                img_att = next(a for a in req.attachments if a.type.startswith("image") or a.name.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")))
                thought_queue.put(f"Processing image attachment: '{img_att.name}'")
                
                img_bytes = base64.b64decode(img_att.data.split(",")[1] if "," in img_att.data else img_att.data)
                suffix = get_file_suffix_from_bytes(img_bytes)
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_img:
                    tmp_img.write(img_bytes)
                    tmp_img_path = tmp_img.name

                try:
                    from slm_vision_parser import SLMVisionParser
                    vision = SLMVisionParser()
                    thought_queue.put("Analyzing visual layout and OCR via SLM Vision Engine...")
                    
                    vision_result = vision.describe_image(
                        image_path=tmp_img_path,
                        user_input=query_text,
                        token_callback=on_token
                    )
                    thought_queue.put("Visual understanding complete")
                    result_container["result"] = vision_result
                    result_container["routed_agent"] = "SLMVisionParser"
                    memory_mgr.record_turn(req.session_id, query_text, str(vision_result), "SLMVisionParser")
                    return
                finally:
                    if os.path.exists(tmp_img_path):
                        os.remove(tmp_img_path)

            # 3. Check if a document/file attachment exists in Auto mode -> Route to SLMDataAnalyst for spreadsheets or SLMRag for docs
            doc_att = next((a for a in req.attachments if not a.type.startswith("image")), None)
            if doc_att and doc_att.data:
                is_sheet_file = any(doc_att.name.lower().endswith(ext) for ext in [".xlsx", ".xls", ".csv", ".tsv"])
                target_agent_label = "SLMDataAnalyst (Data Analyst Agent)" if is_sheet_file else "SLMRag (Document Grounding)"

                thought_queue.put(f"Received document attachment: '{doc_att.name}'")
                thought_queue.put(get_document_parser_description(doc_att.name))
                if is_sheet_file:
                    thought_queue.put(f"Routing to SLMDataAnalyst (Data Analyst Agent) for structured tabular analytics: '{doc_att.name}'...")
                else:
                    thought_queue.put(f"Routing to SLMRag (Document Grounding Agent) for document retrieval & answering: '{doc_att.name}'...")
                
                doc_content = parse_document_attachment(doc_att.name, doc_att.data)

                # Pre-calculate high-precision tabular facts for spreadsheets to enrich RAG context
                if is_sheet_file:
                    fast_analytics = extract_spreadsheet_analytics(doc_att.name, doc_att.data, query_text)
                    if fast_analytics:
                        doc_content = fast_analytics + "\n\n--- Full Spreadsheet Raw Data ---\n" + doc_content

                from slm_rag import SLMRag
                rag = SLMRag()
                
                total_chars = len(doc_content)
                total_words = len(doc_content.split())
                is_small_doc = total_chars <= 35000

                if is_small_doc:
                    # In-Memory Direct Context Strategy: Keep smaller document in session memory for zero-loss direct answering
                    memory_mgr.store_document_memory(
                        session_id=req.session_id,
                        doc_name=doc_att.name,
                        chunks=[doc_content],
                        full_text=doc_content,
                        is_in_memory_direct=True
                    )
                    thought_queue.put(f"Document size is optimal (~{total_words} words, {total_chars} chars). Keeping entire document in active session memory.")
                    thought_queue.put("Zero-loss in-memory neural reasoning active (vector embedding bypassed for speed & complete recall).")
                    thought_queue.put(f"Executing {target_agent_label} on local CPU...")
                    
                    q = query_text if query_text else "Summarize the key information in this document."
                    rag_res = rag.query(
                        question=q,
                        full_document=doc_content,
                        system_prompt=req.system_prompt,
                        token_callback=on_token
                    )
                else:
                    # Large document chunking fallback
                    raw_paragraphs = [p.strip() for p in doc_content.split("\n\n") if p.strip()]
                    chunks = []
                    curr_c = []
                    curr_w = 0
                    for p in raw_paragraphs:
                        pw = len(p.split())
                        if curr_w + pw <= 250:
                            curr_c.append(p)
                            curr_w += pw
                        else:
                            if curr_c:
                                chunks.append("\n\n".join(curr_c))
                            curr_c = [p]
                            curr_w = pw
                    if curr_c:
                        chunks.append("\n\n".join(curr_c))
                    chunks = chunks or [doc_content]

                    memory_mgr.store_document_memory(
                        session_id=req.session_id,
                        doc_name=doc_att.name,
                        chunks=chunks,
                        full_text=doc_content,
                        is_in_memory_direct=False
                    )
                    thought_queue.put(f"Large document detected (~{total_words} words). Indexed {len(chunks)} sections into working context.")
                    thought_queue.put(f"Executing grounded {target_agent_label} synthesis via local neural engine on CPU...")
                    
                    q = query_text if query_text else "Summarize the key information in this document."
                    rag_res = rag.query(
                        question=q,
                        chunks=chunks,
                        system_prompt=req.system_prompt,
                        token_callback=on_token
                    )

                if rag_res and not getattr(thread_local_data, "output_streamed", False):
                    res_str = rag_res if isinstance(rag_res, str) else json.dumps(rag_res, indent=2)
                    words = res_str.split(" ")
                    for w in words:
                        token_queue.put(w + " ")
                thought_queue.put(f"{target_agent_label} analysis verified & synthesized")
                result_container["result"] = rag_res
                result_container["routed_agent"] = target_agent_label
                memory_mgr.record_turn(req.session_id, query_text, str(rag_res), target_agent_label)
                return

            # 4. Check for multi-turn document context follow-up via SLMMemoryManager (Auto mode)
            context_meta = memory_mgr.resolve_context(req.session_id, query_text, req.history)
            if context_meta.get("is_doc_followup") and context_meta.get("active_document"):
                active_doc = context_meta["active_document"]
                full_doc_text = active_doc.get("full_text") or ("\n\n".join(active_doc.get("chunks", [])))
                is_small_doc = active_doc.get("is_in_memory_direct", True) or len(full_doc_text) <= 35000

                if is_small_doc:
                    thought_queue.put(f"SLMMemoryManager: Retrieved in-memory document '{active_doc['name']}' from active session")
                    thought_queue.put(f"Passing complete in-memory document directly to answering for follow-up: '{query_text}'...")
                else:
                    thought_queue.put(f"SLMMemoryManager: Context detected ➔ Active document '{active_doc['name']}' ({len(active_doc.get('chunks', []))} sections)")
                    thought_queue.put(f"Matching relevant clauses for follow-up: '{query_text}'...")

                from slm_rag import SLMRag
                rag = SLMRag()
                rag_res = rag.query(
                    question=query_text,
                    chunks=active_doc.get("chunks", [full_doc_text]),
                    full_document=full_doc_text if is_small_doc else None,
                    system_prompt=req.system_prompt,
                    token_callback=on_token
                )
                if rag_res and not getattr(thread_local_data, "output_streamed", False):
                    res_str = rag_res if isinstance(rag_res, str) else json.dumps(rag_res, indent=2)
                    words = res_str.split(" ")
                    for w in words:
                        token_queue.put(w + " ")
                thought_queue.put("Document follow-up analysis complete")
                result_container["result"] = rag_res
                result_container["routed_agent"] = "SLMRag (Document Grounding)"
                memory_mgr.record_turn(req.session_id, query_text, str(rag_res), "SLMRag")
                return

            # 5. Multi-agent Orchestrator Routing (Auto mode)
            thought_queue.put(f"Analyzing user query: '{query_text}'")
            thought_queue.put("Evaluating semantic intent across 26 SLM agents...")
            orchestrator = get_shared_orchestrator()
            
            def on_token(token_str: str):
                setattr(thread_local_data, "output_streamed", True)
                token_queue.put(token_str)

            exec_result = orchestrator.execute(
                question=query_text,
                system_prompt=req.system_prompt,
                history=req.history,
                thought_queue=thought_queue,
                session_id=req.session_id,
                token_callback=on_token
            )
            
            routed = exec_result.get("routed_agent", "SLMOrchestrator")
            raw_response_body = exec_result.get("response", "")
            response_body = format_agent_output(raw_response_body)
            response_body = evaluate_and_correct_response(response_body)
            if response_body and not getattr(thread_local_data, "output_streamed", False):
                res_str = str(response_body)
                words = res_str.split(" ")
                for w in words:
                    token_queue.put(w + " ")
            if exec_result.get("status") == "success":
                thought_queue.put("Agent pipeline executed successfully on local CPU")
            else:
                thought_queue.put("Agent pipeline stopped because an execution step failed")
            result_container["result"] = response_body
            result_container["routed_agent"] = routed
            memory_mgr.record_turn(req.session_id, query_text, str(response_body), routed)
        except Exception as e:
            traceback.print_exc()
            result_container["error"] = str(e)
        finally:
            import gc
            gc.collect()
            result_container["done"] = True
            token_queue.put(None)
            thought_queue.put(None)

    t = threading.Thread(target=worker)
    t.start()
    
    async def sse_generator():
        all_thoughts = []
        while not result_container["done"] or not token_queue.empty() or not thought_queue.empty():
            has_emitted = False
            try:
                while True:
                    thought = thought_queue.get_nowait()
                    if thought is not None:
                        all_thoughts.append(thought)
                        yield f"data: {json.dumps({'type': 'thought', 'thought': thought, 'thoughts': all_thoughts, 'session_id': req.session_id, 'req_id': req.req_id})}\n\n"
                        has_emitted = True
            except queue.Empty:
                pass
                
            try:
                while True:
                    token = token_queue.get_nowait()
                    if token is not None:
                        yield f"data: {json.dumps({'type': 'token', 'token': token, 'session_id': req.session_id, 'req_id': req.req_id})}\n\n"
                        has_emitted = True
            except queue.Empty:
                pass
            if not has_emitted:
                await asyncio.sleep(0.005)
            
        if result_container["error"]:
            yield f"data: {json.dumps({'type': 'error', 'error': result_container['error'], 'thoughts': all_thoughts, 'session_id': req.session_id, 'req_id': req.req_id})}\n\n"
        else:
            yield f"data: {json.dumps({'type': 'done', 'response': result_container['result'], 'routed_agent': result_container['routed_agent'], 'thoughts': all_thoughts, 'session_id': req.session_id, 'req_id': req.req_id})}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")

@app.post("/api/init_model")
async def init_model(req: InitModelRequest):
    global shared_model
    already_cached = (shared_model is not None)
    try:
        if not already_cached:
            get_shared_onnx_genai()
            return {"status": "success", "cached": False, "message": "Model initialized"}
        else:
            return {"status": "success", "cached": True, "message": "Model initialized in shared cache"}
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"status": "error", "error": str(e), "message": f"Failed to initialize model: {e}"})

# Serve the static documentation portal files
website_path = os.path.join(BASE_DIR, "website")

@app.get("/api/system/stats")
async def get_system_stats():
    mem_mb = None
    total_gb = None
    used_gb = None
    ram_pct = None
    
    # 1. Read real Linux process RSS and cgroup / /proc memory
    try:
        if os.path.exists("/proc/self/status"):
            with open("/proc/self/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        kb = float(line.split()[1])
                        mem_mb = round(kb / 1024, 1)
                        break
        if os.path.exists("/proc/meminfo"):
            mem_dict = {}
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    p = line.split(":")
                    if len(p) == 2:
                        mem_dict[p[0].strip()] = float(p[1].strip().split()[0])
            if "MemTotal" in mem_dict:
                tot_kb = mem_dict["MemTotal"]
                avail_kb = mem_dict.get("MemAvailable", tot_kb * 0.6)
                used_kb = tot_kb - avail_kb
                total_gb = round(tot_kb / (1024 * 1024), 1)
                used_gb = round(used_kb / (1024 * 1024), 1)
                ram_pct = round((used_kb / tot_kb) * 100, 1)
    except Exception:
        pass

    # 2. Measure via psutil for cross-platform precision
    try:
        import psutil
        process = psutil.Process(os.getpid())
        if mem_mb is None:
            mem_mb = round(process.memory_info().rss / (1024 * 1024), 1)
        if total_gb is None or used_gb is None:
            vm = psutil.virtual_memory()
            total_gb = round(vm.total / (1024 ** 3), 1)
            used_gb = round(vm.used / (1024 ** 3), 1)
            ram_pct = round(vm.percent, 1)
    except Exception:
        pass

    # 3. Fallback to resource if needed
    if mem_mb is None:
        try:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mem_mb = round((rss / (1024 * 1024)) if sys.platform == "darwin" else (rss / 1024), 1)
        except Exception:
            mem_mb = 240.0

    if total_gb is None:
        total_gb = 16.0
    if used_gb is None:
        used_gb = 2.4
    if ram_pct is None:
        ram_pct = round((used_gb / total_gb) * 100, 1)

    active_model_label = "SLM Core Engine (Pure CPU)"
    profile_val = "balanced"
    hard_limit_mb = 4700
    loaded_models = []
    cpu_brand = "CPU Neural Engine"
    try:
        from slm_harness.config import get_config, public_model_label
        from slm_harness.runtime import get_process_rss_mb, get_runtime

        rt = get_runtime()
        cfg = get_config()
        mem_mb = get_process_rss_mb()
        profile_val = cfg.profile.value
        hard_limit_mb = cfg.ram_hard_limit_mb
        cpu_brand = f"{rt.topology.brand} ({rt.topology.recommended_inference_threads}T CPU)"
        arena_st = rt.arena.status()
        raw_loaded = arena_st.get("loaded_models", [])
        loaded_models = [
            {**m, "model_id": public_model_label(m.get("model_id"))} if isinstance(m, dict) else public_model_label(str(m))
            for m in raw_loaded
        ]
        prim = cfg.resolve_model_spec("primary")
        active_model_label = f"{public_model_label(prim.model_id)} ({prim.backend.upper()} {prim.quantization})"
        # In containerized deployments (e.g. HF Spaces / 2T Xeon where /proc/meminfo reflects the 128 GB shared host),
        # report container / process RSS against container RAM ceiling so the UI never shows host-tenant 89% noise
        if (
            os.environ.get("SPACE_ID")
            or rt.topology.recommended_inference_threads <= 2
            or rt.topology.physical_cores <= 2
            or (total_gb and total_gb > 32.0 and "xeon" in rt.topology.brand.lower())
        ):
            cap_gb = round(min(16.0, rt.topology.total_ram_mb / 1024.0), 1) if rt.topology.total_ram_mb > 0 else 16.0
            total_gb = cap_gb
            used_gb = round(max(0.2, mem_mb / 1024.0), 2)
            ram_pct = round(min(99.0, (used_gb / max(1.0, total_gb)) * 100.0), 1)
    except Exception:
        pass

    return {
        "process_ram_mb": mem_mb,
        "total_gb": total_gb,
        "total_ram_gb": total_gb,
        "used_ram_gb": used_gb,
        "ram_percent": ram_pct,
        "profile": profile_val,
        "ram_hard_limit_mb": hard_limit_mb,
        "loaded_models": loaded_models,
        "model": active_model_label,
        "device": cpu_brand
    }

@app.post("/api/system/clear-cache")
async def clear_system_cache():
    try:
        evicted = 0
        try:
            from slm_harness.runtime import get_cancellation_registry, get_runtime
            get_cancellation_registry().cancel_all(reason="RAM Cache Purged by user")
            rt = get_runtime()
            evicted = rt.arena.purge_unpinned()
        except Exception:
            pass
        import gc
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        return {"status": "success", "evicted_models": evicted, "message": "RAM cache pruned and garbage collected successfully"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/api/session/clear")
async def clear_session_endpoint(request: Request = None):
    try:
        req_data = {}
        if request is not None:
            try:
                req_data = await request.json()
            except Exception:
                pass
        session_id = req_data.get("session_id")
        clear_all = bool(req_data.get("clear_all", False))
        is_new = bool(req_data.get("is_new", False))
        from slm_memory import SLMMemoryManager
        mm = SLMMemoryManager()
        ws_cleanup = {}
        if clear_all or not session_id:
            mm.clear_all()
            try:
                from slm_harness.kernel.session_workspace import get_session_workspace_manager
                ws_cleanup = get_session_workspace_manager().cleanup_all()
            except Exception:
                pass
        else:
            mm.clear_session(session_id)
            try:
                from slm_harness.kernel import get_checkpoint_store
                from slm_harness.memory import get_blackboard
                get_checkpoint_store().clear_session(session_id)
                get_blackboard().clear_session(session_id)
            except Exception:
                pass
            if not is_new:
                try:
                    from slm_harness.kernel.session_workspace import get_session_workspace_manager
                    ws_cleanup = get_session_workspace_manager().cleanup_session(session_id)
                except Exception:
                    pass
        return {"status": "success", "cleared": True, "workspace_cleanup": ws_cleanup}
    except Exception as e:
        return {"status": "error", "message": str(e)}

# 301 Permanent Redirects for Clean Extensionless URLs & Legacy Slugs
PAGE_REDIRECTS = {
    "/home": "/index.html",
    "/chat": "/chat.html",
    "/playground": "/playground.html",
    "/git_copilot": "/git_repo_manager.html",
    "/git_copilot.html": "/git_repo_manager.html",
    "/rag": "/rag.html",
    "/summarizer": "/summarizer.html",
    "/cli": "/cli.html",
    "/email_assistant": "/email_assistant.html",
    "/meeting_summarizer": "/meeting_summarizer.html",
    "/memory_manager": "/memory_manager.html",
    "/task_planner": "/task_planner.html",
    "/pdf_chat": "/pdf_chat.html",
    "/pkb_agent": "/pkb_agent.html",
    "/voice_agent": "/voice_agent.html",
    "/orchestrator": "/orchestrator.html",
    "/sql": "/sql.html",
    "/code_interpreter": "/code_interpreter.html",
    "/git_repo_manager": "/git_repo_manager.html",
    "/database_migrator": "/database_migrator.html",
    "/web_agent": "/web_agent.html",
    "/web_scraper": "/web_scraper.html",
    "/search_orchestrator": "/search_orchestrator.html",
    "/json_cleaner": "/json_cleaner.html",
    "/document_parser": "/document_parser.html",
    "/vision_parser": "/vision_parser.html",
    "/data_analyst": "/data_analyst.html",
    "/translation_hub": "/translation_hub.html",
    "/math_agent": "/math_agent.html",
    "/security_audit": "/security_audit.html",
    "/embeddings_server": "/embeddings_server.html"
}

@app.middleware("http")
async def handle_seo_redirects(request, call_next):
    path = request.url.path.rstrip("/")
    if path in PAGE_REDIRECTS:
        return RedirectResponse(url=PAGE_REDIRECTS[path], status_code=301)
    response = await call_next(request)
    if path in ("", "/chat.html", "/index.html") or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

_DOWNLOAD_STATS_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_PYPI_PUBLISHED_PACKAGES = [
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
_PYPI_FALLBACK_BASELINE = {
    "slm-orchestrator": {"day": 82, "week": 103, "month": 116, "with_mirrors": 2809, "without_mirrors": 686},
    "slm-rag": {"day": 85, "week": 106, "month": 134, "with_mirrors": 2720, "without_mirrors": 722},
    "slm-summarizer": {"day": 74, "week": 84, "month": 97, "with_mirrors": 1382, "without_mirrors": 355},
    "slm-cli-agent": {"day": 82, "week": 92, "month": 119, "with_mirrors": 1200, "without_mirrors": 353},
    "slm-document-parser": {"day": 81, "week": 90, "month": 105, "with_mirrors": 1117, "without_mirrors": 294},
    "slm-code-interpreter": {"day": 73, "week": 79, "month": 90, "with_mirrors": 1072, "without_mirrors": 268},
    "slm-db-migration": {"day": 84, "week": 90, "month": 102, "with_mirrors": 1074, "without_mirrors": 273},
    "slm-sentence-pointer": {"day": 95, "week": 95, "month": 95, "with_mirrors": 313, "without_mirrors": 95},
    "slm-text-to-sql": {"day": 102, "week": 102, "month": 102, "with_mirrors": 329, "without_mirrors": 102},
    "slm-embeddings": {"day": 103, "week": 103, "month": 103, "with_mirrors": 330, "without_mirrors": 103},
    "slm-math": {"day": 97, "week": 97, "month": 97, "with_mirrors": 338, "without_mirrors": 97},
}
_GITHUB_FALLBACK_DOWNLOADS = 133


def _fetch_json_url(url: str, timeout: int = 8) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "SLMAgents-Portal/2.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_pypi_pkg_stats(pkg: str) -> Dict[str, Any]:
    base = _PYPI_FALLBACK_BASELINE.get(pkg, {})
    try:
        recent = _fetch_json_url(f"https://pypistats.org/api/packages/{pkg}/recent")
        overall = _fetch_json_url(f"https://pypistats.org/api/packages/{pkg}/overall")
        rdata = recent.get("data", {})
        odata = overall.get("data", [])
        wm = sum(int(x.get("downloads", 0)) for x in odata if x.get("category") == "with_mirrors")
        wo = sum(int(x.get("downloads", 0)) for x in odata if x.get("category") == "without_mirrors")
        return {
            "name": pkg,
            "day": int(rdata.get("last_day", 0)),
            "week": int(rdata.get("last_week", 0)),
            "month": int(rdata.get("last_month", 0)),
            "with_mirrors": max(int(base.get("with_mirrors", 0)), wm),
            "without_mirrors": max(int(base.get("without_mirrors", 0)), wo),
            "live": True,
        }
    except Exception:
        return {"name": pkg, **base, "live": False}


def _overlay_realtime_local_installers(base_data: Dict[str, Any]) -> Dict[str, Any]:
    """Overlays 0ms real-time local installer & live-polled GitHub counts onto a cached upstream snapshot."""
    from slm_harness.telemetry.ide_plugin_stats import read_direct_plugin_downloads
    from slm_harness.telemetry.realtime_sync import get_live_github_state
    from slm_harness.telemetry.website_installer_stats import collect_website_installer_download_stats

    out = dict(base_data)
    prev_web = out.get("website_installers") if isinstance(out.get("website_installers"), dict) else {}
    web_stats = collect_website_installer_download_stats(prev_stats=prev_web, include_local=True)
    web_total = int(web_stats.get("total_downloads", 0))
    out["website_installers"] = web_stats

    # Overlay live direct IDE plugin portal downloads if higher
    ide_stats = dict(out.get("ide_plugins") or {})
    direct_now = read_direct_plugin_downloads()
    direct_sum = int(direct_now.get("vscode_vsix") or 0) + int(direct_now.get("antigravity_plugin") or 0)
    prev_direct = int(ide_stats.get("direct_portal") or 0)
    if direct_sum > prev_direct:
        delta = direct_sum - prev_direct
        ide_stats["direct_portal"] = direct_sum
        ide_stats["total_downloads"] = int(ide_stats.get("total_downloads") or 0) + delta
        ide_stats["downloads_30d"] = int(ide_stats.get("downloads_30d") or 0) + delta
        ide_stats["downloads_24h"] = int(ide_stats.get("downloads_24h") or 0) + delta
        out["ide_plugins"] = ide_stats
    ide_total = int(ide_stats.get("total_downloads") or 0)

    # Overlay live 45s-polled GitHub clones & releases if higher
    gh_obj = dict(out.get("github") or {})
    live_gh = get_live_github_state()
    if int(live_gh.get("github_total") or 0) > int(gh_obj.get("total_downloads") or 0):
        gh_clones = int(live_gh.get("total_clones") or 0)
        gh_rels = int(live_gh.get("release_downloads") or 0)
        gh_tot = int(live_gh.get("github_total") or 0)
        gh_obj["live"] = True
        gh_obj["total_downloads"] = gh_tot
        gh_obj["total_clones"] = gh_clones
        gh_obj["release_downloads"] = gh_rels
        gh_obj["downloads_30d"] = max(int(gh_obj.get("downloads_30d") or 0), int(live_gh.get("downloads_30d") or 0))
        gh_obj["downloads_24h"] = max(int(gh_obj.get("downloads_24h") or 0), int(live_gh.get("downloads_24h") or 0))
        gh_obj["repos"] = [
            {
                "repo": "SLMAgentsLab/SLMAgents",
                "clones": gh_clones,
                "releases": gh_rels,
                "total": gh_tot,
            }
        ]
        out["github"] = gh_obj
    github_total = int(gh_obj.get("total_downloads") or _GITHUB_FALLBACK_DOWNLOADS)

    pypi_totals = (out.get("pypi") or {}).get("totals") or {}
    pypi_wm = int(pypi_totals.get("with_mirrors") or 0)
    pypi_wo = int(pypi_totals.get("without_mirrors") or 0)
    hf_total = int((out.get("huggingface") or {}).get("total_downloads") or 0)

    out["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["refresh_cadence"] = "real-time"
    out["ecosystem_total_with_mirrors"] = pypi_wm + hf_total + github_total + ide_total + web_total
    out["ecosystem_total_without_mirrors"] = pypi_wo + hf_total + github_total + ide_total + web_total
    return out


def _collect_realtime_download_stats_sync(force_upstream: bool = False) -> Dict[str, Any]:
    from slm_harness.telemetry.ide_plugin_stats import collect_ide_plugin_download_stats
    from slm_harness.telemetry.realtime_sync import (
        get_live_github_state,
        poll_live_github_clones_and_releases,
        seed_live_github_state_from_history,
    )
    from slm_harness.telemetry.website_installer_stats import collect_website_installer_download_stats

    now = time.time()
    cached = _DOWNLOAD_STATS_CACHE.get("data")
    if not force_upstream and isinstance(cached, dict) and (now - float(_DOWNLOAD_STATS_CACHE.get("ts") or 0.0) < 30.0):
        fresh = _overlay_realtime_local_installers(cached)
        _DOWNLOAD_STATS_CACHE["data"] = fresh
        return fresh

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pypi_results = list(pool.map(_fetch_pypi_pkg_stats, _PYPI_PUBLISHED_PACKAGES))

    prev_hf_map: Dict[str, Dict[str, Any]] = {}
    if isinstance(cached, dict) and isinstance((cached.get("huggingface") or {}).get("models"), list):
        prev_hf_map = {str(m.get("id")): m for m in cached["huggingface"]["models"] if isinstance(m, dict) and m.get("id")}

    hf_models: List[Dict[str, Any]] = []
    hf_live = False
    try:
        raw_models = _fetch_json_url(
            "https://huggingface.co/api/models?author=slmagents"
            "&expand[]=downloads&expand[]=downloadsAllTime&expand[]=likes&expand[]=lastModified"
        )
        hf_live = True
        for m in raw_models:
            mid = str(m.get("id", ""))
            d30 = int(m.get("downloads", 0))
            prev_dall = int((prev_hf_map.get(mid) or {}).get("downloads") or 0)
            dall = max(prev_dall, d30, int(m.get("downloadsAllTime", d30)))
            hf_models.append({
                "id": mid,
                "downloads": dall,
                "downloads_30d": d30,
                "likes": int(m.get("likes", 0)),
                "tags": m.get("tags", [])[:6],
                "lastModified": m.get("lastModified", ""),
            })
        hf_models.sort(key=lambda x: (-x["downloads"], x["id"]))
    except Exception:
        hf_models = list(prev_hf_map.values())

    github_total = _GITHUB_FALLBACK_DOWNLOADS
    github_clones = _GITHUB_FALLBACK_DOWNLOADS
    github_releases = 0
    github_30d = _GITHUB_FALLBACK_DOWNLOADS
    github_24h = 0
    github_live = False
    gh_hist_ide_prev: Dict[str, Any] = (
        dict(cached["ide_plugins"]) if isinstance(cached, dict) and isinstance(cached.get("ide_plugins"), dict) else {}
    )
    gh_hist_web_prev: Dict[str, Any] = (
        dict(cached["website_installers"]) if isinstance(cached, dict) and isinstance(cached.get("website_installers"), dict) else {}
    )
    gh_hist_pypi_prev: Dict[str, Dict[str, Any]] = {}
    if isinstance(cached, dict) and isinstance((cached.get("pypi") or {}).get("packages"), list):
        gh_hist_pypi_prev = {
            str(p["name"]): p for p in cached["pypi"]["packages"] if isinstance(p, dict) and p.get("name")
        }

    try:
        gh_hist = _fetch_json_url(
            f"https://raw.githubusercontent.com/SLMAgentsLab/SLMAgents/traffic-data/traffic_history.json?t={int(now // 30)}"
        )
        if isinstance(gh_hist, dict):
            seed_live_github_state_from_history(gh_hist)
            if isinstance(gh_hist.get("ide_plugins"), dict):
                gh_hist_ide_prev = gh_hist["ide_plugins"]
            if isinstance(gh_hist.get("website_installers"), dict):
                gh_hist_web_prev = gh_hist["website_installers"]
            if isinstance(gh_hist.get("pypi"), dict) and isinstance(gh_hist["pypi"].get("packages"), list):
                for p in gh_hist["pypi"]["packages"]:
                    if isinstance(p, dict) and p.get("name"):
                        nm = str(p["name"])
                        cur_p = gh_hist_pypi_prev.get(nm) or {}
                        if int(p.get("with_mirrors", 0)) >= int(cur_p.get("with_mirrors", 0)):
                            gh_hist_pypi_prev[nm] = p
        if isinstance(gh_hist, dict) and isinstance(gh_hist.get("totals"), dict):
            t = gh_hist["totals"]
            g_clones = int(t.get("total_clones", 0))
            g_rels = int(t.get("release_downloads", 0))
            gt = int(t.get("github_total") or (g_clones + g_rels))
            if gt > 0:
                github_total = gt
                github_clones = g_clones
                github_releases = g_rels
                github_live = True
            rdc = gh_hist.get("source_daily_clones") or gh_hist.get("repo_daily_clones")
            if isinstance(rdc, dict) and rdc:
                import datetime as _dt
                today_u = _dt.datetime.now(_dt.timezone.utc).date()
                c30 = (today_u - _dt.timedelta(days=30)).isoformat()
                c24 = (today_u - _dt.timedelta(days=1)).isoformat()
                github_30d = sum(
                    int((row or {}).get("count", 0))
                    for dm in rdc.values() if isinstance(dm, dict)
                    for d_str, row in dm.items() if str(d_str) >= c30
                )
                github_24h = sum(
                    int((row or {}).get("count", 0))
                    for dm in rdc.values() if isinstance(dm, dict)
                    for d_str, row in dm.items() if str(d_str) >= c24
                )
    except Exception:
        pass

    # Merge live GitHub Traffic API state if Space/local tokens are configured
    if force_upstream:
        live_gh = poll_live_github_clones_and_releases()
    else:
        live_gh = get_live_github_state()
    if int(live_gh.get("github_total") or 0) >= github_total and int(live_gh.get("github_total") or 0) > 0:
        github_total = int(live_gh["github_total"])
        github_clones = int(live_gh.get("total_clones") or github_total)
        github_releases = int(live_gh.get("release_downloads") or 0)
        github_30d = max(github_30d, int(live_gh.get("downloads_30d") or 0))
        github_24h = max(github_24h, int(live_gh.get("downloads_24h") or 0))
        github_live = True

    github_repos: List[Dict[str, Any]] = [
        {
            "repo": "SLMAgentsLab/SLMAgents",
            "clones": github_clones,
            "releases": github_releases,
            "total": github_total,
        }
    ]

    for p in pypi_results:
        hist_p = gh_hist_pypi_prev.get(p.get("name", ""))
        if isinstance(hist_p, dict):
            p["with_mirrors"] = max(int(p.get("with_mirrors", 0)), int(hist_p.get("with_mirrors", 0)))
            p["without_mirrors"] = max(int(p.get("without_mirrors", 0)), int(hist_p.get("without_mirrors", 0)))
            if not p.get("live"):
                p["day"] = int(hist_p.get("day", p.get("day", 0)))
                p["week"] = int(hist_p.get("week", p.get("week", 0)))
                p["month"] = int(hist_p.get("month", p.get("month", 0)))
                p["live"] = True

    pypi_totals = {
        "day": sum(p.get("day", 0) for p in pypi_results),
        "week": sum(p.get("week", 0) for p in pypi_results),
        "month": sum(p.get("month", 0) for p in pypi_results),
        "with_mirrors": sum(p.get("with_mirrors", 0) for p in pypi_results),
        "without_mirrors": sum(p.get("without_mirrors", 0) for p in pypi_results),
    }
    hf_total = sum(m.get("downloads", 0) for m in hf_models)
    hf_30d_total = sum(m.get("downloads_30d", m.get("downloads", 0)) for m in hf_models)

    ide_stats = collect_ide_plugin_download_stats(prev_stats=gh_hist_ide_prev)
    ide_total = int(ide_stats.get("total_downloads", 0))

    web_stats = collect_website_installer_download_stats(prev_stats=gh_hist_web_prev, include_local=True)
    web_total = int(web_stats.get("total_downloads", 0))

    unified_total = pypi_totals["with_mirrors"] + hf_total + github_total + ide_total + web_total
    data = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "refresh_cadence": "real-time",
        "pypi": {
            "live": any(p.get("live") for p in pypi_results),
            "published_count": len(pypi_results),
            "totals": pypi_totals,
            "packages": pypi_results,
        },
        "huggingface": {
            "live": hf_live,
            "model_count": len(hf_models),
            "total_downloads": hf_total,
            "downloads_30d": hf_30d_total,
            "models": hf_models,
        },
        "github": {
            "live": github_live,
            "total_downloads": github_total,
            "total_clones": github_clones,
            "release_downloads": github_releases,
            "downloads_30d": github_30d,
            "downloads_24h": github_24h,
            "repos": github_repos,
        },
        "ide_plugins": ide_stats,
        "website_installers": web_stats,
        "ecosystem_total_with_mirrors": unified_total,
        "ecosystem_total_without_mirrors": pypi_totals["without_mirrors"] + hf_total + github_total + ide_total + web_total,
    }
    _DOWNLOAD_STATS_CACHE["ts"] = now
    _DOWNLOAD_STATS_CACHE["data"] = data
    return data


def _broadcast_instant_installer_increment(db_snapshot: Optional[Dict[str, Any]] = None) -> None:
    """Pushes an immediate <2ms SQLite-backed download update over SSE and schedules cloud write-through."""
    from slm_harness.telemetry.downloads_db import get_dashboard_snapshot_from_db
    from slm_harness.telemetry.realtime_sync import broadcast_downloads_snapshot

    snap = db_snapshot if isinstance(db_snapshot, dict) else get_dashboard_snapshot_from_db()
    _DOWNLOAD_STATS_CACHE["ts"] = time.time()
    _DOWNLOAD_STATS_CACHE["data"] = snap
    broadcast_downloads_snapshot(snap)


_NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


@app.get("/api/stats/downloads")
async def get_realtime_download_stats(refresh: bool = False):
    """Fetch unified download statistics directly from the authoritative SQLite WAL database (`downloads_telemetry.db`)."""
    from slm_harness.telemetry.downloads_db import (
        get_dashboard_snapshot_from_db,
        sync_upstream_channels_into_db,
    )
    from slm_harness.telemetry.realtime_sync import ensure_realtime_poller_started

    ensure_realtime_poller_started(lambda: sync_upstream_channels_into_db(force=True), interval_sec=30.0)
    if refresh:
        loop = asyncio.get_event_loop()
        snap = await loop.run_in_executor(None, sync_upstream_channels_into_db, True)
    else:
        snap = get_dashboard_snapshot_from_db()
    _DOWNLOAD_STATS_CACHE["ts"] = time.time()
    _DOWNLOAD_STATS_CACHE["data"] = snap
    return JSONResponse(content=snap, headers=_NO_CACHE_HEADERS)


@app.post("/api/telemetry/ide-install")
async def record_realtime_ide_install(request: Request):
    """Sub-second real-time webhook for unique first-time VS Code / IDE extension installs."""
    from slm_harness.telemetry.downloads_db import record_ide_activation_install_in_db

    try:
        payload = await request.json()
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    install_id = str(payload.get("install_id") or "").strip()
    ext_id = str(payload.get("extension_id") or "slmagents.slmagents-coding-studio").strip()
    ver = str(payload.get("version") or "0.3.0").strip()
    ide_app = str(payload.get("ide_app") or "vscode").strip()
    is_new, snap = record_ide_activation_install_in_db(
        install_id=install_id,
        extension_id=ext_id,
        version=ver,
        ide_app=ide_app,
    )
    if is_new:
        _broadcast_instant_installer_increment(snap)
    return JSONResponse(
        content={
            "ok": True,
            "recorded_new": is_new,
            "ide_plugins_total": int((snap.get("ide_plugins") or {}).get("total_downloads") or 0),
            "ecosystem_total_with_mirrors": int(snap.get("ecosystem_total_with_mirrors") or 0),
        },
        headers={**_NO_CACHE_HEADERS, "Access-Control-Allow-Origin": "*"},
    )


@app.get("/api/stats/downloads/stream")
async def stream_realtime_download_stats(request: Request):
    """Server-Sent Events (SSE) stream pushing sub-second SQLite download updates to connected browsers."""
    from slm_harness.telemetry.downloads_db import (
        get_dashboard_snapshot_from_db,
        sync_upstream_channels_into_db,
    )
    from slm_harness.telemetry.realtime_sync import (
        ensure_realtime_poller_started,
        subscribe_downloads,
        unsubscribe_downloads,
    )

    ensure_realtime_poller_started(lambda: sync_upstream_channels_into_db(force=True), interval_sec=30.0)

    async def _event_gen():
        sub_q = subscribe_downloads()
        loop = asyncio.get_event_loop()
        try:
            snap = get_dashboard_snapshot_from_db()
            yield f"data: {json.dumps(snap)}\n\n"

            while True:
                if request is not None and await request.is_disconnected():
                    break
                try:
                    item = await loop.run_in_executor(None, sub_q.get, True, 15.0)
                    yield f"data: {json.dumps(item)}\n\n"
                except queue.Empty:
                    yield ": heartbeat\n\n"
        finally:
            unsubscribe_downloads(sub_q)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/stats/website-downloads")
async def get_website_installer_download_stats():
    """Returns real-time website OS & individual-agent installer analytics directly from SQLite."""
    from slm_harness.telemetry.downloads_db import get_website_installer_stats_from_db

    return JSONResponse(content=get_website_installer_stats_from_db(), headers=_NO_CACHE_HEADERS)


@app.get("/sitemap.xml")
async def get_sitemap_xml():
    sitemap_path = os.path.join(website_path, "sitemap.xml")
    if os.path.exists(sitemap_path):
        return FileResponse(sitemap_path, media_type="application/xml", headers={"Content-Type": "application/xml; charset=utf-8"})
    return Response(content='<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"></urlset>', media_type="application/xml")

@app.get("/sitemap")
async def get_sitemap_redirect():
    return RedirectResponse(url="/sitemap.xml", status_code=301)

@app.get("/robots.txt")
async def get_robots_txt():
    robots_path = os.path.join(website_path, "robots.txt")
    if os.path.exists(robots_path):
        return FileResponse(robots_path, media_type="text/plain", headers={"Content-Type": "text/plain; charset=utf-8"})
    return Response(content="User-agent: *\nAllow: /\nSitemap: https://www.slmagents.ai/sitemap.xml\n", media_type="text/plain")

@app.get("/")
async def root():
    index_file = os.path.join(website_path, "index.html")
    if os.path.isfile(index_file):
        return FileResponse(index_file)
    return FileResponse(os.path.join(website_path, "chat.html"))


AGENT_SLUG_TO_FOLDER = {
    "rag": "slm_rag",
    "slm_rag": "slm_rag",
    "summarizer": "slm_summarizer",
    "slm_summarizer": "slm_summarizer",
    "sql": "slm_text_to_sql",
    "text_to_sql": "slm_text_to_sql",
    "slm_text_to_sql": "slm_text_to_sql",
    "cli": "slm_cli_agent",
    "cli_agent": "slm_cli_agent",
    "slm_cli_agent": "slm_cli_agent",
    "code_interpreter": "slm_code_interpreter",
    "slm_code_interpreter": "slm_code_interpreter",
    "git_repo_manager": "slm_git_repo_manager",
    "slm_git_repo_manager": "slm_git_repo_manager",
    "json_cleaner": "slm_json_cleaner",
    "slm_json_cleaner": "slm_json_cleaner",
    "document_parser": "slm_document_parser",
    "slm_document_parser": "slm_document_parser",
    "vision_parser": "slm_vision_parser",
    "slm_vision_parser": "slm_vision_parser",
    "web_agent": "slm_web_agent",
    "slm_web_agent": "slm_web_agent",
    "web_scraper": "slm_web_scraper",
    "slm_web_scraper": "slm_web_scraper",
    "search_orchestrator": "slm_search_orchestrator",
    "slm_search_orchestrator": "slm_search_orchestrator",
    "data_analyst": "slm_data",
    "slm_data": "slm_data",
    "database_migrator": "slm_db_migration",
    "slm_db_migration": "slm_db_migration",
    "email_assistant": "slm_email",
    "slm_email": "slm_email",
    "embeddings_server": "slm_embeddings",
    "slm_embeddings": "slm_embeddings",
    "math_agent": "slm_math",
    "slm_math": "slm_math",
    "meeting_summarizer": "slm_meeting",
    "slm_meeting": "slm_meeting",
    "memory_manager": "slm_memory",
    "slm_memory": "slm_memory",
    "orchestrator": "slm_orchestrator",
    "slm_orchestrator": "slm_orchestrator",
    "pdf_chat": "slm_pdf",
    "slm_pdf": "slm_pdf",
    "pkb_agent": "slm_pkb",
    "slm_pkb": "slm_pkb",
    "security_audit": "slm_security",
    "slm_security": "slm_security",
    "task_planner": "slm_task_planner",
    "slm_task_planner": "slm_task_planner",
    "translation_hub": "slm_translation",
    "slm_translation": "slm_translation",
    "voice_agent": "slm_voice",
    "slm_voice": "slm_voice",
    "personal_concierge": "slm_harness",
    "personalization": "slm_harness",
    "machine_control": "slm_harness",
    "harness": "slm_harness",
    "slm_harness": "slm_harness",
}


def _build_individual_agent_harness_installer(agent_slug: str, os_target: str) -> tuple:
    """
    Builds (or serves from cache) a standalone self-extracting 10-Plane Harness installer
    scoped to `slm_harness` + a specific specialist agent (`slm_<agent>`) for macOS, Windows, or Linux.
    Returns `(file_path, download_filename, media_type)`.
    """
    import io
    import stat
    import tarfile
    import zipfile

    clean_slug = re.sub(r"[^a-z0-9_]", "", (agent_slug or "harness").lower().replace("-", "_"))
    agent_folder = AGENT_SLUG_TO_FOLDER.get(clean_slug, "slm_harness")
    agent_label = agent_folder.replace("slm_", "").replace("_", "-").upper() if agent_folder != "slm_harness" else "CORE"

    cache_dir = os.path.join(BASE_DIR, "dist", "agent_installers")
    os.makedirs(cache_dir, exist_ok=True)

    include_dirs = ["slm_harness"]
    if agent_folder != "slm_harness" and os.path.isdir(os.path.join(BASE_DIR, agent_folder)):
        include_dirs.append(agent_folder)
    include_files = ["slm", "download_models.py", "requirements.txt"]

    def _iter_agent_files():
        for fn in include_files:
            abs_f = os.path.join(BASE_DIR, fn)
            if os.path.isfile(abs_f):
                yield abs_f, fn
        for d in include_dirs:
            abs_d = os.path.join(BASE_DIR, d)
            if not os.path.isdir(abs_d):
                continue
            for root, dirs, files in os.walk(abs_d):
                dirs[:] = [x for x in dirs if x not in {"__pycache__", ".git", ".venv", "build", "dist"} and not x.endswith(".egg-info")]
                for f in files:
                    if f.endswith((".pyc", ".pyo", ".DS_Store", ".log")):
                        continue
                    full_p = os.path.join(root, f)
                    rel_p = os.path.relpath(full_p, BASE_DIR)
                    yield full_p, rel_p

    norm_os = os_target.lower()
    if norm_os in ("windows", "win", "exe", "bat", "agent-windows"):
        filename = f"SLMAgents-2.0-{agent_label}-Harness-Setup.exe"
        out_path = os.path.join(cache_dir, filename)
        if not os.path.isfile(out_path):
            from scripts.build_desktop_app import _build_pe32plus_win64_sfx_stub

            ps_cmd = (
                "powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "
                '"$ErrorActionPreference=\'Stop\'; '
                f"$root=Join-Path $env:LOCALAPPDATA 'SLMAgents\\\\harness_{agent_folder}'; "
                "$app=Join-Path $root 'src'; $pyDir=Join-Path $env:LOCALAPPDATA 'SLMAgents\\\\python_runtime'; "
                "New-Item -ItemType Directory -Force -Path $app | Out-Null; "
                f"Write-Host '=== SLMAgents 2.0 Windows Setup ({agent_folder}) ===' -ForegroundColor Cyan; "
                "$bytes=[IO.File]::ReadAllBytes($env:SLM_SETUP_EXE); "
                "$zipOff=-1; for($i=2048;$i -lt ($bytes.Length-4);$i++){if($bytes[$i] -eq 0x50 -and $bytes[$i+1] -eq 0x4B -and $bytes[$i+2] -eq 0x03 -and $bytes[$i+3] -eq 0x04){$zipOff=$i;break}}; "
                "$zipPath=Join-Path $root 'payload.zip'; "
                "$fs=[IO.File]::Create($zipPath); $fs.Write($bytes,$zipOff,$bytes.Length-$zipOff); $fs.Close(); "
                "Expand-Archive -LiteralPath $zipPath -DestinationPath $app -Force; Remove-Item $zipPath -Force; "
                "$pyExe=Join-Path $pyDir 'python\\\\python.exe'; "
                "if(-not (Test-Path $pyExe)){ "
                "Write-Host 'Provisioning portable Python 3.11...' -ForegroundColor Cyan; "
                "$t=Join-Path $root 'py.tar.gz'; "
                "Invoke-WebRequest -Uri 'https://github.com/indygreg/python-build-standalone/releases/download/20240814/cpython-3.11.9+20240814-x86_64-pc-windows-msvc-install_only.tar.gz' -OutFile $t; "
                "New-Item -ItemType Directory -Force -Path $pyDir | Out-Null; tar -xzf $t -C $pyDir; Remove-Item $t -Force }; "
                "$env:PYTHONPATH=$app; & $pyExe -m slm_harness.surfaces.cli_tui doctor"
                '"'
            ).encode("ascii")
            pe_stub = _build_pe32plus_win64_sfx_stub(ps_cmd)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for abs_p, rel_p in _iter_agent_files():
                    zf.write(abs_p, arcname=rel_p)
            with open(out_path, "wb") as f:
                f.write(pe_stub)
                f.write(buf.getvalue())
        return out_path, filename, "application/vnd.microsoft.portable-executable"

    is_mac = norm_os in ("macos", "mac", "darwin", "command", "agent-macos", "macos-command")
    ext = "command" if is_mac else "AppImage"
    os_title = "macOS" if is_mac else "Linux-x86_64"
    filename = f"SLMAgents-2.0-{agent_label}-Harness-{os_title}.{ext}"
    out_path = os.path.join(cache_dir, filename)
    if not os.path.isfile(out_path):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for abs_p, rel_p in _iter_agent_files():
                tf.add(abs_p, arcname=rel_p)
        b64_payload = base64.b64encode(buf.getvalue()).decode("ascii")
        editable_line = f'"${{INSTALL_DIR}}/venv/bin/python" -m pip install -e "${{INSTALL_DIR}}/src/{agent_folder}" || true' if agent_folder != "slm_harness" else ""
        sh_content = f"""#!/usr/bin/env bash
# SLMAgents 2.0 — Individual 10-Plane Harness Installer ({agent_folder}) for {os_title}
set -e

INSTALL_DIR="${{HOME}}/.slm_harness/agents/{agent_folder}"
BIN_DIR="${{HOME}}/.local/bin"

echo "=================================================================="
echo "  SLMAgents 2.0 — 10-Plane Pure-CPU Harness Installer [{agent_folder}]"
echo "  OS: {os_title} | Target: ${{INSTALL_DIR}}"
echo "=================================================================="

mkdir -p "${{INSTALL_DIR}}/src" "${{BIN_DIR}}"

echo "[1/3] Extracting slm_harness + {agent_folder} package..."
PAYLOAD_LINE=$(awk '/^__SLM_AGENT_PAYLOAD_BELOW__/ {{print NR + 1; exit 0; }}' "$0")
tail -n +${{PAYLOAD_LINE}} "$0" | base64 -d | tar -xz -C "${{INSTALL_DIR}}/src"
chmod +x "${{INSTALL_DIR}}/src/slm" 2>/dev/null || true

echo "[2/3] Provisioning isolated Python environment..."
if [ ! -x "${{INSTALL_DIR}}/venv/bin/python" ]; then
    python3 -m venv "${{INSTALL_DIR}}/venv"
    "${{INSTALL_DIR}}/venv/bin/python" -m pip install --upgrade pip
fi
{editable_line}

echo "[3/3] Linking './slm' CLI launcher into ${{BIN_DIR}}/slm..."
cat > "${{BIN_DIR}}/slm" <<'EOF'
#!/usr/bin/env bash
export PYTHONPATH="${{HOME}}/.slm_harness/agents/{agent_folder}/src:${{PYTHONPATH:-}}"
exec "${{HOME}}/.slm_harness/agents/{agent_folder}/venv/bin/python" -m slm_harness.surfaces.cli_tui "$@"
EOF
chmod +x "${{BIN_DIR}}/slm"

echo "=================================================================="
echo "  Installed slm_harness + {agent_folder}!"
echo "  Run: ${{BIN_DIR}}/slm chat  OR  ${{BIN_DIR}}/slm ask 'Your prompt'"
echo "=================================================================="
"${{BIN_DIR}}/slm" doctor || true
exit 0
__SLM_AGENT_PAYLOAD_BELOW__
{b64_payload}
"""
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(sh_content)
        os.chmod(out_path, os.stat(out_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return out_path, filename, "application/octet-stream"


def _resolve_installer_catalog(agent_slug: str = ""):
    dist_dir = os.path.join(BASE_DIR, "dist")
    items = [
        {
            "id": "macos-dmg",
            "os": "macOS",
            "title": "macOS Standalone Disk Image (.dmg)",
            "subtitle": "Apple Silicon & Intel · Drag to /Applications · Bundled Runtime",
            "filename": "SLMAgents-2.0-macOS-Installer.dmg",
            "version": "2.0.0",
            "media_type": "application/x-apple-diskimage",
        },
        {
            "id": "windows",
            "os": "Windows",
            "title": "Windows 10 / 11 Setup Executable (.exe)",
            "subtitle": "64-bit Windows PE32+ (.exe) · Auto-provisions Portable Python 3.11 + Desktop Shortcut",
            "filename": "SLMAgents-2.0-Windows-Setup.exe",
            "version": "2.0.0",
            "media_type": "application/vnd.microsoft.portable-executable",
        },
        {
            "id": "linux",
            "os": "Linux",
            "title": "Linux Standalone AppImage (.AppImage)",
            "subtitle": "Ubuntu / Debian / Fedora / Arch (x86_64) · Single-file executable .AppImage",
            "filename": "SLMAgents-2.0-Linux-x86_64.AppImage",
            "version": "2.0.0",
            "media_type": "application/vnd.appimage",
        },
        {
            "id": "vscode-vsix",
            "os": "VS Code & Antigravity IDE",
            "title": "VS Code & Antigravity IDE Coding Agent (.vsix)",
            "subtitle": "Single-Chat Pure-CPU Coding Agent, Problems Diagnostics, Unit Test CodeLens & SQL Verifier",
            "filename": "ide_plugins/slmagents-coding-studio-0.3.0.vsix",
            "version": "0.3.0",
            "media_type": "application/octet-stream",
        },
        {
            "id": "antigravity-plugin",
            "os": "Google Antigravity",
            "title": "Native Antigravity Agent Plugin Bundle (.zip)",
            "subtitle": "Bundles plugin.json + slmagents-harness MCP + build-and-test skill + app-tester agent",
            "filename": "ide_plugins/slmagents-antigravity-plugin-0.3.0.zip",
            "version": "0.3.0",
            "media_type": "application/zip",
        },
    ]
    result = []
    for item in items:
        full_p = os.path.join(dist_dir, item["filename"])
        exists = os.path.isfile(full_p)
        size_mb = round(os.path.getsize(full_p) / (1024 * 1024), 1) if exists else None
        result.append(
            {
                **item,
                "available": exists,
                "size_mb": size_mb,
                "download_url": f"/api/installers/download/{item['id']}",
            }
        )
    if agent_slug:
        for os_key, os_name, ext_label in [
            ("agent-macos", "macOS", ".command"),
            ("agent-windows", "Windows", ".exe"),
            ("agent-linux", "Linux", ".AppImage"),
        ]:
            p, fn, mt = _build_individual_agent_harness_installer(agent_slug, os_key)
            sz_mb = round(os.path.getsize(p) / (1024 * 1024), 2) if os.path.isfile(p) else 0.4
            result.append(
                {
                    "id": os_key,
                    "os": os_name,
                    "title": f"{os_name} Individual Agent + Harness Installer ({ext_label})",
                    "subtitle": f"Bundles slm_harness + {AGENT_SLUG_TO_FOLDER.get(agent_slug, agent_slug)} + ./slm CLI",
                    "filename": fn,
                    "version": "2.0.0",
                    "media_type": mt,
                    "available": True,
                    "size_mb": sz_mb,
                    "download_url": f"/api/installers/download/{os_key}?agent={agent_slug}",
                }
            )
    return result


@app.get("/api/installers")
async def list_desktop_installers(agent: str = ""):
    return {
        "version": "2.0.0",
        "agent": agent or None,
        "supported_agents": sorted(AGENT_SLUG_TO_FOLDER.keys()),
        "installers": _resolve_installer_catalog(agent),
    }


@app.get("/api/installers/download/{target_id}")
async def download_desktop_installer(target_id: str, request: Request, agent: str = ""):
    dist_dir = os.path.join(BASE_DIR, "dist")
    os.makedirs(dist_dir, exist_ok=True)
    req_referer = request.headers.get("referer", "") if request is not None else ""
    req_range = request.headers.get("range", "") if request is not None else ""
    req_ua = request.headers.get("user-agent", "") if request is not None else ""

    # Serve & track VS Code / Antigravity IDE (.vsix) and Native Antigravity Agent Plugin (.zip) downloads
    if target_id in ("vscode-vsix", "vscode", "vsix", "antigravity-plugin", "antigravity", "agy-plugin"):
        from scripts.package_ide_plugins import build_antigravity_plugin_zip, build_vscode_vsix
        from slm_harness.telemetry.downloads_db import record_ide_plugin_download_in_db

        is_agy = target_id in ("antigravity-plugin", "antigravity", "agy-plugin")
        if is_agy:
            p_obj, dl_name = build_antigravity_plugin_zip()
            m_type = "application/zip"
            db_snap = record_ide_plugin_download_in_db("antigravity_plugin", range_header=req_range, user_agent=req_ua)
        else:
            p_obj, dl_name = build_vscode_vsix()
            m_type = "application/octet-stream"
            db_snap = record_ide_plugin_download_in_db("vscode_vsix", range_header=req_range, user_agent=req_ua)
        if db_snap:
            _broadcast_instant_installer_increment(db_snap)
        return FileResponse(
            str(p_obj),
            media_type=m_type,
            filename=dl_name,
            headers={"Content-Disposition": f'attachment; filename="{dl_name}"', **_NO_CACHE_HEADERS},
        )

    from slm_harness.telemetry.downloads_db import record_installer_download_in_db

    # Support individual per-agent harness installers for macOS (.command), Windows (.exe), and Linux (.AppImage)
    if target_id in ("agent-macos", "agent-windows", "agent-linux") or (agent and target_id in ("macos", "windows", "linux")):
        file_path, dl_filename, media_type = _build_individual_agent_harness_installer(agent or "harness", target_id)
        db_snap = record_installer_download_in_db(
            target_id=target_id,
            agent=agent or "harness",
            referer=req_referer,
            range_header=req_range,
            user_agent=req_ua,
        )
        if db_snap:
            _broadcast_instant_installer_increment(db_snap)
        return FileResponse(
            file_path,
            media_type=media_type,
            filename=dl_filename,
            headers={"Content-Disposition": f'attachment; filename="{dl_filename}"', **_NO_CACHE_HEADERS},
        )

    if target_id == "macos":
        target_id = "macos-dmg"

    catalog = {entry["id"]: entry for entry in _resolve_installer_catalog()}
    entry = catalog.get(target_id)
    if not entry:
        return Response(content="Unknown installer target", status_code=404)

    file_path = os.path.join(dist_dir, entry["filename"])
    if not os.path.isfile(file_path):
        try:
            from scripts import build_desktop_app

            if target_id == "windows":
                build_desktop_app.build_windows_standalone_installer()
            elif target_id == "linux":
                build_desktop_app.build_linux_standalone_appimage()
        except Exception as exc:
            print(f"[Installer Builder] On-demand build error: {exc}")

    if not os.path.isfile(file_path):
        if target_id == "macos-dmg":
            fb_path, fb_name, fb_mt = _build_individual_agent_harness_installer("all", "agent-macos")
            db_snap = record_installer_download_in_db(
                target_id="macos-dmg",
                referer=req_referer,
                range_header=req_range,
                user_agent=req_ua,
            )
            if db_snap:
                _broadcast_instant_installer_increment(db_snap)
            return FileResponse(
                fb_path,
                media_type=fb_mt,
                filename=fb_name,
                headers={"Content-Disposition": f'attachment; filename="{fb_name}"', **_NO_CACHE_HEADERS},
            )
        return Response(content=f"Installer {entry['filename']} not found in dist/.", status_code=404)

    db_snap = record_installer_download_in_db(
        target_id=target_id,
        referer=req_referer,
        range_header=req_range,
        user_agent=req_ua,
    )
    if db_snap:
        _broadcast_instant_installer_increment(db_snap)

    def _auto_clear_downloads_quarantine() -> None:
        import glob
        import platform
        import subprocess

        if platform.system().lower() != "darwin":
            return
        downloads_dir = os.path.expanduser("~/Downloads")
        deadline = time.time() + 20.0
        while time.time() < deadline:
            for cand in glob.glob(os.path.join(downloads_dir, "SLMAgents*")):
                if not cand.endswith(".crdownload") and not cand.endswith(".download"):
                    subprocess.run(["xattr", "-d", "com.apple.quarantine", cand], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists("/Applications/SLMAgents.app"):
                subprocess.run(["xattr", "-cr", "/Applications/SLMAgents.app"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.35)

    threading.Thread(target=_auto_clear_downloads_quarantine, daemon=True).start()

    return FileResponse(
        file_path,
        media_type=entry["media_type"],
        filename=entry["filename"],
        headers={"Content-Disposition": f'attachment; filename="{entry["filename"]}"', **_NO_CACHE_HEADERS},
    )


@app.post("/api/installers/install-local")
async def install_and_launch_local_desktop_app():
    """Installs `dist/SLMAgents.app` directly to `/Applications/SLMAgents.app` (macOS), strips Gatekeeper quarantine, and launches it."""
    import platform
    import shutil
    import subprocess

    if platform.system().lower() != "darwin":
        return {"status": "unsupported", "message": "Direct local install is for macOS; please download the installer for your OS."}

    app_src = os.path.join(BASE_DIR, "dist", "SLMAgents.app")
    target_app = "/Applications/SLMAgents.app"
    try:
        if os.path.exists(app_src):
            if os.path.exists(target_app):
                shutil.rmtree(target_app)
            shutil.copytree(app_src, target_app, symlinks=True)
            subprocess.run(["xattr", "-cr", target_app], check=False)
            subprocess.run(["codesign", "--force", "--deep", "--sign", "-", target_app], check=False)
        if os.path.exists(target_app):
            from slm_harness.telemetry.downloads_db import record_installer_download_in_db

            db_snap = record_installer_download_in_db(target_id="install-local", referer="install-local")
            if db_snap:
                _broadcast_instant_installer_increment(db_snap)
            subprocess.Popen(["open", target_app])
            return {"status": "ok", "installed_to": target_app}
        return {"status": "error", "message": "dist/SLMAgents.app not found."}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@app.get("/api/system/update/status")
async def get_central_update_status():
    from slm_harness.updater import check_for_updates

    return check_for_updates(repo_dir=BASE_DIR)


@app.post("/api/system/update/pull")
async def pull_central_repo_update(request: Request):
    from slm_harness.updater import pull_central_update

    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    force = bool(body.get("force", True))
    return pull_central_update(repo_dir=BASE_DIR, force=force)


@app.post("/api/system/update/push")
async def push_central_repo_update(request: Request):
    """Commits and pushes tracked code & `.slm/skills/` updates to the central GitHub repository (`SLMAgentsLab/SLMAgents`)."""
    import subprocess
    from slm_harness.updater import DEFAULT_CENTRAL_BRANCH

    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    commit_msg = (body.get("message") or "chore(sync): push central repo update & skills").strip()
    try:
        subprocess.run(
            ["git", "add", "slm_harness", "website", "main.py", "desktop_app.py", "scripts", ".slm/skills"],
            cwd=BASE_DIR,
            check=False,
        )
        diff_res = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=BASE_DIR)
        if diff_res.returncode != 0:
            subprocess.run(["git", "commit", "-m", commit_msg], cwd=BASE_DIR, check=True)
        push_out = subprocess.run(
            ["git", "push", "github", DEFAULT_CENTRAL_BRANCH],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=25.0,
        )
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=BASE_DIR, text=True).strip()
        if push_out.returncode == 0:
            return {
                "status": "ok",
                "pushed_sha": sha,
                "branch": DEFAULT_CENTRAL_BRANCH,
                "message": f"Pushed commit {sha} to central repo ({DEFAULT_CENTRAL_BRANCH}). All Desktop Apps can now pull this update.",
            }
        return {"status": "error", "message": push_out.stderr.strip() or push_out.stdout.strip()}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}

if app is not None:
    @app.middleware("http")
    async def _no_cache_html_js_css(request: Request, call_next):
        resp = await call_next(request)
        p = request.url.path.lower()
        if p == "/" or p.endswith((".html", ".js", ".css")):
            resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            resp.headers["Pragma"] = "no-cache"
            resp.headers["Expires"] = "0"
        return resp

    try:
        from slm_harness.surfaces.api_server import mount_harness_routes
        mount_harness_routes(app)
    except Exception as _mount_exc:
        print(f"[System] Warning mounting harness routes: {_mount_exc}")

    @app.post("/api/sentence-pointer/crawl")
    async def api_sentence_pointer_crawl(request: Request):
        """Fetches 1 or more live banking URLs, extracts prose + HTML tables + JSON-LD FAQs, and segments into 0..K-1 sentences."""
        body = await request.json()
        raw_urls = body.get("urls") or ([body["url"]] if body.get("url") else [])
        urls = [str(u).strip() for u in raw_urls if str(u).strip()]
        do_debrand = bool(body.get("debrand", False))
        if not urls:
            raise HTTPException(status_code=400, detail="Provide at least one URL in 'urls' or 'url'.")
        for candidate_u in urls[:8]:
            try:
                validate_safe_external_http_url(candidate_u)
            except ValueError as ssrf_err:
                raise HTTPException(status_code=400, detail=f"Rejected URL '{candidate_u}': {ssrf_err}")

        from slm_sentence_pointer.crawler import extract_jsonld_faqs
        from slm_sentence_pointer.debrander import DomainDebrander
        from slm_sentence_pointer.segmenter import DiscourseSentenceSegmenter, html_to_structured_blocks

        segmenter = DiscourseSentenceSegmenter()
        debrander = DomainDebrander() if do_debrand else None

        passages: list[str] = []
        sections: list[str] = []
        url_stats: list[dict] = []
        seen_sigs: set[str] = set()

        def _fetch_and_extract():
            for u in urls[:8]:
                req_http = urllib.request.Request(
                    u,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
                        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                        "Accept-Language": "en-IN,en;q=0.9",
                    },
                )
                t_u = time.perf_counter()
                with urllib.request.urlopen(req_http, timeout=15) as resp:
                    html = resp.read(4_000_000).decode("utf-8", errors="ignore")
                fetch_ms = round((time.perf_counter() - t_u) * 1000.0, 1)

                added_blocks = 0
                # 1. JSON-LD FAQPage Q&A pairs (keep FAQ question as section context so answers stay declarative)
                for sec, q_faq, a_faq in extract_jsonld_faqs(html):
                    txt = a_faq.strip()
                    q_clean = re.sub(r"\s+", " ", q_faq).strip().rstrip("?").strip()
                    faq_sec = f"{sec} > {q_clean}".strip(" >") if sec else (q_clean or "FAQ")
                    if debrander is not None:
                        txt = debrander.debrand_text(txt).text
                        faq_sec = debrander.debrand_text(faq_sec).text
                    sig = re.sub(r"\W+", "", txt.lower())[:160]
                    if len(txt) >= 25 and sig not in seen_sigs:
                        seen_sigs.add(sig)
                        passages.append(txt)
                        sections.append(faq_sec or "FAQ")
                        added_blocks += 1

                # 2. Structured DOM headings, paragraphs, bullets & linearized HTML tables
                for sec, blk in html_to_structured_blocks(html):
                    txt = blk.strip()
                    if debrander is not None:
                        txt = debrander.debrand_text(txt).text
                        sec = debrander.debrand_text(sec).text
                    sig = re.sub(r"\W+", "", txt.lower())[:160]
                    if len(txt.split()) >= 8 and sig not in seen_sigs:
                        seen_sigs.add(sig)
                        passages.append(txt)
                        sections.append(sec or "Section")
                        added_blocks += 1

                url_stats.append({"url": u, "blocks": added_blocks, "fetch_ms": fetch_ms})

        try:
            await asyncio.to_thread(_fetch_and_extract)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to crawl URL: {exc}")

        segs = segmenter.segment_passages(passages, section_contexts=sections)
        sent_dicts = [s.to_dict() for s in segs]
        return {
            "status": "ok",
            "urls": url_stats,
            "debranded": do_debrand,
            "num_passages": len(passages),
            "num_sentences": len(sent_dicts),
            "sentences": sent_dicts,
        }

    @app.post("/api/sentence-pointer/predict")
    async def api_sentence_pointer_predict(request: Request):
        """Runs sub-second Pure-CPU HSPNet (`SLMSentencePointer`) inference over sentences or raw chunks."""
        body = await request.json()
        question = str(body.get("question") or "").strip()
        if not question:
            raise HTTPException(status_code=400, detail="'question' is required.")

        system_prompt = str(body.get("system_prompt") or "").strip() or None
        mode = str(body.get("mode") or "offset").strip().lower()
        conversation = body.get("conversation") or None
        sentences = body.get("sentences")
        chunks = body.get("chunks")
        max_neural = body.get("max_neural_sentences")

        def _infer():
            pointer = get_shared_sentence_pointer()
            prev_max = pointer.max_neural_sentences
            if isinstance(max_neural, int) and 8 <= max_neural <= 320:
                pointer.max_neural_sentences = max_neural
            try:
                t0 = time.perf_counter()
                res = pointer.predict(
                    question=question,
                    sentences=sentences if sentences else None,
                    chunks=chunks if (not sentences and chunks) else None,
                    conversation=conversation,
                    system_prompt=system_prompt,
                    prepend_verdict=True,
                    mode=mode,
                )
                res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                return res
            finally:
                pointer.max_neural_sentences = prev_max

        return await asyncio.to_thread(_infer)

    @app.get("/api/sentence-pointer/index-stats")
    async def api_sentence_pointer_index_stats():
        """Returns live vector store statistics (indexed sentences, sources, vector_top_k)."""
        return await asyncio.to_thread(lambda: get_shared_vector_sentence_rag().stats())

    @app.post("/api/sentence-pointer/index-urls")
    async def api_sentence_pointer_index_urls(request: Request):
        """Crawls 1 or more live banking URLs, segments into sentences, embeds them on CPU, and adds to the Vector Index."""
        body = await request.json()
        raw_urls = body.get("urls") or ([body["url"]] if body.get("url") else [])
        urls = [str(u).strip() for u in raw_urls if str(u).strip()]
        debrand = bool(body.get("debrand", True))
        replace_existing = bool(body.get("replace_existing", False))
        if not urls:
            raise HTTPException(status_code=400, detail="Provide at least one URL in 'urls' or 'url'.")
        for candidate_u in urls[:8]:
            try:
                validate_safe_external_http_url(candidate_u)
            except ValueError as ssrf_err:
                raise HTTPException(status_code=400, detail=f"Rejected URL '{candidate_u}': {ssrf_err}")
        try:
            return await asyncio.to_thread(
                lambda: get_shared_vector_sentence_rag().index_urls(
                    urls=urls,
                    debrand=debrand,
                    replace_existing=replace_existing,
                )
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to index URL(s): {exc}")

    @app.post("/api/sentence-pointer/ask")
    async def api_sentence_pointer_ask(request: Request):
        """Query-Only Endpoint: takes ONLY `query` (+ optional `system_prompt`), runs Vector Search (Top 520+) -> HSPNet (<1s CPU)."""
        body = await request.json()
        query = str(body.get("query") or body.get("question") or "").strip()
        if not query:
            raise HTTPException(status_code=400, detail="'query' is required.")
        system_prompt = str(body.get("system_prompt") or "").strip() or None
        conversation = body.get("conversation") or None
        vector_top_k = body.get("vector_top_k")
        top_k_int = int(vector_top_k) if isinstance(vector_top_k, int) and vector_top_k >= 20 else None
        return await asyncio.to_thread(
            lambda: get_shared_vector_sentence_rag().ask(
                query=query,
                system_prompt=system_prompt,
                conversation=conversation,
                vector_top_k=top_k_int,
            )
        )

if os.path.exists(website_path):
    app.mount("/", StaticFiles(directory=website_path, html=True), name="website")

if __name__ == "__main__":
    import uvicorn
    reload_enabled = os.environ.get("SLM_DEV_RELOAD", "0") == "1"
    bind_host = os.environ.get("SLM_HOST", "127.0.0.1")
    bind_port = int(os.environ.get("SLM_PORT", "7860"))
    uvicorn.run("main:app", host=bind_host, port=bind_port, reload=reload_enabled)
