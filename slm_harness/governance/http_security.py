"""
HTTP Security, Origin/CSRF Protection, Session Token Governance & SSRF Guards for SLMAgents.

Provides defense-in-depth across three deployment modes:
  1. Public Cloud Demo (`SPACE_ID` set or `SLM_PUBLIC_DEMO=1`):
     - Disables all server-side Python/shell/OS execution and administrative/local-workspace routes.
     - Restricts CORS strictly to owned domains (no wildcard `*`).
     - Requires valid signed same-origin UI token or `SLM_API_TOKEN` bearer auth on inference POST routes.
  2. Standalone Container / Headless Server (`/.dockerenv` without `SPACE_ID`, or `SLM_REQUIRE_API_TOKEN=1`):
     - Requires `Authorization: Bearer <SLM_API_TOKEN>` (or `X-SLM-Token`) on all protected routes.
  3. Local Desktop / Developer Loopback (`127.0.0.1` / `localhost`):
     - Protects against unauthenticated local callers and browser drive-by CSRF via `HttpOnly; SameSite=Strict`
       session cookie + per-session `X-SLM-Token` header (or `0o600` `~/.slm_harness/local_api_token` bearer auth)
       + strict `Origin` and `Content-Type: application/json` validation.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import secrets
import socket
import tempfile
import threading
import time
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

DEFAULT_ALLOWED_ORIGINS: Tuple[str, ...] = (
    "https://www.slmagents.ai",
    "https://slmagents.ai",
    "https://slmagents-slm-agents.hf.space",
    "https://spcv-slm-agents.hf.space",
    "http://127.0.0.1:7860",
    "http://localhost:7860",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:8080",
    "http://localhost:8080",
)

SESSION_COOKIE_NAME = "slm_session"

_TOKEN_LOCK = threading.Lock()
_PROCESS_API_TOKEN: Optional[str] = None
_HMAC_SIGNING_KEY: bytes = secrets.token_bytes(32)

# Simple sliding-window rate limiter for public demo inference routes (IP -> timestamps)
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: Dict[str, List[float]] = {}


def _truthy(val: Optional[str]) -> bool:
    return str(val or "").strip().lower() in ("1", "true", "yes", "on")


def _falsy(val: Optional[str]) -> bool:
    return str(val or "").strip().lower() in ("0", "false", "no", "off")


def is_hosted_hf_space() -> bool:
    return bool(
        (os.environ.get("SPACE_ID") or "").strip()
        or (os.environ.get("SPACE_AUTHOR_NAME") or "").strip()
        or _truthy(os.environ.get("HF_SPACE"))
    )


def is_running_in_container() -> bool:
    return bool(
        os.path.exists("/.dockerenv")
        or os.path.exists("/run/.containerenv")
        or _truthy(os.environ.get("SLM_IN_DOCKER"))
    )


def is_public_demo_mode() -> bool:
    """
    Returns `True` when running on Hugging Face Spaces, inside a container by default,
    or whenever `SLM_PUBLIC_DEMO=1` is set. Can only be disabled explicitly with `SLM_PUBLIC_DEMO=0`
    when NOT running on a hosted Hugging Face Space.
    """
    if is_hosted_hf_space():
        return True
    raw = os.environ.get("SLM_PUBLIC_DEMO")
    if raw is not None and str(raw).strip() != "":
        return _truthy(raw)
    if _truthy(os.environ.get("SLM_DISABLE_CODE_EXECUTION")):
        return True
    return False


def is_code_execution_allowed() -> bool:
    if is_public_demo_mode() or _truthy(os.environ.get("SLM_DISABLE_CODE_EXECUTION")):
        return False
    raw = os.environ.get("SLM_ENABLE_CODE_EXECUTION")
    if raw is not None and str(raw).strip() != "":
        return _truthy(raw)
    return True


def is_shell_execution_allowed() -> bool:
    if is_public_demo_mode() or _truthy(os.environ.get("SLM_DISABLE_SHELL_EXECUTION")):
        return False
    raw = os.environ.get("SLM_ENABLE_SHELL_EXECUTION")
    if raw is not None and str(raw).strip() != "":
        return _truthy(raw)
    return True


def requires_strict_bearer_token() -> bool:
    """
    When `True`, callers cannot obtain a UI token via loopback/public browser bootstrap and MUST
    authenticate with `SLM_API_TOKEN` (used for standalone Docker deployments and headless API servers).
    """
    if _truthy(os.environ.get("SLM_REQUIRE_API_TOKEN")):
        return True
    if _falsy(os.environ.get("SLM_REQUIRE_API_TOKEN")):
        return False
    if (os.environ.get("SLM_API_TOKEN") or "").strip():
        return True
    if is_running_in_container() and not is_hosted_hf_space():
        return True
    return False


def get_allowed_cors_origins() -> List[str]:
    origins: List[str] = list(DEFAULT_ALLOWED_ORIGINS)
    extra = (os.environ.get("SLM_ALLOWED_ORIGINS") or "").strip()
    if extra:
        for item in extra.split(","):
            clean = item.strip().rstrip("/")
            if clean and clean != "*" and clean not in origins:
                origins.append(clean)
    return origins


def is_trusted_origin(origin_or_referer: str, expected_host: str = "") -> bool:
    raw = (origin_or_referer or "").strip()
    if not raw:
        return False
    if raw.lower() == "null":
        return False
    parsed = urlparse(raw)
    if not parsed.scheme or not parsed.netloc:
        return False
    normalized = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    allowed_set: Set[str] = {o.lower() for o in get_allowed_cors_origins()}
    if expected_host:
        eh = expected_host.strip().lower()
        allowed_set.add(f"http://{eh}")
        allowed_set.add(f"https://{eh}")
    # Also permit same-site Hugging Face Space parent frame referer on hosted HF Space
    if is_hosted_hf_space() and normalized == "https://huggingface.co":
        return True
    return normalized in allowed_set


def _local_token_file_path() -> str:
    base = os.path.join(os.path.expanduser("~"), ".slm_harness")
    try:
        os.makedirs(base, mode=0o700, exist_ok=True)
    except OSError:
        base = os.path.join(tempfile.gettempdir(), f"slm_harness_{os.getuid() if hasattr(os, 'getuid') else 'local'}")
        os.makedirs(base, mode=0o700, exist_ok=True)
    return os.path.join(base, "local_api_token")


def get_or_create_server_api_token() -> str:
    global _PROCESS_API_TOKEN
    with _TOKEN_LOCK:
        env_tok = (os.environ.get("SLM_API_TOKEN") or "").strip()
        if env_tok:
            _PROCESS_API_TOKEN = env_tok
            return _PROCESS_API_TOKEN
        if _PROCESS_API_TOKEN:
            return _PROCESS_API_TOKEN
        _PROCESS_API_TOKEN = secrets.token_urlsafe(32)
        if not is_hosted_hf_space():
            tok_path = _local_token_file_path()
            try:
                fd = os.open(tok_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(_PROCESS_API_TOKEN)
                try:
                    os.chmod(tok_path, 0o600)
                except OSError:
                    pass
            except OSError:
                pass
        return _PROCESS_API_TOKEN


def verify_bearer_or_header_api_token(auth_header: str, x_slm_token: str) -> bool:
    expected = get_or_create_server_api_token()
    if not expected:
        return False
    cand = ""
    raw_auth = (auth_header or "").strip()
    if raw_auth.lower().startswith("bearer "):
        cand = raw_auth[7:].strip()
    if cand and hmac.compare_digest(cand, expected):
        return True
    raw_hdr = (x_slm_token or "").strip()
    if raw_hdr and hmac.compare_digest(raw_hdr, expected):
        return True
    # Also check optional explicit SLM_ADMIN_TOKEN
    admin_tok = (os.environ.get("SLM_ADMIN_TOKEN") or "").strip()
    if admin_tok:
        if cand and hmac.compare_digest(cand, admin_tok):
            return True
        if raw_hdr and hmac.compare_digest(raw_hdr, admin_tok):
            return True
    return False


def verify_admin_token(auth_header: str, x_slm_token: str) -> bool:
    admin_tok = (os.environ.get("SLM_ADMIN_TOKEN") or "").strip()
    if not admin_tok:
        return False
    cand = ""
    raw_auth = (auth_header or "").strip()
    if raw_auth.lower().startswith("bearer "):
        cand = raw_auth[7:].strip()
    if cand and hmac.compare_digest(cand, admin_tok):
        return True
    raw_hdr = (x_slm_token or "").strip()
    if raw_hdr and hmac.compare_digest(raw_hdr, admin_tok):
        return True
    return False


def issue_browser_session_cookie(ttl_sec: int = 43200) -> str:
    exp = int(time.time()) + max(60, int(ttl_sec))
    nonce = secrets.token_urlsafe(18)
    payload = f"{exp}.{nonce}"
    sig = hmac.new(_HMAC_SIGNING_KEY, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_browser_session_cookie(cookie_val: str) -> bool:
    raw = (cookie_val or "").strip()
    parts = raw.split(".")
    if len(parts) != 3:
        return False
    exp_s, nonce, sig = parts
    if not exp_s.isdigit() or not nonce or len(sig) != 64:
        return False
    if int(exp_s) < int(time.time()):
        return False
    payload = f"{exp_s}.{nonce}"
    expected_sig = hmac.new(_HMAC_SIGNING_KEY, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected_sig)


def issue_ui_csrf_token(binding_context: str, ttl_sec: int = 7200) -> str:
    exp = int(time.time()) + max(60, int(ttl_sec))
    nonce = secrets.token_urlsafe(16)
    ctx_hash = hashlib.sha256((binding_context or "").encode("utf-8")).hexdigest()[:24]
    payload = f"ui1.{exp}.{nonce}.{ctx_hash}"
    sig = hmac.new(_HMAC_SIGNING_KEY, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_ui_csrf_token(token_val: str, binding_context: str) -> bool:
    raw = (token_val or "").strip()
    parts = raw.split(".")
    if len(parts) != 5:
        return False
    ver, exp_s, nonce, ctx_hash, sig = parts
    if ver != "ui1" or not exp_s.isdigit() or not nonce or len(sig) != 64:
        return False
    if int(exp_s) < int(time.time()):
        return False
    expected_ctx = hashlib.sha256((binding_context or "").encode("utf-8")).hexdigest()[:24]
    if not hmac.compare_digest(ctx_hash, expected_ctx):
        return False
    payload = f"{ver}.{exp_s}.{nonce}.{ctx_hash}"
    expected_sig = hmac.new(_HMAC_SIGNING_KEY, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected_sig)


def is_loopback_ip(ip_str: str) -> bool:
    val = (ip_str or "").strip()
    if val in ("127.0.0.1", "::1", "localhost", "testclient"):
        return True
    try:
        ip_obj = ipaddress.ip_address(val)
        return bool(ip_obj.is_loopback)
    except ValueError:
        return False


def check_rate_limit(client_key: str, limit: int = 40, window_sec: float = 60.0) -> bool:
    now = time.time()
    cutoff = now - window_sec
    with _RATE_LOCK:
        bucket = [t for t in _RATE_BUCKETS.get(client_key, []) if t >= cutoff]
        if len(bucket) >= limit:
            _RATE_BUCKETS[client_key] = bucket
            return False
        bucket.append(now)
        _RATE_BUCKETS[client_key] = bucket
        if len(_RATE_BUCKETS) > 4096:
            stale_keys = [k for k, ts_list in _RATE_BUCKETS.items() if not ts_list or ts_list[-1] < cutoff]
            for sk in stale_keys[:1024]:
                _RATE_BUCKETS.pop(sk, None)
        return True


def validate_safe_external_http_url(raw_url: str) -> str:
    """
    Validates that `raw_url` is an external `http://` or `https://` URL and does NOT resolve
    to loopback, RFC1918 private networks, link-local / cloud instance metadata (`169.254.169.254`),
    multicast, or reserved addresses (SSRF defense).
    """
    u = (raw_url or "").strip()
    parsed = urlparse(u)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are permitted.")
    host = (parsed.hostname or "").strip()
    if not host:
        raise ValueError("URL is missing a valid hostname.")
    low_host = host.lower()
    if low_host in ("localhost", "metadata.google.internal", "metadata", "instance-data") or low_host.endswith(".local") or low_host.endswith(".internal"):
        raise ValueError(f"Blocked internal hostname: {host}")

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"Unable to resolve hostname '{host}': {exc}") from exc

    if not infos:
        raise ValueError(f"No network addresses resolved for '{host}'.")

    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_loopback
            or ip_obj.is_private
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(f"Blocked private/internal network address for '{host}'.")
    return u
