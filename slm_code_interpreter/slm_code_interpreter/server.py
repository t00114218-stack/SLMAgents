import atexit
import hmac
import http.server
import json
import os
import secrets
import socketserver
import tempfile
import threading
from urllib.parse import urlparse

from .code_interpreter import SLMCodeInterpreter
from .executor import _is_execution_disabled

PORT = 8085
MAX_BODY_BYTES = 65536
interpreter_instance = None
interpreter_lock = threading.Lock()
_SESSION_TOKEN = (os.environ.get("SLM_CODE_HELPER_TOKEN") or "").strip() or secrets.token_urlsafe(32)


def _token_file_path() -> str:
    base = os.path.join(os.path.expanduser("~"), ".slm_harness")
    try:
        os.makedirs(base, mode=0o700, exist_ok=True)
    except OSError:
        base = os.path.join(tempfile.gettempdir(), "slm_harness_local")
        os.makedirs(base, mode=0o700, exist_ok=True)
    return os.path.join(base, "code_interpreter_helper.token")


def _persist_session_token_file() -> str:
    tok_path = _token_file_path()
    fd = os.open(tok_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(_SESSION_TOKEN)
    try:
        os.chmod(tok_path, 0o600)
    except OSError:
        pass
    return tok_path


def _cleanup_session_token_file() -> None:
    try:
        p = _token_file_path()
        if os.path.exists(p):
            os.remove(p)
    except OSError:
        pass


class CodeInterpreterRequestHandler(http.server.BaseHTTPRequestHandler):
    server_Port: int = PORT

    def log_message(self, format, *args):
        pass

    def _send_json(self, status_code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def _validate_host_and_origin(self) -> tuple[bool, int, str]:
        # 1. Host header check to block DNS rebinding against 127.0.0.1
        host_hdr = (self.headers.get("Host") or "").strip().lower()
        active_port = getattr(self.server, "server_address", ("127.0.0.1", PORT))[1]
        allowed_hosts = {
            f"127.0.0.1:{active_port}",
            f"localhost:{active_port}",
            "127.0.0.1",
            "localhost",
        }
        if not host_hdr or host_hdr not in allowed_hosts:
            return False, 403, "Forbidden Host header."

        # 2. Reject browser cross-site / web-page Origin requests (blocks drive-by browser CSRF)
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site in ("cross-site", "same-site"):
            return False, 403, "Cross-site browser requests are forbidden."

        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            low_origin = origin.lower()
            allowed_origins = set()
            extra_env = (os.environ.get("SLM_CODE_HELPER_ALLOWED_ORIGINS") or "").strip()
            if extra_env:
                for item in extra_env.split(","):
                    if item.strip():
                        allowed_origins.add(item.strip().lower())
            if low_origin not in allowed_origins:
                return False, 403, "Forbidden Origin header."

        return True, 200, ""

    def _verify_session_token(self) -> bool:
        auth_hdr = (self.headers.get("Authorization") or "").strip()
        cand = ""
        if auth_hdr.lower().startswith("bearer "):
            cand = auth_hdr[7:].strip()
        if cand and hmac.compare_digest(cand, _SESSION_TOKEN):
            return True
        x_tok = (self.headers.get("X-SLM-Token") or "").strip()
        if x_tok and hmac.compare_digest(x_tok, _SESSION_TOKEN):
            return True
        return False

    def do_GET(self):
        ok, code, err = self._validate_host_and_origin()
        if not ok:
            self._send_json(code, {"error": err})
            return

        url_parsed = urlparse(self.path)
        if url_parsed.path == "/status":
            if not self._verify_session_token():
                self._send_json(401, {"error": "Unauthorized: missing or invalid session token."})
                return
            active_port = getattr(self.server, "server_address", ("127.0.0.1", PORT))[1]
            self._send_json(200, {"status": "ready", "port": active_port, "authenticated": True})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if _is_execution_disabled():
            self._send_json(403, {"error": "Local helper execution is disabled in public demo mode."})
            return

        ok, code, err = self._validate_host_and_origin()
        if not ok:
            self._send_json(code, {"error": err})
            return

        url_parsed = urlparse(self.path)
        if url_parsed.path != "/execute":
            self._send_json(404, {"error": "Not found"})
            return

        if not self._verify_session_token():
            self._send_json(401, {"error": "Unauthorized: pass Authorization: Bearer <session_token>."})
            return

        raw_ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if raw_ct != "application/json":
            self._send_json(415, {"error": "Unsupported Media Type: Content-Type must be application/json."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length."})
            return
        if content_length <= 0 or content_length > MAX_BODY_BYTES:
            self._send_json(413 if content_length > MAX_BODY_BYTES else 400, {"error": "Invalid request payload size."})
            return

        post_data = self.rfile.read(content_length)
        try:
            data = json.loads(post_data.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON root must be an object.")
            instruction = str(data.get("instruction") or "").strip()
            max_retries = max(1, min(int(data.get("max_retries", 2)), 3))
        except Exception as e:
            self._send_json(400, {"error": f"Invalid JSON payload: {e}"})
            return

        if not instruction:
            self._send_json(400, {"error": "Missing field: 'instruction'"})
            return

        global interpreter_instance
        with interpreter_lock:
            if interpreter_instance is None:
                try:
                    interpreter_instance = SLMCodeInterpreter()
                except Exception as e:
                    self._send_json(500, {"error": f"Failed to load ONNX model: {e}"})
                    return

            try:
                result = interpreter_instance.run(instruction, max_retries=max_retries)
                self._send_json(200, result)
            except Exception as e:
                self._send_json(500, {"error": f"Inference execution failed: {e}"})


def run_server(port: int = PORT):
    if _is_execution_disabled():
        raise RuntimeError("Refusing to start local Code Interpreter helper server in public demo mode.")
    tok_file = _persist_session_token_file()
    atexit.register(_cleanup_session_token_file)
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), CodeInterpreterRequestHandler) as httpd:
        print(f"[SLMCodeInterpreter] Local VS Code helper active on http://127.0.0.1:{port} (session token saved 0600 at {tok_file})")
        httpd.serve_forever()


if __name__ == "__main__":
    run_server()
