"""
Managed Local Application Runtime & Live Process Runner (`ManagedAppRunner`).

Responsible for ACTUALLY running, health-checking, tailing logs from, and
stopping SLM-built or workspace applications (Python `server.py` / `app.py` /
`main.py` via stdlib `http.server`, WSGI/Flask, FastAPI/ASGI, or static+`engine.py`),
while safely enforcing `is_inside_slm_engine_folder` workspace isolation.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from functools import partial
import http.server
import importlib.machinery
import importlib.util
import inspect
import io
import json
import mimetypes
import os
import re
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
import traceback
import types
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer

from ..governance.policy import is_inside_slm_engine_folder


_DEFAULT_HEALTH_TIMEOUT_SEC = 5.5
_MAX_LOG_LINES = 180
_LOCAL_HTTP_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _is_permission_error(exc: BaseException) -> bool:
    """Returns True when socket connect/bind failed due to sandbox/OS EPERM."""
    if isinstance(exc, PermissionError):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, PermissionError):
        return True
    msg = f"{exc} {reason or ''}"
    return "Operation not permitted" in msg or "Errno 1" in msg


class _ThreadingWSGIServer(socketserver.ThreadingMixIn, WSGIServer):
    daemon_threads = True
    allow_reuse_address = True


class _QuietWSGIHandler(WSGIRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stdout.write(f"[wsgi] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _pick_free_port() -> int:
    """Allocates and verifies an available ephemeral localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _normalize_action_result(res: Any) -> Dict[str, Any]:
    if isinstance(res, dict):
        return res
    return {"status": "ok", "result": res}


def _evict_local_project_modules(proj_abs: str, mod_name: str, clean_tag: str) -> None:
    """Clears colliding project-local modules from `sys.modules` across multi-app loads."""
    local_names = {"engine", "server", "app", "main"}
    try:
        for fn in os.listdir(proj_abs):
            fp = os.path.join(proj_abs, fn)
            if fn.endswith(".py"):
                local_names.add(os.path.splitext(fn)[0])
            elif os.path.isdir(fp) and os.path.isfile(os.path.join(fp, "__init__.py")):
                local_names.add(fn)
    except OSError:
        pass
    for existing in list(sys.modules.keys()):
        if existing == mod_name or existing.startswith(f"{clean_tag}_") or existing.split(".")[0] in local_names:
            sys.modules.pop(existing, None)
            continue
        mod_obj = sys.modules.get(existing)
        mod_file = getattr(mod_obj, "__file__", None) if mod_obj else None
        if mod_file and os.path.abspath(mod_file).startswith(proj_abs + os.sep):
            sys.modules.pop(existing, None)


def discover_engine_handler(project_dir: str, mod_prefix: str = "app_runner_engine") -> Optional[Any]:
    """
    Loads `engine.py` from `project_dir` and returns either a callable `handle_action(payload)`
    method bound to the primary engine class instance or module-level `handle_action`.
    """
    engine_path = os.path.join(project_dir, "engine.py")
    if not os.path.isfile(engine_path):
        return None

    clean_tag = re.sub(r"[^A-Za-z0-9_]", "_", mod_prefix)
    mod_name = f"{clean_tag}_engine"
    proj_abs = os.path.abspath(project_dir)
    _evict_local_project_modules(proj_abs, mod_name, clean_tag)

    spec = importlib.util.spec_from_file_location(mod_name, engine_path)
    if not spec or not spec.loader:
        return None

    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    added_sys = False
    if proj_abs not in sys.path:
        sys.path.insert(0, proj_abs)
        added_sys = True
    try:
        spec.loader.exec_module(mod)
    finally:
        if added_sys and proj_abs in sys.path:
            try:
                sys.path.remove(proj_abs)
            except ValueError:
                pass

    candidates: List[Tuple[int, str, Any]] = []
    for attr_name, attr_obj in inspect.getmembers(mod, inspect.isclass):
        if getattr(attr_obj, "__module__", "") != mod_name:
            continue
        if callable(getattr(attr_obj, "handle_action", None)):
            prio = 0 if attr_name.lower().endswith(("engine", "service", "controller", "app")) else 1
            candidates.append((prio, attr_name, attr_obj))
    candidates.sort(key=lambda item: (item[0], item[1]))

    for _, _, cls_obj in candidates:
        try:
            inst = cls_obj()
        except TypeError:
            try:
                inst = cls_obj(proj_abs)
            except Exception:
                continue
        fn = getattr(inst, "handle_action", None)
        if callable(fn):
            return fn

    mod_fn = getattr(mod, "handle_action", None)
    if callable(mod_fn):
        return mod_fn
    return None


def _install_flask_compat_if_missing() -> None:
    """
    Injects a lightweight pure-stdlib WSGI-compatible `flask` module into `sys.modules`
    ONLY when `flask` is not installed in the Python environment, enabling SLM-generated
    Flask apps to run natively without external pip failures.
    """
    if "flask" in sys.modules:
        return
    try:
        if importlib.util.find_spec("flask") is not None:
            return
    except (ValueError, Exception):
        if "flask" in sys.modules:
            return

    flask_mod = types.ModuleType("flask")
    flask_mod.__spec__ = importlib.machinery.ModuleSpec("flask", loader=None)
    _local_req = threading.local()

    class _RequestProxy:
        def _current(self) -> Dict[str, Any]:
            return getattr(_local_req, "ctx", None) or {}

        @property
        def method(self) -> str:
            return str(self._current().get("method") or "GET")

        @property
        def path(self) -> str:
            return str(self._current().get("path") or "/")

        @property
        def args(self) -> Dict[str, str]:
            qs = str(self._current().get("query_string") or "")
            parsed = urllib.parse.parse_qs(qs, keep_blank_values=True)
            return {k: (v[0] if v else "") for k, v in parsed.items()}

        @property
        def headers(self) -> Dict[str, str]:
            return dict(self._current().get("headers") or {})

        @property
        def data(self) -> bytes:
            return bytes(self._current().get("body") or b"")

        @property
        def form(self) -> Dict[str, str]:
            ctype = str(self.headers.get("Content-Type") or "")
            if "x-www-form-urlencoded" in ctype.lower():
                parsed = urllib.parse.parse_qs(self.data.decode("utf-8", errors="replace"))
                return {k: (v[0] if v else "") for k, v in parsed.items()}
            return {}

        @property
        def files(self) -> Dict[str, Any]:
            return {}

        def get_json(self, force: bool = False, silent: bool = False) -> Any:
            cached = self._current().get("_parsed_json")
            if cached is not None:
                return cached
            raw = self.data.decode("utf-8", errors="replace").strip()
            if not raw:
                return None if not force else {}
            try:
                val = json.loads(raw)
                self._current()["_parsed_json"] = val
                return val
            except Exception:
                if silent:
                    return None
                return None

    request = _RequestProxy()

    class Response:
        def __init__(
            self,
            response: Any = b"",
            status: int = 200,
            headers: Optional[Dict[str, str]] = None,
            mimetype: str = "text/html",
        ) -> None:
            if isinstance(response, bytes):
                self.body = response
            elif isinstance(response, str):
                self.body = response.encode("utf-8")
            else:
                self.body = json.dumps(response).encode("utf-8")
            self.status = int(status)
            self.headers = dict(headers or {})
            if "Content-Type" not in self.headers:
                self.headers["Content-Type"] = (
                    f"{mimetype}; charset=utf-8"
                    if mimetype.startswith("text/") or mimetype == "application/json"
                    else mimetype
                )

    def jsonify(*args: Any, **kwargs: Any) -> Response:
        if args and kwargs:
            payload: Any = dict(kwargs)
            if isinstance(args[0], dict):
                payload.update(args[0])
        elif len(args) == 1:
            payload = args[0]
        elif args:
            payload = list(args)
        else:
            payload = kwargs
        return Response(
            response=json.dumps(payload, default=str),
            status=200,
            mimetype="application/json",
        )

    def make_response(*args: Any) -> Response:
        if not args:
            return Response(b"", 200)
        first = args[0]
        status = int(args[1]) if len(args) > 1 and isinstance(args[1], int) else 200
        if isinstance(first, Response):
            if len(args) > 1 and isinstance(args[1], int):
                first.status = status
            return first
        return Response(first, status=status)

    def send_from_directory(directory: str, path: str, **_: Any) -> Response:
        base = os.path.abspath(directory)
        clean = (path or "").lstrip("/") or "index.html"
        target = os.path.abspath(os.path.join(base, clean))
        if not target.startswith(base) or not os.path.isfile(target):
            return Response(json.dumps({"status": "error", "message": "Not found"}), status=404, mimetype="application/json")
        ctype, _ = mimetypes.guess_type(target)
        with open(target, "rb") as fh:
            return Response(fh.read(), status=200, mimetype=ctype or "application/octet-stream")

    class Flask:
        def __init__(self, import_name: str, static_folder: Optional[str] = "static", **_: Any) -> None:
            self.import_name = import_name
            self.static_folder = static_folder or "."
            self.routes: List[Tuple[str, Tuple[str, ...], Callable[..., Any]]] = []
            try:
                mod_obj = sys.modules.get(import_name)
                mod_file = getattr(mod_obj, "__file__", None) if mod_obj else None
                self.root_path = os.path.dirname(os.path.abspath(mod_file)) if mod_file else os.getcwd()
            except Exception:
                self.root_path = os.getcwd()

        def route(self, rule: str, methods: Optional[List[str]] = None, **_: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            m_tuple = tuple(m.upper() for m in (methods or ["GET"]))

            def _deco(fn: Callable[..., Any]) -> Callable[..., Any]:
                self.routes.append((rule, m_tuple, fn))
                return fn

            return _deco

        def get(self, rule: str, **kw: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            return self.route(rule, methods=["GET"], **kw)

        def post(self, rule: str, **kw: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            return self.route(rule, methods=["POST"], **kw)

        def _match_route(self, path: str, method: str) -> Tuple[Optional[Callable[..., Any]], Dict[str, str]]:
            for rule, m_tuple, fn in self.routes:
                if method.upper() not in m_tuple:
                    continue
                if rule == path:
                    return fn, {}
                if "<" in rule and ">" in rule:
                    pattern = "^" + re.sub(r"<(?:[^:>]+:)?([^>]+)>", r"(?P<\1>[^/]+)", rule) + "$"
                    m = re.match(pattern, path)
                    if m:
                        return fn, m.groupdict()
            return None, {}

        def _coerce_result(self, result: Any) -> Response:
            status = 200
            extra_headers: Dict[str, str] = {}
            payload = result
            if isinstance(result, tuple):
                payload = result[0]
                if len(result) > 1 and isinstance(result[1], int):
                    status = int(result[1])
                if len(result) > 2 and isinstance(result[2], dict):
                    extra_headers.update({str(k): str(v) for k, v in result[2].items()})
            if isinstance(payload, Response):
                resp = payload
                resp.status = status if isinstance(result, tuple) and len(result) > 1 else resp.status
                resp.headers.update(extra_headers)
                return resp
            if isinstance(payload, (dict, list)):
                resp = jsonify(payload)
                resp.status = status
                resp.headers.update(extra_headers)
                return resp
            resp = Response(payload, status=status, headers=extra_headers)
            return resp

        def wsgi_app(self, environ: Dict[str, Any], start_response: Callable[..., Any]) -> List[bytes]:
            method = str(environ.get("REQUEST_METHOD") or "GET").upper()
            path = str(environ.get("PATH_INFO") or "/")
            qs = str(environ.get("QUERY_STRING") or "")
            try:
                content_len = int(environ.get("CONTENT_LENGTH") or 0)
            except ValueError:
                content_len = 0
            wsgi_input = environ.get("wsgi.input")
            body = wsgi_input.read(content_len) if wsgi_input and content_len > 0 else b""
            hdrs: Dict[str, str] = {}
            if environ.get("CONTENT_TYPE"):
                hdrs["Content-Type"] = str(environ["CONTENT_TYPE"])
            for k, v in environ.items():
                if k.startswith("HTTP_"):
                    hdrs[k[5:].replace("_", "-").title()] = str(v)

            _local_req.ctx = {
                "method": method,
                "path": path,
                "query_string": qs,
                "headers": hdrs,
                "body": body,
            }
            try:
                if method == "OPTIONS":
                    resp = Response(b"", status=204)
                else:
                    fn, kwargs = self._match_route(path, method)
                    if fn is not None:
                        resp = self._coerce_result(fn(**kwargs))
                    elif method == "GET":
                        static_base = os.path.abspath(os.path.join(self.root_path, self.static_folder or "."))
                        rel = "index.html" if path in ("/", "") else path.lstrip("/")
                        target = os.path.abspath(os.path.join(static_base, rel))
                        if target.startswith(static_base) and os.path.isfile(target):
                            resp = send_from_directory(static_base, rel)
                        else:
                            resp = Response(json.dumps({"error": "Not found"}), status=404, mimetype="application/json")
                    else:
                        resp = Response(json.dumps({"error": "Not found"}), status=404, mimetype="application/json")
            except Exception as exc:
                resp = Response(json.dumps({"status": "error", "message": str(exc)}), status=500, mimetype="application/json")
            finally:
                _local_req.ctx = None

            resp.headers.setdefault("Access-Control-Allow-Origin", "*")
            resp.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            resp.headers.setdefault("Access-Control-Allow-Headers", "Content-Type")
            resp.headers.setdefault("Content-Length", str(len(resp.body)))
            status_map = {
                200: "200 OK",
                201: "201 Created",
                204: "204 No Content",
                400: "400 Bad Request",
                404: "404 Not Found",
                500: "500 Internal Server Error",
            }
            start_response(status_map.get(resp.status, f"{resp.status} OK"), list(resp.headers.items()))
            return [resp.body]

        def __call__(self, environ: Dict[str, Any], start_response: Callable[..., Any]) -> List[bytes]:
            return self.wsgi_app(environ, start_response)

        def run(self, host: str = "127.0.0.1", port: int = 5000, **_: Any) -> None:
            srv = _ThreadingWSGIServer((host, int(port)), self)
            srv.serve_forever()

    flask_mod.Flask = Flask  # type: ignore[attr-defined]
    flask_mod.Response = Response  # type: ignore[attr-defined]
    flask_mod.request = request  # type: ignore[attr-defined]
    flask_mod.jsonify = jsonify  # type: ignore[attr-defined]
    flask_mod.make_response = make_response  # type: ignore[attr-defined]
    flask_mod.send_from_directory = send_from_directory  # type: ignore[attr-defined]
    sys.modules["flask"] = flask_mod


def _load_server_module(project_dir: str, mod_prefix: str = "app_runner_srv") -> Tuple[Optional[types.ModuleType], str]:
    """Safely loads `server.py` (or `app.py`) from `project_dir`, installing stdlib Flask shim only if needed."""
    entry_path = ""
    for candidate in ("server.py", "app.py"):
        cand = os.path.join(project_dir, candidate)
        if os.path.isfile(cand):
            entry_path = cand
            break
    if not entry_path:
        return None, ""

    _install_flask_compat_if_missing()
    proj_abs = os.path.abspath(project_dir)
    clean_tag = re.sub(r"[^A-Za-z0-9_]", "_", mod_prefix)
    mod_name = f"{clean_tag}_srv"
    _evict_local_project_modules(proj_abs, mod_name, clean_tag)

    spec = importlib.util.spec_from_file_location(mod_name, entry_path)
    if not spec or not spec.loader:
        return None, f"Unable to create module spec for {entry_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    added_sys = False
    if proj_abs not in sys.path:
        sys.path.insert(0, proj_abs)
        added_sys = True
    try:
        spec.loader.exec_module(mod)
        return mod, ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        if added_sys and proj_abs in sys.path:
            try:
                sys.path.remove(proj_abs)
            except ValueError:
                pass


def _find_wsgi_or_asgi_app(mod: Optional[types.ModuleType]) -> Tuple[str, Any]:
    """Inspects a loaded module and returns `('asgi'|'wsgi'|'http_handler'|'none', obj)`."""
    if mod is None:
        return "none", None
    app_obj = getattr(mod, "app", None) or getattr(mod, "application", None)
    if app_obj is not None:
        cls_name = type(app_obj).__name__.lower()
        cls_mod = getattr(type(app_obj), "__module__", "").lower()
        if "fastapi" in cls_name or "starlette" in cls_name or "fastapi" in cls_mod or "starlette" in cls_mod:
            return "asgi", app_obj
        if hasattr(app_obj, "wsgi_app") or (callable(app_obj) and hasattr(app_obj, "routes")):
            return "wsgi", app_obj
        if callable(app_obj):
            return "wsgi", app_obj

    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if issubclass(obj, http.server.BaseHTTPRequestHandler) and obj is not http.server.BaseHTTPRequestHandler:
            return "http_handler", obj
    return "none", None


def _make_static_and_engine_wsgi_app(project_dir: str) -> Callable[..., List[bytes]]:
    """Creates a clean fallback WSGI server serving static files + `/api/health` + `/api/action` for `engine.py`."""
    eng_handler = discover_engine_handler(project_dir, mod_prefix=f"static_{os.path.basename(project_dir)}")
    proj_abs = os.path.abspath(project_dir)

    def _app(environ: Dict[str, Any], start_response: Callable[..., Any]) -> List[bytes]:
        method = str(environ.get("REQUEST_METHOD") or "GET").upper()
        path = str(environ.get("PATH_INFO") or "/")
        if method == "OPTIONS":
            start_response("204 No Content", [("Access-Control-Allow-Origin", "*"), ("Content-Length", "0")])
            return [b""]

        def _json(status: int, payload: Dict[str, Any]) -> List[bytes]:
            raw = json.dumps(payload, default=str).encode("utf-8")
            hdrs = [
                ("Content-Type", "application/json; charset=utf-8"),
                ("Access-Control-Allow-Origin", "*"),
                ("Content-Length", str(len(raw))),
            ]
            start_response(f"{status} {'OK' if status < 400 else 'Error'}", hdrs)
            return [raw]

        if path == "/api/health":
            return _json(200, {"status": "ok", "mode": "builtin_engine_server"})

        if path in ("/api/parse_file", "/api/upload") or path.endswith(("/parse_file", "/upload")):
            try:
                clen = int(environ.get("CONTENT_LENGTH") or 0)
            except ValueError:
                clen = 0
            raw_in = environ["wsgi.input"].read(clen).decode("utf-8", errors="replace") if clen > 0 and environ.get("wsgi.input") else "{}"
            try:
                req_json = json.loads(raw_in) if raw_in.strip() else {}
            except Exception:
                req_json = {}
            from .universal_file_ingestor import handle_builtin_file_parse_payload

            parsed_res = handle_builtin_file_parse_payload({**req_json, "action": req_json.get("action") or "parse_file"})
            return _json(200, parsed_res or {"status": "error", "message": "Invalid file payload"})

        if path in ("/api/action", "/action") or path.endswith("/action"):
            try:
                clen = int(environ.get("CONTENT_LENGTH") or 0)
            except ValueError:
                clen = 0
            raw_in = environ["wsgi.input"].read(clen).decode("utf-8", errors="replace") if clen > 0 and environ.get("wsgi.input") else "{}"
            try:
                req_json = json.loads(raw_in) if raw_in.strip() else {}
            except Exception:
                req_json = {}
            from .universal_file_ingestor import handle_builtin_file_parse_payload

            builtin_parsed = handle_builtin_file_parse_payload(req_json)
            if builtin_parsed is not None:
                return _json(200, builtin_parsed)
            if eng_handler is None:
                return _json(404, {"status": "error", "message": "No engine.py handle_action found"})
            try:
                return _json(200, _normalize_action_result(eng_handler(req_json)))
            except Exception as exc:
                return _json(500, {"status": "error", "message": str(exc)})

        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        target = os.path.abspath(os.path.join(proj_abs, rel))
        if target.startswith(proj_abs) and os.path.isfile(target):
            ctype, _ = mimetypes.guess_type(target)
            with open(target, "rb") as fh:
                data = fh.read()
            start_response(
                "200 OK",
                [
                    ("Content-Type", ctype or "application/octet-stream"),
                    ("Cache-Control", "no-store"),
                    ("Content-Length", str(len(data))),
                ],
            )
            return [data]
        return _json(404, {"status": "error", "message": f"Not found: {path}"})

    return _app


def _dispatch_wsgi_request(
    wsgi_app: Callable[..., Any],
    *,
    method: str = "GET",
    path: str = "/",
    body_bytes: bytes = b"",
    content_type: str = "application/json",
) -> Tuple[int, Dict[str, str], bytes]:
    """Executes one request cleanly against any WSGI callable completely in-process."""
    status_holder: List[str] = ["500 Internal Server Error"]
    headers_holder: Dict[str, str] = {}

    def _start_response(status_str: str, resp_headers: List[Tuple[str, str]], exc_info: Any = None) -> None:
        status_holder[0] = status_str
        for k, v in resp_headers:
            headers_holder[k.lower()] = v

    environ = {
        "REQUEST_METHOD": method.upper(),
        "PATH_INFO": path,
        "QUERY_STRING": "",
        "SERVER_NAME": "127.0.0.1",
        "SERVER_PORT": "8000",
        "SERVER_PROTOCOL": "HTTP/1.1",
        "wsgi.version": (1, 0),
        "wsgi.url_scheme": "http",
        "wsgi.input": io.BytesIO(body_bytes),
        "wsgi.errors": io.StringIO(),
        "wsgi.multithread": True,
        "wsgi.multiprocess": False,
        "wsgi.run_once": False,
        "CONTENT_LENGTH": str(len(body_bytes)),
        "CONTENT_TYPE": content_type,
    }
    chunks = list(wsgi_app(environ, _start_response))
    code = int((status_holder[0].split(" ", 1)[0] or "500"))
    return code, headers_holder, b"".join(chunks)


def _resolve_or_cache_handler_engine(handler_cls: type, shared_engine: Any = None) -> Any:
    """Resolves or caches a persistent domain engine instance for `BaseHTTPRequestHandler` subclasses."""
    if shared_engine is not None:
        return shared_engine
    existing_cached = getattr(handler_cls, "_slm_shared_engine", None)
    if existing_cached is not None:
        return existing_cached
    cls_eng = getattr(handler_cls, "engine", None)
    if cls_eng is not None and hasattr(cls_eng, "handle_action"):
        return cls_eng
    mod = sys.modules.get(getattr(handler_cls, "__module__", ""))
    if mod is not None:
        for attr in dir(mod):
            val = getattr(mod, attr, None)
            if val is not None and not isinstance(val, type) and callable(getattr(val, "handle_action", None)):
                setattr(handler_cls, "_slm_shared_engine", val)
                return val
        for attr in dir(mod):
            val = getattr(mod, attr, None)
            if isinstance(val, type) and val is not handler_cls and callable(getattr(val, "handle_action", None)):
                try:
                    inst_eng = val()
                    setattr(handler_cls, "_slm_shared_engine", inst_eng)
                    return inst_eng
                except Exception:
                    continue
    return None


def _dispatch_base_http_handler(
    handler_cls: type,
    *,
    method: str = "GET",
    path: str = "/",
    body_bytes: bytes = b"",
    shared_engine: Any = None,
) -> Tuple[int, bytes]:
    """Executes one request against a stdlib `BaseHTTPRequestHandler` subclass in-process without binding a socket."""
    raw_req = (
        f"{method.upper()} {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body_bytes)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body_bytes

    in_buf = io.BytesIO(raw_req)
    out_buf = io.BytesIO()

    class _FakeSocket:
        def makefile(self, mode: str, *_: Any, **__: Any) -> Any:
            return in_buf if "r" in mode else out_buf

        def sendall(self, data: bytes) -> None:
            out_buf.write(data)

        def close(self) -> None:
            pass

    fake_sock = _FakeSocket()
    # Suppress stderr request logging inside handler cleanly and attach persistent engine if needed
    inst = handler_cls.__new__(handler_cls)
    eng_obj = _resolve_or_cache_handler_engine(handler_cls, shared_engine=shared_engine)
    if eng_obj is not None and not hasattr(inst, "engine"):
        inst.engine = eng_obj
    inst.request = fake_sock
    inst.rfile = in_buf
    inst.wfile = out_buf
    inst.connection = fake_sock
    inst.client_address = ("127.0.0.1", 0)
    inst.server = types.SimpleNamespace(server_name="127.0.0.1", server_port=8000)
    inst.log_message = lambda *args, **kwargs: None  # type: ignore[method-assign]
    inst.setup()
    try:
        inst.handle()
    except Exception as exc:
        err_bytes = json.dumps({"status": "error", "message": str(exc)}).encode("utf-8")
        return 500, err_bytes
    finally:
        try:
            inst.finish()
        except Exception:
            pass

    raw_resp = out_buf.getvalue()
    if b"\r\n\r\n" in raw_resp:
        head, resp_body = raw_resp.split(b"\r\n\r\n", 1)
    else:
        head, resp_body = b"HTTP/1.0 500 Error", raw_resp
    first_line = head.splitlines()[0].decode("ascii", errors="replace") if head else "HTTP/1.0 500"
    parts = first_line.split()
    code = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 200
    return code, resp_body


@dataclass
class AppProcessState:
    project_dir: str
    project_slug: str
    port: int
    pid: Optional[int]
    direct_url: str
    execution_mode: str = "subprocess"
    running: bool = False
    health_ok: bool = False
    action_ok: Optional[bool] = None
    started_at: float = field(default_factory=time.time)
    proc: Optional[subprocess.Popen[str]] = None
    reader_thread: Optional[threading.Thread] = None
    logs: Deque[str] = field(default_factory=lambda: deque(maxlen=_MAX_LOG_LINES))
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        alive = bool(self.running and (self.execution_mode != "subprocess" or (self.proc is not None and self.proc.poll() is None)))
        return {
            "project_dir": self.project_dir,
            "project_slug": self.project_slug,
            "running": alive,
            "pid": self.pid,
            "port": self.port if alive and self.execution_mode == "subprocess" else None,
            "direct_url": self.direct_url if alive and self.execution_mode == "subprocess" else "",
            "execution_mode": self.execution_mode,
            "health_ok": self.health_ok,
            "action_ok": self.action_ok,
            "started_at": self.started_at,
            "logs": "\n".join(self.logs),
            "error": self.error,
        }


class ManagedAppRunner:
    """
    Singleton lifecycle manager for starting, health-probing, tailing logs, proxying
    `/api/action`, and stopping built workspace applications.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._apps: Dict[str, AppProcessState] = {}
        self._inproc_cache: Dict[str, Tuple[float, Any, Any]] = {}

    def _compute_py_mtime(self, project_dir: str) -> float:
        latest = 0.0
        try:
            for root, dirs, files in os.walk(project_dir):
                dirs[:] = [d for d in dirs if d not in {".git", ".venv", "__pycache__", "node_modules", "tests"}]
                for fn in files:
                    if fn.endswith(".py"):
                        try:
                            latest = max(latest, os.path.getmtime(os.path.join(root, fn)))
                        except OSError:
                            pass
        except OSError:
            pass
        return latest

    def _norm(self, project_dir: str) -> str:
        return os.path.realpath(os.path.abspath(os.path.expanduser(project_dir or "")))

    def _spawn_reader_thread(self, state: AppProcessState) -> None:
        proc = state.proc
        if proc is None or proc.stdout is None:
            return
        log_path = os.path.join(state.project_dir, ".slm_app_runner.log")

        def _pump() -> None:
            try:
                with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        clean = line.rstrip("\r\n")
                        state.logs.append(clean)
                        lf.write(clean + "\n")
                        lf.flush()
            except Exception:
                pass
            finally:
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except Exception:
                    pass

        t = threading.Thread(target=_pump, daemon=True, name=f"app_log_{state.project_slug}")
        state.reader_thread = t
        t.start()

    def _probe_http_endpoint(self, base_url: str) -> Tuple[bool, int, str]:
        perm_denied = False
        for suffix in ("/api/health", "/health", "/"):
            url = base_url.rstrip("/") + suffix
            try:
                req = urllib.request.Request(url, method="GET")
                with _LOCAL_HTTP_OPENER.open(req, timeout=1.0) as resp:
                    txt = resp.read(512).decode("utf-8", errors="replace")
                    if 200 <= resp.status < 400:
                        return True, int(resp.status), txt
            except urllib.error.HTTPError as he:
                if suffix == "/" and 200 <= he.code < 400:
                    return True, int(he.code), ""
            except Exception as exc:
                if _is_permission_error(exc):
                    perm_denied = True
                continue
        if perm_denied:
            return False, -1, "PERMISSION_DENIED"
        return False, 0, ""

    def _probe_in_process(self, project_dir: str, proj_slug: str) -> Tuple[bool, str, bool, Optional[bool], str, str]:
        """
        Verifies and executes `server.py` / `app.py` / `engine.py` in-process when TCP port
        binding is unavailable (e.g. restricted sandbox) or no subprocess was started.
        Returns `(ok, mode, health_ok, action_ok, logs, error)`.
        """
        logs: List[str] = []
        srv_mod, load_err = _load_server_module(project_dir, mod_prefix=f"inproc_{proj_slug}")
        if load_err:
            return False, "in_process", False, False, load_err, f"Failed loading server module: {load_err.splitlines()[-1] if load_err.splitlines() else load_err}"

        kind, obj = _find_wsgi_or_asgi_app(srv_mod)
        if kind == "wsgi" and callable(obj):
            health_ok = False
            for hpath in ("/api/health", "/health", "/"):
                code_h, _, body_h = _dispatch_wsgi_request(obj, method="GET", path=hpath)
                logs.append(f"[in-process wsgi] GET {hpath} -> {code_h} {body_h.decode('utf-8', errors='replace')[:120]}")
                if 200 <= code_h < 400:
                    health_ok = True
                    break
            code_a, _, body_a = _dispatch_wsgi_request(
                obj,
                method="POST",
                path="/api/action",
                body_bytes=b'{"action":"get_state"}',
            )
            action_ok = 200 <= code_a < 300
            logs.append(f"[in-process wsgi] POST /api/action -> {code_a} {body_a.decode('utf-8', errors='replace')[:160]}")
            if not action_ok and os.path.isfile(os.path.join(project_dir, "engine.py")):
                eng_fn = discover_engine_handler(project_dir, mod_prefix=f"inproc_eng_{proj_slug}")
                if callable(eng_fn):
                    try:
                        res_e = _normalize_action_result(eng_fn({"action": "get_state"}))
                        action_ok = res_e.get("status") != "error"
                        logs.append(f"[in-process engine fallback] -> {json.dumps(res_e)[:140]}")
                    except Exception as e_exc:
                        logs.append(f"[in-process engine fallback] note: {e_exc}")
            return health_ok, "in_process_wsgi", health_ok, action_ok, "\n".join(logs), ""

        if kind == "http_handler" and isinstance(obj, type):
            health_ok = False
            for hpath in ("/api/health", "/health", "/"):
                code_h, body_h = _dispatch_base_http_handler(obj, method="GET", path=hpath)
                logs.append(f"[in-process http] GET {hpath} -> {code_h} {body_h.decode('utf-8', errors='replace')[:120]}")
                if 200 <= code_h < 400:
                    health_ok = True
                    break
            code_a, body_a = _dispatch_base_http_handler(
                obj, method="POST", path="/api/action", body_bytes=b'{"action":"get_state"}'
            )
            action_ok = 200 <= code_a < 300
            logs.append(f"[in-process http] POST /api/action -> {code_a} {body_a.decode('utf-8', errors='replace')[:160]}")
            return health_ok, "in_process_http", health_ok, action_ok, "\n".join(logs), ""

        if kind == "asgi" and obj is not None:
            try:
                from fastapi.testclient import TestClient

                client = TestClient(obj)
                health_ok = False
                for hpath in ("/api/health", "/health", "/"):
                    r_h = client.get(hpath)
                    logs.append(f"[in-process asgi] GET {hpath} -> {r_h.status_code}")
                    if 200 <= r_h.status_code < 400:
                        health_ok = True
                        break
                r_a = client.post("/api/action", json={"action": "get_state"})
                action_ok = 200 <= r_a.status_code < 300
                logs.append(f"[in-process asgi] POST /api/action -> {r_a.status_code}")
                return health_ok, "in_process_asgi", health_ok, action_ok, "\n".join(logs), ""
            except Exception as exc:
                return False, "in_process_asgi", False, False, str(exc), str(exc)

        static_wsgi = _make_static_and_engine_wsgi_app(project_dir)
        code_h, _, body_h = _dispatch_wsgi_request(static_wsgi, method="GET", path="/api/health")
        health_ok = 200 <= code_h < 300
        action_ok = None
        if os.path.isfile(os.path.join(project_dir, "engine.py")):
            code_a, _, body_a = _dispatch_wsgi_request(
                static_wsgi, method="POST", path="/api/action", body_bytes=b'{"action":"get_state"}'
            )
            action_ok = 200 <= code_a < 300
            logs.append(f"[in-process engine] POST /api/action -> {code_a} {body_a.decode('utf-8', errors='replace')[:160]}")
        logs.insert(0, f"[in-process static+engine] GET /api/health -> {code_h}")
        return health_ok, "in_process_builtin", health_ok, action_ok, "\n".join(logs), ""

    def stop_app(self, project_dir: str) -> Dict[str, Any]:
        norm = self._norm(project_dir)
        with self._lock:
            st = self._apps.get(norm)
            if st is None:
                return {"status": "ok", "running": False, "project_dir": norm, "logs": ""}
            proc = st.proc
            st.running = False
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            st.logs.append("[runner] Stopped application process cleanly.")
            return {"status": "ok", **st.to_dict()}

    def stop_all(self) -> None:
        with self._lock:
            keys = list(self._apps.keys())
        for k in keys:
            self.stop_app(k)

    def get_status(self, project_dir: str) -> Dict[str, Any]:
        norm = self._norm(project_dir)
        with self._lock:
            st = self._apps.get(norm)
            if st is None:
                return {
                    "project_dir": norm,
                    "running": False,
                    "port": None,
                    "direct_url": "",
                    "execution_mode": "none",
                    "health_ok": False,
                    "logs": "",
                    "error": "",
                }
            return st.to_dict()

    def start_app(self, project_dir: str, project_slug: str = "", restart: bool = True) -> Dict[str, Any]:
        """
        Starts (or reuses) a live local server for `project_dir`, probes `/api/health` and `/api/action`,
        and gracefully falls back to verified in-process execution if local socket binding is restricted.
        """
        norm = self._norm(project_dir)
        if not norm or is_inside_slm_engine_folder(norm) or not os.path.isdir(norm):
            return {
                "status": "error",
                "running": False,
                "project_dir": norm,
                "error": f"Project folder unavailable or outside allowed external paths: {project_dir}",
                "logs": "",
            }

        clean_slug = re.sub(r"[^A-Za-z0-9_.\-]", "_", project_slug or os.path.basename(norm)) or "workspace"

        with self._lock:
            existing = self._apps.get(norm)
            if existing and not restart and existing.running:
                if existing.execution_mode == "subprocess" and existing.proc is not None and existing.proc.poll() is None:
                    ok_h, _, _ = self._probe_http_endpoint(existing.direct_url)
                    if ok_h:
                        return {"status": "ok", **existing.to_dict()}
                elif existing.execution_mode.startswith("in_process"):
                    return {"status": "ok", **existing.to_dict()}
            if existing and restart:
                self.stop_app(norm)

        if norm in self._apps and restart:
            self._inproc_cache.pop(norm, None)

        # 1. Pre-flight check for syntax errors before spawning subprocess
        for entry_fn in ("server.py", "app.py", "engine.py"):
            ep = os.path.join(norm, entry_fn)
            if os.path.isfile(ep):
                try:
                    with open(ep, encoding="utf-8") as fh:
                        compile(fh.read(), ep, "exec")
                except SyntaxError as syn_err:
                    err_msg = f"SyntaxError in {entry_fn} line {syn_err.lineno}: {syn_err.msg}"
                    st_err = AppProcessState(
                        project_dir=norm,
                        project_slug=clean_slug,
                        port=0,
                        pid=None,
                        direct_url="",
                        execution_mode="error",
                        running=False,
                        health_ok=False,
                        error=err_msg,
                    )
                    st_err.logs.append(err_msg)
                    with self._lock:
                        self._apps[norm] = st_err
                    return {"status": "error", **st_err.to_dict()}

        # 2. Try real live background subprocess on an ephemeral localhost port
        socket_blocked = False
        port = 0
        try:
            port = _pick_free_port()
        except OSError:
            socket_blocked = True

        if not socket_blocked and port > 0:
            repo_root = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
            env = dict(os.environ)
            prev_pp = env.get("PYTHONPATH", "")
            extra_site_paths: List[str] = []
            venv_dir = os.path.join(norm, ".venv")
            if os.path.isdir(venv_dir):
                env["VIRTUAL_ENV"] = venv_dir
                if os.name == "nt":
                    sp = os.path.join(venv_dir, "Lib", "site-packages")
                    if os.path.isdir(sp):
                        extra_site_paths.append(sp)
                else:
                    lib_dir = os.path.join(venv_dir, "lib")
                    if os.path.isdir(lib_dir):
                        for sub_py in os.listdir(lib_dir):
                            sp = os.path.join(lib_dir, sub_py, "site-packages")
                            if os.path.isdir(sp):
                                extra_site_paths.append(sp)
            pp_items = [norm, *extra_site_paths, repo_root] + ([prev_pp] if prev_pp else [])
            env["PYTHONPATH"] = os.pathsep.join(pp_items)
            env["PYTHONUNBUFFERED"] = "1"
            cmd = [sys.executable, "-u", "-m", "slm_harness.tools.app_runner", "--serve", norm, "--port", str(port)]
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=norm,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            except Exception as spawn_exc:
                proc = None
                spawn_err = str(spawn_exc)
            else:
                spawn_err = ""

            if proc is not None:
                direct_url = f"http://127.0.0.1:{port}"
                st = AppProcessState(
                    project_dir=norm,
                    project_slug=clean_slug,
                    port=port,
                    pid=proc.pid,
                    direct_url=direct_url,
                    execution_mode="subprocess",
                    running=True,
                    proc=proc,
                )
                st.logs.append(f"[runner] Launching live server for '{clean_slug}' on {direct_url} (PID {proc.pid})...")
                self._spawn_reader_thread(st)

                deadline = time.monotonic() + _DEFAULT_HEALTH_TIMEOUT_SEC
                health_ok = False
                probe_perm_denied = False
                probe_start = time.monotonic()
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    ok_h, status_c, _ = self._probe_http_endpoint(direct_url)
                    if ok_h:
                        health_ok = True
                        st.logs.append(f"[runner] Live health check passed ({status_c} OK) at {direct_url}")
                        break
                    if status_c == -1:
                        probe_perm_denied = True
                        if (time.monotonic() - probe_start) >= 0.45:
                            break
                    time.sleep(0.15)

                if health_ok and proc.poll() is None:
                    # Also verify POST /api/action round-trip against live subprocess when applicable
                    action_ok: Optional[bool] = None
                    try:
                        req_act = urllib.request.Request(
                            f"{direct_url}/api/action",
                            data=b'{"action":"get_state"}',
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with _LOCAL_HTTP_OPENER.open(req_act, timeout=1.5) as resp_a:
                            action_ok = 200 <= resp_a.status < 400
                            act_txt = resp_a.read(240).decode("utf-8", errors="replace")
                            st.logs.append(f"[runner] Live POST /api/action -> {resp_a.status}: {act_txt}")
                    except Exception as act_exc:
                        action_ok = False
                        st.logs.append(f"[runner] Action check note: {act_exc}")

                    st.health_ok = True
                    st.action_ok = action_ok
                    with self._lock:
                        self._apps[norm] = st
                    return {"status": "ok", **st.to_dict()}

                # Clean up child if still alive (e.g. sandbox EPERM on TCP client connect), then drain logs
                child_was_alive = proc.poll() is None
                if child_was_alive:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                if st.reader_thread is not None:
                    st.reader_thread.join(timeout=0.5)
                log_blob = "\n".join(st.logs)
                if "PermissionError" in log_blob or "Operation not permitted" in log_blob or (probe_perm_denied and child_was_alive):
                    socket_blocked = True
                else:
                    st.running = False
                    st.health_ok = False
                    st.error = f"Server exited before health check passed:\n{log_blob[-600:]}"
                    with self._lock:
                        self._apps[norm] = st
                    return {"status": "error", **st.to_dict()}
            elif spawn_err:
                socket_blocked = True

        # 3. Socket-restricted sandbox fallback: verified live in-process execution & proxy
        ok_inproc, mode_inproc, h_ok, act_ok, in_logs, in_err = self._probe_in_process(norm, clean_slug)
        st_in = AppProcessState(
            project_dir=norm,
            project_slug=clean_slug,
            port=0,
            pid=os.getpid(),
            direct_url="",
            execution_mode=mode_inproc,
            running=bool(ok_inproc),
            health_ok=h_ok,
            action_ok=act_ok,
            error=in_err,
        )
        for line in (in_logs or "").splitlines():
            st_in.logs.append(line)
        with self._lock:
            self._apps[norm] = st_in
        return {"status": "ok" if ok_inproc else "error", **st_in.to_dict()}

    def execute_action(self, project_dir: str, project_slug: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Executes a JSON `/api/action` call against the project:
          1. Forward to running live app subprocess if healthy;
          2. Otherwise load `engine.py` `handle_action`;
          3. Otherwise invoke `server.py` Flask/FastAPI/BaseHTTP `/api/action` handler in-process.
        Returns `None` only when the project exposes no runnable handler anywhere.
        """
        norm = self._norm(project_dir)
        clean_slug = re.sub(r"[^A-Za-z0-9_.\-]", "_", project_slug or os.path.basename(norm))

        # Built-in Universal Local-CPU File Ingestion (`action == 'parse_file'`, `'ingest_file'`, Base64 uploads)
        from .universal_file_ingestor import handle_builtin_file_parse_payload

        builtin_file_res = handle_builtin_file_parse_payload(payload or {})
        if builtin_file_res is not None:
            return builtin_file_res

        with self._lock:
            st = self._apps.get(norm)
            live_url = st.direct_url if (st and st.running and st.execution_mode == "subprocess" and st.proc and st.proc.poll() is None) else ""

        raw_body = json.dumps(payload or {}).encode("utf-8")
        if live_url:
            try:
                req = urllib.request.Request(
                    f"{live_url}/api/action",
                    data=raw_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _LOCAL_HTTP_OPENER.open(req, timeout=4.0) as resp:
                    return json.loads(resp.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as he:
                try:
                    return json.loads(he.read().decode("utf-8", errors="replace"))
                except Exception:
                    return {"status": "error", "message": f"App HTTP {he.code}: {he.reason}"}
            except Exception:
                pass

        mtime_now = self._compute_py_mtime(norm)
        with self._lock:
            cached_entry = self._inproc_cache.get(norm)
            if cached_entry and cached_entry[0] == mtime_now:
                srv_mod, eng_fn = cached_entry[1], cached_entry[2]
                load_err = ""
            else:
                srv_mod, load_err = _load_server_module(norm, mod_prefix=f"act_{clean_slug}")
                eng_fn = discover_engine_handler(norm, mod_prefix=f"act_{clean_slug}")
                if not load_err:
                    self._inproc_cache[norm] = (mtime_now, srv_mod, eng_fn)

        if not load_err and srv_mod is not None:
            kind, obj = _find_wsgi_or_asgi_app(srv_mod)
            if kind == "wsgi" and callable(obj):
                code_s, _, resp_b = _dispatch_wsgi_request(obj, method="POST", path="/api/action", body_bytes=raw_body)
                if code_s not in (404, 405, 501):
                    try:
                        return _normalize_action_result(json.loads(resp_b.decode("utf-8", errors="replace")))
                    except Exception:
                        return {"status": "error", "message": resp_b.decode("utf-8", errors="replace")}
            elif kind == "http_handler" and isinstance(obj, type):
                shared_eng = getattr(eng_fn, "__self__", None) if callable(eng_fn) else None
                code_s, resp_b = _dispatch_base_http_handler(
                    obj,
                    method="POST",
                    path="/api/action",
                    body_bytes=raw_body,
                    shared_engine=shared_eng,
                )
                if 200 <= code_s < 400:
                    try:
                        return _normalize_action_result(json.loads(resp_b.decode("utf-8", errors="replace")))
                    except Exception:
                        pass
                elif code_s not in (404, 405, 500, 501) and not callable(eng_fn):
                    return {"status": "error", "message": resp_b.decode("utf-8", errors="replace")}
            elif kind == "asgi" and obj is not None:
                try:
                    from fastapi.testclient import TestClient

                    r = TestClient(obj).post("/api/action", json=payload or {})
                    if r.status_code not in (404, 405, 501):
                        return _normalize_action_result(r.json())
                except Exception as exc:
                    return {"status": "error", "message": f"ASGI action error in {clean_slug}: {exc}"}

        if callable(eng_fn):
            try:
                return _normalize_action_result(eng_fn(payload or {}))
            except Exception as exc:
                return {"status": "error", "message": f"Action execution error in {clean_slug}: {exc}"}

        if load_err:
            return {"status": "error", "message": f"Server load error in {clean_slug}: {load_err}"}
        return None


_APP_RUNNER_SINGLETON: Optional[ManagedAppRunner] = None
_APP_RUNNER_GUARD = threading.Lock()


def get_app_runner() -> ManagedAppRunner:
    """Returns process-wide `ManagedAppRunner` singleton."""
    global _APP_RUNNER_SINGLETON
    with _APP_RUNNER_GUARD:
        if _APP_RUNNER_SINGLETON is None:
            _APP_RUNNER_SINGLETON = ManagedAppRunner()
        return _APP_RUNNER_SINGLETON


def _serve_child_main(argv: List[str]) -> int:
    """Child process entrypoint: `python -u -m slm_harness.tools.app_runner --serve <dir> --port <port>`."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)

    project_dir = os.path.abspath(args.serve)
    port = int(args.port)
    os.chdir(project_dir)

    srv_mod, load_err = _load_server_module(project_dir, mod_prefix="live_child")
    if load_err:
        sys.stderr.write(f"[app_runner] Failed loading server module in {project_dir}:\n{load_err}\n")
        sys.stderr.flush()
        return 1

    kind, obj = _find_wsgi_or_asgi_app(srv_mod)
    if kind == "asgi" and obj is not None:
        import uvicorn

        sys.stdout.write(f"[app_runner] Starting ASGI app on 127.0.0.1:{port}\n")
        sys.stdout.flush()
        uvicorn.run(obj, host="127.0.0.1", port=port, log_level="warning")
        return 0

    if kind == "wsgi" and callable(obj):
        sys.stdout.write(f"[app_runner] Starting WSGI app on 127.0.0.1:{port}\n")
        sys.stdout.flush()
        srv = _ThreadingWSGIServer(("127.0.0.1", port), _QuietWSGIHandler)
        srv.set_app(obj)
        srv.serve_forever()
        return 0

    if kind == "http_handler" and isinstance(obj, type):
        sys.stdout.write(f"[app_runner] Starting stdlib HTTPServer on 127.0.0.1:{port}\n")
        sys.stdout.flush()
        shared_child_eng = _resolve_or_cache_handler_engine(obj)
        handler_cls_to_use = obj
        if shared_child_eng is not None:
            from .universal_file_ingestor import handle_builtin_file_parse_payload

            class _FileAwareEngineProxy:
                def __init__(self, inner: Any) -> None:
                    self._inner = inner

                def handle_action(self, payload: Dict[str, Any]) -> Dict[str, Any]:
                    parsed_f = handle_builtin_file_parse_payload(payload or {})
                    if parsed_f is not None:
                        return parsed_f
                    return self._inner.handle_action(payload)

                def __getattr__(self, name: str) -> Any:
                    return getattr(self._inner, name)

            proxied_eng = _FileAwareEngineProxy(shared_child_eng)

            class _StatefulHTTPHandler(obj):  # type: ignore[valid-type,misc]
                def handle(self) -> None:
                    self.engine = proxied_eng
                    return super().handle()

            handler_cls_to_use = _StatefulHTTPHandler
        srv = _ThreadingHTTPServer(("127.0.0.1", port), handler_cls_to_use)
        srv.serve_forever()
        return 0

    # Pure static + engine.py fallback
    sys.stdout.write(f"[app_runner] Starting builtin static+engine server on 127.0.0.1:{port}\n")
    sys.stdout.flush()
    fallback_wsgi = _make_static_and_engine_wsgi_app(project_dir)
    srv = _ThreadingWSGIServer(("127.0.0.1", port), _QuietWSGIHandler)
    srv.set_app(fallback_wsgi)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(_serve_child_main(sys.argv[1:]))
