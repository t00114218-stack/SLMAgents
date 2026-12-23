"""
Project-Local Python Virtual Environment (`.venv`) Manager, Test Runner & App Launcher.

Responsibilities:
  1. Provision an isolated `<project_dir>/.venv` for any external Python project (never touching
     the SLMAgents engine `.venv`), generate `requirements.txt`, install third-party packages
     when present and online, and write `.vscode/settings.json` so VS Code selects `.venv`.
  2. Discover the true active Python project folder (walking up from `active_file` or descending
     into nested Python child projects such as `loan_calculator_app/loan_calculator_engine_app`).
  3. Normalize common conversational coding typos (`"how to run iit"` -> `"how to run it"`,
     `"pythin"` -> `"python"`, `"cerate"` -> `"create"`).
  4. Execute Python unit tests and Python applications (`app.py`, `main.py`, `server.py`, `engine.py`)
     inside `<project_dir>/.venv` and capture real runtime tracebacks for automatic code healing.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import subprocess
import sys
import time
import venv
from typing import Any, Dict, List, Optional, Set, Tuple

from ..governance.policy import is_inside_slm_engine_folder


_STDLIB_MODULES: Set[str] = set(getattr(sys, "stdlib_module_names", set())) | {
    "__future__",
    "typing_extensions",
}

_IMPORT_TO_PYPI: Dict[str, str] = {
    "bs4": "beautifulsoup4",
    "cv2": "opencv-python",
    "dotenv": "python-dotenv",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "yaml": "PyYAML",
}

_SKIP_SCAN_DIRS: Set[str] = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
}


def normalize_coding_prompt_typos(raw_query: str) -> str:
    """
    Corrects high-frequency human typing slips in coding prompts while preserving code/identifiers:
      - `how to run iit` / `fix iit` / `test iit` -> `it`
      - `pythin` / `phyton` / `pyton` -> `python`
      - `cerate` / `craete` -> `create`
      - `chanage` -> `change`
      - `cam]n` / `cna` -> `can`
    """
    text = str(raw_query or "")
    if not text or "```" in text:
        return text

    replacements: List[Tuple[str, str]] = [
        (r"\bp+y+t+h+[oi]+n+\b", "python"),
        (r"\by+t+h+[oi]+n+\b", "python"),
        (r"\bphyton\b", "python"),
        (r"\bpyhton\b", "python"),
        (r"\bpyton\b", "python"),
        (r"\bb+u+i+l+d+e?\b", "build"),
        (r"\bbiuld\b", "build"),
        (r"\bbulid\b", "build"),
        (r"\bbuils\b", "build"),
        (r"\bcerate\b", "create"),
        (r"\bcraete\b", "create"),
        (r"\bchanage\b", "change"),
        (r"\bcontionue\b", "continue"),
        (r"\bcontiue\b", "continue"),
        (r"\bconitnue\b", "continue"),
        (r"\ballready\b", "already"),
        (r"\bstartgn\b", "starting"),
        (r"\bresolvign\b", "resolving"),
        (r"\bdebuging\b", "debugging"),
        (r"\bserber\b", "server"),
        (r"\borchetrasto(?:r|=r)?\b", "orchestrator"),
        (r"\bcalculater\b", "calculator"),
        (r"\bresolbe\b", "resolve"),
        (r"\baplikation\b", "application"),
        (r"\baplication\b", "application"),
        (r"\bcam\]?n\b", "can"),
        (r"\bcna\b", "can"),
        (
            r"\b(run|running|start|starting|launch|execute|test|testing|fix|fixing|debug|open|build|check|verify|use|install|in|on|for)\s+ii+t\b",
            r"\1 it",
        ),
        (r"\bhow\s+to\s+([a-z]+)\s+ii+t\b", r"how to \1 it"),
    ]
    out = text
    for pat, repl in replacements:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return out


def venv_python_path(project_dir: str) -> str:
    """Returns expected `<project_dir>/.venv` Python interpreter path for the host OS."""
    venv_dir = os.path.join(project_dir, ".venv")
    if os.name == "nt":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def venv_activate_command(project_dir: str) -> str:
    """Returns shell activation command for `<project_dir>/.venv`."""
    if os.name == "nt":
        return ".venv\\Scripts\\activate"
    return "source .venv/bin/activate"


def folder_has_python_files(folder_dir: str, max_depth: int = 1) -> bool:
    """Returns True if `folder_dir` contains `.py` files within `max_depth` (excluding `.venv`)."""
    if not folder_dir or not os.path.isdir(folder_dir):
        return False
    base_depth = folder_dir.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(folder_dir):
        dirs[:] = [d for d in dirs if d not in _SKIP_SCAN_DIRS and not d.startswith(".")]
        cur_depth = root.rstrip(os.sep).count(os.sep) - base_depth
        if any(f.endswith(".py") for f in files):
            return True
        if cur_depth >= max_depth:
            dirs[:] = []
    return False


def resolve_best_project_dir_for_ide(
    workspace_dir: str,
    active_file: str = "",
    user_query: str = "",
    session_project_dir: str = "",
) -> str:
    """
    Resolves the exact target project directory for an IDE turn:
      1. If `active_file` sits inside an external project (e.g. `.../loan_calculator_app/loan_calculator_engine_app/tests/test_project.py`),
         walks up to find the nearest enclosing project root (`.slm_project_spec.json`, `app.py`, `server.py`, `engine.py`, `index.html`).
      2. If the query asks about Python (`python`, `.py`, `venv`, `pip`, `app.py`, `server.py`, `engine.py`, or `run` / `fix` when
         a nested Python subproject exists), descends into the nested Python child project when the parent folder only has static HTML.
    """
    norm_q = normalize_coding_prompt_typos(user_query).lower()
    wants_python = bool(
        re.search(
            r"\b(?:python|venv|virtualenv|pip|pytest|unittest|app\.py|main\.py|server\.py|engine\.py)\b|\.py\b",
            norm_q,
        )
    )
    wants_run_or_fix = bool(
        re.search(r"\b(?:run|start|launch|execute|fix|heal|repair|test|diagnose|issue|issues|error|errors)\b", norm_q)
    )

    # 1. Walk up from active_file if it is outside the SLMAgents engine repo
    if active_file:
        af_abs = os.path.abspath(os.path.expanduser(active_file))
        cur = af_abs if os.path.isdir(af_abs) else os.path.dirname(af_abs)
        for _ in range(4):
            if not cur or cur == os.path.dirname(cur) or is_inside_slm_engine_folder(cur):
                break
            markers = (".slm_project_spec.json", "app.py", "main.py", "server.py", "engine.py", "index.html")
            if os.path.isdir(cur) and any(os.path.isfile(os.path.join(cur, m)) for m in markers):
                # If user explicitly wants Python, check if `cur` has `.py` or a direct Python child
                if wants_python and not folder_has_python_files(cur, max_depth=1):
                    child_py = _find_direct_python_child_project(cur)
                    if child_py:
                        return child_py
                return cur
            cur = os.path.dirname(cur)

    # 2. Check session_project_dir or workspace_dir
    for base_cand in (session_project_dir, workspace_dir):
        if not base_cand:
            continue
        b_abs = os.path.abspath(os.path.expanduser(base_cand))
        if not os.path.isdir(b_abs) or is_inside_slm_engine_folder(b_abs):
            continue
        if (wants_python or wants_run_or_fix) and not folder_has_python_files(b_abs, max_depth=0):
            child_py = _find_direct_python_child_project(b_abs)
            if child_py and (wants_python or not os.path.isfile(os.path.join(b_abs, "index.html"))):
                return child_py
            if child_py and wants_python:
                return child_py
        return b_abs

    return workspace_dir


def _find_direct_python_child_project(parent_dir: str) -> str:
    """Finds a 1- or 2-level child project directory containing Python entry/domain files."""
    if not parent_dir or not os.path.isdir(parent_dir):
        return ""
    best: Tuple[int, float, str] = (-1, 0.0, "")
    for depth_limit in (1, 2):
        base_depth = parent_dir.rstrip(os.sep).count(os.sep)
        for root, dirs, files in os.walk(parent_dir):
            dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_SCAN_DIRS and not d.startswith(".")]
            d_now = root.rstrip(os.sep).count(os.sep) - base_depth
            if d_now > depth_limit:
                dirs[:] = []
                continue
            if root == parent_dir or is_inside_slm_engine_folder(root):
                continue
            py_files = [f for f in files if f.endswith(".py")]
            if py_files and os.path.basename(root) != "tests":
                score = len(py_files)
                for key_f in ("app.py", "main.py", "server.py", "engine.py"):
                    if key_f in files:
                        score += 10
                if ".slm_project_spec.json" in files:
                    score += 5
                try:
                    mtime = max(os.path.getmtime(os.path.join(root, f)) for f in py_files)
                except OSError:
                    mtime = 0.0
                if (score, mtime) > (best[0], best[1]):
                    best = (score, mtime, root)
        if best[2]:
            return best[2]
    return ""


def collect_external_pip_requirements(project_dir: str) -> List[str]:
    """
    Scans `.py` files in `project_dir` and existing `requirements.txt` to return sorted
    external PyPI package requirements (excluding stdlib and project-local modules).
    """
    if not project_dir or not os.path.isdir(project_dir):
        return []

    local_modules: Set[str] = {"tests"}
    py_paths: List[str] = []
    for root, dirs, files in os.walk(project_dir):
        dirs[:] = [d for d in dirs if d not in _SKIP_SCAN_DIRS and not d.startswith(".")]
        for d in dirs:
            local_modules.add(d)
        for fn in files:
            if fn.endswith(".py"):
                local_modules.add(os.path.splitext(fn)[0])
                py_paths.append(os.path.join(root, fn))

    reqs: Set[str] = set()
    req_file = os.path.join(project_dir, "requirements.txt")
    if os.path.isfile(req_file):
        try:
            with open(req_file, "r", encoding="utf-8", errors="ignore") as rf:
                for ln in rf:
                    clean = ln.split("#", 1)[0].strip()
                    if clean and not clean.startswith("-"):
                        reqs.add(clean)
        except OSError:
            pass

    for py_p in py_paths:
        try:
            with open(py_p, "r", encoding="utf-8", errors="ignore") as pf:
                tree = ast.parse(pf.read(), filename=py_p)
        except Exception:
            continue
        for node in ast.walk(tree):
            top_name = ""
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_name = alias.name.split(".")[0]
                    if top_name and top_name not in _STDLIB_MODULES and top_name not in local_modules:
                        reqs.add(_IMPORT_TO_PYPI.get(top_name, top_name))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top_name = node.module.split(".")[0]
                if top_name and top_name not in _STDLIB_MODULES and top_name not in local_modules:
                    reqs.add(_IMPORT_TO_PYPI.get(top_name, top_name))

    return sorted(reqs)


def ensure_project_python_env(
    project_dir: str,
    install_requirements: bool = True,
) -> Dict[str, Any]:
    """
    Ensures `<project_dir>/.venv` exists, writes `requirements.txt` + `.vscode/settings.json`,
    and installs external packages if present and online.
    """
    proj_abs = os.path.abspath(os.path.expanduser(project_dir or ""))
    if not proj_abs or not os.path.isdir(proj_abs):
        return {"ok": False, "error": f"Project folder not found: {proj_abs}"}
    if is_inside_slm_engine_folder(proj_abs):
        py_bin = venv_python_path(proj_abs)
        return {
            "ok": True,
            "venv_dir": os.path.join(proj_abs, ".venv"),
            "python_bin": py_bin if os.path.isfile(py_bin) else sys.executable,
            "created_now": False,
            "requirements": [],
            "installed_packages": [],
            "activate_cmd": venv_activate_command(proj_abs),
        }

    venv_dir = os.path.join(proj_abs, ".venv")
    py_bin = venv_python_path(proj_abs)
    ext_reqs = collect_external_pip_requirements(proj_abs)
    offline = os.environ.get("SLM_OFFLINE") == "1"

    # 1. Ensure requirements.txt exists so the project is a standard self-documented Python workspace
    req_path = os.path.join(proj_abs, "requirements.txt")
    if not os.path.isfile(req_path):
        try:
            with open(req_path, "w", encoding="utf-8") as wf:
                if ext_reqs:
                    wf.write("\n".join(ext_reqs) + "\n")
                else:
                    wf.write("# Python 3.11+ standard library (no external pip packages required)\n")
        except OSError:
            pass

    # 2. Create `.venv` if missing
    created_now = False
    need_pip = bool(ext_reqs and install_requirements and not offline)
    if not os.path.isfile(py_bin):
        try:
            builder = venv.EnvBuilder(
                system_site_packages=False,
                clear=False,
                symlinks=(os.name != "nt"),
                with_pip=need_pip,
            )
            builder.create(venv_dir)
            created_now = os.path.isfile(py_bin)
        except Exception:
            try:
                cmd = [sys.executable, "-m", "venv"] + ([] if need_pip else ["--without-pip"]) + [venv_dir]
                subprocess.run(cmd, cwd=proj_abs, capture_output=True, text=True, timeout=45)
                created_now = os.path.isfile(py_bin)
            except Exception as venv_exc:
                return {
                    "ok": False,
                    "venv_dir": venv_dir,
                    "python_bin": sys.executable,
                    "created_now": False,
                    "error": f"Failed creating .venv: {venv_exc}",
                }

    # 3. Install external pip dependencies if needed
    installed_packages: List[str] = []
    pip_error = ""
    if need_pip and os.path.isfile(py_bin):
        # Ensure pip exists inside .venv even if .venv was created earlier with `with_pip=False`
        chk_pip = subprocess.run([py_bin, "-m", "pip", "--version"], cwd=proj_abs, capture_output=True, text=True, timeout=10)
        if chk_pip.returncode != 0:
            subprocess.run([py_bin, "-m", "ensurepip", "--upgrade"], cwd=proj_abs, capture_output=True, text=True, timeout=45)
        pip_proc = subprocess.run(
            [py_bin, "-m", "pip", "install", "--disable-pip-version-check", "-q", *ext_reqs],
            cwd=proj_abs,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if pip_proc.returncode == 0:
            installed_packages = list(ext_reqs)
        else:
            pip_error = ((pip_proc.stderr or "") + "\n" + (pip_proc.stdout or "")).strip()[-400:]

    # 4. Configure `.vscode/settings.json` so VS Code automatically binds to `.venv`
    vscode_dir = os.path.join(proj_abs, ".vscode")
    settings_path = os.path.join(vscode_dir, "settings.json")
    try:
        os.makedirs(vscode_dir, exist_ok=True)
        existing_settings: Dict[str, Any] = {}
        if os.path.isfile(settings_path):
            with open(settings_path, "r", encoding="utf-8") as sf:
                loaded = json.load(sf)
                if isinstance(loaded, dict):
                    existing_settings = loaded
        rel_interp = "${workspaceFolder}\\.venv\\Scripts\\python.exe" if os.name == "nt" else "${workspaceFolder}/.venv/bin/python"
        changed_s = False
        if "python.defaultInterpreterPath" not in existing_settings:
            existing_settings["python.defaultInterpreterPath"] = rel_interp
            changed_s = True
        if "python.terminal.activateEnvironment" not in existing_settings:
            existing_settings["python.terminal.activateEnvironment"] = True
            changed_s = True
        if changed_s or not os.path.isfile(settings_path):
            with open(settings_path, "w", encoding="utf-8") as wf:
                json.dump(existing_settings, wf, indent=2)
    except Exception:
        pass

    return {
        "ok": os.path.isfile(py_bin),
        "venv_dir": venv_dir,
        "python_bin": py_bin if os.path.isfile(py_bin) else sys.executable,
        "created_now": created_now,
        "requirements": ext_reqs,
        "installed_packages": installed_packages,
        "pip_error": pip_error,
        "activate_cmd": venv_activate_command(proj_abs),
    }


def detect_python_entrypoint(project_dir: str) -> Dict[str, Any]:
    """
    Identifies the primary runnable Python script in `project_dir` and whether it is an HTTP web server
    (`server.py` / Flask / FastAPI / `http.server`) or a CLI/script (`app.py` / `main.py` / `engine.py`).
    """
    proj_abs = os.path.abspath(os.path.expanduser(project_dir or ""))
    if not os.path.isdir(proj_abs):
        return {"found": False, "entry_rel": "", "entry_abs": "", "kind": "none"}

    root_files = sorted(f for f in os.listdir(proj_abs) if f.endswith(".py") and not f.startswith("test_"))
    preferred = ["app.py", "main.py", "server.py", "run.py", "cli.py", "engine.py"]
    ordered = [p for p in preferred if p in root_files] + [f for f in root_files if f not in preferred]

    if not ordered:
        # Check 1-level nested Python subproject
        sub = _find_direct_python_child_project(proj_abs)
        if sub:
            sub_det = detect_python_entrypoint(sub)
            if sub_det.get("found"):
                return {**sub_det, "resolved_project_dir": sub}
        return {"found": False, "entry_rel": "", "entry_abs": "", "kind": "none", "resolved_project_dir": proj_abs}

    # Prefer `server.py` when `index.html` + `server.py` both exist (full-stack web app), else `app.py`/`main.py`
    has_html = os.path.isfile(os.path.join(proj_abs, "index.html"))
    if has_html and "server.py" in ordered:
        chosen = "server.py"
    else:
        chosen = ordered[0]

    entry_abs = os.path.join(proj_abs, chosen)
    try:
        with open(entry_abs, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
    except OSError:
        src = ""

    is_web_server = bool(
        chosen == "server.py"
        or re.search(
            r"\b(?:BaseHTTPRequestHandler|HTTPServer|ThreadingHTTPServer|Flask|FastAPI|uvicorn|wsgiref)\b",
            src,
        )
    )
    has_main_guard = bool(re.search(r'if\s+__name__\s*==\s*["\']__main__["\']\s*:', src))
    return {
        "found": True,
        "resolved_project_dir": proj_abs,
        "entry_rel": chosen,
        "entry_abs": entry_abs,
        "kind": "web_server" if is_web_server else ("engine_module" if (chosen == "engine.py" and not has_main_guard) else "cli_script"),
        "has_main_guard": has_main_guard,
        "has_html": has_html,
    }


def ensure_runnable_cli_wrapper_if_engine_only(project_dir: str) -> Optional[str]:
    """
    If a Python project only has `engine.py` (no `app.py`, `main.py`, or `server.py`), creates a
    clean `app.py` entrypoint that instantiates the Engine and runs `get_state` / CLI actions so
    `python app.py` runs immediately in `.venv`.
    """
    proj_abs = os.path.abspath(project_dir)
    if any(os.path.isfile(os.path.join(proj_abs, f)) for f in ("app.py", "main.py", "server.py", "run.py")):
        return None
    eng_path = os.path.join(proj_abs, "engine.py")
    if not os.path.isfile(eng_path):
        return None
    wrapper = (
        '"""CLI runner for engine.py inside project .venv."""\n\n'
        "import argparse\nimport inspect\nimport json\nimport engine\n\n\n"
        "def main() -> None:\n"
        "    parser = argparse.ArgumentParser(description='Run SLMAgents Python Engine')\n"
        "    parser.add_argument('--action', default='get_state', help='Action name to dispatch')\n"
        "    parser.add_argument('--payload', default='{}', help='JSON payload string')\n"
        "    args = parser.parse_args()\n"
        "    data = json.loads(args.payload) if args.payload else {}\n"
        "    data.setdefault('action', args.action)\n"
        "    inst = None\n"
        "    for _, obj in inspect.getmembers(engine, inspect.isclass):\n"
        "        if obj.__module__ == 'engine' and hasattr(obj, 'handle_action'):\n"
        "            inst = obj()\n"
        "            break\n"
        "    res = inst.handle_action(data) if inst is not None else engine.handle_action(data)\n"
        "    print(json.dumps(res, indent=2, default=str))\n\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    )
    app_p = os.path.join(proj_abs, "app.py")
    try:
        with open(app_p, "w", encoding="utf-8") as wf:
            wf.write(wrapper)
        return "app.py"
    except OSError:
        return None


def build_terminal_run_command(project_dir: str, entry_rel: str) -> str:
    """Builds the exact shell command to activate `.venv` and run `entry_rel` in VS Code Terminal."""
    if os.name == "nt":
        return f'cd /d "{project_dir}" && .venv\\Scripts\\activate && python {entry_rel}'
    return f"cd {shlex.quote(project_dir)} && source .venv/bin/activate && python {shlex.quote(entry_rel)}"


def execute_or_launch_python_app(
    project_dir: str,
    args: Optional[List[str]] = None,
    timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """
    Ensures `.venv` exists in `project_dir`, then runs or launches the Python entrypoint:
      - `web_server`: launches live server via `ManagedAppRunner` (backed by `.venv/bin/python`)
      - `cli_script` / `engine_module`: executes `<project_dir>/.venv/bin/python <entry_rel>` with
        `stdin=DEVNULL`, returning stdout, stderr, exit code, and VS Code terminal command.
    """
    det = detect_python_entrypoint(project_dir)
    if not det.get("found"):
        return {
            "ok": False,
            "found_python": False,
            "error": f"No runnable Python (.py) entrypoint found in {project_dir}.",
        }

    eff_dir = det["resolved_project_dir"]
    env_info = ensure_project_python_env(eff_dir, install_requirements=True)
    py_bin = env_info.get("python_bin") or sys.executable

    if det["kind"] == "engine_module":
        created_cli = ensure_runnable_cli_wrapper_if_engine_only(eff_dir)
        if created_cli:
            det = detect_python_entrypoint(eff_dir)

    entry_rel = det["entry_rel"]
    entry_abs = det["entry_abs"]
    term_cmd = build_terminal_run_command(eff_dir, entry_rel)

    if det["kind"] == "web_server":
        patch_server_py_auto_port_fallback(eff_dir)
        from .app_runner import get_app_runner

        rt_status = get_app_runner().start_app(eff_dir, os.path.basename(eff_dir), restart=True)
        running_ok = bool(rt_status.get("running"))
        err_txt = str(rt_status.get("error") or "")
        logs_list = rt_status.get("logs") or []
        logs_txt = "\n".join(logs_list[-18:]) if isinstance(logs_list, list) else str(logs_list)
        return {
            "ok": running_ok and not err_txt,
            "found_python": True,
            "kind": "web_server",
            "project_dir": eff_dir,
            "venv_dir": env_info.get("venv_dir", ""),
            "venv_created_now": bool(env_info.get("created_now")),
            "python_bin": py_bin,
            "entry_rel": entry_rel,
            "entry_abs": entry_abs,
            "live_server_url": str(rt_status.get("direct_url") or ""),
            "terminal_cmd": term_cmd,
            "stdout": logs_txt,
            "stderr": err_txt,
            "error": err_txt,
        }

    # CLI / standalone script execution inside `.venv`
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["VIRTUAL_ENV"] = env_info.get("venv_dir", "")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = eff_dir + (f"{os.pathsep}{prev_pp}" if prev_pp else "")

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [py_bin, entry_abs, *(args or [])],
            cwd=eff_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out_s = (proc.stdout or "").strip()
        err_s = (proc.stderr or "").strip()
        # Some CLI apps require subcommands/arguments and exit with argparse usage code 1 or 2 when invoked with no args;
        # verify `--help` if exit code in (1, 2) and `usage:` is in output!
        if proc.returncode in (1, 2) and "usage:" in (err_s + out_s).lower() and not args:
            help_proc = subprocess.run(
                [py_bin, entry_abs, "--help"],
                cwd=eff_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            if help_proc.returncode == 0:
                return {
                    "ok": True,
                    "found_python": True,
                    "kind": "cli_script",
                    "project_dir": eff_dir,
                    "venv_dir": env_info.get("venv_dir", ""),
                    "venv_created_now": bool(env_info.get("created_now")),
                    "python_bin": py_bin,
                    "entry_rel": entry_rel,
                    "entry_abs": entry_abs,
                    "live_server_url": "",
                    "terminal_cmd": term_cmd,
                    "duration_ms": dur_ms,
                    "stdout": (help_proc.stdout or out_s).strip(),
                    "stderr": "",
                    "error": "",
                }
        ok_run = proc.returncode == 0
        return {
            "ok": ok_run,
            "found_python": True,
            "kind": "cli_script",
            "project_dir": eff_dir,
            "venv_dir": env_info.get("venv_dir", ""),
            "venv_created_now": bool(env_info.get("created_now")),
            "python_bin": py_bin,
            "entry_rel": entry_rel,
            "entry_abs": entry_abs,
            "live_server_url": "",
            "terminal_cmd": term_cmd,
            "duration_ms": dur_ms,
            "returncode": proc.returncode,
            "stdout": out_s[-2000:],
            "stderr": err_s[-2000:],
            "error": "" if ok_run else (err_s or out_s or f"Exited with code {proc.returncode}")[-1200:],
        }
    except subprocess.TimeoutExpired as te:
        # Long-running event loop / server / Tkinter / interactive script that stayed alive > timeout_s without crashing
        out_part = (te.stdout.decode("utf-8", "replace") if isinstance(te.stdout, bytes) else (te.stdout or "")).strip()
        return {
            "ok": True,
            "found_python": True,
            "kind": "long_running_process",
            "project_dir": eff_dir,
            "venv_dir": env_info.get("venv_dir", ""),
            "venv_created_now": bool(env_info.get("created_now")),
            "python_bin": py_bin,
            "entry_rel": entry_rel,
            "entry_abs": entry_abs,
            "live_server_url": "",
            "terminal_cmd": term_cmd,
            "stdout": out_part or f"{entry_rel} started cleanly and stayed active — launching in VS Code Terminal.",
            "stderr": "",
            "error": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "found_python": True,
            "kind": "cli_script",
            "project_dir": eff_dir,
            "venv_dir": env_info.get("venv_dir", ""),
            "venv_created_now": bool(env_info.get("created_now")),
            "python_bin": py_bin,
            "entry_rel": entry_rel,
            "entry_abs": entry_abs,
            "live_server_url": "",
            "terminal_cmd": term_cmd,
            "stdout": "",
            "stderr": str(exc),
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Full Application Lifecycle Ops: Safe Port Killer, Auto-Port Fallback & Pip Resolver
# ---------------------------------------------------------------------------

_PROTECTED_PROCESS_MARKERS = (
    "mcp-serve",
    "cli_tui",
    "Visual Studio Code",
    "Code Helper",
    "Electron",
    "Antigravity",
    "Cursor",
    "WindowServer",
)


def _is_safe_dev_server_pid(pid: int) -> Tuple[bool, str]:
    """Verifies `pid` is an external local dev server and NEVER `mcp-serve` or the host IDE."""
    if pid <= 1 or pid in (os.getpid(), os.getppid()):
        return False, "protected_self_pid"
    if os.name == "nt":
        return True, "windows_pid"
    try:
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=3,
        )
        cmd_line = (proc.stdout or "").strip()
        if not cmd_line:
            return False, "not_running"
        for marker in _PROTECTED_PROCESS_MARKERS:
            if marker.lower() in cmd_line.lower():
                return False, f"protected:{marker}"
        return True, cmd_line
    except Exception:
        return False, "ps_check_failed"


def find_pids_listening_on_port(port: int) -> List[Tuple[int, str]]:
    """Returns `[(pid, cmd_line)]` of safe user dev-server processes listening on `port`."""
    if port <= 0 or port > 65535:
        return []
    raw_pids: List[int] = []
    try:
        if os.name == "nt":
            proc = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=4)
            for ln in (proc.stdout or "").splitlines():
                if f":{port} " in ln and "LISTENING" in ln.upper():
                    parts = ln.split()
                    if parts and parts[-1].isdigit():
                        raw_pids.append(int(parts[-1]))
        else:
            for args in (
                ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                ["lsof", "-nP", f"-i:{port}", "-t"],
            ):
                proc = subprocess.run(args, capture_output=True, text=True, timeout=4)
                if proc.returncode == 0 and (proc.stdout or "").strip():
                    for tok in proc.stdout.split():
                        if tok.strip().isdigit():
                            raw_pids.append(int(tok.strip()))
                    if raw_pids:
                        break
    except Exception:
        pass

    out: List[Tuple[int, str]] = []
    seen: Set[int] = set()
    for pid in raw_pids:
        if pid in seen:
            continue
        seen.add(pid)
        safe, cmd = _is_safe_dev_server_pid(pid)
        if safe:
            out.append((pid, cmd))
    return out


def is_tcp_port_busy(port: int, host: str = "127.0.0.1") -> bool:
    import socket

    if port <= 0 or port > 65535:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def free_ports_and_stale_project_servers(
    ports: Sequence[int] = (),
    project_dir: str = "",
    kill_all_slm_project_servers: bool = False,
) -> Dict[str, Any]:
    """
    Safely stops running dev servers on `ports` and/or stale `SLMAgents_Projects` server processes,
    never touching `mcp-serve` or the host IDE.
    """
    import signal

    killed: List[Dict[str, Any]] = []
    stopped_managed: List[str] = []

    # 1. Stop ManagedAppRunner child processes matching `project_dir` or `ports`
    try:
        from .app_runner import get_app_runner

        runner = get_app_runner()
        with runner._lock:
            tracked_items = list(runner._apps.items())
        norm_proj = os.path.realpath(os.path.abspath(project_dir)) if project_dir and os.path.isdir(project_dir) else ""
        port_set = {int(p) for p in ports if int(p) > 0}
        for app_dir, st in tracked_items:
            if (
                kill_all_slm_project_servers
                or (norm_proj and os.path.realpath(app_dir) == norm_proj)
                or (st.port and st.port in port_set)
            ):
                runner.stop_app(app_dir)
                stopped_managed.append(f"{os.path.basename(app_dir)} (port {st.port})")
    except Exception:
        pass

    # 2. Terminate OS listeners on requested ports
    target_ports = sorted({int(p) for p in ports if 0 < int(p) <= 65535})
    for port in target_ports:
        for pid, cmd in find_pids_listening_on_port(port):
            try:
                sig_term = getattr(signal, "SIGTERM", 15)
                os.kill(pid, sig_term)
                killed.append({"pid": pid, "port": port, "command": cmd[:140]})
            except OSError:
                pass

    # 3. Also clean up stale `server.py` / `app_runner --serve` processes inside `SLMAgents_Projects` when asked
    if kill_all_slm_project_servers and os.name != "nt":
        try:
            proc = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=4)
            for ln in (proc.stdout or "").splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                parts = ln_s.split(None, 1)
                if len(parts) != 2 or not parts[0].isdigit():
                    continue
                pid_c, cmd_c = int(parts[0]), parts[1]
                if (
                    ("SLMAgents_Projects" in cmd_c or "slm_harness.tools.app_runner --serve" in cmd_c)
                    and any(s in cmd_c for s in ("server.py", "app.py", "--serve"))
                ):
                    safe, _ = _is_safe_dev_server_pid(pid_c)
                    if safe and not any(k["pid"] == pid_c for k in killed):
                        try:
                            os.kill(pid_c, getattr(signal, "SIGTERM", 15))
                            killed.append({"pid": pid_c, "port": 0, "command": cmd_c[:140]})
                        except OSError:
                            pass
        except Exception:
            pass

    if killed:
        time.sleep(0.35)
        for item in killed:
            p_no = int(item["port"])
            pid_no = int(item["pid"])
            if p_no > 0 and is_tcp_port_busy(p_no):
                try:
                    os.kill(pid_no, getattr(signal, "SIGKILL", 9))
                except OSError:
                    pass
        time.sleep(0.15)

    freed_ports = [p for p in target_ports if not is_tcp_port_busy(p)]
    still_busy = [p for p in target_ports if is_tcp_port_busy(p)]
    return {
        "ok": True,
        "killed_processes": killed,
        "stopped_managed": stopped_managed,
        "freed_ports": freed_ports,
        "still_busy_ports": still_busy,
    }


def patch_server_py_auto_port_fallback(project_dir: str) -> bool:
    """
    Upgrades `<project_dir>/server.py` so running `python server.py` in a terminal automatically
    falls back to the next open TCP port (`8001`, `8002`, ...) instead of crashing with
    `OSError: [Errno 48] Address already in use` when port 8000 is occupied!
    """
    srv_path = os.path.join(os.path.abspath(project_dir or ""), "server.py")
    if not os.path.isfile(srv_path) or is_inside_slm_engine_folder(srv_path):
        return False
    try:
        with open(srv_path, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
    except OSError:
        return False

    if "_bind_with_port_fallback" in src or "Address already in use" in src:
        return False

    # Match common `srv = ThreadingAppServer(('127.0.0.1', args.port), AppHTTPHandler)` / `httpd = ...` patterns
    pat = re.compile(
        r"^(\s*)(srv|httpd|server)\s*=\s*(ThreadingAppServer|HTTPServer)\(\s*\(([^,]+),\s*([A-Za-z0-9_.]+)\)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
        re.MULTILINE,
    )
    m = pat.search(src)
    if not m:
        return False

    indent, var_nm, srv_cls, host_expr, port_expr, hnd_cls = (
        m.group(1),
        m.group(2),
        m.group(3),
        m.group(4).strip(),
        m.group(5).strip(),
        m.group(6).strip(),
    )
    replacement = "\n".join([
        f"{indent}{var_nm} = None",
        f"{indent}_chosen_port = int({port_expr})",
        f"{indent}for _cand_port in [_chosen_port, *range(max(8001, _chosen_port + 1), max(8001, _chosen_port + 1) + 25), 0]:",
        f"{indent}    try:",
        f"{indent}        {var_nm} = {srv_cls}(({host_expr}, _cand_port), {hnd_cls})",
        f"{indent}        _actual_port = {var_nm}.server_address[1]",
        f"{indent}        if _actual_port != _chosen_port:",
        f"{indent}            print(f'[SLMAgents] Port {{_chosen_port}} is in use — switched to http://127.0.0.1:{{_actual_port}}', flush=True)",
        f"{indent}        break",
        f"{indent}    except OSError:",
        f"{indent}        continue",
    ])
    new_src = src[: m.start()] + replacement + src[m.end() :]
    new_src = new_src.replace(f":{{{port_expr}}}", ":{_actual_port}")
    try:
        ast.parse(new_src, filename="server.py")
        with open(srv_path, "w", encoding="utf-8") as wf:
            wf.write(new_src)
        return True
    except Exception:
        return False


def install_missing_python_packages(project_dir: str, raw_modules: Sequence[str]) -> Dict[str, Any]:
    """
    Resolves missing Python module names (e.g. from `ModuleNotFoundError: No module named 'flask'`)
    to PyPI packages, records them in `requirements.txt`, bootstraps `pip` inside `<project_dir>/.venv`
    if needed, and installs them cleanly.
    """
    proj_abs = os.path.abspath(os.path.expanduser(project_dir or ""))
    if not os.path.isdir(proj_abs) or is_inside_slm_engine_folder(proj_abs):
        return {"ok": False, "installed": [], "error": "Invalid external project folder."}

    env_res = ensure_project_python_env(proj_abs, install_requirements=False)
    py_bin = env_res.get("python_bin") or sys.executable

    pkgs: List[str] = []
    for mod in raw_modules:
        clean = re.sub(r"[^A-Za-z0-9_.\-]", "", str(mod or "").split(".")[0]).strip()
        if not clean or clean in _STDLIB_MODULES or os.path.isfile(os.path.join(proj_abs, f"{clean}.py")):
            continue
        pypi_nm = _IMPORT_TO_PYPI.get(clean, clean)
        if pypi_nm not in pkgs:
            pkgs.append(pypi_nm)

    if not pkgs:
        return {"ok": True, "installed": [], "venv_dir": env_res.get("venv_dir", "")}

    # Update requirements.txt
    req_path = os.path.join(proj_abs, "requirements.txt")
    existing_lines: List[str] = []
    if os.path.isfile(req_path):
        try:
            with open(req_path, "r", encoding="utf-8", errors="ignore") as rf:
                existing_lines = [ln.rstrip() for ln in rf if ln.strip() and not ln.strip().startswith("# Python 3.11+ standard library")]
        except OSError:
            pass
    existing_lower = {ln.split("==")[0].split(">=")[0].strip().lower() for ln in existing_lines if not ln.startswith("#")}
    for pk in pkgs:
        if pk.lower() not in existing_lower:
            existing_lines.append(pk)
    try:
        with open(req_path, "w", encoding="utf-8") as wf:
            wf.write("\n".join(existing_lines) + "\n")
    except OSError:
        pass

    if os.environ.get("SLM_OFFLINE") == "1":
        return {"ok": False, "installed": [], "packages": pkgs, "error": "Offline mode enabled (SLM_OFFLINE=1)."}

    chk = subprocess.run([py_bin, "-m", "pip", "--version"], cwd=proj_abs, capture_output=True, text=True, timeout=10)
    if chk.returncode != 0:
        subprocess.run([py_bin, "-m", "ensurepip", "--upgrade"], cwd=proj_abs, capture_output=True, text=True, timeout=45)

    inst = subprocess.run(
        [py_bin, "-m", "pip", "install", "--disable-pip-version-check", "-q", *pkgs],
        cwd=proj_abs,
        capture_output=True,
        text=True,
        timeout=150,
    )
    if inst.returncode == 0:
        return {"ok": True, "installed": pkgs, "venv_dir": env_res.get("venv_dir", "")}
    err_out = ((inst.stderr or "") + "\n" + (inst.stdout or "")).strip()[-500:]
    return {"ok": False, "installed": [], "packages": pkgs, "error": err_out, "venv_dir": env_res.get("venv_dir", "")}
