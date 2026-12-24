import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Tuple


def _is_execution_disabled() -> bool:
    if (os.environ.get("SPACE_ID") or "").strip() or (os.environ.get("SPACE_AUTHOR_NAME") or "").strip():
        return True
    for env_key in ("SLM_PUBLIC_DEMO", "SLM_DISABLE_CODE_EXECUTION", "HF_SPACE"):
        if str(os.environ.get(env_key) or "").strip().lower() in ("1", "true", "yes", "on"):
            return True
    enable_raw = os.environ.get("SLM_ENABLE_CODE_EXECUTION")
    if enable_raw is not None and str(enable_raw).strip() != "":
        return str(enable_raw).strip().lower() in ("0", "false", "no", "off")
    return False


def _allow_root_override() -> bool:
    return str(os.environ.get("SLM_ALLOW_ROOT_SANDBOX") or "").strip().lower() in ("1", "true", "yes")


_SANDBOX_RUNNER_SOURCE = r'''
import builtins
import os
import runpy
import sys

def _boot():
    if len(sys.argv) < 3:
        sys.stderr.write("Sandbox runner missing arguments.\n")
        sys.exit(2)

    sandbox_dir = os.path.realpath(sys.argv[1])
    target_script = os.path.realpath(sys.argv[2])

    allowed_read_prefixes = [sandbox_dir]
    for candidate in (
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        getattr(sys, "base_exec_prefix", ""),
        "/usr/lib/python",
        "/usr/local/lib/python",
        "/lib",
        "/usr/lib",
        "/System/Library",
        "/Library/Frameworks/Python.framework",
        "/opt/homebrew/Cellar/python",
        "/opt/homebrew/Frameworks/Python.framework",
    ):
        if candidate:
            real_c = os.path.realpath(candidate)
            if real_c not in allowed_read_prefixes:
                allowed_read_prefixes.append(real_c)

    for sp in list(sys.path):
        if sp:
            real_sp = os.path.realpath(sp)
            if ("site-packages" in real_sp or "lib/python" in real_sp) and real_sp not in allowed_read_prefixes:
                allowed_read_prefixes.append(real_sp)

    os.chdir(sandbox_dir)
    sys.path[:] = [sandbox_dir] + [p for p in sys.path if p and os.path.realpath(p) != os.getcwd() or os.path.realpath(p) == sandbox_dir]

    _WRITE_FLAGS = (
        os.O_WRONLY
        | os.O_RDWR
        | getattr(os, "O_CREAT", 0)
        | getattr(os, "O_TRUNC", 0)
        | getattr(os, "O_APPEND", 0)
    )

    def _in_prefix(path_real: str, prefix: str) -> bool:
        return path_real == prefix or path_real.startswith(prefix + os.sep)

    def _resolve_arg(raw_path) -> str:
        if isinstance(raw_path, int):
            return ""
        if isinstance(raw_path, (bytes, bytearray)):
            try:
                raw_path = bytes(raw_path).decode("utf-8", errors="surrogateescape")
            except Exception:
                return "/"
        p_str = os.fspath(raw_path) if hasattr(os, "fspath") else str(raw_path)
        if isinstance(p_str, bytes):
            p_str = p_str.decode("utf-8", errors="surrogateescape")
        if not os.path.isabs(p_str):
            p_str = os.path.join(os.getcwd(), p_str)
        return os.path.realpath(p_str)

    _BLOCKED_NET_PREFIXES = ("socket.", "urllib.Request", "http.client.", "ftplib.", "smtplib.", "poplib.", "imaplib.", "telnetlib.", "webbrowser.")
    _BLOCKED_EXEC_EVENTS = {
        "subprocess.Popen",
        "os.system",
        "os.spawn",
        "os.posix_spawn",
        "os.fork",
        "os.forkpty",
        "os.exec",
        "os.kill",
        "os.killpg",
        "os.putenv",
        "os.unsetenv",
        "ctypes.dlopen",
        "ctypes.dlsym",
        "sys._current_frames",
    }
    _FS_MUTATE_EVENTS = {
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.mkdir",
        "os.chmod",
        "os.chown",
        "os.lchown",
        "os.truncate",
        "os.utime",
    }
    _FS_DUAL_PATH_EVENTS = {"os.rename", "os.replace", "os.link", "os.symlink"}
    _FS_READ_DIR_EVENTS = {"os.listdir", "os.scandir", "os.chdir", "glob.glob", "glob.glob/2"}

    def _audit_hook(event: str, args):
        if event.startswith(_BLOCKED_NET_PREFIXES):
            raise PermissionError(f"Sandbox security violation: network access is disabled ({event}).")
        if event in _BLOCKED_EXEC_EVENTS or event.startswith("_posixsubprocess."):
            raise PermissionError(f"Sandbox security violation: process spawning / native FFI is disabled ({event}).")

        if event == "open":
            file_arg = args[0] if len(args) > 0 else None
            mode_arg = args[1] if len(args) > 1 else None
            flags_arg = args[2] if len(args) > 2 else 0
            if isinstance(file_arg, int):
                raise PermissionError("Sandbox security violation: raw file-descriptor open is disabled.")
            real_target = _resolve_arg(file_arg)
            is_write = bool(isinstance(flags_arg, int) and (flags_arg & _WRITE_FLAGS))
            if isinstance(mode_arg, str) and any(ch in mode_arg for ch in ("w", "a", "x", "+")):
                is_write = True
            if is_write:
                if not _in_prefix(real_target, sandbox_dir):
                    raise PermissionError(f"Sandbox security violation: write outside isolated directory denied ({file_arg}).")
            else:
                if real_target in ("/dev/null", "/dev/urandom", "/dev/random"):
                    return
                if not any(_in_prefix(real_target, pref) for pref in allowed_read_prefixes):
                    raise PermissionError(f"Sandbox security violation: host file access denied ({file_arg}).")

        elif event in _FS_MUTATE_EVENTS:
            real_target = _resolve_arg(args[0])
            if not _in_prefix(real_target, sandbox_dir):
                raise PermissionError(f"Sandbox security violation: filesystem mutation outside isolated directory denied ({event}).")

        elif event in _FS_DUAL_PATH_EVENTS:
            src_real = _resolve_arg(args[0])
            dst_real = _resolve_arg(args[1])
            if not (_in_prefix(src_real, sandbox_dir) and _in_prefix(dst_real, sandbox_dir)):
                raise PermissionError(f"Sandbox security violation: cross-directory link/rename denied ({event}).")

        elif event in _FS_READ_DIR_EVENTS:
            arg0 = args[0] if args and args[0] is not None else sandbox_dir
            if isinstance(arg0, int):
                raise PermissionError("Sandbox security violation: fd directory traversal denied.")
            real_target = _resolve_arg(arg0)
            if not any(_in_prefix(real_target, pref) for pref in allowed_read_prefixes):
                raise PermissionError(f"Sandbox security violation: host directory listing denied ({arg0}).")

    sys.argv = [target_script]
    sys.addaudithook(_audit_hook)
    runpy.run_path(target_script, run_name="__main__")

if __name__ == "__main__":
    _boot()
'''


def _resolve_unprivileged_ids() -> Tuple[int, int]:
    """Finds an unprivileged `(uid, gid)` when the parent process is UID 0 so child code never runs as root."""
    try:
        import pwd

        for candidate_name in ("slmuser", "nobody"):
            try:
                pw = pwd.getpwnam(candidate_name)
                if pw.pw_uid > 0:
                    return int(pw.pw_uid), int(pw.pw_gid)
            except KeyError:
                continue
    except Exception:
        pass
    return 65534, 65534


def run_code_safely(code: str, timeout: float = 10.0, max_output_bytes: int = 65536) -> tuple[int, str, str]:
    """
    Executes Python code inside an isolated subprocess sandbox:
      - Disabled completely in public demo mode (`SLM_PUBLIC_DEMO=1` / `SPACE_ID`).
      - Refuses to execute as `root` (drops privileges if started as UID 0, or aborts if drop fails).
      - Scrubbed environment (`env` contains zero host secrets or tokens).
      - Isolated temporary directory (`-I` Python flag + CPython C-level `sys.addaudithook`
        blocking all network sockets, child processes/FFI, and host filesystem reads/writes).
      - POSIX process-group + `rlimit` CPU/memory/file-size caps.
    """
    if _is_execution_disabled():
        return (
            -1,
            "",
            "Execution Blocked: Python code execution is disabled on the public demo. Run SLMAgents locally to execute code.",
        )

    is_posix = os.name == "posix"
    running_as_root = bool(is_posix and hasattr(os, "geteuid") and os.geteuid() == 0)
    drop_uid, drop_gid = (0, 0)
    if running_as_root and not _allow_root_override():
        drop_uid, drop_gid = _resolve_unprivileged_ids()
        if drop_uid <= 0:
            return (-1, "", "Execution Blocked: refusing to execute generated Python code as root (UID 0).")

    sandbox_dir = tempfile.mkdtemp(prefix="slm_py_sbx_")
    try:
        if running_as_root and drop_uid > 0:
            os.chmod(sandbox_dir, 0o755)
            try:
                os.chown(sandbox_dir, drop_uid, drop_gid)
            except OSError:
                return (-1, "", "Execution Blocked: unable to prepare unprivileged sandbox directory from root.")
        else:
            os.chmod(sandbox_dir, 0o700)

        runner_path = os.path.join(sandbox_dir, "_slm_sandbox_runner.py")
        script_path = os.path.join(sandbox_dir, "script.py")
        with open(runner_path, "w", encoding="utf-8") as rf:
            rf.write(_SANDBOX_RUNNER_SOURCE)
        with open(script_path, "w", encoding="utf-8") as sf:
            sf.write(code or "")

        if running_as_root and drop_uid > 0:
            os.chmod(runner_path, 0o644)
            os.chmod(script_path, 0o644)

        safe_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": sandbox_dir,
            "TMPDIR": sandbox_dir,
            "TEMP": sandbox_dir,
            "TMP": sandbox_dir,
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONUNBUFFERED": "1",
        }

        is_linux = platform.system() == "Linux"
        cpu_lim = max(2, int(math.ceil(max(0.5, float(timeout)))) + 1)

        def _preexec() -> None:
            os.setsid()
            try:
                import resource

                resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim + 1))
                resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
                resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                if is_linux:
                    mem_bytes = 512 * 1024 * 1024
                    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except Exception:
                pass

            if running_as_root and not _allow_root_override():
                if hasattr(os, "setgroups"):
                    os.setgroups([])
                os.setgid(drop_gid)
                os.setuid(drop_uid)
                if os.geteuid() == 0 or os.getuid() == 0:
                    os._exit(126)

        proc = subprocess.Popen(
            [sys.executable, "-I", runner_path, sandbox_dir, script_path],
            cwd=sandbox_dir,
            env=safe_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=_preexec if is_posix else None,
        )
        try:
            out_b, err_b = proc.communicate(timeout=max(0.1, float(timeout)))
        except subprocess.TimeoutExpired:
            try:
                if is_posix:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.communicate(timeout=1.0)
            except Exception:
                pass
            return -1, "", "Execution Timeout Expired."

        stdout_s = (out_b or b"")[:max_output_bytes].decode("utf-8", errors="replace")
        stderr_s = (err_b or b"")[:max_output_bytes].decode("utf-8", errors="replace")
        return int(proc.returncode if proc.returncode is not None else -1), stdout_s, stderr_s
    finally:
        shutil.rmtree(sandbox_dir, ignore_errors=True)
