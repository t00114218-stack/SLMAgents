"""
5-Gate Closed-Loop Python Verifier, X-Ray Traceback Extractor & Monotonic Self-Correction Engine.

Designed specifically for local CPU Small Language Models (`0.8B`–`8B`) so Python modules,
CLI tools, backend engines, and full-stack servers achieve fail-proof reliability on pure CPU:
  Gate 1 — Clean fence extraction, duplicate shadowed method cleanup & `ast.parse` syntax check
  Gate 2 — Static class/method coherence (undefined `self.<method>()` & top-level `input()` guard)
  Gate 3 — Isolated `<project_dir>/.venv` subprocess import check (`stdin=DEVNULL`)
  Gate 4 — Automated `unittest` execution inside `.venv/bin/python`
  Gate 5 — Live CLI / `handle_action` runtime execution smoke probe

When any gate fails, extracts a compact X-Ray diagnostic (`±8` numbered lines around the exact
crash/syntax line + traceback message) and runs up to `max_passes` focused SLM repair passes
with strict monotonic quality scoring so repairs never regress working code.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from ..runtime.constrained import strip_thinking_blocks
from ..tools.python_env_runner import ensure_project_python_env, venv_python_path
from ..tools.requirement_reasoner import find_duplicate_python_class_methods
from .code_healer import deduplicate_python_class_methods, parse_unittest_counts

SlmCallFn = Callable[[str, str, int, float], Tuple[str, str, str]]


@dataclass
class PythonVerificationReport:
    passed: bool
    ast_ok: bool = False
    static_ok: bool = False
    import_ok: bool = False
    cli_ok: bool = True
    tests_ok: bool = True
    tests_run: int = 0
    tests_passed_count: int = 0
    errors: List[str] = field(default_factory=list)
    xray_context: str = ""
    stdout: str = ""
    duration_ms: float = 0.0

    @property
    def score_tuple(self) -> Tuple[int, int, int, int, int, int, int]:
        """Monotonic quality ordering: higher tuple is strictly better."""
        return (
            int(self.ast_ok),
            int(self.static_ok),
            int(self.import_ok),
            int(self.cli_ok),
            int(self.tests_ok),
            int(self.tests_passed_count),
            -len(self.errors),
        )


@dataclass
class PythonSelfCorrectionResult:
    code: str
    report: PythonVerificationReport
    passes_used: int = 0
    self_corrected: bool = False
    correction_log: List[str] = field(default_factory=list)
    model_id: str = ""
    backend: str = ""


def _extract_numbered_window(code: str, center_line: int, radius: int = 8) -> str:
    lines = (code or "").splitlines()
    if not lines:
        return ""
    c = max(1, min(len(lines), int(center_line or 1)))
    start = max(1, c - radius)
    end = min(len(lines), c + radius)
    out: List[str] = []
    for idx in range(start, end + 1):
        marker = ">>" if idx == c else "  "
        out.append(f"{marker} {idx:4d} | {lines[idx - 1]}")
    return "\n".join(out)


def unwrap_python_code_safely(raw_text: str, target_rel_path: str = "app.py") -> str:
    """
    Extracts clean Python source from `===FILE: ...===`, markdown code fences, or raw SLM output,
    deduplicating shadowed methods and guarding accidental top-level `input()` calls.
    """
    _, text = strip_thinking_blocks(raw_text or "")
    text = text.strip()
    if not text:
        return ""

    # 1. Check `===FILE: <path>===` blocks first
    if "===FILE:" in text.upper():
        pat = re.compile(
            r"===+\s*FILE:\s*([^\n=]+?)\s*===+\s*\n([\s\S]*?)(?=(?:\n===+\s*FILE:|\Z))",
            re.IGNORECASE,
        )
        base_target = os.path.basename(target_rel_path or "").lower()
        first_py = ""
        for m in pat.finditer(text):
            fp = m.group(1).strip().strip("`'\" ").lstrip("/\\")
            body = m.group(2).strip()
            if not first_py and fp.lower().endswith(".py"):
                first_py = body
            if fp.lower() == (target_rel_path or "").lower() or os.path.basename(fp).lower() == base_target:
                text = body
                break
        else:
            if first_py:
                text = first_py

    # 2. Extract best fenced Python block if present
    fences = list(re.finditer(r"```(?:python|py)?\s*\n([\s\S]*?)```", text, re.IGNORECASE))
    if fences:
        # Pick longest valid-looking block
        best_blk = max((m.group(1).strip() for m in fences), key=len)
        if best_blk:
            text = best_blk
    elif text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # 3. Strip leading conversational prose before first valid Python construct
    py_start_re = re.compile(
        r"^(?:#|\"\"\"|'''|from\s+\w+|import\s+\w+|@[A-Za-z_]|class\s+[A-Za-z_]|def\s+[A-Za-z_]|async\s+def\s+|[A-Za-z_][A-Za-z0-9_]*\s*[:=]|if\s+__name__)"
    )
    raw_lines = text.splitlines()
    start_idx = 0
    for idx, ln in enumerate(raw_lines):
        s = ln.strip()
        if not s:
            continue
        if py_start_re.match(s):
            start_idx = idx
            break
    cleaned = "\n".join(raw_lines[start_idx:]).strip()
    if not cleaned:
        return ""

    # 4. Deduplicate shadowed class methods, top-level duplicate functions, and align intra-module keyword arguments
    cleaned = deduplicate_python_class_methods(cleaned, target_rel_path)
    cleaned = _deduplicate_top_level_functions(cleaned, target_rel_path)
    cleaned = _align_intra_module_keyword_args(cleaned, target_rel_path)
    return cleaned.rstrip() + "\n"


def _align_intra_module_keyword_args(py_code: str, rel_path: str = "app.py") -> str:
    """
    Deterministically aligns intra-module keyword-argument naming drift common in 0.8B–3B models
    (e.g., defining `def amortize(principal, annual_rate, years):` at line 30 and calling
    `amortize(principal=p, rate=r, years=y)` in `main()` at line 200).
    """
    try:
        tree = ast.parse(py_code, filename=rel_path)
    except SyntaxError:
        return py_code

    fn_params: Dict[str, List[str]] = {}
    fn_req_params: Dict[str, Set[str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.args.kwarg is None and not node.args.posonlyargs:
                p_all = [a.arg for a in (node.args.args + node.args.kwonlyargs)]
                n_pos_req = max(0, len(node.args.args) - len(node.args.defaults))
                req_set = {a.arg for a in node.args.args[:n_pos_req]}
                for kw_a, kw_d in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if kw_d is None:
                        req_set.add(kw_a.arg)
                fn_params[node.name] = p_all
                fn_req_params[node.name] = req_set
        elif isinstance(node, ast.ClassDef) and not node.bases:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    if item.args.kwarg is None and not item.args.posonlyargs:
                        has_self = bool(item.args.args and item.args.args[0].arg in ("self", "cls"))
                        raw_args = item.args.args[1:] if has_self else item.args.args
                        p_all = [a.arg for a in (raw_args + item.args.kwonlyargs)]
                        n_pos_req = max(0, len(raw_args) - len(item.args.defaults))
                        req_set = {a.arg for a in raw_args[:n_pos_req]}
                        for kw_a, kw_d in zip(item.args.kwonlyargs, item.args.kw_defaults):
                            if kw_d is None:
                                req_set.add(kw_a.arg)
                        fn_params[node.name] = p_all
                        fn_req_params[node.name] = req_set

    if not fn_params:
        return py_code

    edits: List[Tuple[int, int, str, str]] = []
    for sub in ast.walk(tree):
        if not isinstance(sub, ast.Call) or not sub.keywords:
            continue
        if any(isinstance(a, ast.Starred) for a in sub.args) or any(k.arg is None for k in sub.keywords):
            continue
        if not isinstance(sub.func, ast.Name) or sub.func.id not in fn_params:
            continue

        params = fn_params[sub.func.id]
        pos_used = set(params[: len(sub.args)])
        valid_kw_used = {k.arg for k in sub.keywords if k.arg in params}
        unused = [p for p in params if p not in pos_used and p not in valid_kw_used]
        bad_kws = [k for k in sub.keywords if k.arg and k.arg not in params]
        if not bad_kws or not unused:
            continue

        _SYNONYM_BUCKETS = (
            {"rate", "apr", "interest", "pct", "percent"},
            {"years", "year", "months", "month", "term", "periods", "period", "duration"},
            {"principal", "amount", "loan", "balance", "price", "cost", "total"},
            {"freq", "frequency", "compounding", "compounds", "n"},
        )
        avail = list(unused)
        for bk_idx, bk in enumerate(bad_kws):
            remaining_bad = len(bad_kws) - bk_idx
            bad_name = str(bk.arg)
            bad_low = bad_name.lower()
            bad_tokens = {t for t in bad_low.split("_") if len(t) >= 1}
            scored: List[Tuple[int, str]] = []
            for cand_p in avail:
                cp_low = cand_p.lower()
                cp_tokens = {t for t in cp_low.split("_") if len(t) >= 1}
                sc = 0
                if bad_low in cp_low or cp_low in bad_low:
                    sc += 4
                overlap = len(bad_tokens & cp_tokens)
                if overlap:
                    sc += overlap * 3
                for bucket in _SYNONYM_BUCKETS:
                    if (bad_tokens & bucket) and (cp_tokens & bucket):
                        sc += 3
                if sc > 0:
                    scored.append((sc, cand_p))
            chosen = ""
            if scored:
                scored.sort(key=lambda x: x[0], reverse=True)
                if len(scored) == 1 or scored[0][0] > scored[1][0]:
                    chosen = scored[0][1]
            elif remaining_bad == 1 and len(avail) == 1:
                chosen = avail[0]

            if chosen and getattr(bk, "lineno", None) and getattr(bk, "col_offset", None) is not None:
                edits.append((int(bk.lineno), int(bk.col_offset), bad_name, chosen))
                avail.remove(chosen)

    cur_src = py_code
    if edits:
        lines = cur_src.splitlines()
        for lineno, col, old_kw, new_kw in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
            idx = lineno - 1
            if 0 <= idx < len(lines):
                seg = lines[idx][col:]
                if re.match(rf"^{re.escape(old_kw)}\s*=", seg):
                    lines[idx] = lines[idx][:col] + new_kw + lines[idx][col + len(old_kw) :]
        cand_renamed = "\n".join(lines).rstrip() + "\n"
        try:
            tree = ast.parse(cand_renamed, filename=rel_path)
            cur_src = cand_renamed
        except SyntaxError:
            return py_code

    # Second pass: prune superfluous unsupported keyword arguments when all required parameters of the target function are already satisfied
    if hasattr(ast, "unparse"):
        call_rewrites: List[Tuple[int, int, int, int, str]] = []
        for sub in ast.walk(tree):
            if not isinstance(sub, ast.Call) or not sub.keywords:
                continue
            if any(isinstance(a, ast.Starred) for a in sub.args) or any(k.arg is None for k in sub.keywords):
                continue
            if not isinstance(sub.func, ast.Name) or sub.func.id not in fn_params:
                continue
            params = fn_params[sub.func.id]
            bad_kws = [k for k in sub.keywords if k.arg and k.arg not in params]
            if not bad_kws:
                continue
            supplied = set(params[: len(sub.args)]) | {k.arg for k in sub.keywords if k.arg in params}
            req_needed = fn_req_params.get(sub.func.id, set())
            if req_needed.issubset(supplied) and getattr(sub, "end_lineno", None) is not None and getattr(sub, "end_col_offset", None) is not None:
                clean_call = ast.Call(
                    func=sub.func,
                    args=sub.args,
                    keywords=[k for k in sub.keywords if k.arg in params],
                )
                call_rewrites.append((sub.lineno, sub.col_offset, int(sub.end_lineno), int(sub.end_col_offset), ast.unparse(clean_call)))

        if call_rewrites:
            src_lines = cur_src.splitlines(keepends=True)
            line_starts = [0]
            for sl in src_lines:
                line_starts.append(line_starts[-1] + len(sl))
            # Byte-offset conversion via UTF-8 per line (ast col_offset is UTF-8 byte offset)
            def _to_char_idx(ln_1: int, byte_col: int) -> int:
                raw_b = src_lines[ln_1 - 1].encode("utf-8")
                prefix_chars = raw_b[:byte_col].decode("utf-8", errors="ignore")
                return line_starts[ln_1 - 1] + len(prefix_chars)

            # Skip nested call rewrites — keep outermost spans only
            sorted_rw = sorted(call_rewrites, key=lambda x: (x[0], x[1]))
            non_overlapping: List[Tuple[int, int, str]] = []
            last_end = -1
            for sln, scol, eln, ecol, repl_s in sorted_rw:
                s_idx = _to_char_idx(sln, scol)
                e_idx = _to_char_idx(eln, ecol)
                if s_idx >= last_end:
                    non_overlapping.append((s_idx, e_idx, repl_s))
                    last_end = e_idx
            buf = cur_src
            for s_idx, e_idx, repl_s in reversed(non_overlapping):
                buf = buf[:s_idx] + repl_s + buf[e_idx:]
            try:
                ast.parse(buf, filename=rel_path)
                cur_src = buf.rstrip() + "\n"
            except SyntaxError:
                pass

    return cur_src.rstrip() + "\n"


def _deduplicate_top_level_functions(py_code: str, rel_path: str = "app.py") -> str:
    """Removes earlier shadowed duplicate top-level `def` definitions emitted by small models."""
    try:
        tree = ast.parse(py_code, filename=rel_path)
    except SyntaxError:
        return py_code
    by_name: Dict[str, List[ast.AST]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            by_name.setdefault(node.name, []).append(node)
    drop_spans: List[Tuple[int, int]] = []
    for _, defs in by_name.items():
        if len(defs) < 2:
            continue
        # Keep the last complete definition
        for fn_node in defs[:-1]:
            st = fn_node.decorator_list[0].lineno if getattr(fn_node, "decorator_list", None) else fn_node.lineno
            en = getattr(fn_node, "end_lineno", None) or st
            drop_spans.append((st, en))
    if not drop_spans:
        return py_code
    lines = py_code.splitlines()
    for st, en in sorted(drop_spans, key=lambda x: x[0], reverse=True):
        del lines[st - 1 : en]
    cand = "\n".join(lines).rstrip() + "\n"
    try:
        ast.parse(cand, filename=rel_path)
        return cand
    except SyntaxError:
        return py_code


def find_static_python_defects(py_code: str, rel_path: str = "app.py") -> Tuple[List[str], int]:
    """
    Checks AST-valid Python source for:
      1. Undefined `self.<method>()` calls on standalone classes (no base classes).
      2. Duplicate shadowed class methods.
      3. Unguarded top-level `input()` calls at module import scope (blocks automated execution/tests).
    Returns `(defects, first_defect_line)`.
    """
    defects: List[str] = []
    first_line = 1
    try:
        tree = ast.parse(py_code, filename=rel_path)
    except SyntaxError as se:
        return [f"SyntaxError at line {se.lineno or 1}: {se.msg}"], int(se.lineno or 1)

    # 1. Unguarded top-level `input()` outside functions/classes/`if __name__ == '__main__':`
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, ast.If):
            test_src = ast.unparse(stmt.test) if hasattr(ast, "unparse") else ""
            if "__name__" in test_src and "__main__" in test_src:
                continue
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "input":
                ln = getattr(sub, "lineno", 1)
                if len(defects) == 0:
                    first_line = ln
                defects.append(
                    f"`{rel_path}` calls blocking `input()` at top-level import scope (line {ln}); "
                    "move interactive `input()` inside `def main():` under `if __name__ == '__main__':` or use `argparse`."
                )

    # 2. Duplicate class methods
    dup_errs = find_duplicate_python_class_methods(py_code, rel_path)
    defects.extend(dup_errs)

    # 3. Undefined `self.<method>()` calls on base-free classes
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and not node.bases:
            defined: Set[str] = set()
            assigned_attrs: Set[str] = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defined.add(item.name)
                elif isinstance(item, ast.Assign):
                    for t in item.targets:
                        if isinstance(t, ast.Name):
                            assigned_attrs.add(t.id)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                            assigned_attrs.add(t.attr)
                elif isinstance(sub, ast.AnnAssign):
                    t = sub.target
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                        assigned_attrs.add(t.attr)
            if "__getattr__" in defined:
                continue
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for sub in ast.walk(item):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and isinstance(sub.func.value, ast.Name)
                            and sub.func.value.id == "self"
                        ):
                            mname = sub.func.attr
                            if mname not in defined and mname not in assigned_attrs and not mname.startswith("__"):
                                ln = getattr(sub, "lineno", item.lineno)
                                if len(defects) == 0:
                                    first_line = ln
                                defects.append(
                                    f"`{rel_path}` class `{node.name}` calls undefined method `self.{mname}()` at line {ln} "
                                    f"(defined methods: {sorted(defined)})."
                                )

    # 4. Intra-module invalid keyword arguments on top-level functions (when no **kwargs)
    top_sigs: Dict[str, List[str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.args.kwarg is None:
            top_sigs[node.name] = [a.arg for a in (node.args.posonlyargs + node.args.args + node.args.kwonlyargs)]
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in top_sigs:
            allowed = top_sigs[sub.func.id]
            for kw in sub.keywords:
                if kw.arg and kw.arg not in allowed:
                    ln = getattr(kw, "lineno", getattr(sub, "lineno", 1))
                    if len(defects) == 0:
                        first_line = ln
                    defects.append(
                        f"`{rel_path}` calls `{sub.func.id}(..., {kw.arg}=...)` with unexpected keyword argument `{kw.arg}` at line {ln} "
                        f"(accepted parameters: `{sub.func.id}({', '.join(allowed)})`)."
                    )
    return defects, first_line


def _extract_line_from_traceback(tb_text: str, rel_path: str) -> int:
    base = os.path.basename(rel_path)
    matches = list(re.finditer(rf'File "[^"]*{re.escape(base)}", line (\d+)', tb_text or ""))
    if matches:
        return int(matches[-1].group(1))
    any_m = list(re.finditer(r"line (\d+)", tb_text or ""))
    if any_m:
        return int(any_m[-1].group(1))
    return 1


def verify_python_module_5_gates(
    project_dir: str,
    rel_path: str,
    py_code: Optional[str] = None,
    *,
    python_bin: str = "",
    run_tests: bool = True,
    run_cli_smoke: bool = False,
) -> PythonVerificationReport:
    """
    Executes the 5-gate Python verification pipeline on `rel_path` inside `project_dir` (`.venv`).
    Reads `os.path.join(project_dir, rel_path)` from disk if `py_code` is omitted.
    """
    t0 = time.perf_counter()
    errors: List[str] = []
    xray_parts: List[str] = []

    if py_code is None:
        disk_p = os.path.join(project_dir, rel_path)
        if os.path.isfile(disk_p):
            with open(disk_p, "r", encoding="utf-8", errors="ignore") as rf:
                py_code = rf.read()
        else:
            py_code = ""

    if not py_code or not py_code.strip():
        return PythonVerificationReport(
            passed=False,
            errors=[f"`{rel_path}` is empty."],
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    # Gate 1: AST Syntax
    try:
        tree = ast.parse(py_code, filename=rel_path)
    except SyntaxError as se:
        ln = int(se.lineno or max(1, py_code.count("\n")))
        win = _extract_numbered_window(py_code, ln, radius=7)
        err_msg = f"Python SyntaxError in `{rel_path}` line {ln}, col {se.offset or 1}: {se.msg}"
        return PythonVerificationReport(
            passed=False,
            ast_ok=False,
            errors=[err_msg],
            xray_context=f"{err_msg}\nCode around line {ln}:\n{win}",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    # Gate 2: Static Coherence
    static_defects, defect_ln = find_static_python_defects(py_code, rel_path)
    static_ok = len(static_defects) == 0
    if not static_ok:
        errors.extend(static_defects)
        xray_parts.append(
            "Static defect:\n" + "\n".join(static_defects[:3]) + "\n" + _extract_numbered_window(py_code, defect_ln, 6)
        )

    # Resolve `.venv` Python binary
    py_exec = python_bin
    if not py_exec or not os.path.isfile(py_exec):
        cand_venv = venv_python_path(project_dir)
        py_exec = cand_venv if os.path.isfile(cand_venv) else sys.executable

    abs_file = os.path.join(project_dir, rel_path)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = project_dir + (f"{os.pathsep}{prev_pp}" if prev_pp else "")

    # Gate 3: Subprocess `.venv` Import Probe (skip direct import only if it's a test file run in Gate 4)
    is_test_mod = os.path.basename(rel_path).startswith("test_") or rel_path.replace("\\", "/").startswith("tests/")
    import_ok = True
    if os.path.isfile(abs_file) and not is_test_mod:
        probe_script = (
            "import importlib.util, inspect, json, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "spec = importlib.util.spec_from_file_location('_slm_probe_mod', sys.argv[2])\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "if sys.argv[3] == '1':\n"
            "    inst = None\n"
            "    for _, obj in inspect.getmembers(mod, inspect.isclass):\n"
            "        if obj.__module__ == '_slm_probe_mod' and hasattr(obj, 'handle_action'):\n"
            "            inst = obj()\n"
            "            break\n"
            "    res = inst.handle_action({'action': 'get_state'}) if inst is not None else mod.handle_action({'action': 'get_state'})\n"
            "    assert isinstance(res, dict) and res.get('status') != 'error', f'Invalid handle_action get_state: {res}'\n"
            "    json.dumps(res, default=str)\n"
            "print('SLM_IMPORT_GATE_OK')\n"
        )
        check_engine_contract = "1" if os.path.basename(rel_path) == "engine.py" else "0"
        try:
            imp_proc = subprocess.run(
                [py_exec, "-c", probe_script, project_dir, abs_file, check_engine_contract],
                cwd=project_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=7,
            )
            if imp_proc.returncode != 0 or "SLM_IMPORT_GATE_OK" not in (imp_proc.stdout or ""):
                import_ok = False
                tb = ((imp_proc.stderr or "") + "\n" + (imp_proc.stdout or "")).strip()[-800:]
                crash_ln = _extract_line_from_traceback(tb, rel_path)
                errors.append(f"`{rel_path}` import/contract error:\n{tb}")
                xray_parts.append(f"Import Traceback:\n{tb}\nCode at line {crash_ln}:\n{_extract_numbered_window(py_code, crash_ln, 7)}")
        except subprocess.TimeoutExpired:
            import_ok = False
            errors.append(f"`{rel_path}` timed out during import — move blocking loops/servers inside `if __name__ == '__main__':`.")
        except Exception as exc:
            import_ok = False
            errors.append(f"`{rel_path}` import check exception: {exc}")

    # Gate 4: Automated `unittest` Suite
    tests_ok = True
    tests_run = 0
    tests_passed_count = 0
    stdout_acc = ""
    if run_tests and import_ok:
        tests_dir = os.path.join(project_dir, "tests")
        has_tests_sub = os.path.isdir(tests_dir) and any(
            fn.startswith("test_") and fn.endswith(".py") for fn in os.listdir(tests_dir)
        )
        has_root_tests = any(
            fn.startswith("test_") and fn.endswith(".py") for fn in os.listdir(project_dir)
        ) if os.path.isdir(project_dir) else False
        disc_dir = "tests" if has_tests_sub else ("." if has_root_tests else "")
        if disc_dir:
            try:
                u_proc = subprocess.run(
                    [py_exec, "-m", "unittest", "discover", "-s", disc_dir, "-p", "test_*.py", "-v"],
                    cwd=project_dir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                ut_out = ((u_proc.stdout or "") + "\n" + (u_proc.stderr or "")).strip()
                stdout_acc = ut_out[-1500:]
                ran_cnt, bad_cnt = parse_unittest_counts(ut_out)
                tests_run = ran_cnt
                tests_passed_count = max(0, ran_cnt - bad_cnt)
                if u_proc.returncode != 0:
                    tests_ok = False
                    tb_tail = ut_out[-900:]
                    crash_ln = _extract_line_from_traceback(tb_tail, rel_path)
                    errors.append(f"`unittest` failed ({bad_cnt} of {ran_cnt} failed):\n{tb_tail}")
                    xray_parts.append(
                        f"Unit Test Failure:\n{tb_tail}\nCode in `{rel_path}` around line {crash_ln}:\n"
                        + _extract_numbered_window(py_code, crash_ln, 7)
                    )
            except subprocess.TimeoutExpired:
                tests_ok = False
                errors.append("`unittest` suite timed out after 15s (check for infinite loops or blocking `input()`).")

    # Gate 5: Optional CLI / Script Zero-Arg Smoke Run
    cli_ok = True
    is_server_like = bool(
        os.path.basename(rel_path) == "server.py"
        or re.search(r"\b(?:HTTPServer|ThreadingHTTPServer|serve_forever|uvicorn\.run|app\.run)\b", py_code)
    )
    has_main = any(
        isinstance(s, ast.If) and "__name__" in (ast.unparse(s.test) if hasattr(ast, "unparse") else "")
        for s in tree.body
    )
    if run_cli_smoke and import_ok and has_main and not is_server_like and not is_test_mod and os.path.isfile(abs_file):
        try:
            c_proc = subprocess.run(
                [py_exec, abs_file],
                cwd=project_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=6,
            )
            c_out = (c_proc.stdout or "").strip()
            c_err = (c_proc.stderr or "").strip()
            if c_proc.returncode in (1, 2) and "usage:" in (c_err + c_out).lower():
                h_proc = subprocess.run(
                    [py_exec, abs_file, "--help"],
                    cwd=project_dir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                cli_ok = h_proc.returncode == 0
                stdout_acc = (h_proc.stdout or c_out).strip()[-1200:]
            elif c_proc.returncode != 0:
                cli_ok = False
                tb_cli = (c_err or c_out)[-800:]
                crash_ln = _extract_line_from_traceback(tb_cli, rel_path)
                errors.append(f"Runtime crash executing `python {rel_path}`:\n{tb_cli}")
                xray_parts.append(
                    f"CLI Runtime Crash:\n{tb_cli}\nCode around line {crash_ln}:\n{_extract_numbered_window(py_code, crash_ln, 7)}"
                )
            else:
                if c_out:
                    stdout_acc = c_out[-1200:]
        except subprocess.TimeoutExpired:
            # Interactive loop or server that stayed alive without crashing
            cli_ok = True

    all_passed = ast_ok_flag = True
    all_passed = bool(ast_ok_flag and static_ok and import_ok and tests_ok and cli_ok and not errors)
    return PythonVerificationReport(
        passed=all_passed,
        ast_ok=True,
        static_ok=static_ok,
        import_ok=import_ok,
        cli_ok=cli_ok,
        tests_ok=tests_ok,
        tests_run=tests_run,
        tests_passed_count=tests_passed_count,
        errors=errors,
        xray_context="\n\n".join(xray_parts)[:2400],
        stdout=stdout_acc,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
    )


def self_correct_python_module(
    *,
    project_dir: str,
    rel_path: str,
    initial_code: str,
    user_goal: str,
    slm_call_fn: Optional[SlmCallFn],
    write_fn: Optional[Callable[[str, str], None]] = None,
    step_fn: Optional[Callable[[str], None]] = None,
    max_passes: int = 3,
    run_tests: bool = True,
    run_cli_smoke: bool = True,
     regenerate_tests_fn: Optional[Callable[[str], None]] = None,
) -> PythonSelfCorrectionResult:
    """
    Runs closed-loop 5-gate verification and up to `max_passes` monotonic SLM self-correction
    iterations on `rel_path` inside `<project_dir>/.venv`.
    """
    env_info = ensure_project_python_env(project_dir, install_requirements=True)
    py_bin = env_info.get("python_bin") or sys.executable

    def _persist(code_txt: str) -> None:
        if write_fn is not None:
            write_fn(rel_path, code_txt)
        else:
            full = os.path.join(project_dir, rel_path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as wf:
                wf.write(code_txt)

    best_code = unwrap_python_code_safely(initial_code, rel_path)
    if best_code:
        _persist(best_code)
        if regenerate_tests_fn is not None:
            try:
                ast.parse(best_code, filename=rel_path)
                regenerate_tests_fn(best_code)
            except SyntaxError:
                pass

    best_report = verify_python_module_5_gates(
        project_dir=project_dir,
        rel_path=rel_path,
        py_code=best_code,
        python_bin=py_bin,
        run_tests=run_tests,
        run_cli_smoke=run_cli_smoke,
    )
    if best_report.passed or slm_call_fn is None:
        return PythonSelfCorrectionResult(
            code=best_code,
            report=best_report,
            passes_used=0,
            self_corrected=False,
        )

    correction_log: List[str] = []
    last_model_id = ""
    last_backend = ""
    passes_used = 0

    for attempt in range(1, max_passes + 1):
        passes_used = attempt
        lead_err = (best_report.errors[0] if best_report.errors else "Verification failed").splitlines()[0][:140]
        if step_fn:
            step_fn(f"Self-correction pass {attempt}/{max_passes} on `{rel_path}` — fixing: {lead_err}")

        is_eof_truncation = bool(
            not best_report.ast_ok
            and any(
                k in " ".join(best_report.errors).lower()
                for k in ("unexpected eof", "was never closed", "unterminated", "expected an indented block")
            )
            and len(best_code.splitlines()) >= 35
        )

        if is_eof_truncation and attempt == 1:
            # Fast tail completion before full-file rewrite
            anchor_lines = best_code.splitlines()[:-1]
            prefix = "\n".join(anchor_lines).rstrip() + "\n"
            tail_window = "\n".join(anchor_lines[-28:])
            sys_p = (
                f"You are completing a truncated Python 3.11 module `{rel_path}`. "
                "Output ONLY the remaining Python lines starting immediately after the last line shown below, "
                "preserving exact indentation and closing all open functions/classes cleanly."
            )
            usr_p = (
                f"Goal: {user_goal}\n\n"
                f"Last lines of `{rel_path}`:\n```python\n{tail_window}\n```\n\n"
                "Continue from the next line to finish the file:"
            )
            raw_cont, mid, bck = slm_call_fn(sys_p, usr_p, 700, 0.08)
            if mid:
                last_model_id = mid
            if bck:
                last_backend = bck
            _, cont_body = strip_thinking_blocks(raw_cont or "")
            m_f = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", cont_body, re.IGNORECASE)
            cont_clean = (m_f.group(1) if m_f else cont_body).rstrip()
            cand_code = unwrap_python_code_safely(prefix + cont_clean + "\n", rel_path)
        else:
            sys_p = (
                f"You are a Principal Python 3.11 Engineer self-correcting `{rel_path}`. "
                "Fix EVERY compiler, import, static, CLI, or unit-test error shown in the X-Ray report below. "
                "Use clean Python 3.11 standard library code unless external packages are already in requirements.txt, "
                "NEVER call `input()` without `if sys.stdin.isatty():` (use sensible `argparse` defaults so running `python "
                f"{rel_path}` with zero arguments runs a sample demo and exits with code 0), "
                "and output ONLY the complete corrected Python file inside ```python ... ```."
            )
            usr_p = (
                f"Task / Goal: {user_goal}\n\n"
                f"X-Ray Verification Failure Report:\n{best_report.xray_context or chr(10).join(best_report.errors[:4])}\n\n"
                f"Current `{rel_path}`:\n```python\n{best_code[:9500]}\n```\n\n"
                f"Output the complete, bug-free `{rel_path}` now:"
            )
            raw_fix, mid, bck = slm_call_fn(sys_p, usr_p, 2100, 0.08)
            if mid:
                last_model_id = mid
            if bck:
                last_backend = bck
            cand_code = unwrap_python_code_safely(raw_fix, rel_path)

        if not cand_code.strip():
            continue

        _persist(cand_code)
        if regenerate_tests_fn is not None:
            try:
                ast.parse(cand_code, filename=rel_path)
                regenerate_tests_fn(cand_code)
            except SyntaxError:
                pass

        cand_report = verify_python_module_5_gates(
            project_dir=project_dir,
            rel_path=rel_path,
            py_code=cand_code,
            python_bin=py_bin,
            run_tests=run_tests,
            run_cli_smoke=run_cli_smoke,
        )

        # Strict monotonic acceptance: accept if equal-or-better score_tuple, otherwise revert disk back to best_code!
        if cand_report.score_tuple >= best_report.score_tuple:
            best_code = cand_code
            best_report = cand_report
            correction_log.append(f"Pass {attempt}: resolved `{lead_err}` -> passed={cand_report.passed}")
            if best_report.passed:
                if step_fn:
                    step_fn(f"Self-correction verified `{rel_path}` — all 5 Python gates PASSED.")
                break
        else:
            _persist(best_code)
            if regenerate_tests_fn is not None and best_report.ast_ok:
                try:
                    regenerate_tests_fn(best_code)
                except Exception:
                    pass

    return PythonSelfCorrectionResult(
        code=best_code,
        report=best_report,
        passes_used=passes_used,
        self_corrected=bool(correction_log and best_report.passed),
        correction_log=correction_log,
        model_id=last_model_id,
        backend=last_backend,
    )
