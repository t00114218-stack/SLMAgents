"""
Claude Code / GitHub Copilot-Style Direct File & Editor-Selection Surgical Coding Agent.

Handles daily IDE coding workflows directly on real workspace files with automatic
pre-edit Code Restore Points, `SEARCH/REPLACE` surgical patching (with safe whole-file
synthesis for new or compact files), language-aware closed-loop self-correction
(Python `.venv` 5-gate verifier, Node `node --check`, Headless UI & Design Critic),
and GitHub Copilot-style `+added / -removed` unified diffs.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..governance.policy import get_default_external_projects_root, is_inside_slm_engine_folder
from ..runtime import get_runtime
from ..runtime.constrained import strip_thinking_blocks
from ..runtime.onnx_cpu import GenerationRequest
from ..verifiers.code_healer import (
    apply_search_replace_patches,
    apply_whitespace_tolerant_replace,
    check_js_syntax_with_node,
    parse_search_replace_blocks,
)
from ..verifiers.python_self_corrector import (
    self_correct_python_module,
    unwrap_python_code_safely,
)
from ..verifiers.ui_design_critic import (
    DESIGN_SYSTEM_PROMPT_ADDON,
    self_correct_web_ui_with_slm,
)
from .python_env_runner import (
    build_terminal_run_command,
    ensure_project_python_env,
    normalize_coding_prompt_typos,
)

_SUPPORTED_CODE_EXTS = (
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".html",
    ".htm",
    ".css",
    ".scss",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".sql",
    ".sh",
    ".md",
    ".txt",
)

_EXPLICIT_FILENAME_RE = re.compile(
    r"(?:^|[\s`'\"(@])([A-Za-z0-9_.\-/]+\.(?:py|js|mjs|cjs|ts|tsx|jsx|html|htm|css|scss|json|yaml|yml|toml|sql|sh|md|txt))\b",
    re.IGNORECASE,
)

_NEW_FULL_APP_RE = re.compile(
    r"\b(?:build|create|develop|scaffold|architect|make|design)\s+"
    r"(?:me\s+)?(?:a\s+|an\s+|new\s+|brand[\s\-]*new\s+)?"
    r"[a-z0-9_\-\s]{0,36}\b(?:web\s*app|webapp|web\s+application|application|app|website|dashboard|platform|portal|calculator|tracker|game|studio)\b",
    re.IGNORECASE,
)

_EDIT_OR_CREATE_VERB_RE = re.compile(
    r"\b(?:create|write|add|edit|modify|update|change|refactor|optimize|fix|repair|implement|convert|rename|remove|replace|clean|style|redesign|polish|document|annotate|type[\s\-]*hint)\b",
    re.IGNORECASE,
)

_READONLY_QUESTION_START_RE = re.compile(
    r"^\s*(?:what\s+(?:is|does|are)|why\s+(?:is|does)|how\s+(?:does|do|is)|explain\b|describe\b|summarize\b|walk\s+me\s+through\b|where\s+is\b)",
    re.IGNORECASE,
)

_WORKSPACE_RUNTIME_REPAIR_RE = re.compile(
    r"(?:\bfix\s+runtime\s+error\b|\blive\s+app\s+preview\b|\bresolve\s+all\s+detected\s+issues\b|"
    r"\buncaught\s+(?:referenceerror|typeerror|syntaxerror)\b|\b(?:nameerror|assertionerror|importerror|modulenotfounderror)\s*:)",
    re.IGNORECASE,
)


def detect_direct_file_coding_intent(
    message: str,
    *,
    mode: str,
    active_file: str = "",
    selected_text: str = "",
    workspace_dir: str = "",
) -> Tuple[bool, Dict[str, Any]]:
    """
    Determines whether `message` in `agent` mode should execute as a direct file creation,
    targeted file edit, or editor-selection refactor (Claude Code / Copilot Edits workflow).
    """
    if (mode or "agent").lower() != "agent":
        return False, {}

    clean_msg = normalize_coding_prompt_typos((message or "").strip())
    low = clean_msg.lower()
    if not clean_msg or low.startswith("/"):
        return False, {}
    if _READONLY_QUESTION_START_RE.match(clean_msg) and not selected_text:
        return False, {}
    if _WORKSPACE_RUNTIME_REPAIR_RE.search(clean_msg) and not (selected_text or "").strip():
        return False, {}

    has_edit_verb = bool(_EDIT_OR_CREATE_VERB_RE.search(clean_msg))
    if not has_edit_verb:
        return False, {}

    # 1. Selected code in the active editor + mutation verb -> always surgical selection edit!
    af_abs = os.path.abspath(os.path.expanduser(active_file)) if (active_file or "").strip() else ""
    if (selected_text or "").strip() and af_abs and os.path.isfile(af_abs) and not is_inside_slm_engine_folder(af_abs):
        return True, {
            "kind": "selection_edit",
            "target_abs": af_abs,
            "target_rel": os.path.basename(af_abs),
            "project_dir": _infer_enclosing_project_dir(af_abs, workspace_dir),
            "is_new_file": False,
        }

    # 2. Explicit filename mentioned in prompt (e.g., "create utils/validators.py...", "update billing.py to add...")
    m_file = _EXPLICIT_FILENAME_RE.search(clean_msg)
    if m_file:
        raw_rel = m_file.group(1).strip().strip("`'\" ").lstrip("/\\")
        # Do not hijack "build a python app" where no real filename was named
        base_dir = _resolve_writable_base_dir(workspace_dir, af_abs)
        if base_dir:
            cand_abs = os.path.abspath(os.path.join(base_dir, raw_rel))
            if not is_inside_slm_engine_folder(cand_abs):
                exists_now = os.path.isfile(cand_abs)
                is_create = bool(re.search(r"\b(?:create|write|make|generate|add|touch|new)\b", low))
                # Do not isolate `index.html` alone when it belongs to a multi-file project with external `.js` or backend `.py`
                if exists_now and os.path.splitext(cand_abs)[1].lower() in (".html", ".htm") and "only" not in low:
                    has_sibling_js_or_py = any(
                        os.path.isfile(os.path.join(base_dir, sib))
                        for sib in ("app.js", "script.js", "main.js", "server.py", "engine.py", "app.py")
                    )
                    if has_sibling_js_or_py:
                        return False, {}
                if exists_now or is_create:
                    return True, {
                        "kind": "new_file" if not exists_now else "edit_named_file",
                        "target_abs": cand_abs,
                        "target_rel": os.path.relpath(cand_abs, base_dir),
                        "project_dir": base_dir,
                        "is_new_file": not exists_now,
                    }

    # 3. Referential edit on the currently open editor file ("in this file...", "add a method...", "refactor this class...")
    if (
        af_abs
        and os.path.isfile(af_abs)
        and not is_inside_slm_engine_folder(af_abs)
        and os.path.splitext(af_abs)[1].lower() in _SUPPORTED_CODE_EXTS
        and not _NEW_FULL_APP_RE.search(clean_msg)
        and re.search(
            r"\b(?:this\s+(?:file|module|script|class|function|method|component|page|stylesheet)|here\b|add\s+(?:a\s+|an\s+)?(?:function|method|class|endpoint|route|helper| docstring|type\s+hints?|validation|retry|logging)|refactor\s+(?:this|the)\b)",
            low,
        )
    ):
        proj_dir = _infer_enclosing_project_dir(af_abs, workspace_dir)
        return True, {
            "kind": "edit_active_file",
            "target_abs": af_abs,
            "target_rel": os.path.relpath(af_abs, proj_dir) if proj_dir else os.path.basename(af_abs),
            "project_dir": proj_dir,
            "is_new_file": False,
        }

    return False, {}


def _infer_enclosing_project_dir(file_abs: str, workspace_dir: str = "") -> str:
    cur = os.path.dirname(os.path.abspath(file_abs))
    if workspace_dir:
        ws_abs = os.path.abspath(os.path.expanduser(workspace_dir))
        if os.path.isdir(ws_abs) and not is_inside_slm_engine_folder(ws_abs):
            if cur == ws_abs or cur.startswith(ws_abs + os.sep):
                # Walk up from file to nearest project root marker inside ws_abs
                probe = cur
                while len(probe) >= len(ws_abs):
                    if any(
                        os.path.isfile(os.path.join(probe, m))
                        for m in (".slm_project_spec.json", "pyproject.toml", "package.json", "requirements.txt", "app.py", "server.py", "index.html")
                    ):
                        return probe
                    if probe == ws_abs:
                        break
                    probe = os.path.dirname(probe)
                return ws_abs
    return cur


def _resolve_writable_base_dir(workspace_dir: str, active_file: str) -> str:
    if active_file and os.path.isfile(active_file) and not is_inside_slm_engine_folder(active_file):
        return _infer_enclosing_project_dir(active_file, workspace_dir)
    if workspace_dir:
        ws_abs = os.path.abspath(os.path.expanduser(workspace_dir))
        if os.path.isdir(ws_abs) and not is_inside_slm_engine_folder(ws_abs):
            return ws_abs
    default_root = os.path.join(get_default_external_projects_root(), "scratch_workspace")
    os.makedirs(default_root, exist_ok=True)
    return default_root


def _call_local_cpu_slm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1500,
    temperature: float = 0.12,
    override_model_id: Optional[str] = None,
    progress_cb: Optional[Callable[[str, str], None]] = None,
) -> Tuple[str, str, str]:
    """Invokes the active local CPU SLM (respecting user's selected CPU model or Orchestrator coder model)."""
    rt = get_runtime()
    with rt.override_model(override_model_id):
        llm = rt.get_llm(role="coding", model_id=override_model_id, reasoning_effort="medium")
        model_id = llm.spec.model_id
        backend = llm.spec.backend
        req = GenerationRequest(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
        )
        chunks: List[str] = []
        t0 = time.perf_counter()
        last_emit = t0
        for ch in llm.stream(req):
            if ch.text:
                chunks.append(ch.text)
            now = time.perf_counter()
            if progress_cb and (now - last_emit) >= 1.2:
                last_emit = now
                tok_est = max(1, sum(len(x) for x in chunks) // 4)
                tps = round(tok_est / max(0.1, now - t0), 1)
                progress_cb(model_id, f"Synthesizing code — ~{tok_est} tokens ({tps} tok/s)")
        return "".join(chunks), model_id, backend


def _unwrap_generic_code_fence(raw_text: str) -> str:
    _, txt = strip_thinking_blocks(raw_text or "")
    txt = txt.strip()
    fences = list(re.finditer(r"```[A-Za-z0-9_+#.\-]*\s*\n([\s\S]*?)```", txt))
    if fences:
        return max((m.group(1).rstrip() for m in fences), key=len) + "\n"
    if txt.startswith("```"):
        lines = txt.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).rstrip() + "\n"
    return txt.rstrip() + "\n"


def execute_direct_file_coding_turn(
    *,
    message: str,
    intent_meta: Dict[str, Any],
    selected_text: str = "",
    override_model_id: Optional[str] = None,
    session_context: str = "",
    step_fn: Optional[Callable[[str], None]] = None,
    progress_fn: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    """
    Executes a direct file creation, targeted file edit, or selection refactor on disk
    with closed-loop self-correction and returns structured IDE turn output.
    """
    target_abs = intent_meta["target_abs"]
    target_rel = intent_meta["target_rel"]
    project_dir = intent_meta["project_dir"]
    is_new_file = bool(intent_meta.get("is_new_file"))
    ext = os.path.splitext(target_abs)[1].lower()

    before_text = ""
    if not is_new_file and os.path.isfile(target_abs):
        with open(target_abs, "r", encoding="utf-8", errors="ignore") as f:
            before_text = f.read()

    if step_fn:
        action_word = "Creating" if is_new_file else ("Refactoring selection in" if intent_meta["kind"] == "selection_edit" else "Editing")
        step_fn(f"{action_word} `{target_rel}` in `{project_dir}`...")

    def _slm_fn(sys_p: str, usr_p: str, max_tok: int, temp: float) -> Tuple[str, str, str]:
        return _call_local_cpu_slm(
            system_prompt=sys_p,
            user_prompt=usr_p,
            max_tokens=max_tok,
            temperature=temp,
            override_model_id=override_model_id,
            progress_cb=progress_fn,
        )

    conv_block = f"\nRecent Session Context:\n{session_context[:700]}\n" if session_context else ""
    model_used = override_model_id or ""

    # 1. Selection-scoped surgical replacement
    if intent_meta["kind"] == "selection_edit" and (selected_text or "").strip() and before_text:
        sys_p = (
            f"You are a Principal Software Engineer refactoring a selected block inside `{target_rel}`. "
            "Output ONLY the replacement code for the selected snippet inside a single code fence (preserve surrounding indentation; no prose)."
        )
        usr_p = (
            f"Instruction: {message}{conv_block}\n\n"
            f"Full `{target_rel}` context:\n```\n{before_text[:3400]}\n```\n\n"
            f"Selected snippet to replace:\n```\n{selected_text}\n```\n\n"
            "Output ONLY the replacement snippet:"
        )
        raw_repl, model_used, _ = _slm_fn(sys_p, usr_p, 1200, 0.1)
        repl_code = _unwrap_generic_code_fence(raw_repl).rstrip("\n")
        patched, _ = apply_whitespace_tolerant_replace(before_text, selected_text, repl_code)
        draft_code = (patched if patched is not None else before_text.replace(selected_text, repl_code, 1)).rstrip() + "\n"
    elif not is_new_file and ext not in (".html", ".htm") and len(before_text.splitlines()) > 240:
        # Large existing file -> ask for SEARCH/REPLACE patch first so small CPU models stay fast & lossless
        sys_p = (
            f"You are a Principal Engineer editing `{target_rel}`. "
            "Output targeted `<<<<<<< SEARCH` / `=======` / `>>>>>>> REPLACE` block(s) matching exact lines from the file."
        )
        usr_p = (
            f"Instruction: {message}{conv_block}\n\n"
            f"Current `{target_rel}`:\n```\n{before_text[:4800]}\n```\n\n"
            "Emit `===PATCH: " + target_rel + "===` with `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`:"
        )
        raw_patch, model_used, _ = _slm_fn(sys_p, usr_p, 1300, 0.1)
        hunks_map = parse_search_replace_blocks(raw_patch)
        all_hunks = []
        for hlist in hunks_map.values():
            all_hunks.extend(hlist)
        if not all_hunks:
            # Try direct un-headered SEARCH/REPLACE regex
            for hm in re.finditer(r"<{5,9}\s*SEARCH\s*\n([\s\S]*?)\n={5,9}\s*\n([\s\S]*?)\n>{5,9}\s*REPLACE", raw_patch):
                all_hunks.append((hm.group(1), hm.group(2)))
        patched_txt, applied_cnt = apply_search_replace_patches(before_text, all_hunks) if all_hunks else (before_text, 0)
        if applied_cnt > 0 and patched_txt != before_text:
            draft_code = patched_txt.rstrip() + "\n"
        else:
            # Fallback to complete file synthesis
            raw_full, model_used, _ = _slm_fn(
                f"Output the complete updated `{target_rel}` inside a single code fence implementing the user's request.",
                f"Instruction: {message}\n\nCurrent `{target_rel}`:\n```\n{before_text[:3800]}\n```",
                1800,
                0.1,
            )
            draft_code = unwrap_python_code_safely(raw_full, target_rel) if ext == ".py" else _unwrap_generic_code_fence(raw_full)
    else:
        # New file or compact (<165 lines) existing file -> direct complete synthesis
        ui_addon = f" {DESIGN_SYSTEM_PROMPT_ADDON}" if ext in (".html", ".htm", ".css") else ""
        py_addon = (
            " Use clean Python 3.11+ with type hints, docstrings, and zero top-level blocking `input()` calls."
            if ext == ".py"
            else ""
        )
        sys_p = (
            f"You are a Principal Software Engineer {'creating' if is_new_file else 'updating'} `{target_rel}`.{py_addon}{ui_addon} "
            "Output ONLY the complete file contents inside a single markdown code fence."
        )
        existing_block = f"\n\nCurrent `{target_rel}`:\n```\n{before_text[:4800]}\n```" if before_text else ""
        usr_p = f"Instruction: {message}{conv_block}{existing_block}\n\nWrite complete `{target_rel}`:"
        synth_budget = 2200 if ext in (".html", ".htm") else 1750
        raw_out, model_used, _ = _slm_fn(sys_p, usr_p, synth_budget, 0.12)
        draft_code = unwrap_python_code_safely(raw_out, target_rel) if ext == ".py" else _unwrap_generic_code_fence(raw_out)

    os.makedirs(os.path.dirname(target_abs), exist_ok=True)
    with open(target_abs, "w", encoding="utf-8") as wf:
        wf.write(draft_code)

    # 2. Language-Aware Closed-Loop Verification & Self-Correction!
    passed = True
    errors: List[str] = []
    ui_score: Optional[int] = None
    self_corr_notes: List[str] = []
    venv_dir = ""
    term_cmd = ""
    py_runnable = False

    if ext == ".py":
        env_res = ensure_project_python_env(project_dir, install_requirements=True)
        venv_dir = env_res.get("venv_dir", "")
        sc_res = self_correct_python_module(
            project_dir=project_dir,
            rel_path=target_rel,
            initial_code=draft_code,
            user_goal=message,
            slm_call_fn=_slm_fn,
            step_fn=step_fn,
            max_passes=3,
            run_tests=True,
            run_cli_smoke=True,
        )
        draft_code = sc_res.code
        passed = sc_res.report.passed
        errors = list(sc_res.report.errors)
        self_corr_notes = list(sc_res.correction_log)
        if sc_res.model_id:
            model_used = sc_res.model_id
        py_runnable = True
        term_cmd = build_terminal_run_command(project_dir, target_rel)
    elif ext in (".js", ".mjs", ".cjs"):
        js_ok, js_err = check_js_syntax_with_node(draft_code)
        for attempt in range(1, 3):
            if js_ok:
                break
            if step_fn:
                step_fn(f"JS self-correction pass {attempt}/2 on `{target_rel}` — fixing syntax error...")
            raw_js_fix, m_js, _ = _slm_fn(
                f"Fix the JavaScript syntax error in `{target_rel}` and output ONLY valid JS inside ```javascript ... ```.",
                f"Node `--check` error:\n{js_err}\n\nCurrent `{target_rel}`:\n```javascript\n{draft_code[:3400]}\n```",
                1600,
                0.08,
            )
            if m_js:
                model_used = m_js
            cand_js = _unwrap_generic_code_fence(raw_js_fix)
            c_ok, c_err = check_js_syntax_with_node(cand_js)
            if c_ok:
                draft_code = cand_js
                with open(target_abs, "w", encoding="utf-8") as wf:
                    wf.write(draft_code)
                js_ok = True
                js_err = ""
                self_corr_notes.append(f"Pass {attempt}: resolved JavaScript SyntaxError")
                break
            js_err = c_err
        passed = js_ok
        if not js_ok and js_err:
            errors.append(js_err)
    elif ext in (".html", ".htm"):
        ui_sc = self_correct_web_ui_with_slm(
            initial_html=draft_code,
            user_goal=message,
            project_name=os.path.basename(project_dir),
            slm_call_fn=_slm_fn,
            step_fn=step_fn,
            min_design_score=80,
            max_passes=2,
        )
        draft_code = ui_sc.html_code
        with open(target_abs, "w", encoding="utf-8") as wf:
            wf.write(draft_code)
        passed = ui_sc.report.passed
        ui_score = ui_sc.report.design_score
        errors = list(ui_sc.report.critical_defects)
        if ui_sc.model_id:
            model_used = ui_sc.model_id
        if ui_sc.self_corrected:
            self_corr_notes.append(f"UI self-corrected to {ui_score}/100 design score")

    # Safety Rollback Guarantee: if editing an existing file left unrecoverable syntax corruption while `before_text` was valid, never leave broken syntax!
    if not is_new_file and before_text and not passed and ext == ".py":
        try:
            import ast as _ast
            _ast.parse(draft_code)
        except SyntaxError:
            with open(target_abs, "w", encoding="utf-8") as wf:
                wf.write(before_text)
            draft_code = before_text
            errors.append("Rolled back syntax-invalid draft to preserve working file state.")

    entry_html = target_abs if ext in (".html", ".htm") else (
        os.path.join(project_dir, "index.html") if os.path.isfile(os.path.join(project_dir, "index.html")) else ""
    )
    sc_line = f"\n- **Self-Correction:** {' · '.join(self_corr_notes)}" if self_corr_notes else ""
    ui_line = f" · **UI Design Score:** `{ui_score}/100`" if ui_score is not None else ""
    venv_line = f"\n- **Python `.venv`:** `{venv_dir}` (ready)" if venv_dir else ""
    summary_md = (
        f"### {'Created' if is_new_file else 'Updated'} `{target_rel}`\n\n"
        f"- **Verification:** {'PASSED' if passed else 'Needs attention'}{ui_line}"
        f"{venv_line}"
        f"{sc_line}"
    )

    return {
        "ok": True,
        "passed": passed,
        "model_id_used": model_used,
        "project_dir": project_dir,
        "project_name": os.path.basename(project_dir),
        "primary_file": target_abs,
        "entry_html": entry_html if ext in (".html", ".htm", ".css", ".js") else "",
        "venv_dir": venv_dir,
        "entry_script": target_rel if ext == ".py" else "",
        "terminal_cmd": term_cmd,
        "python_runnable": py_runnable,
        "ui_score": ui_score,
        "files": [
            {
                "rel_path": target_rel,
                "abs_path": target_abs,
                "size_bytes": os.path.getsize(target_abs) if os.path.isfile(target_abs) else len(draft_code),
                "lines": len(draft_code.splitlines()),
            }
        ],
        "errors": errors,
        "self_correction_log": self_corr_notes,
        "summary": summary_md,
    }
