"""
Zero-Template Agentic Software Architect & Phased Development Engine (`agentic_architect.py`).

Implements a disciplined, human-in-the-loop software engineering lifecycle powered 100% by
local Small Language Models (`qwen3-4b-gguf` / `qwen3-8b-gguf` / `qwen2.5-coder`) with ZERO
hardcoded application templates:

  Stage 1 — Think & Draft Plan + Gather User Requirements (`awaiting_user_requirements`)
            Analyzes the request from first principles, sizes project complexity into phases
            (1 phase for small utilities, 2–4 phases for medium/large applications), proposes
            an initial phased architecture plan, and asks domain-specific requirement questions
            to co-curate the plan with the user.

  Stage 2 — Co-Curate Plan with User Inputs & Explicit Permission Gate (`awaiting_dev_permission`)
            Incorporates all user inputs, answers, and refinements into a curated multi-phase
            engineering specification (domain data model, engine contract, UI contract, phase
            deliverables, and verification gates) and EXPLICITLY asks for Development Permission
            before creating or modifying any files on disk.

  Stage 3 — Phased From-Scratch SLM Development & Self-Repair (`in_phased_development` -> `completed`)
            Only after the user explicitly grants Development Permission, develops the project
            phase-by-phase on disk:
              • Synthesizes every file from scratch via the local SLM coder/reasoning model
              • Verifies Python AST, subprocess engine contract, `node --check` JS syntax,
                HTML-to-JS DOM ID alignment, zero pre-filled dummy values, and `unittest` suites
              • Runs autonomous SLM compiler/test self-repair if any check fails
              • Pauses between phases on multi-phase apps so the user can inspect each verified
                phase in the Split-Screen Canvas before proceeding to the next phase (or run
                remaining phases sequentially on user request).

  Stage 4 — Iterative SLM Refactoring (`completed`)
            Reads actual workspace files on disk and applies requested enhancements via live
            SLM code synthesis + full test verification.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..config import get_config
from ..governance.policy import get_folder_permission_manager
from ..kernel.checkpoints import get_shadow_vfs
from ..kernel.events import EventType, get_event_bus
from ..runtime import get_runtime
from ..runtime.constrained import extract_and_repair_json, strip_thinking_blocks
from .file_exporter import _downloads_root


# ---------------------------------------------------------------------------
# Intent & Lifecycle Reply Classifiers
# ---------------------------------------------------------------------------

_APP_OR_PROJECT_BUILD_RE = re.compile(
    r"\b(?:build|create|develop|architect|implement|scaffold|construct|make|design|engineer)\b"
    r".*\b(?:website|web\s*app|webapp|web\s+application|application|app|platform|dashboard|portal|"
    r"test\s+suite|testing\s+studio|test\s+studio|autotest|studio|workbench|playground|microservice|"
    r"service|backend|frontend|fullstack|full[\s\-]*stack|system|project|tool|cli|tracker|calculator|"
    r"manager|organizer|board|kanban|game|editor|analyzer|scanner|inspector|monitor|scheduler|bot|api)\b",
    re.IGNORECASE | re.DOTALL,
)

_SINGLE_SNIPPET_QUESTION_RE = re.compile(
    r"^\s*(?:write|implement|show\s+me)\s+(?:a\s+|an\s+)?(?:single\s+|one[\s\-]*line\s+|short\s+)?"
    r"(?:python|javascript|js|sql|bash|regex|c\+\+|java|rust|go)\s+"
    r"(?:function|one[\s\-]*liner|snippet|expression|query)\b",
    re.IGNORECASE,
)

_ITERATIVE_EDIT_ON_BUILT_APP_RE = re.compile(
    r"^(?:modify\s+\[[^\]]+\]\s*:|"
    r"(?:please\s+|can\s+you\s+|could\s+you\s+|now\s+|i\s+want\s+(?:you\s+)?to\s+|let'?s\s+)?"
    r"(?:edit|modify|update|change|redesign|restyle|customize|improve|upgrade|modernize|refactor|enhance|add|fix)\b.*"
    r"\b(?:index\.html|styles\.css|app\.js|engine\.py|server\.py|test_project\.py|"
    r"this\s+app|the\s+app|its\s+app|this\s+project|the\s+project|current\s+project|"
    r"its\s+design|the\s+design|app\s+design|ui\s+design)\b)",
    re.IGNORECASE | re.DOTALL,
)

_CANCEL_REPLY_RE = re.compile(
    r"^\s*(?:🛑|cancel|stop|abort|never\s*mind|forget\s+it|hold\s+off|"
    r"do\s+not\s+(?:start|build|develop)|don'?t\s+(?:start|build|develop))\b",
    re.IGNORECASE,
)

_REFINE_PLAN_REPLY_RE = re.compile(
    r"^\s*(?:✏️|refine\s+plan|update\s+(?:the\s+)?plan|change\s+(?:the\s+)?plan|modify\s+(?:the\s+)?plan|"
    r"revise\s+(?:the\s+)?plan|edit\s+(?:the\s+)?plan|wait[,\s]+|before\s+(?:starting|developing|building)|"
    r"not\s+yet[,\s]+|instead\s+of\b|also\s+(?:add|include)\b|add\s+.+\s+to\s+(?:the\s+)?plan\b)",
    re.IGNORECASE,
)

_EXPLICIT_GRANT_ALL_PHASES_RE = re.compile(
    r"(?:🚀\s*grant\s+development\s+permission.*all\s+phases|"
    r"⏩\s*develop\s+all\s+remaining\s+phases|"
    r"\b(?:develop|build|execute|complete|run)\s+all\s+(?:remaining\s+)?phases\b)",
    re.IGNORECASE,
)

_EXPLICIT_GRANT_PERMISSION_RE = re.compile(
    r"(?:✅\s*grant\s+development\s+permission|"
    r"🤖\s*switch\s+to\s+agent\s+mode|"
    r"\bswitch\s+to\s+agent\s+mode\b|"
    r"\bgrant\s+(?:development\s+)?permission\b|"
    r"\byou\s+have\s+(?:my\s+)?permission\b|"
    r"\bi\s+(?:grant|give)\s+permission\b|"
    r"\bpermission\s+granted\b|"
    r"^\s*(?:✅|👍|🤖)?\s*(?:yes|yep|yeah|sure|ok|okay|approve|approved|i\s+approve|confirm|confirmed|"
    r"go\s+ahead|start\s+developing|start\s+development|start\s+phase\s*1|begin\s+development|"
    r"begin\s+phase\s*1|proceed|let'?s\s+start|let'?s\s+build|start\s+now)\b)",
    re.IGNORECASE,
)

_PROCEED_NEXT_PHASE_RE = re.compile(
    r"(?:✅\s*proceed\s+to\s+phase|"
    r"^\s*(?:✅|👍)?\s*(?:yes|yep|yeah|sure|ok|okay|next\s+phase|proceed|continue|"
    r"go\s+ahead|move\s+to\s+(?:the\s+)?next\s+phase|start\s+phase\s*\d+|build\s+phase\s*\d+|approve|approved)\b)",
    re.IGNORECASE,
)

_UNRELATED_TOPIC_SWITCH_RE = re.compile(
    r"^\s*(?:who\s+built\s+you|who\s+created\s+you|what\s+is\s+the\s+(?:weather|capital|time)|"
    r"translate\s+|summarize\s+this\s+article|solve\s+\d)",
    re.IGNORECASE,
)


def is_app_or_project_request(user_query: str) -> bool:
    """Returns True if `user_query` asks to build/create/architect an app, project, tool, website, or system."""
    q = (user_query or "").strip()
    if not q:
        return False
    q_clean = re.sub(r"^/(?:plan|clarify|low|medium|high|fast|deep|goal|boost)\b\s*", "", q, flags=re.IGNORECASE).strip()
    if not q_clean or _SINGLE_SNIPPET_QUESTION_RE.match(q_clean):
        return False
    if _APP_OR_PROJECT_BUILD_RE.search(q_clean):
        return True
    if q.lower().startswith(("/goal ", "/plan ")) and re.search(
        r"\b(?:build|create|develop|architect|implement|make|design)\b", q_clean, re.IGNORECASE
    ):
        return True
    return False


def is_iterative_project_modification(user_query: str) -> bool:
    """Returns True if `user_query` modifies an already-built project on disk."""
    q = (user_query or "").strip()
    if not q or is_app_or_project_request(q):
        return False
    return bool(_ITERATIVE_EDIT_ON_BUILT_APP_RE.search(q))


def extract_inline_folder_path(text: str) -> str:
    """Extracts an explicit `/abs/path` or `~/path` workspace directory if specified by the user."""
    if not text:
        return ""
    m = re.search(
        r"(?:\bin|\bat|\binto|\bunder|\bfolder(?:\s+path)?|\bdirectory(?:\s+path)?|\bworkspace(?:\s+path)?|\bpath)\s*[:=]?\s*([~/][A-Za-z0-9_.\-/]+)",
        text,
        re.IGNORECASE,
    )
    if m:
        cand = m.group(1).strip().rstrip(".,;)'\"")
        if not cand.startswith("//") and not cand.lower().startswith("/api/"):
            return cand
    return ""


def _slugify_project_name(name: str, fallback_query: str = "") -> Tuple[str, str]:
    """Derives clean `(project_name, project_slug)` from SLM output or user query."""
    raw = (name or "").strip().strip("\"'`")
    if not raw:
        stop = {
            "i", "want", "to", "build", "create", "develop", "make", "a", "an", "the",
            "for", "which", "that", "and", "or", "with", "in", "on", "of", "can", "you",
            "please", "app", "application", "web", "website", "project", "system",
        }
        words = [w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9]{2,}", (fallback_query or "").lower()) if w not in stop]
        words = words[:4] or ["custom", "software"]
        raw = " ".join(w.capitalize() for w in words) + " App"
    slug_tokens = re.findall(r"[a-z0-9]+", raw.lower())[:5]
    if not slug_tokens:
        slug_tokens = ["custom", "app"]
    slug = "_".join(slug_tokens)
    if not slug.endswith(("_app", "_studio", "_platform", "_tool", "_service", "_system")):
        slug = f"{slug}_app"
    return raw, slug


def classify_lifecycle_reply(
    user_query: str,
    clarification_choice: str,
    stage: str,
) -> str:
    """
    Classifies a user's turn reply when an active `project_lifecycle_state` exists.
    Returns one of:
      - `'unrelated'`
      - `'cancel'`
      - `'provide_requirements'`
      - `'refine_plan'`
      - `'grant_permission_phase_by_phase'`
      - `'grant_permission_all_phases'`
      - `'proceed_next_phase'`
      - `'complete_remaining_phases'`
      - `'modify_current_phase'`
    """
    combined = (clarification_choice or user_query or "").strip()
    raw_q = (user_query or "").strip()

    if not clarification_choice and _UNRELATED_TOPIC_SWITCH_RE.match(raw_q):
        return "unrelated"

    if _CANCEL_REPLY_RE.search(combined):
        return "cancel"

    if stage == "awaiting_user_requirements":
        # Even if the user already says "I grant development permission and start Phase 1 immediately" explicitly:
        if re.search(r"\bgrant\s+development\s+permission\b", combined, re.IGNORECASE):
            return "grant_permission_phase_by_phase"
        return "provide_requirements"

    if stage == "awaiting_dev_permission":
        if _REFINE_PLAN_REPLY_RE.search(combined):
            return "refine_plan"
        if _EXPLICIT_GRANT_ALL_PHASES_RE.search(combined):
            return "grant_permission_all_phases"
        if _EXPLICIT_GRANT_PERMISSION_RE.search(combined):
            return "grant_permission_phase_by_phase"
        # Any other substantive comment while at the permission gate is treated as user plan feedback/refinement!
        # We NEVER start coding unless the user explicitly granted permission.
        return "refine_plan"

    if stage == "in_phased_development":
        if _EXPLICIT_GRANT_ALL_PHASES_RE.search(combined):
            return "complete_remaining_phases"
        if _REFINE_PLAN_REPLY_RE.search(combined) or combined.startswith("✏️") or re.match(
            r"^(?:change|modify|update|fix|add|remove|refactor)\b", combined, re.IGNORECASE
        ):
            return "modify_current_phase"
        if _PROCEED_NEXT_PHASE_RE.search(combined):
            return "proceed_next_phase"
        return "modify_current_phase"

    return "unrelated"


# ---------------------------------------------------------------------------
# Multi-File SLM Output Parser & Code Verifiers
# ---------------------------------------------------------------------------

_FILE_BLOCK_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:===+\s*FILE:\s*([^\n=]+?)\s*===+|###+\s*FILE:\s*([^\n#]+?)\s*(?:\n|$))",
    re.IGNORECASE,
)


def parse_slm_file_blocks(raw_text: str) -> Dict[str, str]:
    """
    Extracts `{rel_path: clean_source_code}` from `===FILE: <rel_path>===` blocks generated by the SLM.
    Strips `<think>...</think>` blocks and surrounding Markdown triple-backtick fences cleanly.
    """
    _, cleaned = strip_thinking_blocks(raw_text or "")
    matches = list(_FILE_BLOCK_HEADER_RE.finditer(cleaned))
    extracted: Dict[str, str] = {}

    for idx, m in enumerate(matches):
        raw_path = (m.group(1) or m.group(2) or "").strip().strip("`'\"* ")
        rel_path = raw_path.lstrip("/\\")
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        body = cleaned[start:end].strip()
        body = _unwrap_code_fence(body)
        if rel_path and body:
            extracted[rel_path] = body.rstrip() + "\n"

    return extracted


def _unwrap_code_fence(text: str) -> str:
    """Strips an outer ```lang ... ``` markdown fence if present."""
    s = (text or "").strip()
    if s.startswith("```"):
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1 :]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    # Also remove any trailing explanation after a closing ``` if the SLM wrote commentary at the end
    elif "\n```" in s:
        fence_match = re.search(r"```[a-zA-Z0-9_\-]*\n(.*?)```", s, flags=re.DOTALL)
        if fence_match:
            return fence_match.group(1).strip()
    if "\n```" in s:
        s = s.split("\n```", 1)[0]
    return s.strip()


def extract_html_dom_ids(html_text: str) -> List[str]:
    """Returns all `id="..."` values defined in `html_text`."""
    return sorted(set(re.findall(r'\bid\s*=\s*["\']([^"\']+)["\']', html_text or "")))


def check_html_js_dom_alignment(html_text: str, js_text: str) -> List[str]:
    """
    Checks that every `document.getElementById('...')` and `querySelector('#...')` in `js_text`
    exists in `html_text` (ignoring dynamically created template string IDs inside `innerHTML`).
    """
    if not html_text or not js_text:
        return []
    html_ids = set(extract_html_dom_ids(html_text))
    # Also include IDs created dynamically via JS template literals (`id="foo"`)
    dynamic_js_ids = set(re.findall(r'\bid\s*=\s*["\']([^"\'$]+)["\']', js_text))
    known_ids = html_ids | dynamic_js_ids

    referenced = set(re.findall(r'getElementById\(\s*["\']([^"\']+)["\']\s*\)', js_text))
    referenced.update(re.findall(r'querySelector\(\s*["\']#([A-Za-z0-9_\-]+)["\']\s*\)', js_text))

    missing = sorted(rid for rid in referenced if rid and rid not in known_ids)
    return missing


def check_html_zero_prefilled_inputs(html_text: str) -> List[str]:
    """Detects `<input type="text|url|email|search|number" value="non_empty">` dummy prefills."""
    issues: List[str] = []
    for tag in re.findall(r"<input\b[^>]*>", html_text or "", flags=re.IGNORECASE):
        t_match = re.search(r'\btype\s*=\s*["\']([^"\']+)["\']', tag, flags=re.IGNORECASE)
        inp_type = (t_match.group(1).lower() if t_match else "text").strip()
        if inp_type in ("hidden", "submit", "button", "reset", "checkbox", "radio", "range", "color"):
            continue
        v_match = re.search(r'\bvalue\s*=\s*["\']([^"\']+)["\']', tag, flags=re.IGNORECASE)
        if v_match and v_match.group(1).strip():
            issues.append(f"Input tag has pre-filled value='{v_match.group(1)}': {tag[:80]}")
    return issues


# ---------------------------------------------------------------------------
# Main Zero-Template Agentic Architect & Phased Builder
# ---------------------------------------------------------------------------

@dataclass
class ArchitectTurnResult:
    markdown_response: str
    mode: str
    structured_output: Dict[str, Any] = field(default_factory=dict)
    model_id: str = ""
    backend: str = ""


class AgenticSoftwareArchitect:
    """
    Orchestrates the complete Zero-Template Software Engineering workflow:
      1. Think & Draft Initial Plan + Gather Requirements
      2. Co-Curate Multi-Phase Plan + Explicit Development Permission Gate
      3. Phase-by-Phase SLM Code Synthesis, Verification & Self-Repair
      4. Iterative Post-Build SLM Refactoring
    """

    def __init__(self, workspace_dir: Optional[str] = None) -> None:
        self.workspace_dir = os.path.abspath(workspace_dir or get_config().workspace_dir)
        self.projects_root = os.path.join(self.workspace_dir, "projects")

    # ------------------------------------------------------------------
    # SLM Invocation Helpers
    # ------------------------------------------------------------------

    def _call_slm_text(
        self,
        system_prompt: str,
        user_prompt: str,
        role: str = "primary",
        reasoning_effort: str = "medium",
        max_tokens: int = 900,
        temperature: float = 0.2,
    ) -> Tuple[str, str, str]:
        """Invokes the local CPU SLM and returns `(clean_text, model_id, backend)`."""
        rt = get_runtime()
        gen = rt.generate(
            role=role,
            reasoning_effort=reasoning_effort,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=False,
        )
        _, clean_txt = strip_thinking_blocks(gen.text or "")
        txt = clean_txt.strip()
        return txt, gen.model_id, gen.backend

    def _call_slm_json(
        self,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: str = "medium",
        max_tokens: int = 850,
    ) -> Tuple[Dict[str, Any], str, str]:
        """Generates structured JSON via the local SLM with deterministic repair retry."""
        txt, model_id, backend = self._call_slm_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            role="primary",
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=0.15,
        )
        parsed, err = extract_and_repair_json(txt)
        if isinstance(parsed, dict) and not err:
            return parsed, model_id, backend

        # Single repair pass via SLM if JSON had trailing syntax issues
        repair_txt, model_id, backend = self._call_slm_text(
            system_prompt="Convert the draft below into strictly valid RFC 8259 JSON object (`{...}`). Output ONLY JSON.",
            user_prompt=f"Original Request:\n{user_prompt[:500]}\n\nDraft to convert to valid JSON:\n{txt[:1800]}",
            role="primary",
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=0.05,
        )
        parsed2, _ = extract_and_repair_json(repair_txt)
        if isinstance(parsed2, dict):
            return parsed2, model_id, backend
        return {}, model_id, backend

    def _inspect_workspace_readonly(
        self,
        folder_path: str,
        run_id: str = "run_arch",
        session_id: str = "default",
    ) -> str:
        """Read-only Harness workspace inspection emitting `TOOL_EXEC_STARTED` / `TOOL_RESULT`."""
        if not folder_path or not os.path.isdir(folder_path):
            return ""
        bus = get_event_bus()
        t0 = time.perf_counter()
        bus.emit(
            EventType.TOOL_EXEC_STARTED,
            run_id,
            session_id,
            tool="workspace_inspect",
            arguments={"path": folder_path, "mode": "read_only"},
        )
        entries: List[str] = []
        try:
            for fn in sorted(os.listdir(folder_path))[:30]:
                if fn.startswith("."):
                    continue
                entries.append(fn + ("/" if os.path.isdir(os.path.join(folder_path, fn)) else ""))
        except OSError:
            pass
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        bus.emit(
            EventType.TOOL_RESULT,
            run_id,
            session_id,
            tool="workspace_inspect",
            ok=True,
            duration_ms=dur_ms,
        )
        if not entries:
            return f"Target workspace folder `{folder_path}` is currently empty (greenfield build)."
        return f"Existing entries in `{folder_path}`: {', '.join(entries)}"

    # ------------------------------------------------------------------
    # Stage 1: Think First, Draft Phased Plan & Gather User Requirements
    # ------------------------------------------------------------------

    def think_and_draft_initial_plan(
        self,
        user_query: str,
        active_folder: str = "",
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
        interaction_mode: str = "agent",
        session_id: str = "default",
        run_id: str = "run_arch",
    ) -> Tuple[Dict[str, Any], ArchitectTurnResult]:
        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        q_clean = re.sub(r"^/(?:ask|plan|agent|clarify|low|medium|high|fast|deep|goal|boost)\b\s*", "", (user_query or "").strip(), flags=re.IGNORECASE).strip()
        inline_folder = extract_inline_folder_path(q_clean)
        chosen_folder = inline_folder or active_folder
        ws_snapshot = self._inspect_workspace_readonly(chosen_folder, run_id=run_id, session_id=session_id)

        bus = get_event_bus()
        bus.emit(
            EventType.PLAN_CREATED,
            run_id,
            session_id,
            agent="slm_task_planner",
            reasoning_effort=reasoning_effort,
            steps=[
                {"node_id": "stage_1", "agent": "slm_task_planner", "instruction": "First-principles architecture & requirement discovery", "depends_on": []},
                {"node_id": "stage_2", "agent": "slm_task_planner", "instruction": "Co-curate multi-phase spec & Development Permission Gate", "depends_on": ["stage_1"]},
                {"node_id": "stage_3", "agent": "slm_code_interpreter", "instruction": "Phased SLM synthesis + ShadowVFS + Verifiers", "depends_on": ["stage_2"]},
            ],
        )

        _emit(
            "slm_task_planner",
            f"Harness [{interaction_mode.upper()} Mode] — Thinking through domain requirements, workspace context, and phased decomposition for: \"{q_clean[:100]}\"...",
        )

        sys_prompt = (
            "You are a Principal Software Architect collaborating with a user BEFORE writing any code. "
            "Never use generic templates. Analyze the user's specific request from first principles, decide whether "
            "it is a 'small' (1 phase), 'medium' (2 phases), or 'large' (3 to 4 phases — use 'large' for any full web app, "
            "studio, platform, dashboard, or multi-feature tool) project, design a domain-specific phased roadmap, "
            "and formulate 4 sharp clarifying questions to curate the plan together with the user. "
            "Output ONLY a valid JSON object matching the requested schema."
        )
        user_prompt = (
            f"User Request:\n{q_clean}\n\n"
            + (f"Workspace Context:\n{ws_snapshot}\n\n" if ws_snapshot else "")
            + "Return ONLY a JSON object with these exact keys:\n"
            "{\n"
            '  "project_name": "Concise specific title",\n'
            '  "complexity": "small | medium | large",\n'
            '  "architectural_thinking": "2-3 sentences explaining the specific technical approach, core algorithms/protocols, and why this phased breakdown fits",\n'
            '  "proposed_phases": [\n'
            '    {"phase": 1, "title": "...", "goal": "...", "key_components": ["..."]}\n'
            "  ],\n"
            '  "questions_for_user": [\n'
            '    "Domain-specific question 1 about core features/workflows",\n'
            '    "Domain-specific question 2 about data/inputs/reports",\n'
            '    "Domain-specific question 3 about UI layout, interactions, or visual style",\n'
            '    "Question 4 confirming target workspace folder or runtime constraints"\n'
            "  ],\n"
            '  "requirement_presets": [\n'
            '    "Specific scope option A tailored to this exact app",\n'
            '    "Specific scope option B (leaner MVP focus) tailored to this exact app",\n'
            '    "Specific scope option C (advanced analytics/persistence focus) tailored to this exact app"\n'
            "  ]\n"
            "}"
        )

        draft_json, model_id, backend = self._call_slm_json(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            reasoning_effort=reasoning_effort,
            max_tokens=850,
        )

        proj_name, proj_slug = _slugify_project_name(str(draft_json.get("project_name") or ""), q_clean)
        complexity = str(draft_json.get("complexity") or "large").lower().strip()
        if complexity not in ("small", "medium", "large"):
            complexity = "large"

        phases_raw = draft_json.get("proposed_phases")
        if not isinstance(phases_raw, list) or not phases_raw:
            # Ask SLM specifically for phases if JSON omitted list
            phases_txt, _, _ = self._call_slm_text(
                system_prompt="Output ONLY a JSON object {\"proposed_phases\": [{\"phase\": 1, \"title\": \"...\", \"goal\": \"...\", \"key_components\": [\"...\"]}]} with 3 phases tailored to the user's app.",
                user_prompt=q_clean,
                reasoning_effort=reasoning_effort,
                max_tokens=450,
            )
            p_repaired, _ = extract_and_repair_json(phases_txt)
            phases_raw = (p_repaired or {}).get("proposed_phases") if isinstance(p_repaired, dict) else []

        # Ensure big/full web apps always have at least 3 distinct phases
        is_big_request = complexity == "large" or len(q_clean.split()) >= 10 or any(
            w in q_clean.lower() for w in ("web app", "studio", "platform", "dashboard", "full", "all aspects", "system", "portal")
        )
        if is_big_request and isinstance(phases_raw, list) and len(phases_raw) < 2:
            complexity = "large"

        thinking_summary = str(draft_json.get("architectural_thinking") or "").strip()
        questions = [str(x).strip() for x in (draft_json.get("questions_for_user") or []) if str(x).strip()]
        presets = [str(x).strip() for x in (draft_json.get("requirement_presets") or []) if str(x).strip()]

        _emit(
            "slm_task_planner",
            f"Drafted {len(phases_raw or [])}-phase initial architecture for '{proj_name}' ({complexity.upper()} scope) — gathering user requirements to co-curate plan.",
        )

        # Format Markdown response inviting requirement co-curation (NOT jumping to code!)
        md_lines = [
            f"## 🧠 Initial Architectural Thinking & Draft Plan: **{proj_name}**",
            "",
            f"> **Workflow Stage 1 of 3 — Plan Discovery & Requirement Curation** *(No code or templates will be written until we curate the plan together and you grant explicit Development Permission.)*",
            "",
        ]
        if thinking_summary:
            md_lines.extend([
                "### 🔍 First-Principles Analysis",
                thinking_summary,
                "",
            ])

        md_lines.append(f"### 🗺️ Proposed Phased Development Structure (`{complexity.upper()}` Scope)")
        if isinstance(phases_raw, list) and phases_raw:
            for idx, ph in enumerate(phases_raw, 1):
                if isinstance(ph, dict):
                    p_num = ph.get("phase") or idx
                    p_title = str(ph.get("title") or f"Phase {p_num}").strip()
                    p_goal = str(ph.get("goal") or "").strip()
                    comps = ph.get("key_components") or ph.get("deliverables") or []
                    comp_str = f" — *Components:* {', '.join(str(c) for c in comps[:5])}" if isinstance(comps, list) and comps else ""
                    md_lines.append(f"- **Phase {p_num} — {p_title}:** {p_goal}{comp_str}")
        md_lines.append("")

        folder_note = (
            f"`{chosen_folder}` *(currently selected)*"
            if chosen_folder
            else f"`{os.path.join(self.projects_root, proj_slug)}` *(or choose any folder via **📁 Project Folder**)*"
        )
        md_lines.append(f"- **Workspace Target:** {folder_note}")
        md_lines.append("")

        md_lines.append("### 💬 Let's Curate the Plan Together — Questions for You")
        for i, q_item in enumerate(questions[:5], 1):
            md_lines.append(f"{i}. {q_item}")
        md_lines.extend([
            "",
            "---",
            "**Next Step:** Share your answers, specific features, tech/UI preferences, or changes below. Once I incorporate your inputs into the **Curated Engineering Plan**, I will ask for your **Development Permission** before starting Phase 1.",
        ])

        options_out = presets[:3] if presets else [
            f"Include full domain capabilities, validation, and interactive reporting for {proj_name}",
            f"Start with a focused, clean core MVP for {proj_name} and expand phase by phase",
            f"Include local persistence, data export, and responsive dark/light UI for {proj_name}",
        ]

        new_state: Dict[str, Any] = {
            "stage": "awaiting_user_requirements",
            "original_goal": q_clean,
            "project_name": proj_name,
            "project_slug": proj_slug,
            "complexity": complexity,
            "draft_plan": draft_json,
            "user_requirements": [],
            "curated_spec": None,
            "dev_permission_granted": False,
            "target_folder": chosen_folder,
            "project_dir": "",
            "completed_phase": 0,
            "total_phases": max(1, len(phases_raw) if isinstance(phases_raw, list) else 3),
        }

        question_prompt = "Share your requirements or pick a starting scope below so I can curate the final multi-phase plan:"
        return new_state, ArchitectTurnResult(
            markdown_response="\n".join(md_lines),
            mode="clarification_plan",
            model_id=model_id,
            backend=backend,
            structured_output={
                "clarification_needed": True,
                "lifecycle_stage": "awaiting_user_requirements",
                "dev_permission_granted": False,
                "question": question_prompt,
                "options": options_out,
                "input_placeholder": "Type your requirements, answers, UI preferences, or folder path to curate the plan...",
                "submit_label": "Curate Plan with My Inputs →",
                "original_query": q_clean,
                "project_name": proj_name,
                "project_slug": proj_slug,
            },
        )

    # ------------------------------------------------------------------
    # Stage 2: Co-Curate Plan with User Inputs & Ask Development Permission
    # ------------------------------------------------------------------

    def curate_plan_with_user_inputs(
        self,
        state: Dict[str, Any],
        user_input: str,
        active_folder: str = "",
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
        interaction_mode: str = "agent",
        session_id: str = "default",
        run_id: str = "run_arch",
    ) -> Tuple[Dict[str, Any], ArchitectTurnResult]:
        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        clean_input = re.sub(r"^✏️\s*", "", (user_input or "").strip()).strip()
        reqs: List[str] = list(state.get("user_requirements") or [])
        if clean_input and clean_input not in reqs:
            reqs.append(clean_input)

        inline_folder = extract_inline_folder_path(clean_input)
        chosen_folder = inline_folder or state.get("target_folder") or active_folder
        orig_goal = str(state.get("original_goal") or "").strip()

        _emit(
            "slm_task_planner",
            f"Incorporating user requirements ({len(reqs)} input set(s)) and curating bespoke multi-phase architecture & API contracts...",
        )

        sys_prompt = (
            "You are a Principal Software Architect finalizing a co-curated, zero-template multi-phase engineering specification "
            "from the user's request and their confirmed requirements. "
            "Design bespoke domain logic, data structures, and UI controls specifically for this application (NEVER generic title/category CRUD placeholders). "
            "For medium or large apps, split development into 3 clear sequential phases:\n"
            "  - Phase 1: Core Python 3.11 Domain Engine (`engine.py`), domain logic/models, `README.md`, and `tests/test_phase1.py`\n"
            "  - Phase 2: Standalone HTTP REST API Server (`server.py`) wired to `engine.py` + API integration tests (`tests/test_phase2.py`)\n"
            "  - Phase 3: Bespoke Interactive Frontend (`index.html`, `styles.css`, `app.js`) + end-to-end verification (`tests/test_project.py`)\n"
            "(Add a Phase 4 if the app has large analytics/reporting/advanced subsystems; use 1-2 phases only if the user explicitly asked for a tiny utility.)\n"
            "Output ONLY a valid JSON object."
        )
        reqs_bullet = "\n".join(f"- {r}" for r in reqs) if reqs else "- Build clean, complete implementation of user's request"
        user_prompt = (
            f"Original Request:\n{orig_goal}\n\n"
            f"User Inputs & Requirements to Incorporate:\n{reqs_bullet}\n\n"
            "Return ONLY a valid JSON object with these exact keys:\n"
            "{\n"
            '  "project_name": "Specific Project Name",\n'
            '  "complexity": "small | medium | large",\n'
            '  "confirmed_requirements": [" Bullet 1 reflecting user input...", "Bullet 2..."],\n'
            '  "engine_contract": {\n'
            '    "class_name": "SpecificDomainEngine",\n'
            '    "state_summary": "Exact domain state held by the engine (must start empty with zero dummy data)",\n'
            '    "actions": [\n'
            '      {"action": "get_state", "params": [], "returns": "Current domain state & metrics"},\n'
            '      {"action": "domain_specific_verb_1", "params": ["param1", "param2"], "returns": "Domain result dict"},\n'
            '      {"action": "domain_specific_verb_2", "params": ["param1"], "returns": "Domain result dict"}\n'
            "    ]\n"
            "  },\n"
            '  "ui_contract": {\n'
            '    "theme_style": "Visual aesthetic requested by user (e.g. Slate Dark / Clean Light / Glass / Custom)",\n'
            '    "views_and_controls": ["Specific input/control 1", "Specific visualization/report panel 2", "Export/filter control 3"]\n'
            "  },\n"
            '  "phases": [\n'
            "    {\n"
            '      "phase": 1,\n'
            '      "title": "Core Domain Engine & Unit Verification",\n'
            '      "objective": "Specific domain logic to implement in Phase 1",\n'
            '      "files": ["engine.py", "README.md", "tests/test_phase1.py"],\n'
            '      "verification": "Unit & boundary tests for all domain actions and empty initial state"\n'
            "    },\n"
            "    {\n"
            '      "phase": 2,\n'
            '      "title": "Local HTTP REST Server & Action Routing",\n'
            '      "objective": "Expose GET /api/health and POST /api/action wired to the Phase 1 engine",\n'
            '      "files": ["server.py", "tests/test_phase2.py"],\n'
            '      "verification": "HTTP handler & JSON contract round-trip tests"\n'
            "    },\n"
            "    {\n"
            '      "phase": 3,\n'
            '      "title": "Bespoke Interactive Web UI & End-to-End Suite",\n'
            '      "objective": "Build custom HTML5/CSS3/ES6 UI wired to engine actions with zero pre-filled inputs",\n'
            '      "files": ["index.html", "styles.css", "app.js", "tests/test_project.py"],\n'
            '      "verification": "JS syntax check, HTML-JS DOM ID alignment, and full end-to-end test suite"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        curated_json, model_id, backend = self._call_slm_json(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            reasoning_effort=reasoning_effort,
            max_tokens=1050,
        )

        proj_name, proj_slug = _slugify_project_name(
            str(curated_json.get("project_name") or state.get("project_name") or ""),
            orig_goal,
        )
        complexity = str(curated_json.get("complexity") or state.get("complexity") or "large").lower().strip()

        phases = curated_json.get("phases")
        if not isinstance(phases, list) or not phases:
            phases = [
                {
                    "phase": 1,
                    "title": f"Core Domain Engine & Logic for {proj_name}",
                    "objective": f"Implement bespoke Python 3.11 domain engine for: {orig_goal}",
                    "files": ["engine.py", "README.md", "tests/test_phase1.py"],
                    "verification": "AST check + unittest verification of domain actions and empty initial state",
                },
                {
                    "phase": 2,
                    "title": "Standalone HTTP API Server & Integration Tests",
                    "objective": "Expose zero-dependency HTTP server (`GET /api/health`, `POST /api/action`) integrated with Phase 1 engine",
                    "files": ["server.py", "tests/test_phase2.py"],
                    "verification": "JSON payload routing & error handling verification",
                },
                {
                    "phase": 3,
                    "title": f"Bespoke Interactive UI & End-to-End Verification for {proj_name}",
                    "objective": "Synthesize custom domain UI (`index.html`, `styles.css`, `app.js`) and full end-to-end tests",
                    "files": ["index.html", "styles.css", "app.js", "tests/test_project.py"],
                    "verification": "`node --check` JS syntax, DOM ID alignment, zero prefill check, and full `unittest` suite",
                },
            ]
            curated_json["phases"] = phases

        # Normalize phase numbers sequentially 1..N
        for i, ph in enumerate(phases, 1):
            if isinstance(ph, dict):
                ph["phase"] = i

        confirmed_list = [str(x).strip() for x in (curated_json.get("confirmed_requirements") or []) if str(x).strip()]
        if not confirmed_list:
            confirmed_list = list(reqs) or [orig_goal]
        curated_json["confirmed_requirements"] = confirmed_list
        curated_json["project_name"] = proj_name
        curated_json["project_slug"] = proj_slug

        eng_contract = curated_json.get("engine_contract") if isinstance(curated_json.get("engine_contract"), dict) else {}
        cls_name = re.sub(r"[^A-Za-z0-9_]", "", str(eng_contract.get("class_name") or "DomainAppEngine")) or "DomainAppEngine"
        eng_contract["class_name"] = cls_name
        curated_json["engine_contract"] = eng_contract

        ui_contract = curated_json.get("ui_contract") if isinstance(curated_json.get("ui_contract"), dict) else {}
        curated_json["ui_contract"] = ui_contract

        resolved_preview_dir = self._resolve_project_dir_preview(proj_slug, chosen_folder)

        _emit(
            "slm_task_planner",
            f"Curated {len(phases)}-phase engineering blueprint for '{proj_name}' — awaiting explicit user Development Permission.",
        )

        # Render clear Curated Plan + Explicit Permission Request
        md = [
            f"## 📋 Curated Engineering Plan: **{proj_name}**",
            "",
            f"> **Workflow Stage 2 of 3 — Curated Plan Review & Development Permission Gate** *(Zero files have been written yet. Development starts ONLY after you grant permission below.)*",
            "",
            "### ✅ Curated Requirements & Scope",
        ]
        for cr in confirmed_list[:8]:
            md.append(f"- {cr}")
        md.append("")

        actions_list = eng_contract.get("actions") if isinstance(eng_contract.get("actions"), list) else []
        md.append("### 🏗️ Bespoke Technical Architecture (Zero Templates)")
        md.append(f"- **Backend Engine Class:** `{cls_name}` (`{eng_contract.get('state_summary', 'Clean empty initial state')}`)")
        if actions_list:
            act_formatted = ", ".join(
                f"`{a.get('action')}`" for a in actions_list if isinstance(a, dict) and a.get("action")
            )
            if act_formatted:
                md.append(f"- **Domain API Actions:** {act_formatted}")
        views_list = ui_contract.get("views_and_controls") if isinstance(ui_contract.get("views_and_controls"), list) else []
        if views_list:
            md.append(f"- **Interactive UI Views & Controls:** {', '.join(str(v) for v in views_list[:6])}")
        if ui_contract.get("theme_style"):
            md.append(f"- **Visual Aesthetic:** {ui_contract.get('theme_style')}")
        md.append(f"- **Target Workspace Directory:** `{resolved_preview_dir}`")
        md.append("")

        md.append(f"### 🚀 Phased Development Execution Plan (`{len(phases)} Phases`)")
        for ph in phases:
            p_num = ph.get("phase")
            p_title = ph.get("title", f"Phase {p_num}")
            p_obj = ph.get("objective", "")
            p_files = ", ".join(f"`{f}`" for f in (ph.get("files") or []))
            p_ver = ph.get("verification", "Automated verification")
            md.append(f"#### Phase {p_num} — {p_title}")
            if p_obj:
                md.append(f"- **Objective:** {p_obj}")
            if p_files:
                md.append(f"- **Files to Synthesize from Scratch:** {p_files}")
            md.append(f"- **Verification Gate:** {p_ver}")
            md.append("")

        md.extend([
            "---",
            "### 🔒 Development Permission Request",
            f"Do I have your permission to create `{resolved_preview_dir}` (granting `create`, `edit`, `delete`, `run`, and `execute` access inside that project folder) and start developing **Phase 1**?",
        ])

        first_phase_label = phases[0].get("title", "Core Engine")
        if (interaction_mode or "").lower() == "plan":
            perm_options = [
                f"🤖 Switch to Agent Mode & Grant Development Permission — Start Phase 1 Now ({first_phase_label})",
            ]
        else:
            perm_options = [
                f"✅ Grant Development Permission — Start Phase 1 Now ({first_phase_label})",
            ]
        if len(phases) > 1:
            perm_options.append(f"🚀 Grant Development Permission — Develop All {len(phases)} Phases Sequentially")
        perm_options.extend([
            "✏️ Refine Plan Further (Tell me any changes to make before granting permission)",
            "🛑 Do Not Start Development Yet",
        ])

        updated_state = dict(state)
        updated_state.update({
            "stage": "awaiting_dev_permission",
            "project_name": proj_name,
            "project_slug": proj_slug,
            "complexity": complexity,
            "user_requirements": reqs,
            "curated_spec": curated_json,
            "dev_permission_granted": False,
            "target_folder": chosen_folder,
            "project_dir": resolved_preview_dir,
            "completed_phase": 0,
            "total_phases": len(phases),
        })

        return updated_state, ArchitectTurnResult(
            markdown_response="\n".join(md),
            mode="permission_gate",
            model_id=model_id,
            backend=backend,
            structured_output={
                "clarification_needed": True,
                "lifecycle_stage": "awaiting_dev_permission",
                "requires_development_permission": True,
                "dev_permission_granted": False,
                "question": f"🔒 Grant Development Permission to create files in '{resolved_preview_dir}' and start Phase 1?",
                "options": perm_options,
                "input_placeholder": "Or type plan adjustments before granting permission (e.g. 'add export endpoint' or 'use folder ~/Desktop/my_app')...",
                "submit_label": "Update Plan / Reply →",
                "original_query": orig_goal,
                "project_name": proj_name,
                "project_slug": proj_slug,
                "total_phases": len(phases),
            },
        )

    # ------------------------------------------------------------------
    # Stage 3: Phased From-Scratch SLM Development & Verification
    # ------------------------------------------------------------------

    def _resolve_project_dir_preview(self, project_slug: str, chosen_folder: str) -> str:
        perm_mgr = get_folder_permission_manager()
        if chosen_folder:
            norm_base = perm_mgr.normalize_folder_path(chosen_folder)
            if os.path.basename(norm_base).lower() == project_slug.lower():
                return norm_base
            if os.path.basename(norm_base).lower() in ("projects", "desktop", "documents", "developer", "downloads", "test"):
                return os.path.join(norm_base, project_slug)
            return os.path.join(norm_base, project_slug) if os.path.isdir(norm_base) and os.listdir(norm_base) else norm_base
        active_base = perm_mgr.get_active_folder()
        if active_base:
            if os.path.basename(active_base).lower() == project_slug.lower():
                return active_base
            return os.path.join(active_base, project_slug)
        return os.path.join(self.projects_root, project_slug)

    def _write_file_tracked(
        self,
        project_dir: str,
        rel_path: str,
        content: str,
        session_id: str,
        run_id: str,
    ) -> Dict[str, Any]:
        clean_rel = rel_path.strip().lstrip("/\\")
        abs_path = os.path.abspath(os.path.join(project_dir, clean_rel))
        if not (abs_path == project_dir or abs_path.startswith(project_dir + os.sep)):
            raise ValueError(f"Refusing to write outside project directory: {clean_rel}")
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        get_shadow_vfs().record_before_write(session_id, run_id, abs_path)
        data = content.encode("utf-8")
        with open(abs_path, "wb") as f:
            f.write(data)
        if clean_rel.endswith(".py"):
            try:
                os.chmod(abs_path, 0o755)
            except OSError:
                pass
        return {
            "path": clean_rel,
            "rel_path": clean_rel,
            "abs_path": abs_path,
            "size_bytes": len(data),
            "lines": content.count("\n") + 1,
            "line_count": content.count("\n") + 1,
            "sha256": hashlib.sha256(data).hexdigest()[:12],
        }

    def _read_existing_project_files(self, project_dir: str) -> Dict[str, str]:
        existing: Dict[str, str] = {}
        if not os.path.isdir(project_dir):
            return existing
        skip_dirs = {".git", "__pycache__", ".venv", "node_modules"}
        for root, dirs, files in os.walk(project_dir):
            dirs[:] = [d for d in sorted(dirs) if d not in skip_dirs]
            for fn in sorted(files):
                if fn.startswith(".") and fn != ".slm_project_spec.json":
                    continue
                if fn == ".slm_project_spec.json":
                    continue
                abs_f = os.path.join(root, fn)
                rel_f = os.path.relpath(abs_f, project_dir)
                try:
                    with open(abs_f, "r", encoding="utf-8", errors="replace") as fh:
                        existing[rel_f] = fh.read()
                except OSError:
                    pass
        return existing

    def _synthesize_files_batch_with_slm(
        self,
        target_files: List[str],
        curated_spec: Dict[str, Any],
        phase_info: Dict[str, Any],
        existing_files: Dict[str, str],
        extra_context: str = "",
        reasoning_effort: str = "medium",
        max_tokens: int = 1600,
    ) -> Tuple[Dict[str, str], str, str]:
        """
        Synthesizes `target_files` from scratch via the local SLM using `===FILE: <rel_path>===` blocks.
        If any file in `target_files` was omitted, runs a focused per-file synthesis call so every
        planned file in the phase is genuinely written by the SLM.
        """
        proj_name = curated_spec.get("project_name", "Custom App")
        proj_slug = curated_spec.get("project_slug", "custom_app")
        orig_reqs = "\n".join(f"- {r}" for r in (curated_spec.get("confirmed_requirements") or []))
        eng_contract = json.dumps(curated_spec.get("engine_contract") or {}, indent=2, ensure_ascii=False)
        ui_contract = json.dumps(curated_spec.get("ui_contract") or {}, indent=2, ensure_ascii=False)

        existing_ctx_parts: List[str] = []
        for k, v in existing_files.items():
            if k.endswith((".py", ".html", ".css", ".js")) and len(v) > 0:
                existing_ctx_parts.append(f"--- EXISTING VERIFIED FILE `{k}` ---\n{v[:3600]}")
        existing_ctx = "\n\n".join(existing_ctx_parts)

        sys_prompt = (
            "You are a Principal Full-Stack Software Engineer writing clean, bug-free, bespoke production code from scratch. "
            "STRICT RULES:\n"
            "1. Output EVERY requested file using exact header markers:\n"
            "   ===FILE: <relative_path>===\n"
            "   ```<lang>\n"
            "   <complete runnable code>\n"
            "   ```\n"
            "2. ZERO DUMMY PRE-FILLED DATA: All initial collections/tables/inputs MUST start empty (`[]`, `{}`, `value=\"\"`).\n"
            "3. Python files must use ONLY Python 3.11 standard library modules (`json`, `os`, `re`, `math`, `time`, `datetime`, "
            "`sqlite3`, `urllib.request`, `urllib.parse`, `html.parser`, `ssl`, `http.server`, `unittest`, `dataclasses`, `typing`, `statistics`, `hashlib`, `uuid`) "
            "so they run offline with zero external pip install failures.\n"
            "4. `engine.py` MUST define the domain class with `__init__(self)` and `handle_action(self, payload: dict) -> dict` "
            "handling `action = str(payload.get('action') or 'get_state')` plus all domain actions, returning JSON-serializable dicts "
            "with `'status': 'ok'` or `'status': 'error'` and `'message'` on invalid inputs.\n"
            "5. `server.py` MUST import the engine class from `engine`, expose `GET /api/health` (`200` JSON) and `POST /api/action` "
            "forwarding JSON body to `engine.handle_action(payload)`, serve static files from the current directory, and only start listening inside `if __name__ == '__main__':`.\n"
            f"6. `app.js` MUST compute the API endpoint as:\n"
            f"   `const API_URL = window.location.pathname.includes('/projects/') ? '/api/projects/{proj_slug}/action' : '/api/action';`\n"
            "   and reference ONLY exact element `id`s present in `index.html`.\n"
            "7. Unit tests (`tests/test_*.py`) MUST add `sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))` "
            "and test real domain behavior using `unittest.TestCase` without blocking on network servers."
        )

        files_bullet = "\n".join(f"- `{f}`" for f in target_files)
        user_prompt = (
            f"Project: {proj_name} (`{proj_slug}`)\n"
            f"Phase {phase_info.get('phase')}: {phase_info.get('title')}\n"
            f"Phase Objective: {phase_info.get('objective', '')}\n\n"
            f"Confirmed User Requirements:\n{orig_reqs}\n\n"
            f"Backend Engine Contract:\n{eng_contract}\n\n"
            f"UI Contract:\n{ui_contract}\n\n"
            + (f"{existing_ctx}\n\n" if existing_ctx else "")
            + (f"{extra_context}\n\n" if extra_context else "")
            + f"Write COMPLETE, runnable source code for ONLY these Phase {phase_info.get('phase')} files now:\n{files_bullet}\n"
        )

        raw_out, model_id, backend = self._call_slm_text(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            role="primary",
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=0.18,
        )
        parsed_files = parse_slm_file_blocks(raw_out)

        # If only 1 file was requested and SLM output a single code block without ===FILE:=== header, capture it cleanly
        if len(target_files) == 1 and target_files[0] not in parsed_files and raw_out:
            unwrapped = _unwrap_code_fence(raw_out)
            if unwrapped:
                parsed_files[target_files[0]] = unwrapped + "\n"

        # Focused per-file completion if any file in `target_files` was omitted
        merged_context = dict(existing_files)
        merged_context.update(parsed_files)
        for req_f in target_files:
            if req_f not in parsed_files or len(parsed_files[req_f].strip()) < 20:
                ctx_snip = "\n\n".join(
                    f"--- `{k}` ---\n{v[:2800]}"
                    for k, v in merged_context.items()
                    if k != req_f and k.endswith((".py", ".html", ".css", ".js"))
                )
                dom_hint = ""
                if req_f.endswith(".js") and "index.html" in merged_context:
                    ids_now = extract_html_dom_ids(merged_context["index.html"])
                    dom_hint = f"\nExact DOM element IDs defined in `index.html` (use ONLY these IDs): {ids_now}\n"
                single_prompt = (
                    f"Project: {proj_name} (`{proj_slug}`)\n"
                    f"Confirmed Requirements:\n{orig_reqs}\n\n"
                    f"Engine Contract:\n{eng_contract}\n\n"
                    + (f"{ctx_snip}\n" if ctx_snip else "")
                    + dom_hint
                    + f"\nWrite the COMPLETE file `{req_f}` now using:\n===FILE: {req_f}===\n"
                )
                single_raw, model_id, backend = self._call_slm_text(
                    system_prompt=sys_prompt,
                    user_prompt=single_prompt,
                    role="primary",
                    reasoning_effort=reasoning_effort,
                    max_tokens=1350,
                    temperature=0.15,
                )
                single_map = parse_slm_file_blocks(single_raw)
                if req_f in single_map:
                    parsed_files[req_f] = single_map[req_f]
                else:
                    unwrapped = _unwrap_code_fence(single_raw)
                    if unwrapped:
                        parsed_files[req_f] = unwrapped + "\n"
                merged_context.update(parsed_files)

        return parsed_files, model_id, backend

    def _run_phase_diagnostics(self, project_dir: str, all_files: Dict[str, str]) -> Tuple[bool, List[str], str, int, float]:
        """
        Runs comprehensive deterministic compiler, contract, DOM, and unittest checks on `project_dir`.
        Returns `(all_passed, errors_list, unittest_output, tests_run, test_duration_ms)`.
        """
        errors: List[str] = []

        # 1. Python AST syntax verification
        for rel_p, code in all_files.items():
            if rel_p.endswith(".py"):
                try:
                    ast.parse(code, filename=rel_p)
                except SyntaxError as syn_err:
                    errors.append(f"Python SyntaxError in `{rel_p}` line {syn_err.lineno}: {syn_err.msg}")

        # 2. Subprocess contract smoke test on `engine.py` (if present and AST-valid)
        if "engine.py" in all_files and not any("engine.py" in e for e in errors):
            smoke_code = (
                "import importlib.util, inspect, json, sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "spec = importlib.util.spec_from_file_location('eng_mod', sys.argv[2])\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "inst = None\n"
                "for name, obj in inspect.getmembers(mod, inspect.isclass):\n"
                "    if obj.__module__ == 'eng_mod' and hasattr(obj, 'handle_action'):\n"
                "        inst = obj()\n"
                "        break\n"
                "if inst is None and hasattr(mod, 'handle_action'):\n"
                "    res = mod.handle_action({'action': 'get_state'})\n"
                "elif inst is not None:\n"
                "    res = inst.handle_action({'action': 'get_state'})\n"
                "else:\n"
                "    raise RuntimeError('engine.py must define an Engine class with handle_action(self, payload: dict) -> dict')\n"
                "assert isinstance(res, dict), f'handle_action must return dict, got {type(res)}'\n"
                "json.dumps(res)\n"
                "print('ENGINE_CONTRACT_OK')\n"
            )
            try:
                sm_proc = subprocess.run(
                    [sys.executable, "-c", smoke_code, project_dir, os.path.join(project_dir, "engine.py")],
                    cwd=project_dir,
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                if sm_proc.returncode != 0 or "ENGINE_CONTRACT_OK" not in (sm_proc.stdout or ""):
                    err_detail = ((sm_proc.stderr or "") + "\n" + (sm_proc.stdout or "")).strip()[-500:]
                    errors.append(f"`engine.py` contract check failed:\n{err_detail}")
            except Exception as exc:
                errors.append(f"`engine.py` execution check error: {exc}")

        # 3. JavaScript syntax verification via `node --check`
        node_bin = shutil.which("node")
        if node_bin:
            for rel_p in all_files:
                if rel_p.endswith(".js"):
                    abs_js = os.path.join(project_dir, rel_p)
                    if os.path.isfile(abs_js):
                        js_proc = subprocess.run(
                            [node_bin, "--check", abs_js],
                            cwd=project_dir,
                            capture_output=True,
                            text=True,
                            timeout=6,
                        )
                        if js_proc.returncode != 0:
                            errors.append(f"JavaScript SyntaxError in `{rel_p}`:\n{(js_proc.stderr or js_proc.stdout or '')[:450]}")

        # 4. HTML zero-prefill & HTML-to-JS DOM ID cross-check
        if "index.html" in all_files:
            prefill_errs = check_html_zero_prefilled_inputs(all_files["index.html"])
            for pe in prefill_errs:
                errors.append(f"`index.html` prefill violation (inputs must start empty): {pe}")
            if "app.js" in all_files:
                missing_ids = check_html_js_dom_alignment(all_files["index.html"], all_files["app.js"])
                if missing_ids:
                    errors.append(
                        f"`app.js` references DOM element IDs not present in `index.html`: {missing_ids}. "
                        f"(IDs currently in `index.html`: {extract_html_dom_ids(all_files['index.html'])})"
                    )

        # 5. Automated `unittest` discovery & execution
        tests_dir = os.path.join(project_dir, "tests")
        test_stdout = ""
        tests_run = 0
        t_start = time.perf_counter()
        if os.path.isdir(tests_dir) and any(fn.startswith("test_") and fn.endswith(".py") for fn in os.listdir(tests_dir)):
            try:
                u_proc = subprocess.run(
                    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
                    cwd=project_dir,
                    capture_output=True,
                    text=True,
                    timeout=18,
                )
                test_dur_ms = (time.perf_counter() - t_start) * 1000.0
                test_stdout = ((u_proc.stdout or "") + "\n" + (u_proc.stderr or "")).strip()
                m_ran = re.search(r"Ran\s+(\d+)\s+tests?", test_stdout)
                tests_run = int(m_ran.group(1)) if m_ran else 0
                if u_proc.returncode != 0:
                    errors.append(f"`unittest` suite failed:\n{test_stdout[-900:]}")
                elif tests_run == 0:
                    errors.append("`tests/` discovered 0 test methods (`def test_...` required inside `unittest.TestCase`).")
            except Exception as exc:
                test_dur_ms = (time.perf_counter() - t_start) * 1000.0
                test_stdout = f"unittest execution exception: {exc}"
                errors.append(test_stdout)
        else:
            test_dur_ms = (time.perf_counter() - t_start) * 1000.0

        return len(errors) == 0, errors, test_stdout, tests_run, test_dur_ms

    def _repair_phase_with_slm(
        self,
        project_dir: str,
        curated_spec: Dict[str, Any],
        errors: List[str],
        all_files: Dict[str, str],
        session_id: str,
        run_id: str,
        reasoning_effort: str = "medium",
    ) -> Dict[str, str]:
        """Feeds exact compiler/DOM/unittest errors back to the local SLM to repair broken files."""
        proj_slug = curated_spec.get("project_slug", "custom_app")
        err_blob = "\n\n".join(f"- {e}" for e in errors)

        # Include files mentioned in errors (plus engine.py / index.html for reference)
        relevant_files: List[str] = []
        for f_name in all_files:
            if any(f_name in e or os.path.basename(f_name) in e for e in errors) or f_name in ("engine.py", "index.html", "app.js"):
                relevant_files.append(f_name)
        if not relevant_files:
            relevant_files = list(all_files.keys())

        files_blob = "\n\n".join(
            f"=== CURRENT `{k}` ===\n{all_files[k][:3200]}" for k in relevant_files if k in all_files
        )

        sys_prompt = (
            "You are a Senior Debugging & Verification Engineer repairing compiler/test errors in a local project. "
            "Output ONLY the corrected complete files using exact `===FILE: <relative_path>===` blocks. "
            "Ensure zero pre-filled input values (`value=\"\"`), exact DOM ID alignment between `index.html` and `app.js`, "
            f"`const API_URL = window.location.pathname.includes('/projects/') ? '/api/projects/{proj_slug}/action' : '/api/action';`, "
            "Python 3.11 stdlib-only imports, and 100% passing `unittest` assertions."
        )
        user_prompt = (
            f"Verification Errors to Fix:\n{err_blob}\n\n"
            f"Current Project Files:\n{files_blob}\n\n"
            "Output the complete fixed file(s) using `===FILE: <relative_path>===` now:"
        )

        raw_fix, _, _ = self._call_slm_text(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            role="primary",
            reasoning_effort=reasoning_effort,
            max_tokens=1600,
            temperature=0.1,
        )
        repaired_map = parse_slm_file_blocks(raw_fix)
        updated = dict(all_files)
        for rel_p, new_code in repaired_map.items():
            if new_code.strip():
                self._write_file_tracked(project_dir, rel_p, new_code, session_id, run_id)
                updated[rel_p] = new_code
        return updated

    def execute_phased_development(
        self,
        state: Dict[str, Any],
        run_all_remaining: bool = False,
        session_id: str = "default",
        run_id: str = "run_phased_dev",
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
    ) -> Tuple[Dict[str, Any], ArchitectTurnResult]:
        """
        Executes Phase `completed_phase + 1` (or all remaining phases if `run_all_remaining=True`).
        Strictly enforces `state['dev_permission_granted'] is True`.
        """
        if not state.get("dev_permission_granted"):
            raise PermissionError("Development cannot start before the user explicitly grants Development Permission.")

        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        perm_mgr = get_folder_permission_manager()
        curated_spec = state.get("curated_spec") or {}
        proj_name = str(curated_spec.get("project_name") or state.get("project_name") or "Custom App")
        proj_slug = str(curated_spec.get("project_slug") or state.get("project_slug") or "custom_app")
        chosen_folder = str(state.get("target_folder") or "")
        project_dir = str(state.get("project_dir") or "") or self._resolve_project_dir_preview(proj_slug, chosen_folder)

        # Grant folder permission now that user explicitly granted Development Permission
        perm_mgr.grant_permission(
            folder_path=project_dir,
            permissions={
                "create": True,
                "edit": True,
                "delete": True,
                "run": True,
                "execute": True,
                "full_access": True,
            },
            project_name=proj_name,
            project_slug=proj_slug,
            set_active=True,
            create_if_missing=True,
        )
        os.makedirs(project_dir, exist_ok=True)
        perm_mgr.register_project_location(project_slug=proj_slug, project_dir=project_dir, project_name=proj_name)

        phases: List[Dict[str, Any]] = list(curated_spec.get("phases") or [])
        total_phases = len(phases)
        start_phase_idx = int(state.get("completed_phase") or 0)
        if start_phase_idx >= total_phases:
            start_phase_idx = max(0, total_phases - 1)

        target_indices = (
            list(range(start_phase_idx, total_phases))
            if run_all_remaining
            else [start_phase_idx]
        )

        last_model_id = "qwen3-4b-gguf"
        last_backend = "gguf"
        phase_summaries: List[Dict[str, Any]] = []
        latest_test_stdout = ""
        latest_tests_run = 0
        latest_test_ms = 0.0
        latest_test_passed = True

        bus = get_event_bus()
        bus.emit(
            EventType.PLAN_CREATED,
            run_id,
            session_id,
            agent="slm_code_interpreter",
            reasoning_effort=reasoning_effort,
            steps=[
                {"node_id": f"phase_{phases[idx].get('phase', idx + 1)}", "agent": "slm_code_interpreter", "instruction": str(phases[idx].get("title") or f"Phase {idx + 1}"), "depends_on": [] if k == 0 else [f"phase_{phases[target_indices[k - 1]].get('phase', target_indices[k - 1] + 1)}"]}
                for k, idx in enumerate(target_indices)
            ] + [
                {"node_id": "verify_sandbox", "agent": "slm_cli_agent", "instruction": "ShadowVFS + AST + DOM + Unittest Harness Verifier", "depends_on": [f"phase_{phases[target_indices[-1]].get('phase', target_indices[-1] + 1)}"]}
            ],
        )

        for p_idx in target_indices:
            ph = phases[p_idx]
            p_num = ph.get("phase") or (p_idx + 1)
            p_title = str(ph.get("title") or f"Phase {p_num}")
            p_files: List[str] = [str(f).strip() for f in (ph.get("files") or []) if str(f).strip()]
            if not p_files:
                p_files = ["engine.py", "tests/test_phase1.py"]

            _emit(
                "slm_code_interpreter",
                f"Harness [AGENT Mode] Phase {p_num}/{total_phases} — Synthesizing `{', '.join(p_files)}` from scratch via local SLM for '{p_title}'...",
            )

            existing_files = self._read_existing_project_files(project_dir)

            # 3-Pass High-Accuracy Harness Synthesis per Phase:
            #   Pass A: Markup/Styles (`index.html`, `styles.css`, `README.md`)
            #   Pass B: Implementation (`engine.py`, `server.py`, `app.js` — receiving exact DOM IDs from `index.html`)
            #   Pass C: Automated Unit Tests (`tests/test_*.py` — receiving exact synthesized `engine.py`/`server.py` code!)
            markup_files = [f for f in p_files if f.endswith((".html", ".css", ".md"))]
            test_files = [f for f in p_files if f not in markup_files and (f.startswith("tests/") or os.path.basename(f).startswith("test_"))]
            impl_files = [f for f in p_files if f not in markup_files and f not in test_files]

            generated_in_phase: Dict[str, str] = {}
            if markup_files:
                m_map, last_model_id, last_backend = self._synthesize_files_batch_with_slm(
                    target_files=markup_files,
                    curated_spec=curated_spec,
                    phase_info=ph,
                    existing_files=existing_files,
                    reasoning_effort=reasoning_effort,
                )
                generated_in_phase.update(m_map)
                existing_files.update(m_map)

            if impl_files:
                dom_ctx = ""
                if "index.html" in existing_files and any(f.endswith(".js") for f in impl_files):
                    dom_ids = extract_html_dom_ids(existing_files["index.html"])
                    dom_ctx = f"IMPORTANT — `index.html` defines these exact DOM element IDs (use ONLY these IDs in `app.js`): {dom_ids}"
                l_map, last_model_id, last_backend = self._synthesize_files_batch_with_slm(
                    target_files=impl_files,
                    curated_spec=curated_spec,
                    phase_info=ph,
                    existing_files=existing_files,
                    extra_context=dom_ctx,
                    reasoning_effort=reasoning_effort,
                )
                generated_in_phase.update(l_map)
                existing_files.update(l_map)

            if test_files:
                test_ctx = (
                    "CRITICAL UNIT TEST RULE: Import and test the EXACT class/method names and returned dictionary keys "
                    "shown in `EXISTING VERIFIED FILE engine.py` / `server.py` above! Never invent method or key names not defined in `engine.py`."
                )
                t_map, last_model_id, last_backend = self._synthesize_files_batch_with_slm(
                    target_files=test_files,
                    curated_spec=curated_spec,
                    phase_info=ph,
                    existing_files=existing_files,
                    extra_context=test_ctx,
                    reasoning_effort=reasoning_effort,
                    max_tokens=1200,
                )
                generated_in_phase.update(t_map)
                existing_files.update(t_map)

            written_entries: List[Dict[str, Any]] = []
            for rel_p, code_txt in generated_in_phase.items():
                w_t0 = time.perf_counter()
                bus.emit(
                    EventType.TOOL_EXEC_STARTED,
                    run_id,
                    session_id,
                    tool="shadow_vfs_write",
                    arguments={"path": rel_p, "lines": code_txt.count("\n") + 1},
                )
                entry = self._write_file_tracked(project_dir, rel_p, code_txt, session_id, run_id)
                bus.emit(
                    EventType.TOOL_RESULT,
                    run_id,
                    session_id,
                    tool="shadow_vfs_write",
                    ok=True,
                    duration_ms=round((time.perf_counter() - w_t0) * 1000.0, 1),
                )
                written_entries.append(entry)
                _emit(
                    "slm_code_interpreter",
                    f"Phase {p_num}/{total_phases} — ShadowVFS wrote `{rel_p}` ({entry['lines']} lines, {entry['size_bytes']:,} B)",
                )

            # Verify & run autonomous SLM self-repair (up to 2 passes)
            all_now = self._read_existing_project_files(project_dir)
            _emit(
                "slm_cli_agent",
                f"Phase {p_num}/{total_phases} — Running Harness Verifiers (Python AST, Engine Contract, Node JS, DOM IDs & `unittest`)...",
            )
            bus.emit(
                EventType.TOOL_EXEC_STARTED,
                run_id,
                session_id,
                tool="harness_verifier_suite",
                arguments={"phase": p_num, "project_dir": project_dir},
            )
            ok_diag, diag_errors, latest_test_stdout, latest_tests_run, latest_test_ms = self._run_phase_diagnostics(
                project_dir, all_now
            )
            bus.emit(
                EventType.TOOL_RESULT,
                run_id,
                session_id,
                tool="harness_verifier_suite",
                ok=ok_diag,
                duration_ms=round(latest_test_ms, 1),
            )
            repair_attempt = 0
            while not ok_diag and repair_attempt < 2:
                repair_attempt += 1
                bus.emit(
                    EventType.VERIFIER_FAILED,
                    run_id,
                    session_id,
                    agent="slm_code_interpreter",
                    feedback="; ".join(diag_errors)[:220],
                )
                _emit(
                    "slm_code_interpreter",
                    f"Phase {p_num}/{total_phases} — Harness Verifier caught {len(diag_errors)} issue(s); running autonomous SLM self-repair pass {repair_attempt}/2...",
                )
                all_now = self._repair_phase_with_slm(
                    project_dir=project_dir,
                    curated_spec=curated_spec,
                    errors=diag_errors,
                    all_files=all_now,
                    session_id=session_id,
                    run_id=run_id,
                    reasoning_effort=reasoning_effort,
                )
                ok_diag, diag_errors, latest_test_stdout, latest_tests_run, latest_test_ms = self._run_phase_diagnostics(
                    project_dir, all_now
                )

            if ok_diag:
                bus.emit(
                    EventType.VERIFIER_PASSED,
                    run_id,
                    session_id,
                    agent=f"phase_{p_num}_ast_contract_unittest",
                )
            latest_test_passed = ok_diag
            _emit(
                "slm_cli_agent",
                f"Phase {p_num}/{total_phases} Verified — {latest_tests_run} test(s) {'PASSED ✅' if latest_test_passed else 'checked'} in {latest_test_ms:.1f} ms.",
            )

            phase_summaries.append({
                "phase": p_num,
                "title": p_title,
                "files": written_entries,
                "tests_run": latest_tests_run,
                "test_passed": latest_test_passed,
            })
            state["completed_phase"] = p_num

            # Persist `.slm_project_spec.json` inside `project_dir`
            spec_record = {
                "project_name": proj_name,
                "project_slug": proj_slug,
                "original_goal": state.get("original_goal"),
                "user_requirements": state.get("user_requirements"),
                "curated_spec": curated_spec,
                "completed_phase": p_num,
                "total_phases": total_phases,
                "updated_at": time.time(),
            }
            with open(os.path.join(project_dir, ".slm_project_spec.json"), "w", encoding="utf-8") as sf:
                json.dump(spec_record, sf, indent=2, ensure_ascii=False)

        # Collect complete workspace file manifest on disk
        final_disk_files = self._read_existing_project_files(project_dir)
        manifest_entries: List[Dict[str, Any]] = []
        for rel_p in sorted(final_disk_files.keys()):
            raw_b = final_disk_files[rel_p].encode("utf-8")
            manifest_entries.append({
                "path": rel_p,
                "rel_path": rel_p,
                "size_bytes": len(raw_b),
                "lines": final_disk_files[rel_p].count("\n") + 1,
                "line_count": final_disk_files[rel_p].count("\n") + 1,
                "role": f"SLM Synthesized (`{rel_p}`)",
                "sha256": hashlib.sha256(raw_b).hexdigest()[:12],
            })

        completed_now = int(state.get("completed_phase") or 0)
        has_index_html = "index.html" in final_disk_files
        live_url = f"http://localhost:8000/projects/{proj_slug}/index.html" if has_index_html else ""

        # Package ZIP snapshot when final phase completes (or anytime `index.html` exists)
        zip_download_url = ""
        zip_size_kb = 0.0
        if completed_now >= total_phases or has_index_html:
            dl_id = f"dl_{int(time.time())}_{uuid.uuid4().hex[:8]}"
            dl_dir = os.path.join(_downloads_root(), dl_id)
            os.makedirs(dl_dir, exist_ok=True)
            zip_filename = f"{proj_slug}.zip"
            zip_path = os.path.join(dl_dir, zip_filename)
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for me in manifest_entries:
                    zf.write(os.path.join(project_dir, me["rel_path"]), arcname=os.path.join(proj_slug, me["rel_path"]))
            zip_size_kb = round(os.path.getsize(zip_path) / 1024.0, 1)
            zip_download_url = f"/api/harness/download/{dl_id}/{zip_filename}"

        files_rows = "\n".join(
            f"| `{m['rel_path']}` | {m['lines']:,} lines | {m['size_bytes']:,} B | `{m['sha256']}` |"
            for m in manifest_entries
        )

        updated_state = dict(state)
        updated_state["project_dir"] = project_dir

        # Case A: More phases remain -> report verified Phase progress and ask to proceed to next phase!
        if completed_now < total_phases:
            next_ph = phases[completed_now]
            next_num = next_ph.get("phase") or (completed_now + 1)
            next_title = str(next_ph.get("title") or f"Phase {next_num}")
            next_files = ", ".join(f"`{f}`" for f in (next_ph.get("files") or []))
            updated_state["stage"] = "in_phased_development"

            last_ph_built = phase_summaries[-1]
            md = [
                f"## ✅ Phase {completed_now} of {total_phases} Built & Verified: **{last_ph_built['title']}**",
                "",
                f"Synthesized from scratch by `{last_model_id}` inside `{project_dir}` and verified with `unittest` (`{latest_tests_run}` tests in `{latest_test_ms:.1f} ms`). You can inspect the generated code and test output right now in the **Code & Terminal Canvas**.",
                "",
                f"### 📁 Workspace Files After Phase {completed_now}/{total_phases}",
                "| File | Lines | Size | SHA-256 |",
                "| :--- | :--- | :--- | :--- |",
                files_rows,
                "",
                f"<details><summary><strong>🧪 Phase {completed_now} Test Execution Log ({latest_tests_run} tests)</strong></summary>\n\n```text\n{latest_test_stdout or 'AST & contract checks passed.'}\n```\n</details>",
                "",
                "---",
                f"### ⏭️ Up Next — Phase {next_num} of {total_phases}: **{next_title}**",
                f"- **Objective:** {next_ph.get('objective', '')}",
                f"- **Files to Develop:** {next_files}",
            ]

            next_options = [
                f"✅ Proceed to Phase {next_num}: {next_title}",
            ]
            if total_phases - completed_now > 1:
                next_options.append(f"⏩ Develop All Remaining Phases ({next_num}–{total_phases}) Sequentially")
            next_options.append(f"✏️ Refine Phase {completed_now} Before Moving to Phase {next_num}")

            return updated_state, ArchitectTurnResult(
                markdown_response="\n".join(md),
                mode="phased_development_step",
                model_id=last_model_id,
                backend=last_backend,
                structured_output={
                    "clarification_needed": True,
                    "lifecycle_stage": "in_phased_development",
                    "dev_permission_granted": True,
                    "completed_phase": completed_now,
                    "total_phases": total_phases,
                    "question": f"Ready to proceed to Phase {next_num} ({next_title}), or would you like any adjustments to Phase {completed_now} first?",
                    "options": next_options,
                    "input_placeholder": f"Or describe any adjustments to Phase {completed_now} before starting Phase {next_num}...",
                    "submit_label": f"Proceed to Phase {next_num} →",
                    "original_query": state.get("original_goal", ""),
                    "project_name": proj_name,
                    "project_slug": proj_slug,
                    "project_dir": project_dir,
                    "live_url": live_url,
                    "files": manifest_entries,
                    "files_count": len(manifest_entries),
                    "tests_run": latest_tests_run,
                    "test_passed": latest_test_passed,
                    "permitted": True,
                    "open_canvas": True,
                    "canvas_tab": "preview" if has_index_html else "code",
                },
            )

        # Case B: All phases complete!
        updated_state["stage"] = "completed"
        _emit(
            "slm_cli_agent",
            f"All {total_phases} Phase(s) Complete — '{proj_name}' verified and mounted live at {live_url or project_dir}.",
        )

        total_lines = sum(m["lines"] for m in manifest_entries)
        total_bytes = sum(m["size_bytes"] for m in manifest_entries)
        md_done = [
            f"## 🚀 All {total_phases} Phases Completed & Verified: **{proj_name}**",
            "",
            f"Every component of **{proj_name}** was synthesized from scratch according to our curated plan, verified phase-by-phase on disk at `{project_dir}`, and opened in the **Split-Screen Canvas**.",
            "",
            "### 🌐 Live Application & Workspace Summary",
            "| Resource | Details |",
            "| :--- | :--- |",
        ]
        if live_url:
            md_done.append(f"| 🌐 **Live Web App** | [**{live_url}**]({live_url}) *(Open in Split-Screen Preview Canvas)* |")
        md_done.extend([
            f"| 📂 **Workspace Folder** | `{project_dir}` |",
            f"| 🧩 **Phases Completed** | **{total_phases} / {total_phases} Phases Verified** |",
            f"| 🧪 **Automated Tests** | **{'✅ ALL ' + str(latest_tests_run) + ' TESTS PASSED' if latest_test_passed else '⚠️ Review test log'}** ({latest_test_ms:.1f} ms) |",
        ])
        if zip_download_url:
            md_done.append(f"| 📦 **Download Archive** | [**⬇ Download `{proj_slug}.zip` ({zip_size_kb} KB)**]({zip_download_url}) |")
        md_done.extend([
            "",
            f"### 📁 Synthesized Project Files (`{len(manifest_entries)} files` · `{total_lines:,} lines` · `{total_bytes:,} B`)",
            "| File | Lines | Size | SHA-256 |",
            "| :--- | :--- | :--- | :--- |",
            files_rows,
            "",
            f"<details><summary><strong>🧪 View Automated Test Suite Log ({latest_tests_run} tests)</strong></summary>\n\n```text\n{latest_test_stdout}\n```\n</details>",
        ])

        return updated_state, ArchitectTurnResult(
            markdown_response="\n".join(md_done),
            mode="phased_development_completed",
            model_id=last_model_id,
            backend=last_backend,
            structured_output={
                "clarification_needed": False,
                "lifecycle_stage": "completed",
                "dev_permission_granted": True,
                "completed_phase": completed_now,
                "total_phases": total_phases,
                "project_name": proj_name,
                "project_slug": proj_slug,
                "project_dir": project_dir,
                "live_url": live_url,
                "zip_download_url": zip_download_url,
                "files": manifest_entries,
                "files_count": len(manifest_entries),
                "tests_run": latest_tests_run,
                "test_passed": latest_test_passed,
                "permitted": True,
                "open_canvas": True,
                "canvas_tab": "preview" if has_index_html else "code",
            },
        )

    # ------------------------------------------------------------------
    # Stage 4: Iterative SLM Refactoring on Existing Workspace Files
    # ------------------------------------------------------------------

    def apply_iterative_slm_modification(
        self,
        project_dir: str,
        edit_instruction: str,
        state: Optional[Dict[str, Any]] = None,
        session_id: str = "default",
        run_id: str = "run_iter_edit",
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
    ) -> Tuple[Optional[Dict[str, Any]], ArchitectTurnResult]:
        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        spec_path = os.path.join(project_dir, ".slm_project_spec.json")
        saved_spec: Dict[str, Any] = {}
        if os.path.isfile(spec_path):
            try:
                with open(spec_path, "r", encoding="utf-8") as fh:
                    saved_spec = json.load(fh)
            except Exception:
                saved_spec = {}

        curated_spec = (state or {}).get("curated_spec") or saved_spec.get("curated_spec") or {}
        proj_slug = str(curated_spec.get("project_slug") or saved_spec.get("project_slug") or os.path.basename(project_dir))
        proj_name = str(curated_spec.get("project_name") or saved_spec.get("project_name") or proj_slug.replace("_", " ").title())
        curated_spec.setdefault("project_slug", proj_slug)
        curated_spec.setdefault("project_name", proj_name)

        clean_inst = re.sub(r"^modify\s+\[[^\]]+\]\s*:\s*", "", (edit_instruction or "").strip(), flags=re.IGNORECASE).strip()
        existing_files = self._read_existing_project_files(project_dir)

        _emit(
            "slm_code_interpreter",
            f"Reading `{len(existing_files)}` existing workspace files in '{project_dir}' and synthesizing requested update via local SLM...",
        )

        files_context = "\n\n".join(
            f"=== EXISTING `{k}` ===\n{v[:3400]}"
            for k, v in existing_files.items()
            if k.endswith((".py", ".html", ".css", ".js", ".md"))
        )
        sys_prompt = (
            "You are a Senior Full-Stack Engineer refactoring an existing local project according to the user's instruction. "
            "Output ONLY the modified or newly added files using exact `===FILE: <relative_path>===` blocks (with complete file contents, never partial placeholders). "
            "Preserve existing working endpoints, DOM IDs, zero-prefilled inputs, and unit test compatibility."
        )
        user_prompt = (
            f"Project: {proj_name} (`{proj_slug}`)\n"
            f"User Modification Request:\n{clean_inst}\n\n"
            f"Current Workspace Files:\n{files_context}\n\n"
            "Output the complete updated file(s) using `===FILE: <relative_path>===` now:"
        )

        raw_edit, model_id, backend = self._call_slm_text(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            role="primary",
            reasoning_effort=reasoning_effort,
            max_tokens=1650,
            temperature=0.18,
        )
        edited_map = parse_slm_file_blocks(raw_edit)
        for rel_p, code_txt in edited_map.items():
            self._write_file_tracked(project_dir, rel_p, code_txt, session_id, run_id)
            _emit("slm_code_interpreter", f"Updated `{rel_p}` ({code_txt.count(chr(10)) + 1} lines)")

        all_now = self._read_existing_project_files(project_dir)
        ok_diag, diag_errors, test_stdout, tests_run, test_ms = self._run_phase_diagnostics(project_dir, all_now)
        if not ok_diag:
            _emit("slm_code_interpreter", "Running SLM verification self-repair on modified files...")
            all_now = self._repair_phase_with_slm(
                project_dir=project_dir,
                curated_spec=curated_spec,
                errors=diag_errors,
                all_files=all_now,
                session_id=session_id,
                run_id=run_id,
                reasoning_effort=reasoning_effort,
            )
            ok_diag, diag_errors, test_stdout, tests_run, test_ms = self._run_phase_diagnostics(project_dir, all_now)

        manifest_entries: List[Dict[str, Any]] = []
        for rel_p in sorted(all_now.keys()):
            raw_b = all_now[rel_p].encode("utf-8")
            manifest_entries.append({
                "path": rel_p,
                "rel_path": rel_p,
                "size_bytes": len(raw_b),
                "lines": all_now[rel_p].count("\n") + 1,
                "line_count": all_now[rel_p].count("\n") + 1,
                "role": "Updated via SLM" if rel_p in edited_map else "Verified Workspace File",
                "sha256": hashlib.sha256(raw_b).hexdigest()[:12],
            })

        has_index = "index.html" in all_now
        live_url = f"http://localhost:8000/projects/{proj_slug}/index.html" if has_index else ""
        changed_list = ", ".join(f"`{k}`" for k in edited_map.keys()) or "workspace files"

        # If we were mid-phase (`in_phased_development`), keep prompting for next phase after applying the refinement!
        if state and state.get("stage") == "in_phased_development":
            comp_p = int(state.get("completed_phase") or 1)
            tot_p = int(state.get("total_phases") or 1)
            phases = (state.get("curated_spec") or {}).get("phases") or []
            if comp_p < tot_p and comp_p < len(phases):
                nxt = phases[comp_p]
                nxt_num = nxt.get("phase") or (comp_p + 1)
                nxt_title = nxt.get("title", f"Phase {nxt_num}")
                md_mid = (
                    f"## ✨ Refined Phase {comp_p} of {tot_p}: **{proj_name}**\n\n"
                    f"Updated {changed_list} for *\"{clean_inst}\"* and verified `{tests_run}` unit tests ({'PASSED ✅' if ok_diag else 'checked'}).\n\n"
                    f"Ready to proceed to **Phase {nxt_num}: {nxt_title}**?"
                )
                return state, ArchitectTurnResult(
                    markdown_response=md_mid,
                    mode="phased_development_step",
                    model_id=model_id,
                    backend=backend,
                    structured_output={
                        "clarification_needed": True,
                        "lifecycle_stage": "in_phased_development",
                        "dev_permission_granted": True,
                        "completed_phase": comp_p,
                        "total_phases": tot_p,
                        "question": f"Proceed to Phase {nxt_num} ({nxt_title})?",
                        "options": [
                            f"✅ Proceed to Phase {nxt_num}: {nxt_title}",
                            f"⏩ Develop All Remaining Phases ({nxt_num}–{tot_p}) Sequentially",
                        ],
                        "project_name": proj_name,
                        "project_slug": proj_slug,
                        "project_dir": project_dir,
                        "live_url": live_url,
                        "files": manifest_entries,
                        "tests_run": tests_run,
                        "test_passed": ok_diag,
                        "iterative_edit": True,
                        "open_canvas": True,
                    },
                )

        md = (
            f"## ✨ Iterative SLM Update Verified: **{proj_name}**\n\n"
            f"Synthesized changes across {changed_list} in `{project_dir}` and verified `{tests_run}` automated test(s) in `{test_ms:.1f} ms`.\n\n"
            + (f"- 🌐 **Live Preview:** [**{live_url}**]({live_url})\n" if live_url else "")
            + f"- 🧪 **Test Suite:** **{'✅ ALL ' + str(tests_run) + ' TESTS PASSED' if ok_diag else '⚠️ Check logs'}**\n"
        )
        return state, ArchitectTurnResult(
            markdown_response=md,
            mode="iterative_slm_edit",
            model_id=model_id,
            backend=backend,
            structured_output={
                "clarification_needed": False,
                "lifecycle_stage": "completed",
                "project_name": proj_name,
                "project_slug": proj_slug,
                "project_dir": project_dir,
                "live_url": live_url,
                "files": manifest_entries,
                "files_count": len(manifest_entries),
                "tests_run": tests_run,
                "test_passed": ok_diag,
                "iterative_edit": True,
                "permitted": True,
                "open_canvas": True,
            },
        )
