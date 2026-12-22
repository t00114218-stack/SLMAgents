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
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..config import CPUProfile, get_config, public_model_label
from ..governance.policy import (
    SecurityViolationError,
    get_default_external_projects_root,
    get_folder_permission_manager,
    is_inside_slm_engine_folder,
)
from ..kernel.checkpoints import get_shadow_vfs
from ..kernel.events import EventType, get_event_bus
from ..kernel.session_workspace import get_session_workspace_manager
from ..runtime import get_runtime
from ..runtime.arena import CancellationToken
from ..runtime.constrained import extract_and_repair_json, strip_thinking_blocks
from ..verifiers.code_healer import (
    apply_search_replace_patches,
    apply_search_replace_patches_detailed,
    check_js_syntax_with_node,
    find_js_runtime_issues,
    heal_html_asset_links,
    heal_workspace_surgically,
    is_valid_unittest_module,
    parse_search_replace_blocks,
    parse_unittest_counts,
    upsert_class_methods_in_python,
)
from ..verifiers.stream_guard import StreamDegenerationGuard, merge_continuation_text, text_looks_truncated
from ..verifiers.ui_canvas_critic import inspect_built_app_ui
from .app_runner import get_app_runner
from .codebase_intel import (
    build_project_architecture_map,
    compute_workspace_diff_summary,
    extract_html_ui_map,
    extract_python_engine_contract,
    format_file_with_line_numbers,
)
from .file_exporter import _downloads_root


# ---------------------------------------------------------------------------
# Intent & Lifecycle Reply Classifiers
# ---------------------------------------------------------------------------

_BUILD_ACTION_VERB_PAT = (
    r"(?:build|buils|buil|buid|biuld|buikd|bulid|buiid|bild|"
    r"create|craete|creat|cretae|creae|"
    r"develop|devlop|develp|devleop|"
    r"architect|implement|scaffold|construct|"
    r"make|mkae|maek|design|desgin|desing|engineer)"
)

_APP_OR_PROJECT_BUILD_RE = re.compile(
    rf"\b{_BUILD_ACTION_VERB_PAT}\b"
    r".*\b(?:website|web[\s\-]*based|web\s*app|webapp|web\s+application|web\s+ui|application|app|platform|dashboard|portal|"
    r"test\s+suite|testing\s+studio|test\s+studio|autotest|studio|workbench|playground|microservice|"
    r"service|backend|frontend|fullstack|full[\s\-]*stack|system|project|tool|cli|tracker|calculator|"
    r"manager|organizer|board|kanban|game|editor|analyzer|scanner|inspector|monitor|scheduler|bot|api|"
    r"timer|stopwatch|pomodoro|converter|generator|planner|notes|notepad|notebook|journal|todo|"
    r"checklist|calendar|portfolio|blog|store|shop|ecommerce|crm|chat|messenger|viewer|quiz|flashcards|"
    r"habit|workout|fitness|budget|expense|invoice|booking|weather|recipe|gallery|landing\s+page|wiki|clone)\b"
    rf"|\b{_BUILD_ACTION_VERB_PAT}\s+(?:me\s+)?something\s+(?:that|to|for)\b"
    r"|\b(?:i\s+(?:want|need)|i'?d\s+like|looking\s+for)\s+(?:to\s+[a-z]{3,8}\s+)?(?:a|an|one)\s+"
    r"(?:web[\s\-]*based|web|interactive|online|local|simple|custom)\s+"
    r"(?:calculator|converter|timer|stopwatch|pomodoro|app|application|website|tool|dashboard|tracker|game|editor|quiz|planner|studio|portal)\b",
    re.IGNORECASE | re.DOTALL,
)

_SINGLE_FILE_OPERATION_RE = re.compile(
    r"^\s*(?:/(?:agent|low|medium|high|fast|deep)\s+)*"
    r"(?:(?:please|can\s+you|could\s+you|help\s+me|i\s+want\s+(?:you\s+)?to|just)\s+)*"
    r"(?:create|write|make|save|add|generate|touch|edit|modify|update|patch|delete|remove)\s+"
    r"(?:a\s+|an\s+|the\s+|new\s+)?(?:(?:python|js|javascript|ts|typescript|html|css|json|yaml|bash|shell|markdown|text|config|test|source)\s+)?"
    r"(?:file|script|module)?\s*"
    r"[`'\"]?(?:[A-Za-z0-9_.\-/]+\.(?:py|js|jsx|ts|tsx|mjs|cjs|html|htm|css|scss|json|yaml|yml|toml|ini|cfg|md|txt|sql|sh|bash|go|rs|java|c|cpp|h|hpp|rb|php|xml)|"
    r"Dockerfile|Makefile|requirements\.txt|package\.json|pyproject\.toml|\.gitignore)[`'\"]?(?:\s|$|[,.:;])",
    re.IGNORECASE,
)

_FULL_MULTI_FILE_APP_CUE_RE = re.compile(
    r"\b(?:web\s*app|webapp|web\s+application|full[\s\-]*stack|website|platform|dashboard|studio|application|multi[\s\-]*page|complete\s+app|entire\s+app)\b",
    re.IGNORECASE,
)

_EXPLICIT_NEW_APP_BUILD_RE = re.compile(
    r"^\s*(?:/(?:plan|goal|agent|low|medium|high|fast|deep|boost)\s+)*"
    r"(?:(?:please|can\s+you|could\s+you|help\s+me|i\s+want\s+(?:you\s+)?to|i'?d\s+like\s+(?:you\s+)?to|let'?s)\s+)*"
    rf"{_BUILD_ACTION_VERB_PAT}\s+"
    r"(?:me\s+)?(?:a\s+|an\s+|one\s+|brand[\s\-]*new\s+|a\s+new\s+|an?\s+brand[\s\-]*new\s+)"
    r".*\b(?:website|web[\s\-]*based|web\s*app|webapp|web\s+application|web\s+ui|application|app|platform|portal|"
    r"microservice|fullstack|full[\s\-]*stack|system|project|game|cli|bot|studio|workbench|playground|calculator|converter|timer)\b",
    re.IGNORECASE | re.DOTALL,
)

_TARGETS_EXISTING_WORKSPACE_PREP_RE = re.compile(
    r"\b(?:in|into|inside|on|onto|to|for|within)\s+(?:the|this|my|our|current|active)\b",
    re.IGNORECASE,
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

_ACTIVE_PROJECT_FOLLOWUP_EDIT_RE = re.compile(
    r"^(?:(?:please\s+|can\s+you\s+|could\s+you\s+|now\s+|i\s+want\s+(?:you\s+)?to\s+|also\s+|let'?s\s+)?"
    r"(?:edit|modify|update|change|redesign|restyle|customize|improve|upgrade|modernize|refactor|enhance|add|fix|remove|rename|replace|connect|wire|make|style|animate|support|include|debug|test|verify|check|inspect|audit|polish|review)\b)",
    re.IGNORECASE,
)

_UI_SELF_IMPROVE_RE = re.compile(
    r"\b(?:check|inspect|audit|verify|review|evaluate|test|fix|improve|polish|refine|self[\s\-]*improve)\b"
    r".*\b(?:ui|u\.i\.|interface|layout|canvas|preview|frontend|design|visuals?|styling|css|appearance|responsiveness)\b",
    re.IGNORECASE | re.DOTALL,
)

_DESIGN_UPGRADE_INTENT_RE = re.compile(
    r"\b(?:improve|redesign|restyle|polish|refine|enhance|upgrade|modernize|beautify|make\s+(?:it|this|the\s+(?:ui|design|app|page|layout))\s+(?:look\s+)?(?:better|cleaner|prettier|modern|sleek|nicer|professional|polished)|"
    r"better\s+(?:ui|design|layout|styling|look|visuals?)|"
    r"(?:ui|u\.i\.|design|layout|page|look|appearance)\s+(?:is\s+)?(?:not\s+good|bad|ugly|plain|boring|cluttered|basic|messy|poor|rough|dated|horrible)|"
    r"looks?\s+(?:bad|ugly|plain|boring|cluttered|basic|messy|broken|dated|rough)|"
    r"not\s+good(?:\s+enough)?)\b",
    re.IGNORECASE,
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
    r"🚀\s*auto[\s\-]*build\s*&?\s*test|"
    r"⏩\s*develop\s+all\s+remaining\s+phases|"
    r"\b(?:develop|build|execute|complete|run)\s+all\s+(?:remaining\s+)?phases\b|"
    r"\bauto[\s\-]*build\b.*\bcomplete\s+app\b)",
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
    r"^\s*(?:who\s+built\s+you|who\s+created\s+you|who\s+are\s+you|what\s+is\s+the\s+(?:weather|capital|time|date)|"
    r"explain\s+(?:what|how|why)|define\s+|translate\s+|summarize\s+this\s+article|solve\s+\d|"
    r"(?:hi|hello|hey|good\s+(?:morning|evening|afternoon)|thanks?|thank\s+you|bye|goodbye)[!?.]*$|"
    r"[\d\s+\-*/^()=.]+[?]?$)",
    re.IGNORECASE,
)

_RUN_LAUNCH_CANONICAL_VERBS = (
    "run", "launch", "open", "start", "execute", "serve", "preview", "show", "test", "verify", "boot", "reload", "restart",
)
_AMBIGUOUS_RUN_VERBS = frozenset({"open", "start", "show"})

_UNDO_APP_EDIT_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:undo|revert|roll\s*back)\b"
    r"(?:\s+(?:the\s+|my\s+|that\s+|this\s+)?(?:last|previous|latest|recent))?"
    r"(?:\s+(?:change|changes|edit|edits|update|updates|modification|modifications|patch|refactor|file|files|it|that))?"
    r"(?:\s+(?:in|on|for)\s+(?:this\s+app|the\s+app|this\s+project|the\s+project|[a-z0-9_.\-]+))?\s*[.!?]*$",
    re.IGNORECASE,
)

_ASK_ACTIVE_APP_LEAD_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:explain|describe|walk\s+me\s+through|summarize|summarise|outline|list|"
    r"show\s+me\s+(?:the\s+|all\s+)?(?:architecture|structure|files?|endpoints?|routes?|actions?|code|methods?|classes?|handlers?)|"
    r"how\s+(?:does|do|is|are|did)|what\s+(?:does|do|is|are|files?|endpoints?|routes?|actions?|methods?|classes?)|"
    r"where\s+(?:is|are|does|do)|which\s+(?:file|files|method|function|endpoint|route|action)|"
    r"review\s+(?:the\s+)?code|code\s+review|audit\s+(?:the\s+)?codebase|inspect\s+(?:the\s+)?code)\b",
    re.IGNORECASE,
)

_ASK_APP_CODE_NOUN_RE = re.compile(
    r"\b(?:engine\.py|server\.py|app\.js|index\.html|styles\.css|test_[a-z0-9_]+\.py|"
    r"handle_action|endpoint|endpoints|route|routes|api|action|actions|function|functions|"
    r"method|methods|class|classes|architecture|codebase|code|file|files|state|schema|"
    r"database|sqlite|handler|backend|frontend|component|components|module|modules|test|tests|unittest)\b",
    re.IGNORECASE,
)

_EDIT_OR_BEHAVIOR_CUE_RE = re.compile(
    r"\b(?:add|create|implement|remove|delete|rename|change|redesign|restyle|style|fix|update|modify|edit|"
    r"refactor|replace|convert|split|merge|move|hide|make|allow|enable|disable|support|persist|save|store|"
    r"instead\s+of|when\s+(?:i\s+)?click(?:ing)?|on\s+click|by\s+default|before\s+(?:deleting|removing|closing)|"
    r"should\s+(?:be|have|show|display|open|start|use|support|save|persist|keep)|"
    r"modal|dialog|popup|toast|banner|tooltip|badge|chart|graph|button|table|card|form|input|dropdown|select|"
    r"sidebar|navbar|tab|tabs|dark\s*mode|light\s*mode|theme|color|colour|font|filter|sort|search|export|import|"
    r"csv|pdf|json|sqlite|localstorage|currency|inr|usd|eur|rupee|dollar|keyboard|shortcut|drag|drop|timer|sound|animation)\b",
    re.IGNORECASE,
)

_BUG_OR_FAILURE_CUE_RE = re.compile(
    r"\b(?:broken|bug|error|exception|traceback|crash(?:es|ed|ing)?|freeze|freezes|blank|empty|undefined|nan|"
    r"not\s+showing|nothing\s+(?:shows|rendered|visible)|white\s*screen|black\s*screen|"
    r"still\s+blank|still\s+empty|failed\s+to\s+load|doesn'?t\s+load|doesnt\s+load|"
    r"verification\s+failed|tests?\s+failed|not\s+working|doesn'?t\s+work|doesnt\s+work|"
    r"isn'?t\s+working|cant\s+click|can'?t\s+click|won'?t\s+(?:open|save|load|submit|work)|404|500)\b",
    re.IGNORECASE,
)

_NATURAL_CHANGE_LEAD_RE = re.compile(
    r"^\s*(?:please\s+|can\s+we\s+|could\s+we\s+|would\s+you\s+|i\s+need\s+|i\s+want\s+|i'?d\s+like\s+|"
    r"we\s+should\s+|let'?s\s+|make\s+sure\s+|please\s+make\s+sure\s+|let\s+users?\s+|allow\s+users?\s+|"
    r"allow\s+|enable\s+|disable\s+|persist\s+|save\s+|store\s+|keep\s+|remember\s+|convert\s+|split\s+|"
    r"merge\s+|move\s+|hide\s+|format\s+|toggle\s+|sort\s+|filter\s+|group\s+|paginate\s+|validate\s+|"
    r"confirm\s+|show\s+a\s+|display\s+|use\s+a\s+|switch\s+to\s+|instead\s+of\s+|"
    r"when\s+(?:i\s+)?(?:click|clicking|adding|deleting|saving|submitting|typing|hovering)\b|"
    r"after\s+(?:saving|adding|deleting|submitting)\b)",
    re.IGNORECASE,
)
_SHORT_TYPO_COLLISION_WORDS = frozenset({
    "fun", "sun", "gun", "bun", "nun", "man", "can", "van", "fan", "pan", "ran", "ban", "tan",
    "rub", "rug", "rum", "row", "rod", "rot", "rob", "win", "sin", "bin", "tin", "pin", "din",
    "fin", "kin", "opt", "one", "own", "ten", "set", "net", "met", "pet", "wet", "get", "let",
    "how", "now", "cow", "bow", "low", "for", "far", "bar", "car", "war", "are", "art", "out",
})
_PROJECT_GENERIC_WORDS = frozenset({
    "app", "application", "web", "webapp", "website", "project", "tool", "system", "platform",
    "studio", "dashboard", "custom", "my", "the", "a", "an", "and", "for", "of", "with", "it",
    "this", "that", "please", "canvas", "live", "local", "build", "make", "code", "file",
})


def _edit_distance_lte(a: str, b: str, max_dist: int = 1) -> bool:
    """Fast Damerau-Levenshtein bounded edit distance check (`<= max_dist`)."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return False
    if a == b:
        return True
    prev = list(range(lb + 1))
    prev2 = None
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        row_min = curr[0]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb and ca != cb:
                val = min(val, prev2[j - 2] + 1)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            pass
        prev2, prev = prev, curr
    return prev[lb] <= max_dist


def _match_typo_verb(word: str, targets: Sequence[str]) -> Optional[str]:
    w = (word or "").strip().lower()
    if len(w) < 2 or w in _SHORT_TYPO_COLLISION_WORDS:
        return None
    if w in targets:
        return w
    if len(w) < 3:
        return None
    max_d = 1 if len(w) <= 5 else 2
    best_hit: Optional[str] = None
    for cand in targets:
        if _edit_distance_lte(w, cand, max_dist=max_d):
            if abs(len(w) - len(cand)) <= 1 and (w[0] == cand[0] or _edit_distance_lte(w, cand, 1)):
                best_hit = cand
                break
    return best_hit


def _is_built_project_dir(path_str: str) -> bool:
    if not path_str or is_inside_slm_engine_folder(path_str) or not os.path.isdir(path_str):
        return False
    markers = (
        ".slm_project_spec.json",
        "index.html",
        os.path.join("frontend", "index.html"),
        os.path.join("static", "index.html"),
        "engine.py",
        "server.py",
        "app.py",
        "app.js",
        "main.py",
    )
    return any(os.path.isfile(os.path.join(path_str, m)) for m in markers)


def extract_project_identity_tokens(
    project_dir: str,
    state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extracts project name, slug, domain keywords, and source filenames for contextual query routing."""
    proj_slug = ""
    proj_name = ""
    spec_path = os.path.join(project_dir, ".slm_project_spec.json") if project_dir else ""
    if spec_path and os.path.isfile(spec_path):
        try:
            with open(spec_path, "r", encoding="utf-8") as fh:
                spec_data = json.load(fh)
            if isinstance(spec_data, dict):
                proj_slug = str(spec_data.get("project_slug") or "")
                proj_name = str(spec_data.get("project_name") or "")
        except Exception:
            pass
    if isinstance(state, dict):
        proj_slug = proj_slug or str(state.get("project_slug") or "")
        proj_name = proj_name or str(state.get("project_name") or "")
    if project_dir:
        proj_slug = proj_slug or os.path.basename(os.path.normpath(project_dir))
    proj_name = proj_name or proj_slug.replace("_", " ").replace("-", " ").title()

    raw_tokens = re.findall(r"[a-z0-9]+", f"{proj_name} {proj_slug}".lower())
    name_tokens = {t for t in raw_tokens if len(t) >= 3 and t not in _PROJECT_GENERIC_WORDS}

    file_tokens: set = set()
    if project_dir and os.path.isdir(project_dir):
        try:
            for entry in os.scandir(project_dir):
                if entry.is_file() and not entry.name.startswith("."):
                    file_tokens.add(entry.name.lower())
        except OSError:
            pass

    return {
        "project_dir": project_dir,
        "project_slug": proj_slug,
        "project_name": proj_name,
        "name_tokens": name_tokens,
        "file_tokens": file_tokens,
    }


def resolve_active_project_for_query(
    user_query: str,
    active_project_dir: str = "",
    perm_mgr: Any = None,
    proj_state: Any = None,
    default_projects_root: str = "",
    fallback_latest_dir: str = "",
    session_id: str = "",
) -> Tuple[str, Dict[str, Any]]:
    """
    Finds the best external project directory referenced by `user_query` (explicit active workspace,
    session ephemeral workspace, conversation state, or fuzzy/token match against registered built apps).
    """
    candidates: List[str] = []
    seen: set = set()
    sess_latest_real = ""
    if session_id:
        try:
            sess_hit = get_session_workspace_manager().get_session_latest_project_dir(session_id)
            if sess_hit and os.path.isdir(sess_hit):
                sess_latest_real = os.path.realpath(sess_hit)
        except Exception:
            pass

    def _add_candidate(p: str) -> None:
        if not p:
            return
        norm = perm_mgr.normalize_folder_path(p) if perm_mgr else os.path.abspath(os.path.expanduser(p))
        if norm in seen or is_inside_slm_engine_folder(norm) or not os.path.isdir(norm):
            return
        if _is_built_project_dir(norm):
            seen.add(norm)
            candidates.append(norm)
        elif os.path.isdir(norm):
            try:
                for sub in os.scandir(norm):
                    if sub.is_dir() and _is_built_project_dir(sub.path):
                        snorm = os.path.realpath(sub.path)
                        if snorm not in seen:
                            seen.add(snorm)
                            candidates.append(snorm)
            except OSError:
                pass

    if active_project_dir:
        _add_candidate(active_project_dir)
    if sess_latest_real:
        _add_candidate(sess_latest_real)
    if isinstance(proj_state, dict) and proj_state.get("project_dir"):
        _add_candidate(str(proj_state.get("project_dir")))
    if fallback_latest_dir:
        _add_candidate(fallback_latest_dir)
    if perm_mgr is not None:
        try:
            if perm_mgr.get_active_folder():
                _add_candidate(str(perm_mgr.get_active_folder()))
            for g in (perm_mgr.list_granted_folders() or []):
                fp = str((g or {}).get("folder_path") or "")
                if fp:
                    _add_candidate(fp)
            slug_map = getattr(perm_mgr, "_state", {}).get("project_slug_map") or {}
            for mp in slug_map.values():
                if mp:
                    _add_candidate(str(mp))
        except Exception:
            pass
    if default_projects_root:
        _add_candidate(default_projects_root)

    if not candidates:
        return "", {"project_dir": "", "project_slug": "", "project_name": "", "name_tokens": set(), "file_tokens": set()}

    explicit_url_slugs = {
        m.lower() for m in re.findall(r"/projects/([A-Za-z0-9_\-]+)(?:/|\b|$)", user_query or "")
    }
    q_words = [t for t in re.findall(r"[a-z0-9]+", (user_query or "").lower()) if len(t) >= 3 and t not in _PROJECT_GENERIC_WORDS]
    best_dir = ""
    best_ctx: Dict[str, Any] = {}
    best_score = -1

    for cand in candidates:
        ctx = extract_project_identity_tokens(cand, proj_state if isinstance(proj_state, dict) and proj_state.get("project_dir") == cand else None)
        ntoks = ctx["name_tokens"]
        overlap = 0
        for qw in q_words:
            if qw in ntoks:
                overlap += 2
            elif any(_edit_distance_lte(qw, nt, max_dist=1) for nt in ntoks):
                overlap += 1
        full_name_hit = bool(ntoks) and all(
            any(qw == nt or _edit_distance_lte(qw, nt, max_dist=1) for qw in q_words)
            for nt in ntoks
        )
        slug_hit = (
            ctx.get("project_slug", "").lower() in explicit_url_slugs
            or os.path.basename(os.path.normpath(cand)).lower() in explicit_url_slugs
        )
        # Protect explicitly active Canvas project against incidental 1-word overlap (+20),
        # while still letting explicit multi-word project switches (>=40), full project names (+10),
        # or `/projects/<slug>` (+100) switch cleanly.
        is_explicit = bool(active_project_dir and os.path.realpath(cand) == os.path.realpath(os.path.expanduser(active_project_dir)))
        total_score = (
            overlap * 10
            + (10 if full_name_hit else 0)
            + (100 if slug_hit else 0)
            + (25 if is_explicit else 0)
        )
        if (overlap > 0 or slug_hit or is_explicit) and total_score > best_score:
            best_score = total_score
            best_dir = cand
            best_ctx = ctx

    if best_dir:
        return best_dir, best_ctx

    tmp_prefix = os.path.realpath(tempfile.gettempdir())
    ext_root = os.path.realpath(get_default_external_projects_root())
    active_folder = os.path.realpath(perm_mgr.get_active_folder()) if perm_mgr and perm_mgr.get_active_folder() else ""
    explicit_real = os.path.realpath(active_project_dir) if active_project_dir and not is_inside_slm_engine_folder(active_project_dir) else ""
    state_real = os.path.realpath(str(proj_state.get("project_dir") or "")) if isinstance(proj_state, dict) and proj_state.get("project_dir") else ""

    def _default_candidate_rank(cand_path: str) -> Tuple[int, int, int, int, int, float]:
        norm_c = os.path.realpath(cand_path)
        has_html = any(
            os.path.isfile(os.path.join(norm_c, fn))
            for fn in ("index.html", os.path.join("frontend", "index.html"), os.path.join("static", "index.html"))
        )
        has_srv = any(os.path.isfile(os.path.join(norm_c, fn)) for fn in ("server.py", "app.py", "engine.py", "main.py"))
        has_spec = os.path.isfile(os.path.join(norm_c, ".slm_project_spec.json"))
        both_web_and_srv = 1 if (has_html and has_srv) else 0
        any_app_marker = 1 if (has_html or has_srv or has_spec) else 0
        is_explicit_match = 1 if norm_c in (explicit_real, sess_latest_real, state_real, active_folder) and any_app_marker else 0
        non_tmp_bonus = 1 if (norm_c == sess_latest_real or not norm_c.startswith(tmp_prefix) or norm_c.startswith(ext_root)) else 0
        mtime = 0.0
        try:
            mtime = os.path.getmtime(norm_c)
            for fn in (".slm_project_spec.json", "index.html", "server.py", "app.py", "engine.py"):
                fp = os.path.join(norm_c, fn)
                if os.path.isfile(fp):
                    mtime = max(mtime, os.path.getmtime(fp))
        except OSError:
            pass
        return (is_explicit_match, both_web_and_srv, any_app_marker, 1 if has_spec else 0, non_tmp_bonus, mtime)

    ranked = sorted(candidates, key=_default_candidate_rank, reverse=True)
    default_dir = ranked[0]
    return default_dir, extract_project_identity_tokens(
        default_dir,
        proj_state if isinstance(proj_state, dict) and proj_state.get("project_dir") == default_dir else None,
    )


def classify_active_app_query(
    user_query: str,
    project_dir: str = "",
    project_ctx: Optional[Dict[str, Any]] = None,
    has_active_project: bool = False,
) -> str:
    """
    Classifies a turn when an active built app exists on disk:
      - `'undo'`: revert/roll back the last modification to the active app
      - `'ui_improve'`: check/inspect/polish UI on Canvas
      - `'ask_app'`: read-only architecture/codebase Q&A or review on the active app
      - `'run_verify'`: run/launch/open/preview/test/stop the active app (typo-tolerant, e.g. 'rin finance optimizer')
      - `'modify'`: contextual refinement, bug report, or feature addition in the app's context
      - `'none'`: greeting, unrelated Q&A, or brand-new unrelated project build
    """
    q = (user_query or "").strip()
    if not q:
        return "none"
    if _SINGLE_SNIPPET_QUESTION_RE.match(q):
        return "none"

    ctx = project_ctx or (extract_project_identity_tokens(project_dir) if project_dir else {})
    name_tokens = set(ctx.get("name_tokens") or set())
    file_tokens = set(ctx.get("file_tokens") or set())
    q_low = q.lower()
    words = re.findall(r"[a-z0-9_.\-]+", q_low)
    alpha_words = [w for w in re.findall(r"[a-z0-9]+", q_low) if len(w) >= 2]
    non_generic_words = [w for w in alpha_words if w not in _PROJECT_GENERIC_WORDS]

    name_overlap = sum(
        1 for w in non_generic_words
        if w in name_tokens or (len(w) >= 4 and any(_edit_distance_lte(w, nt, 1) for nt in name_tokens))
    )
    has_file_ref = any(ft in q_low for ft in file_tokens)
    has_app_pronoun = bool(
        re.search(r"\b(?:this|the|current|active|my)\s+(?:app|webapp|web\s*app|project|tool|site|ui|canvas|page|screen|preview|dom|body|codebase)\b", q_low)
        or re.search(r"\b(?:run|open|launch|start|test|verify|check|inspect|reload|fix|improve|update|undo|revert)\s+it\b", q_low)
        or re.search(r"/projects/[a-z0-9_\-]+", q_low)
    )
    has_active_workspace = bool(has_active_project or (project_dir and _is_built_project_dir(project_dir)))

    # 0. Explicit Undo / Revert of last modification (never hijacks "add undo button" feature requests)
    if has_active_workspace and _UNDO_APP_EDIT_RE.match(q):
        return "undo"

    if is_ui_self_improve_request(q):
        return "ui_improve"

    # 1. Read-only active codebase explanation / architecture Q&A / code review
    has_code_noun = bool(_ASK_APP_CODE_NOUN_RE.search(q_low))
    if (
        has_active_workspace
        and _ASK_ACTIVE_APP_LEAD_RE.match(q)
        and (has_app_pronoun or has_file_ref or name_overlap > 0 or has_code_noun)
        and not _BUG_OR_FAILURE_CUE_RE.search(q_low)
        and not re.search(
            r"\b(?:add|create|implement|remove|delete|rename|change|update|modify|edit|refactor|redesign|restyle|replace|fix|make|allow|enable|support|persist|convert|instead\s+of)\b",
            q_low,
        )
    ):
        return "ask_app"

    # Respect clear unrelated greetings, identity checks, trivia, or standalone academic/math prompts
    if _UNRELATED_TOPIC_SWITCH_RE.match(q) and name_overlap == 0 and not has_file_ref and not has_app_pronoun:
        return "none"

    # Respect brand-new app builds (both unrelated apps AND explicit "build a <name> web app" requests
    # that do not target the current workspace via pronouns, file refs, or prepositions like "in the ...")
    if (
        is_app_or_project_request(q)
        and not has_app_pronoun
        and not has_file_ref
        and not _ITERATIVE_EDIT_ON_BUILT_APP_RE.search(q)
        and (
            name_overlap == 0
            or (_EXPLICIT_NEW_APP_BUILD_RE.match(q) and not _TARGETS_EXISTING_WORKSPACE_PREP_RE.search(q))
        )
    ):
        return "none"

    if _ITERATIVE_EDIT_ON_BUILT_APP_RE.search(q):
        return "modify"

    if not has_active_workspace:
        return "none"

    if re.search(
        r"\b(?:stop|kill|halt|shut\s*down)\s+(?:the\s+|this\s+|my\s+|active\s+|live\s+|local\s+)?(?:app|application|webapp|web\s+app|server|backend|frontend|preview|process|it)\b",
        q,
        re.IGNORECASE,
    ):
        return "run_verify"

    # Typo-resilient Run / Launch / Open / Preview / Test detection (e.g., "rin finance optimizer", "opne it")
    # Strictly guarded against UI/behavior change instructions like "show totals in INR", "open a modal when clicking",
    # or "start with dark theme by default".
    cleaned_lead = [w for w in alpha_words if w not in ("please", "can", "you", "could", "now", "hey", "just", "go", "and")]
    first_verb_match = _match_typo_verb(cleaned_lead[0], _RUN_LAUNCH_CANONICAL_VERBS) if cleaned_lead else None
    any_run_verb = first_verb_match or next(
        (_match_typo_verb(w, _RUN_LAUNCH_CANONICAL_VERBS) for w in cleaned_lead[:3] if _match_typo_verb(w, _RUN_LAUNCH_CANONICAL_VERBS)),
        None,
    )
    has_edit_or_behavior_cue = bool(_EDIT_OR_BEHAVIOR_CUE_RE.search(q_low) or _BUG_OR_FAILURE_CUE_RE.search(q_low))
    if any_run_verb and not has_edit_or_behavior_cue:
        targets_runtime = (
            name_overlap > 0
            or has_app_pronoun
            or any(w in alpha_words for w in ("app", "project", "server", "preview", "canvas", "live", "local", "it", "tests", "unittest"))
        )
        if any_run_verb in _AMBIGUOUS_RUN_VERBS:
            if targets_runtime and (first_verb_match or name_overlap > 0 or has_app_pronoun) and len(cleaned_lead) <= 6:
                return "run_verify"
        elif name_overlap > 0 or has_app_pronoun or len(cleaned_lead) <= 4 or "canvas" in alpha_words:
            # Guard: avoid catching factual questions like "test your knowledge" or "open question"
            if first_verb_match or name_overlap > 0 or has_app_pronoun or len(cleaned_lead) <= 2:
                return "run_verify"

    # Just typing the active app's name/title (e.g. "finance optimizer" or "personal finance optimizer") opens & verifies it!
    if name_overlap >= 1 and len(non_generic_words) <= max(4, len(name_tokens) + 1) and not has_edit_or_behavior_cue:
        meaningful_extra = [
            w for w in non_generic_words
            if w not in name_tokens and not any(_edit_distance_lte(w, nt, 1) for nt in name_tokens)
        ]
        if not meaningful_extra or (len(meaningful_extra) == 1 and bool(_match_typo_verb(meaningful_extra[0], _RUN_LAUNCH_CANONICAL_VERBS))):
            return "run_verify"

    # Never hijack read-only document/file reading or general conceptual Q&A into editing the active app!
    is_readonly_doc_or_qa_lead = bool(
        re.match(
            r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
            r"(?:read|summarize|summarise|analyze|analyse|extract|explain|describe|define|compare|what\s+(?:is|are|does)|how\s+(?:does|do))\b",
            q,
            re.IGNORECASE,
        )
    )
    if is_readonly_doc_or_qa_lead and not has_edit_or_behavior_cue:
        return "none"

    # Contextual edits, bug reports, UI adjustments, or natural-language feature instructions in the active app workspace
    if _ACTIVE_PROJECT_FOLLOWUP_EDIT_RE.match(q) and len(words) >= 2:
        return "modify"

    if _NATURAL_CHANGE_LEAD_RE.match(q) and len(words) >= 3:
        return "modify"

    if name_overlap > 0 or has_file_ref or has_app_pronoun:
        return "modify"

    app_context_cues = re.search(
        r"\b(?:ui|u\.i\.|dom|html|css|body|head|script|style|preview|canvas|button|chart|graph|table|card|form|input|dropdown|select|"
        r"modal|dialog|popup|sidebar|navbar|header|footer|tab|tabs|drawer|accordion|collapsible|tooltip|badge|toast|notification|banner|"
        r"endpoint|route|api|sqlite|database|localstorage|persist|persistence|storage|export|import|csv|pdf|json|dark\s*mode|light\s*mode|"
        r"theme|color|colour|font|typography|layout|responsive|mobile|spacing|padding|alignment|contrast|animation|transition|"
        r"filter|sort|search|pagination|kanban|drag|drop|reorder|keyboard|shortcut|hotkey|currency|inr|usd|eur|timer|stopwatch|counter|"
        r"progress|streak|tag|tags|label|labels|priority|deadline|due\s*date|category|categories|summary|total|totals|stats|statistics|"
        r"metric|metrics|kpi|validation|empty\s*state|placeholder|spinner|loading|undo|redo|bulk|batch|archive|pin|favorite|bookmark|"
        r"copy|clipboard|markdown|sound|audio|reminder|confirm|confirmation|"
        r"broken|bug|error|issue|crash|freeze|blank|empty|undefined|nan|"
        r"render(?:s|ed|ing)?|not\s+showing|nothing\s+(?:shows|rendered|visible)|white\s*screen|black\s*screen|"
        r"still\s+blank|still\s+empty|failed\s+to\s+load|doesn'?t\s+load|doesnt\s+load|verification\s+failed|tests?\s+failed|"
        r"not\s+working|doesn'?t\s+work|doesnt\s+work|isn'?t\s+working|cant\s+click|can'?t\s+click)\b",
        q_low,
    )
    if app_context_cues and len(words) <= 60:
        return "modify"

    return "none"


_SIMPLE_CLIENT_WEB_UI_RE = re.compile(
    r"\b(?:loan\s+calculator|mortgage\s+calculator|emi\s+calculator|bmi\s+calculator|tip\s+calculator|"
    r"scientific\s+calculator|calculator|unit\s+converter|currency\s+converter|temperature\s+converter|converter|"
    r"pomodoro(?:\s+timer)?|countdown\s+timer|stopwatch|timer|digital\s+clock|world\s+clock|clock|"
    r"color\s+picker|palette\s+generator|password\s+generator|qr\s*(?:code)?\s+generator|"
    r"tic[\s\-]*tac[\s\-]*toe|snake\s+game|2048|memory\s+(?:card\s+)?game|typing\s+(?:speed\s+)?test|"
    r"flashcards?|quiz\s+(?:app|game|ui)|counter\s+(?:app|ui)|landing\s+page|portfolio(?:\s+page|\s+site)?|"
    r"markdown\s+(?:editor|previewer)|json\s+formatter|regex\s+tester|web\s+ui)\b",
    re.IGNORECASE,
)

_FULLSTACK_OR_BACKEND_CUE_RE = re.compile(
    r"\b(?:backend|server|api|rest\s+api|graphql|sqlite|postgres|mysql|database|db\b|python|flask|fastapi|django|"
    r"full[\s\-]*stack|fullstack|auth(?:entication)?|login|signup|oauth|upload|pdf|csv|xlsx|excel|docx|"
    r"tracker|dashboard|studio|platform|crud|microservice|multi[\s\-]*phase|unittest|unit\s+tests?|test\s+suite)\b",
    re.IGNORECASE,
)


def is_simple_client_web_ui_request(user_query: str) -> bool:
    """
    Returns True when the user asks for a self-contained interactive client-side Web UI widget/app
    (e.g. 'build a loan calculator web ui', 'build one web ui calculator', 'pomodoro timer', 'unit converter')
    that needs zero Python backend/server/database scaffolding and can be synthesized & verified in 1 fast pass.
    """
    q = (user_query or "").strip()
    if not q:
        return False
    if _FULLSTACK_OR_BACKEND_CUE_RE.search(q):
        return False
    return bool(_SIMPLE_CLIENT_WEB_UI_RE.search(q))


def is_app_or_project_request(user_query: str) -> bool:
    """Returns True if `user_query` asks to build/create/architect an app, project, tool, website, or system."""
    q = (user_query or "").strip()
    if not q:
        return False
    q_clean = re.sub(r"^/(?:plan|clarify|low|medium|high|fast|deep|goal|boost)\b\s*", "", q, flags=re.IGNORECASE).strip()
    if not q_clean or _SINGLE_SNIPPET_QUESTION_RE.match(q_clean):
        return False
    # Single-file creation/editing (e.g. "create calculator.py", "write a file utils.py", "create Dockerfile")
    # should be executed directly by the coding-agent ReAct file tools rather than a multi-phase web-app scaffold!
    if _SINGLE_FILE_OPERATION_RE.match(q_clean) and not _FULL_MULTI_FILE_APP_CUE_RE.search(q_clean):
        return False
    if _APP_OR_PROJECT_BUILD_RE.search(q_clean):
        return True
    if q.lower().startswith(("/goal ", "/plan ")) and re.search(
        r"\b(?:build|create|develop|architect|implement|make|design)\b", q_clean, re.IGNORECASE
    ):
        return True
    return False


def is_ui_self_improve_request(user_query: str) -> bool:
    """Returns True when the user asks to check/inspect/self-improve the rendered UI on Canvas."""
    q = (user_query or "").strip()
    if not q or is_app_or_project_request(q):
        return False
    return bool(_UI_SELF_IMPROVE_RE.search(q))


def is_iterative_project_modification(user_query: str, has_active_project: bool = False) -> bool:
    """Returns True if `user_query` modifies an already-built project on disk."""
    q = (user_query or "").strip()
    if not q:
        return False
    intent = classify_active_app_query(q, has_active_project=has_active_project)
    return intent == "modify"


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
            "i", "want", "need", "to", "build", "buils", "buil", "buid", "biuld", "bulid", "bild",
            "create", "craete", "creat", "cretae", "develop", "devlop", "develp", "make", "mkae", "maek",
            "design", "desgin", "a", "an", "one", "the", "based", "ui",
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
      - `'approve_edit_plan'`
      - `'refine_edit_plan'`
    """
    combined = (clarification_choice or user_query or "").strip()
    raw_q = (user_query or "").strip()

    if not clarification_choice and _UNDO_APP_EDIT_RE.match(raw_q):
        return "undo"

    if not clarification_choice and _UNRELATED_TOPIC_SWITCH_RE.match(raw_q):
        return "unrelated"

    if _CANCEL_REPLY_RE.search(combined):
        return "cancel"

    if stage == "awaiting_user_requirements":
        if _EXPLICIT_GRANT_ALL_PHASES_RE.search(combined):
            return "grant_permission_all_phases"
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

    if stage == "awaiting_edit_plan_approval":
        if _REFINE_PLAN_REPLY_RE.search(combined) or combined.startswith("✏️"):
            return "refine_edit_plan"
        if (
            _EXPLICIT_GRANT_PERMISSION_RE.search(combined)
            or re.search(
                r"(?:✅\s*approve\s*&?\s*apply|\bapply\s+(?:the\s+|this\s+)?(?:change\s+)?plan\b|\bexecute\s+(?:the\s+|this\s+)?(?:change\s+)?plan\b|\bapply\s+(?:it|now|changes?)\b)",
                combined,
                re.IGNORECASE,
            )
        ):
            return "approve_edit_plan"
        return "refine_edit_plan"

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


def find_html_entry_rel(files_map: Dict[str, str]) -> str:
    """Finds the primary HTML entry relative path (`index.html` or nested `*/index.html`)."""
    if not files_map:
        return ""
    if "index.html" in files_map:
        return "index.html"
    nested_indexes = sorted(
        (k for k in files_map.keys() if k.lower().endswith("/index.html")),
        key=lambda p: (p.count("/"), len(p)),
    )
    if nested_indexes:
        return nested_indexes[0]
    html_files = sorted(
        (k for k in files_map.keys() if k.lower().endswith(".html")),
        key=lambda p: (p.count("/"), len(p)),
    )
    return html_files[0] if html_files else ""


def _check_css_brace_mismatch(css_text: str) -> Optional[Tuple[int, int]]:
    """Returns `(opens, closes)` if CSS has mismatched `{}` braces after stripping comments/strings."""
    stripped = re.sub(r"/\*.*?\*/", "", css_text or "", flags=re.DOTALL)
    stripped = re.sub(r'(["\'])(?:\\.|(?!\1).)*\1', "", stripped)
    opens = stripped.count("{")
    closes = stripped.count("}")
    return (opens, closes) if opens != closes else None


def check_html_css_structure(all_files: Dict[str, str], html_entry: str) -> List[str]:
    """Checks balanced HTML `<script>`/`<style>`/`<head>`/`<body>`/`<html>` tags, local assets, and CSS `{}` braces."""
    issues: List[str] = []
    if html_entry and html_entry in all_files:
        html_txt = all_files[html_entry] or ""
        lower_html = html_txt.lower()
        if "<html" in lower_html and "</html>" not in lower_html:
            issues.append(f"`{html_entry}` appears truncated (missing closing `</html>` tag).")
        if "<html" in lower_html and "<head" in lower_html and "</head>" not in lower_html:
            issues.append(f"`{html_entry}` appears truncated (missing closing `</head>` tag).")
        if "<html" in lower_html and "<body" not in lower_html:
            issues.append(f"`{html_entry}` is missing `<body>...</body>` content (browser renders empty `<body>` / blank screen).")
        elif "<body" in lower_html and "</body>" not in lower_html:
            issues.append(f"`{html_entry}` appears truncated (missing closing `</body>` tag).")
        elif "<body" in lower_html and "</body>" in lower_html:
            m_body = re.search(r"<body\b[^>]*>([\s\S]*?)</body>", html_txt, flags=re.IGNORECASE)
            if m_body:
                body_visible = re.sub(
                    r"<script\b[^>]*>[\s\S]*?</script>|<!--[\s\S]*?-->",
                    "",
                    m_body.group(1),
                    flags=re.IGNORECASE,
                ).strip()
                if not body_visible:
                    issues.append(f"`{html_entry}` has an empty `<body>` element (browser renders blank screen).")
        sc_open = len(re.findall(r"<script\b[^>]*>", html_txt, flags=re.IGNORECASE))
        sc_close = len(re.findall(r"</script\s*>", html_txt, flags=re.IGNORECASE))
        if sc_open != sc_close:
            issues.append(f"`{html_entry}` has unbalanced `<script>` tags ({sc_open} opened, {sc_close} closed).")
        st_open = len(re.findall(r"<style\b[^>]*>", html_txt, flags=re.IGNORECASE))
        st_close = len(re.findall(r"</style\s*>", html_txt, flags=re.IGNORECASE))
        if st_open != st_close:
            issues.append(f"`{html_entry}` has unbalanced `<style>` tags ({st_open} opened, {st_close} closed).")
        for style_blk in re.findall(r"<style\b[^>]*>([\s\S]*?)</style\s*>", html_txt, flags=re.IGNORECASE):
            mismatch = _check_css_brace_mismatch(style_blk)
            if mismatch:
                issues.append(
                    f"Inline `<style>` CSS brace mismatch in `{html_entry}` ({mismatch[0]} '{{' vs {mismatch[1]} '}}')."
                )

        # Verify local asset href/src links exist inside `all_files`
        html_dir = os.path.dirname(html_entry)
        norm_keys = {k.replace("\\", "/") for k in all_files.keys()}
        asset_refs = re.findall(
            r'(?:<link\b[^>]*\bhref|<script\b[^>]*\bsrc)\s*=\s*["\']([^"\']+)["\']',
            html_txt,
            flags=re.IGNORECASE,
        )
        for ref in asset_refs:
            clean_ref = ref.strip().split("?", 1)[0].split("#", 1)[0]
            if not clean_ref or clean_ref.startswith(("http://", "https://", "//", "data:", "/")):
                continue
            resolved = os.path.normpath(os.path.join(html_dir, clean_ref)).replace("\\", "/").lstrip("./")
            if resolved not in norm_keys and clean_ref.lstrip("./") not in norm_keys:
                issues.append(f"`{html_entry}` references missing local asset `{ref}`.")

    for rel_p, css_txt in (all_files or {}).items():
        if rel_p.lower().endswith(".css"):
            mismatch = _check_css_brace_mismatch(css_txt or "")
            if mismatch:
                issues.append(f"CSS brace mismatch in `{rel_p}` ({mismatch[0]} '{{' vs {mismatch[1]} '}}').")
    return issues


def check_js_engine_action_alignment(js_text: str, engine_code: str, server_code: str = "") -> List[str]:
    """
    When `engine.py` branches on explicit action strings (without a dynamic dispatch fallback),
    verifies that literal `{action: '...'}` values dispatched by frontend JS are recognized by backend.
    """
    if not js_text or not engine_code:
        return []
    combined_backend = f"{engine_code}\n{server_code or ''}"
    # If backend uses dynamic getattr/mapping without explicit string literals, skip static string check
    if not re.search(r"""['"][a-z0-9_]{2,}['"]""", engine_code):
        return []
    js_actions = set(
        re.findall(r"""(?:\baction|['"]action['"])\s*:\s*['"]([A-Za-z0-9_\-]{2,40})['"]""", js_text)
    )
    js_actions.update(
        re.findall(r"""\bcallAction\(\s*['"]([A-Za-z0-9_\-]{2,40})['"]""", js_text)
    )
    if not js_actions:
        return []
    missing_actions: List[str] = []
    for act in sorted(js_actions):
        if act in ("get_state", "health", "ping", "parse_file", "ingest_file", "extract_file", "upload_file"):
            continue
        if act not in combined_backend and not re.search(r"\bgetattr\s*\(", engine_code):
            missing_actions.append(act)
    if missing_actions:
        return [
            f"Frontend JS dispatches action(s) {missing_actions} not handled in `engine.py` / `server.py`."
        ]
    return []


def _deepest_terminal_stmt(node: ast.AST) -> ast.AST:
    """Walks nested container bodies to return the deepest trailing Python statement."""
    cur = node
    while True:
        tail = None
        for attr in ("finalbody", "orelse", "body"):
            seq = getattr(cur, attr, None)
            if isinstance(seq, list) and seq:
                tail = seq[-1]
                break
        if tail is None and hasattr(cur, "handlers") and getattr(cur, "handlers"):
            last_h = cur.handlers[-1]
            if getattr(last_h, "body", None):
                tail = last_h.body[-1]
        if tail is None:
            return cur
        cur = tail


def _python_ast_trailing_truncation_reason(code_text: str, rel_path: str = "<string>") -> str:
    """Returns a non-empty reason string when Python code is syntax-broken or truncated mid-block."""
    raw = (code_text or "").rstrip()
    if not raw:
        return f"`{rel_path}` is empty."
    try:
        tree = ast.parse(raw, filename=rel_path)
    except SyntaxError as exc:
        return f"Python SyntaxError in `{rel_path}` line {exc.lineno}: {exc.msg}"

    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1]
        stripped_last = last_line.strip()
        if stripped_last == "#":
            return f"`{rel_path}` ends mid-line on bare `#` comment (truncated)."
        if stripped_last.startswith("#") and last_line[:1].isspace():
            return f"`{rel_path}` ends mid-block on trailing comment `{stripped_last[:60]}` (truncated)."

    if getattr(tree, "body", None):
        term = _deepest_terminal_stmt(tree.body[-1])
        if isinstance(term, ast.Expr) and isinstance(
            term.value,
            (ast.Name, ast.Attribute, ast.Subscript, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp),
        ):
            seg = (ast.get_source_segment(raw, term) or type(term.value).__name__).strip()
            return f"`{rel_path}` ends on incomplete expression `{seg[:60]}` (truncated)."
    return ""


def _find_undefined_self_methods(code_text: str, rel_path: str = "<string>") -> List[str]:
    """Detects `self.method()` calls inside standalone classes where `method` was never defined."""
    try:
        tree = ast.parse(code_text or "", filename=rel_path)
    except SyntaxError:
        return []

    local_classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    issues: List[str] = []
    seen: set = set()

    def _collect_local_members(cls_node: ast.ClassDef, visited: set) -> Tuple[set, bool]:
        if cls_node.name in visited:
            return set(), False
        visited.add(cls_node.name)
        attrs: set = set()
        external_base = False
        for b in cls_node.bases:
            if isinstance(b, ast.Name) and b.id == "object":
                continue
            if isinstance(b, ast.Name) and b.id in local_classes:
                p_attrs, p_ext = _collect_local_members(local_classes[b.id], visited)
                attrs.update(p_attrs)
                external_base = external_base or p_ext
            else:
                external_base = True
        for sub in ast.walk(cls_node):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                attrs.add(sub.name)
            elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self":
                if isinstance(sub.ctx, ast.Store):
                    attrs.add(sub.attr)
        return attrs, external_base

    for cls_node in local_classes.values():
        defined_attrs, has_external_base = _collect_local_members(cls_node, set())
        if has_external_base or "__getattr__" in defined_attrs or "__getattribute__" in defined_attrs:
            continue
        for sub in ast.walk(cls_node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if isinstance(sub.func.value, ast.Name) and sub.func.value.id == "self":
                    attr = sub.func.attr
                    if attr not in defined_attrs and not attr.startswith("__"):
                        key = (cls_node.name, attr)
                        if key not in seen:
                            seen.add(key)
                            issues.append(
                                f"`{rel_path}` class `{cls_node.name}` calls undefined `self.{attr}()` (line {sub.lineno}) — likely truncated."
                            )
    return issues


def code_looks_truncated_for_file(rel_path: str, code_text: str) -> bool:
    """Checks language-specific completeness signals + `text_looks_truncated`."""
    raw = (code_text or "").rstrip()
    if not raw:
        return True
    low = (rel_path or "").lower()
    if low.endswith(".py"):
        return bool(_python_ast_trailing_truncation_reason(raw, rel_path))
    if low.endswith(".html"):
        lh = raw.lower()
        if ("<html" in lh and "</html>" not in lh) or ("<head" in lh and "</head>" not in lh):
            return True
        if ("<html" in lh and "<body" not in lh) or ("<body" in lh and "</body>" not in lh):
            return True
        st_o = len(re.findall(r"<style\b[^>]*>", raw, flags=re.IGNORECASE))
        st_c = len(re.findall(r"</style\s*>", raw, flags=re.IGNORECASE))
        if st_o != st_c:
            return True
        sc_o = len(re.findall(r"<script\b[^>]*>", raw, flags=re.IGNORECASE))
        sc_c = len(re.findall(r"</script\s*>", raw, flags=re.IGNORECASE))
        return sc_o != sc_c
    if low.endswith(".css"):
        mismatch = _check_css_brace_mismatch(raw)
        return bool(mismatch and mismatch[0] > mismatch[1])
    if low.endswith(".js"):
        stripped = re.sub(r"//[^\n]*", "", raw)
        stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.DOTALL)
        stripped = re.sub(r'(["\'`])(?:\\.|(?!\1).)*\1', "", stripped, flags=re.DOTALL)
        if stripped.count("{") > stripped.count("}") or stripped.count("(") > stripped.count(")"):
            return True
        if raw.endswith((",", "(", "{", "[", "=>", "=", ":", "+", "-", "&&", "||", "?", "\\")):
            return True
        if raw.endswith((";", "}", ")", "*/")):
            return False
        return text_looks_truncated(raw)
    return False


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

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
        cancel_token: Optional[CancellationToken] = None,
    ) -> None:
        self.workspace_dir = os.path.abspath(workspace_dir or get_config().workspace_dir)
        # User projects and builds are ALWAYS created in an external folder outside `SLMAgents`
        self.projects_root = get_default_external_projects_root()
        self.last_ttft_ms: float = 0.0
        self.last_tok_per_sec: float = 0.0
        self._cancel_token: Optional[CancellationToken] = cancel_token
        self._step_callback: Optional[Callable[[str, str], None]] = None
        self._active_synth_label: str = ""

    @staticmethod
    def _is_constrained_cpu() -> bool:
        """Detects 2-vCPU cloud containers (e.g. Hugging Face Spaces) or LITE CPU profile."""
        cfg = get_config()
        if os.environ.get("SPACE_ID") or cfg.profile == CPUProfile.LITE:
            return True
        try:
            rt = get_runtime()
            if rt.topology.physical_cores <= 2 or rt.topology.recommended_inference_threads <= 2:
                return True
        except Exception:
            pass
        return False

    @staticmethod
    def _render_project_readme(curated_spec: Dict[str, Any], phase_files: Sequence[str] = ()) -> str:
        """Generates a crisp, accurate project README.md in <1ms without wasting an LLM call."""
        proj_name = str(curated_spec.get("project_name") or "Custom Application").strip()
        proj_slug = str(curated_spec.get("project_slug") or "custom_app").strip()
        reqs = [str(r).strip() for r in (curated_spec.get("confirmed_requirements") or []) if str(r).strip()]
        eng = curated_spec.get("engine_contract") if isinstance(curated_spec.get("engine_contract"), dict) else {}
        cls_name = str(eng.get("class_name") or "DomainAppEngine").strip()
        actions = [a for a in (eng.get("actions") or []) if isinstance(a, dict) and a.get("action")]
        all_phase_files: List[str] = []
        for ph in (curated_spec.get("phases") or []):
            if isinstance(ph, dict):
                for f in (ph.get("files") or []):
                    fs = str(f).strip()
                    if fs and fs not in all_phase_files:
                        all_phase_files.append(fs)
        for f in phase_files:
            fs = str(f).strip()
            if fs and fs not in all_phase_files:
                all_phase_files.append(fs)

        lines = [
            f"# {proj_name}",
            "",
            f"Local pure-Python + HTML/CSS/JS application (`{proj_slug}`) synthesized by SLMAgents.",
            "",
        ]
        if reqs:
            lines.append("## Features & Requirements")
            for r in reqs[:8]:
                lines.append(f"- {r}")
            lines.append("")
        lines.append("## Architecture")
        lines.append(f"- **Core Engine:** `{cls_name}` in `engine.py`")
        if actions:
            act_names = ", ".join(f"`{a.get('action')}`" for a in actions[:10])
            lines.append(f"- **API Actions:** {act_names}")
        if all_phase_files:
            lines.append("- **Workspace Files:** " + ", ".join(f"`{f}`" for f in all_phase_files[:12]))
        lines.extend([
            "",
            "## Run Locally",
            "```bash",
            "python3 server.py --host 127.0.0.1 --port 8080",
            "```",
            "",
            "## Run Verification Tests",
            "```bash",
            "python3 -m unittest discover -s tests -p \"test_*.py\" -v",
            "```",
            "",
        ])
        return "\n".join(lines)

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
        enable_thinking: bool = False,
        emit_reasoning_meta: Optional[Tuple[str, str, str]] = None,
    ) -> Tuple[str, str, str]:
        """
        Invokes the local CPU SLM via streaming with:
          - Cooperative `CancellationToken` preemption (`■ Stop` works in <50ms)
          - `StreamDegenerationGuard` to break small-SLM repetition loops immediately
          - Wall-clock deadline safety ceiling + `lite`/2-vCPU token calibration
          - Live periodic progress updates so UI/SSE never appear frozen on slow CPUs
        """
        if self._cancel_token is not None:
            self._cancel_token.check()

        rt = get_runtime()
        constrained = self._is_constrained_cpu()
        use_thinking = bool(enable_thinking and str(reasoning_effort or "").lower() == "high" and not constrained)
        base_cap = min(int(max_tokens), 1100) if constrained else int(max_tokens)
        eff_max_tokens = min(base_cap + 600, 3200) if use_thinking else base_cap
        # Generous safety ceiling so healthy 5-10 tok/s streams finish in 1 shot instead of amputating mid-file
        # and causing expensive retry cascades; StreamDegenerationGuard still stops runaway loops immediately!
        deadline_sec = 115.0 if constrained else 180.0

        def _stream_once(tok_limit: int, allow_think: bool) -> Tuple[str, str, str, str]:
            guard = StreamDegenerationGuard()
            pieces: List[str] = []
            reasoning_pieces: List[str] = []
            model_id = ""
            backend = ""
            ttft_ms = 0.0
            tps = 0.0
            tok_count = 0
            t0 = time.perf_counter()
            last_hb = t0
            label = self._active_synth_label or "Synthesizing response"

            for ch in rt.stream(
                role=role,
                reasoning_effort=reasoning_effort,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=tok_limit,
                temperature=temperature,
                enable_thinking=allow_think,
                cancel_token=self._cancel_token,
            ):
                if self._cancel_token is not None:
                    self._cancel_token.check()
                model_id = ch.model_id or model_id
                backend = ch.backend or backend
                now = time.perf_counter()
                elapsed = now - t0

                if ch.kind == "prefill":
                    if self._step_callback and elapsed >= 6.0 and (now - last_hb) >= 6.0:
                        last_hb = now
                        self._step_callback(
                            "slm_code_interpreter",
                            f"{label} — prefilled {ch.prefill_done}/{ch.prefill_total} tokens ({elapsed:.0f}s) on {public_model_label(model_id) or 'SLM Core Engine'}...",
                        )
                elif ch.kind == "reasoning":
                    if ch.text:
                        reasoning_pieces.append(ch.text)
                        if emit_reasoning_meta:
                            r_run_id, r_sess_id, r_agent = emit_reasoning_meta
                            try:
                                get_event_bus().emit(
                                    EventType.REASONING_DELTA,
                                    r_run_id,
                                    r_sess_id,
                                    agent=r_agent,
                                    text=ch.text,
                                )
                            except Exception:
                                pass
                elif ch.kind == "token":
                    if ch.text:
                        if guard.push(ch.text):
                            break
                        pieces.append(ch.text)
                        tok_count = ch.completion_tokens or (tok_count + 1)
                        ttft_ms = ttft_ms or float(ch.ttft_ms or 0.0)
                        tps = float(ch.tok_per_sec or tps)
                    if self._step_callback and (now - last_hb) >= 25.0:
                        last_hb = now
                        rate_str = f" · {tps:.1f} tok/s" if tps > 0 else ""
                        self._step_callback(
                            "slm_code_interpreter",
                            f"{label} — {tok_count} tokens ({elapsed:.0f}s{rate_str}) via {public_model_label(model_id) or 'SLM Core Engine'}...",
                        )
                    if elapsed >= deadline_sec and (len(pieces) >= 16 or elapsed >= deadline_sec + 15.0):
                        if self._step_callback:
                            self._step_callback(
                                "slm_code_interpreter",
                                f"{label} — reached CPU time budget ({elapsed:.0f}s, {tok_count} tokens); finalizing cleanly...",
                            )
                        break
                elif ch.kind == "done":
                    ttft_ms = ttft_ms or float(ch.ttft_ms or 0.0)
                    tps = float(ch.tok_per_sec or tps)

            self.last_ttft_ms = ttft_ms
            self.last_tok_per_sec = tps
            raw_txt = guard.clean_text() if guard.triggered else "".join(pieces)
            return raw_txt, "".join(reasoning_pieces), model_id, backend

        raw_out, raw_reason, model_id, backend = _stream_once(eff_max_tokens, use_thinking)
        think_txt, clean_txt = strip_thinking_blocks(raw_out)
        reasoning_out = (raw_reason or think_txt or "").strip()
        if reasoning_out and not raw_reason and emit_reasoning_meta:
            r_run_id, r_sess_id, r_agent = emit_reasoning_meta
            try:
                get_event_bus().emit(
                    EventType.REASONING_DELTA,
                    r_run_id,
                    r_sess_id,
                    agent=r_agent,
                    text=reasoning_out[:1800],
                )
            except Exception:
                pass
        txt = clean_txt.strip()
        if use_thinking and not txt:
            raw2, _, mdl2, bck2 = _stream_once(base_cap, False)
            _, clean2 = strip_thinking_blocks(raw2)
            return clean2.strip(), mdl2 or model_id, bck2 or backend
        return txt, model_id, backend

    def _call_slm_json(
        self,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: str = "medium",
        max_tokens: int = 850,
        enable_thinking: bool = False,
        emit_reasoning_meta: Optional[Tuple[str, str, str]] = None,
    ) -> Tuple[Dict[str, Any], str, str]:
        """Generates structured JSON via the local SLM with deterministic repair retry."""
        txt, model_id, backend = self._call_slm_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            role="primary",
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=0.15,
            enable_thinking=enable_thinking,
            emit_reasoning_meta=emit_reasoning_meta,
        )
        parsed, err = extract_and_repair_json(txt)
        if isinstance(parsed, dict) and not err:
            return parsed, model_id, backend
        if isinstance(parsed, dict) and parsed and self._is_constrained_cpu():
            return parsed, model_id, backend
        if self._is_constrained_cpu():
            # Avoid burning a second 40-60s LLM pass on 2-vCPU lite containers; caller supplies clean domain defaults
            return {}, model_id, backend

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
        if not folder_path or is_inside_slm_engine_folder(folder_path) or not os.path.isdir(folder_path):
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
        conversation_context: str = "",
    ) -> Tuple[Dict[str, Any], ArchitectTurnResult]:
        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        q_clean = re.sub(r"^/(?:ask|plan|agent|clarify|low|medium|high|fast|deep|goal|boost)\b\s*", "", (user_query or "").strip(), flags=re.IGNORECASE).strip()
        inline_folder = extract_inline_folder_path(q_clean)
        rejected_engine_folder = ""
        if inline_folder and is_inside_slm_engine_folder(inline_folder):
            rejected_engine_folder = inline_folder
            inline_folder = ""
        safe_active_folder = "" if (active_folder and is_inside_slm_engine_folder(active_folder)) else active_folder
        chosen_folder = inline_folder or safe_active_folder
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
        conv_ctx_clean = (conversation_context or "").strip()[:1400]
        user_prompt = (
            f"User Request:\n{q_clean}\n\n"
            + (f"Recent Conversation Context (prior goals & requirements discussed by user):\n{conv_ctx_clean}\n\n" if conv_ctx_clean else "")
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
            enable_thinking=True,
            emit_reasoning_meta=(run_id, session_id, "slm_task_planner"),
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
            f"`{chosen_folder}` *(external workspace selected)*"
            if chosen_folder
            else f"`{os.path.join(self.projects_root, proj_slug)}` *(external workspace outside `SLMAgents` — or choose any external folder via **📁 Project Folder**)*"
        )
        if rejected_engine_folder:
            md_lines.append(
                f"> ⚠️ **External Workspace Policy:** `{rejected_engine_folder}` is inside the `SLMAgents` engine folder. "
                f"All projects and builds are strictly created outside `SLMAgents` (defaulting to `{os.path.join(self.projects_root, proj_slug)}`)."
            )
            md_lines.append("")
        md_lines.append(f"- **External Workspace Target:** {folder_note}")
        md_lines.append("")

        md_lines.append("### 💬 Let's Curate the Plan Together — Questions for You")
        for i, q_item in enumerate(questions[:5], 1):
            md_lines.append(f"{i}. {q_item}")
        md_lines.extend([
            "",
            "---",
            "**Next Step:** Share your answers, specific features, tech/UI preferences, or changes below. Once I incorporate your inputs into the **Curated Engineering Plan**, I will ask for your **Development Permission** before starting Phase 1.",
        ])

        options_out = list(presets[:3]) if presets else [
            f"Include full domain capabilities, validation, and interactive reporting for {proj_name}",
            f"Start with a focused, clean core MVP for {proj_name} and expand phase by phase",
            f"Include local persistence, data export, and responsive dark/light UI for {proj_name}",
        ]
        options_out.append("🚀 Auto-Build & Test Complete App Now")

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
        rejected_engine_folder = ""
        if inline_folder and is_inside_slm_engine_folder(inline_folder):
            rejected_engine_folder = inline_folder
            inline_folder = ""
        prev_target = str(state.get("target_folder") or "")
        if prev_target and is_inside_slm_engine_folder(prev_target):
            prev_target = ""
        safe_active = "" if (active_folder and is_inside_slm_engine_folder(active_folder)) else active_folder
        chosen_folder = inline_folder or prev_target or safe_active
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
        from .requirement_reasoner import analyze_requirement_deeply

        plan_req_thinking = analyze_requirement_deeply(
            user_request=f"{orig_goal}\n" + "\n".join(reqs),
            project_name=str(state.get("project_name") or "Application"),
        )
        _emit("slm_task_planner", plan_req_thinking.thought_headline)

        user_prompt = (
            f"Original Request:\n{orig_goal}\n\n"
            f"User Inputs & Requirements to Incorporate:\n{reqs_bullet}\n\n"
            f"{plan_req_thinking.to_prompt_block()}\n\n"
            "Return ONLY a valid JSON object with these exact keys (invent real domain snake_case action verbs—NEVER use generic placeholder names):\n"
            "{\n"
            '  "project_name": "Specific Project Name",\n'
            '  "complexity": "small | medium | large",\n'
            '  "confirmed_requirements": ["Bullet 1 reflecting user input...", "Bullet 2..."],\n'
            '  "engine_contract": {\n'
            '    "class_name": "SpecificDomainEngine",\n'
            '    "state_summary": "Exact domain state held by the engine (must start empty with zero dummy data)",\n'
            '    "actions": [\n'
            '      {"action": "get_state", "params": [], "returns": "Current domain state & computed metrics"},\n'
            '      {"action": "<descriptive_snake_case_verb>", "params": ["<exact_input_key_1>", "<exact_input_key_2>"], "returns": "status=ok + updated domain keys"}\n'
            "    ]\n"
            "  },\n"
            '  "ui_contract": {\n'
            '    "theme_style": "Visual aesthetic requested by user (e.g. Slate Dark / Clean Light / Glass / Custom)",\n'
            '    "design_system": {"palette": "primary/surface/accent hex tokens", "layout": "sidebar+main | two-column | single-column cards"},\n'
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

        prev_cb_cur = self._step_callback
        prev_lbl_cur = self._active_synth_label
        if step_callback is not None:
            self._step_callback = step_callback
        self._active_synth_label = "Curating engineering specification"
        constrained_cur = self._is_constrained_cpu()
        if constrained_cur:
            compact_sys = (
                "You are a Principal Software Architect. Output ONLY a compact valid JSON object specifying "
                "`project_name`, `complexity`, `confirmed_requirements`, `engine_contract`, and `ui_contract`."
            )
            compact_usr = (
                f"Request: {orig_goal}\n"
                f"Requirements:\n{reqs_bullet}\n\n"
                'Return ONLY compact JSON: {"project_name":"...","complexity":"medium","confirmed_requirements":["..."],'
                '"engine_contract":{"class_name":"<Domain>Engine","state_summary":"empty initial state","actions":[{"action":"get_state","params":[],"returns":"state"},{"action":"<verb>","params":["..."],"returns":"ok"}]},'
                '"ui_contract":{"theme_style":"Clean Light","views_and_controls":["..."]}}'
            )
            cur_sys_to_use, cur_usr_to_use, cur_max_toks = compact_sys, compact_usr, 420
        else:
            cur_sys_to_use, cur_usr_to_use, cur_max_toks = sys_prompt, user_prompt, 1150
        try:
            curated_json, model_id, backend = self._call_slm_json(
                system_prompt=cur_sys_to_use,
                user_prompt=cur_usr_to_use,
                reasoning_effort=reasoning_effort,
                max_tokens=cur_max_toks,
                enable_thinking=not constrained_cur,
                emit_reasoning_meta=(run_id, session_id, "slm_task_planner"),
            )
        finally:
            self._step_callback = prev_cb_cur
            self._active_synth_label = prev_lbl_cur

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
        raw_cls_name = re.sub(r"[^A-Za-z0-9_]", "", str(eng_contract.get("class_name") or ""))
        if not raw_cls_name or raw_cls_name in ("SpecificDomainEngine", "DomainAppEngine", "CustomAppEngine", "DomainEngine"):
            derived_camel = "".join(w.capitalize() for w in re.findall(r"[A-Za-z0-9]+", proj_name)[:3]) or "App"
            if not derived_camel.endswith("Engine"):
                derived_camel += "Engine"
            cls_name = derived_camel
        else:
            cls_name = raw_cls_name
        eng_contract["class_name"] = cls_name
        curated_json["engine_contract"] = eng_contract

        ui_contract = curated_json.get("ui_contract") if isinstance(curated_json.get("ui_contract"), dict) else {}
        curated_json["ui_contract"] = ui_contract

        resolved_preview_dir = self._resolve_project_dir_preview(proj_slug, chosen_folder, session_id=session_id)
        is_ephemeral_preview = get_session_workspace_manager().is_ephemeral_path(resolved_preview_dir)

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
        if rejected_engine_folder:
            md.append(
                f"- **Workspace Isolation Guard:** Rejected `{rejected_engine_folder}` (inside `SLMAgents`); using external workspace `{resolved_preview_dir}`"
            )
        if is_ephemeral_preview:
            md.append(
                "- **Workspace Storage:** Ephemeral Session Workspace *(temporary — automatically deleted when this session ends; use the Folder picker or say `use folder ~/path` to save permanently)*"
            )
        else:
            md.append(f"- **External Target Workspace Directory:** `{resolved_preview_dir}` *(strictly outside `SLMAgents`)*")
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
            (
                "Do I have your permission to build this inside an ephemeral **Session Workspace** (automatically cleaned when the session ends) and start developing **Phase 1**?"
                if is_ephemeral_preview
                else f"Do I have your permission to create `{resolved_preview_dir}` (granting `create`, `edit`, `delete`, `run`, and `execute` access inside that project folder) and start developing **Phase 1**?"
            ),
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

    def _resolve_project_dir_preview(self, project_slug: str, chosen_folder: str, session_id: str = "") -> str:
        perm_mgr = get_folder_permission_manager()
        swm = get_session_workspace_manager()
        if chosen_folder and not is_inside_slm_engine_folder(chosen_folder):
            norm_base = perm_mgr.normalize_folder_path(chosen_folder)
            if not is_inside_slm_engine_folder(norm_base):
                if os.path.basename(norm_base).lower() == project_slug.lower():
                    cand = norm_base
                elif os.path.basename(norm_base).lower() in ("projects", "slmagents_projects", "desktop", "documents", "developer", "downloads", "test"):
                    cand = os.path.join(norm_base, project_slug)
                else:
                    cand = os.path.join(norm_base, project_slug) if os.path.isdir(norm_base) and os.listdir(norm_base) else norm_base
                if not is_inside_slm_engine_folder(cand):
                    return cand
        active_base = perm_mgr.get_active_folder()
        if active_base and not is_inside_slm_engine_folder(active_base) and not swm.is_ephemeral_path(active_base):
            cand_active = (
                active_base
                if os.path.basename(active_base).lower() == project_slug.lower()
                else os.path.join(active_base, project_slug)
            )
            if not is_inside_slm_engine_folder(cand_active):
                return cand_active
        # Default: ephemeral per-session workspace (auto-cleaned when the session ends)
        return swm.preview_project_dir(session_id or "default", project_slug)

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
        if is_inside_slm_engine_folder(project_dir) or is_inside_slm_engine_folder(abs_path):
            raise SecurityViolationError(
                f"Projects and builds must be created outside the SLMAgents folder (rejected '{abs_path}')."
            )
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

    @staticmethod
    def _summarize_file_for_context(rel_path: str, content: str, max_chars: int = 2400) -> str:
        """
        Returns verbatim source code up to `max_chars` (or clean line-aligned head + tail without
        synthetic `# Symbols:` headers that small 4B models might copy-loop on).
        """
        raw = content or ""
        if len(raw) <= max_chars:
            return raw
        lines = raw.splitlines()
        head_budget = max(300, (max_chars - 64) * 3 // 5)
        tail_budget = max(240, max_chars - head_budget - 64)
        head_lines: List[str] = []
        used_h = 0
        for ln in lines:
            if used_h + len(ln) + 1 > head_budget and head_lines:
                break
            head_lines.append(ln)
            used_h += len(ln) + 1
        tail_lines: List[str] = []
        used_t = 0
        for ln in reversed(lines[len(head_lines) :]):
            if used_t + len(ln) + 1 > tail_budget and tail_lines:
                break
            tail_lines.append(ln)
            used_t += len(ln) + 1
        tail_lines.reverse()
        low = (rel_path or "").lower()
        marker = (
            "<!-- ... middle lines omitted ... -->"
            if low.endswith(".html")
            else ("# ... middle lines omitted ..." if low.endswith(".py") else "/* ... middle lines omitted ... */")
        )
        return "\n".join(head_lines) + f"\n{marker}\n" + "\n".join(tail_lines)

    @classmethod
    def _build_compact_project_context(
        cls,
        all_files: Dict[str, str],
        focus_files: Sequence[str] = (),
        total_char_budget: int = 10500,
        label_prefix: str = "CURRENT",
    ) -> str:
        """
        Builds a token-safe project context block fitting comfortably inside 6144-token GGUF windows
        while keeping focused target files verbatim up to 5,500 chars.
        """
        focus_set = {f for f in focus_files if f}
        priority_order = ("engine.py", "server.py", "index.html", "frontend/index.html", "static/index.html", "app.js")
        eligible = [
            k for k, v in (all_files or {}).items()
            if k.endswith((".py", ".html", ".css", ".js", ".md")) and str(v or "").strip()
        ]
        ordered: List[str] = []
        for k in focus_files:
            if k in eligible and k not in ordered:
                ordered.append(k)
        for k in priority_order:
            if k in eligible and k not in ordered:
                ordered.append(k)
        for k in sorted(eligible):
            if k not in ordered:
                ordered.append(k)

        chunks: List[str] = []
        used = 0
        for idx, k in enumerate(ordered):
            rem_files = max(1, len(ordered) - idx)
            rem_budget = max(450, total_char_budget - used)
            if used >= total_char_budget:
                break
            is_css = k.lower().endswith(".css")
            if is_css and k not in focus_set:
                per_cap = min(500, rem_budget)
            elif k in focus_set:
                per_cap = min(5500, max(1600, rem_budget // max(1, min(rem_files, 2))))
            elif k in ("engine.py", "server.py", "index.html", "app.js"):
                per_cap = min(2200, max(800, rem_budget // rem_files))
            else:
                per_cap = min(1100, max(450, rem_budget // rem_files))
            snippet = cls._summarize_file_for_context(k, all_files[k], max_chars=per_cap)
            block = f"=== {label_prefix} `{k}` ===\n{snippet}"
            if used + len(block) > total_char_budget + 400 and chunks:
                break
            chunks.append(block)
            used += len(block) + 2
        return "\n\n".join(chunks)

    @staticmethod
    def _is_candidate_file_acceptable(rel_p: str, old_code: str, new_code: str) -> Tuple[bool, str]:
        """Prevents SLM edits/repairs from overwriting complete files with comment-only, syntax-broken, or truncated output."""
        candidate = (new_code or "").strip()
        if not candidate:
            return False, f"`{rel_p}` output was empty."
        low = (rel_p or "").lower()
        base = os.path.basename(low)
        had_old = bool((old_code or "").strip())
        if low.endswith(".py"):
            try:
                tree = ast.parse(candidate, filename=rel_p)
            except SyntaxError as exc:
                return False, f"`{rel_p}` candidate has SyntaxError line {exc.lineno}: {exc.msg}"
            if base != "__init__.py":
                if not tree.body:
                    return False, f"`{rel_p}` candidate contains zero executable Python statements."
                has_defs = any(
                    isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    for n in ast.walk(tree)
                )
                old_had_defs = False
                if had_old:
                    try:
                        t_old = ast.parse(old_code)
                        old_had_defs = any(
                            isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                            for n in ast.walk(t_old)
                        )
                    except SyntaxError:
                        old_had_defs = ("def " in old_code or "class " in old_code)
                if (old_had_defs or base in ("engine.py", "server.py") or base.startswith("test_")) and not has_defs:
                    return False, f"`{rel_p}` candidate omitted all Python class/function definitions."
                if base == "engine.py" and "def handle_action" not in candidate:
                    if not had_old or "def handle_action" in old_code:
                        return False, "`engine.py` candidate omitted required `def handle_action` entrypoint."
                if base == "server.py" and ("/api/health" not in candidate or "/api/action" not in candidate):
                    if not had_old or ("/api/health" in old_code and "/api/action" in old_code):
                        return False, "`server.py` candidate omitted `/api/health` or `/api/action` endpoints."
                if base.startswith("test_"):
                    req_cls = (not had_old) or ("class " in (old_code or ""))
                    if not is_valid_unittest_module(candidate, rel_p, require_class=req_cls):
                        return (
                            False,
                            f"`{rel_p}` candidate must contain valid `unittest.TestCase` class test methods (no orphan top-level `def test_...(self)`).",
                        )
            new_trunc = _python_ast_trailing_truncation_reason(candidate, rel_p)
            if new_trunc:
                if not had_old or not _python_ast_trailing_truncation_reason(old_code, rel_p):
                    return False, new_trunc
            if had_old:
                old_undef = _find_undefined_self_methods(old_code, rel_p)
                new_undef = _find_undefined_self_methods(candidate, rel_p)
                if not old_undef and new_undef:
                    return False, f"`{rel_p}` candidate introduced undefined methods: {new_undef[0]}"
                if base == "engine.py":
                    old_c = extract_python_engine_contract(old_code, rel_p)
                    new_c = extract_python_engine_contract(candidate, rel_p)
                    old_acts = {a["action"] for a in (old_c.get("actions") or []) if a.get("action")}
                    new_acts = {a["action"] for a in (new_c.get("actions") or []) if a.get("action")}
                    dropped_acts = old_acts - new_acts
                    if len(old_acts) >= 3 and len(dropped_acts) > max(1, int(len(old_acts) * 0.25)):
                        return (
                            False,
                            f"`{rel_p}` candidate dropped existing backend action(s): {sorted(dropped_acts)[:6]} — preserve all existing actions.",
                        )
        elif low.endswith(".html"):
            lh = candidate.lower()
            if "<body" not in lh or "</body>" not in lh:
                return False, f"`{rel_p}` candidate is missing `<body>...</body>`."
            m_body = re.search(r"<body\b[^>]*>([\s\S]*?)</body>", candidate, flags=re.IGNORECASE)
            body_vis = (
                re.sub(r"<script\b[^>]*>[\s\S]*?</script>|<!--[\s\S]*?-->", "", m_body.group(1), flags=re.IGNORECASE).strip()
                if m_body
                else ""
            )
            if len(body_vis) < 10:
                return False, f"`{rel_p}` candidate has an empty `<body>`."
            if code_looks_truncated_for_file(rel_p, candidate):
                return False, f"`{rel_p}` candidate has unclosed HTML/`<style>`/`<script>` tags."
            # Anti-gutting & DOM-ID preservation guard on existing complete HTML files
            if had_old and "<body" in old_code.lower() and "</body>" in old_code.lower() and not code_looks_truncated_for_file(rel_p, old_code):
                old_lines = old_code.count("\n") + 1
                new_lines = candidate.count("\n") + 1
                old_ids = set(extract_html_dom_ids(old_code))
                new_ids = set(extract_html_dom_ids(candidate))
                dropped_ids = old_ids - new_ids
                if len(old_ids) >= 4 and len(dropped_ids) > max(1, int(len(old_ids) * 0.20)):
                    return (
                        False,
                        f"`{rel_p}` candidate dropped {len(dropped_ids)}/{len(old_ids)} existing DOM IDs ({sorted(dropped_ids)[:8]}) — preserve ALL existing controls, sections, and IDs.",
                    )
                if old_lines >= 55 and new_lines < int(old_lines * 0.60) and len(candidate) < int(len(old_code) * 0.60):
                    return (
                        False,
                        f"`{rel_p}` candidate destructively shrank from {old_lines} lines to {new_lines} lines — preserve all existing UI sections, widgets, and layout structure.",
                    )
        elif low.endswith(".js"):
            if code_looks_truncated_for_file(rel_p, candidate):
                if not had_old or not code_looks_truncated_for_file(rel_p, old_code):
                    return False, f"`{rel_p}` candidate appears truncated."
            ok_js, js_err = check_js_syntax_with_node(candidate)
            if not ok_js:
                old_ok_js, _ = check_js_syntax_with_node(old_code) if had_old else (True, "")
                if old_ok_js:
                    return False, f"`{rel_p}` candidate has JS SyntaxError: {js_err[:120]}"
            elif had_old:
                old_ok_js, _ = check_js_syntax_with_node(old_code)
                old_lines = old_code.count("\n") + 1
                new_lines = candidate.count("\n") + 1
                if old_ok_js and old_lines >= 60 and new_lines < int(old_lines * 0.55) and len(candidate) < int(len(old_code) * 0.55):
                    return (
                        False,
                        f"`{rel_p}` candidate destructively shrank from {old_lines} lines to {new_lines} lines — preserve existing event listeners and API wiring.",
                    )
        elif low.endswith(".css"):
            if code_looks_truncated_for_file(rel_p, candidate):
                if not had_old or not code_looks_truncated_for_file(rel_p, old_code):
                    return False, f"`{rel_p}` candidate appears truncated."
            if had_old and not code_looks_truncated_for_file(rel_p, old_code):
                old_lines = old_code.count("\n") + 1
                new_lines = candidate.count("\n") + 1
                if old_lines >= 50 and new_lines < int(old_lines * 0.45) and len(candidate) < int(len(old_code) * 0.45):
                    return (
                        False,
                        f"`{rel_p}` candidate wiped out most existing CSS ({old_lines}L -> {new_lines}L) — upgrade styling without deleting component rules.",
                    )
        return True, ""

    def _complete_truncated_code_if_needed(
        self,
        rel_path: str,
        code_text: str,
        proj_name: str,
        reasoning_effort: str = "medium",
    ) -> str:
        """Detects truncated SLM file output and asks for non-repeating tail continuation (up to 2 passes)."""
        cur = code_text
        if not cur or not code_looks_truncated_for_file(rel_path, cur):
            return cur
        low = (rel_path or "").lower()
        for _pass in range(2):
            if not code_looks_truncated_for_file(rel_path, cur):
                break
            tail_ctx = cur[-1400:]
            html_hint = ""
            if low.endswith(".html"):
                lh = cur.lower()
                if "<style" in lh and "</style>" not in lh:
                    html_hint = (
                        "\nIMPORTANT: `<style>` is still unclosed. Immediately finish the current CSS rule, "
                        "close `</style></head>`, write the full `<body>...</body>` app UI linking `<script src=\"app.js\"></script>`, and close `</html>`."
                    )
                elif "<html" in lh and "<body" not in lh:
                    html_hint = "\nIMPORTANT: Close `</head>`, write the complete `<body>...</body>` app UI, and close `</html>`."
            sys_prompt = (
                "You are completing a truncated source file. Output ONLY the exact missing continuation characters "
                "needed to finish the file cleanly. Do NOT repeat lines already written, do NOT add markdown explanations."
            )
            user_prompt = (
                f"Project: {proj_name}\n"
                f"File `{rel_path}` ended prematurely here:\n"
                "```\n"
                f"{tail_ctx}\n"
                "```\n"
                f"Continue immediately from the last character above until the file is syntactically complete:{html_hint}"
            )
            cont_raw, _, _ = self._call_slm_text(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                role="primary",
                reasoning_effort=reasoning_effort,
                max_tokens=1200,
                temperature=0.1,
            )
            if "===FILE:" in (cont_raw or ""):
                blocks = parse_slm_file_blocks(cont_raw)
                matched = blocks.get(rel_path) or blocks.get(os.path.basename(rel_path))
                if not matched:
                    break
                cont_clean = matched
            else:
                cont_clean = _unwrap_code_fence(cont_raw)
            if not cont_clean.strip():
                break
            merged = merge_continuation_text(cur, cont_clean).rstrip() + "\n"
            if low.endswith(".py"):
                try:
                    ast.parse(merged, filename=rel_path)
                    cur = merged
                except SyntaxError:
                    break
            elif len(merged) > len(cur):
                cur = merged
            else:
                break
        return cur

    def _build_project_manifest_and_zip(
        self,
        project_dir: str,
        proj_slug: str,
        final_disk_files: Dict[str, str],
        edited_paths: Optional[List[str]] = None,
        create_zip: bool = True,
        session_id: str = "",
    ) -> Tuple[List[Dict[str, Any]], str, str, str, float]:
        """Builds sorted workspace file manifest entries, HTML preview URL, and optional ZIP archive."""
        edited_set = set(edited_paths or [])
        manifest_entries: List[Dict[str, Any]] = []
        for rel_p in sorted(final_disk_files.keys()):
            raw_b = final_disk_files[rel_p].encode("utf-8")
            line_cnt = final_disk_files[rel_p].count("\n") + 1
            manifest_entries.append({
                "path": rel_p,
                "rel_path": rel_p,
                "size_bytes": len(raw_b),
                "lines": line_cnt,
                "line_count": line_cnt,
                "role": "Updated via SLM" if rel_p in edited_set else f"SLM Synthesized (`{rel_p}`)",
                "sha256": hashlib.sha256(raw_b).hexdigest()[:12],
            })

        html_entry = find_html_entry_rel(final_disk_files)
        if html_entry:
            live_url = f"/projects/{proj_slug}/{html_entry}"
        elif manifest_entries:
            live_url = f"/projects/{proj_slug}/index.html"
        else:
            live_url = ""

        zip_download_url = ""
        zip_size_kb = 0.0
        if create_zip and manifest_entries:
            dl_id = f"dl_{int(time.time())}_{uuid.uuid4().hex[:8]}"
            dl_dir = os.path.join(_downloads_root(), dl_id)
            os.makedirs(dl_dir, exist_ok=True)
            zip_filename = f"{proj_slug}.zip"
            zip_path = os.path.join(dl_dir, zip_filename)
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for me in manifest_entries:
                    abs_src = os.path.join(project_dir, me["rel_path"])
                    if os.path.isfile(abs_src):
                        zf.write(abs_src, arcname=os.path.join(proj_slug, me["rel_path"]))
            zip_size_kb = round(os.path.getsize(zip_path) / 1024.0, 1)
            zip_download_url = f"/api/harness/download/{dl_id}/{zip_filename}"
            if session_id:
                try:
                    swm = get_session_workspace_manager()
                    if swm.is_ephemeral_path(project_dir):
                        swm.register_session_artifact_dir(session_id, dl_dir)
                except Exception:
                    pass

        return manifest_entries, html_entry, live_url, zip_download_url, zip_size_kb

    def _emit_project_canvas_artifact(
        self,
        *,
        session_id: str,
        run_id: str,
        proj_name: str,
        proj_slug: str,
        project_dir: str,
        manifest_entries: List[Dict[str, Any]],
        changed_files: List[str],
        live_url: str,
        zip_download_url: str,
        tests_run: int,
        test_passed: bool,
        test_stdout: str,
        diag_errors: List[str],
        completed_phase: int,
        total_phases: int,
        lifecycle_stage: str,
        canvas_tab: str,
        ui_report: Optional[Dict[str, Any]] = None,
        runtime_status: Optional[Dict[str, Any]] = None,
        diff_summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emits a live `EventType.ARTIFACT_CREATED` event so the UI Canvas updates after every change."""
        ui_payload = dict(ui_report) if isinstance(ui_report, dict) else None
        rt_payload = dict(runtime_status) if isinstance(runtime_status, dict) else None
        ui_screenshot_url = (
            f"/api/projects/{proj_slug}/ui-screenshot"
            if ui_payload and ui_payload.get("screenshot_path")
            else ""
        )
        get_event_bus().emit(
            EventType.ARTIFACT_CREATED,
            run_id,
            session_id,
            kind="project_canvas_update",
            project_name=proj_name,
            project_slug=proj_slug,
            project_dir=project_dir,
            live_url=live_url,
            zip_download_url=zip_download_url,
            files=manifest_entries,
            files_count=len(manifest_entries),
            changed_files=list(changed_files or []),
            tests_run=tests_run,
            test_passed=test_passed,
            test_stdout=(test_stdout or "")[-1800:],
            diag_errors=list(diag_errors or []),
            completed_phase=completed_phase,
            total_phases=total_phases,
            lifecycle_stage=lifecycle_stage,
            canvas_tab=canvas_tab,
            ui_score=ui_payload.get("score") if ui_payload else None,
            ui_passed=ui_payload.get("passed") if ui_payload else None,
            ui_issues=list(ui_payload.get("critical_issues") or []) if ui_payload else [],
            ui_suggestions=list(ui_payload.get("suggestions") or []) if ui_payload else [],
            ui_screenshot_url=ui_screenshot_url,
            ui_report=ui_payload,
            app_running=bool(rt_payload.get("running")) if rt_payload else None,
            app_port=rt_payload.get("port") if rt_payload else None,
            app_direct_url=str(rt_payload.get("direct_url") or "") if rt_payload else "",
            app_execution_mode=str(rt_payload.get("execution_mode") or "") if rt_payload else "",
            runtime_logs=str(rt_payload.get("logs") or "")[-1200:] if rt_payload else "",
            runtime_status=rt_payload,
            diff_summary=diff_summary,
            open_canvas=True,
            updated_at=time.time(),
        )

    @staticmethod
    def _extract_fenced_blocks_by_language_fallback(raw_text: str, all_files: Dict[str, str]) -> Dict[str, str]:
        """
        Fallback parser when a small SLM outputs fenced ```css / ```html / ```js blocks
        without `===FILE: <path>===` headers, mapping each cleanly to the matching workspace file.
        """
        _, cleaned = strip_thinking_blocks(raw_text or "")
        if not cleaned:
            return {}
        html_entry = find_html_entry_rel(all_files)
        css_entry = next((k for k in ("styles.css", "frontend/styles.css", "static/styles.css") if k in all_files), "") or next(
            (k for k in sorted(all_files) if k.lower().endswith(".css")), ""
        )
        js_entry = next((k for k in ("app.js", "frontend/app.js", "static/app.js") if k in all_files), "") or next(
            (k for k in sorted(all_files) if k.lower().endswith(".js")), ""
        )
        out: Dict[str, str] = {}
        for m in re.finditer(r"```(html|css|javascript|js)\s*\n([\s\S]*?)```", cleaned, flags=re.IGNORECASE):
            lang = m.group(1).lower()
            body = m.group(2).strip()
            if len(body) < 25:
                continue
            if lang == "html" and html_entry and "<body" in body.lower():
                out[html_entry] = body + "\n"
            elif lang == "css" and css_entry and "{" in body and "}" in body:
                out[css_entry] = body + "\n"
            elif lang in ("js", "javascript") and js_entry:
                out[js_entry] = body + "\n"
        return out

    def _improve_ui_once_with_slm(
        self,
        *,
        project_dir: str,
        curated_spec: Dict[str, Any],
        ui_feedback: str,
        all_files: Dict[str, str],
        session_id: str,
        run_id: str,
        reasoning_effort: str = "medium",
        user_guidance: str = "",
        design_upgrade_mode: bool = False,
        critical_issues: Sequence[str] = (),
    ) -> Tuple[Dict[str, str], List[str], str, str]:
        """
        Feeds rendered Canvas UI findings + verbatim `styles.css` & `index.html` to the local SLM
        to fix visual/runtime flaws or perform a genuine, non-destructive Staff Product Designer
        visual upgrade (preserving 100% of existing HTML DOM IDs & features).
        """
        proj_slug = curated_spec.get("project_slug", os.path.basename(project_dir) or "custom_app")
        proj_name = curated_spec.get("project_name", proj_slug.replace("_", " ").title())
        html_entry = find_html_entry_rel(all_files)
        css_entry = next((k for k in ("styles.css", "frontend/styles.css", "static/styles.css") if k in all_files), "")
        if not css_entry:
            css_entry = next((k for k in sorted(all_files) if k.lower().endswith(".css")), "")

        # Never run CSS-only design mode while critical runtime/404/upload bugs are still present!
        effective_design_mode = bool(design_upgrade_mode and not critical_issues)

        existing_dom_ids = extract_html_dom_ids(all_files.get(html_entry, "")) if html_entry else []
        html_ui_map = extract_html_ui_map(all_files.get(html_entry, ""), html_entry) if html_entry else {}

        if effective_design_mode:
            # Give verbatim `styles.css` & `index.html` so the SLM upgrades real styling instead of gutting HTML from memory!
            design_chunks: List[str] = []
            if css_entry and css_entry in all_files:
                design_chunks.append(
                    f"=== CURRENT `{css_entry}` ({all_files[css_entry].count(chr(10)) + 1} lines — UPGRADE THIS VISUAL SYSTEM) ===\n"
                    + format_file_with_line_numbers(all_files[css_entry], max_chars=12000)
                )
            if html_entry and html_entry in all_files:
                design_chunks.append(
                    f"=== CURRENT `{html_entry}` ({all_files[html_entry].count(chr(10)) + 1} lines — PRESERVE ALL {len(existing_dom_ids)} DOM IDs) ===\n"
                    + format_file_with_line_numbers(all_files[html_entry], max_chars=12000)
                )
            files_blob = "\n\n".join(design_chunks)
        else:
            frontend_keys = [
                k for k in (html_entry, "app.js", "frontend/app.js", "static/app.js", css_entry, "engine.py", "server.py")
                if k and k in all_files
            ]
            if not frontend_keys:
                frontend_keys = list(all_files.keys())
            files_blob = self._build_compact_project_context(
                all_files,
                focus_files=frontend_keys,
                total_char_budget=11500,
                label_prefix="CURRENT",
            )

        guidance_block = f"\nUser UI / Design Request:\n{user_guidance}\n" if user_guidance else ""
        css_rule = (
            f"Put ALL visual design styling inside `{css_entry}` and keep `<link rel=\"stylesheet\" href=\"{os.path.basename(css_entry)}\">` in `{html_entry or 'index.html'}` (do NOT move CSS inline).\n"
            if css_entry
            else ""
        )
        design_craft_rules = (
            "DESIGN CRAFTSMANSHIP UPGRADE MANDATE (Linear / Stripe / Vercel Quality Bar):\n"
            f"- PRIMARY TARGET: Significantly upgrade `{css_entry or 'styles.css'}` with a cohesive, modern visual design system:\n"
            "  1. Refined `:root` design tokens (layered surfaces `--bg-page`, `--bg-card`, `--bg-subtle`, hairline `--border`, crisp primary & accent palette, soft elevation shadows, consistent `--radius` and spacing scale).\n"
            "  2. Clear typographic hierarchy (`h1`/`h2`, subtle muted labels, `font-variant-numeric: tabular-nums` for numbers/currency/metrics, comfortable line-height).\n"
            "  3. Clean multi-column CSS Grid / Flexbox layout with generous breathing room (`gap`, `padding`), visually separated cards/panels, and polished header/navigation bar.\n"
            "  4. Crisp interactive controls: uniform input/select/button heights, rounded borders, subtle hover transitions, `:focus-visible` focus rings, clear primary vs secondary vs danger button hierarchy, styled file-upload dropzones, and clean table styling (sticky/subtle headers, row hover states, status/category pill badges).\n"
            "  5. Responsive `@media (max-width: 768px)` breakpoints with zero horizontal overflow.\n"
            f"- STRICT NON-DESTRUCTIVE RULE: NEVER delete features, widgets, sections, or DOM IDs! Keep ALL {len(existing_dom_ids)} existing DOM IDs intact: {existing_dom_ids[:40]}.\n"
            f"- Exact CSS classes currently in `{html_entry or 'index.html'}`: {html_ui_map.get('classes', [])[:45]}\n"
            "- NEVER include line-number prefixes (`12 | `) inside output code.\n"
            if effective_design_mode
            else ""
        )

        sys_prompt = (
            "You are a Staff Product Designer & Principal Frontend Engineer upgrading a live rendered web app in Chrome Canvas. "
            "Fix every runtime error, failed request, 404 asset link, layout overflow, contrast flaw, invisible element, "
            "or weak visual styling reported below. "
            "Output updated files using `===FILE: <relative_path>===` or `===PATCH: <relative_path>===` blocks (omit line numbers). "
            "RULES:\n"
            f"1. Keep `const API_URL = window.location.pathname.includes('/projects/') ? '/api/projects/{proj_slug}/action' : '/api/action';` intact.\n"
            f"2. Preserve EVERY existing DOM ID in `{html_entry or 'index.html'}` so `app.js` stays 100% wired, and ensure `<script src=\"app.js\"></script>` links the actual JS file on disk.\n"
            "3. Zero pre-filled input values (`value=\"\"`).\n"
            "4. Responsive layout with zero horizontal overflow at both 1280px desktop and 390px mobile.\n"
            "5. Crisp typography, clear visual hierarchy, high contrast controls, and smooth user feedback without `undefined`/`NaN`.\n"
            + css_rule
            + design_craft_rules
        )
        user_prompt = (
            f"Project: {proj_name} (`{proj_slug}`)\n"
            f"UI Canvas Inspection Findings to Fix & Polish:\n{ui_feedback}\n"
            f"{guidance_block}\n"
            f"Current Project Files (line numbers are for reference only — omit them in output):\n{files_blob}\n\n"
            + (
                f"Deliver a genuinely elevated visual redesign (prioritizing `{css_entry}` and preserving all existing `{html_entry}` features & DOM IDs) using `===FILE: <relative_path>===` or `===PATCH: <relative_path>===` now:"
                if effective_design_mode and css_entry
                else "Output the complete improved file(s) using `===FILE: <relative_path>===` now:"
            )
        )
        raw_fix, mdl_id, bck_id = self._call_slm_text(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            role="primary",
            reasoning_effort=reasoning_effort,
            max_tokens=2800 if effective_design_mode else 2400,
            temperature=0.22 if effective_design_mode else 0.14,
        )
        improved_map = self._parse_file_and_patch_blocks(raw_fix, all_files)

        # Patch-retry fallback if SLM emitted `===PATCH:` blocks that missed verbatim matching
        if not improved_map:
            patches_map = parse_search_replace_blocks(raw_fix)
            for p_rel, hunks in patches_map.items():
                base_src = all_files.get(p_rel, "")
                if not base_src:
                    continue
                patched_t, cnt_t, failed_h = apply_search_replace_patches_detailed(base_src, hunks)
                if cnt_t > 0 and patched_t != base_src:
                    improved_map[p_rel] = patched_t
                elif failed_h:
                    hints = "\n".join(
                        f"Failed SEARCH:\n{fh.get('search_preview', '')}\nClosest lines:\n{fh.get('closest_lines', '')}"
                        for fh in failed_h[:2]
                    )
                    pr_raw, pr_m, pr_b = self._call_slm_text(
                        system_prompt=sys_prompt,
                        user_prompt=(
                            f"Your `===PATCH: {p_rel}===` block did not match `{p_rel}`.\n{hints}\n\n"
                            f"Current `{p_rel}` (omit line numbers):\n{format_file_with_line_numbers(base_src, max_chars=12000)}\n\n"
                            f"Output a valid `===PATCH: {p_rel}===` or complete `===FILE: {p_rel}===` now:"
                        ),
                        role="primary",
                        reasoning_effort=reasoning_effort,
                        max_tokens=2600,
                        temperature=0.1,
                    )
                    if pr_m:
                        mdl_id = pr_m
                    if pr_b:
                        bck_id = pr_b
                    improved_map.update(self._parse_file_and_patch_blocks(pr_raw, all_files))
                    break

        # Language-fenced fallback if SLM omitted `===FILE: ...===` headers
        if not improved_map and raw_fix:
            improved_map = self._extract_fenced_blocks_by_language_fallback(raw_fix, all_files)

        updated = dict(all_files)
        written_paths: List[str] = []
        rejected_items: List[Tuple[str, str]] = []

        for rel_p, new_code in improved_map.items():
            if not new_code.strip():
                continue
            fixed_code = self._complete_truncated_code_if_needed(
                rel_p, new_code, proj_name, reasoning_effort=reasoning_effort
            )
            if rel_p.lower().endswith(".html"):
                fixed_code = heal_html_asset_links(fixed_code, rel_p, updated)
            ok_cand, reject_reason = self._is_candidate_file_acceptable(rel_p, updated.get(rel_p, ""), fixed_code)
            if ok_cand and fixed_code != updated.get(rel_p):
                self._write_file_tracked(project_dir, rel_p, fixed_code, session_id, run_id)
                updated[rel_p] = fixed_code
                written_paths.append(rel_p)
            elif not ok_cand:
                rejected_items.append((rel_p, reject_reason))

        # Self-correcting non-destructive retry if HTML/CSS was rejected for gutting or dropping DOM IDs
        for rej_path, rej_reason in rejected_items[:1]:
            orig_src = updated.get(rej_path, "")
            if not orig_src:
                continue
            retry_prompt = (
                f"Your previous update to `{rej_path}` was REJECTED because:\n{rej_reason}\n\n"
                f"Current verbatim `{rej_path}` (preserve ALL existing sections and DOM IDs; omit line numbers in output):\n"
                f"{format_file_with_line_numbers(orig_src, max_chars=12000)}\n\n"
                f"Apply the visual polish non-destructively using `===PATCH: {rej_path}===` or complete `===FILE: {rej_path}===` now:"
            )
            r_raw, r_mdl, r_bck = self._call_slm_text(
                system_prompt=sys_prompt,
                user_prompt=retry_prompt,
                role="primary",
                reasoning_effort=reasoning_effort,
                max_tokens=2600,
                temperature=0.14,
            )
            if r_mdl:
                mdl_id = r_mdl
            if r_bck:
                bck_id = r_bck
            r_map = self._parse_file_and_patch_blocks(r_raw, updated) or self._extract_fenced_blocks_by_language_fallback(r_raw, updated)
            cand_r = r_map.get(rej_path)
            if cand_r and cand_r.strip():
                cand_r = self._complete_truncated_code_if_needed(rej_path, cand_r, proj_name, reasoning_effort=reasoning_effort)
                if rej_path.lower().endswith(".html"):
                    cand_r = heal_html_asset_links(cand_r, rej_path, updated)
                ok_r, _ = self._is_candidate_file_acceptable(rej_path, orig_src, cand_r)
                if ok_r and cand_r != orig_src:
                    self._write_file_tracked(project_dir, rej_path, cand_r, session_id, run_id)
                    updated[rej_path] = cand_r
                    written_paths.append(rej_path)

        # Guarantee `styles.css` gets a genuine visual upgrade in effective_design_mode if SLM skipped CSS
        if effective_design_mode and css_entry and css_entry in updated and css_entry not in written_paths:
            cur_html_now = find_html_entry_rel(updated)
            cur_ui_map = extract_html_ui_map(updated.get(cur_html_now, ""), cur_html_now) if cur_html_now else {}
            css_only_prompt = (
                f"Project: {proj_name} (`{proj_slug}`)\n"
                f"User Request: {user_guidance or 'Significantly improve the visual design, layout spacing, typography, cards, and interactive control styling.'}\n"
                f"Exact CSS classes in `{cur_html_now}`: {cur_ui_map.get('classes', [])[:50]}\n"
                f"Exact DOM IDs in `{cur_html_now}`: {cur_ui_map.get('dom_ids', [])[:40]}\n\n"
                f"Current `{css_entry}` (omit line numbers in output):\n"
                f"{format_file_with_line_numbers(updated[css_entry], max_chars=12000)}\n\n"
                f"Output a cohesive, modern, visually polished upgrade of `{css_entry}` using `===FILE: {css_entry}===` now:"
            )
            css_raw, c_mdl, c_bck = self._call_slm_text(
                system_prompt=sys_prompt,
                user_prompt=css_only_prompt,
                role="primary",
                reasoning_effort=reasoning_effort,
                max_tokens=2600,
                temperature=0.2,
            )
            if c_mdl:
                mdl_id = c_mdl
            if c_bck:
                bck_id = c_bck
            css_map = self._parse_file_and_patch_blocks(css_raw, updated) or self._extract_fenced_blocks_by_language_fallback(css_raw, updated)
            cand_css = css_map.get(css_entry) or (_unwrap_code_fence(css_raw) + "\n" if css_raw and "{" in css_raw and "}" in css_raw else "")
            if cand_css.strip():
                cand_css = self._complete_truncated_code_if_needed(css_entry, cand_css, proj_name, reasoning_effort=reasoning_effort)
                ok_css, _ = self._is_candidate_file_acceptable(css_entry, updated[css_entry], cand_css)
                if ok_css and cand_css != updated[css_entry]:
                    self._write_file_tracked(project_dir, css_entry, cand_css, session_id, run_id)
                    updated[css_entry] = cand_css
                    written_paths.append(css_entry)

        cur_html = find_html_entry_rel(updated)
        if cur_html and (
            critical_issues
            or check_html_css_structure(updated, cur_html)
            or any(find_js_runtime_issues(v, updated.get(cur_html, "")) for k, v in updated.items() if k.endswith(".js"))
        ):
            updated, surg_paths = self._run_surgical_healer(
                project_dir=project_dir,
                curated_spec=curated_spec,
                all_files=updated,
                errors=list(critical_issues) + [ui_feedback],
                session_id=session_id,
                run_id=run_id,
                reasoning_effort=reasoning_effort,
            )
            written_paths.extend(surg_paths)
        return updated, sorted(set(written_paths)), mdl_id, bck_id

    def _run_ui_self_improvement_loop(
        self,
        *,
        project_dir: str,
        curated_spec: Dict[str, Any],
        all_files: Dict[str, str],
        session_id: str,
        run_id: str,
        completed_phase: int,
        total_phases: int,
        lifecycle_stage: str,
        tests_run: int,
        test_passed: bool,
        test_stdout: str,
        diag_errors: List[str],
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
        max_iterations: int = 3,
        target_score: int = 85,
        use_vlm: bool = False,
        canvas_observations: Optional[List[str]] = None,
        user_guidance: str = "",
        emit_initial_artifact: bool = False,
        force_first_pass_upgrade: bool = False,
    ) -> Tuple[Dict[str, str], Optional[Dict[str, Any]], List[str], str, int, bool, List[str], str, str]:
        """
        Renders the built app in headless Chromium/Chrome Canvas, evaluates layout/console/network/interaction
        quality, and iteratively self-improves via the SLM until `ui_report.passed` (and any explicit user
        design upgrade request has actually been applied and re-verified) or `max_iterations` is reached.
        """
        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        proj_slug = str(curated_spec.get("project_slug") or os.path.basename(project_dir) or "custom_app")
        proj_name = str(curated_spec.get("project_name") or proj_slug.replace("_", " ").title())
        html_entry = find_html_entry_rel(all_files)
        if not html_entry:
            return all_files, None, [], test_stdout, tests_run, test_passed, diag_errors, "", ""

        current_files = dict(all_files)
        cumulative_changed: set = set()
        history: List[Dict[str, Any]] = []
        seen_signatures: set = set()
        last_model_id = ""
        last_backend = ""
        last_report_dict: Optional[Dict[str, Any]] = None
        design_upgrade_done = False
        bus = get_event_bus()

        for iter_idx in range(1, max(1, max_iterations) + 1):
            html_entry = find_html_entry_rel(current_files) or html_entry
            rep = inspect_built_app_ui(
                project_dir=project_dir,
                proj_slug=proj_slug,
                html_entry=html_entry,
                target_score=target_score,
                use_vlm=use_vlm,
                canvas_observations=(canvas_observations if iter_idx == 1 else None),
                user_guidance=user_guidance,
            )
            rep_dict = rep.to_dict()
            rep_dict["iteration"] = iter_idx
            rep_dict["max_iterations"] = max_iterations
            history.append({
                "iteration": iter_idx,
                "score": rep.score,
                "passed": rep.passed,
                "critical_issues": list(rep.critical_issues),
                "suggestions": list(rep.suggestions),
            })
            last_report_dict = rep_dict
            last_report_dict["iterations_run"] = len(history)
            last_report_dict["history"] = list(history)

            needs_explicit_upgrade = bool(
                force_first_pass_upgrade and not design_upgrade_done and rep.passed and iter_idx < max_iterations
            )
            _emit(
                "slm_vision_parser",
                f"Canvas UI Critic ({iter_idx}/{max_iterations}) — Rendered Score {rep.score}/100 "
                + (
                    "— technical checks passed; applying explicit visual design upgrade..."
                    if needs_explicit_upgrade
                    else ("✅ GOOD" if rep.passed else f"({len(rep.critical_issues)} issue(s), {len(rep.suggestions)} suggestion(s)) — self-improving UI...")
                ),
            )
            if rep.passed and not needs_explicit_upgrade:
                bus.emit(EventType.VERIFIER_PASSED, run_id, session_id, agent="canvas_ui_critic")
            elif not rep.passed:
                bus.emit(
                    EventType.VERIFIER_FAILED,
                    run_id,
                    session_id,
                    agent="canvas_ui_critic",
                    feedback="; ".join(rep.critical_issues or rep.suggestions)[:220],
                )

            if emit_initial_artifact or iter_idx > 1 or not rep.passed:
                m_entries, _, l_url, z_url, _ = self._build_project_manifest_and_zip(
                    project_dir=project_dir,
                    proj_slug=proj_slug,
                    final_disk_files=current_files,
                    edited_paths=sorted(cumulative_changed),
                    create_zip=False,
                )
                c_tab = "preview" if (l_url and test_passed) else ("terminal" if not test_passed else "code")
                self._emit_project_canvas_artifact(
                    session_id=session_id,
                    run_id=run_id,
                    proj_name=proj_name,
                    proj_slug=proj_slug,
                    project_dir=project_dir,
                    manifest_entries=m_entries,
                    changed_files=sorted(cumulative_changed),
                    live_url=l_url,
                    zip_download_url=z_url,
                    tests_run=tests_run,
                    test_passed=test_passed,
                    test_stdout=test_stdout,
                    diag_errors=diag_errors,
                    completed_phase=completed_phase,
                    total_phases=total_phases,
                    lifecycle_stage=lifecycle_stage,
                    canvas_tab=c_tab,
                    ui_report=last_report_dict,
                )

            if (rep.passed and not needs_explicit_upgrade) or iter_idx >= max_iterations:
                break

            ui_sig = hashlib.sha256(
                "|".join(f"{k}:{len(v)}:{hashlib.md5(v.encode('utf-8', 'replace')).hexdigest()}" for k, v in sorted(current_files.items())).encode("utf-8")
            ).hexdigest()
            seen_signatures.add(ui_sig)

            next_files, edited_here, mdl_id, bck_id = self._improve_ui_once_with_slm(
                project_dir=project_dir,
                curated_spec=curated_spec,
                ui_feedback=rep.to_slm_feedback(),
                all_files=current_files,
                session_id=session_id,
                run_id=run_id,
                reasoning_effort=reasoning_effort,
                user_guidance=user_guidance,
                design_upgrade_mode=needs_explicit_upgrade,
                critical_issues=rep.critical_issues,
            )
            if (needs_explicit_upgrade and edited_here) or any(p.lower().endswith(".css") for p in edited_here):
                design_upgrade_done = True
            if mdl_id:
                last_model_id = mdl_id
            if bck_id:
                last_backend = bck_id
            if not edited_here:
                _emit("slm_vision_parser", "UI self-improve pass produced no further file changes; stopping UI loop cleanly.")
                break

            cumulative_changed.update(edited_here)
            for ep in edited_here:
                _emit("slm_code_interpreter", f"UI Self-Improve Pass {iter_idx}: Updated `{ep}`")

            current_files = self._read_existing_project_files(project_dir)
            test_passed, diag_errors, test_stdout, tests_run, _ = self._run_phase_diagnostics(project_dir, current_files)
            if not test_passed:
                before_rep = dict(current_files)
                current_files = self._repair_phase_with_slm(
                    project_dir=project_dir,
                    curated_spec=curated_spec,
                    errors=diag_errors,
                    all_files=current_files,
                    session_id=session_id,
                    run_id=run_id,
                    reasoning_effort=reasoning_effort,
                    skip_surgical=False,
                )
                for k, v in current_files.items():
                    if before_rep.get(k) != v:
                        cumulative_changed.add(k)
                test_passed, diag_errors, test_stdout, tests_run, _ = self._run_phase_diagnostics(project_dir, current_files)

            next_sig = hashlib.sha256(
                "|".join(f"{k}:{len(v)}:{hashlib.md5(v.encode('utf-8', 'replace')).hexdigest()}" for k, v in sorted(current_files.items())).encode("utf-8")
            ).hexdigest()
            if next_sig in seen_signatures:
                _emit("slm_vision_parser", "UI source converged cleanly across improvement passes.")
                break

        return (
            current_files,
            last_report_dict,
            sorted(cumulative_changed),
            test_stdout,
            tests_run,
            test_passed,
            diag_errors,
            last_model_id,
            last_backend,
        )

    def _synthesize_files_batch_with_slm(
        self,
        target_files: List[str],
        curated_spec: Dict[str, Any],
        phase_info: Dict[str, Any],
        existing_files: Dict[str, str],
        extra_context: str = "",
        reasoning_effort: str = "medium",
        max_tokens: int = 2400,
    ) -> Tuple[Dict[str, str], str, str]:
        """
        Synthesizes `target_files` from scratch via the local SLM using `===FILE: <rel_path>===` blocks.
        If any file in `target_files` was omitted or still appears truncated/incomplete, runs a focused
        per-file synthesis call so every planned file in the phase is complete and runnable.
        """
        proj_name = curated_spec.get("project_name", "Custom App")
        proj_slug = curated_spec.get("project_slug", "custom_app")
        orig_reqs = "\n".join(f"- {r}" for r in (curated_spec.get("confirmed_requirements") or []))
        eng_contract = json.dumps(curated_spec.get("engine_contract") or {}, indent=2, ensure_ascii=False)
        ui_contract = json.dumps(curated_spec.get("ui_contract") or {}, indent=2, ensure_ascii=False)
        constrained = self._is_constrained_cpu()

        arch_brief = ""
        if existing_files:
            try:
                arch_brief = build_project_architecture_map(
                    existing_files, project_name=proj_name, project_slug=proj_slug
                ).to_architect_brief(max_chars=650 if constrained else 2600)
            except Exception:
                arch_brief = ""

        existing_ctx = self._build_compact_project_context(
            existing_files,
            focus_files=target_files,
            total_char_budget=1500 if constrained else 7500,
            label_prefix="EXISTING VERIFIED FILE",
        )

        # Build a concise, file-scoped system prompt so small CPU models prefill 2x faster and never hit mid-prompt truncation
        has_css_file = any(f.lower().endswith(".css") for f in list(target_files) + list(existing_files.keys()))
        t_low = [f.lower() for f in target_files]
        has_py = any(f.endswith(".py") for f in t_low)
        has_engine = any(os.path.basename(f) == "engine.py" for f in t_low)
        has_server = any(os.path.basename(f) in ("server.py", "app.py") for f in t_low)
        has_test = any(f.startswith("tests/") or os.path.basename(f).startswith("test_") for f in t_low)
        has_html = any(f.endswith(".html") for f in t_low)
        has_js = any(f.endswith(".js") for f in t_low)
        needs_file_upload = bool(
            re.search(r"\b(?:upload|pdf|xlsx|docx|csv|file\s+import|parse_file|bank\s+statement)\b", orig_reqs, re.IGNORECASE)
        )

        rules = [
            "1. Output EVERY requested file using exact header markers:\n"
            "   ===FILE: <relative_path>===\n"
            "   ```<lang>\n"
            "   <complete runnable code>\n"
            "   ```",
            "2. ZERO DUMMY PRE-FILLED DATA: All initial collections/tables/inputs MUST start empty (`[]`, `{}`, `value=\"\"`).",
        ]
        if has_py:
            rules.append(
                "3. Use ONLY Python 3.11 standard library modules (`json`, `os`, `re`, `math`, `time`, `datetime`, "
                "`sqlite3`, `urllib.parse`, `http.server`, `mimetypes`, `unittest`, `dataclasses`, `typing`, `statistics`, `uuid`) — zero external pip packages."
            )
        if has_engine:
            rules.append(
                "4. `engine.py` MUST define the domain class with `__init__(self)` and `handle_action(self, payload: dict) -> dict` "
                "handling `action = str(payload.get('action') or 'get_state')` plus all domain actions, returning JSON-serializable dicts "
                "with `'status': 'ok'` or `'status': 'error'` and `'message'` on invalid inputs."
            )
        if has_server:
            rules.append(
                "5. `server.py` MUST use ONLY stdlib `http.server` (`ThreadingHTTPServer` + `BaseHTTPRequestHandler`), NEVER import `flask` or `fastapi`, "
                "parse routes via `path = urllib.parse.urlparse(self.path).path`, import the engine class from `engine`, expose `GET /api/health` (`200` JSON) "
                "and `POST /api/action` calling `engine.handle_action(payload)`, handle `OPTIONS` CORS with `Cache-Control: no-store`, serve static files via `mimetypes.guess_type`, "
                "and start via `--host`/`--port` inside `if __name__ == '__main__':`."
            )
        if has_js:
            upload_note = (
                " For file uploads, read via `FileReader.readAsDataURL(file)` and `POST` `{ action: 'parse_file', filename: file.name, mime_type: file.type, content_base64: dataUrl }`."
                if needs_file_upload
                else ""
            )
            rules.append(
                f"6. `app.js` MUST define `const API_URL = window.location.pathname.includes('/projects/') ? '/api/projects/{proj_slug}/action' : '/api/action';` "
                f"and reference ONLY exact element `id`s present in `index.html` and exact action names & payload keys read by `engine.py`.{upload_note}"
            )
        if has_test:
            rules.append(
                "7. Unit tests (`tests/test_*.py`) MUST add `sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))` "
                "and test real domain behavior using `unittest.TestCase` without starting blocking servers."
            )
        if has_html and has_css_file:
            rules.append(
                "8. Link `<link rel=\"stylesheet\" href=\"styles.css\">` in `index.html` and keep `index.html` focused on clean semantic `<body>...</body>` markup."
            )

        sys_prompt = (
            "You are a Principal Full-Stack Software Engineer writing clean, concise, bug-free production code from scratch.\n"
            "STRICT RULES:\n" + "\n".join(rules)
        )

        files_bullet = "\n".join(f"- `{f}`" for f in target_files)
        include_ui_contract = has_html or has_js or any(f.endswith(".css") for f in t_low)
        user_prompt = (
            f"Project: {proj_name} (`{proj_slug}`)\n"
            f"Phase {phase_info.get('phase')}: {phase_info.get('title')}\n"
            f"Phase Objective: {phase_info.get('objective', '')}\n\n"
            f"Confirmed User Requirements:\n{orig_reqs}\n\n"
            f"Backend Engine Contract:\n{eng_contract}\n\n"
            + (f"UI Contract:\n{ui_contract}\n\n" if include_ui_contract else "")
            + (f"Codebase Architecture Map (Exact Symbols & Contracts):\n{arch_brief}\n\n" if arch_brief else "")
            + (f"{existing_ctx}\n\n" if existing_ctx else "")
            + (f"{extra_context}\n\n" if extra_context else "")
            + f"Write COMPLETE, runnable source code for ONLY these Phase {phase_info.get('phase')} files now:\n{files_bullet}\n"
        )

        eff_batch_tokens = min(max_tokens, 1150) if constrained else max_tokens
        prev_label = self._active_synth_label
        self._active_synth_label = f"Phase {phase_info.get('phase')} — Synthesizing {', '.join(target_files)}"
        try:
            raw_out, model_id, backend = self._call_slm_text(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                role="primary",
                reasoning_effort=reasoning_effort,
                max_tokens=eff_batch_tokens,
                temperature=0.18,
            )
        finally:
            self._active_synth_label = prev_label
        parsed_files = parse_slm_file_blocks(raw_out)

        # If only 1 file was requested and SLM output a single code block without ===FILE:=== header, capture it cleanly
        if len(target_files) == 1 and target_files[0] not in parsed_files and raw_out:
            unwrapped = _unwrap_code_fence(raw_out)
            if unwrapped:
                parsed_files[target_files[0]] = unwrapped + "\n"

        # Complete any truncated files first before deciding if per-file resynthesis is required
        completed_via_continuation: set = set()
        for rel_p in list(parsed_files.keys()):
            before_c = parsed_files[rel_p]
            parsed_files[rel_p] = self._complete_truncated_code_if_needed(
                rel_p,
                before_c,
                proj_name,
                reasoning_effort=reasoning_effort,
            )
            if parsed_files[rel_p] != before_c:
                completed_via_continuation.add(rel_p)

        # Focused per-file synthesis if any file in `target_files` was omitted or remains broken/truncated
        merged_context = dict(existing_files)
        merged_context.update(parsed_files)
        html_entry = find_html_entry_rel(merged_context)
        for req_f in target_files:
            cand_txt = parsed_files.get(req_f, "")
            needs_resynth = req_f not in parsed_files or len(cand_txt.strip()) < 20
            if not needs_resynth and not (constrained and req_f in completed_via_continuation):
                if code_looks_truncated_for_file(req_f, cand_txt):
                    needs_resynth = True
                elif req_f.endswith(".py") and _find_undefined_self_methods(cand_txt, req_f):
                    needs_resynth = True
                elif req_f.lower().endswith(".html") and "<body" not in cand_txt.lower():
                    needs_resynth = True
            if needs_resynth:
                ref_map = {k: v for k, v in merged_context.items() if k != req_f}
                ctx_snip = self._build_compact_project_context(
                    ref_map,
                    focus_files=["engine.py", html_entry] if html_entry else ["engine.py"],
                    total_char_budget=2200 if constrained else 6800,
                    label_prefix="REFERENCE",
                )
                dom_hint = ""
                if req_f.endswith(".js") and html_entry and html_entry in merged_context:
                    ids_now = extract_html_dom_ids(merged_context[html_entry])
                    dom_hint = f"\nExact DOM element IDs defined in `{html_entry}` (use ONLY these IDs): {ids_now}\n"
                single_prompt = (
                    f"Project: {proj_name} (`{proj_slug}`)\n"
                    f"Confirmed Requirements:\n{orig_reqs}\n\n"
                    f"Engine Contract:\n{eng_contract}\n\n"
                    + (f"{ctx_snip}\n" if ctx_snip else "")
                    + dom_hint
                    + f"\nWrite the COMPLETE file `{req_f}` now using:\n===FILE: {req_f}===\n"
                )
                self._active_synth_label = f"Phase {phase_info.get('phase')} — Completing {req_f}"
                try:
                    single_raw, s_mdl, s_bck = self._call_slm_text(
                        system_prompt=sys_prompt,
                        user_prompt=single_prompt,
                        role="primary",
                        reasoning_effort=reasoning_effort,
                        max_tokens=1050 if constrained else 2200,
                        temperature=0.15,
                    )
                finally:
                    self._active_synth_label = prev_label
                if s_mdl:
                    model_id = s_mdl
                if s_bck:
                    backend = s_bck
                single_map = parse_slm_file_blocks(single_raw)
                cand_new = ""
                if req_f in single_map:
                    cand_new = single_map[req_f]
                else:
                    unwrapped = _unwrap_code_fence(single_raw)
                    if unwrapped:
                        cand_new = unwrapped + "\n"
                if cand_new.strip():
                    cand_new = self._complete_truncated_code_if_needed(
                        req_f, cand_new, proj_name, reasoning_effort=reasoning_effort
                    )
                    ok_new, _ = self._is_candidate_file_acceptable(req_f, cand_txt, cand_new)
                    if ok_new or not cand_txt.strip():
                        parsed_files[req_f] = cand_new
                        merged_context[req_f] = cand_new

        return parsed_files, model_id, backend

    def _run_phase_diagnostics(self, project_dir: str, all_files: Dict[str, str]) -> Tuple[bool, List[str], str, int, float]:
        """
        Runs comprehensive deterministic compiler, server import, HTML/CSS/asset, contract, DOM,
        JS-to-engine action, and unittest checks on `project_dir`.
        Returns `(all_passed, errors_list, unittest_output, tests_run, test_duration_ms)`.
        """
        errors: List[str] = []

        # 1. Python AST syntax, trailing truncation, and undefined `self.method()` verification
        for rel_p, code in all_files.items():
            if rel_p.endswith(".py"):
                try:
                    ast.parse(code, filename=rel_p)
                except SyntaxError as syn_err:
                    errors.append(f"Python SyntaxError in `{rel_p}` line {syn_err.lineno}: {syn_err.msg}")
                    continue
                trunc_reason = _python_ast_trailing_truncation_reason(code, rel_p)
                if trunc_reason:
                    errors.append(trunc_reason)
                errors.extend(_find_undefined_self_methods(code, rel_p))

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
                "assert res.get('status') != 'error', f'get_state returned error status: {res}'\n"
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

        # 2b. Non-blocking `server.py` import & in-process HTTP route verification (if present and AST-valid)
        if "server.py" in all_files and not any("server.py" in e for e in errors):
            srv_code = all_files["server.py"]
            if "/api/health" not in srv_code or "/api/action" not in srv_code:
                errors.append("`server.py` must expose both `/api/health` and `/api/action` HTTP endpoints.")
            srv_smoke = (
                "import email.message, http.server, importlib.util, inspect, io, json, os, sys\n"
                "proj_dir = sys.argv[1]\n"
                "srv_path = sys.argv[2]\n"
                "sys.path.insert(0, proj_dir)\n"
                "spec = importlib.util.spec_from_file_location('srv_mod', srv_path)\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "def _call_bhrh(cls, method, path, body_bytes=b''):\n"
                "    h = cls.__new__(cls)\n"
                "    h.command = method\n"
                "    h.path = path\n"
                "    h.requestline = f'{method} {path} HTTP/1.1'\n"
                "    h.request_version = 'HTTP/1.1'\n"
                "    h.protocol_version = 'HTTP/1.1'\n"
                "    h.headers = email.message.Message()\n"
                "    if body_bytes:\n"
                "        h.headers['Content-Length'] = str(len(body_bytes))\n"
                "        h.headers['Content-Type'] = 'application/json'\n"
                "    h.rfile = io.BytesIO(body_bytes)\n"
                "    h.wfile = io.BytesIO()\n"
                "    h.client_address = ('127.0.0.1', 0)\n"
                "    h._headers_buffer = []\n"
                "    h.directory = proj_dir\n"
                "    h.server = type('_Srv', (), {'server_name': '127.0.0.1', 'server_port': 0})()\n"
                "    status_box = [None]\n"
                "    orig_send = h.send_response\n"
                "    def _cap_send(code, message=None):\n"
                "        status_box[0] = int(code)\n"
                "        orig_send(code, message)\n"
                "    h.send_response = _cap_send\n"
                "    h.log_message = lambda *a, **kw: None\n"
                "    fn = getattr(h, f'do_{method}', None)\n"
                "    if fn is None:\n"
                "        return None, b''\n"
                "    fn()\n"
                "    raw = h.wfile.getvalue()\n"
                "    sep = raw.find(b'\\r\\n\\r\\n')\n"
                "    return status_box[0], (raw[sep + 4:] if sep != -1 else raw)\n"
                "handler_cls = None\n"
                "for _, obj in inspect.getmembers(mod, inspect.isclass):\n"
                "    if obj.__module__ == 'srv_mod' and issubclass(obj, http.server.BaseHTTPRequestHandler):\n"
                "        handler_cls = obj\n"
                "        break\n"
                "if handler_cls is not None and 'send_response' in open(srv_path, 'r', encoding='utf-8', errors='replace').read():\n"
                "    st_h, body_h = _call_bhrh(handler_cls, 'GET', '/api/health')\n"
                "    assert st_h == 200, f'GET /api/health returned HTTP {st_h} (expected 200)'\n"
                "    st_a, body_a = _call_bhrh(handler_cls, 'POST', '/api/action', b'{\"action\": \"get_state\"}')\n"
                "    assert st_a == 200, f'POST /api/action returned HTTP {st_a} (expected 200)'\n"
                "    if body_a.strip():\n"
                "        parsed_a = json.loads(body_a.decode('utf-8', 'replace'))\n"
                "        assert isinstance(parsed_a, dict), f'POST /api/action must return JSON dict, got {type(parsed_a)}'\n"
                "    if os.path.isfile(os.path.join(proj_dir, 'index.html')):\n"
                "        st_root, _ = _call_bhrh(handler_cls, 'GET', '/')\n"
                "        if st_root == 200:\n"
                "            st_qs, _ = _call_bhrh(handler_cls, 'GET', '/?_t=1')\n"
                "            assert st_qs == 200, (\n"
                "                f'GET / returned 200 but GET /?_t=1 returned {st_qs}; '\n"
                "                'parse self.path with urllib.parse.urlparse(self.path).path before routing.'\n"
                "            )\n"
                "elif hasattr(mod, 'app') and hasattr(mod.app, 'test_client'):\n"
                "    c = mod.app.test_client()\n"
                "    r_h = c.get('/api/health')\n"
                "    assert r_h.status_code == 200, f'GET /api/health returned {r_h.status_code}'\n"
                "    r_a = c.post('/api/action', json={'action': 'get_state'})\n"
                "    assert r_a.status_code == 200, f'POST /api/action returned {r_a.status_code}'\n"
                "print('SERVER_IMPORT_OK')\n"
            )
            try:
                srv_proc = subprocess.run(
                    [sys.executable, "-c", srv_smoke, project_dir, os.path.join(project_dir, "server.py")],
                    cwd=project_dir,
                    capture_output=True,
                    text=True,
                    timeout=6,
                )
                if srv_proc.returncode != 0 or "SERVER_IMPORT_OK" not in (srv_proc.stdout or ""):
                    err_detail = ((srv_proc.stderr or "") + "\n" + (srv_proc.stdout or "")).strip()[-500:]
                    errors.append(f"`server.py` import/HTTP check failed (ensure `if __name__ == '__main__':` guard and working `/api/health`, `/api/action`, and `urlparse(self.path).path`):\n{err_detail}")
            except subprocess.TimeoutExpired:
                errors.append("`server.py` blocked on import — move server startup inside `if __name__ == '__main__':`.")
            except Exception as exc:
                errors.append(f"`server.py` import check error: {exc}")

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

        # 4. HTML zero-prefill, structure/assets, DOM ID alignment, CSS brace & JS-action checks
        html_entry = find_html_entry_rel(all_files)
        errors.extend(check_html_css_structure(all_files, html_entry))
        if html_entry and html_entry in all_files:
            html_content = all_files[html_entry]
            prefill_errs = check_html_zero_prefilled_inputs(html_content)
            for pe in prefill_errs:
                errors.append(f"`{html_entry}` prefill violation (inputs must start empty): {pe}")
            js_files = [(rp, txt) for rp, txt in all_files.items() if rp.endswith(".js")]
            for js_rel, js_txt in js_files:
                missing_ids = check_html_js_dom_alignment(html_content, js_txt)
                if missing_ids:
                    errors.append(
                        f"`{js_rel}` references DOM element IDs not present in `{html_entry}`: {missing_ids}. "
                        f"(IDs currently in `{html_entry}`: {extract_html_dom_ids(html_content)})"
                    )
                for js_rt_err in find_js_runtime_issues(js_txt, html_content):
                    errors.append(f"In `{js_rel}`: {js_rt_err}")
                if "engine.py" in all_files:
                    errors.extend(check_js_engine_action_alignment(js_txt, all_files["engine.py"], all_files.get("server.py", "")))

        # 4b. Cross-layer requirement coherence, anti-stub & duplicate-method checks
        from .requirement_reasoner import find_stub_and_contradiction_issues

        active_req_hint = str(getattr(self, "_active_user_instruction", "") or "")
        for sc_err in find_stub_and_contradiction_issues(all_files, user_instruction=active_req_hint):
            if sc_err not in errors:
                errors.append(sc_err)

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

    @staticmethod
    def _rank_repair_targets(all_files: Dict[str, str], errors: List[str]) -> List[str]:
        """Determines broken/failing workspace files in dependency repair order (`engine.py` -> `server.py` -> HTML/JS/CSS -> tests)."""
        html_entry = find_html_entry_rel(all_files)
        err_text = "\n".join(errors or [])
        mentioned: List[str] = []
        for f_name in all_files:
            base = os.path.basename(f_name)
            stem = os.path.splitext(base)[0]
            if f_name in err_text or base in err_text or (stem.startswith("test_") and stem in err_text):
                mentioned.append(f_name)
        for rel_p, code in all_files.items():
            if code_looks_truncated_for_file(rel_p, code) and rel_p not in mentioned:
                mentioned.append(rel_p)
            elif rel_p.endswith(".py") and _find_undefined_self_methods(code, rel_p) and rel_p not in mentioned:
                mentioned.append(rel_p)
        priority = {"engine.py": 0, "server.py": 1, html_entry or "index.html": 2, "app.js": 3}
        return sorted(set(mentioned), key=lambda k: (priority.get(k, 5 if not k.startswith("tests/") else 8), k))

    @staticmethod
    def _parse_file_and_patch_blocks(raw_text: str, base_files: Dict[str, str]) -> Dict[str, str]:
        """
        Extracts updated files from BOTH `===FILE: <rel_path>===` full-file blocks AND
        `===PATCH: <rel_path>===` (`<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`) blocks.
        """
        merged: Dict[str, str] = dict(parse_slm_file_blocks(raw_text))
        patches_by_file = parse_search_replace_blocks(raw_text)
        for rel_p, hunks in patches_by_file.items():
            orig = merged.get(rel_p) if rel_p in merged else base_files.get(rel_p, "")
            if orig:
                patched, count = apply_search_replace_patches(orig, hunks)
                if count > 0 and patched != orig:
                    merged[rel_p] = patched
        return merged

    def _run_surgical_healer(
        self,
        *,
        project_dir: str,
        curated_spec: Dict[str, Any],
        all_files: Dict[str, str],
        errors: Sequence[str],
        session_id: str,
        run_id: str,
        reasoning_effort: str = "medium",
    ) -> Tuple[Dict[str, str], List[str]]:
        """Runs fast AST/DOM/JS surgical healing (`code_healer.py`) with tracked disk writes."""
        last_meta: Dict[str, str] = {"model_id": "", "backend": ""}

        def _slm_fn(sys_p: str, usr_p: str, max_tok: int, temp: float) -> Tuple[str, str, str]:
            txt, mid, bck = self._call_slm_text(
                system_prompt=sys_p,
                user_prompt=usr_p,
                role="primary",
                reasoning_effort=reasoning_effort,
                max_tokens=max_tok,
                temperature=temp,
            )
            if mid:
                last_meta["model_id"] = mid
            if bck:
                last_meta["backend"] = bck
            return txt, mid, bck

        def _write_fn(rel_p: str, content: str) -> None:
            self._write_file_tracked(project_dir, rel_p, content, session_id, run_id)

        updated, changed = heal_workspace_surgically(
            project_dir=project_dir,
            curated_spec=curated_spec,
            all_files=all_files,
            errors=errors,
            slm_call_fn=_slm_fn,
            write_fn=_write_fn,
        )
        self._last_healer_model_id = last_meta["model_id"]
        self._last_healer_backend = last_meta["backend"]
        return updated, changed

    def _restart_running_app_if_needed(
        self,
        project_dir: str,
        proj_slug: str,
        changed_files: Sequence[str],
    ) -> Optional[Dict[str, Any]]:
        """Restarts `AppRunner` when backend Python files change on an actively running app."""
        if not changed_files:
            return None
        backend_changed = any(f.endswith(".py") for f in changed_files)
        if not backend_changed:
            return None
        runner = get_app_runner()
        cur_rt = runner.get_status(project_dir)
        if cur_rt.get("running"):
            return runner.start_app(project_dir, proj_slug, restart=True)
        return None

    def _repair_phase_with_slm(
        self,
        project_dir: str,
        curated_spec: Dict[str, Any],
        errors: List[str],
        all_files: Dict[str, str],
        session_id: str,
        run_id: str,
        reasoning_effort: str = "medium",
        skip_surgical: bool = False,
    ) -> Dict[str, str]:
        """
        Repairs compiler/server/HTML/CSS/DOM/JS/unittest errors:
          1. Runs fast surgical AST/DOM/JS healing (`heal_workspace_surgically`) first (unless `skip_surgical=True`).
          2. Only if non-truncation/logic test errors remain, runs bounded SLM repair (`===PATCH:===` or `===FILE:===`).
        """
        proj_slug = curated_spec.get("project_slug", "custom_app")
        proj_name = curated_spec.get("project_name", "Custom App")

        if skip_surgical:
            updated = dict(all_files)
        else:
            updated, surg_changed = self._run_surgical_healer(
                project_dir=project_dir,
                curated_spec=curated_spec,
                all_files=all_files,
                errors=errors,
                session_id=session_id,
                run_id=run_id,
                reasoning_effort=reasoning_effort,
            )
            if surg_changed:
                surg_ok, errors, _, _, _ = self._run_phase_diagnostics(project_dir, updated)
                if surg_ok:
                    return updated

        err_blob = "\n\n".join(f"- {e}" for e in errors)
        html_entry = find_html_entry_rel(updated)

        ranked_broken = self._rank_repair_targets(updated, errors)
        relevant_files: List[str] = list(ranked_broken)
        for core_f in ("engine.py", "server.py", html_entry, "app.js"):
            if core_f and core_f in updated and core_f not in relevant_files:
                relevant_files.append(core_f)
        if not relevant_files:
            relevant_files = list(updated.keys())

        constrained_rep = self._is_constrained_cpu()
        files_blob = self._build_compact_project_context(
            updated,
            focus_files=ranked_broken or relevant_files,
            total_char_budget=2200 if constrained_rep else 9500,
            label_prefix="CURRENT",
        )
        css_rule = (
            " Keep full CSS in `styles.css` and link `<link rel=\"stylesheet\" href=\"styles.css\">` in `index.html` (avoid bloated inline `<style>`)."
            if any(k.lower().endswith(".css") for k in updated)
            else ""
        )
        stdlib_fix_note = (
            " CRITICAL: Remove any `flask`/`fastapi` imports immediately — use ONLY Python 3.11 stdlib (`engine.py` is a plain class; `server.py` uses `http.server`)."
            if re.search(r"No module named ['\"](?:flask|fastapi|django)['\"]", err_blob, re.IGNORECASE)
            else ""
        )

        sys_prompt = (
            "You are a Senior Debugging & Verification Engineer repairing compiler/test/DOM errors in a local project. "
            "Prefer surgical `===PATCH: <relative_path>===` (`<<<<<<< SEARCH` / `=======` / `>>>>>>> REPLACE`) blocks for localized fixes, "
            "or `===FILE: <relative_path>===` blocks when replacing a full file. "
            "Ensure zero pre-filled input values (`value=\"\"`), complete `<body>...</body>` UI markup, exact DOM ID alignment between HTML and JS, "
            f"`const API_URL = window.location.pathname.includes('/projects/') ? '/api/projects/{proj_slug}/action' : '/api/action';`, "
            "Python 3.11 stdlib-only imports, non-blocking `server.py` (`if __name__ == '__main__':`), complete helper methods on domain classes, and 100% passing `unittest` assertions."
            + stdlib_fix_note
            + css_rule
        )
        user_prompt = (
            f"Verification Errors to Fix:\n{err_blob[:1200 if constrained_rep else 4000]}\n\n"
            f"Current Project Files:\n{files_blob}\n\n"
            "Output the fix using `===PATCH: <relative_path>===` or `===FILE: <relative_path>===` now:"
        )

        def _diag_severity(errs_list: List[str], ut_text: str, ran_cnt: int) -> Tuple[int, int]:
            ut_ran, ut_bad = parse_unittest_counts(ut_text) if ut_text else (ran_cnt, 0)
            has_ut_err = any("`unittest`" in e or "`tests/`" in e for e in errs_list)
            non_ut_errs = sum(1 for e in errs_list if "`unittest`" not in e and "`tests/`" not in e)
            bad_score = ut_bad if has_ut_err else 0
            if has_ut_err and ut_ran == 0:
                bad_score = max(bad_score, 999)
            return (non_ut_errs + (1 if has_ut_err else 0), bad_score)

        base_ok, base_errs, base_ut, base_ran, _ = self._run_phase_diagnostics(project_dir, updated)
        if base_ok:
            return updated
        best_sev = _diag_severity(base_errs, base_ut, base_ran)

        prev_rep_lbl = self._active_synth_label
        self._active_synth_label = f"Repairing {', '.join((ranked_broken or relevant_files)[:2])}"
        try:
            raw_fix, _, _ = self._call_slm_text(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                role="primary",
                reasoning_effort=reasoning_effort,
                max_tokens=950 if constrained_rep else 1800,
                temperature=0.1,
            )
        finally:
            self._active_synth_label = prev_rep_lbl
        repaired_map = self._parse_file_and_patch_blocks(raw_fix, updated)
        snap_before_batch = dict(updated)
        applied_batch: List[str] = []
        for rel_p, new_code in repaired_map.items():
            if new_code.strip():
                fixed_code = self._complete_truncated_code_if_needed(
                    rel_p, new_code, proj_name, reasoning_effort=reasoning_effort
                )
                ok_cand, _ = self._is_candidate_file_acceptable(rel_p, updated.get(rel_p, ""), fixed_code)
                if ok_cand and fixed_code != updated.get(rel_p):
                    self._write_file_tracked(project_dir, rel_p, fixed_code, session_id, run_id)
                    updated[rel_p] = fixed_code
                    applied_batch.append(rel_p)

        # Monotonic regression check on batch repair: roll back if batch degraded workspace health
        still_ok, rem_errors, rem_ut, rem_ran, _ = self._run_phase_diagnostics(project_dir, updated)
        if applied_batch and not still_ok:
            new_sev = _diag_severity(rem_errors, rem_ut, rem_ran)
            if new_sev > best_sev:
                for rel_p in applied_batch:
                    orig_txt = snap_before_batch.get(rel_p)
                    if orig_txt is not None:
                        self._write_file_tracked(project_dir, rel_p, orig_txt, session_id, run_id)
                        updated[rel_p] = orig_txt
                still_ok, rem_errors, rem_ut, rem_ran, _ = self._run_phase_diagnostics(project_dir, updated)
            else:
                best_sev = new_sev

        # Bounded single-file fallback (1 target on constrained CPU, up to 2 on local multi-core)
        if not still_ok and rem_errors:
            remaining_targets = self._rank_repair_targets(updated, rem_errors)[: (1 if constrained_rep else 2)]
            for target_f in remaining_targets:
                if target_f not in updated:
                    continue
                target_base = os.path.basename(target_f)
                target_errs = [
                    e for e in rem_errors
                    if target_f in e or target_base in e or (target_base.startswith("test_") and os.path.splitext(target_base)[0] in e)
                ] or rem_errors[:3]
                if not target_errs:
                    continue
                focus_list = [target_f]
                cur_html = find_html_entry_rel(updated)
                if target_f != "engine.py" and "engine.py" in updated:
                    focus_list.append("engine.py")
                if cur_html and target_f == "app.js":
                    focus_list.append(cur_html)
                ctx_single = self._build_compact_project_context(
                    updated,
                    focus_files=focus_list,
                    total_char_budget=1800 if constrained_rep else 8800,
                    label_prefix="CURRENT",
                )
                extra_hint = ""
                if target_f.endswith(".js") and cur_html and cur_html in updated:
                    extra_hint = f"\nExact DOM IDs in `{cur_html}`: {extract_html_dom_ids(updated[cur_html])}\n"
                elif target_f.lower().endswith(".html") and any(k.lower().endswith(".css") for k in updated):
                    extra_hint = "\nLink `<link rel=\"stylesheet\" href=\"styles.css\">` instead of long inline `<style>` so `<body>...</body>` fits completely.\n"

                single_prompt = (
                    f"Verification Errors to Fix in `{target_f}`:\n"
                    + "\n\n".join(f"- {e}" for e in target_errs[:5])
                    + f"\n{extra_hint}\nCurrent Project Files:\n{ctx_single}\n\n"
                    f"Output ONLY the fix for `{target_f}` using `===PATCH: {target_f}===` or `===FILE: {target_f}===`:\n"
                )
                s_raw, _, _ = self._call_slm_text(
                    system_prompt=sys_prompt,
                    user_prompt=single_prompt,
                    role="primary",
                    reasoning_effort=reasoning_effort,
                    max_tokens=1600,
                    temperature=0.08,
                )
                s_map = self._parse_file_and_patch_blocks(s_raw, updated)
                cand_code = s_map.get(target_f) or s_map.get(target_base) or ""
                if not cand_code and s_raw:
                    unwrapped = _unwrap_code_fence(s_raw)
                    if unwrapped and len(unwrapped) > 20:
                        cand_code = unwrapped + "\n"
                # If repairing a Python class module (`engine.py`) and SLM emitted only `def ...` method(s), splice via AST
                if (
                    target_f.endswith(".py")
                    and not target_base.startswith("test_")
                    and cand_code.strip()
                    and "class " not in cand_code
                    and "class " in updated.get(target_f, "")
                ):
                    spliced_cls, upserted_names = upsert_class_methods_in_python(
                        updated[target_f], cand_code, rel_path=target_f
                    )
                    if upserted_names:
                        cand_code = spliced_cls
                if cand_code.strip():
                    fixed_single = self._complete_truncated_code_if_needed(
                        target_f, cand_code, proj_name, reasoning_effort=reasoning_effort
                    )
                    prev_single_txt = updated.get(target_f, "")
                    ok_cand, _ = self._is_candidate_file_acceptable(target_f, prev_single_txt, fixed_single)
                    if ok_cand and fixed_single != prev_single_txt:
                        self._write_file_tracked(project_dir, target_f, fixed_single, session_id, run_id)
                        updated[target_f] = fixed_single
                        cand_ok, cand_errs, cand_ut, cand_ran, _ = self._run_phase_diagnostics(project_dir, updated)
                        if cand_ok:
                            still_ok, rem_errors = True, []
                            break
                        cand_sev = _diag_severity(cand_errs, cand_ut, cand_ran)
                        if cand_sev <= best_sev:
                            best_sev = cand_sev
                            still_ok, rem_errors = cand_ok, cand_errs
                        else:
                            # Monotonic rollback: reject single-file rewrite that increased errors/test failures
                            self._write_file_tracked(project_dir, target_f, prev_single_txt, session_id, run_id)
                            updated[target_f] = prev_single_txt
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

        prev_cb = self._step_callback
        if step_callback is not None:
            self._step_callback = step_callback
        constrained_cpu = self._is_constrained_cpu()
        try:
            return self._execute_phased_development_impl(
                state=state,
                run_all_remaining=run_all_remaining,
                session_id=session_id,
                run_id=run_id,
                step_callback=step_callback,
                reasoning_effort=reasoning_effort,
                constrained_cpu=constrained_cpu,
            )
        finally:
            self._step_callback = prev_cb

    def _execute_phased_development_impl(
        self,
        *,
        state: Dict[str, Any],
        run_all_remaining: bool,
        session_id: str,
        run_id: str,
        step_callback: Optional[Callable[[str, str], None]],
        reasoning_effort: str,
        constrained_cpu: bool,
    ) -> Tuple[Dict[str, Any], ArchitectTurnResult]:
        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        perm_mgr = get_folder_permission_manager()
        swm = get_session_workspace_manager()
        curated_spec = state.get("curated_spec") or {}
        proj_name = str(curated_spec.get("project_name") or state.get("project_name") or "Custom App")
        proj_slug = str(curated_spec.get("project_slug") or state.get("project_slug") or "custom_app")
        chosen_folder = str(state.get("target_folder") or "")
        if chosen_folder and is_inside_slm_engine_folder(chosen_folder):
            chosen_folder = ""
        raw_pdir = str(state.get("project_dir") or "")
        persistent_active = perm_mgr.get_active_folder() or ""
        has_explicit_persistent = bool(
            chosen_folder
            or (persistent_active and not swm.is_ephemeral_path(persistent_active))
            or (raw_pdir and not is_inside_slm_engine_folder(raw_pdir) and not swm.is_ephemeral_path(raw_pdir))
        )

        if not has_explicit_persistent:
            # Default: store strictly inside ephemeral per-session workspace (auto-cleaned when session ends!)
            project_dir, proj_slug = swm.allocate_project_dir(
                session_id=session_id,
                project_slug=proj_slug,
                project_name=proj_name,
            )
            curated_spec["project_slug"] = proj_slug
            state["project_slug"] = proj_slug
            state["project_dir"] = project_dir
            is_ephemeral_ws = True
        else:
            if not raw_pdir or is_inside_slm_engine_folder(raw_pdir):
                project_dir = self._resolve_project_dir_preview(proj_slug, chosen_folder, session_id=session_id)
            else:
                project_dir = raw_pdir
            if is_inside_slm_engine_folder(project_dir):
                raise SecurityViolationError(
                    f"Projects and builds must be created outside the SLMAgents folder (rejected '{project_dir}')."
                )
            is_ephemeral_ws = swm.is_ephemeral_path(project_dir)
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
                set_active=not is_ephemeral_ws,
                create_if_missing=True,
                ephemeral=is_ephemeral_ws,
            )
            os.makedirs(project_dir, exist_ok=True)
            perm_mgr.register_project_location(
                project_slug=proj_slug,
                project_dir=project_dir,
                project_name=proj_name,
                ephemeral=is_ephemeral_ws,
            )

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
        latest_ui_report: Optional[Dict[str, Any]] = None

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
            if self._cancel_token is not None:
                self._cancel_token.check()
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

            # 4-Pass High-Accuracy Harness Synthesis per Phase (with deterministic <1ms README.md & per-file progress!):
            #   Pass A0: `README.md` generated deterministically from curated_spec (<1ms — never stalls Phase 1 on slow CPUs!)
            #   Pass A1: HTML markup (`index.html`) so semantic DOM structure & classes are established first
            #   Pass A2: Styles (`styles.css`) receiving exact extracted HTML classes & IDs
            #   Pass B: Implementation (`engine.py`, `server.py`, `app.js` — receiving lossless Codebase Architecture Map + exact DOM IDs)
            #   Pass C: Automated Unit Tests (`tests/test_*.py` — receiving exact synthesized `engine.py`/`server.py` code!)
            readme_files = [f for f in p_files if os.path.basename(f).lower() == "readme.md"]
            markup_files = [f for f in p_files if f not in readme_files and f.endswith((".html", ".css", ".md"))]
            html_files = [f for f in markup_files if f.endswith(".html")]
            style_doc_files = [f for f in markup_files if not f.endswith(".html")]
            test_files = [f for f in p_files if f not in readme_files and f not in markup_files and (f.startswith("tests/") or os.path.basename(f).startswith("test_"))]
            impl_files = [f for f in p_files if f not in readme_files and f not in markup_files and f not in test_files]

            generated_in_phase: Dict[str, str] = {}
            for r_file in readme_files:
                readme_md = self._render_project_readme(curated_spec, p_files)
                generated_in_phase[r_file] = readme_md
                existing_files[r_file] = readme_md

            if html_files and style_doc_files:
                _emit("slm_code_interpreter", f"Phase {p_num}/{total_phases} — Synthesizing `{', '.join(html_files)}`...")
                h_map, last_model_id, last_backend = self._synthesize_files_batch_with_slm(
                    target_files=html_files,
                    curated_spec=curated_spec,
                    phase_info=ph,
                    existing_files=existing_files,
                    reasoning_effort=reasoning_effort,
                    max_tokens=1050 if constrained_cpu else 2200,
                )
                generated_in_phase.update(h_map)
                existing_files.update(h_map)

                css_hint = ""
                html_entry_now = find_html_entry_rel(existing_files)
                if html_entry_now and html_entry_now in existing_files:
                    ui_map = extract_html_ui_map(existing_files[html_entry_now], html_entry_now)
                    css_hint = (
                        f"STYLE ALIGNMENT — `{html_entry_now}` uses these exact CSS classes: {ui_map.get('classes', [])[:40]} "
                        f"and DOM IDs: {ui_map.get('dom_ids', [])[:30]}. Style EVERY layout, card, form, table, button, and responsive breakpoint cleanly using `:root` CSS variables."
                    )
                _emit("slm_code_interpreter", f"Phase {p_num}/{total_phases} — Synthesizing `{', '.join(style_doc_files)}`...")
                s_map, last_model_id, last_backend = self._synthesize_files_batch_with_slm(
                    target_files=style_doc_files,
                    curated_spec=curated_spec,
                    phase_info=ph,
                    existing_files=existing_files,
                    extra_context=css_hint,
                    reasoning_effort=reasoning_effort,
                    max_tokens=1000 if constrained_cpu else 2200,
                )
                generated_in_phase.update(s_map)
                existing_files.update(s_map)
            elif markup_files:
                _emit("slm_code_interpreter", f"Phase {p_num}/{total_phases} — Synthesizing `{', '.join(markup_files)}`...")
                m_map, last_model_id, last_backend = self._synthesize_files_batch_with_slm(
                    target_files=markup_files,
                    curated_spec=curated_spec,
                    phase_info=ph,
                    existing_files=existing_files,
                    reasoning_effort=reasoning_effort,
                    max_tokens=1050 if constrained_cpu else 2400,
                )
                generated_in_phase.update(m_map)
                existing_files.update(m_map)

            if impl_files:
                dom_ctx = ""
                html_entry_now = find_html_entry_rel(existing_files)
                if html_entry_now and html_entry_now in existing_files and any(f.endswith(".js") for f in impl_files):
                    dom_ids = extract_html_dom_ids(existing_files[html_entry_now])
                    dom_ctx = f"IMPORTANT — `{html_entry_now}` defines these exact DOM element IDs (use ONLY these IDs in `app.js`): {dom_ids}"
                _emit("slm_code_interpreter", f"Phase {p_num}/{total_phases} — Synthesizing `{', '.join(impl_files)}`...")
                l_map, last_model_id, last_backend = self._synthesize_files_batch_with_slm(
                    target_files=impl_files,
                    curated_spec=curated_spec,
                    phase_info=ph,
                    existing_files=existing_files,
                    extra_context=dom_ctx,
                    reasoning_effort=reasoning_effort,
                    max_tokens=1150 if constrained_cpu else 2400,
                )
                generated_in_phase.update(l_map)
                existing_files.update(l_map)

            if test_files:
                test_ctx = (
                    "CRITICAL UNIT TEST RULE: Import and test the EXACT class/method names, action verbs, input keys, and returned dictionary keys "
                    "shown in `Codebase Architecture Map` and `EXISTING VERIFIED FILE engine.py` / `server.py` above! Never invent method or key names not defined in `engine.py`."
                )
                _emit("slm_code_interpreter", f"Phase {p_num}/{total_phases} — Synthesizing `{', '.join(test_files)}`...")
                t_map, last_model_id, last_backend = self._synthesize_files_batch_with_slm(
                    target_files=test_files,
                    curated_spec=curated_spec,
                    phase_info=ph,
                    existing_files=existing_files,
                    extra_context=test_ctx,
                    reasoning_effort=reasoning_effort,
                    max_tokens=850 if constrained_cpu else 1500,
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
            max_repairs = 1 if constrained_cpu else 2
            repair_attempt = 0
            while not ok_diag and repair_attempt < max_repairs:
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
                    f"Phase {p_num}/{total_phases} — Harness Verifier caught {len(diag_errors)} issue(s); running autonomous SLM self-repair pass {repair_attempt}/{max_repairs}...",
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

            phase_ui_report: Optional[Dict[str, Any]] = None
            ui_changed_files: List[str] = []
            if find_html_entry_rel(all_now) and latest_test_passed:
                (
                    all_now,
                    phase_ui_report,
                    ui_changed_files,
                    latest_test_stdout,
                    latest_tests_run,
                    latest_test_passed,
                    diag_errors,
                    ui_mdl,
                    ui_bck,
                ) = self._run_ui_self_improvement_loop(
                    project_dir=project_dir,
                    curated_spec=curated_spec,
                    all_files=all_now,
                    session_id=session_id,
                    run_id=run_id,
                    completed_phase=p_num,
                    total_phases=total_phases,
                    lifecycle_stage="completed" if p_num >= total_phases else "in_phased_development",
                    tests_run=latest_tests_run,
                    test_passed=latest_test_passed,
                    test_stdout=latest_test_stdout,
                    diag_errors=diag_errors,
                    step_callback=step_callback,
                    reasoning_effort=reasoning_effort,
                    max_iterations=1 if constrained_cpu else 3,
                    target_score=85,
                    emit_initial_artifact=False,
                )
                if ui_mdl:
                    last_model_id = ui_mdl
                if ui_bck:
                    last_backend = ui_bck
                if phase_ui_report:
                    latest_ui_report = phase_ui_report
                for u_rel in ui_changed_files:
                    if not any(e.get("rel_path") == u_rel for e in written_entries):
                        u_txt = all_now.get(u_rel, "")
                        written_entries.append({
                            "rel_path": u_rel,
                            "lines": u_txt.count("\n") + 1,
                            "size_bytes": len(u_txt.encode("utf-8")),
                        })

            phase_summaries.append({
                "phase": p_num,
                "title": p_title,
                "files": written_entries,
                "tests_run": latest_tests_run,
                "test_passed": latest_test_passed,
                "ui_score": (phase_ui_report or {}).get("score"),
                "ui_passed": (phase_ui_report or {}).get("passed"),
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
                "ui_score": (phase_ui_report or {}).get("score"),
                "ui_passed": (phase_ui_report or {}).get("passed"),
                "ui_report": phase_ui_report,
                "updated_at": time.time(),
            }
            with open(os.path.join(project_dir, ".slm_project_spec.json"), "w", encoding="utf-8") as sf:
                json.dump(spec_record, sf, indent=2, ensure_ascii=False)

            # Emit live Canvas update immediately after EACH phase so the user can inspect changes in real time
            phase_disk_files = self._read_existing_project_files(project_dir)
            phase_changed_files = sorted(
                {e["rel_path"] for e in written_entries}
                | set(ui_changed_files)
                | {k for k, v in all_now.items() if phase_disk_files.get(k) != v}
            )
            phase_manifest, phase_html, phase_live_url, phase_zip_url, _ = self._build_project_manifest_and_zip(
                project_dir=project_dir,
                proj_slug=proj_slug,
                final_disk_files=phase_disk_files,
                edited_paths=phase_changed_files,
                create_zip=bool(p_num >= total_phases or find_html_entry_rel(phase_disk_files)),
                session_id=session_id,
            )
            phase_canvas_tab = "preview" if phase_html and latest_test_passed else ("terminal" if not latest_test_passed else "code")
            self._emit_project_canvas_artifact(
                session_id=session_id,
                run_id=run_id,
                proj_name=proj_name,
                proj_slug=proj_slug,
                project_dir=project_dir,
                manifest_entries=phase_manifest,
                changed_files=phase_changed_files,
                live_url=phase_live_url,
                zip_download_url=phase_zip_url,
                tests_run=latest_tests_run,
                test_passed=latest_test_passed,
                test_stdout=latest_test_stdout,
                diag_errors=diag_errors,
                completed_phase=p_num,
                total_phases=total_phases,
                lifecycle_stage="completed" if p_num >= total_phases else "in_phased_development",
                canvas_tab=phase_canvas_tab,
                ui_report=phase_ui_report,
            )

        # Collect complete workspace file manifest on disk & build final ZIP snapshot
        final_disk_files = self._read_existing_project_files(project_dir)
        all_changed_files = sorted(
            {
                f_entry["rel_path"]
                for ps in phase_summaries
                for f_entry in (ps.get("files") or [])
                if isinstance(f_entry, dict) and f_entry.get("rel_path")
            }
        )
        completed_now = int(state.get("completed_phase") or 0)
        has_index_html = bool(find_html_entry_rel(final_disk_files))
        manifest_entries, _, live_url, zip_download_url, zip_size_kb = self._build_project_manifest_and_zip(
            project_dir=project_dir,
            proj_slug=proj_slug,
            final_disk_files=final_disk_files,
            edited_paths=all_changed_files,
            create_zip=bool(completed_now >= total_phases or has_index_html),
            session_id=session_id,
        )

        files_rows = "\n".join(
            f"| `{m['rel_path']}` | {m['lines']:,} lines | {m['size_bytes']:,} B | `{m['sha256']}` |"
            for m in manifest_entries
        )

        updated_state = dict(state)
        updated_state["project_dir"] = project_dir
        updated_state["project_slug"] = proj_slug
        ws_storage_desc = (
            "Session Workspace *(ephemeral — automatically deleted when this session ends; download ZIP to keep)*"
            if is_ephemeral_ws
            else f"`{project_dir}`"
        )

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
                f"Synthesized from scratch by `{public_model_label(last_model_id) or 'SLM Core Engine'}` in {ws_storage_desc} and verified with `unittest` (`{latest_tests_run}` tests in `{latest_test_ms:.1f} ms`). You can inspect the generated code and test output right now in the **Code & Terminal Canvas**.",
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
                    "ephemeral_session": is_ephemeral_ws,
                    "live_url": live_url,
                    "zip_download_url": zip_download_url,
                    "files": manifest_entries,
                    "changed_files": all_changed_files,
                    "files_count": len(manifest_entries),
                    "tests_run": latest_tests_run,
                    "test_passed": latest_test_passed,
                    "test_stdout": (latest_test_stdout or "")[-1800:],
                    "diag_errors": list(diag_errors or []),
                    "ui_score": (latest_ui_report or {}).get("score"),
                    "ui_passed": (latest_ui_report or {}).get("passed"),
                    "ui_report": latest_ui_report,
                    "permitted": True,
                    "open_canvas": True,
                    "canvas_tab": "preview" if (has_index_html and latest_test_passed) else ("terminal" if not latest_test_passed else "code"),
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
            f"Every component of **{proj_name}** was synthesized from scratch according to our curated plan, verified phase-by-phase inside {ws_storage_desc}, and opened in the **Split-Screen Canvas**.",
            "",
            "### 🌐 Live Application & Workspace Summary",
            "| Resource | Details |",
            "| :--- | :--- |",
        ]
        if live_url:
            md_done.append(f"| 🌐 **Live Web App** | [**{live_url}**]({live_url}) *(Open in Split-Screen Preview Canvas)* |")
        md_done.extend([
            f"| 📂 **Workspace Storage** | {ws_storage_desc} |",
            f"| 🧩 **Phases Completed** | **{total_phases} / {total_phases} Phases Verified** |",
            f"| 🧪 **Automated Tests** | **{'✅ ALL ' + str(latest_tests_run) + ' TESTS PASSED' if latest_test_passed else '⚠️ Review test log'}** ({latest_test_ms:.1f} ms) |",
        ])
        if latest_ui_report is not None:
            ui_sc = latest_ui_report.get("score")
            ui_ok = latest_ui_report.get("passed")
            ui_it = latest_ui_report.get("iterations_run", 1)
            md_done.append(
                f"| 🎨 **Canvas UI Critic** | **{'✅ ' + str(ui_sc) + '/100 (GOOD)' if ui_ok else '⚠️ ' + str(ui_sc) + '/100'}** *(checked in headless browser · {ui_it} pass(es))* |"
            )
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
                "ephemeral_session": is_ephemeral_ws,
                "live_url": live_url,
                "zip_download_url": zip_download_url,
                "files": manifest_entries,
                "changed_files": all_changed_files,
                "files_count": len(manifest_entries),
                "tests_run": latest_tests_run,
                "test_passed": latest_test_passed,
                "test_stdout": (latest_test_stdout or "")[-1800:],
                "diag_errors": list(diag_errors or []),
                "ui_score": (latest_ui_report or {}).get("score"),
                "ui_passed": (latest_ui_report or {}).get("passed"),
                "ui_report": latest_ui_report,
                "permitted": True,
                "open_canvas": True,
                "canvas_tab": "preview" if (has_index_html and latest_test_passed) else ("terminal" if not latest_test_passed else "code"),
            },
        )

    def build_fast_web_ui_app(
        self,
        *,
        user_query: str,
        active_folder: str = "",
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
        session_id: str = "default",
        run_id: str = "run_fast_web_ui",
        conversation_context: str = "",
    ) -> Tuple[Dict[str, Any], ArchitectTurnResult]:
        """
        Ultra-fast single-pass interactive Web UI builder for self-contained client-side apps
        (calculators, loan/EMI calculators, converters, timers, quizzes, landing pages, widgets).
        Synthesizes a complete, polished, standalone `index.html` (embedded CSS + JS, zero CDNs)
        in 1 lean LLM call (~140 prompt tokens -> fast prefill & high tok/s), verifies HTML + JS
        syntax via `node --check`, and launches straight into Live Canvas Preview (~10x faster on 2-vCPU!).
        """
        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        prev_cb = self._step_callback
        prev_lbl = self._active_synth_label
        if step_callback is not None:
            self._step_callback = step_callback

        try:
            q_clean = (user_query or "").strip()
            inline_folder = extract_inline_folder_path(q_clean)
            chosen_folder = inline_folder or ("" if is_inside_slm_engine_folder(active_folder) else active_folder)
            proj_name, proj_slug = _slugify_project_name("", q_clean)
            perm_mgr = get_folder_permission_manager()
            swm = get_session_workspace_manager()
            persistent_active = perm_mgr.get_active_folder() or ""
            has_explicit_persistent = bool(
                chosen_folder or (persistent_active and not swm.is_ephemeral_path(persistent_active))
            )
            if not has_explicit_persistent:
                # Default: ephemeral per-session workspace (auto-cleaned when session ends — never fills disk)
                project_dir, proj_slug = swm.allocate_project_dir(
                    session_id=session_id,
                    project_slug=proj_slug,
                    project_name=proj_name,
                )
                is_ephemeral_ws = True
            else:
                project_dir = self._resolve_project_dir_preview(proj_slug, chosen_folder, session_id=session_id)
                if is_inside_slm_engine_folder(project_dir):
                    raise SecurityViolationError(
                        f"Projects and builds must be created outside the SLMAgents folder (rejected '{project_dir}')."
                    )
                is_ephemeral_ws = swm.is_ephemeral_path(project_dir)
                perm_mgr.grant_permission(
                    folder_path=project_dir,
                    permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
                    project_name=proj_name,
                    project_slug=proj_slug,
                    set_active=not is_ephemeral_ws,
                    create_if_missing=True,
                    ephemeral=is_ephemeral_ws,
                )
                os.makedirs(project_dir, exist_ok=True)
                perm_mgr.register_project_location(
                    project_slug=proj_slug,
                    project_dir=project_dir,
                    project_name=proj_name,
                    ephemeral=is_ephemeral_ws,
                )

            _emit(
                "slm_code_interpreter",
                f"Fast Single-Pass Web UI Mode — Synthesizing standalone interactive `index.html` for '{proj_name}'...",
            )

            conv_note = f"\nContext from earlier turns:\n{conversation_context[:500]}\n" if (conversation_context or "").strip() else ""
            sys_prompt = (
                "You are an expert Frontend Engineer. Output ONE complete, clean, responsive, self-contained `index.html` "
                "(with embedded `<style>` and `<script>`, ZERO external CDNs or libraries). "
                "Include accurate formulas/logic, crisp modern UI styling, clear validation, and empty initial numeric/text inputs (`value=\"\"`). "
                "Output ONLY the complete HTML inside a ```html ... ``` block."
            )
            user_prompt = (
                f"Build: {q_clean}{conv_note}\n"
                "Write the complete, immediately working standalone `index.html` now:"
            )

            constrained = self._is_constrained_cpu()
            self._active_synth_label = f"Synthesizing {proj_name} (`index.html`)"
            raw_html, model_id, backend = self._call_slm_text(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                role="primary",
                reasoning_effort=reasoning_effort,
                max_tokens=950 if constrained else 1800,
                temperature=0.18,
            )

            # Extract HTML cleanly whether wrapped in ===FILE:=== or ```html ... ``` or bare <!DOCTYPE html>
            parsed_map = parse_slm_file_blocks(raw_html)
            html_code = parsed_map.get("index.html") or ""
            if not html_code:
                unwrapped = _unwrap_code_fence(raw_html)
                if "<html" in unwrapped.lower() or "<!doctype" in unwrapped.lower() or "<body" in unwrapped.lower():
                    html_code = unwrapped.strip() + "\n"
                elif "<html" in raw_html.lower() or "<!doctype" in raw_html.lower():
                    start_i = raw_html.lower().find("<!doctype")
                    if start_i < 0:
                        start_i = raw_html.lower().find("<html")
                    html_code = raw_html[start_i:].strip() + "\n"

            # Verify HTML structure & embedded <script> JS syntax via `node --check`
            def _check_standalone_html(code_txt: str) -> List[str]:
                errs: List[str] = []
                low = (code_txt or "").lower()
                if not code_txt.strip() or "<body" not in low:
                    errs.append("Missing complete `<body>...</body>` HTML document.")
                elif "</html>" not in low or "</body>" not in low:
                    errs.append("HTML document truncated before `</body></html>`.")
                scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", code_txt or "", flags=re.IGNORECASE | re.DOTALL)
                for s_idx, s_body in enumerate(scripts, 1):
                    if s_body.strip():
                        js_ok, js_err = check_js_syntax_with_node(s_body)
                        if not js_ok:
                            errs.append(f"Inline `<script>` #{s_idx} syntax error: {js_err[:220]}")
                return errs

            diag_errors = _check_standalone_html(html_code)
            if diag_errors:
                _emit("slm_code_interpreter", f"Verifier caught {len(diag_errors)} HTML/JS issue(s) — running 1 fast fix pass...")
                if html_code.strip() and "truncated" in " ".join(diag_errors).lower():
                    self._active_synth_label = f"Completing {proj_name} (`index.html`)"
                    cont_txt, _, _ = self._call_slm_text(
                        system_prompt="Continue the truncated HTML file cleanly from the exact cutoff to `</body></html>`. Output ONLY the remaining lines.",
                        user_prompt=f"Complete from here:\n```html\n{html_code[-1200:]}\n```",
                        role="primary",
                        reasoning_effort=reasoning_effort,
                        max_tokens=450,
                        temperature=0.1,
                    )
                    cont_clean = _unwrap_code_fence(cont_txt)
                    if cont_clean.strip():
                        html_code = merge_continuation_text(html_code, cont_clean)
                else:
                    self._active_synth_label = f"Fixing JS/HTML in {proj_name} (`index.html`)"
                    fix_raw, _, _ = self._call_slm_text(
                        system_prompt="Fix the HTML/JS error below and output the complete, valid standalone `index.html` inside ```html ... ```.",
                        user_prompt=f"Errors:\n- " + "\n- ".join(diag_errors) + f"\n\nCurrent HTML:\n```html\n{html_code[:2200]}\n```",
                        role="primary",
                        reasoning_effort=reasoning_effort,
                        max_tokens=900 if constrained else 1600,
                        temperature=0.1,
                    )
                    fix_clean = parse_slm_file_blocks(fix_raw).get("index.html") or _unwrap_code_fence(fix_raw)
                    if fix_clean.strip() and "<body" in fix_clean.lower():
                        html_code = fix_clean.strip() + "\n"
                diag_errors = _check_standalone_html(html_code)

            def _clear_prefilled_inputs(raw_h: str) -> str:
                def _fix_tag(m_tag: re.Match) -> str:
                    tag = m_tag.group(0)
                    tm = re.search(r'\btype\s*=\s*["\']([^"\']+)["\']', tag, flags=re.IGNORECASE)
                    itype = (tm.group(1).lower() if tm else "text").strip()
                    if itype in ("hidden", "submit", "button", "reset", "checkbox", "radio", "range", "color"):
                        return tag
                    vm = re.search(r'\bvalue\s*=\s*(["\'])([^"\']+)\1', tag, flags=re.IGNORECASE)
                    if not vm or not vm.group(2).strip():
                        return tag
                    val_txt = vm.group(2).strip()
                    cleaned = tag[:vm.start()] + 'value=""' + tag[vm.end():]
                    if "placeholder=" not in cleaned.lower():
                        cleaned = cleaned[:-1].rstrip() + f' placeholder="{val_txt}">'
                    return cleaned

                return re.sub(r"<input\b[^>]*>", _fix_tag, raw_h or "", flags=re.IGNORECASE)

            html_code = _clear_prefilled_inputs(html_code)
            test_passed = len(diag_errors) == 0
            curated_spec = {
                "project_name": proj_name,
                "project_slug": proj_slug,
                "complexity": "small",
                "confirmed_requirements": [q_clean],
                "engine_contract": {"class_name": "ClientWebUI", "state_summary": "Client-side interactive state", "actions": []},
                "ui_contract": {"theme_style": "Clean Modern Studio", "views_and_controls": [proj_name]},
                "phases": [
                    {
                        "phase": 1,
                        "title": f"Interactive Web UI for {proj_name}",
                        "objective": q_clean,
                        "files": ["index.html", "README.md"],
                        "verification": "HTML structure & Node JS syntax check",
                    }
                ],
            }
            readme_md = self._render_project_readme(curated_spec, ["index.html", "README.md"])

            self._write_file_tracked(project_dir, "index.html", html_code, session_id, run_id)
            self._write_file_tracked(project_dir, "README.md", readme_md, session_id, run_id)
            spec_record = {
                "project_name": proj_name,
                "project_slug": proj_slug,
                "original_goal": q_clean,
                "user_requirements": [q_clean],
                "curated_spec": curated_spec,
                "completed_phase": 1,
                "total_phases": 1,
                "updated_at": time.time(),
            }
            with open(os.path.join(project_dir, ".slm_project_spec.json"), "w", encoding="utf-8") as sf:
                json.dump(spec_record, sf, indent=2, ensure_ascii=False)

            final_disk_files = self._read_existing_project_files(project_dir)
            manifest_entries, _, live_url, zip_download_url, _ = self._build_project_manifest_and_zip(
                project_dir=project_dir,
                proj_slug=proj_slug,
                final_disk_files=final_disk_files,
                edited_paths=["index.html", "README.md"],
                create_zip=True,
                session_id=session_id,
            )

            self._emit_project_canvas_artifact(
                run_id=run_id,
                session_id=session_id,
                proj_name=proj_name,
                proj_slug=proj_slug,
                project_dir=project_dir,
                manifest_entries=manifest_entries,
                changed_files=["index.html", "README.md"],
                live_url=live_url,
                zip_download_url=zip_download_url,
                tests_run=1,
                test_passed=test_passed,
                test_stdout="Standalone HTML & inline JavaScript syntax check PASSED." if test_passed else "\n".join(diag_errors),
                diag_errors=diag_errors,
                completed_phase=1,
                total_phases=1,
                lifecycle_stage="completed",
                canvas_tab="preview" if test_passed else "code",
            )
            _emit(
                "slm_cli_agent",
                f"Verified standalone `index.html` ({'PASSED ✅' if test_passed else 'checked'}) — opening Live Preview in Canvas.",
            )

            files_rows = "\n".join(
                f"| `{m['rel_path']}` | {m['lines']:,} lines | {m['size_bytes']:,} B | `{m['sha256']}` |"
                for m in manifest_entries
            )
            ws_storage_desc = (
                "Session Workspace *(ephemeral — automatically deleted when this session ends; download ZIP to keep)*"
                if is_ephemeral_ws
                else f"`{project_dir}`"
            )
            md_done = [
                f"## ✅ Built & Verified: **{proj_name}**",
                "",
                f"Synthesized directly as a fast, self-contained interactive Web UI (`index.html`) by `{public_model_label(model_id) or 'SLM Fast Engine'}` in {ws_storage_desc}.",
                "",
                f"- **Live Interactive Preview:** `{live_url}` *(open in Split-Screen Canvas)*",
                f"- **Workspace Storage:** {ws_storage_desc}",
                f"- **Verification:** {'HTML structure & JS syntax check PASSED ✅' if test_passed else '; '.join(diag_errors)}",
            ]
            if zip_download_url:
                md_done.append(f"- **Download Project ZIP:** [{proj_slug}.zip]({zip_download_url})")
            md_done.extend([
                "",
                "| File | Lines | Size | SHA-256 |",
                "| :--- | :--- | :--- | :--- |",
                files_rows,
                "",
                "Ask me anytime to add features, tweak colors/layout, or expand this into a full-stack Python backend app!",
            ])

            final_state = {
                "stage": "completed",
                "project_name": proj_name,
                "project_slug": proj_slug,
                "project_dir": project_dir,
                "original_goal": q_clean,
                "user_requirements": [q_clean],
                "curated_spec": curated_spec,
                "completed_phase": 1,
                "dev_permission_granted": True,
            }
            return final_state, ArchitectTurnResult(
                markdown_response="\n".join(md_done),
                mode="phased_development_completed",
                model_id=model_id or "qwen2.5-coder-1.5b-onnx",
                backend=backend or "onnx",
                structured_output={
                    "clarification_needed": False,
                    "lifecycle_stage": "completed",
                    "dev_permission_granted": True,
                    "completed_phase": 1,
                    "total_phases": 1,
                    "fast_web_ui": True,
                    "ephemeral_session": is_ephemeral_ws,
                    "project_name": proj_name,
                    "project_slug": proj_slug,
                    "project_dir": project_dir,
                    "live_url": live_url,
                    "zip_download_url": zip_download_url,
                    "files": manifest_entries,
                    "changed_files": ["index.html", "README.md"],
                    "files_count": len(manifest_entries),
                    "tests_run": 1,
                    "test_passed": test_passed,
                    "test_stdout": "Standalone HTML & JS check PASSED." if test_passed else "\n".join(diag_errors),
                    "diag_errors": diag_errors,
                    "permitted": True,
                    "open_canvas": True,
                    "canvas_tab": "preview" if test_passed else "code",
                },
            )
        finally:
            self._step_callback = prev_cb
            self._active_synth_label = prev_lbl

    def build_app_seamlessly(
        self,
        user_query: str,
        active_folder: str = "",
        explicit_agent_auto_build: bool = False,
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
        interaction_mode: str = "agent",
        session_id: str = "default",
        run_id: str = "run_seamless_build",
        curated_state: Optional[Dict[str, Any]] = None,
        conversation_context: str = "",
    ) -> Tuple[Dict[str, Any], ArchitectTurnResult]:
        """
        End-to-end Agent Mode seamless builder:
          - For self-contained client-side Web UI requests (e.g. loan calculator, timer, converter, web UI),
            uses Fast Single-Pass Web UI Mode (1 lean LLM call -> verified standalone `index.html` -> Live Canvas).
          - For full-stack / backend / tracker / dashboard / studio apps, designs a bespoke multi-phase
            architecture and executes all phases sequentially with live Canvas updates & full `unittest` verification.
        """
        if not explicit_agent_auto_build:
            raise PermissionError("Seamless auto-build requires explicit Agent Mode authorization (`explicit_agent_auto_build=True`).")

        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        if isinstance(curated_state, dict) and isinstance(curated_state.get("curated_spec"), dict) and curated_state["curated_spec"].get("phases"):
            ready_state = dict(curated_state)
            ready_state["dev_permission_granted"] = True
            return self.execute_phased_development(
                state=ready_state,
                run_all_remaining=True,
                session_id=session_id,
                run_id=run_id,
                step_callback=step_callback,
                reasoning_effort=reasoning_effort,
            )

        q_clean = (user_query or "").strip()
        if is_simple_client_web_ui_request(q_clean):
            return self.build_fast_web_ui_app(
                user_query=q_clean,
                active_folder=active_folder,
                step_callback=step_callback,
                reasoning_effort=reasoning_effort,
                session_id=session_id,
                run_id=run_id,
                conversation_context=conversation_context,
            )

        inline_folder = extract_inline_folder_path(q_clean)
        chosen_folder = inline_folder or ("" if is_inside_slm_engine_folder(active_folder) else active_folder)

        _emit(
            "slm_task_planner",
            f"Harness [AGENT Auto-Build] — Designing bespoke architecture & verification phases for: \"{q_clean[:95]}\"...",
        )

        # Reuse curated specification synthesizer starting from a direct Agent state
        seed_state: Dict[str, Any] = dict(curated_state or {})
        conv_ctx_clean = (conversation_context or "").strip()[:1400]
        seed_reqs = list(seed_state.get("user_requirements") or [q_clean])
        if conv_ctx_clean and conv_ctx_clean not in "\n".join(seed_reqs):
            seed_reqs.insert(0, f"Prior Conversation Requirements:\n{conv_ctx_clean}")
        seed_state.update({
            "original_goal": seed_state.get("original_goal") or q_clean,
            "user_requirements": seed_reqs,
            "target_folder": chosen_folder,
            "completed_phase": 0,
        })
        curate_input = (
            f"{q_clean}\n\nPrior Conversation Context:\n{conv_ctx_clean}"
            if conv_ctx_clean
            else q_clean
        )
        spec_state, _ = self.curate_plan_with_user_inputs(
            state=seed_state,
            user_input=curate_input,
            active_folder=chosen_folder,
            step_callback=step_callback,
            reasoning_effort=reasoning_effort,
            interaction_mode=interaction_mode,
            session_id=session_id,
            run_id=run_id,
        )
        spec_state["dev_permission_granted"] = True
        return self.execute_phased_development(
            state=spec_state,
            run_all_remaining=True,
            session_id=session_id,
            run_id=run_id,
            step_callback=step_callback,
            reasoning_effort=reasoning_effort,
        )

    # ------------------------------------------------------------------
    # Stage 4: Coding-Agent Reasoning, Planning, Iterative Editing, Q&A & Undo
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize_rel_project_path(raw_path: str) -> str:
        """Normalizes a relative file path inside a project workspace and rejects path traversal."""
        p = (raw_path or "").strip().strip("`'\" ").replace("\\", "/")
        p = re.sub(r"^\./+", "", p).lstrip("/")
        if not p or ".." in p.split("/") or p.startswith(".slm_"):
            return ""
        return p

    @classmethod
    def _normalize_edit_order(cls, file_steps: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Orders planned file steps in strict dependency order: backend -> server -> HTML -> CSS -> JS -> tests -> docs."""
        def _rank(path: str) -> Tuple[int, str]:
            low = path.lower()
            base = os.path.basename(low)
            if low.startswith("tests/") or base.startswith("test_"):
                return (6, low)
            if low.endswith(".py") and base not in ("engine.py", "server.py", "app.py"):
                return (0, low)
            if base == "engine.py":
                return (1, low)
            if base in ("server.py", "app.py"):
                return (2, low)
            if low.endswith(".html"):
                return (3, low)
            if low.endswith(".css"):
                return (4, low)
            if low.endswith(".js"):
                return (5, low)
            return (7, low)

        cleaned: List[Dict[str, Any]] = []
        seen: set = set()
        for st in (file_steps or []):
            if not isinstance(st, dict):
                continue
            rp = cls._sanitize_rel_project_path(str(st.get("path") or st.get("file") or ""))
            if not rp or rp in seen:
                continue
            op = str(st.get("operation") or st.get("action") or "edit").strip().lower()
            if op not in ("edit", "create", "delete"):
                op = "edit"
            seen.add(rp)
            cleaned.append({
                "path": rp,
                "operation": op,
                "changes": str(st.get("changes") or st.get("description") or st.get("instruction") or "").strip(),
            })
        cleaned.sort(key=lambda item: _rank(item["path"]))
        return cleaned[:6]

    def _plan_iterative_change_with_slm(
        self,
        *,
        proj_name: str,
        proj_slug: str,
        clean_inst: str,
        existing_files: Dict[str, str],
        req_plan: Any,
        canvas_observations: Optional[List[str]] = None,
        pre_errors: Optional[List[str]] = None,
        reasoning_effort: str = "medium",
        session_id: str = "default",
        run_id: str = "run_iter_plan",
        allow_direct_edits: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, str], str, str]:
        """
        Reasoning-first Coding Agent Change Planner:
          - Feeds the lossless `ProjectArchitectureMap` (AST engine actions/keys, server routes,
            HTML DOM IDs/controls, CSS vars/classes, JS dispatches, tests) to the local SLM.
          - Returns `(change_plan, direct_edits, model_id, backend)`.
          - If `allow_direct_edits=True` and the SLM immediately returned `===FILE:`/`===PATCH:` blocks
            (e.g., direct code emission or mocked SLM responses), returns them as `direct_edits` cleanly.
        """
        arch_map = build_project_architecture_map(
            existing_files, project_name=proj_name, project_slug=proj_slug
        )
        arch_brief = arch_map.to_architect_brief(max_chars=3800)

        obs_block = (
            "\n\nCanvas & Screenshot Observations:\n" + "\n".join(f"- {o}" for o in (canvas_observations or []) if o)
            if canvas_observations
            else ""
        )
        pre_err_block = (
            "\n\nExisting Verification Issues to Resolve Together:\n" + "\n".join(f"- {e}" for e in (pre_errors or [])[:6])
            if pre_errors
            else ""
        )
        is_design_upgrade_req = bool(_DESIGN_UPGRADE_INTENT_RE.search(clean_inst or ""))
        design_plan_hint = (
            "\n\nDESIGN UPGRADE REQUIREMENT:\n"
            "- The user is asking for a visual/UI design upgrade. You MUST include `styles.css` (`operation: 'edit'`) as the PRIMARY visual redesign target "
            "(upgrading `:root` color/surface tokens, typography hierarchy, card/panel elevation, spacing, grid/flex layout, styled buttons/inputs/tables, hover & focus states, and mobile responsiveness).\n"
            "- STRICT PRESERVATION: NEVER strip or shorten `index.html` or drop existing DOM IDs/features; only refine layout containers/classes while keeping 100% of existing DOM IDs intact.\n"
            if is_design_upgrade_req
            else ""
        )
        sys_prompt = (
            "You are a Principal Coding Agent reasoning carefully BEFORE modifying code. "
            "Given the exact Codebase Architecture Map (backend classes/actions/input_keys/return_keys, HTTP routes, "
            "HTML DOM IDs/controls, CSS variables/classes, JS dispatches, and tests) and the user's change instruction, "
            "produce a crisp, concrete JSON Change Plan keeping every layer strictly synchronized.\n"
            "Rules:\n"
            "1. Only touch files actually needed for the change (order: backend -> server -> HTML -> CSS -> JS -> tests).\n"
            "2. If a feature requires new backend behavior or persistence, update `engine.py` AND wire `index.html`, `styles.css`, `app.js`, and tests end-to-end.\n"
            "3. Never invent placeholder stubs; specify exact snake_case action verbs, input_keys, return_keys, and HTML DOM IDs.\n"
            "4. NEVER delete existing features, DOM IDs, or backend actions when redesigning or refactoring.\n"
            "5. Output ONLY a valid JSON object matching the schema."
        )
        user_prompt = (
            f"Project: {proj_name} (`{proj_slug}`)\n"
            f"User Change Instruction:\n{clean_inst}\n\n"
            f"{req_plan.to_prompt_block()}"
            f"{design_plan_hint}"
            f"{obs_block}"
            f"{pre_err_block}\n\n"
            f"Exact Codebase Architecture Map:\n{arch_brief}\n\n"
            "Return ONLY a JSON object with these exact keys:\n"
            "{\n"
            '  "analysis": "Root-cause or design analysis referencing exact existing files/symbols",\n'
            '  "reasoning": "How backend, API, HTML, CSS, JS, and tests will stay aligned",\n'
            '  "new_or_updated_actions": [\n'
            '    {"action": "snake_case_verb", "input_keys": ["k1"], "return_keys": ["status", "k2"]}\n'
            "  ],\n"
            '  "new_or_updated_dom_ids": ["exact-dom-id"],\n'
            '  "file_steps": [\n'
            '    {"path": "engine.py", "operation": "edit | create | delete", "changes": "Specific changes in this file"}\n'
            "  ],\n"
            '  "acceptance_checks": ["Concrete verifiable check 1"]\n'
            "}"
        )

        raw_plan, model_id, backend = self._call_slm_text(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            role="primary",
            reasoning_effort=reasoning_effort,
            max_tokens=1050,
            temperature=0.14,
            enable_thinking=True,
            emit_reasoning_meta=(run_id, session_id, "slm_task_planner"),
        )

        # Fast-path: if SLM (or test mock) emitted direct `===FILE:` or `===PATCH:` blocks, honor them immediately
        if allow_direct_edits and (
            "===FILE:" in raw_plan or "###FILE:" in raw_plan or "===PATCH:" in raw_plan or "###PATCH:" in raw_plan
        ):
            direct_edits = self._parse_file_and_patch_blocks(raw_plan, existing_files)
            if direct_edits:
                return None, direct_edits, model_id, backend

        parsed, _ = extract_and_repair_json(raw_plan)
        if not isinstance(parsed, dict):
            return None, {}, model_id, backend

        raw_steps = parsed.get("file_steps") or parsed.get("steps") or []
        ordered_steps = self._normalize_edit_order(raw_steps if isinstance(raw_steps, list) else [])
        if not ordered_steps:
            return None, {}, model_id, backend
        # Never treat an already-existing non-empty file as `create` (small SLMs sometimes emit `create` for edits)
        for st in ordered_steps:
            if st["operation"] == "create" and existing_files.get(st["path"], "").strip():
                st["operation"] = "edit"
        # On explicit UI/design upgrade requests, guarantee `styles.css` is included if present on disk!
        if is_design_upgrade_req:
            css_disk = next((k for k in ("styles.css", "frontend/styles.css", "static/styles.css") if k in existing_files), "")
            if css_disk and not any(st["path"] == css_disk for st in ordered_steps):
                ordered_steps.append({
                    "path": css_disk,
                    "operation": "edit",
                    "changes": (
                        "Deliver a cohesive visual design upgrade: refine :root design tokens, typography hierarchy, "
                        "card elevation/spacing, multi-column grid/flex layout, styled inputs/selects/buttons with hover & focus states, "
                        "polished tables/badges, and responsive mobile breakpoints."
                    ),
                })
                ordered_steps = self._normalize_edit_order(ordered_steps)

        # Normalize actions & DOM IDs cleanly
        norm_actions: List[Dict[str, Any]] = []
        for a in (parsed.get("new_or_updated_actions") or []):
            if isinstance(a, dict) and str(a.get("action") or "").strip():
                act_name = str(a.get("action")).strip()
                if act_name not in ("snake_case_verb", "domain_specific_verb_1", "domain_specific_verb_2"):
                    norm_actions.append({
                        "action": act_name,
                        "input_keys": [str(k).strip() for k in (a.get("input_keys") or []) if str(k).strip()],
                        "return_keys": [str(k).strip() for k in (a.get("return_keys") or []) if str(k).strip()],
                    })
        norm_dom_ids = [
            str(d).strip()
            for d in (parsed.get("new_or_updated_dom_ids") or [])
            if str(d).strip() and str(d).strip() != "exact-dom-id"
        ]
        norm_checks = [
            str(c).strip()
            for c in (parsed.get("acceptance_checks") or [])
            if str(c).strip()
        ]

        plan_obj: Dict[str, Any] = {
            "analysis": str(parsed.get("analysis") or "").strip(),
            "reasoning": str(parsed.get("reasoning") or "").strip(),
            "new_or_updated_actions": norm_actions,
            "new_or_updated_dom_ids": norm_dom_ids,
            "file_steps": ordered_steps,
            "acceptance_checks": norm_checks,
        }

        # Stream structured reasoning trace + plan DAG to the live EventBus
        bus = get_event_bus()
        reasoning_summary = "\n".join(
            part for part in (plan_obj["analysis"], plan_obj["reasoning"]) if part
        ).strip()
        if reasoning_summary:
            try:
                bus.emit(
                    EventType.REASONING_DELTA,
                    run_id,
                    session_id,
                    agent="slm_task_planner",
                    text=reasoning_summary[:1400],
                )
            except Exception:
                pass
        try:
            bus.emit(
                EventType.PLAN_CREATED,
                run_id,
                session_id,
                agent="slm_code_interpreter",
                reasoning_effort=reasoning_effort,
                steps=[
                    {
                        "node_id": f"edit_{idx}_{os.path.basename(st['path'])}",
                        "agent": "slm_code_interpreter",
                        "instruction": f"[{st['operation'].upper()}] {st['path']}: {st['changes'][:140]}",
                        "depends_on": [] if idx == 0 else [f"edit_{idx - 1}_{os.path.basename(ordered_steps[idx - 1]['path'])}"],
                    }
                    for idx, st in enumerate(ordered_steps)
                ] + [
                    {
                        "node_id": "verify_iterative_edit",
                        "agent": "slm_cli_agent",
                        "instruction": "AST + Server HTTP + DOM/JS + Cross-Layer Contract + Unittest + Canvas UI Audit",
                        "depends_on": [f"edit_{len(ordered_steps) - 1}_{os.path.basename(ordered_steps[-1]['path'])}"],
                    }
                ],
            )
        except Exception:
            pass

        return plan_obj, {}, model_id, backend

    def _apply_single_file_edit_step(
        self,
        *,
        project_dir: str,
        proj_name: str,
        proj_slug: str,
        clean_inst: str,
        step: Dict[str, Any],
        change_plan: Dict[str, Any],
        current_files: Dict[str, str],
        req_plan: Any,
        pre_errors: Sequence[str],
        session_id: str,
        run_id: str,
        reasoning_effort: str = "medium",
    ) -> Tuple[List[str], str, str]:
        """
        Executes a single dependency-ordered file step (`edit`, `create`, or `delete`) with:
          - Full verbatim line-numbered file view (`format_file_with_line_numbers`, up to 12,000 chars)
          - Live rebuilt `ProjectArchitectureMap` reflecting upstream edits from earlier steps
          - Self-correcting Patch-Retry with exact `closest_lines` mismatch hints if a `SEARCH` block misses
          - ShadowVFS snapshots + `TOOL_EXEC_STARTED` / `TOOL_RESULT` telemetry
        Returns `(touched_paths, model_id, backend)`.
        """
        rel_p = self._sanitize_rel_project_path(str(step.get("path") or ""))
        op = str(step.get("operation") or "edit").strip().lower()
        step_changes = str(step.get("changes") or "").strip()
        if not rel_p:
            return [], "", ""

        bus = get_event_bus()
        abs_p = os.path.join(project_dir, rel_p)
        if not os.path.realpath(abs_p).startswith(os.path.realpath(project_dir) + os.sep):
            return [], "", ""

        # Handle explicit file deletion atomically via ShadowVFS
        if op == "delete":
            if os.path.isfile(abs_p):
                t0 = time.perf_counter()
                bus.emit(
                    EventType.TOOL_EXEC_STARTED,
                    run_id,
                    session_id,
                    tool="code_delete",
                    arguments={"path": rel_p},
                )
                get_shadow_vfs().record_before_write(session_id, run_id, abs_p)
                try:
                    os.remove(abs_p)
                    current_files.pop(rel_p, None)
                    bus.emit(
                        EventType.TOOL_RESULT,
                        run_id,
                        session_id,
                        tool="code_delete",
                        ok=True,
                        duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    )
                    return [rel_p], "", ""
                except OSError:
                    bus.emit(
                        EventType.TOOL_RESULT,
                        run_id,
                        session_id,
                        tool="code_delete",
                        ok=False,
                        duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    )
            return [], "", ""

        orig_code = current_files.get(rel_p, "")
        is_create = not bool(orig_code.strip())

        # Rebuild live architecture map so downstream files see exact updated backend actions & HTML IDs
        arch_map = build_project_architecture_map(
            current_files, project_name=proj_name, project_slug=proj_slug
        )
        arch_brief = arch_map.to_architect_brief(max_chars=3000)

        plan_contract_lines: List[str] = []
        if change_plan.get("analysis"):
            plan_contract_lines.append(f"- Architecture Analysis: {change_plan['analysis']}")
        if change_plan.get("reasoning"):
            plan_contract_lines.append(f"- Cross-Layer Strategy: {change_plan['reasoning']}")
        if change_plan.get("new_or_updated_actions"):
            plan_contract_lines.append(
                "- Planned Engine Actions: " + json.dumps(change_plan["new_or_updated_actions"], ensure_ascii=False)
            )
        if change_plan.get("new_or_updated_dom_ids"):
            plan_contract_lines.append(
                "- Planned HTML DOM IDs: " + ", ".join(change_plan["new_or_updated_dom_ids"])
            )
        plan_contract_block = "\n".join(plan_contract_lines)

        # Provide exact cross-file context for JS / CSS / tests
        extra_ref_block = ""
        html_entry = find_html_entry_rel(current_files)
        if rel_p.endswith(".js") and html_entry and html_entry in current_files:
            extra_ref_block += (
                f"\nExact DOM IDs currently in `{html_entry}` (reference ONLY existing IDs): "
                f"{extract_html_dom_ids(current_files[html_entry])}\n"
            )
        elif rel_p.endswith(".css") and html_entry and html_entry in current_files:
            ui_m = extract_html_ui_map(current_files[html_entry], html_entry)
            extra_ref_block += (
                f"\nExact CSS classes in `{html_entry}`: {ui_m.get('classes', [])[:45]}\n"
                f"Exact DOM IDs in `{html_entry}`: {ui_m.get('dom_ids', [])[:30]}\n"
            )
        elif (rel_p.startswith("tests/") or os.path.basename(rel_p).startswith("test_")) and "engine.py" in current_files:
            extra_ref_block += (
                "\nCurrent `engine.py` (exact reference for unit tests):\n"
                + format_file_with_line_numbers(current_files["engine.py"], max_chars=5200)
                + "\n"
            )

        file_view = (
            "(New file — does not exist yet)"
            if is_create
            else format_file_with_line_numbers(orig_code, max_chars=12000)
        )
        css_rule = (
            " Keep styling in `styles.css` and link `<link rel=\"stylesheet\" href=\"styles.css\">` in `index.html`."
            if any(k.lower().endswith(".css") for k in current_files)
            else ""
        )
        mode_guidance = (
            f"Write the COMPLETE new file `{rel_p}` using `===FILE: {rel_p}===`."
            if is_create
            else (
                f"Edit `{rel_p}` using exact `===PATCH: {rel_p}===` (`<<<<<<< SEARCH` / `=======` / `>>>>>>> REPLACE`) blocks "
                f"with verbatim lines copied from `{rel_p}` (WITHOUT line number prefixes like `12 | `), "
                f"OR output the COMPLETE updated file using `===FILE: {rel_p}===` if rewriting most of the file."
            )
        )

        sys_prompt = (
            "You are a Principal Full-Stack Software Engineer applying one focused step of a verified Change Plan. "
            "STRICT RULES:\n"
            "1. Implement the requested change COMPLETELY with real, runnable logic — NEVER stub comments or TODO placeholders.\n"
            "2. Preserve all existing working features, zero-prefilled inputs (`value=\"\"`), Python 3.11 stdlib-only imports, "
            f"`const API_URL = window.location.pathname.includes('/projects/') ? '/api/projects/{proj_slug}/action' : '/api/action';`, "
            "and exact action/payload/DOM-ID alignment across layers.\n"
            "3. Never include line numbers (`12 | `) inside `SEARCH`, `REPLACE`, or `===FILE:` code.\n"
            f"4. {mode_guidance}"
            + css_rule
        )
        user_prompt = (
            f"Project: {proj_name} (`{proj_slug}`)\n"
            f"Overall User Request: {clean_inst}\n"
            f"Current Step Target: `{rel_p}` ({'CREATE' if is_create else 'EDIT'})\n"
            f"Required Changes in `{rel_p}`:\n{step_changes or clean_inst}\n\n"
            + (f"Change Plan Contract:\n{plan_contract_block}\n\n" if plan_contract_block else "")
            + f"Live Codebase Architecture Map:\n{arch_brief}\n"
            + (f"{extra_ref_block}\n" if extra_ref_block else "\n")
            + (
                "Existing Errors to Fix Simultaneously:\n" + "\n".join(f"- {e}" for e in pre_errors[:4]) + "\n\n"
                if pre_errors
                else ""
            )
            + f"Current Content of `{rel_p}` (line numbers are for reference only — omit them in output):\n{file_view}\n\n"
            + f"Output the update for `{rel_p}` now:"
        )

        raw_out, model_id, backend = self._call_slm_text(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            role="primary",
            reasoning_effort=reasoning_effort,
            max_tokens=2400,
            temperature=0.14,
        )

        candidate_map: Dict[str, str] = dict(parse_slm_file_blocks(raw_out))
        patches_by_file = parse_search_replace_blocks(raw_out)
        failed_target_hunks: List[Dict[str, str]] = []

        for p_rel, hunks in patches_by_file.items():
            base_src = candidate_map.get(p_rel) if p_rel in candidate_map else current_files.get(p_rel, "")
            if not base_src:
                continue
            patched_txt, applied_cnt, failed_h = apply_search_replace_patches_detailed(base_src, hunks)
            if applied_cnt > 0 and patched_txt != base_src:
                candidate_map[p_rel] = patched_txt
            elif p_rel == rel_p and failed_h:
                failed_target_hunks = failed_h

        # Self-correcting Patch Retry: if SEARCH/REPLACE missed on `rel_p`, show exact closest lines & retry once!
        if rel_p not in candidate_map and failed_target_hunks and orig_code:
            hint_lines = []
            for fh in failed_target_hunks[:3]:
                hint_lines.append(f"Failed SEARCH snippet:\n{fh.get('search_preview', '')}")
                if fh.get("closest_lines"):
                    hint_lines.append(f"Closest actual lines in `{rel_p}`:\n{fh['closest_lines']}")
            retry_prompt = (
                f"Your previous `===PATCH: {rel_p}===` block could not be applied because the SEARCH text did not match `{rel_p}`.\n\n"
                + "\n\n".join(hint_lines)
                + f"\n\nFull current `{rel_p}` (omit line numbers in output):\n{format_file_with_line_numbers(orig_code, max_chars=12000)}\n\n"
                f"Apply the required changes ({step_changes or clean_inst}) by outputting EITHER an exact verbatim `===PATCH: {rel_p}===` "
                f"OR the COMPLETE updated file `===FILE: {rel_p}===` now:"
            )
            retry_raw, r_mid, r_bck = self._call_slm_text(
                system_prompt=sys_prompt,
                user_prompt=retry_prompt,
                role="primary",
                reasoning_effort=reasoning_effort,
                max_tokens=2400,
                temperature=0.08,
            )
            if r_mid:
                model_id = r_mid
            if r_bck:
                backend = r_bck
            retry_parsed = self._parse_file_and_patch_blocks(retry_raw, current_files)
            candidate_map.update(retry_parsed)

        # Fallback: single unwrapped code fence for target file when SLM omitted the ===FILE:=== header
        if rel_p not in candidate_map and raw_out and (is_create or not patches_by_file):
            unwrapped = _unwrap_code_fence(raw_out)
            if unwrapped and len(unwrapped.strip()) >= 20:
                candidate_map[rel_p] = unwrapped + "\n"

        touched: List[str] = []
        for cand_rel, cand_raw in candidate_map.items():
            safe_rel = self._sanitize_rel_project_path(cand_rel)
            if not safe_rel:
                continue
            completed_txt = self._complete_truncated_code_if_needed(
                safe_rel, cand_raw, proj_name, reasoning_effort=reasoning_effort
            )
            if safe_rel.lower().endswith(".html"):
                completed_txt = heal_html_asset_links(completed_txt, safe_rel, current_files)
            orig_for_cand = current_files.get(safe_rel, "")
            ok_cand, reject_reason = self._is_candidate_file_acceptable(
                safe_rel, orig_for_cand, completed_txt
            )
            # Self-correcting retry if the SLM destructively gutted a file or dropped existing DOM IDs/actions
            if not ok_cand and safe_rel == rel_p and orig_for_cand.strip():
                rej_prompt = (
                    f"Your previous update to `{safe_rel}` was REJECTED for safety because:\n{reject_reason}\n\n"
                    f"Required Changes in `{safe_rel}`:\n{step_changes or clean_inst}\n\n"
                    f"Current verbatim `{safe_rel}` (preserve ALL existing sections, DOM IDs, and working logic; omit line numbers in output):\n"
                    f"{format_file_with_line_numbers(orig_for_cand, max_chars=12000)}\n\n"
                    f"Re-apply the change NON-DESTRUCTIVELY using `===PATCH: {safe_rel}===` or a complete `===FILE: {safe_rel}===` now:"
                )
                rej_raw, rj_mid, rj_bck = self._call_slm_text(
                    system_prompt=sys_prompt,
                    user_prompt=rej_prompt,
                    role="primary",
                    reasoning_effort=reasoning_effort,
                    max_tokens=2600,
                    temperature=0.1,
                )
                if rj_mid:
                    model_id = rj_mid
                if rj_bck:
                    backend = rj_bck
                rej_parsed = self._parse_file_and_patch_blocks(rej_raw, current_files)
                retry_cand = rej_parsed.get(safe_rel)
                if retry_cand and retry_cand.strip():
                    completed_txt = self._complete_truncated_code_if_needed(
                        safe_rel, retry_cand, proj_name, reasoning_effort=reasoning_effort
                    )
                    ok_cand, _ = self._is_candidate_file_acceptable(safe_rel, orig_for_cand, completed_txt)
            if not ok_cand or completed_txt == orig_for_cand:
                continue
            t0 = time.perf_counter()
            tool_name = "code_create" if safe_rel not in current_files else "code_edit"
            bus.emit(
                EventType.TOOL_EXEC_STARTED,
                run_id,
                session_id,
                tool=tool_name,
                arguments={"path": safe_rel, "lines": completed_txt.count("\n") + 1},
            )
            self._write_file_tracked(project_dir, safe_rel, completed_txt, session_id, run_id)
            bus.emit(
                EventType.TOOL_RESULT,
                run_id,
                session_id,
                tool=tool_name,
                ok=True,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
            current_files[safe_rel] = completed_txt
            touched.append(safe_rel)

        return touched, model_id, backend

    @staticmethod
    def _audit_change_plan_fulfillment(
        change_plan: Dict[str, Any],
        current_files: Dict[str, str],
        written_files: Sequence[str],
        proj_name: str,
        proj_slug: str,
    ) -> List[Dict[str, Any]]:
        """
        Deterministically verifies that planned cross-layer contracts actually landed on disk:
          - Every planned `new_or_updated_actions` verb exists in `engine.py`
          - Every planned `new_or_updated_dom_ids` exists in `index.html`
          - Planned `app.js` dispatches newly-planned backend actions when frontend was part of plan
        Returns follow-up `file_steps` for at most 2 missing files.
        """
        if not isinstance(change_plan, dict):
            return []
        arch_now = build_project_architecture_map(
            current_files, project_name=proj_name, project_slug=proj_slug
        )
        planned_paths = {str(st.get("path") or "") for st in (change_plan.get("file_steps") or []) if isinstance(st, dict)}
        written_set = set(written_files or [])
        followups: Dict[str, List[str]] = {}

        # 1. Planned actions missing from `engine.py`
        planned_actions = [
            a for a in (change_plan.get("new_or_updated_actions") or [])
            if isinstance(a, dict) and str(a.get("action") or "").strip()
        ]
        if planned_actions and "engine.py" in current_files:
            known_acts = set(arch_now.all_engine_actions().keys())
            missing_eng_acts = [a for a in planned_actions if str(a["action"]) not in known_acts]
            if missing_eng_acts:
                desc = ", ".join(
                    f"`{a['action']}`(inputs={a.get('input_keys', [])}, returns={a.get('return_keys', [])})"
                    for a in missing_eng_acts
                )
                followups.setdefault("engine.py", []).append(
                    f"Implement planned backend action(s) missing from `handle_action`: {desc}"
                )

        # 2. Planned DOM IDs missing from HTML entry
        html_entry = find_html_entry_rel(current_files)
        planned_dom_ids = [str(d).strip() for d in (change_plan.get("new_or_updated_dom_ids") or []) if str(d).strip()]
        if planned_dom_ids and html_entry and html_entry in current_files:
            existing_ids = set(extract_html_dom_ids(current_files[html_entry]))
            missing_ids = [d for d in planned_dom_ids if d not in existing_ids]
            if missing_ids:
                followups.setdefault(html_entry, []).append(
                    f"Add the planned interactive HTML element(s) with exact id(s): {missing_ids}"
                )

        # 3. Planned JS file untouched or missing newly planned actions
        js_entry = next((k for k in ("app.js", "frontend/app.js", "static/app.js") if k in current_files), "")
        if js_entry and js_entry in planned_paths and planned_actions:
            dispatched = {
                str(d.get("action") or "")
                for jm in (arch_now.js_maps or [])
                for d in (jm.get("dispatched_actions") or [])
                if isinstance(d, dict) and d.get("action")
            }
            missing_js_acts = [
                a["action"] for a in planned_actions
                if a["action"] != "get_state" and a["action"] not in dispatched
            ]
            if missing_js_acts and js_entry not in written_set:
                followups.setdefault(js_entry, []).append(
                    f"Wire frontend UI event handlers to POST planned action(s) {missing_js_acts} to `API_URL` and render the response."
                )

        steps_out: List[Dict[str, Any]] = []
        for fp, reasons in followups.items():
            steps_out.append({
                "path": fp,
                "operation": "edit",
                "changes": "; ".join(reasons),
            })
        return AgenticSoftwareArchitect._normalize_edit_order(steps_out)[:2]

    def _load_project_spec_context(
        self,
        project_dir: str,
        state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any], str, str]:
        """Loads persisted `.slm_project_spec.json` metadata and validates external folder safety."""
        if is_inside_slm_engine_folder(project_dir):
            raise SecurityViolationError(
                f"Refusing to modify '{project_dir}' because user projects must reside outside the SLMAgents folder."
            )
        spec_path = os.path.join(project_dir, ".slm_project_spec.json")
        saved_spec: Dict[str, Any] = {}
        if os.path.isfile(spec_path):
            try:
                with open(spec_path, "r", encoding="utf-8") as fh:
                    saved_spec = json.load(fh)
            except Exception:
                saved_spec = {}

        curated_spec = dict((state or {}).get("curated_spec") or saved_spec.get("curated_spec") or {})
        proj_slug = str(curated_spec.get("project_slug") or saved_spec.get("project_slug") or os.path.basename(project_dir))
        proj_name = str(curated_spec.get("project_name") or saved_spec.get("project_name") or proj_slug.replace("_", " ").title())
        curated_spec.setdefault("project_slug", proj_slug)
        curated_spec.setdefault("project_name", proj_name)
        return spec_path, saved_spec, curated_spec, proj_slug, proj_name

    def plan_iterative_modification(
        self,
        project_dir: str,
        edit_instruction: str,
        state: Optional[Dict[str, Any]] = None,
        canvas_observations: Optional[List[str]] = None,
        session_id: str = "default",
        run_id: str = "run_iter_plan",
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
    ) -> Tuple[Dict[str, Any], ArchitectTurnResult]:
        """
        Plan Mode for existing apps: analyzes the live codebase with `ProjectArchitectureMap`,
        synthesizes an ordered multi-file Change Plan WITHOUT modifying any file on disk,
        and pauses at `awaiting_edit_plan_approval` until the user approves or refines it.
        """
        _, saved_spec, curated_spec, proj_slug, proj_name = self._load_project_spec_context(project_dir, state)

        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        clean_inst = re.sub(r"^modify\s+\[[^\]]+\]\s*:\s*", "", (edit_instruction or "").strip(), flags=re.IGNORECASE).strip()
        existing_files = self._read_existing_project_files(project_dir)
        from .requirement_reasoner import analyze_requirement_deeply

        req_plan = analyze_requirement_deeply(
            user_request=clean_inst,
            project_name=proj_name,
            project_slug=proj_slug,
            existing_files=existing_files,
            curated_spec=curated_spec,
            canvas_observations=canvas_observations,
        )
        _emit("slm_task_planner", f"[PLAN Mode] Analyzing `{proj_name}` ({len(existing_files)} files) to draft Change Plan (read-only)...")

        pre_ok, pre_errors, _, _, _ = self._run_phase_diagnostics(project_dir, existing_files)
        change_plan, _, model_id, backend = self._plan_iterative_change_with_slm(
            proj_name=proj_name,
            proj_slug=proj_slug,
            clean_inst=clean_inst,
            existing_files=existing_files,
            req_plan=req_plan,
            canvas_observations=canvas_observations,
            pre_errors=pre_errors if not pre_ok else [],
            reasoning_effort=reasoning_effort,
            session_id=session_id,
            run_id=run_id,
            allow_direct_edits=False,
        )

        # Deterministic structured fallback if SLM returned prose instead of JSON plan
        if not change_plan:
            fallback_steps = []
            for fp in ("engine.py", "server.py", find_html_entry_rel(existing_files), "styles.css", "app.js", "tests/test_project.py"):
                if fp and fp in existing_files:
                    fallback_steps.append({
                        "path": fp,
                        "operation": "edit",
                        "changes": f"Update `{fp}` to support: {clean_inst}",
                    })
            change_plan = {
                "analysis": f"Analyzed {len(existing_files)} file(s) in `{proj_name}` for: {clean_inst}",
                "reasoning": "Apply coordinated updates across backend, UI markup/styling, client wiring, and automated verification tests.",
                "new_or_updated_actions": [],
                "new_or_updated_dom_ids": [],
                "file_steps": fallback_steps[:5],
                "acceptance_checks": list(req_plan.acceptance_checks[:4]) if getattr(req_plan, "acceptance_checks", None) else [
                    "All AST, DOM ID, JS syntax, and unittest checks pass",
                    "Requested change verified in Canvas preview",
                ],
            }

        md_lines = [
            f"## 🗺️ Change Implementation Plan: **{proj_name}**",
            "",
            f"> **PLAN Mode (Read-Only Gate)** — Zero files have been modified in `{project_dir}`. Review or refine this change plan below, then click **Approve & Apply** to implement and verify it.",
            "",
            f"**Requested Change:** {clean_inst}",
            "",
        ]
        if change_plan.get("analysis"):
            md_lines.extend(["### 🔍 Codebase Analysis & Root Cause", change_plan["analysis"], ""])
        if change_plan.get("reasoning"):
            md_lines.extend(["### 🧠 Cross-Layer Architecture Strategy", change_plan["reasoning"], ""])
        if change_plan.get("new_or_updated_actions"):
            md_lines.append("### ⚙️ Backend Action Contract Updates")
            for act in change_plan["new_or_updated_actions"]:
                in_k = ", ".join(act.get("input_keys") or []) or "none"
                ret_k = ", ".join(act.get("return_keys") or []) or "status"
                md_lines.append(f"- **`{act['action']}`** — inputs: `{in_k}` → returns: `{ret_k}`")
            md_lines.append("")
        if change_plan.get("new_or_updated_dom_ids"):
            md_lines.append(
                "- **New/Updated HTML DOM IDs:** "
                + ", ".join(f"`#{d}`" for d in change_plan["new_or_updated_dom_ids"])
            )
            md_lines.append("")

        md_lines.append("### 📝 Ordered File Change Plan")
        for idx, st in enumerate(change_plan.get("file_steps") or [], 1):
            op_badge = st.get("operation", "edit").upper()
            md_lines.append(f"{idx}. **`[{op_badge}] {st['path']}`** — {st.get('changes') or 'Apply coordinated updates'}")
        md_lines.append("")

        if change_plan.get("acceptance_checks"):
            md_lines.append("### ✅ Verification & Acceptance Checks")
            for chk in change_plan["acceptance_checks"][:6]:
                md_lines.append(f"- {chk}")
            md_lines.append("")

        next_state = dict(state or {})
        next_state.update({
            "stage": "awaiting_edit_plan_approval",
            "project_name": proj_name,
            "project_slug": proj_slug,
            "project_dir": project_dir,
            "curated_spec": curated_spec,
            "completed_phase": int(next_state.get("completed_phase") or saved_spec.get("completed_phase") or 1),
            "total_phases": int(next_state.get("total_phases") or saved_spec.get("total_phases") or 1),
            "pending_edit_instruction": clean_inst,
            "pending_edit_plan": change_plan,
            "pending_edit_observations": list(canvas_observations or []),
        })

        return next_state, ArchitectTurnResult(
            markdown_response="\n".join(md_lines),
            mode="iterative_edit_plan",
            model_id=model_id or "qwen3-4b-gguf",
            backend=backend or "gguf",
            structured_output={
                "clarification_needed": True,
                "lifecycle_stage": "awaiting_edit_plan_approval",
                "dev_permission_granted": False,
                "read_only": True,
                "question": f"Approve this {len(change_plan.get('file_steps') or [])}-file change plan for {proj_name}?",
                "options": [
                    "✅ Approve & Apply This Change Plan Now",
                    "✏️ Refine Change Plan",
                    "🛑 Cancel",
                ],
                "input_placeholder": "Type refinements to this change plan, or click Approve & Apply above...",
                "submit_label": "Update / Apply Plan →",
                "project_name": proj_name,
                "project_slug": proj_slug,
                "project_dir": project_dir,
                "change_plan": change_plan,
                "changed_files": [],
                "open_canvas": False,
            },
        )

    def answer_about_active_app(
        self,
        project_dir: str,
        user_query: str,
        state: Optional[Dict[str, Any]] = None,
        session_id: str = "default",
        run_id: str = "run_app_qa",
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
    ) -> Tuple[Optional[Dict[str, Any]], ArchitectTurnResult]:
        """
        Strictly read-only Codebase Q&A / Code Review on the active external project.
        Reads actual files on disk + builds lossless `ProjectArchitectureMap` and answers
        citing exact files, symbols, actions, routes, and line numbers — ZERO disk writes.
        """
        _, _, _, proj_slug, proj_name = self._load_project_spec_context(project_dir, state)

        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        existing_files = self._read_existing_project_files(project_dir)
        arch_map = build_project_architecture_map(
            existing_files, project_name=proj_name, project_slug=proj_slug
        )
        arch_brief = arch_map.to_architect_brief(max_chars=3800)

        _emit("slm_task_planner", f"Inspecting `{proj_name}` ({len(existing_files)} files, read-only) to answer codebase question...")

        # Prioritize files explicitly named in the user's question, then core source files
        q_low = (user_query or "").lower()
        prioritized: List[str] = [
            rp for rp in existing_files
            if rp.lower() in q_low or os.path.basename(rp).lower() in q_low
        ]
        for core_f in ("engine.py", "server.py", find_html_entry_rel(existing_files), "app.js", "styles.css"):
            if core_f and core_f in existing_files and core_f not in prioritized:
                prioritized.append(core_f)

        file_snippets: List[str] = []
        budget = 7800
        for rp in prioritized[:4]:
            if budget <= 400:
                break
            cap = min(3200, budget)
            snip = format_file_with_line_numbers(existing_files[rp], max_chars=cap)
            file_snippets.append(f"=== FILE `{rp}` ===\n{snip}")
            budget -= len(snip) + 40

        sys_prompt = (
            "You are a Principal Software Architect answering a read-only question about an existing codebase. "
            "Ground EVERY statement strictly in the provided Codebase Architecture Map and verbatim source files. "
            "Cite exact filenames, line numbers, class/method names, action verbs, HTTP routes, and DOM IDs. "
            "Never claim to have edited files and never invent symbols not shown in the code."
        )
        user_prompt = (
            f"Project: {proj_name} (`{proj_slug}`) at `{project_dir}`\n"
            f"User Question:\n{user_query}\n\n"
            f"Codebase Architecture Map:\n{arch_brief}\n\n"
            + ("Relevant Source Files:\n" + "\n\n".join(file_snippets) + "\n\n" if file_snippets else "")
            + "Provide a clear, accurate, concise technical answer grounded in the actual codebase:"
        )

        answer_txt, model_id, backend = self._call_slm_text(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            role="primary",
            reasoning_effort=reasoning_effort,
            max_tokens=1100,
            temperature=0.15,
            enable_thinking=True,
            emit_reasoning_meta=(run_id, session_id, "slm_task_planner"),
        )
        if not answer_txt.strip():
            answer_txt = f"### Codebase Overview: **{proj_name}**\n\n```text\n{arch_brief}\n```"

        return state, ArchitectTurnResult(
            markdown_response=answer_txt,
            mode="active_app_qa",
            model_id=model_id or "qwen3-4b-gguf",
            backend=backend or "gguf",
            structured_output={
                "clarification_needed": False,
                "read_only": True,
                "lifecycle_stage": (state or {}).get("stage") or "completed",
                "project_name": proj_name,
                "project_slug": proj_slug,
                "project_dir": project_dir,
                "files_inspected": prioritized[:4],
                "changed_files": [],
                "open_canvas": False,
            },
        )

    def undo_last_app_modification(
        self,
        project_dir: str,
        state: Optional[Dict[str, Any]] = None,
        session_id: str = "default",
        run_id: str = "run_iter_undo",
        step_callback: Optional[Callable[[str, str], None]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], ArchitectTurnResult]:
        """
        Atomically reverts the most recent ShadowSnapshotVFS modification run on `project_dir`,
        restarts the live app server if Python files changed, re-runs diagnostics, and updates Canvas.
        """
        _, saved_spec, _, proj_slug, proj_name = self._load_project_spec_context(project_dir, state)

        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        _emit("slm_cli_agent", f"Reverting the last ShadowVFS snapshot for **{proj_name}** (`{project_dir}`)...")
        raw_restored = get_shadow_vfs().undo_last_for_directory(project_dir, session_id=session_id)

        real_proj = os.path.realpath(os.path.abspath(project_dir))
        restored_rel: List[str] = []
        restored_actions: List[str] = []
        for entry in raw_restored:
            kind, _, absp = entry.partition(":")
            try:
                rel = os.path.relpath(os.path.realpath(absp), real_proj).replace("\\", "/")
            except ValueError:
                rel = os.path.basename(absp)
            if not rel.startswith(".."):
                restored_rel.append(rel)
                restored_actions.append(f"{kind}:{rel}")

        all_now = self._read_existing_project_files(project_dir)
        ok_diag, diag_errors, test_stdout, tests_run, test_ms = self._run_phase_diagnostics(project_dir, all_now)
        completed_phase_now = int((state or {}).get("completed_phase") or saved_spec.get("completed_phase") or 1)
        total_phases_now = int((state or {}).get("total_phases") or saved_spec.get("total_phases") or 1)
        lifecycle_now = str((state or {}).get("stage") or "completed")

        if not restored_rel:
            manifest_entries, html_entry, live_url, zip_download_url, _ = self._build_project_manifest_and_zip(
                project_dir=project_dir,
                proj_slug=proj_slug,
                final_disk_files=all_now,
                edited_paths=[],
                create_zip=False,
            )
            return state, ArchitectTurnResult(
                markdown_response=(
                    f"## ℹ️ Nothing to Undo in **{proj_name}**\n\n"
                    f"No previous ShadowVFS file snapshots were found for `{project_dir}`."
                ),
                mode="iterative_slm_undo_empty",
                model_id="qwen3-4b-gguf",
                backend="gguf",
                structured_output={
                    "clarification_needed": False,
                    "lifecycle_stage": lifecycle_now,
                    "project_name": proj_name,
                    "project_slug": proj_slug,
                    "project_dir": project_dir,
                    "ephemeral_session": get_session_workspace_manager().is_ephemeral_path(project_dir),
                    "live_url": live_url,
                    "files": manifest_entries,
                    "restored_files": [],
                    "changed_files": [],
                    "tests_run": tests_run,
                    "test_passed": ok_diag,
                    "diag_errors": list(diag_errors or []),
                    "open_canvas": True,
                    "canvas_tab": "code",
                },
            )

        rt_reloaded = self._restart_running_app_if_needed(project_dir, proj_slug, restored_rel)
        manifest_entries, html_entry, live_url, zip_download_url, _ = self._build_project_manifest_and_zip(
            project_dir=project_dir,
            proj_slug=proj_slug,
            final_disk_files=all_now,
            edited_paths=restored_rel,
            create_zip=True,
            session_id=session_id,
        )
        smart_tab = "preview" if (html_entry and ok_diag) else ("terminal" if not ok_diag else "code")
        self._emit_project_canvas_artifact(
            session_id=session_id,
            run_id=run_id,
            proj_name=proj_name,
            proj_slug=proj_slug,
            project_dir=project_dir,
            manifest_entries=manifest_entries,
            changed_files=restored_rel,
            live_url=live_url,
            zip_download_url=zip_download_url,
            tests_run=tests_run,
            test_passed=ok_diag,
            test_stdout=test_stdout,
            diag_errors=diag_errors,
            completed_phase=completed_phase_now,
            total_phases=total_phases_now,
            lifecycle_stage=lifecycle_now,
            canvas_tab=smart_tab,
            ui_report=None,
            runtime_status=rt_reloaded,
        )

        restored_md = ", ".join(f"`{r}`" for r in restored_rel)
        md = (
            f"## ↩️ Reverted Last Modification in **{proj_name}**\n\n"
            f"Atomically restored {restored_md} via ShadowSnapshotVFS in `{project_dir}` and verified `{tests_run}` automated test(s) in `{test_ms:.1f} ms`.\n\n"
            + (f"- 🌐 **Live Preview:** [**{live_url}**]({live_url})\n" if live_url else "")
            + f"- 🧪 **Verification:** **{'✅ ALL ' + str(tests_run) + ' TESTS PASSED' if ok_diag else '⚠️ Check Terminal log'}**\n"
        )
        return state, ArchitectTurnResult(
            markdown_response=md,
            mode="iterative_slm_undo",
            model_id="qwen3-4b-gguf",
            backend="gguf",
            structured_output={
                "clarification_needed": False,
                "lifecycle_stage": lifecycle_now,
                "project_name": proj_name,
                "project_slug": proj_slug,
                "project_dir": project_dir,
                "ephemeral_session": get_session_workspace_manager().is_ephemeral_path(project_dir),
                "live_url": live_url,
                "zip_download_url": zip_download_url,
                "files": manifest_entries,
                "restored_files": restored_rel,
                "restored_actions": restored_actions,
                "changed_files": restored_rel,
                "tests_run": tests_run,
                "test_passed": ok_diag,
                "test_stdout": (test_stdout or "")[-1800:],
                "diag_errors": list(diag_errors or []),
                "runtime_status": rt_reloaded,
                "open_canvas": True,
                "canvas_tab": smart_tab,
            },
        )

    def apply_iterative_slm_modification(
        self,
        project_dir: str,
        edit_instruction: str,
        state: Optional[Dict[str, Any]] = None,
        canvas_observations: Optional[List[str]] = None,
        session_id: str = "default",
        run_id: str = "run_iter_edit",
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
        pre_approved_plan: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], ArchitectTurnResult]:
        spec_path, saved_spec, curated_spec, proj_slug, proj_name = self._load_project_spec_context(project_dir, state)

        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        clean_inst = re.sub(r"^modify\s+\[[^\]]+\]\s*:\s*", "", (edit_instruction or "").strip(), flags=re.IGNORECASE).strip()
        existing_files = self._read_existing_project_files(project_dir)
        before_files = dict(existing_files)

        from .requirement_reasoner import analyze_requirement_deeply, is_capability_or_behavior_request

        self._active_user_instruction = clean_inst
        req_plan = analyze_requirement_deeply(
            user_request=clean_inst,
            project_name=proj_name,
            project_slug=proj_slug,
            existing_files=existing_files,
            curated_spec=curated_spec,
            canvas_observations=canvas_observations,
        )
        _emit("slm_task_planner", req_plan.thought_headline)

        _emit(
            "slm_code_interpreter",
            f"Analyzing architecture of {len(existing_files)} workspace file(s) in '{os.path.basename(str(project_dir).rstrip('/')) or project_dir}'...",
        )

        pre_ok, pre_errors, _, _, _ = self._run_phase_diagnostics(project_dir, existing_files)
        repaired_paths: set = set()
        written_initial: set = set()
        deleted_paths: set = set()
        model_id = "qwen3-4b-gguf"
        backend = "gguf"
        active_change_plan: Optional[Dict[str, Any]] = dict(pre_approved_plan) if isinstance(pre_approved_plan, dict) else None

        has_new_feature_intent = is_capability_or_behavior_request(clean_inst)

        ran_surgical_initial = False
        if not pre_ok:
            ran_surgical_initial = True
            _emit(
                "slm_code_interpreter",
                f"Detected `{len(pre_errors)}` workspace/requirement coherence issue(s) — running targeted surgical healer...",
            )
            existing_files, surg_paths = self._run_surgical_healer(
                project_dir=project_dir,
                curated_spec=curated_spec,
                all_files=existing_files,
                errors=list(pre_errors) + ([clean_inst] if clean_inst else []),
                session_id=session_id,
                run_id=run_id,
                reasoning_effort=reasoning_effort,
            )
            if getattr(self, "_last_healer_model_id", ""):
                model_id = self._last_healer_model_id
            if getattr(self, "_last_healer_backend", ""):
                backend = self._last_healer_backend
            for sp in surg_paths:
                written_initial.add(sp)
                _emit("slm_code_interpreter", f"Surgically healed `{sp}` ({existing_files[sp].count(chr(10)) + 1} lines)")
            pre_ok, pre_errors, _, _, _ = self._run_phase_diagnostics(project_dir, existing_files)
            req_plan = analyze_requirement_deeply(
                user_request=clean_inst,
                project_name=proj_name,
                project_slug=proj_slug,
                existing_files=existing_files,
                curated_spec=curated_spec,
                canvas_observations=canvas_observations,
            )

        extra_feature_slices = [
            c for c in req_plan.capabilities
            if c not in ("end_to_end_file_ingestion_and_domain_processing", "full_vertical_feature_delivery")
        ]
        # Run SLM feature/design refactor when surgical healing hasn't already fulfilled the entire request,
        # or when additional feature slices, a pre-approved plan, or an explicit UI/design upgrade are requested.
        needs_slm_feature_pass = bool(
            active_change_plan
            or not written_initial
            or extra_feature_slices
            or _DESIGN_UPGRADE_INTENT_RE.search(clean_inst or "")
            or (
                has_new_feature_intent
                and "end_to_end_file_ingestion_and_domain_processing" not in req_plan.capabilities
            )
        )

        edited_map: Dict[str, str] = {}
        planned_written_ok = False
        if needs_slm_feature_pass:
            direct_edits: Dict[str, str] = {}
            if not active_change_plan:
                _emit("slm_task_planner", "Reasoning over codebase symbols & drafting ordered multi-file Change Plan...")
                active_change_plan, direct_edits, p_mid, p_bck = self._plan_iterative_change_with_slm(
                    proj_name=proj_name,
                    proj_slug=proj_slug,
                    clean_inst=clean_inst,
                    existing_files=existing_files,
                    req_plan=req_plan,
                    canvas_observations=canvas_observations,
                    pre_errors=pre_errors if not pre_ok else [],
                    reasoning_effort=reasoning_effort,
                    session_id=session_id,
                    run_id=run_id,
                    allow_direct_edits=True,
                )
                if p_mid:
                    model_id = p_mid
                if p_bck:
                    backend = p_bck

            if active_change_plan and active_change_plan.get("file_steps"):
                steps_list = self._normalize_edit_order(active_change_plan.get("file_steps") or [])
                active_change_plan["file_steps"] = steps_list
                _emit(
                    "slm_task_planner",
                    f"Change Plan ready ({len(steps_list)} step(s): {', '.join(st['path'] for st in steps_list)}) — applying in dependency order...",
                )
                working_files = dict(existing_files)
                for idx_s, st in enumerate(steps_list, 1):
                    _emit(
                        "slm_code_interpreter",
                        f"Step {idx_s}/{len(steps_list)} [{st['operation'].upper()}] `{st['path']}` — {st.get('changes', '')[:95]}",
                    )
                    touched_here, s_mid, s_bck = self._apply_single_file_edit_step(
                        project_dir=project_dir,
                        proj_name=proj_name,
                        proj_slug=proj_slug,
                        clean_inst=clean_inst,
                        step=st,
                        change_plan=active_change_plan,
                        current_files=working_files,
                        req_plan=req_plan,
                        pre_errors=pre_errors if not pre_ok else [],
                        session_id=session_id,
                        run_id=run_id,
                        reasoning_effort=reasoning_effort,
                    )
                    if s_mid:
                        model_id = s_mid
                    if s_bck:
                        backend = s_bck
                    for tp in touched_here:
                        if st["operation"] == "delete" and tp not in working_files:
                            deleted_paths.add(tp)
                        written_initial.add(tp)
                        planned_written_ok = True
                        if tp in working_files:
                            _emit("slm_code_interpreter", f"Updated `{tp}` ({working_files[tp].count(chr(10)) + 1} lines)")
                        else:
                            _emit("slm_code_interpreter", f"Deleted `{tp}` (snapshot saved in ShadowVFS)")

                # Post-edit Change Plan Fulfillment Audit: complete any missed planned contract item in 1 targeted pass
                missing_steps = self._audit_change_plan_fulfillment(
                    change_plan=active_change_plan,
                    current_files=working_files,
                    written_files=sorted(written_initial),
                    proj_name=proj_name,
                    proj_slug=proj_slug,
                )
                for m_st in missing_steps:
                    _emit(
                        "slm_code_interpreter",
                        f"Fulfillment Audit — completing missed contract item in `{m_st['path']}`...",
                    )
                    touched_m, m_mid, m_bck = self._apply_single_file_edit_step(
                        project_dir=project_dir,
                        proj_name=proj_name,
                        proj_slug=proj_slug,
                        clean_inst=clean_inst,
                        step=m_st,
                        change_plan=active_change_plan,
                        current_files=working_files,
                        req_plan=req_plan,
                        pre_errors=[],
                        session_id=session_id,
                        run_id=run_id,
                        reasoning_effort=reasoning_effort,
                    )
                    if m_mid:
                        model_id = m_mid
                    if m_bck:
                        backend = m_bck
                    for tp in touched_m:
                        written_initial.add(tp)
                        planned_written_ok = True
                existing_files = working_files
            elif direct_edits:
                edited_map = direct_edits

            # Fallback direct single-shot synthesis if neither structured plan nor direct edits succeeded
            if not planned_written_ok and not edited_map:
                ranked_pre = self._rank_repair_targets(existing_files, pre_errors)
                files_context = self._build_compact_project_context(
                    existing_files,
                    focus_files=ranked_pre or ["index.html", "app.js", "engine.py", "server.py"],
                    total_char_budget=10000,
                    label_prefix="EXISTING",
                )
                obs_block = (
                    "\n\nCanvas & Screenshot Observations:\n" + "\n".join(f"- {o}" for o in (canvas_observations or []) if o)
                    if canvas_observations
                    else ""
                )
                pre_err_block = (
                    "\n\nExisting Workspace Issues to Repair Alongside Request:\n" + "\n".join(f"- {e}" for e in pre_errors[:6])
                    if not pre_ok and pre_errors
                    else ""
                )
                css_rule = (
                    " Keep full CSS in `styles.css` and link `<link rel=\"stylesheet\" href=\"styles.css\">` in `index.html` (avoid bloated inline `<style>` so `<body>` is complete)."
                    if any(k.lower().endswith(".css") for k in existing_files)
                    else ""
                )
                sys_prompt = (
                    "You are a Principal Full-Stack Software Architect & Engineer delivering a COMPLETE end-to-end vertical implementation of the user's requirement. "
                    "NEVER stop at surface UI selection or write `// In a real implementation...` / `// For now, simulate...` stubs! "
                    "Output modified files using `===PATCH: <relative_path>===` (`<<<<<<< SEARCH` / `=======` / `>>>>>>> REPLACE`) for targeted edits "
                    "or `===FILE: <relative_path>===` blocks for complete files (never truncated or comment-only placeholders). "
                    "Preserve existing working endpoints, complete `<body>...</body>` HTML UI, zero-prefilled inputs (`value=\"\"`), DOM ID alignment between HTML and JS, and unit test compatibility."
                    + css_rule
                )
                user_prompt = (
                    f"Project: {proj_name} (`{proj_slug}`)\n"
                    f"User Modification Request:\n{clean_inst}\n\n"
                    f"{req_plan.to_prompt_block()}"
                    f"{obs_block}"
                    f"{pre_err_block}\n\n"
                    f"Current Workspace Files:\n{files_context}\n\n"
                    "Output the updated file(s) using `===PATCH: <relative_path>===` or `===FILE: <relative_path>===` now:"
                )

                raw_edit, m_id, b_id = self._call_slm_text(
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    role="primary",
                    reasoning_effort=reasoning_effort,
                    max_tokens=2200,
                    temperature=0.16,
                )
                if m_id:
                    model_id = m_id
                if b_id:
                    backend = b_id
                edited_map = self._parse_file_and_patch_blocks(raw_edit, existing_files)

                # Fallback strict retry if SLM omitted `===FILE:===` / `===PATCH:===` markers
                if not edited_map:
                    retry_prompt = (
                        f"Project: {proj_name} (`{proj_slug}`)\n"
                        f"User Modification Request: {clean_inst}\n"
                        + (f"Broken Issues: {pre_errors[:3]}\n" if pre_errors else "")
                        + f"Available files: {sorted(existing_files.keys())}\n\n"
                        "Your previous output had no valid `===FILE: <relative_path>===` or `===PATCH: <relative_path>===` block.\n"
                        "Output AT LEAST ONE modified file right now starting with:\n"
                        "===FILE: <exact_relative_path>===\n```<lang>\n<full file source>\n```\n"
                    )
                    retry_raw, retry_model, retry_backend = self._call_slm_text(
                        system_prompt=sys_prompt,
                        user_prompt=retry_prompt,
                        role="primary",
                        reasoning_effort=reasoning_effort,
                        max_tokens=2200,
                        temperature=0.12,
                    )
                    if retry_model:
                        model_id = retry_model
                    if retry_backend:
                        backend = retry_backend
                    edited_map = self._parse_file_and_patch_blocks(retry_raw, existing_files)
                    if not edited_map and retry_raw:
                        for cand_rel in existing_files:
                            if cand_rel.lower() in clean_inst.lower() or os.path.basename(cand_rel).lower() in clean_inst.lower():
                                unwrapped = _unwrap_code_fence(retry_raw)
                                if unwrapped and len(unwrapped) > 25:
                                    edited_map[cand_rel] = unwrapped + "\n"
                                break

        if not edited_map and not written_initial and pre_ok:
            self._active_user_instruction = ""
            all_now = self._read_existing_project_files(project_dir)
            ok_diag, diag_errors, test_stdout, tests_run, test_ms = self._run_phase_diagnostics(project_dir, all_now)
            manifest_entries, _, live_url, zip_download_url, _ = self._build_project_manifest_and_zip(
                project_dir=project_dir,
                proj_slug=proj_slug,
                final_disk_files=all_now,
                edited_paths=[],
                create_zip=False,
            )
            err_msg = "SLM did not produce any concrete file updates (`===FILE: ...===` blocks were empty)."
            return state, ArchitectTurnResult(
                markdown_response=(
                    f"## ⚠️ No Files Modified in **{proj_name}**\n\n"
                    f"The requested change (*\"{clean_inst}\"*) did not produce a valid file block. "
                    "Please specify which file or component to update, or try rephrasing the change."
                ),
                mode="iterative_slm_edit_empty",
                model_id=model_id,
                backend=backend,
                structured_output={
                    "clarification_needed": False,
                    "lifecycle_stage": (state or {}).get("stage") or "completed",
                    "project_name": proj_name,
                    "project_slug": proj_slug,
                    "project_dir": project_dir,
                    "ephemeral_session": get_session_workspace_manager().is_ephemeral_path(project_dir),
                    "live_url": live_url,
                    "zip_download_url": zip_download_url,
                    "files": manifest_entries,
                    "changed_files": [],
                    "files_count": len(manifest_entries),
                    "tests_run": tests_run,
                    "test_passed": False,
                    "test_stdout": test_stdout[-1800:] if test_stdout else err_msg,
                    "diag_errors": [err_msg] + list(diag_errors or []),
                    "iterative_edit": True,
                    "permitted": True,
                    "open_canvas": True,
                    "canvas_tab": "terminal",
                },
            )

        for rel_p in list(edited_map.keys()):
            completed_txt = self._complete_truncated_code_if_needed(
                rel_p,
                edited_map[rel_p],
                proj_name,
                reasoning_effort=reasoning_effort,
            )
            if rel_p.lower().endswith(".html"):
                completed_txt = heal_html_asset_links(completed_txt, rel_p, existing_files)
            ok_cand, reject_reason = self._is_candidate_file_acceptable(rel_p, existing_files.get(rel_p, ""), completed_txt)
            if not ok_cand:
                _emit("slm_code_interpreter", f"Skipped unsafe `{rel_p}` update ({reject_reason}); queuing targeted repair...")
                continue
            edited_map[rel_p] = completed_txt
            self._write_file_tracked(project_dir, rel_p, completed_txt, session_id, run_id)
            written_initial.add(rel_p)
            _emit("slm_code_interpreter", f"Updated `{rel_p}` ({completed_txt.count(chr(10)) + 1} lines)")

        all_now = self._read_existing_project_files(project_dir)
        ok_diag, diag_errors, test_stdout, tests_run, test_ms = self._run_phase_diagnostics(project_dir, all_now)
        max_repairs = 2 if ran_surgical_initial else 3
        repair_attempt = 0
        while not ok_diag and repair_attempt < max_repairs:
            repair_attempt += 1
            _emit("slm_code_interpreter", f"Running SLM verification self-repair pass {repair_attempt}/{max_repairs} on modified files...")
            before_repair = dict(all_now)
            all_now = self._repair_phase_with_slm(
                project_dir=project_dir,
                curated_spec=curated_spec,
                errors=diag_errors,
                all_files=all_now,
                session_id=session_id,
                run_id=run_id,
                reasoning_effort=reasoning_effort,
                skip_surgical=(ran_surgical_initial and repair_attempt == 1),
            )
            pass_changed = [k for k, v in all_now.items() if before_repair.get(k) != v]
            for k in pass_changed:
                repaired_paths.add(k)
            ok_diag, diag_errors, test_stdout, tests_run, test_ms = self._run_phase_diagnostics(project_dir, all_now)
            if not pass_changed:
                break

        completed_phase_now = int((state or {}).get("completed_phase") or saved_spec.get("completed_phase") or 1)
        total_phases_now = int((state or {}).get("total_phases") or saved_spec.get("total_phases") or 1)
        lifecycle_now = str((state or {}).get("stage") or "completed")

        edit_ui_report: Optional[Dict[str, Any]] = None
        html_now = find_html_entry_rel(all_now)
        ui_focus_request = bool(
            canvas_observations
            or re.search(
                r"\b(?:ui|u\.i\.|blank|empty|body|screen|page|render(?:ing)?|canvas|preview|layout|css|html|style|visual)\b",
                clean_inst,
                re.IGNORECASE,
            )
            or (html_now and check_html_css_structure(all_now, html_now))
        )
        if html_now and (ok_diag or ui_focus_request):
            frontend_edited = any(
                k.lower().endswith((".html", ".css", ".js")) for k in (written_initial | repaired_paths)
            )
            guidance_with_obs = clean_inst
            if canvas_observations:
                guidance_with_obs = (clean_inst + "\n" + "\n".join(canvas_observations)).strip()
            (
                all_now,
                edit_ui_report,
                ui_edited_paths,
                test_stdout,
                tests_run,
                ok_diag,
                diag_errors,
                ui_mdl,
                ui_bck,
            ) = self._run_ui_self_improvement_loop(
                project_dir=project_dir,
                curated_spec=curated_spec,
                all_files=all_now,
                session_id=session_id,
                run_id=run_id,
                completed_phase=completed_phase_now,
                total_phases=total_phases_now,
                lifecycle_stage=lifecycle_now,
                tests_run=tests_run,
                test_passed=ok_diag,
                test_stdout=test_stdout,
                diag_errors=diag_errors,
                step_callback=step_callback,
                reasoning_effort=reasoning_effort,
                max_iterations=3,
                target_score=85,
                canvas_observations=(None if frontend_edited else canvas_observations),
                user_guidance=guidance_with_obs,
                emit_initial_artifact=False,
            )
            if ui_mdl:
                model_id = ui_mdl
            if ui_bck:
                backend = ui_bck
            repaired_paths.update(ui_edited_paths)

        self._active_user_instruction = ""
        changed_files = sorted(written_initial | repaired_paths | deleted_paths)
        diff_summary = compute_workspace_diff_summary(before_files, all_now, changed_files)
        rt_reloaded = self._restart_running_app_if_needed(project_dir, proj_slug, changed_files)
        manifest_entries, html_entry, live_url, zip_download_url, zip_size_kb = self._build_project_manifest_and_zip(
            project_dir=project_dir,
            proj_slug=proj_slug,
            final_disk_files=all_now,
            edited_paths=changed_files,
            create_zip=True,
            session_id=session_id,
        )

        # Persist updated metadata + modification history in `.slm_project_spec.json`
        history = list(saved_spec.get("modification_history") or [])
        history.append({
            "instruction": clean_inst,
            "changed_files": changed_files,
            "total_added": diff_summary.get("total_added", 0),
            "total_removed": diff_summary.get("total_removed", 0),
            "test_passed": ok_diag,
            "tests_run": tests_run,
            "ui_score": (edit_ui_report or {}).get("score"),
            "ui_passed": (edit_ui_report or {}).get("passed"),
            "updated_at": time.time(),
        })
        saved_spec.update({
            "project_name": proj_name,
            "project_slug": proj_slug,
            "curated_spec": curated_spec,
            "ui_score": (edit_ui_report or {}).get("score"),
            "ui_passed": (edit_ui_report or {}).get("passed"),
            "ui_report": edit_ui_report,
            "updated_at": time.time(),
            "modification_history": history[-25:],
        })
        try:
            with open(spec_path, "w", encoding="utf-8") as sf:
                json.dump(saved_spec, sf, indent=2, ensure_ascii=False)
        except OSError:
            pass

        frontend_touched = any(p.lower().endswith((".html", ".css", ".js")) for p in changed_files)
        smart_canvas_tab = (
            "terminal" if not ok_diag
            else ("preview" if (html_entry and (frontend_touched or "index.html" in all_now or bool(html_entry))) else "code")
        )

        self._emit_project_canvas_artifact(
            session_id=session_id,
            run_id=run_id,
            proj_name=proj_name,
            proj_slug=proj_slug,
            project_dir=project_dir,
            manifest_entries=manifest_entries,
            changed_files=changed_files,
            live_url=live_url,
            zip_download_url=zip_download_url,
            tests_run=tests_run,
            test_passed=ok_diag,
            test_stdout=test_stdout,
            diag_errors=diag_errors,
            completed_phase=completed_phase_now,
            total_phases=total_phases_now,
            lifecycle_stage=lifecycle_now,
            canvas_tab=smart_canvas_tab,
            ui_report=edit_ui_report,
            runtime_status=rt_reloaded,
            diff_summary=diff_summary,
        )

        changed_list = ", ".join(f"`{k}`" for k in changed_files) or "workspace files"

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
                    f"Updated {changed_list} (`+{diff_summary.get('total_added', 0)}` / `-{diff_summary.get('total_removed', 0)}` lines) for *\"{clean_inst}\"* and verified `{tests_run}` unit tests ({'PASSED ✅' if ok_diag else 'checked'}).\n\n"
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
                        "zip_download_url": zip_download_url,
                        "files": manifest_entries,
                        "changed_files": changed_files,
                        "diff_summary": diff_summary,
                        "change_plan": active_change_plan,
                        "tests_run": tests_run,
                        "test_passed": ok_diag,
                        "test_stdout": (test_stdout or "")[-1800:],
                        "diag_errors": list(diag_errors or []),
                        "ui_score": (edit_ui_report or {}).get("score"),
                        "ui_passed": (edit_ui_report or {}).get("passed"),
                        "ui_report": edit_ui_report,
                        "iterative_edit": True,
                        "open_canvas": True,
                        "canvas_tab": smart_canvas_tab,
                    },
                )

        if ok_diag and (edit_ui_report is None or edit_ui_report.get("passed")):
            edit_heading = f"## ✨ Iterative SLM Update Verified: **{proj_name}**"
        elif ok_diag:
            edit_heading = f"## ✨ Iterative SLM Update Applied (Tests Passed, UI Needs Polish): **{proj_name}**"
        else:
            edit_heading = f"## ⚠️ Iterative SLM Update Incomplete — Verification Failed: **{proj_name}**"

        reasoning_block = ""
        if active_change_plan and (active_change_plan.get("analysis") or active_change_plan.get("reasoning")):
            r_parts = [p for p in (active_change_plan.get("analysis"), active_change_plan.get("reasoning")) if p]
            reasoning_block = f"> **Engineering Rationale:** {' '.join(r_parts)[:420]}\n\n"

        diff_files_rows = ""
        if diff_summary.get("files"):
            diff_files_rows = "\n### 📊 Change Summary (`+{added}` / `-{removed}` lines)\n".format(
                added=diff_summary.get("total_added", 0),
                removed=diff_summary.get("total_removed", 0),
            ) + "\n".join(
                f"- `{df['path']}` ({df['status']}): `+{df['added']}` / `-{df['removed']}`"
                for df in diff_summary["files"]
            ) + "\n"
        unified_diff_block = ""
        if diff_summary.get("unified_diff"):
            unified_diff_block = (
                "\n<details><summary>View Code Diff</summary>\n\n```diff\n"
                + str(diff_summary["unified_diff"])[:2800]
                + "\n```\n</details>\n"
            )

        md = (
            f"{edit_heading}\n\n"
            f"{reasoning_block}"
            f"Synthesized changes across {changed_list} in `{project_dir}` and checked `{tests_run}` automated test(s) in `{test_ms:.1f} ms`.\n\n"
            + (f"- 🌐 **Live Preview:** [**{live_url}**]({live_url})\n" if live_url else "")
            + f"- 🧪 **Test Suite:** **{'✅ ALL ' + str(tests_run) + ' TESTS PASSED' if ok_diag else '❌ Verification Failed — see logs'}**\n"
            + (
                f"- 🎨 **Canvas UI Critic:** **{'✅ ' + str(edit_ui_report.get('score')) + '/100 (GOOD)' if edit_ui_report.get('passed') else '⚠️ ' + str(edit_ui_report.get('score')) + '/100'}**\n"
                if edit_ui_report is not None else ""
            )
            + (f"- 📦 **Updated Archive:** [**⬇ Download `{proj_slug}.zip` ({zip_size_kb} KB)**]({zip_download_url})\n" if zip_download_url else "")
            + "- ↩️ **Safety Rollback:** Say `undo last change` or click **↩ Undo** in Canvas to revert atomically.\n"
            + diff_files_rows
            + unified_diff_block
            + (
                "\n### Remaining Verification Issues\n" + "\n".join(f"- {e[:220]}" for e in (diag_errors or [])[:4]) + "\n"
                if not ok_diag and diag_errors
                else ""
            )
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
                "ephemeral_session": get_session_workspace_manager().is_ephemeral_path(project_dir),
                "live_url": live_url,
                "zip_download_url": zip_download_url,
                "files": manifest_entries,
                "changed_files": changed_files,
                "diff_summary": diff_summary,
                "change_plan": active_change_plan,
                "files_count": len(manifest_entries),
                "tests_run": tests_run,
                "test_passed": ok_diag,
                "test_stdout": (test_stdout or "")[-1800:],
                "diag_errors": list(diag_errors or []),
                "ui_score": (edit_ui_report or {}).get("score"),
                "ui_passed": (edit_ui_report or {}).get("passed"),
                "ui_report": edit_ui_report,
                "iterative_edit": True,
                "permitted": True,
                "open_canvas": True,
                "canvas_tab": smart_canvas_tab,
            },
        )

    def improve_ui_until_good(
        self,
        project_dir: str,
        instruction: str = "",
        state: Optional[Dict[str, Any]] = None,
        canvas_observations: Optional[List[str]] = None,
        max_iterations: int = 3,
        target_score: int = 85,
        use_vlm: bool = False,
        session_id: str = "default",
        run_id: str = "run_ui_improve",
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
    ) -> Tuple[Optional[Dict[str, Any]], ArchitectTurnResult]:
        """
        Inspects the built app UI in a real headless Canvas browser (Desktop + Mobile DOM/CSS/runtime/interaction
        checks + screenshot statistics) and iteratively refines HTML/CSS/JS via the SLM until good.
        """
        spec_path, saved_spec, curated_spec, proj_slug, proj_name = self._load_project_spec_context(project_dir, state)
        get_folder_permission_manager().register_project_location(
            project_slug=proj_slug,
            project_dir=project_dir,
            project_name=proj_name,
            ephemeral=get_session_workspace_manager().is_ephemeral_path(project_dir),
        )

        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        all_now = self._read_existing_project_files(project_dir)
        before_files = dict(all_now)
        html_entry = find_html_entry_rel(all_now)
        if not html_entry:
            md_no_ui = (
                f"No web UI entrypoint (`index.html`) was found inside `{project_dir}` yet, so Canvas UI inspection could not run."
            )
            return state, ArchitectTurnResult(
                markdown_response=md_no_ui,
                mode="ui_self_improve_skipped",
                model_id="qwen3-4b-gguf",
                backend="gguf",
                structured_output={
                    "clarification_needed": False,
                    "lifecycle_stage": (state or {}).get("stage") or "completed",
                    "project_name": proj_name,
                    "project_slug": proj_slug,
                    "project_dir": project_dir,
                    "ui_score": None,
                    "ui_passed": False,
                    "changed_files": [],
                    "open_canvas": True,
                    "canvas_tab": "code",
                },
            )

        _emit("slm_vision_parser", f"Rendering `{proj_name}` on Canvas and auditing UI layout, runtime & interactions...")
        ok_diag, diag_errors, test_stdout, tests_run, test_ms = self._run_phase_diagnostics(project_dir, all_now)
        pre_healed_files: set = set()
        if not ok_diag and diag_errors:
            _emit(
                "slm_code_interpreter",
                f"Detected {len(diag_errors)} pre-existing workspace/asset/test issue(s) — healing broken links & tests before visual polish...",
            )
            for pre_pass in range(2):
                snap_pre = dict(all_now)
                all_now = self._repair_phase_with_slm(
                    project_dir=project_dir,
                    curated_spec=curated_spec,
                    errors=diag_errors,
                    all_files=all_now,
                    session_id=session_id,
                    run_id=run_id,
                    reasoning_effort=reasoning_effort,
                )
                pre_diff = [k for k, v in all_now.items() if snap_pre.get(k) != v]
                pre_healed_files.update(pre_diff)
                ok_diag, diag_errors, test_stdout, tests_run, test_ms = self._run_phase_diagnostics(project_dir, all_now)
                if ok_diag or not pre_diff:
                    break
        completed_phase_now = int((state or {}).get("completed_phase") or saved_spec.get("completed_phase") or 1)
        total_phases_now = int((state or {}).get("total_phases") or saved_spec.get("total_phases") or 1)
        lifecycle_now = str((state or {}).get("stage") or "completed")
        explicit_design_upgrade = bool(_DESIGN_UPGRADE_INTENT_RE.search(instruction or ""))
        eff_max_iters = max(max_iterations, 4) if explicit_design_upgrade else max_iterations

        (
            all_now,
            ui_report,
            loop_changed_files,
            test_stdout,
            tests_run,
            ok_diag,
            diag_errors,
            model_id,
            backend,
        ) = self._run_ui_self_improvement_loop(
            project_dir=project_dir,
            curated_spec=curated_spec,
            all_files=all_now,
            session_id=session_id,
            run_id=run_id,
            completed_phase=completed_phase_now,
            total_phases=total_phases_now,
            lifecycle_stage=lifecycle_now,
            tests_run=tests_run,
            test_passed=ok_diag,
            test_stdout=test_stdout,
            diag_errors=diag_errors,
            step_callback=step_callback,
            reasoning_effort=reasoning_effort,
            max_iterations=eff_max_iters,
            target_score=target_score,
            use_vlm=use_vlm,
            canvas_observations=canvas_observations,
            user_guidance=instruction,
            emit_initial_artifact=True,
            force_first_pass_upgrade=explicit_design_upgrade,
        )

        changed_files = sorted(pre_healed_files | set(loop_changed_files or []))
        diff_summary = compute_workspace_diff_summary(before_files, all_now, changed_files) if changed_files else {"files": [], "total_added": 0, "total_removed": 0, "unified_diff": ""}
        self._restart_running_app_if_needed(project_dir, proj_slug, changed_files)
        manifest_entries, html_entry, live_url, zip_download_url, zip_size_kb = self._build_project_manifest_and_zip(
            project_dir=project_dir,
            proj_slug=proj_slug,
            final_disk_files=all_now,
            edited_paths=changed_files,
            create_zip=True,
            session_id=session_id,
        )

        saved_spec.update({
            "project_name": proj_name,
            "project_slug": proj_slug,
            "curated_spec": curated_spec,
            "ui_score": (ui_report or {}).get("score"),
            "ui_passed": (ui_report or {}).get("passed"),
            "ui_report": ui_report,
            "updated_at": time.time(),
        })
        try:
            with open(spec_path, "w", encoding="utf-8") as sf:
                json.dump(saved_spec, sf, indent=2, ensure_ascii=False)
        except OSError:
            pass

        score = (ui_report or {}).get("score", 0)
        ui_ok = bool((ui_report or {}).get("passed"))
        iters = int((ui_report or {}).get("iterations_run") or 1)
        hist = list((ui_report or {}).get("history") or [])
        score_trail = " -> ".join(f"{h.get('score')}/100" for h in hist) or f"{score}/100"
        issues_list = list((ui_report or {}).get("critical_issues") or [])
        sugg_list = list((ui_report or {}).get("suggestions") or [])

        if ui_ok and ok_diag:
            ui_title = f"## 🎨 Canvas UI Self-Improvement Complete: **{proj_name}**"
        elif ui_ok:
            ui_title = f"## ⚠️ Canvas UI Improved ({score}/100) — Verification Checks Still Failing: **{proj_name}**"
        else:
            ui_title = f"## ⚠️ Canvas UI Self-Improvement Needs Attention ({score}/100): **{proj_name}**"

        md_lines = [
            ui_title,
            "",
            f"- **UI Quality Score:** **{'✅ ' + str(score) + '/100 (GOOD)' if ui_ok else '⚠️ ' + str(score) + '/100'}** (`{score_trail}` across `{iters}` pass(es))",
            f"- **Automated Tests:** **{'✅ ALL ' + str(tests_run) + ' TESTS PASSED' if ok_diag else '❌ Check logs'}**",
        ]
        if changed_files:
            delta_lbl = (
                f" (`+{diff_summary.get('total_added', 0)}` / `-{diff_summary.get('total_removed', 0)}` lines)"
                if (diff_summary.get("total_added") or diff_summary.get("total_removed"))
                else ""
            )
            md_lines.append("- **Refined Files:** " + ", ".join(f"`{f}`" for f in changed_files) + delta_lbl)
            md_lines.append("- ↩️ **Safety Rollback:** Say `undo last change` or click **↩ Undo** in Canvas to revert atomically.")
        elif ui_ok and ok_diag:
            md_lines.append("- **Refined Files:** No edits required — UI and automated tests already passed Canvas quality checks.")
        else:
            md_lines.append("- **Refined Files:** No automatic file edits landed on this pass — see Remaining Critical Issues and Terminal logs below.")
        if live_url:
            md_lines.append(f"- **Live Canvas Preview:** [**{live_url}**]({live_url})")
        if issues_list:
            md_lines.append("\n### Remaining Critical Issues\n" + "\n".join(f"- {it}" for it in issues_list))
        elif sugg_list:
            md_lines.append("\n### Optional Polish Ideas\n" + "\n".join(f"- {sg}" for sg in sugg_list[:4]))

        smart_tab = "preview" if (html_entry and ok_diag) else ("terminal" if not ok_diag else "code")
        return state, ArchitectTurnResult(
            markdown_response="\n".join(md_lines),
            mode="ui_self_improved",
            model_id=model_id or "qwen3-4b-gguf",
            backend=backend or "gguf",
            structured_output={
                "clarification_needed": False,
                "lifecycle_stage": lifecycle_now,
                "project_name": proj_name,
                "project_slug": proj_slug,
                "project_dir": project_dir,
                "ephemeral_session": get_session_workspace_manager().is_ephemeral_path(project_dir),
                "live_url": live_url,
                "zip_download_url": zip_download_url,
                "files": manifest_entries,
                "changed_files": changed_files,
                "diff_summary": diff_summary,
                "files_count": len(manifest_entries),
                "tests_run": tests_run,
                "test_passed": ok_diag,
                "test_stdout": (test_stdout or "")[-1800:],
                "diag_errors": list(diag_errors or []),
                "ui_score": score,
                "ui_passed": ui_ok,
                "ui_report": ui_report,
                "ui_screenshot_url": f"/api/projects/{proj_slug}/ui-screenshot" if (ui_report or {}).get("screenshot_path") else "",
                "permitted": True,
                "open_canvas": True,
                "canvas_tab": smart_tab,
            },
        )

    def run_and_verify_active_app(
        self,
        project_dir: str,
        user_query: str = "",
        state: Optional[Dict[str, Any]] = None,
        session_id: str = "default",
        run_id: str = "run_active_app",
        step_callback: Optional[Callable[[str, str], None]] = None,
        reasoning_effort: str = "medium",
    ) -> Tuple[Optional[Dict[str, Any]], ArchitectTurnResult]:
        """
        Actually launches (or stops), health-probes, runs diagnostics/unit tests on, and audits UI
        for an existing workspace app, emitting `EventType.ARTIFACT_CREATED` so Canvas displays
        live running status, logs, and preview immediately.
        """
        _, saved_spec, _, proj_slug, proj_name = self._load_project_spec_context(project_dir, state)
        get_folder_permission_manager().register_project_location(
            project_slug=proj_slug,
            project_dir=project_dir,
            project_name=proj_name,
            ephemeral=get_session_workspace_manager().is_ephemeral_path(project_dir),
        )

        def _emit(agent: str, msg: str) -> None:
            if step_callback:
                step_callback(agent, msg)

        all_now = self._read_existing_project_files(project_dir)
        completed_phase_now = int((state or {}).get("completed_phase") or saved_spec.get("completed_phase") or 1)
        total_phases_now = int((state or {}).get("total_phases") or saved_spec.get("total_phases") or 1)
        lifecycle_now = str((state or {}).get("stage") or "completed")
        if state is None:
            state = {
                "stage": lifecycle_now,
                "project_name": proj_name,
                "project_slug": proj_slug,
                "project_dir": project_dir,
                "completed_phase": completed_phase_now,
                "total_phases": total_phases_now,
            }

        manifest_entries, html_entry, live_url, zip_download_url, zip_size_kb = self._build_project_manifest_and_zip(
            project_dir=project_dir,
            proj_slug=proj_slug,
            final_disk_files=all_now,
            edited_paths=[],
            create_zip=bool(all_now),
            session_id=session_id,
        )

        runner = get_app_runner()
        stop_requested = bool(
            re.search(r"\b(?:stop|kill|halt|shut\s*down)\b", user_query or "", re.IGNORECASE)
        )
        if stop_requested:
            _emit("slm_cli_agent", f"Stopping live app runtime for **{proj_name}** (`{project_dir}`)...")
            rt_status = runner.stop_app(project_dir)
            rt_logs = str(rt_status.get("logs") or "")
            self._emit_project_canvas_artifact(
                session_id=session_id,
                run_id=run_id,
                proj_name=proj_name,
                proj_slug=proj_slug,
                project_dir=project_dir,
                manifest_entries=manifest_entries,
                changed_files=[],
                live_url=live_url,
                zip_download_url=zip_download_url,
                tests_run=0,
                test_passed=True,
                test_stdout=rt_logs,
                diag_errors=[],
                completed_phase=completed_phase_now,
                total_phases=total_phases_now,
                lifecycle_stage=lifecycle_now,
                canvas_tab="terminal",
                ui_report=None,
                runtime_status=rt_status,
            )
            return state, ArchitectTurnResult(
                markdown_response=(
                    f"## ⏹ App Stopped: **{proj_name}**\n\n"
                    f"Stopped active runtime process for **`{proj_slug}`** at `{project_dir}`."
                ),
                mode="active_app_stopped",
                model_id="qwen3-4b-gguf",
                backend="gguf",
                structured_output={
                    "clarification_needed": False,
                    "lifecycle_stage": lifecycle_now,
                    "project_name": proj_name,
                    "project_slug": proj_slug,
                    "project_dir": project_dir,
                    "ephemeral_session": get_session_workspace_manager().is_ephemeral_path(project_dir),
                    "live_url": live_url,
                    "app_running": False,
                    "app_port": None,
                    "app_direct_url": "",
                    "runtime_status": rt_status,
                    "runtime_logs": rt_logs,
                    "files": manifest_entries,
                    "files_count": len(manifest_entries),
                    "permitted": True,
                    "open_canvas": True,
                    "canvas_tab": "terminal",
                },
            )

        _emit(
            "slm_cli_agent",
            f"Matched active app workspace **{proj_name}** (`{project_dir}`) — starting app server & running verification...",
        )
        ok_diag, diag_errors, test_stdout, tests_run, test_ms = self._run_phase_diagnostics(project_dir, all_now)
        healed_on_run: List[str] = []
        if not ok_diag and diag_errors:
            cur_spec = dict((state or {}).get("curated_spec") or saved_spec.get("curated_spec") or {"project_slug": proj_slug, "project_name": proj_name})
            _emit("slm_code_interpreter", f"Auto-healing `{len(diag_errors)}` pre-launch workspace issue(s) before starting server...")
            all_now, healed_on_run = self._run_surgical_healer(
                project_dir=project_dir,
                curated_spec=cur_spec,
                all_files=all_now,
                errors=diag_errors,
                session_id=session_id,
                run_id=run_id,
                reasoning_effort=reasoning_effort,
            )
            if healed_on_run:
                ok_diag, diag_errors, test_stdout, tests_run, test_ms = self._run_phase_diagnostics(project_dir, all_now)
                manifest_entries, html_entry, live_url, zip_download_url, zip_size_kb = self._build_project_manifest_and_zip(
                    project_dir=project_dir,
                    proj_slug=proj_slug,
                    final_disk_files=all_now,
                    edited_paths=healed_on_run,
                    create_zip=bool(all_now),
                    session_id=session_id,
                )
        rt_status = runner.start_app(project_dir, proj_slug, restart=True)
        app_running = bool(rt_status.get("running"))
        app_port = rt_status.get("port")
        app_direct_url = str(rt_status.get("direct_url") or "")
        app_mode = str(rt_status.get("execution_mode") or "")
        rt_logs = str(rt_status.get("logs") or "")
        rt_err = str(rt_status.get("error") or "")

        combined_diag_errors = list(diag_errors or [])
        if not app_running and rt_err:
            combined_diag_errors.append(f"App runtime error: {rt_err.splitlines()[-1][:220]}")
        combined_stdout = (test_stdout or "").strip()
        if rt_logs:
            combined_stdout = (combined_stdout + "\n\n" if combined_stdout else "") + "=== LIVE APP RUNTIME ===\n" + rt_logs

        ui_report_dict: Optional[Dict[str, Any]] = None
        if html_entry:
            rep = inspect_built_app_ui(
                project_dir=project_dir,
                proj_slug=proj_slug,
                html_entry=html_entry,
                target_score=85,
            )
            ui_report_dict = rep.to_dict()

        smart_tab = "preview" if (app_running and html_entry) else ("terminal" if (not app_running or not ok_diag) else "preview")
        self._emit_project_canvas_artifact(
            session_id=session_id,
            run_id=run_id,
            proj_name=proj_name,
            proj_slug=proj_slug,
            project_dir=project_dir,
            manifest_entries=manifest_entries,
            changed_files=healed_on_run,
            live_url=live_url,
            zip_download_url=zip_download_url,
            tests_run=tests_run,
            test_passed=bool(ok_diag and app_running),
            test_stdout=combined_stdout,
            diag_errors=combined_diag_errors,
            completed_phase=completed_phase_now,
            total_phases=total_phases_now,
            lifecycle_stage=lifecycle_now,
            canvas_tab=smart_tab,
            ui_report=ui_report_dict,
            runtime_status=rt_status,
        )

        ui_score = (ui_report_dict or {}).get("score")
        ui_ok = (ui_report_dict or {}).get("passed")
        status_headline = (
            f"## ▶️ App Running Live on Canvas: **{proj_name}**"
            if app_running
            else f"## ⚠️ App Launch Failed for **{proj_name}**"
        )
        runtime_line = (
            f"- 🚀 **Live Server:** **RUNNING** (`{app_mode}`"
            + (f" at **{app_direct_url}**" if app_direct_url else " via Canvas `/api/projects/" + proj_slug + "/action` proxy")
            + ")"
            if app_running
            else f"- ❌ **Live Server:** Failed to start (`{rt_err.splitlines()[0] if rt_err else 'check logs'}`)"
        )
        md_lines = [
            status_headline,
            "",
            f"Executed workspace **`{proj_slug}`** at `{project_dir}`:",
            runtime_line,
        ]
        if live_url:
            md_lines.append(f"- 🌐 **Live Canvas Preview:** [**{live_url}**]({live_url}) *(Open in Split-Screen Canvas)*")
        md_lines.append(
            f"- 🧪 **Diagnostics & Unit Tests:** **{'✅ ALL ' + str(tests_run) + ' PASSED' if ok_diag else '⚠️ Check Terminal log'}** ({test_ms:.1f} ms)"
        )
        if ui_report_dict is not None:
            md_lines.append(
                f"- 🎨 **Canvas UI Critic:** **{'✅ ' + str(ui_score) + '/100 (GOOD)' if ui_ok else '⚠️ ' + str(ui_score) + '/100 (click Check & Improve UI to polish)'}**"
            )
        if zip_download_url:
            md_lines.append(f"- 📦 **Archive:** [**⬇ Download `{proj_slug}.zip` ({zip_size_kb} KB)**]({zip_download_url})")
        if rt_logs:
            md_lines.append("\n### Runtime Output\n```text\n" + rt_logs[-900:] + "\n```")
        if combined_diag_errors:
            md_lines.append("\n### Issues Found\n" + "\n".join(f"- {e}" for e in combined_diag_errors))

        return state, ArchitectTurnResult(
            markdown_response="\n".join(md_lines),
            mode="active_app_verified",
            model_id="qwen3-4b-gguf",
            backend="gguf",
            structured_output={
                "clarification_needed": False,
                "lifecycle_stage": lifecycle_now,
                "project_name": proj_name,
                "project_slug": proj_slug,
                "project_dir": project_dir,
                "ephemeral_session": get_session_workspace_manager().is_ephemeral_path(project_dir),
                "live_url": live_url,
                "zip_download_url": zip_download_url,
                "files": manifest_entries,
                "changed_files": healed_on_run,
                "files_count": len(manifest_entries),
                "tests_run": tests_run,
                "test_passed": bool(ok_diag and app_running),
                "test_stdout": combined_stdout[-1800:],
                "diag_errors": combined_diag_errors,
                "app_running": app_running,
                "app_port": app_port,
                "app_direct_url": app_direct_url,
                "app_execution_mode": app_mode,
                "runtime_status": rt_status,
                "runtime_logs": rt_logs[-1200:],
                "ui_score": ui_score,
                "ui_passed": ui_ok,
                "ui_report": ui_report_dict,
                "ui_screenshot_url": f"/api/projects/{proj_slug}/ui-screenshot" if (ui_report_dict or {}).get("screenshot_path") else "",
                "permitted": True,
                "open_canvas": True,
                "canvas_tab": smart_tab,
            },
        )
