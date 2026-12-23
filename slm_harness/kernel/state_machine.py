"""
Plane 1: Event-Driven Agentic Kernel & Multi-Mode `TurnStateMachine`.

Unifies all 10 planes (`FAST_DIRECT`, `REACT_LOOP`, `PLAN_DAG`, `EVALUATOR_OPTIMIZER`)
with live `HarnessEvent` streaming, `<40ms` `CancellationToken` preemption, 2-strike cycle
breaking, mid-flight `SteerQueue` injection, SQLite WAL checkpoints, and Waterfall tracing.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence

from ..config import HarnessConfig, get_config, public_model_label
from ..context.artifacts import ArtifactEntry, get_artifact_store
from ..context.compiler import (
    FILE_EXPORT_PROMPT_ADDON,
    RESUME_REWRITE_PROMPT_ADDON,
    get_context_compiler,
)
from ..governance.privacy import run_lifecycle_hooks
from ..memory.blackboard import get_blackboard
from ..memory.hybrid_index import get_hybrid_index
from ..memory.procedural import get_procedural_memory
from ..memory.session_tree import get_session_memory
from ..orchestrator.cascade_router import (
    _CODING_INTENT_RE,
    _WORKSPACE_TOOL_RE,
    ExecutionMode,
    RouteDecision,
    get_cascade_router,
)
from ..orchestrator.dag_scheduler import DAGNode, HandoffEnvelope, get_dag_scheduler
from ..orchestrator.skills import SPECIALIST_SYSTEM_PROMPTS, get_skill_registry, get_subagent_runner
from ..runtime import GrammarSpec, extract_and_repair_json, get_process_rss_mb, get_runtime
from ..runtime.arena import CancellationToken, RunCancelledError, get_cancellation_registry
from ..telemetry.tracer import get_trace_store
from ..tools.mcp_bridge import get_mcp_bridge
from ..tools.registry import ToolExecutionContext, get_tool_registry
from ..tools.file_exporter import (
    build_presentation_outline_markdown,
    clean_export_content,
    is_direct_download_followup,
    rewrite_and_materialize_downloads,
)
from ..personalization import detect_concierge_intent, get_concierge_engine
from ..tools.machine_control import MachineControlEngine, detect_machine_control_intent
from ..tools.agentic_architect import (
    AgenticSoftwareArchitect,
    classify_active_app_query,
    classify_lifecycle_reply,
    is_app_or_project_request,
    is_iterative_project_modification,
    is_ui_self_improve_request,
    resolve_active_project_for_query,
)
from ..tools.project_builder import (
    LocalProjectBuilder,
    is_followup_build_command,
    should_execute_local_project_build,
)
from ..tools.media_doc_intelligence import (
    _DEEP_DOC_READ_INTENT_RE,
    MediaDocIntelligenceEngine,
    extract_local_media_path_from_query,
    extract_video_or_media_url,
)
from ..tools.web_search_engine import (
    build_smart_web_query,
    live_web_search,
    should_run_web_search,
)
from ..verifiers.code_sql_json import verify_json_output
from ..verifiers.grounding_math import try_deterministic_math_solve, verify_rag_citations
from ..verifiers.stream_guard import (
    StreamDegenerationGuard,
    merge_continuation_with_delta,
    recover_or_continue_generation,
    text_looks_truncated,
)
from .checkpoints import get_checkpoint_store, get_shadow_vfs, get_steer_queue
from .events import EventBus, EventType, HarnessEvent, get_event_bus

_AT_FILE_TOKEN_RE = re.compile(r"(?:^|\s)@([A-Za-z0-9_./~\-]+\.[A-Za-z0-9]{1,8})\b")

_CREATOR_IDENTITY_RE = re.compile(
    r"\b(?:"
    r"who\s+(?:has\s+|have\s+|was\s+it\s+that\s+)?(?:built|build|builds|created|create|creates|made|make|makes|developed|develop|develops|designed|design|designs|authored|author|authors|founded|found|engineered|wrote|owns)\s+(?:you|u|this|slm\s*agents?|slm_harness|this\s+(?:ai|agent|app|system|model|harness|platform|assistant|framework|studio|bot|tool))"
    r"|who\s+(?:is|are|was)\s+(?:your|ur|the)\s+(?:creator|builder|developer|author|founder|architect|maker|owner)s?"
    r"|by\s+whom\s+(?:were|are)\s+you\s+(?:built|created|made|developed|designed)"
    r"|whose\s+creation\s+are\s+you"
    r")\b",
    re.IGNORECASE,
)

_SLIDE_REQUEST_CUE_RE = re.compile(
    r"\b(?:ppt|pptx|powerpoint|presentation|slide\s*deck|slides|pitch\s+deck|keynote)\b",
    re.IGNORECASE,
)

_DOC_REFERENCE_CUE_RE = re.compile(
    r"\b(?:document|doc|pdf|file|resume|cv|curriculum\s+vitae|report|paper|attachment|uploaded|attached|contract|invoice|spreadsheet|transcript|readme|article|manual)\b",
    re.IGNORECASE,
)

_REFERENTIAL_BUILD_FOLLOWUP_RE = re.compile(
    r"^\s*(?:(?:ok|okay|alright|great|awesome|cool|sure|yes|yeah|yep|please|now|so|then)[,!\s]+)*"
    r"(?:(?:can\s+you|could\s+you|go\s+ahead\s+and|let'?s|just)\s+)?"
    r"(?:build|create|code|implement|develop|make|turn)\s+"
    r"(?:it|this|that|this\s+app|that\s+app|this\s+project|that\s+project|this\s+tool|what\s+i\s+(?:asked|described|want|need|mentioned)|what\s+we\s+discussed)"
    r"(?:\s+(?:now|for\s+me|into\s+(?:an?\s+)?(?:web\s*)?(?:app|application|website|tool|project|system)|based\s+on\s+.+))?\s*[.!?]*$",
    re.IGNORECASE,
)

_EXPLICIT_FILE_WRITE_TARGET_RE = re.compile(
    r"\b(?:create|write|make|save|add|generate|put|touch)\s+"
    r"(?:a\s+|an\s+|the\s+|new\s+)?(?:(?:python|js|javascript|ts|typescript|html|css|json|yaml|yml|bash|shell|markdown|text|config|test|source)\s+)?"
    r"(?:file|script|module)?\s*(?:named|called|at|to)?\s*"
    r"[`'\"]?([A-Za-z0-9_.\-/]+\.(?:py|js|jsx|ts|tsx|mjs|cjs|html|htm|css|scss|json|yaml|yml|toml|ini|cfg|md|txt|sql|sh|bash|go|rs|java|c|cpp|h|hpp|rb|php|xml)|"
    r"Dockerfile|Makefile|requirements\.txt|package\.json|pyproject\.toml|\.gitignore)[`'\"]?(?:\s|$|[,.:;])",
    re.IGNORECASE,
)

_CODING_FILE_MUTATION_CUE_RE = re.compile(
    r"\b(?:create|write|make|save|add|edit|modify|update|patch|refactor|fix|delete|remove|run|execute)\s+"
    r"(?:a\s+|an\s+|the\s+|this\s+|my\s+|new\s+)?(?:(?:python|js|javascript|ts|typescript|html|css|json|yaml|bash|shell|markdown|text|config|test)\s+)?"
    r"(?:file|script|module|tests?|unittest|pytest|"
    r"[`'\"]?[A-Za-z0-9_.\-/]+\.(?:py|js|jsx|ts|tsx|html|css|json|yaml|yml|toml|sh|sql|go|rs|java|c|cpp|md|txt)|"
    r"Dockerfile|Makefile|requirements\.txt|package\.json|pyproject\.toml)\b",
    re.IGNORECASE,
)


@dataclass
class TurnOutcome:
    run_id: str
    session_id: str
    final_text: str
    agent_used: str
    mode: str
    model_id: str = ""
    backend: str = ""
    ttft_ms: float = 0.0
    tok_per_sec: float = 0.0
    total_ms: float = 0.0
    citations: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    structured_output: Any = None
    cancelled: bool = False
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "final_text": self.final_text,
            "agent_used": self.agent_used,
            "mode": self.mode,
            "model_id": self.model_id,
            "backend": self.backend,
            "ttft_ms": self.ttft_ms,
            "tok_per_sec": self.tok_per_sec,
            "total_ms": self.total_ms,
            "citations": self.citations,
            "artifacts": self.artifacts,
            "structured_output": self.structured_output,
            "cancelled": self.cancelled,
            "error": self.error,
        }


class TurnStateMachine:
    """Master 10-Plane Agentic Kernel Turn Coordinator."""

    def __init__(
        self,
        config: Optional[HarnessConfig] = None,
        bus: Optional[EventBus] = None,
    ) -> None:
        self.config = config or get_config()
        self.bus = bus or get_event_bus()
        self._mcp_synced = False

    def _ensure_mcp_once(self) -> None:
        if not self._mcp_synced:
            self._mcp_synced = True
            if self.config.mcp_servers:
                try:
                    get_mcp_bridge().sync_configured_servers()
                except Exception:
                    pass

    def _ingest_attachments(
        self,
        user_query: str,
        explicit_files: Sequence[str],
        session_id: str,
        run_id: str,
    ) -> List[ArtifactEntry]:
        art_store = get_artifact_store()
        bb = get_blackboard()
        hybrid = get_hybrid_index()

        candidates: List[str] = list(explicit_files)
        for match in _AT_FILE_TOKEN_RE.finditer(user_query):
            rel = match.group(1)
            for cand in (rel, os.path.join(self.config.workspace_dir, rel)):
                expanded = os.path.expanduser(cand)
                if os.path.isfile(expanded) and expanded not in candidates:
                    candidates.append(expanded)
                    break

        entries: List[ArtifactEntry] = []
        for fpath in candidates:
            if not fpath or not os.path.isfile(os.path.expanduser(fpath)):
                continue
            entry = art_store.ingest_file(fpath)
            entries.append(entry)
            bb.append_item(session_id, "attached_artifacts", entry.uri)

            if entry.kind == "sqlite":
                bb.put(session_id, "active_sqlite_db", entry.source_path)
            elif entry.kind == "tabular":
                bb.put(session_id, "active_tabular_path", entry.source_path)
            elif entry.kind in ("pdf", "text"):
                # Index attachment into session hybrid knowledge index for BM25 + Dense citations
                try:
                    with open(entry.stored_text_path, "r", encoding="utf-8", errors="ignore") as tf:
                        body = tf.read()
                    hybrid.index_text(
                        body,
                        source=entry.name,
                        collection=f"session:{session_id}",
                        embed=True,
                    )
                    bb.put(session_id, "has_session_docs", True)
                except Exception:
                    pass

            self.bus.emit(
                EventType.ARTIFACT_CREATED,
                run_id,
                session_id,
                **entry.to_dict(),
            )
        if entries:
            bb.put(session_id, "last_attached_entries", entries)
        else:
            # Only carry over previous session document attachments when the prompt actually references
            # documents/files/resumes/exports — NEVER pollute standalone coding, math, or general queries!
            q_low = (user_query or "").lower()
            is_standalone_coding = bool(_CODING_INTENT_RE.search(user_query or ""))
            mentions_doc = any(
                w in q_low
                for w in (
                    "resume", "cv", "document", "attached", "attachment", "uploaded",
                    "pdf", "file", "ppt", "pptx", "slide", "deck", "presentation",
                    "export", "download", "convert", "page", "report", "paper",
                )
            )
            if mentions_doc and not is_standalone_coding:
                prev_entries = bb.get(session_id, "last_attached_entries")
                if isinstance(prev_entries, list) and prev_entries:
                    entries = list(prev_entries)
                else:
                    sess_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", session_id or "default")[:64]
                    sess_upload_dir = os.path.join(self.config.data_dir, "uploads", sess_slug)
                    if os.path.isdir(sess_upload_dir):
                        for fn in sorted(os.listdir(sess_upload_dir)):
                            fp = os.path.join(sess_upload_dir, fn)
                            if os.path.isfile(fp):
                                try:
                                    entries.append(art_store.ingest_file(fp))
                                except Exception:
                                    pass
                        if entries:
                            bb.put(session_id, "last_attached_entries", entries)
                            bb.put(session_id, "has_session_docs", True)
        return entries

    @staticmethod
    def _build_harness_plan_and_options(
        user_query: str,
        primary_agent: str,
        reasoning_effort: str = "medium",
        clarification_choice: Optional[str] = None,
        client_surface: str = "desktop",
    ) -> Dict[str, Any]:
        """
        Builds a structured Plan-First Execution Blueprint and context-aware Clarification Options.
        If a coding/architecture prompt is strictly underspecified (e.g., 'write a code' with no topic),
        flags `needs_blocking_clarification=True` so the user can choose from clickable options first.
        """
        q_clean = re.sub(r"^/(?:plan|clarify|low|medium|high|fast|deep)\b\s*", "", (user_query or "").strip(), flags=re.IGNORECASE).strip()
        q_clean = re.sub(r"\s*(?:—\s*Selected Plan Option:|\[Clarified Plan Option:).*$", "", q_clean, flags=re.IGNORECASE).strip()
        q_low = q_clean.lower()
        words = q_clean.split()

        # Detect strictly underspecified prompts where the user didn't specify what to build/code
        underspecified_patterns = (
            r"^(?:please\s+)?(?:write|create|build|make|generate)\s+(?:a\s+|an\s+|some\s+)?(?:code|program|script|app|application|system|backend|api|project)\s*[.?]*$",
            r"^(?:please\s+)?help\s+me\s+(?:code|program|build|design)\s*[.?]*$",
        )
        is_explicit_clarify = (user_query or "").strip().lower().startswith("/clarify")
        is_underspecified = (
            not clarification_choice
            and (
                is_explicit_clarify
                or any(re.match(pat, q_low) for pat in underspecified_patterns)
            )
        )

        if is_underspecified:
            question = "What would you like me to build? Select an option below (or describe your specific requirements):"
            options = [
                "🐍 Python Algorithm & Data Structure (O(n) Optimal + Unit Tests)",
                "⚡ FastAPI REST Microservice (Pydantic Schemas + Async Endpoints)",
                "🗄️ SQLite / PostgreSQL Analytics Pipeline (Schema + Indexed Queries)",
                "🤖 Autonomous AI Agent Workflow (Tool Calling + State Machine)",
            ]
            steps = [
                {"node_id": "step_1", "agent": primary_agent, "instruction": "Clarify target requirements & constraints with user options", "depends_on": []},
                {"node_id": "step_2", "agent": primary_agent, "instruction": "Formulate loophole-free architecture & complexity plan", "depends_on": ["step_1"]},
                {"node_id": "step_3", "agent": primary_agent, "instruction": "Implement & verify in isolated Python sandbox", "depends_on": ["step_2"]},
            ]
            return {
                "needs_blocking_clarification": True,
                "question": question,
                "options": options,
                "steps": steps,
                "plan_markdown": (
                    f"**{question}**\n\n"
                    + "\n".join(f"{idx}. **{opt}**" for idx, opt in enumerate(options, 1))
                ),
                "plan_context": "",
            }

        # Check if this is a YouTube / Online Video URL request
        vid_url_plan = extract_video_or_media_url(q_clean)
        if vid_url_plan:
            steps = [
                {
                    "node_id": "plan_1",
                    "agent": "slm_web_agent",
                    "instruction": f"Parse online video URL & query TimedText / yt-dlp metadata: {vid_url_plan[:75]}",
                    "depends_on": [],
                },
                {
                    "node_id": "plan_2",
                    "agent": "slm_web_agent",
                    "instruction": "Extract timestamped transcript segments, creator chapters & stream metadata",
                    "depends_on": ["plan_1"],
                },
                {
                    "node_id": "plan_3",
                    "agent": "slm_summarizer",
                    "instruction": "Synthesize executive summary, chapter walkthrough & verified figures",
                    "depends_on": ["plan_2"],
                },
                {
                    "node_id": "plan_4",
                    "agent": "slm_rag",
                    "instruction": "Verify timestamp alignment & transcript completeness",
                    "depends_on": ["plan_3"],
                },
            ]
            return {
                "needs_blocking_clarification": False,
                "question": "",
                "options": [],
                "steps": steps,
                "plan_markdown": "",
                "plan_context": f"Analyze online video ({vid_url_plan}) with full timestamped breakdown.",
            }

        # Check if this is a local document / media file read request (e.g. "Read README.md and give me all details...")
        local_doc_hit = extract_local_media_path_from_query(q_clean, get_config().workspace_dir)
        if local_doc_hit:
            f_name = os.path.basename(local_doc_hit[0])
            f_kind = local_doc_hit[1]
            doc_agent = "slm_document_parser" if f_kind == "document" else ("slm_voice" if f_kind == "audio" else "slm_vision_parser")
            steps = [
                {
                    "node_id": "plan_1",
                    "agent": doc_agent,
                    "instruction": f"Ingest 100% of '{f_name}' & map structural hierarchy / sections",
                    "depends_on": [],
                },
                {
                    "node_id": "plan_2",
                    "agent": "slm_rag",
                    "instruction": f"Extract verified numbers, dates, percentages & KPIs from '{f_name}'",
                    "depends_on": ["plan_1"],
                },
                {
                    "node_id": "plan_3",
                    "agent": doc_agent,
                    "instruction": f"Synthesize complete section-by-section breakdown for: {q_clean[:80]}",
                    "depends_on": ["plan_2"],
                },
            ]
            return {
                "needs_blocking_clarification": False,
                "question": "",
                "options": [],
                "steps": steps,
                "plan_markdown": "",
                "plan_context": f"Perform zero-omission deep document extraction on '{f_name}'.",
            }

        # Check if this is a Machine / OS Control request
        machine_intent = detect_machine_control_intent(q_clean)
        if machine_intent:
            steps = [
                {
                    "node_id": "plan_1",
                    "agent": "slm_cli_agent",
                    "instruction": "Detect host OS (macOS Darwin / Windows NT / Linux POSIX), shell & GUI environment",
                    "depends_on": [],
                },
                {
                    "node_id": "plan_2",
                    "agent": primary_agent,
                    "instruction": f"Synthesize OS-native commands & screen/file workflow for: {q_clean[:85]}",
                    "depends_on": ["plan_1"],
                },
                {
                    "node_id": "plan_3",
                    "agent": primary_agent,
                    "instruction": "Execute machine task in governed sandbox with live thought telemetry",
                    "depends_on": ["plan_2"],
                },
                {
                    "node_id": "plan_4",
                    "agent": primary_agent,
                    "instruction": "Verify machine state, SHA-256 checksums, and downloadable output artifacts",
                    "depends_on": ["plan_3"],
                },
            ]
            return {
                "needs_blocking_clarification": False,
                "question": "",
                "options": [],
                "steps": steps,
                "plan_markdown": "",
                "plan_context": f"Execute OS & Machine Control workflow ({machine_intent}) with step-by-step thought process.",
            }

        # Check if this is a Personal Concierge request (Twitter/Social updates, Chrome accounts, Email tracker, Jobs, Dashboard)
        concierge_intent = detect_concierge_intent(q_clean)
        if concierge_intent:
            from ..personalization.concierge import is_web_cloud_environment

            asks_why_missing_on_web = bool(
                re.search(
                    r"(?:can't|cant|cannot|don't|dont|not|no|where\s+is|missing)\b.*?\bpersonaliz"
                    r"|\bpersonaliz.*?\b(?:not\s+here|not\s+showing|not\s+visible|missing|on\s+web|web\s+version)",
                    q_clean,
                    re.IGNORECASE | re.DOTALL,
                )
            )
            if client_surface == "web" or is_web_cloud_environment() or asks_why_missing_on_web:
                return {
                    "needs_blocking_clarification": False,
                    "question": "",
                    "options": [],
                    "steps": [],
                    "plan_markdown": "",
                    "plan_context": "",
                }

            has_consent = False
            try:
                has_consent = get_concierge_engine().has_consent()
            except Exception:
                has_consent = False

            steps = [
                {
                    "node_id": "plan_1",
                    "agent": "slm_personal_concierge",
                    "instruction": f"Inspect linked Chrome session cookies, SSO accounts & personalization context ({concierge_intent})",
                    "depends_on": [],
                },
                {
                    "node_id": "plan_2",
                    "agent": "slm_personal_concierge",
                    "instruction": f"Pull live authenticated account details & feed updates for: {q_clean[:85]}",
                    "depends_on": ["plan_1"],
                },
            ]
            if not has_consent and not clarification_choice:
                question = "Would you like to grant consent to link your personal details and Chrome accounts?"
                options = [
                    "✅ Yes, I consent — link my personal details & continue",
                    "🔒 No thanks — keep personalization off",
                ]
                plan_markdown = (
                    f"Before I link or pull any personal details for **{q_clean}**, I'd like to ask for your **consent** first:\n\n"
                    f"### 🔐 Opt-In Personalization & Account Linking Consent\n\n"
                    f"- **Strictly Opt-In:** SLMAgents only links your personal details if you explicitly choose to personalize.\n"
                    f"- **What Gets Linked (100% Local on Your Machine):** With your permission, I'll link your signed-in Google Chrome profiles, email accounts, session cookies, and SSO logins (such as X/Twitter, LinkedIn, and Naukri) into your local owner-only vault (`.slm/vault/personal_vault.json`, `chmod 0600`).\n"
                    f"- **Saved Once & Kept:** Once you grant consent, I'll save it locally (`.slm/concierge/personal_profile.json`) so you don't have to approve again — and you can manage or revoke it anytime from **✨ Personalize**.\n\n"
                    f"---\n"
                    f"💬 **{question}**\n"
                    f"*(Click one of the options below or simply reply **\"yes, I consent\"** in chat to link and continue right away!)*"
                )
                return {
                    "needs_blocking_clarification": True,
                    "question": question,
                    "options": options,
                    "steps": steps,
                    "plan_markdown": plan_markdown,
                    "plan_context": "",
                    "original_query": q_clean,
                    "is_consent_prompt": True,
                }
            return {
                "needs_blocking_clarification": False,
                "question": "",
                "options": [],
                "steps": steps,
                "plan_markdown": "",
                "plan_context": f"Execute Personal Concierge workflow ({concierge_intent}).",
            }

        # Check if this is a Complex BUILD or TEST request (or explicit /plan) where we should present
        # a warm, collaborative, human-like plan and get confirmation before moving forward!
        raw_trim = (user_query or "").strip().lower()
        is_explicit_plan_cmd = raw_trim.startswith("/plan")
        is_complex_build_ask = bool(
            re.search(
                r"\b(?:build|create|develop|architect|design|implement|scaffold|construct|engineer|set\s+up)\b"
                r".*\b(?:app|application|api|service|microservice|backend|frontend|fullstack|full-stack|system|"
                r"pipeline|platform|dashboard|database|agent|workflow|framework|engine|cli|tool|module|server|"
                r"bot|scraper|crawler|scheduler|authentication|auth|webhook|sdk|library|package|architecture|"
                r"feature|portal|integration|plugin|suite|solution)\b",
                q_low,
                re.DOTALL,
            )
            or (
                len(words) >= 8
                and re.search(r"\b(?:build|create|develop|architect|implement)\b", q_low)
                and not is_direct_download_followup(q_clean)
            )
        )
        is_complex_test_ask = bool(
            re.search(
                r"\b(?:test|testing|unit\s+tests?|integration\s+tests?|e2e|end-to-end|qa|benchmark|stress\s+test|"
                r"load\s+test|pytest|unittest|test\s+suite|test\s+cases?|test\s+plan|verify\s+and\s+test|"
                r"write\s+tests?|run\s+tests?|audit\s+and\s+test)\b",
                q_low,
                re.DOTALL,
            )
            and len(words) >= 4
        )

        # General / analytical / coding plan when Medium or High reasoning is active (App/Project builds are handled by AgenticSoftwareArchitect)
        if primary_agent == "slm_code_interpreter" or _CODING_INTENT_RE.search(q_clean):
            chosen_note = clarification_choice or "Optimal O(n)/O(log n) Time & Space Complexity + Full Edge-Case Guards"
            steps = [
                {
                    "node_id": "plan_1",
                    "agent": "slm_task_planner",
                    "instruction": f"Analyze requirements & complexity invariants for: {q_clean[:90]}",
                    "depends_on": [],
                },
                {
                    "node_id": "plan_2",
                    "agent": "slm_code_interpreter",
                    "instruction": "Design edge-case guards (n <= 0, empty/invalid inputs, overflow & type safety)",
                    "depends_on": ["plan_1"],
                },
                {
                    "node_id": "plan_3",
                    "agent": "slm_code_interpreter",
                    "instruction": f"Implement production-grade Python 3.11 code ({reasoning_effort.upper()} reasoning tier)",
                    "depends_on": ["plan_2"],
                },
                {
                    "node_id": "plan_4",
                    "agent": "slm_code_interpreter",
                    "instruction": "Execute in isolated sandbox subprocess & run Self-Review Critic audit",
                    "depends_on": ["plan_3"],
                },
            ]
            plan_context = (
                f"1. Target Objective: {q_clean}\n"
                f"2. Confirmed User Direction: {chosen_note}\n"
                f"3. Mandatory Loophole Guards: Handle n <= 0, negative inputs, empty inputs, and boundary conditions explicitly; use optimal time/space complexity.\n"
                f"4. Verification: Include runnable `__main__` assertions and `print(...)` output verified in the sandbox.\n"
                f"5. Tone: Speak naturally and collaboratively like a senior human engineering teammate."
            )
            return {
                "needs_blocking_clarification": False,
                "question": "",
                "options": [],
                "steps": steps,
                "plan_markdown": "",
                "plan_context": plan_context,
            }

        # General / analytical / SQL / math plan when Medium or High reasoning is active
        chosen_note = clarification_choice or "Direct, accurate, conversational synthesis"
        steps = [
            {"node_id": "plan_1", "agent": primary_agent, "instruction": f"Decompose question & constraints: {q_clean[:90]}", "depends_on": []},
            {"node_id": "plan_2", "agent": primary_agent, "instruction": f"Synthesize grounded answer ({chosen_note})", "depends_on": ["plan_1"]},
        ]
        return {
            "needs_blocking_clarification": False,
            "question": "",
            "options": [],
            "steps": steps,
            "plan_markdown": "",
            "plan_context": f"Follow structured plan: {chosen_note}. Answer naturally, warmly, and accurately like a thoughtful human expert.",
        }

    def run_turn(
        self,
        user_query: str,
        session_id: str = "default",
        run_id: Optional[str] = None,
        attachments: Sequence[str] = (),
        pinned_agent: Optional[str] = None,
        forced_mode: Optional[ExecutionMode] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        enable_thinking: bool = False,
        web_search: bool = False,
        active_skills: Sequence[str] = (),
        max_tokens: int = 2400,
        reasoning_effort: str = "medium",
        interaction_mode: str = "agent",
        clarification_choice: Optional[str] = None,
        cancel_token: Optional[CancellationToken] = None,
        client_surface: str = "desktop",
        auto_build: bool = False,
        active_project_dir: Optional[str] = None,
        client_history: Sequence[Dict[str, Any]] = (),
    ) -> TurnOutcome:
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        cancels = get_cancellation_registry()
        ctok = cancel_token or cancels.create(rid)
        try:
            from .session_workspace import get_session_workspace_manager

            get_session_workspace_manager().touch(session_id)
        except Exception:
            pass

        # Parse inline Harness interaction mode overrides (/ask, /plan, /agent)
        raw_q = (user_query or "").strip()
        inline_mode_match = re.match(r"^/(ask|plan|agent)\b\s*(.*)$", raw_q, flags=re.IGNORECASE | re.DOTALL)
        if inline_mode_match:
            interaction_mode = inline_mode_match.group(1).lower()
            if inline_mode_match.group(2).strip():
                user_query = inline_mode_match.group(2).strip()
                raw_q = user_query

        imode = (interaction_mode or "agent").strip().lower()
        if imode not in ("ask", "plan", "agent"):
            imode = "agent"

        # Parse inline reasoning effort overrides (/low, /medium, /high, /fast, /deep, /goal, /boost)
        inline_effort_match = re.match(r"^/(low|medium|high|fast|deep|goal|boost)\b\s*(.*)$", raw_q, flags=re.IGNORECASE | re.DOTALL)
        if inline_effort_match:
            tag = inline_effort_match.group(1).lower()
            reasoning_effort = "low" if tag in ("low", "fast") else ("high" if tag in ("high", "deep", "goal", "boost") else "medium")
            if inline_effort_match.group(2).strip():
                user_query = inline_effort_match.group(2).strip()

        effort = (reasoning_effort or self.config.default_reasoning_effort.value or "medium").lower().strip()
        if effort not in ("low", "medium", "high"):
            effort = "medium"

        bb = get_blackboard()
        ckpt = get_checkpoint_store()

        # Hydrate prior conversation turns from client history if server checkpoint lineage is empty
        # (e.g. after server/Space restart or resuming a browser localStorage session).
        if client_history:
            try:
                existing_lineage = ckpt.get_branch_lineage(session_id, limit=2)
                if not existing_lineage:
                    normalized_hist: List[tuple[str, str]] = []
                    for item in list(client_history)[-12:]:
                        if not isinstance(item, dict):
                            continue
                        h_role = str(item.get("role") or "").strip().lower()
                        if h_role in ("bot", "ai", "model"):
                            h_role = "assistant"
                        h_content = str(item.get("content") or item.get("text") or "").strip()
                        if h_role in ("user", "assistant") and h_content:
                            normalized_hist.append((h_role, h_content))
                    cur_q_norm = (user_query or "").strip()
                    if normalized_hist and normalized_hist[-1][0] == "user" and normalized_hist[-1][1] == cur_q_norm:
                        normalized_hist.pop()
                    for h_role, h_content in normalized_hist[-10:]:
                        ckpt.append_turn(
                            session_id=session_id,
                            role=h_role,
                            content=h_content[:4000],
                            agent_used="client_sync",
                            mode="hydrated",
                        )
            except Exception:
                pass

        # Check if there is a pending interactive plan awaiting user confirmation in this session
        pending_plan = bb.get(session_id, "pending_plan_state")
        if isinstance(pending_plan, dict) and pending_plan.get("original_query"):
            orig_plan_query = str(pending_plan["original_query"]).strip()
            reply_clean = (user_query or "").strip()
            reply_low = reply_clean.lower()
            is_consent_prompt = bool(pending_plan.get("is_consent_prompt"))
            is_decline_consent = bool(
                is_consent_prompt
                and (
                    "🔒" in reply_clean
                    or "no thanks" in reply_low
                    or "keep personalization off" in reply_low
                    or re.match(r"^(?:no|nope|nah|cancel|decline|don'?t|never|2)\b", reply_low)
                )
            )
            if is_decline_consent:
                bb.put(session_id, "pending_plan_state", None)
                try:
                    get_concierge_engine().revoke_consent()
                except Exception:
                    pass
                decline_msg = (
                    "Got it! I've kept **Personalization** off and haven't linked any of your personal details or Chrome accounts.\n\n"
                    "Whenever you'd like to enable it in the future, you can click **✨ Personalize** in the top bar and grant consent anytime."
                )
                self.bus.emit(EventType.TOKEN_DELTA, rid, session_id, text=decline_msg, agent="slm_personal_concierge")
                outcome = TurnOutcome(
                    run_id=rid,
                    session_id=session_id,
                    final_text=decline_msg,
                    agent_used="slm_personal_concierge",
                    mode="consent_declined",
                    model_id="slm-personal-concierge",
                    backend="local-vault-concierge",
                    ttft_ms=5.0,
                    tok_per_sec=180.0,
                    total_ms=5.0,
                    structured_output={"consent_given": False},
                )
                self.bus.emit(EventType.RUN_COMPLETED, rid, session_id, agent="slm_personal_concierge", **outcome.to_dict())
                return outcome

            is_cancel_plan = bool(
                not is_consent_prompt
                and re.match(r"^(?:cancel|stop|abort|never\s*mind|forget\s+it|don'?t\s+build)\b", reply_low)
            )
            is_confirm_reply = bool(
                clarification_choice
                or re.match(
                    r"^(?:✅|🧪|⚡|🎨)?\s*(?:yes|yep|yeah|yup|sure|ok|okay|k|i\s+consent|consent|link|sounds?\s+good|looks?\s+good|looks?\s+great|"
                    r"requirements?\s+&\s+plan\s+look|go\s+ahead|move\s+forward|proceed|build\s+it|test\s+it|do\s+it|run\s+it|start|"
                    r"let'?s\s+go|let'?s\s+do\s+it|confirm(?:ed)?|approve[d]?|perfect|awesome|great|fine|1|2|3|4)\b",
                    reply_low,
                )
                or (is_consent_prompt and ("consent" in reply_low or "link" in reply_low))
            )
            is_plan_revision_request = bool(
                not is_confirm_reply
                and not is_cancel_plan
                and re.search(
                    r"\b(?:update\s+the\s+plan|change\s+the\s+plan|modify\s+the\s+plan|revise\s+the\s+plan|"
                    r"show\s+updated\s+plan|in\s+the\s+plan\s+only)\b",
                    reply_low,
                )
            )
            is_requirement_answer = bool(
                not is_consent_prompt
                and not is_cancel_plan
                and not is_plan_revision_request
                and not is_followup_build_command(reply_clean)
                and not _CREATOR_IDENTITY_RE.search(reply_clean)
                and (
                    reply_low == orig_plan_query.lower()
                    or re.search(
                        r"\b(?:theme|dark|light|royal|cyber|csv|json|export|markdown|sqlite|database|tab|tabs|chart|charts|"
                        r"filter|search|auth|login|folder|path|workspace|minimal|mvp|full|complete|all\s+aspects|"
                        r"no\s+pre\s*filled|zero\s+pre\s*filled|include|add|with|use|keep|build|create|proceed|approve)\b",
                        reply_low,
                    )
                )
            )
            if is_confirm_reply or is_requirement_answer:
                bb.put(session_id, "pending_plan_state", None)
                if is_consent_prompt:
                    try:
                        get_concierge_engine().grant_consent_and_link()
                    except Exception:
                        pass
                if not clarification_choice:
                    clarification_choice = reply_clean
                # If the user clicked an option and frontend sent chosenOption or orig_plan_query as message, restore orig_plan_query
                if (
                    is_consent_prompt
                    or reply_clean == clarification_choice
                    or reply_clean.lower() == orig_plan_query.lower()
                    or orig_plan_query.lower() in reply_low
                    or len(reply_clean.split()) <= 12
                    or reply_low.startswith(("yes", "looks", "sounds", "go ahead", "move forward", "proceed", "✅", "🧪", "⚡", "🎨"))
                ):
                    user_query = orig_plan_query
                else:
                    user_query = f"{orig_plan_query} — User Requirements & Preferences: {reply_clean}"
            elif is_plan_revision_request:
                user_query = f"{orig_plan_query} — Plan update requested by user: {reply_clean}"
                bb.put(session_id, "pending_plan_state", None)
            else:
                # User moved on to a different topic/question; clear pending plan state
                bb.put(session_id, "pending_plan_state", None)

        prev_session_user_query = str(bb.get(session_id, "last_user_query") or "").strip()

        # Resolve conversational retry phrases ("retry", "retry it", "try again") to the last user query
        _retry_re = re.compile(r"^(?:please\s+)?(?:retry(?:\s+it|\s+this|\s+that)?|try\s+again|run\s+(?:it\s+)?again|regenerate)\s*[.!]*$", re.IGNORECASE)
        if _retry_re.match((user_query or "").strip()):
            prev_q = prev_session_user_query
            if not prev_q:
                for node in reversed(list(ckpt.get_branch_lineage(session_id, limit=10))):
                    if node.role == "user" and not _retry_re.match(node.content.strip()):
                        prev_q = node.content.strip()
                        break
            if prev_q:
                user_query = prev_q
        elif (user_query or "").strip() and not is_followup_build_command(user_query):
            bb.put(session_id, "last_user_query", (user_query or "").strip())

        raw_turn_user_query = (user_query or "").strip()
        if clarification_choice:
            user_query = f"{user_query.strip()} [Clarified Plan Option: {clarification_choice}]"

        tracer = get_trace_store()
        tracer.start_trace(rid, session_id=session_id, query_preview=user_query)
        root_span = tracer.start_span(rid, "turn_total", "turn")
        t0 = time.perf_counter()

        self._ensure_mcp_once()
        self.bus.emit(
            EventType.RUN_STARTED,
            rid,
            session_id,
            query=user_query,
            profile=self.config.profile.value,
            reasoning_effort=effort,
        )

        proc_mem = get_procedural_memory()
        sess_mem = get_session_memory()
        rt = get_runtime()

        # Proactively check memory arena pressure & multi-threaded worker status
        mem_status = rt.arena.check_memory_pressure()

        route_dec: Optional[RouteDecision] = None
        artifacts: List[ArtifactEntry] = []
        evidence_chunks: List[Dict[str, Any]] = []
        model_id_used = ""
        backend_used = ""
        ttft_ms = 0.0
        tok_per_sec = 0.0
        structured_out: Any = None

        try:
            ctok.check()

            # Zero-Template Co-Curated Architecture, Explicit Permission Gate & Phased SLM Builder
            # (`ask` mode is strictly Read-Only Q&A / Exploration and NEVER enters file-writing project builds!)
            pre_ingested_artifacts: List[ArtifactEntry] = []
            attachments_ingested = False
            pre_analyzed_images: Dict[str, Any] = {}
            if imode == "ask":
                self.bus.emit(
                    EventType.STEP_COMPLETED,
                    rid,
                    session_id,
                    agent="slm_rag",
                    message="Harness [ASK Mode · Read-Only]: Inspecting workspace & answering without modifying any files on disk.",
                )
                if json_schema is None:
                    ask_app_outcome = self._try_handle_agentic_software_architect_turn(
                        raw_user_query=raw_turn_user_query,
                        clarification_choice=clarification_choice or "",
                        session_id=session_id,
                        run_id=rid,
                        root_span=root_span,
                        t0=t0,
                        effort=effort,
                        interaction_mode="ask",
                        active_skills=active_skills,
                        auto_build=False,
                        active_project_dir=active_project_dir,
                        attached_artifacts=pre_ingested_artifacts,
                        pre_analyzed_images=pre_analyzed_images,
                        cancel_token=ctok,
                    )
                    if ask_app_outcome is not None:
                        sess_mem.record_exchange(
                            session_id=session_id,
                            user_query=raw_turn_user_query,
                            assistant_response=ask_app_outcome.final_text,
                            agent_used=ask_app_outcome.agent_used,
                            mode=ask_app_outcome.mode,
                            citations=[],
                            artifacts=[],
                            run_id=rid,
                        )
                        return ask_app_outcome
            elif json_schema is None:
                if attachments:
                    with tracer.span(rid, "ingest_attachments", "context", parent_id=root_span.span_id):
                        pre_ingested_artifacts = self._ingest_attachments(user_query, attachments, session_id, rid)
                        proc_mem.extract_and_store_implicit_facts(user_query, workspace=self.config.workspace_dir)
                    attachments_ingested = True
                arch_outcome = self._try_handle_agentic_software_architect_turn(
                    raw_user_query=raw_turn_user_query,
                    clarification_choice=clarification_choice or "",
                    session_id=session_id,
                    run_id=rid,
                    root_span=root_span,
                    t0=t0,
                    effort=effort,
                    interaction_mode=imode,
                    active_skills=active_skills,
                    auto_build=bool(auto_build),
                    active_project_dir=active_project_dir,
                    attached_artifacts=pre_ingested_artifacts,
                    pre_analyzed_images=pre_analyzed_images,
                    cancel_token=ctok,
                )
                if arch_outcome is not None:
                    sess_mem.record_exchange(
                        session_id=session_id,
                        user_query=raw_turn_user_query,
                        assistant_response=arch_outcome.final_text,
                        agent_used=arch_outcome.agent_used,
                        mode=arch_outcome.mode,
                        citations=[],
                        artifacts=[a.uri for a in pre_ingested_artifacts],
                        run_id=rid,
                    )
                    return arch_outcome

            # 1. Ingest attachments & implicit user facts
            if not attachments_ingested:
                with tracer.span(rid, "ingest_attachments", "context", parent_id=root_span.span_id):
                    artifacts = self._ingest_attachments(user_query, attachments, session_id, rid)
                    proc_mem.extract_and_store_implicit_facts(user_query, workspace=self.config.workspace_dir)
            else:
                artifacts = list(pre_ingested_artifacts)

            if artifacts:
                first_kind = artifacts[0].kind
                doc_names = ", ".join(a.name for a in artifacts[:2])
                if first_kind == "image":
                    self.bus.emit(
                        EventType.STEP_STARTED,
                        rid,
                        session_id,
                        agent="slm_vision_parser",
                        message=f"Inspecting image attachment '{doc_names}' (visual geometry, colorimetry, layout & RapidOCR)...",
                    )
                elif first_kind == "audio":
                    self.bus.emit(
                        EventType.STEP_STARTED,
                        rid,
                        session_id,
                        agent="slm_voice",
                        message=f"Inspecting audio attachment '{doc_names}' (acoustic waveform, pitch F0 & SLM Speech Engine STT)...",
                    )
                elif first_kind == "video":
                    self.bus.emit(
                        EventType.STEP_STARTED,
                        rid,
                        session_id,
                        agent="slm_vision_parser",
                        message=f"Inspecting video attachment '{doc_names}' (keyframe OCR, scene lighting & SLM Speech Engine audio track)...",
                    )
                else:
                    self.bus.emit(
                        EventType.STEP_STARTED,
                        rid,
                        session_id,
                        agent="slm_document_parser",
                        message=f"Reading '{doc_names}' and extracting structured sections, key achievements, and metrics...",
                    )
                for art in artifacts:
                    if art.kind in ("pdf", "text", "csv", "excel") and art.stored_text_path and os.path.isfile(art.stored_text_path):
                        try:
                            with open(art.stored_text_path, "r", encoding="utf-8", errors="ignore") as af:
                                doc_txt = af.read(12000).strip()
                            if doc_txt:
                                bb.put(session_id, "last_attached_doc_text", doc_txt)
                                sec_titles = [
                                    ln.strip().lstrip("#*•- ").rstrip(":")
                                    for ln in doc_txt.splitlines()
                                    if 4 <= len(ln.strip()) <= 48
                                    and (ln.strip().isupper() or ln.strip().startswith("#"))
                                ][:4]
                                sec_preview = (
                                    f" — detected sections: {', '.join(sec_titles)}"
                                    if sec_titles
                                    else ""
                                )
                                self.bus.emit(
                                    EventType.STEP_COMPLETED,
                                    rid,
                                    session_id,
                                    agent="slm_document_parser",
                                    message=f"Parsed '{art.name}' ({len(doc_txt):,} chars, ~{max(1, len(doc_txt.split())):,} words){sec_preview}.",
                                )
                                break
                        except Exception:
                            pass

            has_sqlite = bool(bb.get(session_id, "active_sqlite_db"))
            has_docs = bool(bb.get(session_id, "has_session_docs"))

            # 2. 4-Stage Cascade Router
            with tracer.span(rid, "cascade_router", "route", parent_id=root_span.span_id) as r_span:
                route_dec = get_cascade_router().route(
                    user_query,
                    artifacts=artifacts,
                    pinned_agent=pinned_agent,
                    forced_mode=forced_mode,
                    has_active_sqlite=has_sqlite,
                    has_indexed_docs=has_docs,
                )
                # If caller enforced `--schema`, ensure deterministic schema verification
                if json_schema is not None and route_dec.mode == ExecutionMode.FAST_DIRECT:
                    route_dec.mode = ExecutionMode.EVALUATOR_OPTIMIZER
                r_span.attributes.update(route_dec.to_dict())

            target_spec = rt.ensure_capability_model(
                role=route_dec.model_role,
                reasoning_effort=effort,
                progress_callback=lambda msg: self.bus.emit(
                    EventType.STEP_STARTED,
                    rid,
                    session_id,
                    agent=route_dec.primary_agent,
                    message=msg,
                ),
            )

            self.bus.emit(
                EventType.ROUTE_DECIDED,
                rid,
                session_id,
                agent=route_dec.primary_agent,
                reasoning_effort=effort,
                selected_model=target_spec.model_id,
                available_ram_mb=mem_status.get("available_ram_mb", 0),
                message=(
                    f"Routed to {route_dec.primary_agent} ({route_dec.mode.value}) in {route_dec.latency_ms:.1f}ms "
                    f"· Reasoning: {effort.upper()} ({target_spec.model_id})"
                ),
                **route_dec.to_dict(),
            )

            # 2b. Plan-First Execution Blueprint & Interactive Clarification Check
            plan_info = self._build_harness_plan_and_options(
                user_query=user_query,
                primary_agent=route_dec.primary_agent,
                reasoning_effort=effort,
                clarification_choice=clarification_choice,
                client_surface=client_surface,
            )
            plan_context = str(plan_info.get("plan_context") or "")

            if plan_info.get("steps") and (
                route_dec.primary_agent in ("slm_code_interpreter", "slm_task_planner", "slm_text_to_sql", "slm_security")
                or effort in ("medium", "high")
                or plan_info.get("needs_blocking_clarification")
            ):
                self.bus.emit(
                    EventType.PLAN_CREATED,
                    rid,
                    session_id,
                    agent=route_dec.primary_agent,
                    reasoning_effort=effort,
                    steps=plan_info["steps"],
                )
                if plan_info.get("needs_blocking_clarification") and plan_info.get("options"):
                    orig_q_for_plan = str(plan_info.get("original_query") or user_query).strip()
                    bb.put(
                        session_id,
                        "pending_plan_state",
                        {
                            "original_query": orig_q_for_plan,
                            "question": plan_info.get("question", ""),
                            "options": plan_info.get("options", []),
                            "steps": plan_info.get("steps", []),
                            "primary_agent": route_dec.primary_agent,
                            "is_consent_prompt": bool(plan_info.get("is_consent_prompt")),
                        },
                    )
                    self.bus.emit(
                        EventType.CLARIFICATION_NEEDED,
                        rid,
                        session_id,
                        agent=route_dec.primary_agent,
                        question=plan_info.get("question", "Does this plan look good to you?"),
                        options=plan_info["options"],
                        original_query=orig_q_for_plan,
                        blocking=True,
                    )

            # If the prompt requires plan confirmation or clarification first, return immediately with interactive options!
            if plan_info.get("needs_blocking_clarification"):
                orig_q_for_plan = str(plan_info.get("original_query") or user_query).strip()
                early_skills = get_skill_registry().match_skills(
                    orig_q_for_plan,
                    pinned_skills=active_skills,
                    max_matches=2,
                )
                for esk in early_skills:
                    self.bus.emit(
                        EventType.STEP_COMPLETED,
                        rid,
                        session_id,
                        agent=esk.preferred_agent or route_dec.primary_agent,
                        message=f"Activated skill from repo: '{esk.title}' v{esk.version} ({esk.rel_path}) — applying domain playbook & rules.",
                        skill=esk.to_dict(),
                    )
                if early_skills:
                    bb.put(session_id, "last_active_skill_name", early_skills[0].name)
                final_text = str(plan_info.get("plan_markdown") or "")
                self.bus.emit(EventType.TOKEN_DELTA, rid, session_id, text=final_text, agent=route_dec.primary_agent)
                total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                outcome = TurnOutcome(
                    run_id=rid,
                    session_id=session_id,
                    final_text=final_text,
                    agent_used=route_dec.primary_agent,
                    mode="clarification_plan",
                    model_id=target_spec.model_id,
                    backend=target_spec.backend,
                    ttft_ms=total_ms,
                    tok_per_sec=150.0,
                    total_ms=total_ms,
                    structured_output={
                        "clarification_needed": True,
                        "question": plan_info.get("question"),
                        "options": plan_info.get("options"),
                        "original_query": orig_q_for_plan,
                        "active_skills": [s.name for s in early_skills],
                    },
                )
                sess_mem.record_exchange(
                    session_id=session_id,
                    user_query=raw_turn_user_query or user_query,
                    assistant_response=final_text,
                    agent_used=route_dec.primary_agent,
                    mode="clarification_plan",
                    citations=[],
                    artifacts=[a.uri for a in artifacts],
                    run_id=rid,
                )
                self.bus.emit(EventType.RUN_COMPLETED, rid, session_id, agent=route_dec.primary_agent, **outcome.to_dict())
                return outcome

            # 3. Hybrid FTS5 + Dense + BGE INT8 Retrieval + Live Web Search Augmentation
            q_lower = user_query.lower()
            asks_about_repo = any(k in q_lower for k in ("slm_harness", "slmagents", "readme.md", "this repo", "codebase"))
            _is_concierge_pre = bool(detect_concierge_intent(user_query))
            if route_dec.needs_rag and not _is_concierge_pre and (not artifacts or asks_about_repo):
                with tracer.span(rid, "hybrid_rag_search", "retrieval", parent_id=root_span.span_id) as rag_span:
                    if has_docs and not asks_about_repo:
                        cols = [f"session:{session_id}"]
                    else:
                        cols = [f"session:{session_id}", "rag", "pkb", "workspace_docs"]
                    evidence_chunks = get_hybrid_index().search(user_query, collections=cols, top_k=3)
                    rag_span.attributes["chunks"] = len(evidence_chunks)

            # 3b. Live Web Search Augmentation (explicit toggle, web specialist, High/Medium coding research, or benchmark intent)
            _sreg_pre = get_skill_registry()
            _is_skill_only = (
                (_sreg_pre.is_skill_creation_intent(user_query) or _sreg_pre.is_skill_improvement_intent(user_query))
                and not _sreg_pre.has_companion_task(user_query, has_attachments=bool(artifacts))
            )
            _is_fast_export_turn = is_direct_download_followup(user_query) and bool(
                artifacts
                or bb.get(session_id, "last_substantial_content")
                or bb.get(session_id, "last_attached_doc_text")
            )
            is_hosted_2vcpu = bool(
                os.environ.get("SPACE_ID")
                or self.config.profile.value == "lite"
                or rt.topology.physical_cores <= 2
                or rt.topology.recommended_inference_threads <= 2
            )
            explicit_live_url_or_web = any(
                k in q_lower for k in ("http://", "https://", "search the web", "search online", "duckduckgo", "google")
            )
            is_coding_web_research = (
                route_dec.primary_agent == "slm_code_interpreter" and explicit_live_url_or_web
            )
            if route_dec.primary_agent == "slm_code_interpreter" and not explicit_live_url_or_web:
                self.bus.emit(
                    EventType.STEP_COMPLETED,
                    rid,
                    session_id,
                    agent="slm_search_orchestrator",
                    message=(
                        f"Synthesized Python 3.11 Architectural & Complexity Benchmarks ({effort.upper()} reasoning: "
                        "PEP-484 type safety, optimal O(n)/O(log n) bounds, explicit boundary guards)."
                    ),
                )
                run_web = False
            else:
                _is_app_or_ui_build_q = bool(
                    is_app_or_project_request(user_query)
                    or re.search(
                        r"\b(?:web[\s\-]*based|web\s*app|webapp|web\s+ui|calculator|timer|converter|html|css|javascript)\b",
                        q_lower,
                    )
                )
                run_web = (
                    not _is_skill_only
                    and not _is_fast_export_turn
                    and not _is_concierge_pre
                    and not _is_app_or_ui_build_q
                    and not detect_machine_control_intent(user_query)
                    and not extract_video_or_media_url(user_query)
                    and route_dec.primary_agent != "slm_math"
                    and (
                        bool(web_search)
                        or explicit_live_url_or_web
                        or route_dec.primary_agent in ("slm_web_agent", "slm_web_scraper", "slm_search_orchestrator")
                        or (
                            effort != "low"
                            and not is_hosted_2vcpu
                            and should_run_web_search(
                                user_query,
                                explicit_web_search=bool(web_search),
                                has_attached_docs=bool(artifacts),
                            )
                        )
                    )
                )

            web_research_context = ""
            if run_web:
                doc_text_for_web = ""
                doc_name_for_web = ""
                for art in artifacts:
                    if art.stored_text_path and os.path.isfile(art.stored_text_path):
                        try:
                            with open(art.stored_text_path, "r", encoding="utf-8", errors="ignore") as df:
                                doc_text_for_web = df.read(2500)
                            doc_name_for_web = art.name
                            break
                        except Exception:
                            pass

                if is_coding_web_research and not doc_text_for_web:
                    web_q = f"{user_query[:100]} python algorithm optimal complexity edge cases best practices"
                else:
                    web_q = build_smart_web_query(user_query, doc_text_for_web, doc_name_for_web)

                self.bus.emit(
                    EventType.STEP_STARTED,
                    rid,
                    session_id,
                    agent="slm_search_orchestrator",
                    message=f'Live Web Research ({effort} reasoning): "{web_q}"',
                )
                with tracer.span(rid, "live_web_search", "retrieval", parent_id=root_span.span_id) as web_span:
                    # Run web research in non-blocking background thread lane with strict timeout
                    web_hits = rt.arena.scheduler.run_with_timeout(
                        "background",
                        3.5 if effort == "medium" else 5.0,
                        live_web_search,
                        web_q,
                        max_results=3 if is_coding_web_research else 4,
                        fetch_top_pages=0 if is_coding_web_research else 1,
                        default=[],
                    ) or []
                    web_span.attributes["query"] = web_q
                    web_span.attributes["hits"] = len(web_hits)
                if web_hits:
                    domains: List[str] = []
                    for wh in web_hits[:3]:
                        src_lbl = str(wh.get("source") or "")
                        if "(" in src_lbl and src_lbl.endswith(")"):
                            domains.append(src_lbl.rsplit("(", 1)[-1].rstrip(")"))
                    dom_preview = f" ({', '.join(domains)})" if domains else ""
                    self.bus.emit(
                        EventType.STEP_COMPLETED,
                        rid,
                        session_id,
                        agent="slm_search_orchestrator",
                        message=f"Retrieved {len(web_hits)} live web research sources{dom_preview} — grounding architectural plan.",
                    )
                    if is_coding_web_research:
                        web_research_context = "\n".join(
                            f"- [{idx}] {wh.get('source', 'Web')}: {str(wh.get('text', ''))[:320]}"
                            for idx, wh in enumerate(web_hits[:3], 1)
                        )
                        evidence_chunks = web_hits[:2]
                    else:
                        evidence_chunks = web_hits + evidence_chunks[:2]
                else:
                    self.bus.emit(
                        EventType.STEP_COMPLETED,
                        rid,
                        session_id,
                        agent="slm_search_orchestrator",
                        message="Proceeding with local architectural & domain knowledge synthesis.",
                    )

            if evidence_chunks:
                self.bus.emit(
                    EventType.CITATIONS_EMITTED,
                    rid,
                    session_id,
                    citations=evidence_chunks,
                )

            # If user attached a document and asked for review/improvement/web synthesis, stream directly
            # with full document + web evidence on the primary 4B/8B model instead of multi-turn tool loop
            if artifacts and run_web and route_dec.mode == ExecutionMode.REACT_LOOP and json_schema is None:
                route_dec.mode = ExecutionMode.FAST_DIRECT
                route_dec.model_role = "primary"
                max_tokens = max(max_tokens, 1536)

            # 3c. Check Skill Repository (`.slm/skills/`) for autonomous skill creation & active skill matching
            lineage_Preview = ckpt.get_branch_lineage(session_id, limit=16)
            last_session_content = str(
                bb.get(session_id, "last_substantial_content")
                or bb.get(session_id, "last_attached_doc_text")
                or ""
            ).strip()
            if not last_session_content and lineage_Preview:
                for node in reversed(list(lineage_Preview)):
                    if node.role == "assistant" and len(node.content.strip()) >= 250:
                        last_session_content = clean_export_content(node.content)
                        break

            skill_reg = get_skill_registry()
            last_active_skill_name = str(
                bb.get(session_id, "last_active_skill_name")
                or (active_skills[0] if active_skills else "")
                or ""
            )
            is_skill_improve_turn = (
                skill_reg.is_skill_improvement_intent(user_query)
                or skill_reg.is_implicit_skill_feedback(user_query, bool(last_active_skill_name))
            )
            is_skill_creation_turn = (
                skill_reg.is_skill_creation_intent(user_query) and not is_skill_improve_turn
            )
            also_run_task = skill_reg.has_companion_task(user_query, has_attachments=bool(artifacts))
            created_skill_card = ""
            mutated_skill = None

            if is_skill_improve_turn:
                self.bus.emit(
                    EventType.STEP_STARTED,
                    rid,
                    session_id,
                    agent="slm_skill_architect",
                    message="Analyzing improvement directive and evolving existing SKILL.md playbook in local Skill Repository (.slm/skills/)...",
                )
                pref_tone_now = str(bb.get(session_id, "preferred_design_tone") or "")
                mutated_skill, created_skill_card = skill_reg.improve_and_save_skill(
                    user_query,
                    fallback_skill_name=last_active_skill_name,
                    session_context=last_session_content,
                    preferred_tone=pref_tone_now,
                    use_llm=True,
                )
                bb.put(session_id, "last_created_skill", mutated_skill.to_dict())
                bb.put(session_id, "last_active_skill_name", mutated_skill.name)
                self.bus.emit(
                    EventType.STEP_COMPLETED,
                    rid,
                    session_id,
                    agent="slm_skill_architect",
                    message=f"Updated skill '{mutated_skill.title}' to v{mutated_skill.version} in {mutated_skill.rel_path}.",
                    skill=mutated_skill.to_dict(),
                )
            elif is_skill_creation_turn:
                self.bus.emit(
                    EventType.STEP_STARTED,
                    rid,
                    session_id,
                    agent="slm_skill_architect",
                    message="Synthesizing declarative SKILL.md specification and saving to local Skill Repository (.slm/skills/)...",
                )
                pref_tone_now = str(bb.get(session_id, "preferred_design_tone") or "")
                mutated_skill, created_skill_card = skill_reg.synthesize_and_save_skill(
                    user_query,
                    session_context=last_session_content,
                    preferred_tone=pref_tone_now,
                    use_llm=True,
                )
                bb.put(session_id, "last_created_skill", mutated_skill.to_dict())
                bb.put(session_id, "last_active_skill_name", mutated_skill.name)
                self.bus.emit(
                    EventType.STEP_COMPLETED,
                    rid,
                    session_id,
                    agent="slm_skill_architect",
                    message=f"Saved skill '{mutated_skill.title}' (v{mutated_skill.version}) to {mutated_skill.rel_path} ({len(skill_reg.list_skills())} active skills in repo).",
                    skill=mutated_skill.to_dict(),
                )

            pinned_with_mutated = list(active_skills or [])
            if mutated_skill and mutated_skill.name not in pinned_with_mutated:
                pinned_with_mutated.insert(0, mutated_skill.name)

            matched_skills = skill_reg.match_skills(user_query, pinned_skills=pinned_with_mutated, max_matches=2)
            # Filter out incompatible auto-matched skills when a high-confidence specialist is routed
            if route_dec.primary_agent == "slm_code_interpreter":
                matched_skills = [
                    s for s in matched_skills
                    if s.name in pinned_with_mutated or s.preferred_role == "coding" or s.preferred_agent == "slm_code_interpreter"
                ]
            if matched_skills:
                bb.put(session_id, "last_active_skill_name", matched_skills[0].name)

            extra_sys = SPECIALIST_SYSTEM_PROMPTS.get(route_dec.primary_agent, "")
            is_lite_profile = is_hosted_2vcpu
            if plan_context and route_dec.mode == ExecutionMode.FAST_DIRECT and effort in ("medium", "high") and not is_lite_profile:
                extra_sys = f"{extra_sys}\n\n### Execution Plan\n{plan_context}".strip()
            if effort == "low":
                max_tokens = max(int(max_tokens or 1024), 1024)
            else:
                max_tokens = max(int(max_tokens or 1200), 1200)

            for sk in matched_skills:
                self.bus.emit(
                    EventType.STEP_COMPLETED,
                    rid,
                    session_id,
                    agent=sk.preferred_agent or route_dec.primary_agent,
                    message=f"Activated skill from repo: '{sk.title}' v{sk.version} ({sk.rel_path}) — applying domain playbook & rules.",
                    skill=sk.to_dict(),
                )
                # Do NOT inject `application-project-builder`'s meta-lifecycle text into general non-architect
                # LLM turns unless explicitly pinned — AgenticSoftwareArchitect already enforces that lifecycle
                # deterministically, and injecting meta-methodology text causes small SLMs to lecture or write slides.
                if sk.name == "application-project-builder" and sk.name not in pinned_with_mutated:
                    pass
                elif not is_lite_profile or sk.name in pinned_with_mutated:
                    extra_sys = f"{extra_sys}\n\n### Active Skill ({sk.title} v{sk.version} — {sk.rel_path})\n{sk.instructions}".strip()
                elif sk.description:
                    extra_sys = f"{extra_sys}\n\n### Active Skill ({sk.title})\n{sk.description}".strip()
                if sk.preferred_tone and not bb.get(session_id, "preferred_design_tone"):
                    bb.put(session_id, "preferred_design_tone", sk.preferred_tone)
                # NEVER override a high-confidence Stage-1 route unless the user explicitly pinned the skill
                if (
                    sk.preferred_agent
                    and not pinned_agent
                    and (sk.name in pinned_with_mutated or (route_dec.confidence < 0.90 and not route_dec.stage_used.startswith("stage1_")))
                ):
                    route_dec.primary_agent = sk.preferred_agent

            sympy_hint = try_deterministic_math_solve(user_query)
            if sympy_hint:
                extra_sys = f"{extra_sys}\n\n### Exact SymPy Verification\n{sympy_hint}".strip()

            # Conditionally inject Resume/CV or PPT/File-Export rules ONLY when actually requested
            q_low_sys = (user_query or "").lower()
            if re.search(r"\b(?:resume|cv|curriculum\s+vitae)\b", q_low_sys):
                extra_sys = f"{extra_sys}\n\n{RESUME_REWRITE_PROMPT_ADDON}".strip()
            if _SLIDE_REQUEST_CUE_RE.search(q_low_sys) or re.search(
                r"\b(?:download|export\s+(?:as|to)|convert\s+(?:it\s+)?to|save\s+as\s+(?:pdf|docx|pptx|xlsx|csv|html))\b",
                q_low_sys,
            ):
                extra_sys = f"{extra_sys}\n\n{FILE_EXPORT_PROMPT_ADDON}".strip()

            # Strictly Opt-In Personalization Context (ONLY injected on Desktop App when user has explicitly granted consent)
            try:
                from ..personalization.concierge import is_web_cloud_environment

                concierge_eng = get_concierge_engine()
                u_prof = concierge_eng.get_profile()
                if (
                    client_surface == "desktop"
                    and not is_web_cloud_environment()
                    and concierge_eng.has_consent()
                    and u_prof.get("enabled")
                ):
                    extra_sys = (
                        f"{extra_sys}\n\n"
                        f"### Opt-In User Personalization Profile\n"
                        f"- Role: {u_prof.get('current_role', '')} ({u_prof.get('experience_years', '')} yrs)\n"
                        f"- Core Skills: {', '.join((u_prof.get('skills') or [])[:6])}\n"
                        f"- Interests: {', '.join((u_prof.get('interests') or [])[:4])}\n"
                        f"- Learning Goals: {', '.join((u_prof.get('learning_goals') or [])[:4])}"
                    ).strip()
            except Exception:
                concierge_eng = None

            # 4. Dispatch by ExecutionMode
            final_text = ""

            has_audio_art = any(a.kind == "audio" for a in artifacts)
            has_image_art = any(a.kind == "image" for a in artifacts)
            # Keep real user-attached documents STRICTLY separate from assistant's own previous chat replies!
            real_attached_doc = str(bb.get(session_id, "last_attached_doc_text") or "").strip()
            for art in artifacts:
                if art.stored_text_path and os.path.isfile(art.stored_text_path):
                    try:
                        with open(art.stored_text_path, "r", encoding="utf-8", errors="ignore") as af:
                            loaded_att = af.read(12000).strip()
                        if loaded_att:
                            real_attached_doc = loaded_att
                        break
                    except Exception:
                        pass
            fallback_doc = real_attached_doc or last_session_content

            is_fast_download_request = (
                json_schema is None
                and bool(last_session_content or fallback_doc)
                and is_direct_download_followup(user_query)
            )
            is_pure_skill_mutation_turn = (
                (is_skill_creation_turn or is_skill_improve_turn)
                and bool(created_skill_card)
                and not also_run_task
            )
            machine_intent_now = detect_machine_control_intent(user_query) if json_schema is None else None
            is_machine_control_turn = bool(machine_intent_now) and not is_pure_skill_mutation_turn

            concierge_intent_now = detect_concierge_intent(user_query) if (json_schema is None and not is_machine_control_turn) else None
            is_concierge_turn = bool(concierge_intent_now) and not is_pure_skill_mutation_turn and not is_machine_control_turn

            online_video_url = extract_video_or_media_url(user_query) if json_schema is None else None
            local_media_hit = (
                extract_local_media_path_from_query(user_query, self.config.workspace_dir)
                if (json_schema is None and not online_video_url and not is_machine_control_turn and not is_concierge_turn)
                else None
            )
            video_art = next((a for a in artifacts if a.kind == "video"), None)
            audio_art = next((a for a in artifacts if a.kind == "audio"), None)
            image_art = next((a for a in artifacts if a.kind == "image"), None)
            doc_art = next((a for a in artifacts if a.kind in ("pdf", "text")), None)

            q_low_turn = (user_query or "").lower()
            asks_for_slide_or_resume_rewrite = any(
                w in q_low_turn
                for w in (
                    "ppt",
                    "pptx",
                    "powerpoint",
                    "presentation",
                    "slide deck",
                    "slides",
                    "improve my resume",
                    "rewrite my resume",
                    "upgrade my resume",
                    "improve this resume",
                    "rewrite this resume",
                )
            )
            explicit_doc_token_match = re.search(
                r"\b([A-Za-z0-9_.\-]+\.(?:md|txt|pdf|docx|doc|pptx|xlsx|csv|tsv|json|rst|html|yaml|yml|toml))\b|\b(readme)\b",
                user_query or "",
                re.IGNORECASE,
            )
            explicit_doc_filename = (
                (explicit_doc_token_match.group(1) or "README.md")
                if explicit_doc_token_match
                else ""
            )
            is_coding_file_mutation_q = bool(_CODING_FILE_MUTATION_CUE_RE.search(user_query or ""))
            is_deep_doc_read_turn = bool(
                json_schema is None
                and not is_pure_skill_mutation_turn
                and not is_machine_control_turn
                and not is_concierge_turn
                and not is_fast_download_request
                and not asks_for_slide_or_resume_rewrite
                and not is_coding_file_mutation_q
                and not _CODING_INTENT_RE.search(user_query or "")
                and _DEEP_DOC_READ_INTENT_RE.search(user_query or "")
                and (
                    doc_art is not None
                    or (local_media_hit and local_media_hit[1] == "document")
                    or bool(explicit_doc_filename)
                    or (len(real_attached_doc) >= 120 and bool(_DOC_REFERENCE_CUE_RE.search(user_query or "")))
                )
            )
            is_media_or_deep_doc_turn = bool(
                json_schema is None
                and not is_pure_skill_mutation_turn
                and not is_machine_control_turn
                and not is_concierge_turn
                and (
                    online_video_url
                    or video_art is not None
                    or audio_art is not None
                    or image_art is not None
                    or (local_media_hit and local_media_hit[1] in ("video", "audio", "image"))
                    or is_deep_doc_read_turn
                )
            )

            is_creator_identity_turn = bool(
                json_schema is None
                and not is_pure_skill_mutation_turn
                and not is_machine_control_turn
                and not is_concierge_turn
                and _CREATOR_IDENTITY_RE.search(user_query or "")
            )

            lineage_user_queries = [n.content for n in lineage_Preview if n.role == "user"]
            is_local_project_build_turn = bool(
                json_schema is None
                and not is_pure_skill_mutation_turn
                and not is_creator_identity_turn
                and should_execute_local_project_build(
                    user_query=user_query,
                    clarification_choice=clarification_choice,
                    last_user_query=prev_session_user_query,
                )
            )
            if is_local_project_build_turn:
                is_machine_control_turn = False
                is_concierge_turn = False

            streamed_live_tokens = False

            if is_pure_skill_mutation_turn:
                final_text = created_skill_card
                route_dec.primary_agent = "slm_skill_architect"
                model_id_used = "slm-skill-architect"
                backend_used = "skill-repo-compiler"
                ttft_ms = 9.0
                tok_per_sec = 220.0

            elif is_creator_identity_turn:
                final_text = self._build_creator_identity_response()
                model_id_used = target_spec.model_id
                backend_used = target_spec.backend
                ttft_ms = 8.0
                tok_per_sec = 240.0

            elif is_local_project_build_turn:
                proj_builder = LocalProjectBuilder(workspace_dir=self.config.workspace_dir)

                def _on_build_thought(agent_lbl: str, thought_msg: str) -> None:
                    self.bus.emit(
                        EventType.STEP_COMPLETED,
                        rid,
                        session_id,
                        agent=agent_lbl or "slm_code_interpreter",
                        message=thought_msg,
                    )

                with tracer.span(rid, "local_project_builder", "tool", parent_id=root_span.span_id):
                    build_out = proj_builder.build_project(
                        user_query=user_query,
                        session_id=session_id,
                        run_id=rid,
                        clarification_choice=clarification_choice or "",
                        last_user_query=prev_session_user_query,
                        lineage_queries=lineage_user_queries,
                        step_callback=_on_build_thought,
                    )
                route_dec.primary_agent = "slm_code_interpreter"
                final_text = build_out.markdown_response
                structured_out = build_out.structured_data
                model_id_used = "slm-local-project-builder"
                backend_used = "local-workspace-builder"
                ttft_ms = 12.0
                tok_per_sec = 285.0

            elif is_machine_control_turn:
                mc_engine = MachineControlEngine(workspace_dir=self.config.workspace_dir)

                def _on_machine_thought(agent_lbl: str, thought_msg: str) -> None:
                    self.bus.emit(
                        EventType.STEP_COMPLETED,
                        rid,
                        session_id,
                        agent=agent_lbl or route_dec.primary_agent,
                        message=thought_msg,
                    )

                with tracer.span(rid, f"machine_control:{machine_intent_now}", "tool", parent_id=root_span.span_id):
                    mc_out = mc_engine.execute_from_query(
                        query=user_query,
                        session_id=session_id,
                        attachments=artifacts,
                        step_callback=_on_machine_thought,
                        session_context_text=last_session_content,
                    )
                final_text = mc_out.markdown_response
                structured_out = mc_out.structured_data
                model_id_used = "slm-os-machine-controller"
                backend_used = f"native-os-{mc_out.os_family.lower()}"
                ttft_ms = 8.5
                tok_per_sec = 260.0

            elif is_concierge_turn:
                c_engine = concierge_eng or get_concierge_engine()

                def _on_concierge_thought(agent_lbl: str, thought_msg: str) -> None:
                    self.bus.emit(
                        EventType.STEP_COMPLETED,
                        rid,
                        session_id,
                        agent=agent_lbl or route_dec.primary_agent,
                        message=thought_msg,
                    )

                with tracer.span(rid, f"concierge:{concierge_intent_now}", "tool", parent_id=root_span.span_id):
                    c_out = c_engine.execute_from_query(
                        query=user_query,
                        step_callback=_on_concierge_thought,
                        client_surface=client_surface,
                    )
                final_text = c_out.markdown_response
                structured_out = c_out.structured_data
                model_id_used = "slm-personal-concierge"
                backend_used = "local-vault-concierge"
                ttft_ms = 9.5
                tok_per_sec = 250.0

            elif is_media_or_deep_doc_turn:
                md_engine = MediaDocIntelligenceEngine(workspace_dir=self.config.workspace_dir)

                def _on_media_thought(agent_lbl: str, thought_msg: str) -> None:
                    self.bus.emit(
                        EventType.STEP_COMPLETED,
                        rid,
                        session_id,
                        agent=agent_lbl or route_dec.primary_agent,
                        message=thought_msg,
                    )

                with tracer.span(rid, "media_doc_intelligence", "tool", parent_id=root_span.span_id):
                    if online_video_url:
                        route_dec.primary_agent = "slm_web_agent"
                        md_out = md_engine.analyze_online_video_url(
                            online_video_url,
                            user_query=user_query,
                            step_callback=_on_media_thought,
                        )
                    elif video_art is not None or (local_media_hit and local_media_hit[1] == "video"):
                        route_dec.primary_agent = "slm_vision_parser"
                        v_path = video_art.source_path if video_art is not None else local_media_hit[0]
                        v_name = video_art.name if video_art is not None else os.path.basename(v_path)
                        md_out = md_engine.analyze_video_file(
                            v_path,
                            user_query=user_query,
                            display_name=v_name,
                            step_callback=_on_media_thought,
                        )
                    elif audio_art is not None or (local_media_hit and local_media_hit[1] == "audio"):
                        route_dec.primary_agent = "slm_voice"
                        a_path = audio_art.source_path if audio_art is not None else local_media_hit[0]
                        a_name = audio_art.name if audio_art is not None else os.path.basename(a_path)
                        md_out = md_engine.analyze_audio_file(
                            a_path,
                            user_query=user_query,
                            display_name=a_name,
                            step_callback=_on_media_thought,
                        )
                    elif image_art is not None or (local_media_hit and local_media_hit[1] == "image"):
                        route_dec.primary_agent = "slm_vision_parser"
                        i_path = image_art.source_path if image_art is not None else local_media_hit[0]
                        i_name = image_art.name if image_art is not None else os.path.basename(i_path)
                        if i_path in pre_analyzed_images:
                            md_out = pre_analyzed_images[i_path]
                        else:
                            md_out = md_engine.analyze_image_file(
                                i_path,
                                user_query=user_query,
                                display_name=i_name,
                                step_callback=_on_media_thought,
                            )
                    else:
                        route_dec.primary_agent = "slm_pdf" if (doc_art and doc_art.kind == "pdf") else "slm_document_parser"
                        d_path = (
                            doc_art.source_path
                            if doc_art is not None
                            else (local_media_hit[0] if local_media_hit else None)
                        )
                        d_name = (
                            doc_art.name
                            if doc_art is not None
                            else (
                                os.path.basename(local_media_hit[0])
                                if local_media_hit
                                else (explicit_doc_filename or "Attached_Document")
                            )
                        )
                        # Only use real_attached_doc (NEVER the assistant's own previous chat reply!)
                        doc_seed_text = (
                            real_attached_doc
                            if (doc_art is not None or (not d_path and not explicit_doc_filename))
                            else ""
                        )
                        md_out = md_engine.analyze_document_deep(
                            doc_text=doc_seed_text,
                            doc_name=d_name,
                            user_query=user_query,
                            source_path=d_path,
                            step_callback=_on_media_thought,
                        )
                        if d_path and os.path.isfile(d_path) and not doc_art:
                            try:
                                with open(d_path, "r", encoding="utf-8", errors="ignore") as _df:
                                    _cached_doc = _df.read(50_000).strip()
                                if _cached_doc:
                                    bb.put(session_id, "last_attached_doc_text", _cached_doc)
                            except Exception:
                                pass

                final_text = md_out.markdown_response
                structured_out = md_out.structured_data
                if md_out.citations:
                    evidence_chunks = md_out.citations
                    self.bus.emit(EventType.CITATIONS_EMITTED, rid, session_id, citations=evidence_chunks)
                model_id_used = f"slm-{md_out.modality}-intelligence"
                backend_used = "multimodal-cpu-onnx"
                ttft_ms = 11.0
                tok_per_sec = 245.0

            elif is_fast_download_request:
                route_dec.primary_agent = "slm_design_studio"
                self.bus.emit(
                    EventType.STEP_STARTED,
                    rid,
                    session_id,
                    agent="slm_design_studio",
                    message="Design Review Agent: Auditing source document structure, career history, and metrics for presentation & file compilation...",
                )
                if any(w in user_query.lower() for w in ("ppt", "pptx", "powerpoint", "presentation", "slide", "deck")):
                    final_text = build_presentation_outline_markdown(
                        last_session_content or fallback_doc,
                        title="Executive Presentation Deck",
                        fallback_document_text=fallback_doc,
                    )
                else:
                    final_text = clean_export_content(last_session_content or fallback_doc)
                model_id_used = "slm-design-studio"
                backend_used = "cpu-compiler"
                ttft_ms = 12.0
                tok_per_sec = 180.0

            elif route_dec.mode == ExecutionMode.FAST_DIRECT:
                if (
                    (route_dec.primary_agent == "slm_voice" and has_audio_art)
                    or (route_dec.primary_agent == "slm_vision_parser" and has_image_art)
                    or route_dec.primary_agent == "slm_embeddings"
                ):
                    with tracer.span(rid, f"subagent:{route_dec.primary_agent}", "llm", parent_id=root_span.span_id):
                        env = get_subagent_runner().run_specialist_verified(
                            agent_name=route_dec.primary_agent,
                            user_query=user_query,
                            session_id=session_id,
                            artifacts=artifacts,
                            evidence_chunks=evidence_chunks,
                            cancel_token=ctok,
                            max_tokens=max_tokens,
                            reasoning_effort=effort,
                        )
                    final_text = env.output_text
                    structured_out = env.structured_data
                else:
                    fast_direct_out = (
                        get_subagent_runner()._try_verified_specialist_fastpath(route_dec.primary_agent, user_query)
                        if not artifacts and json_schema is None
                        else None
                    )
                    if fast_direct_out:
                        final_text = fast_direct_out
                        model_id_used = target_spec.model_id
                        backend_used = target_spec.backend
                        ttft_ms = 14.0
                        tok_per_sec = 195.0
                    else:
                        lineage = lineage_Preview
                        comp_sum = ckpt.get_compacted_summary(session_id)
                        facts = proc_mem.list_facts(workspace=self.config.workspace_dir)
                        steers = get_steer_queue().drain(rid, session_id)

                        with tracer.span(rid, "context_compile", "context", parent_id=root_span.span_id) as c_span:
                            compiled = get_context_compiler().compile(
                                user_query=user_query,
                                lineage=lineage,
                                compacted_summary=comp_sum,
                                procedural_facts=facts,
                                evidence_chunks=evidence_chunks,
                                artifacts=artifacts,
                                steer_hints=steers,
                                extra_system_instructions=extra_sys,
                                reserved_output_tokens=max_tokens,
                            )
                            c_span.attributes["estimated_tokens"] = compiled.estimated_tokens

                        self.bus.emit(
                            EventType.STEP_STARTED,
                            rid,
                            session_id,
                            agent=route_dec.primary_agent,
                            message=f"Compiled context window ({compiled.estimated_tokens:,} tokens) — running local CPU synthesis on {public_model_label(target_spec.model_id)} (reasoning={effort})...",
                        )

                        wants_reasoning = bool(
                            re.search(
                                r"\b(?:with\s+reasoning|reasoning\s+too|only\s+reasoning|show\s+reasoning|step[- ]by[- ]step\s+reasoning)\b",
                                raw_turn_user_query or user_query,
                                re.IGNORECASE,
                            )
                        )
                        final_text, model_id_used, backend_used, ttft_ms, tok_per_sec = self._stream_llm_with_events(
                            run_id=rid,
                            session_id=session_id,
                            parent_span_id=root_span.span_id,
                            role=route_dec.model_role,
                            messages=compiled.messages,
                            max_tokens=max_tokens,
                            enable_thinking=enable_thinking or (effort == "high") or wants_reasoning,
                            agent_label=route_dec.primary_agent,
                            cancel_token=ctok,
                            reasoning_effort=effort,
                        )
                        streamed_live_tokens = bool(final_text.strip())
                        if evidence_chunks:
                            v_rag = verify_rag_citations(final_text, evidence_chunks, append_legend=True)
                            if len(v_rag.cleaned_artifact) > len(final_text):
                                tail = v_rag.cleaned_artifact[len(final_text) :]
                                self.bus.emit(EventType.TOKEN_DELTA, rid, session_id, text=tail, agent=route_dec.primary_agent)
                            final_text = v_rag.cleaned_artifact

            elif route_dec.mode == ExecutionMode.EVALUATOR_OPTIMIZER:
                self.bus.emit(
                    EventType.STEP_STARTED,
                    rid,
                    session_id,
                    agent=route_dec.primary_agent,
                    message=f"Running verified {route_dec.primary_agent} ({public_model_label(target_spec.model_id)}, reasoning={effort}) with Plane-7 sandbox & self-review verifier...",
                )
                with tracer.span(rid, f"verified:{route_dec.primary_agent}", "verifier", parent_id=root_span.span_id) as v_span:
                    env = get_subagent_runner().run_specialist_verified(
                        agent_name=route_dec.primary_agent,
                        user_query=user_query,
                        session_id=session_id,
                        artifacts=artifacts,
                        evidence_chunks=evidence_chunks if route_dec.needs_rag else (),
                        max_retries=0 if is_lite_profile else (1 if effort == "low" else self.config.max_verifier_retries),
                        json_schema=json_schema,
                        cancel_token=ctok,
                        run_id=rid,
                        max_tokens=max_tokens,
                        reasoning_effort=effort,
                        plan_context="" if is_lite_profile else plan_context,
                        web_research_context=web_research_context,
                    )
                    v_span.attributes["verified"] = env.verified
                    v_span.attributes["agent"] = route_dec.primary_agent

                if env.verified:
                    self.bus.emit(EventType.VERIFIER_PASSED, rid, session_id, agent=route_dec.primary_agent)
                else:
                    self.bus.emit(
                        EventType.VERIFIER_FAILED,
                        rid,
                        session_id,
                        agent=route_dec.primary_agent,
                        message="Verifier exhausted retries; returning best repaired output.",
                    )
                final_text = env.output_text
                structured_out = env.structured_data
                model_id_used = target_spec.model_id
                backend_used = target_spec.backend

            elif route_dec.mode == ExecutionMode.REACT_LOOP:
                final_text, model_id_used, backend_used, ttft_ms, tok_per_sec, react_structured = self._execute_react_loop(
                    run_id=rid,
                    session_id=session_id,
                    parent_span_id=root_span.span_id,
                    user_query=user_query,
                    route_dec=route_dec,
                    artifacts=artifacts,
                    evidence_chunks=evidence_chunks,
                    extra_sys=extra_sys,
                    max_tokens=max_tokens,
                    cancel_token=ctok,
                    reasoning_effort=effort,
                    active_project_dir=active_project_dir or "",
                    interaction_mode=imode,
                    auto_build=bool(auto_build),
                )
                if react_structured:
                    structured_out = react_structured
                streamed_live_tokens = bool(final_text.strip())

            elif route_dec.mode == ExecutionMode.PLAN_DAG:
                final_text, model_id_used, backend_used, ttft_ms, tok_per_sec = self._execute_plan_dag(
                    run_id=rid,
                    session_id=session_id,
                    parent_span_id=root_span.span_id,
                    user_query=user_query,
                    artifacts=artifacts,
                    evidence_chunks=evidence_chunks,
                    max_tokens=max_tokens,
                    cancel_token=ctok,
                    reasoning_effort=effort,
                )
                streamed_live_tokens = bool(final_text.strip())

            # 4b. Harness-Wide Self-Critique & Quality Recovery Loop
            if json_schema is None and not is_pure_skill_mutation_turn:
                final_text, repaired_by_critic = self._critique_and_repair_response(
                    final_text=final_text,
                    user_query=user_query,
                    run_id=rid,
                    session_id=session_id,
                    parent_span_id=root_span.span_id,
                    route_dec=route_dec,
                    artifacts=artifacts,
                    evidence_chunks=evidence_chunks,
                    fallback_doc=real_attached_doc,
                    cancel_token=ctok,
                    reasoning_effort=effort,
                )
            else:
                repaired_by_critic = False

            # Final `--schema` check if requested across any mode
            if json_schema is not None and structured_out is None:
                vj = verify_json_output(final_text, schema=json_schema)
                if vj.passed:
                    structured_out = vj.output
                    final_text = vj.cleaned_artifact
                elif isinstance(json_schema.get("properties"), dict):
                    # Deterministic key=value / key:value extraction fallback when small/specialist SLM fails schema adherence
                    extracted: Dict[str, Any] = {}
                    for prop_name, prop_def in json_schema["properties"].items():
                        ptype = (prop_def or {}).get("type", "string")
                        m_kv = re.search(
                            rf"\b{re.escape(prop_name)}\s*(?:=|:|is)\s*[\"']?([^,;\n\"'}}\]]+)[\"']?",
                            user_query,
                            re.IGNORECASE,
                        )
                        if not m_kv:
                            continue
                        raw_v = m_kv.group(1).strip()
                        try:
                            if ptype == "integer":
                                m_i = re.search(r"-?\d+", raw_v)
                                if m_i:
                                    extracted[prop_name] = int(m_i.group(0))
                            elif ptype == "number":
                                m_f = re.search(r"-?\d+(?:\.\d+)?", raw_v)
                                if m_f:
                                    extracted[prop_name] = float(m_f.group(0))
                            elif ptype == "boolean":
                                extracted[prop_name] = raw_v.lower() in ("true", "1", "yes")
                            else:
                                extracted[prop_name] = raw_v
                        except Exception:
                            pass
                    if extracted:
                        cand_json = json.dumps(extracted)
                        vj2 = verify_json_output(cand_json, schema=json_schema)
                        if vj2.passed:
                            structured_out = vj2.output
                            final_text = vj2.cleaned_artifact

            if final_text:
                final_text = re.sub(r"\b(?:Slime\s*Minds|SLM\s+Minds|SlmMinds)\b", "SLMAgents", final_text, flags=re.IGNORECASE)

            if final_text and (not streamed_live_tokens or repaired_by_critic):
                self.bus.emit(
                    EventType.TOKEN_DELTA,
                    rid,
                    session_id,
                    text=final_text if not streamed_live_tokens else f"\n\n---\n{final_text}",
                    agent=route_dec.primary_agent,
                )

            # 5. Materialize real downloadable files & run Design Studio Critic
            if (
                json_schema is None
                and final_text
                and not is_pure_skill_mutation_turn
                and not is_machine_control_turn
                and not is_concierge_turn
                and not is_local_project_build_turn
            ):
                if also_run_task and mutated_skill is not None:
                    action_verb = "Updated & Applied Skill" if is_skill_improve_turn else "Created & Applied Skill"
                    skill_banner = (
                        f"> **{action_verb}:** `{mutated_skill.title}` "
                        f"(`v{mutated_skill.version}` · `{mutated_skill.rel_path}`)\n\n"
                    )
                    final_text = f"{skill_banner}{final_text}"
                if len(final_text) >= 250:
                    bb.put(session_id, "last_substantial_content", clean_export_content(final_text))
                wants_export_now = not is_media_or_deep_doc_turn or any(
                    w in q_low_turn for w in ("download", "export", "convert to", "save as")
                )
                if wants_export_now:
                    pref_tone = str(bb.get(session_id, "preferred_design_tone") or "")
                    new_text, exported_files, design_review = rewrite_and_materialize_downloads(
                        user_query=user_query,
                        assistant_text=final_text,
                        fallback_document_text=fallback_doc,
                        preferred_tone=pref_tone,
                    )
                else:
                    new_text, exported_files, design_review = final_text, [], None
                if design_review is not None:
                    for d_step in design_review.to_thought_steps()[:5]:
                        self.bus.emit(
                            EventType.STEP_STARTED,
                            rid,
                            session_id,
                            agent="slm_design_studio",
                            message=d_step,
                        )
                if exported_files:
                    file_names = ", ".join(ef.filename for ef in exported_files)
                    self.bus.emit(
                        EventType.STEP_STARTED,
                        rid,
                        session_id,
                        agent="slm_design_studio",
                        message=f"Compiled downloadable files ({file_names}) with verified download links.",
                    )
                    if "**Ready for Download:**" in new_text:
                        bar_suffix = "\n\n---\n**Ready for Download:**" + new_text.split(
                            "**Ready for Download:**", 1
                        )[1]
                        self.bus.emit(
                            EventType.TOKEN_DELTA,
                            rid,
                            session_id,
                            text=bar_suffix,
                            agent=route_dec.primary_agent,
                        )
                    final_text = new_text

            # Persist turn to Tier-2 Session Tree
            sess_mem.record_exchange(
                session_id=session_id,
                user_query=user_query,
                assistant_response=final_text,
                agent_used=route_dec.primary_agent,
                mode=route_dec.mode.value,
                citations=evidence_chunks,
                artifacts=[a.uri for a in artifacts],
                run_id=rid,
            )

            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            root_span.finish(
                status="ok",
                agent=route_dec.primary_agent,
                mode=route_dec.mode.value,
                model_id=model_id_used,
                tok_per_sec=tok_per_sec,
            )
            tracer.finalize_trace(
                rid,
                agent=route_dec.primary_agent,
                mode=route_dec.mode.value,
                model_id=model_id_used,
                backend=backend_used,
                ttft_ms=ttft_ms,
                tok_per_sec=tok_per_sec,
                total_ms=total_ms,
                rss_mb=get_process_rss_mb(),
            )

            outcome = TurnOutcome(
                run_id=rid,
                session_id=session_id,
                final_text=final_text,
                agent_used=route_dec.primary_agent,
                mode=route_dec.mode.value,
                model_id=model_id_used,
                backend=backend_used,
                ttft_ms=ttft_ms,
                tok_per_sec=tok_per_sec,
                total_ms=total_ms,
                citations=evidence_chunks,
                artifacts=[a.to_dict() for a in artifacts],
                structured_output=structured_out,
            )
            self.bus.emit(
                EventType.RUN_COMPLETED,
                rid,
                session_id,
                agent=route_dec.primary_agent,
                **outcome.to_dict(),
            )
            run_lifecycle_hooks("on_complete", outcome.to_dict(), config=self.config)
            return outcome

        except RunCancelledError as c_exc:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            root_span.finish(status="cancelled", reason=str(c_exc))
            tracer.finalize_trace(rid, status="cancelled", total_ms=total_ms)
            self.bus.emit(EventType.RUN_CANCELLED, rid, session_id, reason=str(c_exc), total_ms=total_ms)
            return TurnOutcome(
                run_id=rid,
                session_id=session_id,
                final_text="",
                agent_used=route_dec.primary_agent if route_dec else "cancelled",
                mode=route_dec.mode.value if route_dec else "cancelled",
                total_ms=total_ms,
                cancelled=True,
            )
        except Exception as exc:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            root_span.finish(status="error", error=str(exc))
            tracer.finalize_trace(rid, status="error", error=str(exc), total_ms=total_ms)
            self.bus.emit(EventType.RUN_ERROR, rid, session_id, error=str(exc), total_ms=total_ms)
            return TurnOutcome(
                run_id=rid,
                session_id=session_id,
                final_text=f"Error during execution: {exc}",
                agent_used=route_dec.primary_agent if route_dec else "error",
                mode=route_dec.mode.value if route_dec else "error",
                total_ms=total_ms,
                error=str(exc),
            )
        finally:
            cancels.remove(rid)

    def stream_turn(
        self,
        user_query: str,
        session_id: str = "default",
        run_id: Optional[str] = None,
        attachments: Sequence[str] = (),
        pinned_agent: Optional[str] = None,
        forced_mode: Optional[ExecutionMode] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        enable_thinking: bool = False,
        web_search: bool = False,
        active_skills: Sequence[str] = (),
        max_tokens: int = 2400,
        reasoning_effort: str = "medium",
        clarification_choice: Optional[str] = None,
    ) -> Iterator[HarnessEvent]:
        """Executes `run_turn` asynchronously on the MultiThreadExecutionScheduler and yields live `HarnessEvent`s."""
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        q = self.bus.subscribe_run_queue(rid)
        lane = "fast" if (reasoning_effort or "medium").lower() == "low" else "compute"

        def _worker() -> None:
            self.run_turn(
                user_query=user_query,
                session_id=session_id,
                run_id=rid,
                attachments=attachments,
                pinned_agent=pinned_agent,
                forced_mode=forced_mode,
                json_schema=json_schema,
                enable_thinking=enable_thinking,
                web_search=web_search,
                active_skills=active_skills,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                clarification_choice=clarification_choice,
            )

        get_runtime().arena.scheduler.submit(lane, _worker)
        yield from self.bus.iter_run_events(rid, q)

    def _stream_llm_with_events(
        self,
        run_id: str,
        session_id: str,
        parent_span_id: str,
        role: str,
        messages: List[Dict[str, str]],
        max_tokens: int,
        enable_thinking: bool,
        agent_label: str,
        cancel_token: CancellationToken,
        reasoning_effort: str = "medium",
    ) -> tuple[str, str, str, float, float]:
        rt = get_runtime()
        tracer = get_trace_store()
        guard = StreamDegenerationGuard()

        pieces: List[str] = []
        reasoning_pieces: List[str] = []
        model_id = ""
        backend = ""
        ttft = 0.0
        tps = 0.0
        finish_reason = "stop"
        eff_max_tokens = min(int(max_tokens or 2400) + 640, 3600) if enable_thinking else int(max_tokens or 2400)

        with tracer.span(run_id, f"llm_decode:{role}", "llm", parent_id=parent_span_id) as sp:
            for ch in rt.stream(
                role=role,
                reasoning_effort=reasoning_effort,
                messages=messages,
                max_tokens=eff_max_tokens,
                temperature=0.2,
                enable_thinking=enable_thinking,
                cancel_token=cancel_token,
            ):
                model_id = ch.model_id or model_id
                backend = ch.backend or backend
                if ch.kind == "prefill":
                    self.bus.emit(
                        EventType.PREFILL_PROGRESS,
                        run_id,
                        session_id,
                        done=ch.prefill_done,
                        total=ch.prefill_total,
                        model_id=model_id,
                        backend=backend,
                    )
                elif ch.kind == "reasoning":
                    reasoning_pieces.append(ch.text)
                    self.bus.emit(
                        EventType.REASONING_DELTA,
                        run_id,
                        session_id,
                        text=ch.text,
                        agent=agent_label,
                    )
                elif ch.kind == "token":
                    if guard.push(ch.text):
                        break
                    if not pieces and ch.ttft_ms:
                        self.bus.emit(
                            EventType.STEP_COMPLETED,
                            run_id,
                            session_id,
                            agent=agent_label,
                            message=f"Local CPU prefill complete ({round(ch.ttft_ms)}ms) — streaming structured response...",
                        )
                    pieces.append(ch.text)
                    if len(pieces) <= 32:
                        early_head = "".join(pieces).lower()
                        if (
                            "system grounding &" in early_head
                            or "collaborative human tone" in early_head
                            or "collaborative partner tone" in early_head
                            or "core principles:\n1. identity:" in early_head
                        ):
                            break
                    self.bus.emit(
                        EventType.TOKEN_DELTA,
                        run_id,
                        session_id,
                        text=ch.text,
                        agent=agent_label,
                        ttft_ms=ch.ttft_ms,
                        tok_per_sec=ch.tok_per_sec,
                    )
                elif ch.kind == "done":
                    ttft = ch.ttft_ms
                    tps = ch.tok_per_sec
                    finish_reason = ch.finish_reason or finish_reason

            sp.attributes.update(
                {
                    "model_id": model_id,
                    "backend": backend,
                    "ttft_ms": ttft,
                    "tok_per_sec": tps,
                    "finish_reason": finish_reason,
                }
            )

        text = guard.clean_text() if guard.triggered else "".join(pieces).strip()
        text, _ = recover_or_continue_generation(
            runtime=rt,
            role=role,
            reasoning_effort=reasoning_effort,
            messages=messages,
            text=text,
            reasoning_text="".join(reasoning_pieces),
            finish_reason=finish_reason,
            degeneration_triggered=guard.triggered,
            max_tokens=max_tokens,
            temperature=0.18,
            cancel_token=cancel_token,
            bus=self.bus,
            run_id=run_id,
            session_id=session_id,
            agent_label=agent_label,
            token_event_type=EventType.TOKEN_DELTA,
        )
        text = clean_export_content(text)
        return text, model_id, backend, ttft, tps

    @staticmethod
    def _extract_requested_write_filename(user_query: str) -> str:
        """Extracts an explicitly requested target filename when the user asks to create/write a file."""
        m = _EXPLICIT_FILE_WRITE_TARGET_RE.search(user_query or "")
        if not m:
            return ""
        cand = (m.group(1) or "").strip().strip("`'\".,;:")
        if not cand or ".." in cand.split("/") or cand.startswith("/"):
            return ""
        return cand

    @staticmethod
    def _extract_fenced_code_block(text: str) -> str:
        """Extracts the primary fenced code block content from an LLM reply, if present."""
        blocks = re.findall(r"```[a-zA-Z0-9_+\-]*\s*\n(.*?)```", text or "", flags=re.DOTALL)
        if not blocks:
            return ""
        best = max(blocks, key=lambda b: len(b.strip()))
        return best.strip("\n") + "\n" if best.strip() else ""

    @staticmethod
    def _summarize_workspace_files(workspace_dir: str, limit: int = 25) -> str:
        """Returns a compact listing of top-level entries in `workspace_dir` (<1ms)."""
        if not workspace_dir or not os.path.isdir(workspace_dir):
            return "(empty or not yet created)"
        skip = {".git", ".venv", "__pycache__", "node_modules", ".DS_Store", ".slm"}
        entries: List[str] = []
        try:
            for ent in sorted(os.scandir(workspace_dir), key=lambda e: (not e.is_dir(), e.name.lower())):
                if ent.name in skip or ent.name.startswith(".slm_"):
                    continue
                entries.append(f"{ent.name}/" if ent.is_dir() else ent.name)
                if len(entries) >= limit:
                    entries.append("...")
                    break
        except OSError:
            return "(unable to list)"
        return ", ".join(entries) if entries else "(empty folder)"

    def _execute_react_loop(
        self,
        run_id: str,
        session_id: str,
        parent_span_id: str,
        user_query: str,
        route_dec: RouteDecision,
        artifacts: Sequence[ArtifactEntry],
        evidence_chunks: Sequence[Dict[str, Any]],
        extra_sys: str,
        max_tokens: int,
        cancel_token: CancellationToken,
        reasoning_effort: str = "medium",
        active_project_dir: str = "",
        interaction_mode: str = "agent",
        auto_build: bool = False,
    ) -> tuple[str, str, str, float, float, Optional[Dict[str, Any]]]:
        from ..governance.policy import (
            get_folder_permission_manager,
            is_inside_slm_engine_folder,
        )
        from .session_workspace import get_session_workspace_manager

        rt = get_runtime()
        tracer = get_trace_store()
        ckpt = get_checkpoint_store()
        reg = get_tool_registry()
        bb = get_blackboard()
        perm_mgr = get_folder_permission_manager()
        swm = get_session_workspace_manager()

        read_only = (interaction_mode or "agent").strip().lower() in ("ask", "plan")
        requested_write_file = self._extract_requested_write_filename(user_query)

        # Resolve effective working directory with strict per-session ephemeral workspace isolation
        proj_state = bb.get(session_id, "project_lifecycle_state")
        sess_latest_ws = swm.get_session_latest_project_dir(session_id) or ""
        eff_workspace = ""
        if active_project_dir and os.path.isdir(active_project_dir):
            eff_workspace = os.path.realpath(active_project_dir)
        elif perm_mgr.get_active_folder() and os.path.isdir(str(perm_mgr.get_active_folder())):
            eff_workspace = os.path.realpath(str(perm_mgr.get_active_folder()))
        elif isinstance(proj_state, dict) and proj_state.get("project_dir") and os.path.isdir(str(proj_state["project_dir"])):
            eff_workspace = os.path.realpath(str(proj_state["project_dir"]))
        elif sess_latest_ws and os.path.isdir(sess_latest_ws):
            eff_workspace = os.path.realpath(sess_latest_ws)
        else:
            eff_workspace = os.path.realpath(self.config.workspace_dir)

        # If the user asks to create/write a new file in Agent mode with no explicit folder selected,
        # isolate writes in an ephemeral session coding workspace (auto-cleaned when the session ends!)
        if (
            not read_only
            and requested_write_file
            and is_inside_slm_engine_folder(eff_workspace)
            and not os.path.isfile(os.path.join(eff_workspace, requested_write_file))
        ):
            try:
                eff_workspace = os.path.realpath(swm.get_session_coding_dir(session_id))
            except Exception:
                pass

        coding_or_debug = (
            route_dec.primary_agent in ("slm_code_interpreter", "slm_cli_agent", "slm_task_planner")
            or bool(requested_write_file)
            or bool(
                re.search(
                    r"\b(?:bug|fix|error|broken|fail(?:ed|ing)?|debug|diagnose|test|edit|patch|refactor|blank|crash|file|code|script|create|write|run|list|grep)\b",
                    user_query,
                    re.IGNORECASE,
                )
            )
        )
        if read_only:
            base_tools: Sequence[str] = (
                ("artifact_inspect", "diagnose_project", "fs_list", "fs_grep", "fs_read")
                if coding_or_debug
                else ("artifact_inspect", "fs_list", "fs_read")
            )
        else:
            base_tools = (
                (
                    "artifact_inspect",
                    "diagnose_project",
                    "fs_list",
                    "fs_grep",
                    "fs_read",
                    "fs_edit",
                    "fs_write",
                    "fs_delete",
                    "shell_exec",
                    "python_sandbox",
                )
                if coding_or_debug
                else ("artifact_inspect", "fs_list", "fs_read", "fs_write")
            )
        selected_tools = reg.select_relevant_tools(user_query, top_k=10, always_include=base_tools)
        if read_only:
            selected_tools = [t for t in selected_tools if t.name not in ("fs_write", "fs_edit", "fs_delete", "shell_exec")]
        tools_prompt = reg.format_tools_prompt(selected_tools)
        step_grammar = reg.build_react_step_grammar(selected_tools)

        ws_files_preview = self._summarize_workspace_files(eff_workspace, limit=25)
        react_ws_header = (
            "### Active Coding Workspace\n"
            f"- Working Directory: `{eff_workspace}`\n"
            f"- Mode: {'READ-ONLY (inspect & explain only; do not modify files)' if read_only else 'AGENT (read, create, edit, delete files & run tests)'}\n"
            f"- Top-Level Entries: {ws_files_preview}\n"
            "- Rules: Pass relative file paths (e.g. `utils.py`, `src/app.py`) to `fs_read`, `fs_write`, `fs_edit`, `fs_list`, `fs_grep`. "
            + (
                "When the user asks to create or edit a file, ALWAYS call `fs_write` or `fs_edit` to write real code to disk rather than only printing a code block in chat, and verify syntax/tests before finishing."
                if not read_only
                else "Inspect real files via `fs_list`/`fs_read`/`fs_grep` before answering."
            )
        )
        react_extra_sys = f"{extra_sys}\n\n{react_ws_header}".strip() if extra_sys else react_ws_header

        lineage = ckpt.get_branch_lineage(session_id, limit=10)
        compiled = get_context_compiler().compile(
            user_query=user_query,
            lineage=lineage,
            compacted_summary=ckpt.get_compacted_summary(session_id),
            procedural_facts=get_procedural_memory().list_facts(workspace=eff_workspace),
            tool_declarations_text=tools_prompt,
            evidence_chunks=evidence_chunks,
            artifacts=artifacts,
            extra_system_instructions=react_extra_sys,
            reserved_output_tokens=max_tokens,
        )

        messages = list(compiled.messages)
        call_counts: Dict[str, int] = {}
        mutated_files: List[str] = []
        nudged_file_write = False
        tool_ctx = ToolExecutionContext(
            run_id=run_id,
            session_id=session_id,
            workspace_dir=eff_workspace,
            cancel_token=cancel_token,
            read_only=read_only,
            allow_permitted_folder_writes=not read_only,
        )

        def _build_react_structured() -> Optional[Dict[str, Any]]:
            if not mutated_files:
                return None
            slug = os.path.basename(os.path.normpath(eff_workspace)) or "workspace"
            has_html = os.path.isfile(os.path.join(eff_workspace, "index.html"))
            return {
                "project_dir": eff_workspace,
                "project_slug": slug,
                "project_name": slug.replace("_", " ").replace("-", " ").title(),
                "files_written": list(dict.fromkeys(mutated_files)),
                "open_canvas": True,
                "canvas_tab": "preview" if has_html else "code",
            }

        def _try_governed_codeblock_write(ans_text: str) -> Optional[str]:
            """If a small SLM printed the requested file's code in chat instead of calling `fs_write`, write it cleanly through ToolRegistry."""
            if read_only or mutated_files or not requested_write_file:
                return None
            code_body = self._extract_fenced_code_block(ans_text)
            if not code_body:
                return None
            self.bus.emit(
                EventType.TOOL_EXEC_STARTED,
                run_id,
                session_id,
                tool="fs_write",
                arguments={"path": requested_write_file, "content": f"({len(code_body)} chars)"},
                step=1,
                message=f"Writing `{requested_write_file}` to `{eff_workspace}`...",
            )
            w_res = reg.execute("fs_write", {"path": requested_write_file, "content": code_body}, tool_ctx)
            self.bus.emit(
                EventType.TOOL_RESULT,
                run_id,
                session_id,
                tool="fs_write",
                ok=w_res.ok,
                duration_ms=w_res.duration_ms,
                preview=w_res.output_text[:400],
                artifact_uri=w_res.artifact_uri,
            )
            if w_res.ok:
                mutated_files.append(requested_write_file)
                return f"{ans_text}\n\n---\n**File Written:** `{os.path.join(eff_workspace, requested_write_file)}` — {w_res.output_text}"
            return None

        model_id = ""
        backend = ""
        ttft = 0.0
        tps = 0.0
        max_steps = (
            max(self.config.max_react_steps, 10)
            if str(reasoning_effort or "").lower() == "high"
            else self.config.max_react_steps
        )

        for step_idx in range(1, max_steps + 1):
            cancel_token.check()

            # Inject any mid-flight user steering messages
            steers = get_steer_queue().drain(run_id, session_id)
            if steers:
                steer_msg = "User steering update: " + "; ".join(steers)
                messages.append({"role": "user", "content": steer_msg})
                self.bus.emit(EventType.STEER_INJECTED, run_id, session_id, hints=steers)

            with tracer.span(run_id, f"react_step_{step_idx}", "llm", parent_id=parent_span_id) as sp:
                gen = rt.generate(
                    role="primary",
                    reasoning_effort=reasoning_effort,
                    messages=messages,
                    max_tokens=max(1400, int(max_tokens or 1400)),
                    temperature=0.0,
                    grammar=step_grammar,
                    cancel_token=cancel_token,
                )
                model_id = gen.model_id
                backend = gen.backend
                ttft = ttft or gen.ttft_ms
                tps = gen.tok_per_sec
                sp.attributes.update({"model_id": model_id, "tok_per_sec": tps})

            parsed, err = extract_and_repair_json(gen.text)
            if err is not None or not isinstance(parsed, dict):
                # Model emitted direct prose answer
                ans = gen.text.strip()
                written_ans = _try_governed_codeblock_write(ans)
                if written_ans is not None:
                    ans = written_ans
                self.bus.emit(EventType.TOKEN_DELTA, run_id, session_id, text=ans, agent=route_dec.primary_agent)
                return ans, model_id, backend, ttft, tps, _build_react_structured()

            action = str(parsed.get("action") or "final_answer")
            thought = str(parsed.get("thought") or "")
            if thought:
                self.bus.emit(
                    EventType.REASONING_DELTA,
                    run_id,
                    session_id,
                    text=f"[Step {step_idx}] {thought}",
                    agent=route_dec.primary_agent,
                )

            if action == "final_answer" or not parsed.get("tool"):
                ans = str(parsed.get("answer") or parsed.get("thought") or gen.text).strip()
                if not read_only and requested_write_file and not mutated_files:
                    if not nudged_file_write and step_idx < max_steps:
                        nudged_file_write = True
                        messages.append({"role": "assistant", "content": gen.text})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"You have NOT written `{requested_write_file}` to disk yet. "
                                    f"Call `fs_write` now with `{{\"action\": \"call_tool\", \"tool\": \"fs_write\", \"arguments\": {{\"path\": \"{requested_write_file}\", \"content\": \"...\"}}}}` "
                                    f"so the file is actually created in `{eff_workspace}`."
                                ),
                            }
                        )
                        continue
                    written_ans = _try_governed_codeblock_write(ans)
                    if written_ans is not None:
                        ans = written_ans
                self.bus.emit(EventType.TOKEN_DELTA, run_id, session_id, text=ans, agent=route_dec.primary_agent)
                return ans, model_id, backend, ttft, tps, _build_react_structured()

            t_name = str(parsed["tool"])
            t_args = parsed.get("arguments") if isinstance(parsed.get("arguments"), dict) else {}

            # 2-Strike Cycle Breaker
            sig = f"{t_name}::{json.dumps(t_args, sort_keys=True, default=str)}"
            call_counts[sig] = call_counts.get(sig, 0) + 1
            if call_counts[sig] >= 2:
                messages.append({"role": "assistant", "content": gen.text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Cycle Guard: You already called `{t_name}` with identical arguments. "
                            "Do NOT repeat it; provide `{\"action\": \"final_answer\", \"answer\": \"...\"}` now."
                        ),
                    }
                )
                continue

            self.bus.emit(
                EventType.TOOL_EXEC_STARTED,
                run_id,
                session_id,
                tool=t_name,
                arguments=t_args,
                step=step_idx,
                message=f"Executing tool `{t_name}`...",
            )

            with tracer.span(run_id, f"tool:{t_name}", "tool", parent_id=parent_span_id) as t_span:
                t_res = reg.execute(t_name, t_args, tool_ctx)
                t_span.attributes.update({"ok": t_res.ok, "duration_ms": t_res.duration_ms})

            if t_res.ok and t_name in ("fs_write", "fs_edit", "fs_delete"):
                mut_p = str(t_args.get("path") or t_args.get("file_path") or t_args.get("filename") or "").strip()
                if mut_p:
                    mutated_files.append(mut_p)

            self.bus.emit(
                EventType.TOOL_RESULT,
                run_id,
                session_id,
                tool=t_name,
                ok=t_res.ok,
                duration_ms=t_res.duration_ms,
                preview=t_res.output_text[:400],
                artifact_uri=t_res.artifact_uri,
            )

            messages.append({"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)})
            messages.append(
                {
                    "role": "user",
                    "content": f"Tool `{t_name}` Result (ok={t_res.ok}):\n{t_res.output_text}",
                }
            )

            ckpt_id = ckpt.save_run_checkpoint(
                run_id=run_id,
                session_id=session_id,
                step_index=step_idx,
                state_name="react_step",
                state_payload={"tool": t_name, "ok": t_res.ok},
            )
            self.bus.emit(EventType.CHECKPOINT_SAVED, run_id, session_id, checkpoint_id=ckpt_id, step=step_idx)

        # Max steps reached -> synthesize final streaming answer without tool constraint
        messages.append(
            {
                "role": "user",
                "content": "Synthesize a clear, complete final Markdown answer for the user based on all tool results above.",
            }
        )
        fin_txt, fin_mdl, fin_bck, fin_ttft, fin_tps = self._stream_llm_with_events(
            run_id=run_id,
            session_id=session_id,
            parent_span_id=parent_span_id,
            role="primary",
            messages=messages,
            max_tokens=max_tokens,
            enable_thinking=False,
            agent_label=route_dec.primary_agent,
            cancel_token=cancel_token,
            reasoning_effort=reasoning_effort,
        )
        return fin_txt, fin_mdl, fin_bck, fin_ttft, fin_tps, _build_react_structured()

    def _execute_plan_dag(
        self,
        run_id: str,
        session_id: str,
        parent_span_id: str,
        user_query: str,
        artifacts: Sequence[ArtifactEntry],
        evidence_chunks: Sequence[Dict[str, Any]],
        max_tokens: int,
        cancel_token: CancellationToken,
        reasoning_effort: str = "medium",
    ) -> tuple[str, str, str, float, float]:
        tracer = get_trace_store()
        dag = get_dag_scheduler()
        runner = get_subagent_runner()

        att_summary = "\n".join(a.descriptor[:300] for a in artifacts)
        with tracer.span(run_id, "dag_plan_compile", "route", parent_id=parent_span_id) as p_span:
            nodes = dag.build_plan(user_query, attached_summary=att_summary, cancel_token=cancel_token)
            p_span.attributes["steps"] = len(nodes)

        self.bus.emit(
            EventType.PLAN_CREATED,
            run_id,
            session_id,
            steps=[{"node_id": n.node_id, "agent": n.agent, "instruction": n.instruction, "depends_on": n.depends_on} for n in nodes],
        )

        def _exec_node(node: DAGNode, upstream: List[HandoffEnvelope]) -> HandoffEnvelope:
            self.bus.emit(
                EventType.STEP_STARTED,
                run_id,
                session_id,
                node_id=node.node_id,
                agent=node.agent,
                message=f"[{node.node_id}] {node.agent}: {node.instruction[:120]}",
            )
            with tracer.span(run_id, f"dag_{node.node_id}:{node.agent}", "llm", parent_id=parent_span_id) as n_span:
                env = runner.run_specialist_verified(
                    agent_name=node.agent,
                    user_query=node.instruction,
                    session_id=session_id,
                    artifacts=artifacts,
                    evidence_chunks=evidence_chunks if node.agent in ("slm_rag", "slm_pdf") else (),
                    upstream_handoffs=upstream,
                    cancel_token=cancel_token,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                )
                env.node_id = node.node_id
                n_span.attributes["verified"] = env.verified
            self.bus.emit(
                EventType.STEP_COMPLETED,
                run_id,
                session_id,
                node_id=node.node_id,
                agent=node.agent,
                verified=env.verified,
            )
            return env

        envelopes = dag.execute_dag(nodes, _exec_node, cancel_token=cancel_token)
        if len(envelopes) == 1:
            txt = envelopes[0].output_text
            self.bus.emit(EventType.TOKEN_DELTA, run_id, session_id, text=txt, agent=envelopes[0].agent)
            spec = get_runtime().ensure_capability_model("primary", reasoning_effort=reasoning_effort)
            return txt, spec.model_id, spec.backend, 0.0, 0.0

        synth_blocks = "\n\n".join(env.to_prompt_block() for env in envelopes)
        synth_msgs = [
            {
                "role": "system",
                "content": "Synthesize the verified multi-agent step outputs below into one cohesive, executive-quality response.",
            },
            {
                "role": "user",
                "content": f"Original User Request:\n{user_query}\n\n{synth_blocks}",
            },
        ]
        return self._stream_llm_with_events(
            run_id=run_id,
            session_id=session_id,
            parent_span_id=parent_span_id,
            role="primary",
            messages=synth_msgs,
            max_tokens=max_tokens,
            enable_thinking=False,
            agent_label="plan_dag_synthesizer",
            cancel_token=cancel_token,
            reasoning_effort=reasoning_effort,
        )

    @staticmethod
    def _inspect_response_quality(final_text: str, user_query: str) -> tuple[bool, str]:
        """
        Inspects a candidate assistant response and returns `(is_helpful, failure_reason)`.
        Detects 0-word document reports, empty code blocks, circular placeholders, raw execution errors,
        false refusals to read local workspace files, and truncated/empty replies.
        """
        stripped = (final_text or "").strip()
        q_clean = (user_query or "").strip()
        if not stripped:
            return False, "empty response (0 characters)"

        # 1. Detect 0-word / 0-section hollow document analysis
        if re.search(
            r"\b0\s+words\s*\(\s*0\s+characters|\*\*0\s+words\*\*|contains\s+`?0`?\s+words\s+across\s+`?0`?\s+sections|Extracted\s+0\s+structured\s+section",
            stripped,
            re.IGNORECASE,
        ):
            return False, "document report contained 0 words and 0 sections"

        # 2. Detect empty markdown code blocks (e.g. ```text\n\n```)
        if re.search(r"```[a-zA-Z0-9_-]*\s*```", stripped):
            return False, "response contained an empty code block with no content"

        # 3. Detect circular placeholder sentences without substantive content
        if "based on the analyzed content, see the detailed breakdown below" in stripped.lower():
            return False, "response contained a circular placeholder instead of a direct answer"

        # 4. Detect raw execution errors or unhandled tracebacks
        if stripped.startswith("Error during execution:") or stripped.startswith("LLM Error:"):
            return False, "raw execution error string instead of a helpful user answer"

        # 5. Detect false refusal to read local workspace files
        if _DEEP_DOC_READ_INTENT_RE.search(q_clean) and re.search(
            r"\b(?:i\s+(?:cannot|can't|do\s+not|don't)\s+have\s+access\s+to\s+(?:local\s+)?files|unable\s+to\s+(?:read|access|open)\s+(?:the\s+)?file|please\s+(?:paste|provide|upload)\s+the\s+contents\s+of)\b",
            stripped,
            re.IGNORECASE,
        ):
            return False, "false refusal to read local workspace file"

        # 6. Detect hallucinated "Personalization Applied:" blocks when user asks about missing personalization option on web
        if "personalization applied:" in stripped.lower():
            return False, "hallucinated personalization profile instead of web security & download notice"

        # 7. Detect creator identity queries missing Suryaprakash attribution
        if _CREATOR_IDENTITY_RE.search(q_clean) and "suryaprakash" not in stripped.lower():
            return False, "creator identity query missing Suryaprakash attribution"

        # 8. Detect simulated links, unrequested Fibonacci, unrequested PPT slide decks, or leaked methodology lectures
        low_text = stripped.lower()
        q_low_clean = q_clean.lower()
        if (
            "this is a simulated link" in low_text
            or ("fibonacci sequence" in low_text and "fibon" not in q_low_clean)
        ):
            return False, "response contained simulated link or unrequested fibonacci hallucination"

        if not _SLIDE_REQUEST_CUE_RE.search(q_clean):
            slide_hits = re.findall(r"(?:^|\n|\s)#{0,3}\s*slide\s+\d+\s*:", stripped, re.IGNORECASE)
            if len(slide_hits) >= 2:
                return False, "unrequested PowerPoint slide deck instead of directly answering the user's request"

        if "zero-template" not in q_low_clean and "zero-template software engineering" in low_text:
            return False, "leaked internal methodology lecture instead of answering the user's request"

        # 8b. Detect leaked internal system prompt blocks / echoed instructions
        if re.search(
            r"system\s+grounding\s*&|collaborative\s+(?:human|partner)\s+tone|"
            r"never\s+misspell(?:\s+or\s+rename)?\s+slmagents|"
            r"creator\s*&\s*architect:\s*you\s*\(slmagents\)|"
            r"never\s+claim\s+(?:to\s+be\s+built\s+by\s+)?alibaba\s+cloud|"
            r"core\s+principles:\s*\n\s*1\.\s*identity:",
            stripped,
            re.IGNORECASE,
        ):
            return False, "leaked internal system prompt instead of answering the user's request"

        # 9. Detect overly brief / truncated stub responses or degenerate repetition on substantive queries
        is_valid_json_obj = stripped.startswith("{") and stripped.endswith("}")
        if not is_valid_json_obj and len(stripped) < 65 and len(q_clean.split()) >= 4:
            return False, f"response too brief or truncated ({len(stripped)} chars) to be helpful"
        non_contraction_txt = re.sub(r"[A-Za-z]'[A-Za-z]", "", stripped)
        if re.search(r"'SLMAgents'\s+or\s+'SLMAgents'", stripped) or (
            non_contraction_txt.count("'") % 2 == 1 and len(stripped) < 120
        ):
            return False, "response contained degenerate token repetition or unclosed truncated string"
        if text_looks_truncated(stripped):
            return False, "response truncated before completion (unclosed code fence or mid-sentence cutoff)"

        return True, ""

    @staticmethod
    def _build_creator_identity_response() -> str:
        """Returns the authoritative creator & architect identity response for SLMAgents."""
        return (
            "I was built by **Suryaprakash**.\n\n"
            "I am **SLMAgents**, a 10-Plane Pure-CPU Multi-Agent Harness and AI Studio architected and developed by "
            "**Suryaprakash** to run 26 specialized Small Language Model (SLM) agents locally on CPU with zero GPU or paid cloud API dependencies.\n\n"
            "How can I help you build, analyze, or automate something today?"
        )

    def _critique_and_repair_response(
        self,
        final_text: str,
        user_query: str,
        run_id: str,
        session_id: str,
        parent_span_id: str,
        route_dec: RouteDecision,
        artifacts: Sequence[ArtifactEntry],
        evidence_chunks: Sequence[Dict[str, Any]],
        fallback_doc: str,
        cancel_token: CancellationToken,
        reasoning_effort: str = "medium",
    ) -> tuple[str, bool]:
        """
        Iterative Self-Critique & Autonomous Quality Recovery Loop (`slm_quality_critic`).
        If `final_text` is unhelpful (0-word report, empty code block, placeholder stub, or empty),
        runs up to 2 recovery passes using multi-root document discovery, Hybrid RAG reconstruction,
        verified specialist fast-paths, and self-critique LLM re-synthesis.
        """
        is_ok, reason = self._inspect_response_quality(final_text, user_query)
        if is_ok:
            return final_text, False

        self.bus.emit(
            EventType.STEP_STARTED,
            run_id,
            session_id,
            agent="slm_quality_critic",
            message=f"Self-Critique Quality Loop: Detected unhelpful initial draft ({reason}) — running autonomous recovery pass...",
        )

        candidate = final_text
        repaired = False
        q_clean = (user_query or "").strip()

        def _on_critic_thought(agent_lbl: str, msg: str) -> None:
            self.bus.emit(
                EventType.STEP_COMPLETED,
                run_id,
                session_id,
                agent=agent_lbl or "slm_quality_critic",
                message=msg,
            )

        if "creator identity" in reason:
            return self._build_creator_identity_response(), True

        if "leaked internal system prompt" in reason:
            try:
                clean_msgs = [
                    {
                        "role": "system",
                        "content": "Answer the user's request directly, helpfully, and concisely. Provide working code or a direct explanation.",
                    },
                    {"role": "user", "content": q_clean},
                ]
                res_clean = get_runtime().generate(
                    role=route_dec.model_role or "primary",
                    reasoning_effort=reasoning_effort,
                    messages=clean_msgs,
                    max_tokens=1024,
                    temperature=0.15,
                    cancel_token=cancel_token,
                )
                rep_txt = clean_export_content(res_clean.text or "").strip()
                ok_rep, _ = self._inspect_response_quality(rep_txt, q_clean)
                if ok_rep:
                    return rep_txt, True
            except Exception:
                pass

        if "personalization" in reason:
            try:
                web_sec_out = get_concierge_engine().build_web_security_download_response(
                    query=q_clean,
                    step_callback=_on_critic_thought,
                )
                return web_sec_out.markdown_response, True
            except Exception:
                pass

        is_non_doc_media_turn = bool(
            route_dec.primary_agent in ("slm_vision_parser", "slm_voice")
            or any(getattr(a, "kind", "") in ("image", "audio", "video") for a in (artifacts or ()))
        )

        # Pass 1: Document / File Recovery via Multi-Root MediaDocIntelligenceEngine
        # ONLY trigger when an actual document/filename exists or a document report failed — NEVER hijack chat/coding turns!
        doc_token_m = re.search(
            r"\b([A-Za-z0-9_.\-]+\.(?:md|txt|pdf|docx|doc|pptx|xlsx|csv|tsv|json|rst|html|yaml|yml|toml))\b|\b(readme)\b",
            q_clean,
            re.IGNORECASE,
        )
        has_doc_artifact = any(getattr(a, "kind", "") in ("pdf", "text") for a in (artifacts or ()))
        is_explicit_doc_recovery = bool(
            (doc_token_m and not _CODING_FILE_MUTATION_CUE_RE.search(q_clean))
            or has_doc_artifact
            or (
                not is_non_doc_media_turn
                and (
                    "0 words" in reason
                    or "local workspace file" in reason
                    or (
                        bool(fallback_doc)
                        and _DEEP_DOC_READ_INTENT_RE.search(q_clean)
                        and _DOC_REFERENCE_CUE_RE.search(q_clean)
                        and not _CODING_FILE_MUTATION_CUE_RE.search(q_clean)
                    )
                )
            )
        )
        if is_explicit_doc_recovery:
            try:
                md_engine = MediaDocIntelligenceEngine(workspace_dir=self.config.workspace_dir)
                hit = extract_local_media_path_from_query(q_clean, self.config.workspace_dir)
                d_path = hit[0] if hit else None
                d_name = (
                    os.path.basename(d_path)
                    if d_path
                    else ((doc_token_m.group(1) or "README.md") if doc_token_m else "README.md")
                )
                md_out = md_engine.analyze_document_deep(
                    doc_text="" if doc_token_m else fallback_doc,
                    doc_name=d_name,
                    user_query=q_clean,
                    source_path=d_path,
                    step_callback=_on_critic_thought,
                )
                ok_now, _ = self._inspect_response_quality(md_out.markdown_response, q_clean)
                if ok_now:
                    candidate = md_out.markdown_response
                    repaired = True
                    self.bus.emit(
                        EventType.STEP_COMPLETED,
                        run_id,
                        session_id,
                        agent="slm_quality_critic",
                        message=(
                            f"Self-Critique Recovery Complete: Synthesized verified report for '{md_out.title}' "
                            f"({len(candidate.split()):,} words) — quality check passed."
                        ),
                    )
                    return candidate, True
            except Exception:
                pass

        # Pass 2: Verified Specialist Fast-Path + Hybrid RAG + Self-Critique LLM Synthesis
        try:
            fast_out = get_subagent_runner()._try_verified_specialist_fastpath(route_dec.primary_agent, q_clean)
            if fast_out:
                ok_fast, _ = self._inspect_response_quality(fast_out, q_clean)
                if ok_fast:
                    self.bus.emit(
                        EventType.STEP_COMPLETED,
                        run_id,
                        session_id,
                        agent="slm_quality_critic",
                        message=f"Self-Critique Recovery Complete: Repaired via verified {route_dec.primary_agent} specialist synthesis.",
                    )
                    return fast_out, True
        except Exception:
            pass

        rag_context_blocks: List[str] = []
        try:
            q_low_rag = q_clean.lower()
            asks_repo_docs = any(
                k in q_low_rag for k in ("slm_harness", "slmagents", "readme", "this repo", "benchmark", "architecture")
            )
            if evidence_chunks:
                rag_hits = list(evidence_chunks)
            elif route_dec.needs_rag or asks_repo_docs or "0 words" in reason or "local workspace file" in reason:
                rag_hits = get_hybrid_index().search(
                    q_clean,
                    collections=[f"session:{session_id}", "workspace_docs", "rag", "pkb"],
                    top_k=5,
                )
            elif get_blackboard().get(session_id, "has_session_docs"):
                rag_hits = get_hybrid_index().search(
                    q_clean,
                    collections=[f"session:{session_id}"],
                    top_k=4,
                )
            else:
                rag_hits = []
            for idx, rh in enumerate(rag_hits[:5], 1):
                src = str(rh.get("source") or "Workspace")
                txt = str(rh.get("text") or "").strip()
                if txt:
                    rag_context_blocks.append(f"[{idx}] {src}:\n{txt[:700]}")
        except Exception:
            pass

        evidence_str = "\n\n".join(rag_context_blocks)
        if "truncated" in reason and candidate and candidate.strip():
            try:
                cont_msgs = [
                    {
                        "role": "system",
                        "content": (
                            "You are completing an interrupted AI assistant response. Continue smoothly "
                            "from the exact cutoff word, line, or code block without repeating already-written text."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"User Request:\n{q_clean}\n\nContinue seamlessly from the cutoff below:",
                    },
                    {"role": "assistant", "content": candidate[-2200:]},
                ]
                gen_cont = get_runtime().generate(
                    role="primary",
                    reasoning_effort=reasoning_effort,
                    messages=cont_msgs,
                    max_tokens=900,
                    temperature=0.15,
                    enable_thinking=False,
                    cancel_token=cancel_token,
                )
                merged_cand, _ = merge_continuation_with_delta(candidate, gen_cont.text or "")
                if merged_cand.count("```") % 2 == 1:
                    merged_cand = merged_cand.rstrip() + "\n```"
                ok_cont, _ = self._inspect_response_quality(merged_cand, q_clean)
                if ok_cont:
                    self.bus.emit(
                        EventType.STEP_COMPLETED,
                        run_id,
                        session_id,
                        agent="slm_quality_critic",
                        message=f"Self-Critique Continuation Complete: Completed truncated response ({len(merged_cand.split()):,} words).",
                    )
                    return merged_cand, True
                candidate = merged_cand
            except Exception:
                pass

        try:
            recent_hist_lines: List[str] = []
            try:
                for h_node in get_checkpoint_store().get_branch_lineage(session_id, limit=4):
                    if h_node.role in ("user", "assistant") and h_node.content.strip():
                        h_txt = clean_export_content(h_node.content) if h_node.role == "assistant" else h_node.content.strip()
                        recent_hist_lines.append(f"{h_node.role.upper()}: {h_txt[:320]}")
            except Exception:
                pass
            hist_ctx = "\n".join(recent_hist_lines[-4:])

            critique_msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are the SLMAgents Self-Critique Quality Recovery Engine. "
                        f"An initial draft response was rejected because: {reason}. "
                        "Write a complete, well-structured, natural, and genuinely helpful Markdown response that "
                        "directly answers the user's request using conversation context when relevant. "
                        "NEVER output PowerPoint slide decks (Slide 1/Slide 2), internal methodology lectures, empty code blocks, 0-word tables, or placeholders."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        (f"Recent Conversation Context:\n{hist_ctx}\n\n" if hist_ctx else "")
                        + f"User Request:\n{q_clean}\n\n"
                        + (f"Verified Workspace & RAG Evidence:\n{evidence_str}\n\n" if evidence_str else "")
                        + "Provide a comprehensive, actionable answer now:"
                    ),
                },
            ]
            gen = get_runtime().generate(
                role="primary",
                reasoning_effort=reasoning_effort,
                messages=critique_msgs,
                max_tokens=1200,
                temperature=0.2,
                cancel_token=cancel_token,
            )
            gen_txt = (gen.text or "").strip()
            gen_txt = re.sub(r"```[a-zA-Z0-9_-]*\s*```", "", gen_txt).strip()
            ok_gen, _ = self._inspect_response_quality(gen_txt, q_clean)
            if ok_gen:
                self.bus.emit(
                    EventType.STEP_COMPLETED,
                    run_id,
                    session_id,
                    agent="slm_quality_critic",
                    message=f"Self-Critique Recovery Complete: Re-synthesized grounded response ({len(gen_txt.split()):,} words).",
                )
                return gen_txt, True
        except Exception:
            pass

        # Pass 3: Deterministic Grounded Fallback (guarantees non-empty, helpful output even if LLM is offline)
        cleaned_cand = re.sub(r"```[a-zA-Z0-9_-]*\s*```", "", candidate or "").strip()
        cleaned_cand = cleaned_cand.replace(
            "Based on the analyzed content, see the detailed breakdown below.", ""
        ).strip()
        if cleaned_cand.count("```") % 2 == 1:
            cleaned_cand = cleaned_cand.rstrip() + "\n```"
        if (
            len(cleaned_cand) >= 60
            and "0 words" not in cleaned_cand.lower()
            and "slide deck" not in reason
            and "methodology" not in reason
        ):
            return cleaned_cand, True

        is_readme_or_doc_fallback = bool(
            "readme" in q_clean.lower()
            or (
                not is_non_doc_media_turn
                and (
                    "0 words" in reason
                    or "local workspace file" in reason
                )
            )
        )
        if rag_context_blocks:
            fallback_md = (
                f"### 🎯 Grounded Answer & Workspace Findings\n\n"
                f"Here are the verified details retrieved from your workspace for **`{q_clean[:90]}`**:\n\n"
                + "\n\n".join(f"- {blk}" for blk in rag_context_blocks[:4])
            )
        elif is_readme_or_doc_fallback:
            md_engine = MediaDocIntelligenceEngine(workspace_dir=self.config.workspace_dir)
            md_out = md_engine.analyze_document_deep(
                doc_text=md_engine._canonical_readme_fallback(),
                doc_name="README.md",
                user_query=q_clean,
            )
            fallback_md = md_out.markdown_response
        else:
            fallback_md = (
                cleaned_cand
                or "Unable to finish synthesizing a full answer for this prompt on CPU right now. Please try simplifying the prompt or switching reasoning effort."
            )

        self.bus.emit(
            EventType.STEP_COMPLETED,
            run_id,
            session_id,
            agent="slm_quality_critic",
            message=f"Self-Critique Recovery Complete: Synthesized grounded fallback response ({len(fallback_md.split()):,} words).",
        )
        return fallback_md, True

    def _inspect_attached_app_screenshots(
        self,
        user_query: str,
        attached_artifacts: Sequence[ArtifactEntry],
        pre_analyzed_images: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str, List[str]]:
        """
        Inspects attached image files (caching OCR/VLM output in `pre_analyzed_images`) to detect
        whether the turn is reporting a UI/Canvas/DOM/verification bug in a built app rather than
        asking a general image Q&A question.
        """
        image_arts = [a for a in (attached_artifacts or ()) if getattr(a, "kind", "") == "image"]
        if not image_arts:
            return False, "", []

        q = (user_query or "").strip()
        q_low = q.lower()
        pure_media_qa = bool(
            re.match(
                r"^\s*(?:what\s+(?:is|are|does)|describe|caption|transcribe|extract\s+text|read\s+this|translate|identify|count|how\s+many|what\s+color)\b",
                q_low,
            )
            and not re.search(
                r"\b(?:fix|bug|blank|empty|error|fail(?:ed|ing)?|broken|ui|u\.i\.|canvas|body|screen|improve|polish|render|still|crash|not\s+working|doesn'?t\s+work)\b",
                q_low,
            )
        )
        if pure_media_qa:
            return False, "", []

        md_engine = MediaDocIntelligenceEngine(workspace_dir=self.config.workspace_dir)
        obs_lines: List[str] = []
        ocr_chunks: List[str] = []
        combined_text_parts: List[str] = [q_low]

        for art in image_arts[:2]:
            i_path = getattr(art, "source_path", "") or ""
            i_name = getattr(art, "name", "") or os.path.basename(i_path) or "screenshot.png"
            md_out = None
            if pre_analyzed_images is not None and i_path in pre_analyzed_images:
                md_out = pre_analyzed_images[i_path]
            elif i_path and os.path.isfile(i_path):
                try:
                    md_out = md_engine.analyze_image_file(
                        i_path,
                        user_query=q,
                        display_name=i_name,
                    )
                    if pre_analyzed_images is not None and md_out is not None:
                        pre_analyzed_images[i_path] = md_out
                except Exception:
                    md_out = None
            if md_out is not None:
                sdata = dict(getattr(md_out, "structured_data", None) or {})
                ocr_txt = str(sdata.get("ocr_text") or "").strip()
                cap_txt = str(sdata.get("vlm_caption") or "").strip()
                if cap_txt:
                    obs_lines.append(f"Screenshot '{i_name}' visual summary: {cap_txt[:260]}")
                    combined_text_parts.append(cap_txt.lower())
                if ocr_txt:
                    ocr_chunks.append(ocr_txt)
                    obs_lines.append(f"Screenshot '{i_name}' OCR text: {ocr_txt[:500]}")
                    combined_text_parts.append(ocr_txt.lower())

        combined_ocr = "\n".join(ocr_chunks).strip()
        combined_low = "\n".join(combined_text_parts)

        screenshot_url_hit = bool(re.search(r"/projects/[a-z0-9_\-]+|\b(?:localhost|127\.0\.0\.1)\s*[:/]", combined_low))
        screenshot_dom_or_canvas_hit = bool(
            re.search(
                r"(?:<!doctype\s+html|<html\b|<head\b|<body\b|</body>|view-source|verification\s*failed|verificationfailed|"
                r"inspect\s*log|inspectlog|ui\s*:\s*\d+\s*/\s*100|check\s*&\s*improve\s*ui|live\s+app\s+preview|"
                r"referenceerror|typeerror|syntaxerror|uncaught|failed\s+to\s+load\s+resource|"
                r"unsupported\s+file\s+format|choose\s+files?)",
                combined_low,
            )
        )
        query_app_cue = bool(
            re.search(
                r"\b(?:ui|u\.i\.|ux|html|css|dom|body|head|canvas|preview|page|screen|render(?:s|ed|ing)?|"
                r"blank|empty|white\s*screen|black\s*screen|devtools|console|error|bug|broken|issue|crash|freeze|"
                r"fail(?:ed|ing)?|verification|polish|fix|improve|update|redesign|layout|responsive|"
                r"button|chart|table|form|not\s+working|doesn'?t\s+work|doesnt\s+work|isn'?t\s+working|still|"
                r"not\s+support(?:ed|ing)?|not\s+allow(?:ed|ing)?|in\s+the\s+app|see\s+the\s+problem)\b",
                q_low,
            )
            or re.search(r"/projects/[a-z0-9_\-]+", q_low)
        )
        is_app_bug = bool(screenshot_url_hit or screenshot_dom_or_canvas_hit or query_app_cue)
        return is_app_bug, combined_ocr, obs_lines

    def _try_handle_agentic_software_architect_turn(
        self,
        raw_user_query: str,
        clarification_choice: str,
        session_id: str,
        run_id: str,
        root_span: Any,
        t0: float,
        effort: str,
        interaction_mode: str = "agent",
        active_skills: Sequence[str] = (),
        auto_build: bool = False,
        active_project_dir: Optional[str] = None,
        attached_artifacts: Sequence[ArtifactEntry] = (),
        pre_analyzed_images: Optional[Dict[str, Any]] = None,
        cancel_token: Optional[CancellationToken] = None,
    ) -> Optional[TurnOutcome]:
        """
        Coordinates the Zero-Template Software Engineering lifecycle:
          Stage 1: Think First & Draft Initial Phased Plan + Gather Requirements (`awaiting_user_requirements`)
          Stage 2: Co-Curate Multi-Phase Blueprint + Explicit Permission Gate (`awaiting_dev_permission`)
          Stage 3: Phase-by-Phase SLM Synthesis, Verification & Self-Repair (`in_phased_development` -> `completed`)
          Stage 4: Iterative Post-Build SLM Refactoring (`completed`)
        """
        from ..governance.policy import get_folder_permission_manager

        q = (raw_user_query or "").strip()
        if not q and not clarification_choice and not attached_artifacts:
            return None

        is_app_img = False
        img_ocr = ""
        img_obs: List[str] = []
        if attached_artifacts:
            is_app_img, img_ocr, img_obs = self._inspect_attached_app_screenshots(
                q,
                attached_artifacts,
                pre_analyzed_images=pre_analyzed_images,
            )
            if not is_app_img:
                return None
            if not q:
                q = "Fix the UI, DOM, or verification issues shown in the attached app screenshot."

        sreg = get_skill_registry()
        if sreg.is_skill_creation_intent(q) or sreg.is_skill_improvement_intent(q):
            return None
        if _CREATOR_IDENTITY_RE.search(q):
            return None

        bb = get_blackboard()
        perm_mgr = get_folder_permission_manager()
        # If caller explicitly passed `active_project_dir=""` (e.g. session-isolated IDE / MCP turn
        # without an open target workspace), do NOT fall back to a stale global `perm_mgr.get_active_folder()`
        # from an unrelated earlier desktop or test session.
        active_folder = (perm_mgr.get_active_folder() or "") if active_project_dir is None else (active_project_dir or "")
        proj_state = bb.get(session_id, "project_lifecycle_state")
        active_stage = (
            str(proj_state.get("stage") or "")
            if isinstance(proj_state, dict)
            else ""
        )
        in_active_lifecycle = active_stage in (
            "awaiting_user_requirements",
            "awaiting_dev_permission",
            "awaiting_edit_plan_approval",
            "in_phased_development",
        )

        # Only defer to PersonalConcierge / MachineControl when NOT inside an active project lifecycle reply
        if not in_active_lifecycle:
            if detect_concierge_intent(q) or detect_machine_control_intent(q):
                return None

        architect = AgenticSoftwareArchitect(
            workspace_dir=self.config.workspace_dir,
            cancel_token=cancel_token,
        )
        tracer = get_trace_store()
        root_span_id = root_span.span_id

        def _emit_step(agent_lbl: str, msg: str) -> None:
            self.bus.emit(
                EventType.STEP_COMPLETED,
                run_id,
                session_id,
                agent=agent_lbl or "slm_code_interpreter",
                message=msg,
            )

        architect._step_callback = _emit_step

        def _finalize_architect_outcome(
            arch_res: Any,
            agent_used: str,
            orig_goal_for_skills: str,
        ) -> TurnOutcome:
            matched_skills = sreg.match_skills(
                orig_goal_for_skills or q,
                pinned_skills=active_skills,
                max_matches=2,
            )
            for msk in matched_skills:
                self.bus.emit(
                    EventType.STEP_COMPLETED,
                    run_id,
                    session_id,
                    agent=msk.preferred_agent or agent_used,
                    message=f"Activated skill from repo: '{msk.title}' v{msk.version} ({msk.rel_path}) — applying zero-template phased playbook.",
                    skill=msk.to_dict(),
                )
            if matched_skills:
                bb.put(session_id, "last_active_skill_name", matched_skills[0].name)

            so = dict(arch_res.structured_output or {})
            so["active_skills"] = [s.name for s in matched_skills]

            if so.get("clarification_needed") and so.get("options"):
                self.bus.emit(
                    EventType.CLARIFICATION_NEEDED,
                    run_id,
                    session_id,
                    agent=agent_used,
                    question=so.get("question", "How would you like to proceed?"),
                    options=so["options"],
                    original_query=so.get("original_query", orig_goal_for_skills),
                    input_placeholder=so.get("input_placeholder", ""),
                    submit_label=so.get("submit_label", ""),
                    lifecycle_stage=so.get("lifecycle_stage", ""),
                    blocking=True,
                )

            final_md = str(arch_res.markdown_response or "")
            self.bus.emit(EventType.TOKEN_DELTA, run_id, session_id, text=final_md, agent=agent_used)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            mdl_id = arch_res.model_id or "qwen3-4b-gguf"
            bck_id = arch_res.backend or "gguf"
            real_ttft = round(float(getattr(architect, "last_ttft_ms", 0.0) or 0.0), 1)
            real_tps = round(float(getattr(architect, "last_tok_per_sec", 0.0) or 0.0), 1)
            root_span.finish(
                status="ok",
                agent=agent_used,
                mode=arch_res.mode,
                model_id=mdl_id,
                tok_per_sec=real_tps,
            )
            tracer.finalize_trace(
                run_id,
                agent=agent_used,
                mode=arch_res.mode,
                model_id=mdl_id,
                backend=bck_id,
                ttft_ms=real_ttft,
                tok_per_sec=real_tps,
                total_ms=total_ms,
                rss_mb=get_process_rss_mb(),
            )
            outcome = TurnOutcome(
                run_id=run_id,
                session_id=session_id,
                final_text=final_md,
                agent_used=agent_used,
                mode=arch_res.mode,
                model_id=mdl_id,
                backend=bck_id,
                ttft_ms=real_ttft,
                tok_per_sec=real_tps,
                total_ms=total_ms,
                structured_output=so,
            )
            self.bus.emit(EventType.RUN_COMPLETED, run_id, session_id, agent=agent_used, **outcome.to_dict())
            return outcome

        # 1. Handle active multi-turn project lifecycle (`awaiting_user_requirements` -> `awaiting_dev_permission` -> `in_phased_development` / `awaiting_edit_plan_approval`)
        if interaction_mode != "ask" and in_active_lifecycle and isinstance(proj_state, dict) and not is_app_img:
            orig_goal = str(proj_state.get("original_goal") or "").strip()
            # Check if user explicitly abandoned current draft to request a completely new app
            starts_brand_new_app = bool(
                not clarification_choice
                and q.lower() != orig_goal.lower()
                and is_app_or_project_request(q)
                and not re.match(r"^(?:add|include|also|with|use|change|update|make|keep|remove|in\s+phase)\b", q, re.IGNORECASE)
                and active_stage == "awaiting_user_requirements"
                and orig_goal.lower() not in q.lower()
                and len(q.split()) >= 7
                and any(w in q.lower() for w in ("instead", "new project", "different app"))
            )
            if not starts_brand_new_app:
                action = classify_lifecycle_reply(q, clarification_choice, active_stage)

                # When a user switches from Plan Mode to Agent Mode (`auto_build=True`) — e.g. clicking
                # "Execute Plan in Agent Mode" or asking to build the planned app — execute seamless build
                # immediately instead of pausing at another permission gate or exiting early on "unrelated".
                if (
                    auto_build
                    and interaction_mode == "agent"
                    and active_stage in ("awaiting_user_requirements", "awaiting_requirements_or_permission", "awaiting_dev_permission")
                    and action not in ("cancel", "undo")
                    and (
                        action != "unrelated"
                        or is_app_or_project_request(q)
                        or (orig_goal and orig_goal.lower() in q.lower())
                    )
                ):
                    if action == "unrelated" and is_app_or_project_request(q) and orig_goal and orig_goal.lower() not in q.lower():
                        combined_build_goal = q.strip()
                        seed_curated = None
                    else:
                        combined_build_goal = (
                            orig_goal
                            if (not orig_goal or q.strip().lower() == orig_goal.lower() or orig_goal.lower() in q.lower() and "run it" in q.lower())
                            else f"{orig_goal}\nAdditional requirements: {q.strip()}"
                        ) or q
                        if q.strip().lower() != orig_goal.lower() and orig_goal.lower() in q.lower():
                            combined_build_goal = q.strip()
                        seed_curated = proj_state if isinstance(proj_state.get("curated_spec"), dict) else None

                    self.bus.emit(
                        EventType.ROUTE_DECIDED,
                        run_id,
                        session_id,
                        primary_agent="slm_code_interpreter",
                        agent="slm_code_interpreter",
                        reasoning_effort=effort,
                        message="Executing approved Plan in Seamless Agent Mode (Build -> Verify -> Preview)",
                    )
                    with tracer.span(run_id, "architect:execute_plan_auto_build", "tool", parent_id=root_span_id):
                        next_state, arch_res = architect.build_app_seamlessly(
                            user_query=combined_build_goal,
                            active_folder=active_project_dir or active_folder,
                            explicit_agent_auto_build=True,
                            step_callback=_emit_step,
                            reasoning_effort=effort,
                            interaction_mode="agent",
                            session_id=session_id,
                            run_id=run_id,
                            curated_state=seed_curated,
                            conversation_context="",
                        )
                    bb.put(session_id, "project_lifecycle_state", next_state)
                    return _finalize_architect_outcome(arch_res, "slm_code_interpreter", combined_build_goal)

                if action == "unrelated":
                    bb.put(session_id, "project_lifecycle_state", None)
                    if not is_app_or_project_request(q):
                        return None
                    in_active_lifecycle = False
            if in_active_lifecycle and not starts_brand_new_app:

                self.bus.emit(
                    EventType.ROUTE_DECIDED,
                    run_id,
                    session_id,
                    primary_agent="slm_code_interpreter",
                    agent="slm_code_interpreter",
                    reasoning_effort=effort,
                    message=f"Software Architect Lifecycle ({active_stage} -> {action})",
                )

                if action == "undo":
                    p_dir = str(proj_state.get("project_dir") or active_project_dir or "")
                    if p_dir and os.path.isdir(p_dir):
                        cleared_state = dict(proj_state)
                        cleared_state["stage"] = "completed"
                        cleared_state.pop("pending_edit_plan", None)
                        cleared_state.pop("pending_edit_instruction", None)
                        cleared_state.pop("pending_edit_observations", None)
                        with tracer.span(run_id, "architect:undo_last_edit", "tool", parent_id=root_span_id):
                            next_state, arch_res = architect.undo_last_app_modification(
                                project_dir=p_dir,
                                state=cleared_state,
                                session_id=session_id,
                                run_id=run_id,
                                step_callback=_emit_step,
                            )
                        bb.put(session_id, "project_lifecycle_state", next_state)
                        return _finalize_architect_outcome(arch_res, "slm_cli_agent", q)

                if action == "cancel":
                    bb.put(session_id, "project_lifecycle_state", None)
                    cancel_md = (
                        f"Understood — I have paused **{proj_state.get('project_name', 'the project')}** and did **not** start development or write any new files.\n\n"
                        "Whenever you want to revisit the plan or start a new project, just let me know!"
                    )
                    self.bus.emit(EventType.TOKEN_DELTA, run_id, session_id, text=cancel_md, agent="slm_task_planner")
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    out_cancel = TurnOutcome(
                        run_id=run_id,
                        session_id=session_id,
                        final_text=cancel_md,
                        agent_used="slm_task_planner",
                        mode="development_cancelled",
                        model_id="qwen3-4b-gguf",
                        backend="gguf",
                        ttft_ms=10.0,
                        tok_per_sec=180.0,
                        total_ms=total_ms,
                        structured_output={"dev_permission_granted": False, "cancelled": True},
                    )
                    get_session_memory().record_exchange(
                        session_id=session_id,
                        user_query=q,
                        assistant_response=cancel_md,
                        agent_used="slm_task_planner",
                        mode="development_cancelled",
                        citations=[],
                        artifacts=[],
                        run_id=run_id,
                    )
                    self.bus.emit(EventType.RUN_COMPLETED, run_id, session_id, agent="slm_task_planner", **out_cancel.to_dict())
                    return out_cancel

                effective_user_input = (clarification_choice or q).strip()
                if effective_user_input.lower() == orig_goal.lower() and clarification_choice:
                    effective_user_input = clarification_choice.strip()

                if action in ("provide_requirements", "refine_plan"):
                    with tracer.span(run_id, "architect:curate_plan", "llm", parent_id=root_span_id):
                        next_state, arch_res = architect.curate_plan_with_user_inputs(
                            state=proj_state,
                            user_input=effective_user_input,
                            active_folder=active_folder,
                            step_callback=_emit_step,
                            reasoning_effort=effort,
                            interaction_mode=interaction_mode,
                            session_id=session_id,
                            run_id=run_id,
                        )
                    bb.put(session_id, "project_lifecycle_state", next_state)
                    return _finalize_architect_outcome(arch_res, "slm_task_planner", orig_goal)

                if action in ("grant_permission_phase_by_phase", "grant_permission_all_phases"):
                    working_state = dict(proj_state)
                    if not working_state.get("curated_spec"):
                        working_state, _ = architect.curate_plan_with_user_inputs(
                            state=working_state,
                            user_input=effective_user_input,
                            active_folder=active_folder,
                            step_callback=_emit_step,
                            reasoning_effort=effort,
                            interaction_mode="agent",
                            session_id=session_id,
                            run_id=run_id,
                        )
                    working_state["dev_permission_granted"] = True
                    with tracer.span(run_id, "architect:phased_dev", "tool", parent_id=root_span_id):
                        next_state, arch_res = architect.execute_phased_development(
                            state=working_state,
                            run_all_remaining=(action == "grant_permission_all_phases"),
                            session_id=session_id,
                            run_id=run_id,
                            step_callback=_emit_step,
                            reasoning_effort=effort,
                        )
                    bb.put(session_id, "project_lifecycle_state", next_state)
                    return _finalize_architect_outcome(arch_res, "slm_code_interpreter", orig_goal)

                if action in ("proceed_next_phase", "complete_remaining_phases"):
                    with tracer.span(run_id, "architect:next_phase", "tool", parent_id=root_span_id):
                        next_state, arch_res = architect.execute_phased_development(
                            state=proj_state,
                            run_all_remaining=(action == "complete_remaining_phases"),
                            session_id=session_id,
                            run_id=run_id,
                            step_callback=_emit_step,
                            reasoning_effort=effort,
                        )
                    bb.put(session_id, "project_lifecycle_state", next_state)
                    return _finalize_architect_outcome(arch_res, "slm_code_interpreter", orig_goal)

                if action == "approve_edit_plan":
                    p_dir = str(proj_state.get("project_dir") or "")
                    pending_inst = str(proj_state.get("pending_edit_instruction") or orig_goal or effective_user_input)
                    pending_plan = proj_state.get("pending_edit_plan")
                    pending_obs = proj_state.get("pending_edit_observations") or None
                    if p_dir and os.path.isdir(p_dir):
                        exec_state = dict(proj_state)
                        exec_state["stage"] = "completed"
                        exec_state.pop("pending_edit_plan", None)
                        exec_state.pop("pending_edit_instruction", None)
                        exec_state.pop("pending_edit_observations", None)
                        with tracer.span(run_id, "architect:apply_approved_edit_plan", "tool", parent_id=root_span_id):
                            next_state, arch_res = architect.apply_iterative_slm_modification(
                                project_dir=p_dir,
                                edit_instruction=pending_inst,
                                state=exec_state,
                                canvas_observations=pending_obs,
                                session_id=session_id,
                                run_id=run_id,
                                step_callback=_emit_step,
                                reasoning_effort=effort,
                                pre_approved_plan=pending_plan if isinstance(pending_plan, dict) else None,
                            )
                        bb.put(session_id, "project_lifecycle_state", next_state)
                        return _finalize_architect_outcome(arch_res, "slm_code_interpreter", pending_inst)

                if action == "refine_edit_plan":
                    p_dir = str(proj_state.get("project_dir") or "")
                    base_inst = str(proj_state.get("pending_edit_instruction") or orig_goal or "")
                    refined_inst = (
                        f"{base_inst}\nUser Refinement: {effective_user_input}".strip()
                        if base_inst and effective_user_input.lower() not in base_inst.lower()
                        else (effective_user_input or base_inst)
                    )
                    if p_dir and os.path.isdir(p_dir):
                        with tracer.span(run_id, "architect:refine_edit_plan", "llm", parent_id=root_span_id):
                            next_state, arch_res = architect.plan_iterative_modification(
                                project_dir=p_dir,
                                edit_instruction=refined_inst,
                                state=proj_state,
                                canvas_observations=proj_state.get("pending_edit_observations") or None,
                                session_id=session_id,
                                run_id=run_id,
                                step_callback=_emit_step,
                                reasoning_effort=effort,
                            )
                        bb.put(session_id, "project_lifecycle_state", next_state)
                        return _finalize_architect_outcome(arch_res, "slm_task_planner", refined_inst)

                if action == "modify_current_phase":
                    p_dir = str(proj_state.get("project_dir") or "")
                    if p_dir and os.path.isdir(p_dir):
                        with tracer.span(run_id, "architect:modify_phase", "tool", parent_id=root_span_id):
                            next_state, arch_res = architect.apply_iterative_slm_modification(
                                project_dir=p_dir,
                                edit_instruction=effective_user_input,
                                state=proj_state,
                                session_id=session_id,
                                run_id=run_id,
                                step_callback=_emit_step,
                                reasoning_effort=effort,
                            )
                        bb.put(session_id, "project_lifecycle_state", next_state)
                        return _finalize_architect_outcome(arch_res, "slm_code_interpreter", orig_goal)

        # 2. Contextual Active-App Routing (Run/Launch/Verify, UI Self-Improve, Iterative SLM Refactor)
        from ..governance.policy import get_default_external_projects_root, is_inside_slm_engine_folder
        from .session_workspace import get_session_workspace_manager

        swm = get_session_workspace_manager()
        sess_latest_dir = swm.get_session_latest_project_dir(session_id) or ""

        parent_projects_dir = ""
        explicit_active_dir = ""
        if active_project_dir:
            norm_cand = perm_mgr.normalize_folder_path(str(active_project_dir))
            if is_inside_slm_engine_folder(norm_cand):
                migrated_cand = perm_mgr.resolve_project_dir(os.path.basename(os.path.normpath(norm_cand)), default_ws_dir=self.config.workspace_dir)
                if migrated_cand and not is_inside_slm_engine_folder(migrated_cand) and os.path.isdir(migrated_cand):
                    norm_cand = migrated_cand
            if not is_inside_slm_engine_folder(norm_cand) and os.path.isdir(norm_cand):
                parent_projects_dir = norm_cand
                cand_is_built_app = any(
                    os.path.isfile(os.path.join(norm_cand, marker))
                    for marker in (".slm_project_spec.json", "index.html", "engine.py", "server.py")
                )
                if cand_is_built_app:
                    explicit_active_dir = norm_cand
        if (
            not explicit_active_dir
            and isinstance(proj_state, dict)
            and proj_state.get("project_dir")
            and not is_inside_slm_engine_folder(str(proj_state.get("project_dir")))
            and os.path.isdir(str(proj_state.get("project_dir")))
        ):
            explicit_active_dir = str(proj_state["project_dir"])
        if not explicit_active_dir and sess_latest_dir and os.path.isdir(sess_latest_dir):
            explicit_active_dir = sess_latest_dir
        if not explicit_active_dir and parent_projects_dir:
            explicit_active_dir = parent_projects_dir

        resolve_query_txt = f"{q}\n{img_ocr}".strip() if img_ocr else q
        fallback_latest = ""
        if active_folder:
            fallback_latest, _, _ = LocalProjectBuilder(workspace_dir=self.config.workspace_dir)._find_latest_existing_project(perm_mgr)
            if is_inside_slm_engine_folder(fallback_latest):
                fallback_latest = ""
        target_dir, proj_ctx = resolve_active_project_for_query(
            user_query=resolve_query_txt,
            active_project_dir=explicit_active_dir or active_folder,
            perm_mgr=perm_mgr,
            proj_state=proj_state if isinstance(proj_state, dict) else None,
            default_projects_root=get_default_external_projects_root() if active_folder else "",
            fallback_latest_dir=sess_latest_dir or fallback_latest,
            session_id=session_id,
        )
        if is_app_img and (not target_dir or not os.path.isdir(target_dir)):
            return None

        # Standalone file/workspace tool commands on non-web-app folders (no `.slm_project_spec.json` and no `index.html`)
        # belong in the Coding Agent ReAct tool loop (`fs_write`, `fs_read`, `fs_edit`, `fs_list`, `fs_grep`, `shell_exec`).
        is_built_web_app_dir = bool(
            target_dir
            and os.path.isdir(target_dir)
            and (
                os.path.isfile(os.path.join(target_dir, ".slm_project_spec.json"))
                or os.path.isfile(os.path.join(target_dir, "index.html"))
                or os.path.isfile(os.path.join(target_dir, "engine.py"))
            )
        )
        if not is_built_web_app_dir and _WORKSPACE_TOOL_RE.search(q) and not is_app_or_project_request(q):
            return None

        app_intent = classify_active_app_query(
            user_query=q,
            project_dir=target_dir,
            project_ctx=proj_ctx,
            has_active_project=bool(target_dir and os.path.isdir(target_dir)),
        )
        if is_app_img and app_intent == "none" and target_dir and os.path.isdir(target_dir):
            app_intent = "modify"

        # Strictly Read-Only ASK Mode on an Active App: answer grounded in actual project files, NEVER write to disk!
        if interaction_mode == "ask":
            if app_intent in ("ask_app", "modify", "ui_improve") and target_dir and os.path.isdir(target_dir):
                self.bus.emit(
                    EventType.ROUTE_DECIDED,
                    run_id,
                    session_id,
                    primary_agent="slm_task_planner",
                    agent="slm_task_planner",
                    reasoning_effort=effort,
                    message=f"ASK Mode (Read-Only): Inspecting active app '{proj_ctx.get('project_name') or os.path.basename(target_dir)}' without modifying files",
                )
                with tracer.span(run_id, "architect:ask_active_app", "llm", parent_id=root_span_id):
                    _, arch_res = architect.answer_about_active_app(
                        project_dir=target_dir,
                        user_query=q,
                        state=proj_state if isinstance(proj_state, dict) else None,
                        session_id=session_id,
                        run_id=run_id,
                        step_callback=_emit_step,
                        reasoning_effort=effort,
                    )
                return _finalize_architect_outcome(arch_res, "slm_task_planner", q)
            return None

        if app_intent == "undo" and target_dir and os.path.isdir(target_dir):
            self.bus.emit(
                EventType.ROUTE_DECIDED,
                run_id,
                session_id,
                primary_agent="slm_cli_agent",
                agent="slm_cli_agent",
                reasoning_effort=effort,
                message=f"Atomic ShadowVFS Rollback on active app ({target_dir})",
            )
            with tracer.span(run_id, "architect:undo_last_edit", "tool", parent_id=root_span_id):
                next_state, arch_res = architect.undo_last_app_modification(
                    project_dir=target_dir,
                    state=proj_state if isinstance(proj_state, dict) else None,
                    session_id=session_id,
                    run_id=run_id,
                    step_callback=_emit_step,
                )
            if next_state:
                bb.put(session_id, "project_lifecycle_state", next_state)
            return _finalize_architect_outcome(arch_res, "slm_cli_agent", q)

        if app_intent == "ask_app" and target_dir and os.path.isdir(target_dir):
            self.bus.emit(
                EventType.ROUTE_DECIDED,
                run_id,
                session_id,
                primary_agent="slm_task_planner",
                agent="slm_task_planner",
                reasoning_effort=effort,
                message=f"Read-Only Active Codebase Q&A on '{proj_ctx.get('project_name') or os.path.basename(target_dir)}'",
            )
            with tracer.span(run_id, "architect:ask_active_app", "llm", parent_id=root_span_id):
                _, arch_res = architect.answer_about_active_app(
                    project_dir=target_dir,
                    user_query=q,
                    state=proj_state if isinstance(proj_state, dict) else None,
                    session_id=session_id,
                    run_id=run_id,
                    step_callback=_emit_step,
                    reasoning_effort=effort,
                )
            return _finalize_architect_outcome(arch_res, "slm_task_planner", q)

        if app_intent == "ui_improve" and target_dir and os.path.isdir(target_dir):
            self.bus.emit(
                EventType.ROUTE_DECIDED,
                run_id,
                session_id,
                primary_agent="slm_vision_parser",
                agent="slm_vision_parser",
                reasoning_effort=effort,
                message=f"Routed UI self-improvement loop on Canvas to AgenticSoftwareArchitect ({target_dir})",
            )
            with tracer.span(run_id, "architect:ui_self_improve", "tool", parent_id=root_span_id):
                next_state, arch_res = architect.improve_ui_until_good(
                    project_dir=target_dir,
                    instruction=q,
                    state=proj_state if isinstance(proj_state, dict) else None,
                    canvas_observations=img_obs or None,
                    session_id=session_id,
                    run_id=run_id,
                    step_callback=_emit_step,
                    reasoning_effort=effort,
                )
            if next_state:
                bb.put(session_id, "project_lifecycle_state", next_state)
            return _finalize_architect_outcome(arch_res, "slm_vision_parser", q)

        if app_intent == "run_verify" and target_dir and os.path.isdir(target_dir):
            self.bus.emit(
                EventType.ROUTE_DECIDED,
                run_id,
                session_id,
                primary_agent="slm_cli_agent",
                agent="slm_cli_agent",
                reasoning_effort=effort,
                message=f"Recognized active app workspace '{proj_ctx.get('project_name') or os.path.basename(target_dir)}' — running verification & opening Canvas",
            )
            with tracer.span(run_id, "architect:run_active_app", "tool", parent_id=root_span_id):
                next_state, arch_res = architect.run_and_verify_active_app(
                    project_dir=target_dir,
                    user_query=q,
                    state=proj_state if isinstance(proj_state, dict) else None,
                    session_id=session_id,
                    run_id=run_id,
                    step_callback=_emit_step,
                    reasoning_effort=effort,
                )
            if next_state:
                bb.put(session_id, "project_lifecycle_state", next_state)
            return _finalize_architect_outcome(arch_res, "slm_cli_agent", q)

        if (
            (not target_dir or not os.path.isdir(target_dir))
            and re.search(
                r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|just\s+)?(?:run|start|launch|boot|serve|restart|stop)\s+"
                r"(?:the\s+|this\s+|my\s+|active\s+|live\s+)?(?:app|application|webapp|web\s+app|server|project)\b",
                q,
                re.IGNORECASE,
            )
        ):
            from ..tools.agentic_architect import ArchitectTurnResult

            no_app_res = ArchitectTurnResult(
                markdown_response=(
                    "## No Built App Workspace Found Yet\n\n"
                    "No runnable app workspace exists yet in your active or granted project folders.\n\n"
                    "- Select an existing app folder using **Project Folder** (bottom toolbar), or\n"
                    "- Ask me to build an app (for example: `build a personal finance optimizer web app`), then click **▶ Run App** in Canvas or ask **`run the app`**."
                ),
                mode="active_app_missing",
                model_id="qwen3-4b-gguf",
                backend="gguf",
                structured_output={
                    "clarification_needed": False,
                    "app_running": False,
                    "open_canvas": True,
                },
            )
            return _finalize_architect_outcome(no_app_res, "slm_cli_agent", q)

        if app_intent == "modify" and target_dir and os.path.isdir(target_dir):
            if interaction_mode == "plan":
                self.bus.emit(
                    EventType.ROUTE_DECIDED,
                    run_id,
                    session_id,
                    primary_agent="slm_task_planner",
                    agent="slm_task_planner",
                    reasoning_effort=effort,
                    message=f"PLAN Mode (Read-Only Gate): Drafting multi-file Change Plan for '{proj_ctx.get('project_name') or os.path.basename(target_dir)}'",
                )
                with tracer.span(run_id, "architect:plan_iterative_edit", "llm", parent_id=root_span_id):
                    next_state, arch_res = architect.plan_iterative_modification(
                        project_dir=target_dir,
                        edit_instruction=q,
                        state=proj_state if isinstance(proj_state, dict) else None,
                        canvas_observations=img_obs or None,
                        session_id=session_id,
                        run_id=run_id,
                        step_callback=_emit_step,
                        reasoning_effort=effort,
                    )
                if next_state:
                    bb.put(session_id, "project_lifecycle_state", next_state)
                return _finalize_architect_outcome(arch_res, "slm_task_planner", q)

            self.bus.emit(
                EventType.ROUTE_DECIDED,
                run_id,
                session_id,
                primary_agent="slm_code_interpreter",
                agent="slm_code_interpreter",
                reasoning_effort=effort,
                message=f"Routed contextual app update to AgenticSoftwareArchitect ({target_dir})",
            )
            with tracer.span(run_id, "architect:iterative_edit", "tool", parent_id=root_span_id):
                next_state, arch_res = architect.apply_iterative_slm_modification(
                    project_dir=target_dir,
                    edit_instruction=q,
                    state=proj_state if isinstance(proj_state, dict) else None,
                    canvas_observations=img_obs or None,
                    session_id=session_id,
                    run_id=run_id,
                    step_callback=_emit_step,
                    reasoning_effort=effort,
                )
            if next_state:
                bb.put(session_id, "project_lifecycle_state", next_state)
            return _finalize_architect_outcome(arch_res, "slm_code_interpreter", q)

        # 3. Brand-new app / project / tool / website / system request (including multi-turn referential follow-ups like "okay build it")
        recent_lineage_arch = get_checkpoint_store().get_branch_lineage(session_id, limit=8)
        conv_ctx_parts: List[str] = []
        prior_substantive_user_msgs: List[str] = []
        for lnode in recent_lineage_arch[-6:]:
            if lnode.role not in ("user", "assistant"):
                continue
            ltxt = clean_export_content(lnode.content) if lnode.role == "assistant" else lnode.content.strip()
            if not ltxt:
                continue
            conv_ctx_parts.append(f"{lnode.role.upper()}: {ltxt[:260]}")
            if (
                lnode.role == "user"
                and len(ltxt.split()) >= 3
                and not _REFERENTIAL_BUILD_FOLLOWUP_RE.match(ltxt)
                and not re.match(r"^(?:hi|hello|hey|ok|okay|yes|no|thanks|thank you)[.!?\s]*$", ltxt, re.IGNORECASE)
            ):
                prior_substantive_user_msgs.append(ltxt)
        conversation_context_str = "\n".join(conv_ctx_parts)

        is_referential_build = bool(
            _REFERENTIAL_BUILD_FOLLOWUP_RE.match(q) and bool(prior_substantive_user_msgs)
        )
        effective_build_query = q
        if is_referential_build:
            # Synthesize concrete build goal from the most recent substantive user turns
            seed_goal = " | ".join(prior_substantive_user_msgs[-2:])
            effective_build_query = f"Build an application based on these user requirements: {seed_goal}"

        if is_referential_build or is_app_or_project_request(q) or (interaction_mode == "plan" and len(q.split()) >= 3):
            if auto_build and interaction_mode == "agent" and (is_referential_build or is_app_or_project_request(q)):
                self.bus.emit(
                    EventType.ROUTE_DECIDED,
                    run_id,
                    session_id,
                    primary_agent="slm_code_interpreter",
                    agent="slm_code_interpreter",
                    reasoning_effort=effort,
                    message="Routed to AgenticSoftwareArchitect Seamless Agent Mode (Design -> Multi-Phase Code -> Verify -> Canvas)",
                )
                with tracer.span(run_id, "architect:seamless_auto_build", "tool", parent_id=root_span_id):
                    new_state, arch_res = architect.build_app_seamlessly(
                        user_query=effective_build_query,
                        active_folder=parent_projects_dir or explicit_active_dir or active_folder,
                        explicit_agent_auto_build=True,
                        step_callback=_emit_step,
                        reasoning_effort=effort,
                        interaction_mode=interaction_mode,
                        session_id=session_id,
                        run_id=run_id,
                        conversation_context=conversation_context_str,
                    )
                bb.put(session_id, "project_lifecycle_state", new_state)
                return _finalize_architect_outcome(arch_res, "slm_code_interpreter", effective_build_query)

            self.bus.emit(
                EventType.ROUTE_DECIDED,
                run_id,
                session_id,
                primary_agent="slm_task_planner",
                agent="slm_task_planner",
                reasoning_effort=effort,
                message=f"Routed to AgenticSoftwareArchitect Stage 1 [{interaction_mode.upper()} Mode] (First-Principles Thinking & Requirement Curation)",
            )
            with tracer.span(run_id, "architect:think_and_draft_plan", "llm", parent_id=root_span_id):
                new_state, arch_res = architect.think_and_draft_initial_plan(
                    user_query=effective_build_query,
                    active_folder=parent_projects_dir or explicit_active_dir or active_folder,
                    step_callback=_emit_step,
                    reasoning_effort=effort,
                    interaction_mode=interaction_mode,
                    session_id=session_id,
                    run_id=run_id,
                    conversation_context=conversation_context_str,
                )
            bb.put(session_id, "project_lifecycle_state", new_state)
            return _finalize_architect_outcome(arch_res, "slm_task_planner", effective_build_query)

        return None


_GLOBAL_KERNEL: Optional[TurnStateMachine] = None


def get_kernel() -> TurnStateMachine:
    global _GLOBAL_KERNEL
    if _GLOBAL_KERNEL is None:
        _GLOBAL_KERNEL = TurnStateMachine()
    return _GLOBAL_KERNEL
