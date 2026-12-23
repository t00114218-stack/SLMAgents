"""
Plane 9: Offline Web AI Studio REST/SSE API & OpenAI `/v1` Compatible Server (`api_server.py`).

Mounts onto FastAPI (`mount_harness_routes(app)`):
- `POST /api/harness/chat` (and powers `/api/chat` with 100% legacy + 10-plane typed SSE events)
- `POST /api/runs/{run_id}/cancel` (`<40ms` cooperative token stream preemption)
- `POST /api/runs/{run_id}/approve` (HITL L2-L4 capability approval resolution)
- `POST /api/runs/{run_id}/clarify` (Interactive ambiguity option chip resolution)
- `POST /api/runs/{run_id}/steer` (Mid-flight steering hint injection)
- `GET  /api/harness/status` & `POST /api/harness/profile` (Live CPU/RAM Arena HUD & Profile/Backend switcher)
- `GET  /api/harness/doctor` (Hardware SIMD, RAM & quantized model health report)
- `GET  /api/harness/traces` & `GET /api/harness/traces/{run_id}` (Waterfall Span Traces)
- `GET  /api/harness/artifacts` & `GET /api/harness/artifacts/{artifact_id}` (Artifact & Citation Drawer)
- `POST /api/harness/session/fork`, `/rewind`, `/undo`, `/compact`, `/branches`, `/export`
- `GET  /v1/models`, `POST /v1/chat/completions` (streaming & non-streaming + JSON Schema), `POST /v1/embeddings`
"""

from __future__ import annotations

import asyncio
import base64
import html
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Union

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, Field

from ..config import (
    ApprovalPolicy,
    MODEL_CATALOG,
    get_config,
    public_model_label,
    sanitize_public_model_names,
)
from ..context.artifacts import get_artifact_store
from ..context.compactor import compact_session_history
from ..governance.brokers import get_approval_broker, get_clarification_broker
from ..tools.file_exporter import export_content_to_file, resolve_download_path
from ..kernel import (
    EventType,
    HarnessEvent,
    get_checkpoint_store,
    get_event_bus,
    get_kernel,
    get_shadow_vfs,
    get_steer_queue,
)
from ..memory import get_blackboard, get_procedural_memory, get_session_memory
from ..orchestrator.cascade_router import AGENT_PROTOTYPES, ExecutionMode
from ..orchestrator.skills import get_skill_registry
from ..runtime import (
    GrammarSpec,
    RunCancelledError,
    get_cancellation_registry,
    get_process_rss_mb,
    get_runtime,
)
from ..runtime.constrained import extract_and_repair_json
from ..telemetry import get_trace_store, run_doctor

_RUN_STATE_CACHE: Dict[str, Dict[str, Any]] = {}
_SESSION_EXEC_LOCKS: Dict[str, threading.Lock] = {}
_SESSION_EXEC_LOCKS_GUARD = threading.Lock()


def _get_session_exec_lock(session_id: str) -> threading.Lock:
    """Returns a per-session lock so concurrent turns in the same session execute sequentially without killing the first run."""
    with _SESSION_EXEC_LOCKS_GUARD:
        lock = _SESSION_EXEC_LOCKS.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _SESSION_EXEC_LOCKS[session_id] = lock
        return lock


_NO_CACHE_HEADERS: Dict[str, str] = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


def _slugify_folder_name(folder_path: str) -> str:
    """Derives a safe URL slug from an external workspace directory name."""
    base = os.path.basename(os.path.normpath(folder_path or ""))
    slug = re.sub(r"[^A-Za-z0-9_.\-]+", "_", base.lower()).strip("_")
    return slug or "workspace"


def _find_project_html_entry(proj_root: str) -> tuple[str, str]:
    """Returns `(rel_path, abs_path)` for an HTML entry in `proj_root`, or `('', '')`."""
    if not proj_root or not os.path.isdir(proj_root):
        return "", ""
    direct = os.path.abspath(os.path.join(proj_root, "index.html"))
    if os.path.isfile(direct):
        return "index.html", direct
    for root, dirs, files in os.walk(proj_root):
        dirs[:] = [d for d in sorted(dirs) if d not in {".git", ".venv", "__pycache__", "node_modules"}]
        if "index.html" in files:
            cand = os.path.abspath(os.path.join(root, "index.html"))
            if cand.startswith(proj_root + os.sep) or cand == direct:
                return os.path.relpath(cand, proj_root).replace(os.sep, "/"), cand
    return "", ""


def _collect_live_workspace_snapshot(proj_root: str) -> Dict[str, Any]:
    """Inspects current files, spec metadata, HTML entry, and state signature inside a workspace."""
    files_list: List[Dict[str, Any]] = []
    max_mtime = 0.0
    if proj_root and os.path.isdir(proj_root):
        for root, dirs, filenames in os.walk(proj_root):
            dirs[:] = [d for d in sorted(dirs) if d not in {".git", ".venv", "__pycache__", "node_modules"} and not d.startswith(".")]
            for fn in sorted(filenames):
                if fn.startswith("."):
                    continue
                full_p = os.path.join(root, fn)
                rel_p = os.path.relpath(full_p, proj_root).replace(os.sep, "/")
                try:
                    st = os.stat(full_p)
                    size_b = int(st.st_size)
                    if st.st_mtime > max_mtime:
                        max_mtime = float(st.st_mtime)
                except OSError:
                    size_b = 0
                files_list.append({"rel_path": rel_p, "size_bytes": size_b})
                if len(files_list) >= 120:
                    break
            if len(files_list) >= 120:
                break

    spec: Dict[str, Any] = {}
    spec_path = os.path.join(proj_root, ".slm_project_spec.json")
    if os.path.isfile(spec_path):
        try:
            with open(spec_path, encoding="utf-8") as sf:
                loaded = json.load(sf)
            if isinstance(loaded, dict):
                spec = loaded
            max_mtime = max(max_mtime, float(os.path.getmtime(spec_path)))
        except Exception:
            spec = {}

    html_rel, _ = _find_project_html_entry(proj_root)
    has_engine = os.path.isfile(os.path.join(proj_root, "engine.py"))
    signature = f"{len(files_list)}:{max_mtime:.3f}:{bool(html_rel)}:{has_engine}"
    return {
        "files": files_list,
        "spec": spec,
        "has_engine": has_engine,
        "html_rel": html_rel,
        "signature": signature,
    }


def _render_live_workspace_fallback_html(
    proj_root: str,
    proj_slug: str,
    proj_name: str,
    snap: Optional[Dict[str, Any]] = None,
) -> str:
    """Renders a live auto-refreshing workspace preview page when `index.html` is not yet built."""
    data = snap if isinstance(snap, dict) else _collect_live_workspace_snapshot(proj_root)
    spec = data.get("spec") if isinstance(data.get("spec"), dict) else {}
    files_list = list(data.get("files") or [])
    has_engine = bool(data.get("has_engine"))
    sig = str(data.get("signature") or "0")

    display_name = str(spec.get("project_name") or proj_name or proj_slug or "Workspace").strip()
    description = str(spec.get("description") or "").strip()
    phases = spec.get("plan_phases") if isinstance(spec.get("plan_phases"), list) else []
    completed = int(spec.get("completed_phases") or 0)

    status_badge = (
        "Live Backend / Phase Build Active"
        if files_list
        else "Workspace Ready — Waiting for First Build"
    )
    file_rows_html = "".join(
        f'<li><code>{html.escape(f["rel_path"])}</code><span>{int(f["size_bytes"]):,} B</span></li>'
        for f in files_list[:40]
    ) or '<li class="empty">No files written yet. Ask Agent mode to build or add <code>index.html</code>.</li>'

    phase_badges_html = ""
    if phases:
        phase_items = []
        for idx, ph in enumerate(phases[:8], start=1):
            ph_title = str(ph.get("title") if isinstance(ph, dict) else ph)[:60]
            done = idx <= completed
            cls = "phase-done" if done else "phase-pending"
            mark = "&#10003;" if done else f"{idx}"
            phase_items.append(f'<span class="phase-pill {cls}">{mark} {html.escape(ph_title)}</span>')
        phase_badges_html = f'<div class="phases">{"".join(phase_items)}</div>'

    engine_console_html = ""
    if has_engine:
        engine_console_html = (
            '<section class="card">'
            '<h2>Interactive Engine Console</h2>'
            '<p class="muted">Live test <code>POST /api/projects/' + html.escape(proj_slug) + '/action</code> while UI files are synthesized.</p>'
            '<textarea id="eng-payload" rows="3">{"action": "get_state"}</textarea>'
            '<div class="row"><button type="button" onclick="runEngineProbe()">Execute Action</button>'
            '<span id="eng-status" class="muted"></span></div>'
            '<pre id="eng-out">Ready.</pre>'
            '</section>'
        )

    desc_html = f'<p class="desc">{html.escape(description)}</p>' if description else ""
    cfg_json = json.dumps({"slug": proj_slug, "folder": proj_root, "sig": sig})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{html.escape(display_name)} — Live Canvas Preview</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; background: #f8fafc; color: #0f172a; padding: 18px; line-height: 1.5; }}
    .wrap {{ max-width: 820px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }}
    .banner {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; box-shadow: 0 2px 8px rgba(15,23,42,0.04); }}
    .badge {{ display: inline-flex; align-items: center; gap: 7px; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #059669; background: #ecfdf5; border: 1px solid #a7f3d0; padding: 3px 10px; border-radius: 999px; margin-bottom: 8px; }}
    .dot {{ width: 7px; height: 7px; border-radius: 50%; background: #10b981; animation: pulse 1.6s infinite; }}
    @keyframes pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.35; }} }}
    h1 {{ margin: 0 0 4px; font-size: 1.15rem; font-weight: 700; }}
    .path {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; color: #64748b; word-break: break-all; }}
    .desc {{ margin: 8px 0 0; font-size: 0.84rem; color: #334155; }}
    .phases {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
    .phase-pill {{ font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px; border: 1px solid #cbd5e1; background: #f1f5f9; color: #475569; }}
    .phase-done {{ background: #ecfdf5; border-color: #6ee7b7; color: #065f46; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px 16px; }}
    h2 {{ margin: 0 0 8px; font-size: 0.85rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #475569; }}
    .files {{ list-style: none; margin: 0; padding: 0; max-height: 220px; overflow-y: auto; }}
    .files li {{ display: flex; justify-content: space-between; align-items: center; padding: 5px 8px; border-bottom: 1px solid #f1f5f9; font-size: 12px; }}
    .files li:last-child {{ border-bottom: none; }}
    .files li.empty {{ color: #64748b; justify-content: flex-start; gap: 6px; }}
    .files span {{ font-size: 11px; color: #64748b; font-family: ui-monospace, monospace; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #f1f5f9; padding: 1px 5px; border-radius: 4px; color: #0f172a; }}
    .muted {{ font-size: 12px; color: #64748b; margin: 0 0 8px; }}
    textarea {{ width: 100%; border: 1px solid #cbd5e1; border-radius: 8px; padding: 8px 10px; font-family: ui-monospace, monospace; font-size: 12px; margin-bottom: 8px; }}
    .row {{ display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }}
    button {{ background: #0f172a; color: #ffffff; border: none; border-radius: 7px; padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; }}
    pre {{ margin: 0; background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 8px; font-size: 11.5px; overflow-x: auto; }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="banner">
      <div class="badge"><span class="dot"></span>{html.escape(status_badge)}</div>
      <h1>{html.escape(display_name)}</h1>
      <div class="path">{html.escape(proj_root)}</div>
      {desc_html}
      {phase_badges_html}
    </section>
    {engine_console_html}
    <section class="card">
      <h2>Workspace Files ({len(files_list)})</h2>
      <ul class="files">{file_rows_html}</ul>
    </section>
  </div>
  <script>
    var _cfg = {cfg_json};
    async function runEngineProbe() {{
      var ta = document.getElementById('eng-payload');
      var out = document.getElementById('eng-out');
      var st = document.getElementById('eng-status');
      try {{
        var body = JSON.parse((ta && ta.value) || '{{}}');
        if (st) st.textContent = 'Running...';
        var res = await fetch('/api/projects/' + encodeURIComponent(_cfg.slug) + '/action', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify(body)
        }});
        var data = await res.json();
        if (out) out.textContent = JSON.stringify(data, null, 2);
        if (st) st.textContent = res.ok ? '200 OK' : ('HTTP ' + res.status);
      }} catch (err) {{
        if (out) out.textContent = String(err);
        if (st) st.textContent = 'Error';
      }}
    }}
    setInterval(async function () {{
      try {{
        var url = '/api/projects/builder/live-preview-status?project_slug=' + encodeURIComponent(_cfg.slug) + '&folder_path=' + encodeURIComponent(_cfg.folder);
        var res = await fetch(url, {{ cache: 'no-store' }});
        if (!res.ok) return;
        var d = await res.json();
        if (d && d.has_html && d.html_url) {{
          window.location.replace(d.html_url + '?_t=' + Date.now());
        }} else if (d && d.signature && d.signature !== _cfg.sig) {{
          window.location.reload();
        }}
      }} catch (e) {{}}
    }}, 2500);
  </script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Attachment Materialization Helper
# ---------------------------------------------------------------------------

def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.basename(name or "attachment.bin"))
    return cleaned[:120] or "attachment.bin"


def materialize_web_attachments(
    session_id: str,
    attachments: Sequence[Any],
) -> List[str]:
    """
    Decodes Web Studio base64 / raw-text attachments into `<data_dir>/uploads/<session_id>/`
    and registers them in `ArtifactStore` (binding `.db`/`.sqlite` to `TurnBlackboard`).
    """
    if not attachments:
        return []

    cfg = get_config()
    sess_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", session_id or "default")[:64]
    upload_dir = os.path.join(cfg.data_dir, "uploads", sess_slug)
    os.makedirs(upload_dir, exist_ok=True)

    art_store = get_artifact_store()
    bb = get_blackboard()
    saved_paths: List[str] = []

    for idx, att in enumerate(attachments):
        if isinstance(att, dict):
            name = str(att.get("name") or f"file_{idx}")
            data = att.get("data") or att.get("content") or ""
        else:
            name = str(getattr(att, "name", "") or f"file_{idx}")
            data = getattr(att, "data", "") or getattr(att, "content", "") or ""

        if not data:
            continue

        raw_bytes: bytes
        if isinstance(data, bytes):
            raw_bytes = data
        elif isinstance(data, str):
            payload_str = data.split("base64,", 1)[1] if "base64," in data else data
            try:
                raw_bytes = base64.b64decode(payload_str, validate=False)
                if not raw_bytes and data:
                    raw_bytes = data.encode("utf-8", errors="ignore")
            except Exception:
                raw_bytes = data.encode("utf-8", errors="ignore")
        else:
            continue

        fname = _safe_filename(name)
        dest_path = os.path.join(upload_dir, fname)
        with open(dest_path, "wb") as f:
            f.write(raw_bytes)

        entry = art_store.ingest_file(dest_path)
        if entry.kind == "sqlite" or fname.lower().endswith((".db", ".sqlite", ".sqlite3")):
            bb.put(session_id, "active_sqlite_db", dest_path)
        saved_paths.append(dest_path)

    return saved_paths


# ---------------------------------------------------------------------------
# Unified Legacy + 10-Plane Harness Chat SSE Streamer
# ---------------------------------------------------------------------------

def _normalize_agent_pin(target_agent: Optional[str]) -> Optional[str]:
    if not target_agent:
        return None
    raw = target_agent.strip()
    if not raw or raw.lower() in ("auto", "orchestrator", "slm_orchestrator", "slmorchestrator"):
        return None
    if raw in AGENT_PROTOTYPES:
        return raw
    if f"slm_{raw.lower()}" in AGENT_PROTOTYPES:
        return f"slm_{raw.lower()}"

    alias_map = {
        "sql": "slm_text_to_sql",
        "texttosql": "slm_text_to_sql",
        "textsql": "slm_text_to_sql",
        "code": "slm_code_interpreter",
        "codeinterpreter": "slm_code_interpreter",
        "pdf": "slm_pdf",
        "pdfchat": "slm_pdf",
        "documentparser": "slm_document_parser",
        "docparser": "slm_document_parser",
        "vision": "slm_vision_parser",
        "visionparser": "slm_vision_parser",
        "data": "slm_data_analyst",
        "dataanalyst": "slm_data_analyst",
        "rag": "slm_rag",
        "planner": "slm_task_planner",
        "taskplanner": "slm_task_planner",
        "summarizer": "slm_summarizer",
        "web": "slm_web_agent",
        "webagent": "slm_web_agent",
        "scraper": "slm_web_scraper",
        "webscraper": "slm_web_scraper",
        "search": "slm_search_orchestrator",
        "searchorchestrator": "slm_search_orchestrator",
        "cli": "slm_cli",
        "cliagent": "slm_cli",
        "git": "slm_git",
        "gitrepomanager": "slm_git",
        "json": "slm_json_cleaner",
        "jsoncleaner": "slm_json_cleaner",
        "dbmigrator": "slm_db_migrator",
        "databasemigrator": "slm_db_migrator",
        "email": "slm_email",
        "emailassistant": "slm_email",
        "meeting": "slm_meeting",
        "meetingsummarizer": "slm_meeting",
        "memory": "slm_memory",
        "memorymanager": "slm_memory",
        "pkb": "slm_pkb",
        "pkbagent": "slm_pkb",
        "translation": "slm_translation",
        "translationhub": "slm_translation",
        "math": "slm_math",
        "mathagent": "slm_math",
        "security": "slm_security_audit",
        "securityaudit": "slm_security_audit",
        "embeddings": "slm_embeddings",
        "embeddingsserver": "slm_embeddings",
        "voice": "slm_voice",
        "voiceagent": "slm_voice",
    }
    norm = raw.lower().replace("slm", "").replace("_", "").replace("-", "")
    return alias_map.get(norm)


_HUMAN_AGENT_THOUGHTS: Dict[str, str] = {
    "slm_rag": "Analyzing your document sections and retrieving grounded facts & metrics...",
    "slm_pdf": "Parsing PDF layout, tables, and sections for grounded synthesis...",
    "slm_code_interpreter": "Preparing isolated Python execution environment and verifying logic...",
    "slm_text_to_sql": "Inspecting relational schema and compiling verified SQL query...",
    "slm_data": "Running tabular aggregations and statistical checks on your dataset...",
    "slm_math": "Solving mathematical expressions symbolically with step-by-step verification...",
    "slm_web_agent": "Searching live web sources and extracting benchmark insights...",
    "slm_web_scraper": "Extracting structured data from web pages...",
    "slm_search_orchestrator": "Synthesizing live web research and industry benchmarks...",
    "slm_summarizer": "Distilling key executive takeaways and action items...",
    "slm_task_planner": "Decomposing goal into a structured milestone roadmap...",
    "slm_vision_parser": "Analyzing visual layout, charts, and structural elements...",
    "direct_assistant": "Synthesizing a clear, structured response tailored to your request...",
}


def _human_routing_thought(primary_agent: str, user_message: str) -> str:
    q_low = (user_message or "").lower()
    if any(w in q_low for w in ("youtube.com", "youtu.be", "vimeo.com", "loom.com", "ted.com")):
        return "Inspecting online video metadata, creator chapters, and timestamped transcript..."
    if any(w in q_low for w in (".mp4", ".mov", ".webm", ".mkv", ".avi", "analyze video", "analyse video")):
        return "Inspecting video stream keyframes, running RapidOCR on visual frames, and transcribing audio..."
    if any(w in q_low for w in (".wav", ".mp3", ".m4a", ".ogg", ".flac", "analyze audio", "analyse audio", "transcribe")):
        return "Analyzing audio signal telemetry and running SLM Speech Engine speech-to-text transcription..."
    if any(w in q_low for w in ("read this document", "read document", "analyze document", "give me all details", "don't have to go through")):
        return "Performing zero-omission deep document extraction across all pages, metrics, and sections..."
    if any(w in q_low for w in ("ppt", "pptx", "powerpoint", "presentation", "slide deck")):
        return "Designing a widescreen 16:9 presentation deck with executive layout, visual hierarchy, and KPI cards..."
    if any(w in q_low for w in ("resume", "cv")) and any(w in q_low for w in ("improve", "review", "rewrite", "critique", "upgrade")):
        return "Reviewing your resume against 2026 executive hiring benchmarks to strengthen impact metrics and positioning..."
    if any(w in q_low for w in ("download", "down load", "export", "convert")):
        return "Structuring content and preparing styled downloadable files (.pptx, .pdf, .docx, .html)..."
    return _HUMAN_AGENT_THOUGHTS.get(
        primary_agent,
        f"Routing request to {primary_agent.replace('slm_', 'SLM ').replace('_', ' ').title()} for grounded synthesis...",
    )


def build_harness_chat_streaming_response(
    *,
    session_id: str,
    req_id: str,
    message: str,
    target_agent: str = "auto",
    attachments: Sequence[Any] = (),
    forced_mode_str: Optional[str] = None,
    json_schema: Optional[Dict[str, Any]] = None,
    web_search: bool = False,
    design_tone: str = "",
    active_skills: Sequence[str] = (),
    max_tokens: int = 2400,
    reasoning_effort: str = "medium",
    interaction_mode: str = "agent",
    clarification_choice: Optional[str] = None,
    client_surface: str = "desktop",
    auto_build: bool = False,
    active_project_dir: Optional[str] = None,
    history: Sequence[Dict[str, Any]] = (),
) -> StreamingResponse:
    """
    Runs `TurnStateMachine` on a MultiThreadExecutionScheduler worker lane and streams
    dual-compatible SSE frames (`thought`, `token`, `done`, `error` + rich 10-plane events
    `run_started`, `plan_created`, `clarification_needed`, `citations`, `cancelled`).
    """
    # Ensure web server mode uses async ticket resolution rather than blocking terminal stdin
    get_approval_broker().set_interactive_handler(None)
    get_clarification_broker().set_interactive_handler(None)

    run_id = req_id.strip() if req_id and req_id.strip() else f"run_{uuid.uuid4().hex[:10]}"
    sid = session_id.strip() if session_id and session_id.strip() else "default_session"
    pinned = _normalize_agent_pin(target_agent)
    eff_norm = (reasoning_effort or "medium").strip().lower()
    if eff_norm not in ("low", "medium", "high"):
        eff_norm = "medium"

    if design_tone:
        get_blackboard().put(sid, "preferred_design_tone", design_tone.strip().lower())

    forced_mode: Optional[ExecutionMode] = None
    if forced_mode_str:
        try:
            forced_mode = ExecutionMode(forced_mode_str)
        except ValueError:
            if forced_mode_str.lower() in ("plan", "dag", "plan_dag"):
                forced_mode = ExecutionMode.PLAN_DAG

    bus = get_event_bus()
    ev_queue = bus.subscribe_run_queue(run_id)
    worker_done = threading.Event()
    outcome_box: Dict[str, Any] = {}
    recorded_thoughts: List[str] = []
    recorded_tokens: List[str] = []
    recorded_reasoning: List[str] = []
    _RUN_STATE_CACHE[run_id] = {
        "status": "running",
        "run_id": run_id,
        "session_id": sid,
        "started_at": time.time(),
        "thoughts": [],
        "reasoning": "",
        "streamed_text": "",
        "payload": None,
    }

    def _record_run_event(ev: HarnessEvent) -> None:
        if ev.run_id != run_id:
            return
        et = ev.event_type
        p = ev.payload
        msg_to_add = ""
        if et == EventType.ROUTE_DECIDED:
            msg_to_add = _human_routing_thought(str(p.get("primary_agent") or pinned or "SLMOrchestrator"), message)
        elif et == EventType.PLAN_CREATED:
            steps = p.get("steps") or []
            if steps and isinstance(steps[0], dict):
                msg_to_add = f"Compiled {len(steps)}-step topological DAG: " + " -> ".join(
                    f"{s.get('node_id')}:{s.get('agent')}" for s in steps
                )
            else:
                msg_to_add = f"Formulated {len(steps)}-step Execution Plan ({p.get('reasoning_effort', eff_norm).upper()} reasoning)"
        elif et in (EventType.STEP_STARTED, EventType.STEP_COMPLETED):
            msg_to_add = str(p.get("message") or f"Executing {p.get('agent', 'step')} on CPU...")
        elif et == EventType.TOOL_EXEC_STARTED:
            t_args = json.dumps(p.get("arguments") or {}, ensure_ascii=False)[:110]
            msg_to_add = f"Tool call: {p.get('tool')}({t_args})"
        elif et == EventType.TOOL_RESULT:
            status_lbl = "ok" if p.get("ok") else "failed"
            msg_to_add = f"Tool result: {p.get('tool')} [{status_lbl}] ({p.get('duration_ms')}ms)"
        elif et == EventType.VERIFIER_PASSED:
            msg_to_add = f"Deterministic verifier passed ({p.get('agent', 'check')})"
        elif et == EventType.REASONING_DELTA:
            r_tok = str(p.get("text") or "")
            if r_tok:
                recorded_reasoning.append(r_tok)
        elif et == EventType.TOKEN_DELTA:
            tok = str(p.get("text") or "")
            if tok:
                recorded_tokens.append(tok)

        if msg_to_add:
            msg_to_add = sanitize_public_model_names(msg_to_add)
        if msg_to_add and msg_to_add not in recorded_thoughts:
            recorded_thoughts.append(msg_to_add)
        state_entry = _RUN_STATE_CACHE.get(run_id)
        if state_entry and state_entry.get("status") == "running":
            state_entry["thoughts"] = list(recorded_thoughts)
            if recorded_reasoning:
                state_entry["reasoning"] = "".join(recorded_reasoning)
            if recorded_tokens:
                state_entry["streamed_text"] = "".join(recorded_tokens)

    unsub_recorder = bus.subscribe(_record_run_event)

    def _worker() -> None:
        cancels = get_cancellation_registry()
        pre_ctok = cancels.create(run_id)
        sess_lock = _get_session_exec_lock(sid)
        acquired = False
        try:
            if not sess_lock.acquire(blocking=False):
                bus.emit(
                    EventType.STEP_STARTED,
                    run_id,
                    sid,
                    agent=pinned or "SLMOrchestrator",
                    message="On hold — waiting cleanly for the active request in this session to finish first...",
                )
                while not acquired:
                    if pre_ctok.is_cancelled:
                        cancel_reason = pre_ctok.reason or "Cancelled while queued on hold"
                        bus.emit(
                            EventType.RUN_CANCELLED,
                            run_id,
                            sid,
                            reason=cancel_reason,
                            total_ms=0.0,
                        )
                        _RUN_STATE_CACHE[run_id] = {
                            "status": "cancelled",
                            "run_id": run_id,
                            "session_id": sid,
                            "thoughts": list(recorded_thoughts),
                            "reasoning": "".join(recorded_reasoning),
                            "streamed_text": "",
                            "payload": {
                                "type": "cancelled",
                                "event_type": "run_cancelled",
                                "reason": cancel_reason,
                                "response": "*(Queued request cancelled before starting)*",
                                "routed_agent": pinned or "SLMOrchestrator",
                                "thoughts": list(recorded_thoughts),
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            },
                        }
                        return
                    acquired = sess_lock.acquire(timeout=0.12)
            else:
                acquired = True

            if pre_ctok.is_cancelled:
                cancel_reason = pre_ctok.reason or "Cancelled by user"
                bus.emit(EventType.RUN_CANCELLED, run_id, sid, reason=cancel_reason, total_ms=0.0)
                _RUN_STATE_CACHE[run_id] = {
                    "status": "cancelled",
                    "run_id": run_id,
                    "session_id": sid,
                    "thoughts": list(recorded_thoughts),
                    "reasoning": "".join(recorded_reasoning),
                    "streamed_text": "",
                    "payload": {
                        "type": "cancelled",
                        "event_type": "run_cancelled",
                        "reason": cancel_reason,
                        "response": "*(Generation stopped by user)*",
                        "routed_agent": pinned or "SLMOrchestrator",
                        "thoughts": list(recorded_thoughts),
                        "session_id": sid,
                        "req_id": run_id,
                        "run_id": run_id,
                    },
                }
                return

            file_paths = materialize_web_attachments(sid, attachments)
            query = (message or "").strip()
            if not query and file_paths:
                query = f"Analyze the attached file ({os.path.basename(file_paths[0])}) and summarize key insights."
            outcome = get_kernel().run_turn(
                user_query=query,
                session_id=sid,
                run_id=run_id,
                attachments=file_paths,
                pinned_agent=pinned,
                forced_mode=forced_mode,
                json_schema=json_schema,
                web_search=web_search,
                active_skills=active_skills,
                max_tokens=max_tokens,
                reasoning_effort=eff_norm,
                interaction_mode=(interaction_mode or "agent").strip().lower(),
                clarification_choice=clarification_choice,
                client_surface=(client_surface or "desktop").strip().lower(),
                auto_build=bool(auto_build),
                active_project_dir=active_project_dir,
                client_history=history,
            )
            outcome_box["outcome"] = outcome
            trace_rec = get_trace_store().get_trace(run_id)
            merged_thoughts = list(recorded_thoughts or _RUN_STATE_CACHE.get(run_id, {}).get("thoughts") or [])
            merged_reasoning = "".join(recorded_reasoning)
            final_response_text = str(getattr(outcome, "final_text", "") or "")
            if not final_response_text.strip() and merged_reasoning.strip():
                final_response_text = f"### Reasoning\n\n{merged_reasoning.strip()}"
            done_payload = {
                "type": "cancelled" if getattr(outcome, "cancelled", False) else "done",
                "event_type": "run_cancelled" if getattr(outcome, "cancelled", False) else "run_completed",
                "response": final_response_text,
                "reasoning": merged_reasoning,
                "routed_agent": str(getattr(outcome, "agent_used", "") or pinned or "SLMOrchestrator"),
                "thoughts": [sanitize_public_model_names(t) for t in merged_thoughts],
                "citations": getattr(outcome, "citations", None) or [],
                "artifacts": getattr(outcome, "artifacts", None) or [],
                "structured_output": getattr(outcome, "structured_output", None),
                "mode": getattr(outcome, "mode", ""),
                "model_id": public_model_label(getattr(outcome, "model_id", "")),
                "ttft_ms": getattr(outcome, "ttft_ms", 0.0),
                "tok_per_sec": getattr(outcome, "tok_per_sec", 0.0),
                "total_ms": getattr(outcome, "total_ms", 0.0),
                "rss_mb": get_process_rss_mb(),
                "trace": trace_rec.to_dict() if trace_rec else None,
                "session_id": sid,
                "req_id": run_id,
                "run_id": run_id,
            }
            _RUN_STATE_CACHE[run_id] = {
                "status": "cancelled" if getattr(outcome, "cancelled", False) else "completed",
                "run_id": run_id,
                "session_id": sid,
                "thoughts": done_payload["thoughts"],
                "reasoning": merged_reasoning,
                "streamed_text": done_payload["response"],
                "payload": done_payload,
            }
        except Exception as exc:
            outcome_box["fatal_error"] = str(exc)
            _RUN_STATE_CACHE[run_id] = {
                "status": "error",
                "run_id": run_id,
                "session_id": sid,
                "error": str(exc),
                "payload": {
                    "type": "error",
                    "event_type": "run_error",
                    "error": str(exc),
                    "session_id": sid,
                    "req_id": run_id,
                    "run_id": run_id,
                },
            }
        finally:
            if acquired:
                try:
                    sess_lock.release()
                except Exception:
                    pass
            cancels.remove(run_id)
            try:
                unsub_recorder()
            except Exception:
                pass
            worker_done.set()

    lane = "fast" if eff_norm == "low" else "compute"
    try:
        get_runtime().arena.scheduler.submit(lane, _worker)
    except Exception:
        threading.Thread(target=_worker, daemon=True, name=f"slm-turn-{run_id}").start()

    async def _sse_gen() -> AsyncIterator[str]:
        all_thoughts: List[str] = []
        streamed_text_parts: List[str] = []
        reasoning_parts: List[str] = []
        routed_agent = pinned or "SLMOrchestrator"
        cfg = get_config()

        def _sse(obj: Dict[str, Any]) -> str:
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

        # Immediately announce `run_id` so UI Stop / Steer controls bind at t=0ms
        yield _sse(
            {
                "type": "run_started",
                "event_type": "run_started",
                "run_id": run_id,
                "req_id": run_id,
                "session_id": sid,
                "profile": cfg.profile.value,
                "reasoning_effort": eff_norm,
                "primary_model": public_model_label(cfg.resolve_model_for_reasoning("primary", eff_norm).model_id),
                "rss_mb": get_process_rss_mb(),
            }
        )

        last_keepalive = time.monotonic()
        try:
            while not worker_done.is_set() or not ev_queue.empty():
                drained = False
                while True:
                    try:
                        ev: HarnessEvent = ev_queue.get_nowait()
                    except Exception:
                        break
                    drained = True
                    et = ev.event_type
                    p = ev.payload

                    if et == EventType.ROUTE_DECIDED:
                        routed_agent = str(p.get("primary_agent") or routed_agent)
                        msg = _human_routing_thought(routed_agent, message)
                        all_thoughts.append(msg)
                        yield _sse(
                            {
                                "type": "thought",
                                "event_type": et.value,
                                "thought": msg,
                                "thoughts": all_thoughts,
                                "routed_agent": routed_agent,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et == EventType.PLAN_CREATED:
                        steps = p.get("steps") or []
                        if steps and isinstance(steps[0], dict):
                            msg = f"Compiled {len(steps)}-step topological DAG: " + " -> ".join(
                                f"{s.get('node_id')}:{s.get('agent')}" for s in steps
                            )
                        else:
                            msg = f"Formulated {len(steps)}-step Execution Plan ({p.get('reasoning_effort', eff_norm).upper()} reasoning)"
                        all_thoughts.append(msg)
                        yield _sse(
                            {
                                "type": "thought",
                                "event_type": et.value,
                                "thought": msg,
                                "thoughts": all_thoughts,
                                "plan_steps": steps,
                                "reasoning_effort": p.get("reasoning_effort", eff_norm),
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et in (EventType.STEP_STARTED, EventType.STEP_COMPLETED):
                        msg = sanitize_public_model_names(str(p.get("message") or f"Executing {p.get('agent', 'step')} on CPU..."))
                        if msg and msg not in all_thoughts:
                            all_thoughts.append(msg)
                        yield _sse(
                            {
                                "type": "thought",
                                "event_type": et.value,
                                "thought": msg,
                                "thoughts": all_thoughts,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et == EventType.REASONING_DELTA:
                        r_txt = str(p.get("text") or "")
                        if r_txt:
                            reasoning_parts.append(r_txt)
                            yield _sse(
                                {
                                    "type": "reasoning",
                                    "event_type": et.value,
                                    "text": r_txt,
                                    "session_id": sid,
                                    "req_id": run_id,
                                    "run_id": run_id,
                                }
                            )

                    elif et == EventType.PREFILL_PROGRESS:
                        yield _sse(
                            {
                                "type": "prefill_progress",
                                "event_type": et.value,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et == EventType.TOOL_EXEC_STARTED:
                        t_args = json.dumps(p.get("arguments") or {}, ensure_ascii=False)[:110]
                        msg = f"Tool call: {p.get('tool')}({t_args})"
                        all_thoughts.append(msg)
                        yield _sse(
                            {
                                "type": "thought",
                                "event_type": et.value,
                                "thought": msg,
                                "thoughts": all_thoughts,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et == EventType.TOOL_RESULT:
                        status_lbl = "ok" if p.get("ok") else "failed"
                        msg = f"Tool result: {p.get('tool')} [{status_lbl}] ({p.get('duration_ms')}ms)"
                        all_thoughts.append(msg)
                        yield _sse(
                            {
                                "type": "thought",
                                "event_type": et.value,
                                "thought": msg,
                                "thoughts": all_thoughts,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et in (EventType.VERIFIER_PASSED, EventType.VERIFIER_FAILED, EventType.VERIFIER_RETRY):
                        if et == EventType.VERIFIER_PASSED:
                            msg = f"Deterministic verifier passed ({p.get('agent', 'check')})"
                        elif et == EventType.VERIFIER_RETRY:
                            msg = f"Architectural Self-Review Critic triggered refinement: {str(p.get('feedback', ''))[:120]}"
                        else:
                            msg = f"Verifier caught issue — auto-repairing: {str(p.get('feedback', ''))[:120]}"
                        all_thoughts.append(msg)
                        yield _sse(
                            {
                                "type": "thought",
                                "event_type": et.value,
                                "thought": msg,
                                "thoughts": all_thoughts,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et == EventType.APPROVAL_REQUIRED:
                        yield _sse(
                            {
                                "type": "approval_required",
                                "event_type": et.value,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et == EventType.APPROVAL_RESOLVED:
                        yield _sse(
                            {
                                "type": "approval_resolved",
                                "event_type": et.value,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et == EventType.CLARIFICATION_NEEDED:
                        yield _sse(
                            {
                                "type": "clarification_needed",
                                "event_type": et.value,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et == EventType.CLARIFICATION_RESOLVED:
                        yield _sse(
                            {
                                "type": "clarification_resolved",
                                "event_type": et.value,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et in (EventType.CITATIONS_EMITTED, EventType.ARTIFACT_CREATED):
                        yield _sse(
                            {
                                "type": et.value,
                                "event_type": et.value,
                                "payload": p,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )

                    elif et == EventType.TOKEN_DELTA:
                        tok = str(p.get("text") or "")
                        if tok:
                            streamed_text_parts.append(tok)
                            yield _sse(
                                {
                                    "type": "token",
                                    "event_type": et.value,
                                    "token": tok,
                                    "ttft_ms": p.get("ttft_ms"),
                                    "tok_per_sec": p.get("tok_per_sec"),
                                    "model_id": public_model_label(p.get("model_id")),
                                    "session_id": sid,
                                    "req_id": run_id,
                                    "run_id": run_id,
                                }
                            )

                    elif et == EventType.RUN_CANCELLED:
                        partial = "".join(streamed_text_parts).strip()
                        if partial:
                            partial += "\n\n*(Generation stopped by user)*"
                        else:
                            partial = "*(Generation stopped by user)*"
                        all_thoughts.append(f"Generation cancelled in {p.get('total_ms', 0)}ms")
                        yield _sse(
                            {
                                "type": "cancelled",
                                "event_type": et.value,
                                "reason": p.get("reason", "Cancelled by user"),
                                "response": partial,
                                "routed_agent": routed_agent,
                                "thoughts": all_thoughts,
                                "total_ms": p.get("total_ms", 0),
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )
                        return

                    elif et == EventType.RUN_ERROR:
                        yield _sse(
                            {
                                "type": "error",
                                "event_type": et.value,
                                "error": p.get("error", "Execution error"),
                                "thoughts": all_thoughts,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )
                        return

                    elif et == EventType.RUN_COMPLETED:
                        trace_rec = get_trace_store().get_trace(run_id)
                        final_txt = str(p.get("final_text") or "".join(streamed_text_parts))
                        reasoning_txt = "".join(reasoning_parts).strip()
                        if not final_txt.strip() and reasoning_txt:
                            final_txt = f"### Reasoning\n\n{reasoning_txt}"
                        routed_agent = str(p.get("agent_used") or routed_agent)
                        yield _sse(
                            {
                                "type": "done",
                                "event_type": et.value,
                                "response": final_txt,
                                "reasoning": reasoning_txt,
                                "routed_agent": routed_agent,
                                "thoughts": all_thoughts,
                                "citations": p.get("citations") or [],
                                "artifacts": p.get("artifacts") or [],
                                "structured_output": p.get("structured_output"),
                                "mode": p.get("mode"),
                                "model_id": public_model_label(p.get("model_id")),
                                "ttft_ms": p.get("ttft_ms", 0.0),
                                "tok_per_sec": p.get("tok_per_sec", 0.0),
                                "total_ms": p.get("total_ms", 0.0),
                                "rss_mb": get_process_rss_mb(),
                                "trace": trace_rec.to_dict() if trace_rec else None,
                                "session_id": sid,
                                "req_id": run_id,
                                "run_id": run_id,
                            }
                        )
                        return

                if run_id in _RUN_STATE_CACHE and _RUN_STATE_CACHE[run_id].get("status") == "running":
                    if len(all_thoughts) > len(_RUN_STATE_CACHE[run_id].get("thoughts") or []):
                        _RUN_STATE_CACHE[run_id]["thoughts"] = list(all_thoughts)
                    if reasoning_parts:
                        _RUN_STATE_CACHE[run_id]["reasoning"] = "".join(reasoning_parts)
                    if streamed_text_parts:
                        _RUN_STATE_CACHE[run_id]["streamed_text"] = "".join(streamed_text_parts)
                now_mono = time.monotonic()
                if not drained and (now_mono - last_keepalive) >= 2.0:
                    last_keepalive = now_mono
                    yield ": keepalive\n\n"
                elif drained:
                    last_keepalive = now_mono
                await asyncio.sleep(0.005 if drained else 0.01)

            if "fatal_error" in outcome_box:
                yield _sse(
                    {
                        "type": "error",
                        "event_type": "run_error",
                        "error": outcome_box["fatal_error"],
                        "thoughts": all_thoughts,
                        "session_id": sid,
                        "req_id": run_id,
                        "run_id": run_id,
                    }
                )
            elif run_id in _RUN_STATE_CACHE and _RUN_STATE_CACHE[run_id].get("payload"):
                yield _sse(_RUN_STATE_CACHE[run_id]["payload"])
        finally:
            # Never cancel the background worker when the window/tab changes or SSE disconnects;
            # let the worker complete and save the turn so the UI can seamlessly resume/poll.
            bus.unsubscribe_run_queue(run_id, ev_queue)

    return StreamingResponse(
        _sse_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class HarnessChatRequest(BaseModel):
    session_id: str = "default_session"
    req_id: str = ""
    message: str = ""
    target_agent: str = "auto"
    attachments: List[Dict[str, Any]] = Field(default_factory=list)
    history: List[Dict[str, Any]] = Field(default_factory=list)
    system_prompt: str = ""
    web_search: bool = False
    design_tone: str = ""
    active_skills: List[str] = Field(default_factory=list)
    forced_mode: Optional[str] = None
    json_schema: Optional[Dict[str, Any]] = None
    max_tokens: int = 2400
    reasoning_effort: str = "medium"
    interaction_mode: str = "agent"
    clarification_choice: Optional[str] = None
    client_surface: str = "desktop"
    auto_build: bool = False
    active_project_dir: Optional[str] = None


class CancelRunRequest(BaseModel):
    reason: str = "Cancelled by user from Web AI Studio"


class ApproveRunRequest(BaseModel):
    approved: bool
    remember_for_session: bool = False
    ticket_id: Optional[str] = None


class ClarifyRunRequest(BaseModel):
    answer: str
    ticket_id: Optional[str] = None


class SteerRunRequest(BaseModel):
    hint: str


class SwitchProfileRequest(BaseModel):
    profile: Optional[str] = None
    preferred_backend: Optional[str] = None
    approval_policy: Optional[str] = None


class SessionBranchRequest(BaseModel):
    session_id: str
    branch_name: str = ""


class SessionRewindRequest(BaseModel):
    session_id: str
    turns: int = 1


class SessionActionRequest(BaseModel):
    session_id: str


class MemoryFactRequest(BaseModel):
    fact: str


class ExportDocumentRequest(BaseModel):
    content: str = ""
    format: str = "pdf"
    filename: Optional[str] = None
    title: Optional[str] = None
    tone: str = ""
    session_id: Optional[str] = None


class SkillSaveRequest(BaseModel):
    name: str
    title: str = ""
    description: str = ""
    instructions: str = ""
    preferred_role: str = "primary"
    preferred_agent: str = ""
    preferred_tone: str = ""
    output_formats: List[str] = Field(default_factory=list)
    triggers: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    enabled: bool = True


class SkillGenerateRequest(BaseModel):
    prompt: str = ""
    session_id: str = ""
    context_text: str = ""
    preferred_tone: str = ""


class SkillToggleRequest(BaseModel):
    enabled: Optional[bool] = None


class OpenAIChatCompletionRequest(BaseModel):
    model: str = "slm-auto"
    messages: List[Dict[str, Any]]
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 2400
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    response_format: Optional[Dict[str, Any]] = None
    user: Optional[str] = None


class OpenAIEmbeddingsRequest(BaseModel):
    input: Union[str, List[str]]
    model: str = "mxbai-embed-large-onnx"


# ---------------------------------------------------------------------------
# Route Mounting Function
# ---------------------------------------------------------------------------

def mount_harness_routes(app: FastAPI) -> None:
    """Attaches all 10-Plane Harness REST/SSE and OpenAI `/v1` routes to `app`."""

    @app.post("/api/harness/chat")
    async def harness_chat(req: HarnessChatRequest) -> StreamingResponse:
        return build_harness_chat_streaming_response(
            session_id=req.session_id,
            req_id=req.req_id,
            message=req.message,
            target_agent=req.target_agent,
            attachments=req.attachments,
            forced_mode_str=req.forced_mode,
            json_schema=req.json_schema,
            web_search=req.web_search,
            design_tone=req.design_tone,
            active_skills=req.active_skills,
            max_tokens=req.max_tokens,
            reasoning_effort=req.reasoning_effort,
            interaction_mode=req.interaction_mode,
            clarification_choice=req.clarification_choice,
            client_surface=req.client_surface,
            auto_build=req.auto_build,
            active_project_dir=req.active_project_dir,
        )

    @app.post("/api/harness/models/ensure")
    async def ensure_model_endpoint(req: Request) -> Dict[str, Any]:
        body = await req.json()
        role = str(body.get("role") or "primary")
        reasoning_effort = str(body.get("reasoning_effort") or "medium")
        model_id = body.get("model_id")
        return get_runtime().ensure_capability_model(
            role=role,
            reasoning_effort=reasoning_effort,
            model_id=model_id,
        )

    # --- Declarative Skill Repository (`.slm/skills/<name>/SKILL.md`) Endpoints ---

    @app.get("/api/harness/skills")
    async def list_skills_endpoint() -> Dict[str, Any]:
        reg = get_skill_registry()
        reg.reload()
        return {
            "ok": True,
            "repo_dir": reg.repo_dir(),
            "skills": [s.to_dict() for s in reg.list_skills()],
        }

    @app.post("/api/harness/skills")
    async def save_skill_endpoint(req: SkillSaveRequest) -> Dict[str, Any]:
        reg = get_skill_registry()
        sdef = reg.save_skill(
            name=req.name,
            title=req.title,
            description=req.description,
            instructions=req.instructions,
            preferred_role=req.preferred_role,
            preferred_agent=req.preferred_agent,
            preferred_tone=req.preferred_tone,
            output_formats=req.output_formats,
            triggers=req.triggers,
            tags=req.tags,
            enabled=req.enabled,
            source="user",
        )
        return {
            "ok": True,
            "skill": sdef.to_dict(),
            "skills": [s.to_dict() for s in reg.list_skills()],
        }

    @app.post("/api/harness/skills/generate")
    async def generate_skill_endpoint(req: SkillGenerateRequest) -> Dict[str, Any]:
        reg = get_skill_registry()
        ctx = (req.context_text or "").strip()
        fallback_skill = ""
        if req.session_id:
            bb = get_blackboard()
            if not ctx:
                ctx = str(bb.get(req.session_id, "last_substantial_content") or "").strip()
            fallback_skill = str(bb.get(req.session_id, "last_active_skill_name") or "").strip()
        if reg.is_skill_improvement_intent(req.prompt):
            sdef, summary_card = reg.improve_and_save_skill(
                user_request=req.prompt,
                fallback_skill_name=fallback_skill,
                session_context=ctx,
                preferred_tone=req.preferred_tone,
                use_llm=True,
            )
        else:
            sdef, summary_card = reg.synthesize_and_save_skill(
                user_request=req.prompt,
                session_context=ctx,
                preferred_tone=req.preferred_tone,
                use_llm=True,
            )
        return {
            "ok": True,
            "skill": sdef.to_dict(),
            "summary_markdown": summary_card,
            "skills": [s.to_dict() for s in reg.list_skills()],
        }

    @app.post("/api/harness/skills/{skill_name}/toggle")
    async def toggle_skill_endpoint(skill_name: str, req: Optional[SkillToggleRequest] = None) -> Dict[str, Any]:
        reg = get_skill_registry()
        sk = reg.toggle_skill(skill_name, enabled=req.enabled if req else None)
        if sk is None:
            raise HTTPException(status_code=404, detail=f"Skill '{skill_name}' not found in Skill Repository.")
        return {
            "ok": True,
            "skill": sk.to_dict(),
            "skills": [s.to_dict() for s in reg.list_skills()],
        }

    @app.delete("/api/harness/skills/{skill_name}")
    async def delete_skill_endpoint(skill_name: str) -> Dict[str, Any]:
        reg = get_skill_registry()
        deleted = reg.delete_skill(skill_name)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Skill '{skill_name}' not found.")
        return {
            "ok": True,
            "deleted": skill_name,
            "skills": [s.to_dict() for s in reg.list_skills()],
        }

    # --- Universal Multi-Format Document Compiler & File Download Endpoints ---

    @app.post("/api/harness/export")
    async def export_document_endpoint(req: ExportDocumentRequest) -> Dict[str, Any]:
        body = (req.content or "").strip()
        fallback_doc = ""
        if req.session_id:
            bb = get_blackboard()
            fallback_doc = str(bb.get(req.session_id, "last_attached_doc_text") or "").strip()
            if not fallback_doc:
                prev_entries = bb.get(req.session_id, "last_attached_entries") or []
                for ent in prev_entries:
                    tpath = getattr(ent, "stored_text_path", None)
                    if tpath and os.path.isfile(tpath):
                        try:
                            with open(tpath, "r", encoding="utf-8", errors="ignore") as f:
                                att_txt = f.read(12000).strip()
                            if att_txt:
                                fallback_doc = att_txt
                                break
                        except Exception:
                            pass
        if not body and fallback_doc:
            body = fallback_doc
        if not body:
            raise HTTPException(status_code=400, detail="No document content provided to export.")
        ef = export_content_to_file(
            content=body,
            fmt=req.format,
            filename=req.filename,
            title=req.title,
            tone=req.tone,
            fallback_document_text=fallback_doc,
        )
        return {"ok": True, **ef.to_dict()}

    @app.get("/api/harness/download/{file_id}/{filename}")
    async def download_exported_file(file_id: str, filename: str) -> FileResponse:
        resolved = resolve_download_path(file_id, filename)
        if resolved is None:
            raise HTTPException(status_code=404, detail=f"Download file '{filename}' not found or expired.")
        abs_path, safe_name, mime = resolved
        return FileResponse(
            path=abs_path,
            filename=safe_name,
            media_type=mime,
            headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
        )

    # --- Mid-Flight Run Control (<40ms Cancel, HITL Approval, Clarification, Steer) ---

    @app.post("/api/runs/force-quit")
    async def force_quit_all_runs(req: Optional[CancelRunRequest] = None) -> Dict[str, Any]:
        reason = req.reason if req else "Force quit by user"
        reg = get_cancellation_registry()
        active_ids = reg.active_runs()
        count = reg.cancel_all(reason=reason)
        bus = get_event_bus()
        for rid in active_ids:
            get_approval_broker().resolve(rid, approved=False)
            get_clarification_broker().resolve(rid, answer="")
            bus.emit(EventType.RUN_CANCELLED, rid, "default_session", reason=reason, total_ms=0)
        return {"ok": True, "cancelled_count": count, "active_runs_cancelled": active_ids, "reason": reason}

    @app.get("/api/runs/{run_id}/status")
    async def get_run_status(run_id: str) -> Dict[str, Any]:
        cached = _RUN_STATE_CACHE.get(run_id)
        if cached:
            return cached
        return {"status": "unknown", "run_id": run_id}

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str, req: Optional[CancelRunRequest] = None) -> Dict[str, Any]:
        reason = req.reason if req else "Cancelled by user"
        found = get_cancellation_registry().cancel(run_id, reason=reason)
        # Wake any waiting approval or clarification ticket and unblock SSE stream immediately
        get_approval_broker().resolve(run_id, approved=False)
        get_clarification_broker().resolve(run_id, answer="")
        get_event_bus().emit(EventType.RUN_CANCELLED, run_id, "default_session", reason=reason, total_ms=0)
        return {"ok": True, "run_id": run_id, "cancelled": found, "reason": reason}

    @app.post("/api/runs/{run_id}/approve")
    async def approve_run(run_id: str, req: ApproveRunRequest) -> Dict[str, Any]:
        target_key = req.ticket_id or run_id
        resolved = get_approval_broker().resolve(
            target_key,
            approved=req.approved,
            remember_for_session=req.remember_for_session,
        )
        return {"ok": resolved, "run_id": run_id, "approved": req.approved}

    @app.post("/api/runs/{run_id}/clarify")
    async def clarify_run(run_id: str, req: ClarifyRunRequest) -> Dict[str, Any]:
        target_key = req.ticket_id or run_id
        resolved = get_clarification_broker().resolve(target_key, answer=req.answer)
        return {"ok": resolved, "run_id": run_id, "answer": req.answer}

    @app.post("/api/runs/{run_id}/steer")
    async def steer_run(run_id: str, req: SteerRunRequest) -> Dict[str, Any]:
        get_steer_queue().push(run_id, req.hint)
        return {"ok": True, "run_id": run_id, "queued_hint": req.hint}

    # --- CPU Status HUD, Profile/Backend Switcher, Doctor, Traces & Artifacts ---

    @app.get("/api/harness/status")
    async def harness_status() -> Dict[str, Any]:
        rt = get_runtime()
        cfg = get_config()
        topo = rt.topology
        arena = dict(rt.arena.status())
        if isinstance(arena.get("loaded_models"), list):
            arena["loaded_models"] = [
                {**m, "model_id": public_model_label(m.get("model_id"))} if isinstance(m, dict) else public_model_label(str(m))
                for m in arena["loaded_models"]
            ]
        primary_spec = cfg.resolve_model_spec("primary")
        return {
            "healthy": True,
            "pure_cpu": cfg.pure_cpu,
            "offline_only": cfg.offline_only,
            "profile": cfg.profile.value,
            "preferred_backend": cfg.preferred_backend,
            "approval_policy": cfg.approval_policy.value,
            "primary_model": {
                "model_id": public_model_label(primary_spec.model_id),
                "backend": primary_spec.backend,
                "quantization": primary_spec.quantization,
                "est_ram_mb": primary_spec.est_ram_mb,
            },
            "cpu": topo.to_dict(),
            "arena": arena,
            "active_runs": get_cancellation_registry().active_runs(),
            "pending_approvals": get_approval_broker().list_pending(),
            "pending_clarifications": get_clarification_broker().list_pending(),
        }

    @app.post("/api/harness/profile")
    async def switch_harness_profile(req: SwitchProfileRequest) -> Dict[str, Any]:
        rt = get_runtime()
        cfg = get_config()
        res: Dict[str, Any] = {}
        if req.profile or req.preferred_backend:
            res = rt.switch_profile(
                req.profile or cfg.profile.value,
                preferred_backend=req.preferred_backend,
            )
        if req.approval_policy:
            try:
                cfg.approval_policy = ApprovalPolicy(req.approval_policy.lower())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        status_now = await harness_status()
        return {"ok": True, "switch": res, "status": status_now}

    @app.get("/api/harness/doctor")
    async def harness_doctor() -> Dict[str, Any]:
        return run_doctor()

    @app.get("/api/harness/traces")
    async def list_traces(limit: int = 20) -> Dict[str, Any]:
        return {"traces": get_trace_store().list_recent(limit=limit)}

    @app.get("/api/harness/traces/{run_id}")
    async def get_trace_detail(run_id: str) -> Dict[str, Any]:
        tr = get_trace_store().get_trace(run_id)
        if tr is None:
            raise HTTPException(status_code=404, detail=f"Trace not found for run_id={run_id}")
        data = tr.to_dict()
        data["ascii_waterfall"] = tr.format_ascii_waterfall()
        return data

    @app.get("/api/harness/artifacts")
    async def list_artifacts() -> Dict[str, Any]:
        entries = get_artifact_store().list_artifacts()
        return {
            "artifacts": [
                {
                    "artifact_id": e.artifact_id,
                    "uri": e.uri,
                    "name": e.name,
                    "kind": e.kind,
                    "byte_size": e.byte_size,
                    "descriptor": e.descriptor,
                    "metadata": e.metadata,
                }
                for e in entries
            ]
        }

    @app.get("/api/harness/artifacts/{artifact_id}")
    async def get_artifact_preview(artifact_id: str, start_line: int = 1, max_lines: int = 80) -> Dict[str, Any]:
        store = get_artifact_store()
        entry = store.get(artifact_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Artifact not found: {artifact_id}")
        preview = store.read_slice(artifact_id, start_line=start_line, max_lines=max_lines)
        return {
            "artifact_id": entry.artifact_id,
            "uri": entry.uri,
            "name": entry.name,
            "kind": entry.kind,
            "byte_size": entry.byte_size,
            "descriptor": entry.descriptor,
            "metadata": entry.metadata,
            "preview": preview,
        }

    # --- Conversation Tree Branching (/fork), /rewind, /undo, /compact, /memory, /export ---

    @app.post("/api/harness/session/fork")
    async def fork_session_branch(req: SessionBranchRequest) -> Dict[str, Any]:
        bname = req.branch_name.strip() or f"fork-{uuid.uuid4().hex[:4]}"
        return get_checkpoint_store().fork_branch(req.session_id, bname)

    @app.get("/api/harness/session/{session_id}/branches")
    async def list_session_branches(session_id: str) -> Dict[str, Any]:
        return {"session_id": session_id, "branches": get_checkpoint_store().list_branches(session_id)}

    @app.post("/api/harness/session/rewind")
    async def rewind_session(req: SessionRewindRequest) -> Dict[str, Any]:
        return get_checkpoint_store().rewind_turns(
            req.session_id,
            turns_to_pop=max(1, req.turns),
            vfs=get_shadow_vfs(),
        )

    @app.post("/api/harness/session/undo")
    async def undo_session_mutations(req: SessionActionRequest) -> Dict[str, Any]:
        restored = get_shadow_vfs().undo_run(req.session_id)
        return {"ok": True, "session_id": req.session_id, "restored_files": restored}

    @app.post("/api/harness/session/compact")
    async def compact_session(req: SessionActionRequest) -> Dict[str, Any]:
        return compact_session_history(req.session_id)

    @app.get("/api/harness/session/{session_id}/export")
    async def export_session_endpoint(session_id: str, fmt: str = "markdown") -> Any:
        content = get_session_memory().export_session(session_id, fmt=fmt)
        if fmt.lower() == "json":
            return JSONResponse(content=json.loads(content))
        return PlainTextResponse(content=content, media_type="text/markdown; charset=utf-8")

    @app.post("/api/harness/session/end")
    async def end_session_workspace_endpoint(request: Request) -> Dict[str, Any]:
        """Ends a session and cleans up its ephemeral workspace & ZIPs (supports `navigator.sendBeacon`)."""
        from ..kernel.session_workspace import get_session_workspace_manager
        from ..memory import get_blackboard

        body: Dict[str, Any] = {}
        try:
            raw_bytes = await request.body()
            if raw_bytes:
                body = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
        except Exception:
            body = {}

        swm = get_session_workspace_manager()
        clear_all = bool(body.get("clear_all", False))
        session_id = str(body.get("session_id") or "").strip()
        try:
            grace_seconds = float(body.get("grace_seconds", 0.0) or 0.0)
        except (TypeError, ValueError):
            grace_seconds = 0.0

        if clear_all:
            res = swm.cleanup_all()
            return {"ok": True, **res}
        if not session_id:
            return {"ok": True, "status": "ignored", "session_id": ""}

        if grace_seconds > 0:
            res = swm.mark_session_ending(session_id, grace_seconds=grace_seconds)
            return {"ok": True, **res}

        res = swm.cleanup_session(session_id)
        try:
            get_checkpoint_store().clear_session(session_id)
            get_blackboard().clear_session(session_id)
        except Exception:
            pass
        return {"ok": True, **res}

    @app.post("/api/harness/session/touch")
    async def touch_session_workspace_endpoint(request: Request) -> Dict[str, Any]:
        """Refreshes a session's TTL and cancels any pending unload grace-period cleanup (refresh-safe)."""
        from ..kernel.session_workspace import get_session_workspace_manager

        body: Dict[str, Any] = {}
        try:
            raw_bytes = await request.body()
            if raw_bytes:
                body = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
        except Exception:
            body = {}
        session_id = str(body.get("session_id") or "").strip()
        if session_id:
            get_session_workspace_manager().touch(session_id)
        return {"ok": True, "session_id": session_id}

    @app.get("/api/harness/session/workspaces")
    async def list_session_workspaces_endpoint() -> Dict[str, Any]:
        """Returns live telemetry for ephemeral per-session workspaces (count, disk usage, quotas)."""
        from ..kernel.session_workspace import get_session_workspace_manager

        return {"ok": True, **get_session_workspace_manager().stats()}

    @app.get("/api/harness/memory")
    async def list_memory_facts() -> Dict[str, Any]:
        cfg = get_config()
        return {"facts": get_procedural_memory().list_facts(workspace=cfg.workspace_dir)}

    @app.post("/api/harness/memory")
    async def add_memory_fact(req: MemoryFactRequest) -> Dict[str, Any]:
        cfg = get_config()
        get_procedural_memory().remember_fact(req.fact, workspace=cfg.workspace_dir)
        return {"ok": True, "facts": get_procedural_memory().list_facts(workspace=cfg.workspace_dir)}

    # -----------------------------------------------------------------------
    # Opt-In Personalization & Daily Concierge Studio Endpoints (Consent-Gated)
    # -----------------------------------------------------------------------

    @app.get("/api/harness/personalize")
    async def get_personalization_status(request: Request) -> Dict[str, Any]:
        from ..personalization import get_concierge_engine

        return get_concierge_engine().get_status_bundle()

    @app.post("/api/harness/personalize/consent")
    async def update_personalization_consent(request: Request) -> Dict[str, Any]:
        from ..personalization import get_concierge_engine

        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        grant = bool(body.get("consent_given", True))
        eng = get_concierge_engine()
        if grant:
            return eng.grant_consent_and_link()
        return eng.revoke_consent()

    @app.post("/api/harness/personalize")
    async def save_personalization_settings(request: Request) -> Dict[str, Any]:
        from ..personalization import get_concierge_engine

        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        prof_updates = body.get("profile") if isinstance(body.get("profile"), dict) else body
        cred_updates = body.get("credentials") if isinstance(body.get("credentials"), dict) else None
        return get_concierge_engine().save_profile(prof_updates, cred_updates)

    @app.get("/api/harness/personalize/dashboard")
    async def get_personal_dashboard(request: Request, refresh: bool = False) -> Dict[str, Any]:
        from ..personalization import get_concierge_engine

        eng = get_concierge_engine()
        if not eng.has_consent():
            return {"ok": False, "consent_required": True, "dashboard": None}
        if not refresh:
            cached = eng.get_cached_dashboard()
            if cached:
                return {"ok": True, "dashboard": cached}
        loop = asyncio.get_running_loop()
        dash = await loop.run_in_executor(None, eng.build_daily_dashboard)
        return {"ok": True, "dashboard": dash}

    @app.post("/api/harness/personalize/dashboard/run")
    async def run_personal_dashboard_now(request: Request) -> Dict[str, Any]:
        from ..personalization import get_concierge_engine

        eng = get_concierge_engine()
        if not eng.has_consent():
            eng.grant_consent_and_link()
        loop = asyncio.get_running_loop()
        dash = await loop.run_in_executor(None, eng.build_daily_dashboard)
        return {"ok": True, "dashboard": dash}

    @app.post("/api/harness/personalize/jobs/apply")
    async def apply_personal_job(request: Request) -> Dict[str, Any]:
        from ..personalization import get_concierge_engine

        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        job_id = str(body.get("job_id") or "").strip()
        if not job_id:
            raise HTTPException(status_code=400, detail="Missing job_id")
        return get_concierge_engine().apply_to_job(
            job_id=job_id,
            job_title=str(body.get("title") or ""),
            portal=str(body.get("portal") or "Naukri.com"),
            job_url=str(body.get("url") or ""),
        )

    @app.post("/api/harness/personalize/emails/update")
    async def update_personal_email_reminder(request: Request) -> Dict[str, Any]:
        from ..personalization import get_concierge_engine

        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        return get_concierge_engine().add_or_update_email_reminder(body)

    @app.get("/api/harness/personalize/chrome-profiles")
    async def get_chrome_profiles_discovery(request: Request) -> Dict[str, Any]:
        from ..personalization import get_concierge_engine

        eng = get_concierge_engine()
        if not eng.has_consent():
            return {"ok": False, "consent_required": True, "profiles": [], "unique_emails": [], "google_sso_accounts": [], "saved_site_accounts": []}
        return eng.discover_chrome_profiles()

    @app.post("/api/harness/personalize/chrome-profiles/sync")
    async def sync_chrome_profiles_endpoint(request: Request) -> Dict[str, Any]:
        from ..personalization import get_concierge_engine

        return get_concierge_engine().grant_consent_and_link()

    @app.post("/api/harness/personalize/chrome-profiles/launch")
    async def launch_chrome_profile_endpoint(request: Request) -> Dict[str, Any]:
        from ..personalization import get_concierge_engine

        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        return get_concierge_engine().launch_chrome_profile_url(
            profile_dir=str(body.get("profile_dir") or "Default"),
            url=str(body.get("url") or "https://mail.google.com"),
        )

    # -----------------------------------------------------------------------
    # OpenAI `/v1` Compatible Local CPU Endpoints
    # -----------------------------------------------------------------------

    @app.get("/v1/models")
    async def openai_list_models() -> Dict[str, Any]:
        cfg = get_config()
        now_ts = int(time.time())
        models_out: List[Dict[str, Any]] = [
            {
                "id": "slm-auto",
                "object": "model",
                "created": now_ts,
                "owned_by": "slmagents-cpu-harness",
                "metadata": {"role": "cascade_router_26_specialists", "profile": cfg.profile.value},
            }
        ]
        for spec in MODEL_CATALOG.values():
            if os.path.exists(spec.abs_path(cfg.models_dir)):
                models_out.append(
                    {
                        "id": spec.model_id,
                        "object": "model",
                        "created": now_ts,
                        "owned_by": "slmagents-cpu-harness",
                        "metadata": {
                            "role": spec.role,
                            "backend": spec.backend,
                            "quantization": spec.quantization,
                            "est_ram_mb": spec.est_ram_mb,
                        },
                    }
                )
        for agent_id in sorted(AGENT_PROTOTYPES.keys()):
            models_out.append(
                {
                    "id": agent_id,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "slmagents-cpu-specialist",
                }
            )
        return {"object": "list", "data": models_out}

    @app.post("/v1/embeddings")
    async def openai_embeddings(req: OpenAIEmbeddingsRequest) -> Dict[str, Any]:
        rt = get_runtime()
        texts = [req.input] if isinstance(req.input, str) else list(req.input)
        if req.model in ("mxbai-embed-large-onnx", "minilm-embed-onnx") and req.model in MODEL_CATALOG:
            spec = MODEL_CATALOG[req.model]
            try:
                emb_engine = rt.arena.acquire(spec, rt._load_spec_instance)
                vecs = emb_engine.embed_batch(texts)
                used_model = spec.model_id
            except Exception:
                emb_engine = rt.get_embedder()
                vecs = emb_engine.embed_batch(texts)
                used_model = emb_engine.spec.model_id
        else:
            emb_engine = rt.get_embedder()
            vecs = emb_engine.embed_batch(texts)
            used_model = emb_engine.spec.model_id
        prompt_toks = sum(max(1, len(t) // 4) for t in texts)
        return {
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "index": idx,
                    "embedding": vec.tolist(),
                }
                for idx, vec in enumerate(vecs)
            ],
            "model": used_model,
            "usage": {"prompt_tokens": prompt_toks, "total_tokens": prompt_toks},
        }

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(req: OpenAIChatCompletionRequest, raw_request: Request) -> Any:
        rt = get_runtime()
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created_ts = int(time.time())

        stop_list: Optional[List[str]] = None
        if isinstance(req.stop, str):
            stop_list = [req.stop]
        elif isinstance(req.stop, list):
            stop_list = [str(s) for s in req.stop]

        # Build constrained GrammarSpec if response_format requests JSON
        grammar: Optional[GrammarSpec] = None
        schema_dict: Optional[Dict[str, Any]] = None
        if req.response_format:
            rf_type = req.response_format.get("type")
            if rf_type == "json_schema":
                js_wrap = req.response_format.get("json_schema") or {}
                schema_dict = js_wrap.get("schema") or {"type": "object"}
                grammar = GrammarSpec.from_schema(schema_dict)
            elif rf_type == "json_object":
                schema_dict = {"type": "object"}
                grammar = GrammarSpec.json_object()

        # Case A: Direct catalog model ID requested (e.g. `qwen3-4b-gguf` or `qwen2.5-coder-3b-onnx`)
        is_direct_model = req.model in MODEL_CATALOG
        pinned_agent = _normalize_agent_pin(req.model) if not is_direct_model else None

        # Extract flat user query when routing through the 10-plane agent kernel
        last_user_msg = ""
        for m in reversed(req.messages):
            if m.get("role") == "user":
                c = m.get("content", "")
                last_user_msg = c if isinstance(c, str) else json.dumps(c)
                break

        if not req.stream:
            if is_direct_model or len(req.messages) > 2:
                res = rt.generate(
                    model_id=req.model if is_direct_model else None,
                    role="primary",
                    messages=req.messages,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    stop=stop_list,
                    grammar=grammar,
                )
                content_out = res.text
                if schema_dict is not None:
                    parsed, _err = extract_and_repair_json(content_out, schema=schema_dict)
                    if parsed is not None:
                        content_out = json.dumps(parsed, ensure_ascii=False)
                return {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": res.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content_out},
                            "finish_reason": res.finish_reason or "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                    },
                }

            # Route through full 10-plane TurnStateMachine
            outcome = get_kernel().run_turn(
                user_query=last_user_msg,
                session_id=req.user or f"oai_{uuid.uuid4().hex[:8]}",
                run_id=completion_id,
                pinned_agent=pinned_agent,
                json_schema=schema_dict,
                max_tokens=req.max_tokens,
            )
            content_out = (
                json.dumps(outcome.structured_output, ensure_ascii=False)
                if (schema_dict is not None and outcome.structured_output is not None)
                else outcome.final_text
            )
            p_toks = max(1, len(last_user_msg) // 4)
            c_toks = max(1, len(content_out) // 4)
            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created_ts,
                "model": outcome.model_id or req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content_out},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                },
            }

        # Streaming OpenAI `chat.completion.chunk` SSE
        ctok = get_cancellation_registry().create(completion_id)
        chunk_q: "asyncio.Queue[Optional[Dict[str, Any]]]" = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _stream_worker() -> None:
            try:
                for ch in rt.stream(
                    model_id=req.model if is_direct_model else None,
                    role="primary",
                    messages=req.messages,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    stop=stop_list,
                    grammar=grammar,
                    cancel_token=ctok,
                ):
                    if ch.kind == "token" and ch.text:
                        loop.call_soon_threadsafe(
                            chunk_q.put_nowait,
                            {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": ch.model_id or req.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": ch.text},
                                        "finish_reason": None,
                                    }
                                ],
                            },
                        )
                    elif ch.kind == "done":
                        loop.call_soon_threadsafe(
                            chunk_q.put_nowait,
                            {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": ch.model_id or req.model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": ch.finish_reason or "stop",
                                    }
                                ],
                            },
                        )
            except RunCancelledError:
                pass
            finally:
                get_cancellation_registry().finish(completion_id)
                loop.call_soon_threadsafe(chunk_q.put_nowait, None)

        threading.Thread(target=_stream_worker, daemon=True).start()

        async def _oai_sse() -> AsyncIterator[str]:
            # Initial role announcement chunk
            first_frame = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": req.model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first_frame)}\n\n"
            try:
                while True:
                    if await raw_request.is_disconnected():
                        ctok.cancel("OpenAI client disconnected")
                        break
                    item = await chunk_q.get()
                    if item is None:
                        break
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                ctok.cancel("Stream closed")

        return StreamingResponse(_oai_sse(), media_type="text/event-stream")

    # --- On-Demand Project Workspace Path & Permission API ---

    @app.get("/api/projects/builder/state")
    async def get_project_builder_state(session_id: str = "") -> Dict[str, Any]:
        from ..governance.policy import (
            get_default_external_projects_root,
            get_folder_permission_manager,
            is_inside_slm_engine_folder,
        )
        from ..kernel.session_workspace import get_session_workspace_manager
        from ..tools.project_builder import LocalProjectBuilder

        from ..tools.app_runner import get_app_runner

        runner = get_app_runner()
        perm_mgr = get_folder_permission_manager()
        swm = get_session_workspace_manager()
        active_folder = perm_mgr.get_active_folder() or ""
        active_perm = perm_mgr.check_permission(active_folder, operation="all") if active_folder else {"permitted": False}
        latest_project = None

        # 1. Prefer the caller's own ephemeral session workspace when active
        sess_dir = swm.get_session_latest_project_dir(session_id) if session_id else None
        if sess_dir and os.path.isdir(sess_dir) and not is_inside_slm_engine_folder(sess_dir):
            sess_slug = _slugify_folder_name(sess_dir)
            sess_name = os.path.basename(os.path.normpath(sess_dir)).replace("_", " ").title() or "Session App"
            html_rel, _ = _find_project_html_entry(sess_dir)
            latest_project = {
                "project_name": sess_name,
                "project_slug": sess_slug,
                "project_dir": sess_dir,
                "live_url": f"/projects/{sess_slug}/{html_rel or 'index.html'}",
                "has_html": bool(html_rel),
                "ephemeral_session": True,
                "runtime_status": runner.get_status(sess_dir),
            }
        elif active_folder:
            builder = LocalProjectBuilder(workspace_dir=os.path.abspath(get_config().workspace_dir))
            proj_dir, proj_slug, proj_name = builder._find_latest_existing_project(perm_mgr)
            if proj_dir and proj_slug and not is_inside_slm_engine_folder(proj_dir):
                perm_mgr.register_project_location(proj_slug, proj_dir, proj_name)
                html_rel, _ = _find_project_html_entry(proj_dir)
                latest_project = {
                    "project_name": proj_name,
                    "project_slug": proj_slug,
                    "project_dir": proj_dir,
                    "live_url": f"/projects/{proj_slug}/{html_rel or 'index.html'}",
                    "has_html": bool(html_rel),
                    "ephemeral_session": False,
                    "runtime_status": runner.get_status(proj_dir),
                }
        active_live_url = latest_project["live_url"] if latest_project else ""
        active_runtime_status = latest_project.get("runtime_status") if latest_project else None
        if active_folder and os.path.isdir(active_folder) and not is_inside_slm_engine_folder(active_folder):
            act_slug = _slugify_folder_name(active_folder)
            act_name = os.path.basename(os.path.normpath(active_folder)).replace("_", " ").title() or "Workspace"
            perm_mgr.register_project_location(act_slug, active_folder, act_name)
            act_html_rel, _ = _find_project_html_entry(active_folder)
            act_url = f"/projects/{act_slug}/{act_html_rel or 'index.html'}"
            act_rt = runner.get_status(active_folder)
            if not active_live_url:
                active_live_url = act_url
            if not active_runtime_status:
                active_runtime_status = act_rt
            if latest_project is None:
                latest_project = {
                    "project_name": act_name,
                    "project_slug": act_slug,
                    "project_dir": active_folder,
                    "live_url": act_url,
                    "has_html": bool(act_html_rel),
                    "runtime_status": act_rt,
                }
        return {
            "status": "ok",
            "active_folder": active_folder,
            "active_live_url": active_live_url,
            "runtime_status": active_runtime_status,
            "default_external_folder": get_default_external_projects_root(),
            "active_permission": active_perm,
            "granted_folders": perm_mgr.list_granted_folders(),
            "latest_project": latest_project,
        }

    @app.post("/api/projects/builder/pick-folder")
    async def pick_native_project_folder(request: Request) -> Dict[str, Any]:
        import subprocess
        import sys
        from ..governance.policy import (
            get_default_external_projects_root,
            get_folder_permission_manager,
            is_inside_slm_engine_folder,
        )

        perm_mgr = get_folder_permission_manager()
        chosen_path = ""
        if sys.platform == "darwin":
            try:
                def _run_osascript() -> subprocess.CompletedProcess:
                    return subprocess.run(
                        [
                            "osascript",
                            "-e",
                            "activate",
                            "-e",
                            'POSIX path of (choose folder with prompt "Select External Workspace Folder Path (Outside SLMAgents):")',
                        ],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )

                proc = await asyncio.to_thread(_run_osascript)
                if proc.returncode == 0 and (proc.stdout or "").strip():
                    chosen_path = (proc.stdout or "").strip().rstrip("/")
            except Exception as exc:
                return {"status": "cancelled", "message": f"Folder dialog closed: {exc}"}

        if not chosen_path:
            return {"status": "cancelled", "message": "No folder selected."}

        norm_path = perm_mgr.normalize_folder_path(chosen_path)
        if is_inside_slm_engine_folder(norm_path):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Projects and builds must be created outside the SLMAgents folder. "
                    f"Please select an external folder (such as '{get_default_external_projects_root()}')."
                ),
            )
        perm_info = perm_mgr.check_permission(norm_path, operation="all")
        return {
            "status": "ok",
            "folder_path": norm_path,
            "permission": perm_info,
        }

    @app.post("/api/projects/builder/browse-dirs")
    async def browse_project_builder_dirs(request: Request) -> Dict[str, Any]:
        from ..governance.policy import (
            get_default_external_projects_root,
            get_folder_permission_manager,
            is_inside_slm_engine_folder,
        )

        try:
            body = await request.json()
        except Exception:
            body = {}
        raw_path = str(body.get("path") or "").strip()
        home_dir = os.path.expanduser("~")
        ext_default = get_default_external_projects_root()
        if not raw_path or is_inside_slm_engine_folder(raw_path):
            ext_parent = os.path.dirname(ext_default)
            desktop = os.path.join(home_dir, "Desktop")
            target_dir = ext_parent if os.path.isdir(ext_parent) else (desktop if os.path.isdir(desktop) else home_dir)
        else:
            expanded = os.path.expanduser(raw_path)
            target_dir = os.path.abspath(expanded)
            while target_dir and not os.path.isdir(target_dir):
                parent = os.path.dirname(target_dir)
                if parent == target_dir:
                    target_dir = home_dir
                    break
                target_dir = parent
            if is_inside_slm_engine_folder(target_dir):
                target_dir = os.path.dirname(ext_default) if os.path.isdir(os.path.dirname(ext_default)) else home_dir

        parent_dir = os.path.dirname(target_dir)
        subdirs: List[Dict[str, str]] = []
        try:
            for entry in sorted(os.scandir(target_dir), key=lambda e: e.name.lower()):
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False) and not is_inside_slm_engine_folder(entry.path):
                        subdirs.append({"name": entry.name, "path": entry.path})
                except OSError:
                    continue
        except OSError:
            pass

        quick_roots: List[Dict[str, str]] = []
        if os.path.isdir(ext_default) or os.path.isdir(os.path.dirname(ext_default)):
            quick_roots.append({"label": "SLMAgents_Projects", "path": ext_default})
        for label, rel in [("Desktop", "Desktop"), ("Documents", "Documents"), ("Downloads", "Downloads"), ("Home (~)", "")]:
            qp = os.path.join(home_dir, rel).rstrip("/") if rel else home_dir
            if os.path.isdir(qp) and not is_inside_slm_engine_folder(qp):
                quick_roots.append({"label": label, "path": qp})

        perm_mgr = get_folder_permission_manager()
        perm_info = perm_mgr.check_permission(target_dir, operation="all")
        return {
            "status": "ok",
            "current_path": target_dir,
            "parent_path": parent_dir if parent_dir != target_dir else "",
            "directories": subdirs[:120],
            "quick_roots": quick_roots,
            "permission": perm_info,
        }

    @app.post("/api/projects/builder/mkdir")
    async def create_project_builder_dir(request: Request) -> Dict[str, Any]:
        from ..governance.policy import get_default_external_projects_root, is_inside_slm_engine_folder

        try:
            body = await request.json()
        except Exception:
            body = {}
        parent_path = os.path.abspath(os.path.expanduser(str(body.get("parent_path") or "~").strip()))
        folder_name = str(body.get("folder_name") or "").strip().strip("/\\")
        if not folder_name:
            raise HTTPException(status_code=400, detail="folder_name is required")
        new_dir = os.path.abspath(os.path.join(parent_path, folder_name))
        if is_inside_slm_engine_folder(parent_path) or is_inside_slm_engine_folder(new_dir):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Projects and builds must be created outside the SLMAgents folder. "
                    f"Please create the folder under '{get_default_external_projects_root()}' or another external path."
                ),
            )
        os.makedirs(new_dir, exist_ok=True)
        return {"status": "ok", "folder_path": new_dir}

    @app.post("/api/projects/builder/check-permission")
    async def check_project_folder_permission(request: Request) -> Dict[str, Any]:
        from ..governance.policy import get_folder_permission_manager

        try:
            body = await request.json()
        except Exception:
            body = {}
        folder_path = str(body.get("folder_path") or "")
        operation = str(body.get("operation") or "all")
        perm_mgr = get_folder_permission_manager()
        info = perm_mgr.check_permission(folder_path, operation=operation)
        return {"status": "ok", **info}

    @app.post("/api/projects/builder/grant-permission")
    async def grant_project_folder_permission(request: Request) -> Dict[str, Any]:
        from ..governance.policy import (
            SecurityViolationError,
            get_default_external_projects_root,
            get_folder_permission_manager,
            is_inside_slm_engine_folder,
        )

        try:
            body = await request.json()
        except Exception:
            body = {}
        folder_path = str(body.get("folder_path") or "").strip()
        if not folder_path:
            raise HTTPException(status_code=400, detail="folder_path is required")
        if is_inside_slm_engine_folder(folder_path):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Projects and builds must be created outside the SLMAgents folder. "
                    f"Please choose an external directory such as '{get_default_external_projects_root()}'."
                ),
            )
        permissions = body.get("permissions")
        if not isinstance(permissions, dict):
            permissions = {
                "create": True,
                "edit": True,
                "delete": True,
                "run": True,
                "execute": True,
                "full_access": True,
            }
        perm_mgr = get_folder_permission_manager()
        try:
            granted = perm_mgr.grant_permission(
                folder_path=folder_path,
                permissions=permissions,
                project_name=str(body.get("project_name") or ""),
                project_slug=str(body.get("project_slug") or ""),
                set_active=bool(body.get("set_active", True)),
                create_if_missing=True,
            )
        except SecurityViolationError as sec_err:
            raise HTTPException(status_code=400, detail=str(sec_err)) from sec_err
        return {
            "status": "ok",
            "permission": granted,
            "active_folder": perm_mgr.get_active_folder(),
        }

    @app.post("/api/projects/builder/revoke-permission")
    async def revoke_project_folder_permission(request: Request) -> Dict[str, Any]:
        from ..governance.policy import get_folder_permission_manager

        try:
            body = await request.json()
        except Exception:
            body = {}
        folder_path = str(body.get("folder_path") or "").strip()
        perm_mgr = get_folder_permission_manager()
        if folder_path:
            res = perm_mgr.revoke_permission(folder_path)
        else:
            af = perm_mgr.get_active_folder()
            res = perm_mgr.revoke_permission(af) if af else {"revoked": False, "active_folder": None}
            perm_mgr.set_active_folder(None)
        return {"status": "ok", **res}

    @app.post("/api/projects/builder/create-project")
    async def create_project_in_chosen_folder(request: Request) -> Dict[str, Any]:
        from ..governance.policy import (
            SecurityViolationError,
            get_default_external_projects_root,
            get_folder_permission_manager,
            is_inside_slm_engine_folder,
        )
        from ..tools.project_builder import LocalProjectBuilder

        try:
            body = await request.json()
        except Exception:
            body = {}

        project_goal = str(body.get("project_goal") or body.get("query") or "").strip()
        project_name = str(body.get("project_name") or "").strip()
        folder_path = str(body.get("folder_path") or "").strip()
        grant_permission = bool(body.get("grant_permission", False))
        permissions = body.get("permissions") if isinstance(body.get("permissions"), dict) else None
        session_id = str(body.get("session_id") or "builder_studio")

        perm_mgr = get_folder_permission_manager()
        ws_dir = os.path.abspath(get_config().workspace_dir)
        target_root = perm_mgr.normalize_folder_path(folder_path) if folder_path else (
            perm_mgr.get_active_folder() or get_default_external_projects_root()
        )
        if is_inside_slm_engine_folder(target_root):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Projects and builds must be created outside the SLMAgents folder. "
                    f"Please select an external folder (such as '{get_default_external_projects_root()}')."
                ),
            )

        perm_check = perm_mgr.check_permission(target_root, operation="all")
        if not perm_check.get("permitted") and not grant_permission:
            return {
                "status": "permission_required",
                "requires_consent": True,
                "folder_path": target_root,
                "permission": perm_check,
                "message": (
                    f"Allow SLMAgents full permission under '{target_root}' "
                    "to create, edit, delete, run, and execute files?"
                ),
            }

        try:
            if grant_permission:
                perm_mgr.grant_permission(
                    folder_path=target_root,
                    permissions=permissions,
                    project_name=project_name,
                    set_active=True,
                    create_if_missing=True,
                )

            builder = LocalProjectBuilder(workspace_dir=ws_dir)
            outcome = builder.build_project(
                user_query=project_goal or project_name or "custom project",
                session_id=session_id,
                target_folder=target_root,
                custom_project_name=project_name,
                grant_permission=True,
                permissions=permissions,
            )
        except SecurityViolationError as sec_err:
            raise HTTPException(status_code=400, detail=str(sec_err)) from sec_err
        return {
            "status": "ok",
            "project_name": outcome.project_name,
            "project_slug": outcome.project_slug,
            "project_dir": outcome.project_dir,
            "live_url": outcome.live_url,
            "zip_download_url": outcome.zip_download_url,
            "test_passed": outcome.test_passed,
            "tests_run": outcome.tests_run,
            "markdown_response": outcome.markdown_response,
            "permission": perm_mgr.check_permission(outcome.project_dir, operation="all"),
        }

    @app.post("/api/projects/builder/fs-op")
    async def execute_project_builder_folder_op(request: Request) -> Dict[str, Any]:
        from ..tools.project_builder import LocalProjectBuilder

        try:
            body = await request.json()
        except Exception:
            body = {}
        folder_path = str(body.get("folder_path") or "").strip()
        operation = str(body.get("operation") or "list").strip()
        rel_path = str(body.get("rel_path") or "").strip()
        content = str(body.get("content") or "")
        command = str(body.get("command") or "").strip()
        if not folder_path:
            raise HTTPException(status_code=400, detail="folder_path is required")
        return LocalProjectBuilder.perform_permitted_folder_operation(
            folder_path=folder_path,
            operation=operation,
            rel_path=rel_path,
            content=content,
            command=command,
        )

    def _resolve_ui_project_target(
        folder_path: str = "",
        project_slug: str = "",
    ) -> tuple[str, str, str, Dict[str, Any]]:
        from ..governance.policy import (
            SecurityViolationError,
            get_folder_permission_manager,
            is_inside_slm_engine_folder,
        )
        from ..tools.agentic_architect import AgenticSoftwareArchitect
        from ..tools.project_builder import LocalProjectBuilder

        perm_mgr = get_folder_permission_manager()
        ws_dir = os.path.abspath(get_config().workspace_dir)
        raw_folder = (folder_path or "").strip()
        raw_slug = re.sub(r"[^A-Za-z0-9_.\-]", "", (project_slug or "").strip())

        if not raw_folder and raw_slug:
            raw_folder = perm_mgr.resolve_project_dir(raw_slug, default_ws_dir=ws_dir)
        if not raw_folder:
            raw_folder, raw_slug_found, _ = LocalProjectBuilder(workspace_dir=ws_dir)._find_latest_existing_project(perm_mgr)
            if not raw_slug and raw_slug_found:
                raw_slug = raw_slug_found
        if not raw_folder:
            active_fallback = perm_mgr.get_active_folder() or ""
            if active_fallback and os.path.isdir(active_fallback) and not is_inside_slm_engine_folder(active_fallback):
                raw_folder = active_fallback
                if not raw_slug:
                    raw_slug = _slugify_folder_name(active_fallback)

        if not raw_folder:
            raise HTTPException(status_code=400, detail="folder_path or project_slug is required")
        norm_dir = perm_mgr.normalize_folder_path(raw_folder)
        if is_inside_slm_engine_folder(norm_dir):
            raise HTTPException(
                status_code=400,
                detail="Projects and builds must reside outside the SLMAgents folder.",
            )
        if not os.path.isdir(norm_dir):
            raise HTTPException(status_code=404, detail=f"Project folder not found: {norm_dir}")

        architect = AgenticSoftwareArchitect(workspace_dir=ws_dir)
        try:
            _, saved_spec, curated_spec, resolved_slug, proj_name = architect._load_project_spec_context(norm_dir, None)
        except SecurityViolationError as sec_err:
            raise HTTPException(status_code=400, detail=str(sec_err)) from sec_err
        final_slug = raw_slug or resolved_slug
        perm_mgr.register_project_location(project_slug=final_slug, project_dir=norm_dir, project_name=proj_name)
        return norm_dir, final_slug, proj_name, {
            "saved_spec": saved_spec,
            "curated_spec": curated_spec,
            "architect": architect,
        }

    @app.get("/api/projects/builder/live-preview")
    async def get_project_builder_live_preview(folder_path: str = "", project_slug: str = "") -> Response:
        """Always serves a live HTML preview for the workspace (real index.html or live workspace console)."""
        norm_dir, final_slug, proj_name, _ = _resolve_ui_project_target(folder_path=folder_path, project_slug=project_slug)
        html_rel, _ = _find_project_html_entry(norm_dir)
        if html_rel:
            return RedirectResponse(
                url=f"/projects/{final_slug}/{html_rel}",
                status_code=307,
                headers=_NO_CACHE_HEADERS,
            )
        snap = _collect_live_workspace_snapshot(norm_dir)
        return HTMLResponse(
            content=_render_live_workspace_fallback_html(norm_dir, final_slug, proj_name, snap=snap),
            headers=_NO_CACHE_HEADERS,
        )

    @app.get("/api/projects/builder/live-preview-status")
    async def get_project_builder_live_preview_status(folder_path: str = "", project_slug: str = "") -> Dict[str, Any]:
        """Reports whether an HTML entry now exists and whether workspace files changed on disk."""
        norm_dir, final_slug, _, _ = _resolve_ui_project_target(folder_path=folder_path, project_slug=project_slug)
        snap = _collect_live_workspace_snapshot(norm_dir)
        html_rel = str(snap.get("html_rel") or "")
        return {
            "status": "ok",
            "project_slug": final_slug,
            "has_html": bool(html_rel),
            "html_url": f"/projects/{final_slug}/{html_rel}" if html_rel else "",
            "signature": snap.get("signature", ""),
            "files_count": len(snap.get("files") or []),
        }

    @app.post("/api/projects/builder/inspect-ui")
    async def inspect_project_builder_ui(request: Request) -> Dict[str, Any]:
        from ..tools.agentic_architect import find_html_entry_rel
        from ..verifiers.ui_canvas_critic import inspect_built_app_ui

        try:
            body = await request.json()
        except Exception:
            body = {}
        folder_path = str(body.get("folder_path") or "")
        project_slug = str(body.get("project_slug") or "")
        use_vlm = bool(body.get("use_vlm", False))
        target_score = int(body.get("target_score") or 85)
        raw_obs = body.get("canvas_observations")
        canvas_obs = [str(x).strip() for x in raw_obs if str(x).strip()] if isinstance(raw_obs, list) else []

        norm_dir, final_slug, proj_name, ctx = _resolve_ui_project_target(folder_path, project_slug)
        architect = ctx["architect"]
        all_files = architect._read_existing_project_files(norm_dir)
        html_entry = find_html_entry_rel(all_files)
        if not html_entry:
            return {
                "status": "ok",
                "project_name": proj_name,
                "project_slug": final_slug,
                "project_dir": norm_dir,
                "ui_report": None,
                "message": "No HTML UI entrypoint found in project.",
            }

        rep = await asyncio.to_thread(
            inspect_built_app_ui,
            project_dir=norm_dir,
            proj_slug=final_slug,
            html_entry=html_entry,
            target_score=target_score,
            use_vlm=use_vlm,
            canvas_observations=canvas_obs,
        )
        rep_dict = rep.to_dict()
        screenshot_url = f"/api/projects/{final_slug}/ui-screenshot" if rep_dict.get("screenshot_path") else ""
        return {
            "status": "ok",
            "project_name": proj_name,
            "project_slug": final_slug,
            "project_dir": norm_dir,
            "ui_score": rep.score,
            "ui_passed": rep.passed,
            "ui_report": rep_dict,
            "screenshot_url": screenshot_url,
        }

    @app.post("/api/projects/builder/improve-ui")
    async def improve_project_builder_ui(request: Request) -> Dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = {}
        folder_path = str(body.get("folder_path") or "")
        project_slug = str(body.get("project_slug") or "")
        instruction = str(body.get("instruction") or "Check UI on Canvas and self-improve layout, contrast, responsiveness, and runtime behavior until good.")
        session_id = str(body.get("session_id") or "default")
        max_iterations = max(1, min(int(body.get("max_iterations") or 3), 5))
        target_score = max(50, min(int(body.get("target_score") or 85), 98))
        use_vlm = bool(body.get("use_vlm", False))
        raw_obs = body.get("canvas_observations")
        canvas_obs = [str(x).strip() for x in raw_obs if str(x).strip()] if isinstance(raw_obs, list) else []

        norm_dir, final_slug, proj_name, ctx = _resolve_ui_project_target(folder_path, project_slug)
        architect = ctx["architect"]
        run_id = f"ui_improve_{uuid.uuid4().hex[:10]}"

        _, arch_res = await asyncio.to_thread(
            architect.improve_ui_until_good,
            project_dir=norm_dir,
            instruction=instruction,
            canvas_observations=canvas_obs,
            max_iterations=max_iterations,
            target_score=target_score,
            use_vlm=use_vlm,
            session_id=session_id,
            run_id=run_id,
        )
        so = dict(arch_res.structured_output or {})
        return {
            "status": "ok",
            "project_name": proj_name,
            "project_slug": final_slug,
            "project_dir": norm_dir,
            "markdown_response": arch_res.markdown_response,
            "structured_output": so,
            "ui_score": so.get("ui_score"),
            "ui_passed": so.get("ui_passed"),
            "ui_report": so.get("ui_report"),
            "changed_files": so.get("changed_files") or [],
            "screenshot_url": so.get("ui_screenshot_url") or "",
        }

    @app.post("/api/projects/builder/run")
    async def run_project_builder_app(request: Request) -> Dict[str, Any]:
        from ..governance.policy import get_folder_permission_manager
        from ..tools.app_runner import get_app_runner

        try:
            body = await request.json()
        except Exception:
            body = {}
        folder_path = str(body.get("folder_path") or "")
        project_slug = str(body.get("project_slug") or "")
        restart = bool(body.get("restart", True))

        norm_dir, final_slug, proj_name, _ = _resolve_ui_project_target(folder_path, project_slug)
        get_folder_permission_manager().register_project_location(final_slug, norm_dir, proj_name)
        rt = await asyncio.to_thread(get_app_runner().start_app, norm_dir, final_slug, restart)
        html_rel, _ = _find_project_html_entry(norm_dir)
        return {
            **rt,
            "project_name": proj_name,
            "live_url": f"/projects/{final_slug}/{html_rel or 'index.html'}",
            "has_html": bool(html_rel),
        }

    @app.post("/api/projects/builder/stop")
    async def stop_project_builder_app(request: Request) -> Dict[str, Any]:
        from ..tools.app_runner import get_app_runner

        try:
            body = await request.json()
        except Exception:
            body = {}
        folder_path = str(body.get("folder_path") or "")
        project_slug = str(body.get("project_slug") or "")

        norm_dir, _, proj_name, _ = _resolve_ui_project_target(folder_path, project_slug)
        rt = await asyncio.to_thread(get_app_runner().stop_app, norm_dir)
        return {**rt, "project_name": proj_name}

    @app.post("/api/projects/builder/undo")
    async def undo_project_builder_edit(request: Request) -> Dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = {}
        folder_path = str(body.get("folder_path") or "")
        project_slug = str(body.get("project_slug") or "")
        session_id = str(body.get("session_id") or "default")

        norm_dir, final_slug, proj_name, ctx = _resolve_ui_project_target(folder_path, project_slug)
        architect = ctx["architect"]
        run_id = f"undo_{uuid.uuid4().hex[:10]}"

        _, arch_res = await asyncio.to_thread(
            architect.undo_last_app_modification,
            project_dir=norm_dir,
            session_id=session_id,
            run_id=run_id,
        )
        so = dict(arch_res.structured_output or {})
        return {
            "status": "ok",
            "mode": arch_res.mode,
            "project_name": proj_name,
            "project_slug": final_slug,
            "project_dir": norm_dir,
            "live_url": so.get("live_url") or "",
            "restored_files": so.get("restored_files") or [],
            "changed_files": so.get("changed_files") or [],
            "files": so.get("files") or [],
            "tests_run": so.get("tests_run") or 0,
            "test_passed": bool(so.get("test_passed")),
            "test_stdout": so.get("test_stdout") or "",
            "diag_errors": so.get("diag_errors") or [],
            "markdown_response": arch_res.markdown_response,
            "structured_output": so,
        }

    @app.get("/api/projects/builder/run-status")
    async def get_project_builder_run_status(folder_path: str = "", project_slug: str = "") -> Dict[str, Any]:
        from ..governance.policy import get_folder_permission_manager, is_inside_slm_engine_folder
        from ..tools.app_runner import get_app_runner
        from ..tools.project_builder import LocalProjectBuilder

        norm_dir = ""
        final_slug = ""
        proj_name = ""
        try:
            norm_dir, final_slug, proj_name, _ = _resolve_ui_project_target(folder_path, project_slug)
        except HTTPException:
            perm_mgr = get_folder_permission_manager()
            builder = LocalProjectBuilder(workspace_dir=os.path.abspath(get_config().workspace_dir))
            norm_dir, final_slug, proj_name = builder._find_latest_existing_project(perm_mgr)

        if not norm_dir or is_inside_slm_engine_folder(norm_dir) or not os.path.isdir(norm_dir):
            return {"status": "ok", "running": False, "project_dir": "", "project_slug": "", "logs": ""}

        rt = get_app_runner().get_status(norm_dir)
        return {"status": "ok", "project_name": proj_name or final_slug.replace("_", " ").title(), **rt}

    def _extract_project_slug_from_request(request: Request) -> str:
        from ..governance.policy import get_folder_permission_manager

        hdr_slug = (request.headers.get("X-Project-Slug") or request.query_params.get("project_slug") or "").strip()
        if hdr_slug:
            return re.sub(r"[^A-Za-z0-9_.\-]", "", hdr_slug)
        ref = request.headers.get("Referer") or request.headers.get("Origin") or ""
        m_ref = re.search(r"/projects/([A-Za-z0-9_.\-]+)(?:/|$|\?)", ref)
        if m_ref:
            return re.sub(r"[^A-Za-z0-9_.\-]", "", m_ref.group(1))
        perm_mgr = get_folder_permission_manager()
        active_dir = perm_mgr.get_active_folder() or ""
        if active_dir and any(
            os.path.isfile(os.path.join(active_dir, fn)) for fn in ("engine.py", "server.py", "app.py", "main.py")
        ):
            spec_path = os.path.join(active_dir, ".slm_project_spec.json")
            if os.path.isfile(spec_path):
                try:
                    import json as _json
                    with open(spec_path, "r", encoding="utf-8") as sf:
                        sd = _json.load(sf)
                    if sd.get("project_slug"):
                        return re.sub(r"[^A-Za-z0-9_.\-]", "", str(sd["project_slug"]))
                except Exception:
                    pass
            return re.sub(r"[^A-Za-z0-9_.\-]", "", os.path.basename(active_dir))
        return ""

    async def _run_built_project_action(clean_slug: str, body: Dict[str, Any]) -> Dict[str, Any]:
        from ..governance.policy import get_folder_permission_manager, is_inside_slm_engine_folder
        from ..tools.app_runner import get_app_runner

        if not clean_slug:
            raise HTTPException(status_code=404, detail="No target built project identified for action execution.")

        ws_dir = os.path.abspath(get_config().workspace_dir)
        proj_root = get_folder_permission_manager().resolve_project_dir(clean_slug, default_ws_dir=ws_dir)
        if is_inside_slm_engine_folder(proj_root) or not os.path.isdir(proj_root):
            raise HTTPException(status_code=404, detail=f"Project folder not found: {clean_slug}")

        res = await asyncio.to_thread(get_app_runner().execute_action, proj_root, clean_slug, body or {})
        if res is None:
            raise HTTPException(status_code=404, detail=f"Project engine or server action handler not found: {clean_slug}")
        return res

    @app.post("/api/projects/{project_slug}/action")
    async def execute_built_project_action(project_slug: str, request: Request) -> Dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = {}
        clean_slug = re.sub(r"[^A-Za-z0-9_.\-]", "", project_slug or "")
        return await _run_built_project_action(clean_slug, body if isinstance(body, dict) else {})

    @app.post("/api/action")
    async def proxy_built_project_root_action(request: Request) -> Dict[str, Any]:
        """Referer/active-project-aware fallback so built UI scripts calling `/api/action` work inside Canvas Preview."""
        try:
            body = await request.json()
        except Exception:
            body = {}
        clean_slug = _extract_project_slug_from_request(request)
        return await _run_built_project_action(clean_slug, body if isinstance(body, dict) else {})

    async def _handle_project_file_parse_request(request: Request, clean_slug: str = "") -> Dict[str, Any]:
        from ..tools.universal_file_ingestor import handle_builtin_file_parse_payload, parse_uploaded_file_bytes

        ctype = (request.headers.get("content-type") or "").lower()
        if "multipart/form-data" in ctype:
            form = await request.form()
            up_file = form.get("file") or next((v for v in form.values() if hasattr(v, "read")), None)
            if up_file is None or not hasattr(up_file, "read"):
                raise HTTPException(status_code=400, detail="No file part provided in multipart upload.")
            raw_bytes = await up_file.read()
            fname = getattr(up_file, "filename", "uploaded_file") or "uploaded_file"
            f_mime = getattr(up_file, "content_type", "") or ""
            return await asyncio.to_thread(parse_uploaded_file_bytes, fname, raw_bytes, f_mime)

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        payload.setdefault("action", "parse_file")
        parsed = await asyncio.to_thread(handle_builtin_file_parse_payload, payload)
        if parsed is None:
            raise HTTPException(status_code=400, detail="Invalid file parse payload; include `filename` and `content_base64`.")
        return parsed

    @app.post("/api/projects/{project_slug}/parse_file")
    @app.post("/api/projects/{project_slug}/upload")
    async def parse_built_project_file(project_slug: str, request: Request) -> Dict[str, Any]:
        clean_slug = re.sub(r"[^A-Za-z0-9_.\-]", "", project_slug or "")
        return await _handle_project_file_parse_request(request, clean_slug=clean_slug)

    @app.post("/api/parse_file")
    @app.post("/api/upload")
    async def proxy_built_project_parse_file(request: Request) -> Dict[str, Any]:
        clean_slug = _extract_project_slug_from_request(request)
        return await _handle_project_file_parse_request(request, clean_slug=clean_slug)

    @app.get("/api/health")
    async def proxy_built_project_health(request: Request) -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "slm_agents_project_proxy",
            "project_slug": _extract_project_slug_from_request(request),
        }

    # -----------------------------------------------------------------------
    # IDE & Antigravity Extension Coding, App Builder & Test Verifier Routes
    # -----------------------------------------------------------------------

    @app.post("/api/ide/chat")
    async def api_ide_chat(request: Request) -> Dict[str, Any]:
        from .mcp_server import ide_chat_turn

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        return await asyncio.to_thread(
            ide_chat_turn,
            message=str(payload.get("message") or ""),
            session_id=str(payload.get("session_id") or "vscode_http_session"),
            mode=str(payload.get("mode") or "agent"),
            selected_model=str(payload.get("selected_model") or "orchestrator"),
            workspace_dir=str(payload.get("workspace_dir") or ""),
            active_file=str(payload.get("active_file") or ""),
            selected_text=str(payload.get("selected_text") or ""),
            prefer_local_folder=bool(payload.get("prefer_local_folder", False)),
            attachments=[str(x) for x in (payload.get("attachments") or []) if str(x).strip()],
        )

    @app.post("/api/ide/models")
    @app.get("/api/ide/models")
    async def api_ide_list_models() -> Dict[str, Any]:
        from ..runtime.ide_model_manager import list_ide_cpu_models

        return await asyncio.to_thread(list_ide_cpu_models)

    @app.post("/api/ide/models/select")
    async def api_ide_select_model(request: Request) -> Dict[str, Any]:
        from ..runtime.ide_model_manager import select_or_download_cpu_model

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        return await asyncio.to_thread(
            select_or_download_cpu_model,
            model_id=str(payload.get("model_id") or "orchestrator"),
        )

    @app.post("/api/ide/models/add-hf")
    async def api_ide_add_hf_model(request: Request) -> Dict[str, Any]:
        from ..runtime.ide_model_manager import add_huggingface_cpu_model

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        return await asyncio.to_thread(
            add_huggingface_cpu_model,
            hf_url_or_repo=str(payload.get("hf_url") or ""),
        )

    @app.post("/api/ide/build-app")
    async def api_ide_build_app(request: Request) -> Dict[str, Any]:
        from .mcp_server import ide_build_app

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        return await asyncio.to_thread(
            ide_build_app,
            prompt=str(payload.get("prompt") or ""),
            target_folder=str(payload.get("target_folder") or ""),
            session_id=str(payload.get("session_id") or "ide_http_session"),
        )

    @app.post("/api/ide/diagnose-and-test")
    async def api_ide_diagnose_and_test(request: Request) -> Dict[str, Any]:
        from .mcp_server import ide_diagnose_and_test_app

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        return await asyncio.to_thread(
            ide_diagnose_and_test_app,
            project_dir=str(payload.get("project_dir") or get_config().workspace_dir),
            run_external_runners=bool(payload.get("run_external_runners", True)),
        )

    @app.post("/api/ide/generate-tests")
    async def api_ide_generate_tests(request: Request) -> Dict[str, Any]:
        from .mcp_server import ide_generate_unit_tests

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        return await asyncio.to_thread(
            ide_generate_unit_tests,
            file_path=str(payload.get("file_path") or ""),
            write_to_disk=bool(payload.get("write_to_disk", True)),
            run_generated_tests=bool(payload.get("run_generated_tests", True)),
        )

    @app.post("/api/ide/fix-code")
    async def api_ide_fix_code(request: Request) -> Dict[str, Any]:
        from .mcp_server import ide_fix_code_issues

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        return await asyncio.to_thread(
            ide_fix_code_issues,
            target_path=str(payload.get("target_path") or get_config().workspace_dir),
            instruction=str(payload.get("instruction") or ""),
        )

    @app.post("/api/ide/verify-sql")
    async def api_ide_verify_sql(request: Request) -> Dict[str, Any]:
        from .mcp_server import ide_verify_sql

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        return await asyncio.to_thread(
            ide_verify_sql,
            question_or_sql=str(payload.get("question_or_sql") or ""),
            schema_or_db_path=str(payload.get("schema_or_db_path") or ""),
        )

    @app.post("/api/ide/ask-specialist")
    async def api_ide_ask_specialist(request: Request) -> Dict[str, Any]:
        from .mcp_server import dispatch_mcp_tool_call

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        _, structured, _ = await asyncio.to_thread(
            dispatch_mcp_tool_call,
            "slm_ask_specialist",
            {"query": str(payload.get("query") or ""), "agent": payload.get("agent")},
            get_config().workspace_dir,
        )
        return structured

    @app.post("/api/ide/restore-points")
    async def api_ide_list_restore_points(request: Request) -> Dict[str, Any]:
        from .mcp_server import list_code_restore_points

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        return await asyncio.to_thread(
            list_code_restore_points,
            project_dir=str(payload.get("project_dir") or ""),
            active_file=str(payload.get("active_file") or ""),
            session_id=str(payload.get("session_id") or ""),
        )

    @app.post("/api/ide/restore-points/create")
    async def api_ide_create_restore_point(request: Request) -> Dict[str, Any]:
        from .mcp_server import dispatch_mcp_tool_call

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        _, structured, _ = await asyncio.to_thread(
            dispatch_mcp_tool_call,
            "slm_create_restore_point",
            payload,
            get_config().workspace_dir,
        )
        return structured

    @app.post("/api/ide/restore-points/restore")
    async def api_ide_restore_checkpoint(request: Request) -> Dict[str, Any]:
        from .mcp_server import restore_code_checkpoint

        try:
            body = await request.json()
        except Exception:
            body = {}
        payload = body if isinstance(body, dict) else {}
        return await asyncio.to_thread(
            restore_code_checkpoint,
            project_dir=str(payload.get("project_dir") or ""),
            checkpoint_id=str(payload.get("checkpoint_id") or ""),
            active_file=str(payload.get("active_file") or ""),
            session_id=str(payload.get("session_id") or ""),
        )

    @app.get("/api/projects/{project_slug}/ui-screenshot")
    async def get_built_project_ui_screenshot(project_slug: str) -> FileResponse:
        from ..governance.policy import get_folder_permission_manager

        clean_slug = re.sub(r"[^A-Za-z0-9_.\-]", "", project_slug or "")
        ws_dir = os.path.abspath(get_config().workspace_dir)
        proj_root = get_folder_permission_manager().resolve_project_dir(clean_slug, default_ws_dir=ws_dir)
        shot_path = os.path.abspath(os.path.join(proj_root, ".slm_ui_preview.png"))
        if not os.path.isfile(shot_path):
            raise HTTPException(status_code=404, detail=f"UI screenshot not found for project: {clean_slug}")
        return FileResponse(shot_path, media_type="image/png", headers=_NO_CACHE_HEADERS)

    @app.get("/projects/{project_slug}")
    @app.get("/projects/{project_slug}/{file_path:path}")
    async def serve_built_project_file(project_slug: str, file_path: str = "index.html") -> Response:
        from ..governance.policy import get_folder_permission_manager, is_inside_slm_engine_folder

        clean_slug = re.sub(r"[^A-Za-z0-9_.\-]", "", project_slug or "")
        rel = (file_path or "index.html").strip("/") or "index.html"
        ws_dir = os.path.abspath(get_config().workspace_dir)
        proj_root = get_folder_permission_manager().resolve_project_dir(clean_slug, default_ws_dir=ws_dir)
        target = os.path.abspath(os.path.join(proj_root, rel))
        if (not target.startswith(proj_root) or not os.path.isfile(target)) and rel == "index.html" and os.path.isdir(proj_root):
            _, nested_html = _find_project_html_entry(proj_root)
            if nested_html:
                target = nested_html
        if (not target.startswith(proj_root) or not os.path.isfile(target)) and rel == "index.html":
            if os.path.isdir(proj_root) and not is_inside_slm_engine_folder(proj_root):
                proj_name = clean_slug.replace("_", " ").title() or "Workspace"
                return HTMLResponse(
                    content=_render_live_workspace_fallback_html(proj_root, clean_slug, proj_name),
                    headers=_NO_CACHE_HEADERS,
                )
        if not target.startswith(proj_root) or not os.path.isfile(target):
            raise HTTPException(status_code=404, detail=f"Project file not found: {clean_slug}/{rel}")
        return FileResponse(target, headers=_NO_CACHE_HEADERS)

