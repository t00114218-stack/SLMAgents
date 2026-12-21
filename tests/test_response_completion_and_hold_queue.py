from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from slm_harness.kernel.events import EventBus, EventType
from slm_harness.kernel.state_machine import TurnStateMachine
from slm_harness.orchestrator.cascade_router import ExecutionMode, RouteDecision
from slm_harness.runtime.arena import CancellationToken
from slm_harness.runtime.constrained import strip_thinking_blocks
from slm_harness.runtime.onnx_cpu import GenerationChunk, IncrementalStreamSplitter
from slm_harness.surfaces.api_server import _RUN_STATE_CACHE, mount_harness_routes
from slm_harness.tools.file_exporter import clean_export_content
from slm_harness.verifiers.stream_guard import (
    StreamDegenerationGuard,
    merge_continuation_text,
    merge_continuation_with_delta,
    recover_or_continue_generation,
    text_looks_truncated,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class _FakeRuntime:
    """Minimal scripted runtime emitting GenerationChunk sequences or GenerationResult."""

    def __init__(self, scripts: list[list[GenerationChunk]]) -> None:
        self._scripts = list(scripts)
        self.calls: list[dict] = []

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        chunks = self._scripts.pop(0) if self._scripts else [GenerationChunk(kind="done", finish_reason="stop")]
        for chunk in chunks:
            yield chunk

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        chunks = self._scripts.pop(0) if self._scripts else []
        tokens = "".join(c.text for c in chunks if c.kind == "token")
        finish_reason = next((c.finish_reason for c in reversed(chunks) if c.finish_reason), "stop")
        return SimpleNamespace(text=tokens, finish_reason=finish_reason, tok_per_sec=10.0)


class StreamAndCleanerTests(unittest.TestCase):
    def test_stream_degeneration_guard_avoids_false_positives_and_catches_real_loops(self) -> None:
        table_md = (
            "| Step | Endpoint | Method | Expected Status |\n"
            "| :--- | :--- | :--- | :--- |\n"
            "| 1 | `/api/v1/health` | `GET` | `200 OK` |\n"
            "| 2 | `/api/v1/users` | `GET` | `200 OK` |\n"
            "| 3 | `/api/v1/users/profile` | `POST` | `201 Created` |\n"
            "| 4 | `/api/v1/orders` | `GET` | `200 OK` |\n"
            "| 5 | `/api/v1/orders/create` | `POST` | `201 Created` |\n"
        )
        g_table = StreamDegenerationGuard()
        for i in range(0, len(table_md), 5):
            self.assertFalse(g_table.push(table_md[i : i + 5]))
        self.assertFalse(g_table.triggered)
        self.assertEqual(g_table.clean_text(), table_md)

        code_py = "\n".join(
            f"    app.add_route('/api/v1/resource_{i}', handler_{i})" for i in range(10)
        )
        g_py = StreamDegenerationGuard()
        for i in range(0, len(code_py), 5):
            self.assertFalse(g_py.push(code_py[i : i + 5]))
        self.assertFalse(g_py.triggered)
        self.assertEqual(g_py.clean_text(), code_py)

        json_arr = "[\n" + ",\n".join(
            f'  {{"id": {i}, "status": "completed", "valid": true}}' for i in range(8)
        ) + "\n]"
        g_json = StreamDegenerationGuard()
        for i in range(0, len(json_arr), 4):
            self.assertFalse(g_json.push(json_arr[i : i + 4]))
        self.assertFalse(g_json.triggered)
        self.assertEqual(g_json.clean_text(), json_arr)

        flood = "Valid prefix. " + ("x" * 120)
        g_flood = StreamDegenerationGuard()
        for i in range(0, len(flood), 7):
            g_flood.push(flood[i : i + 7])
        self.assertTrue(g_flood.triggered)
        self.assertTrue(g_flood.clean_text().startswith("Valid prefix."))

        loop = "Start clearly. " + ("Wait, let me double check this exact sentence again. " * 6)
        g_loop = StreamDegenerationGuard()
        for i in range(0, len(loop), 6):
            g_loop.push(loop[i : i + 6])
        self.assertTrue(g_loop.triggered)
        cleaned = g_loop.clean_text()
        self.assertTrue(cleaned.startswith("Start clearly."))
        self.assertLess(len(cleaned), len(loop))

    def test_incremental_stream_splitter_all_holdback_alignments(self) -> None:
        for pad_len in range(0, 15):
            pad = "a" * pad_len
            for chunk_size in (1, 2, 3, 5, 7, 13):
                full_raw = f"<think>{pad}thought</think>Final {pad} answer!<|im_end|>ignored"
                splitter = IncrementalStreamSplitter(["<|im_end|>"])
                events = []
                for i in range(0, len(full_raw), chunk_size):
                    events.extend(splitter.push(full_raw[i : i + chunk_size]))
                events.extend(splitter.flush())

                reasoning_out = "".join(text for kind, text in events if kind == "reasoning")
                token_out = "".join(text for kind, text in events if kind == "token")
                self.assertEqual(
                    reasoning_out,
                    f"{pad}thought",
                    f"Failed reasoning extraction for pad_len={pad_len}, chunk_size={chunk_size}",
                )
                self.assertEqual(
                    token_out,
                    f"Final {pad} answer!",
                    f"Failed post-</think> token extraction for pad_len={pad_len}, chunk_size={chunk_size}",
                )

    def test_thinking_and_export_cleaners_preserve_answer_text(self) -> None:
        unmatched = "Here is step 1.\n</think>\nAnd here is step 2."
        thinking, body = strip_thinking_blocks(unmatched)
        self.assertEqual(thinking, "")
        self.assertEqual(body, "Here is step 1.\n\nAnd here is step 2.")
        self.assertEqual(clean_export_content(unmatched), "Here is step 1.\n\nAnd here is step 2.")

        unclosed = "<think>\nReasoning step 1\nReasoning step 2"
        thinking2, body2 = strip_thinking_blocks(unclosed)
        self.assertIn("Reasoning step 1", thinking2)
        self.assertEqual(body2, "")

        # Valid multiline parenthesized expression must NOT be mutilated
        valid_parens = "x = (\n    1 + 2\n)"
        self.assertEqual(clean_export_content(valid_parens), valid_parens)

        # Broken harness download link tail IS cleaned
        broken_dl = "Report complete.\nDownload here [report.pdf](/api/harness/download/abc"
        cleaned_dl = clean_export_content(broken_dl)
        self.assertNotIn("/api/harness/download/", cleaned_dl)
        self.assertTrue(cleaned_dl.startswith("Report complete."))

    def test_truncation_detection_and_continuation_merging(self) -> None:
        self.assertTrue(text_looks_truncated(""))
        self.assertTrue(
            text_looks_truncated("```python\ndef add(a, b):\n    return {'sum':")
        )
        self.assertTrue(
            text_looks_truncated(
                "Here is a detailed explanation of quantum mechanics and how wavefunctions collapse during measurement in complex"
            )
        )
        self.assertTrue(
            text_looks_truncated("Sure, the items are: alpha, beta,", finish_reason="length")
        )
        self.assertFalse(
            text_looks_truncated("```python\ndef add(a, b):\n    return a + b\n```", finish_reason="stop")
        )
        self.assertFalse(text_looks_truncated('{"status": "ok"}', finish_reason="stop"))

        prefix = "def health():\n    return {'status':"
        overlap_cont = "return {'status': 'ok'}\n```"
        merged, delta = merge_continuation_with_delta(prefix, overlap_cont)
        self.assertEqual(merged, "def health():\n    return {'status': 'ok'}\n```")
        self.assertEqual(delta, " 'ok'}\n```")
        self.assertEqual(merge_continuation_text("Hello world", "Next line."), "Hello world Next line.")

    def test_recover_or_continue_generation_handles_think_exhaustion_and_length_cutoff(self) -> None:
        # Case A: empty visible text after <think> exhausted token budget
        bus_a = EventBus()
        events_a = []
        bus_a.subscribe(lambda ev: events_a.append(ev))
        rt_a = _FakeRuntime(
            scripts=[
                [
                    GenerationChunk(kind="token", text="Recovered final answer."),
                    GenerationChunk(kind="done", finish_reason="stop"),
                ]
            ]
        )
        recovered_a, did_a = recover_or_continue_generation(
            runtime=rt_a,
            role="general",
            reasoning_effort="medium",
            messages=[{"role": "user", "content": "Explain caching."}],
            text="",
            reasoning_text="Step 1: consider LRU and TTL policies.",
            finish_reason="length",
            degeneration_triggered=False,
            max_tokens=1000,
            bus=bus_a,
            run_id="r1",
            session_id="s1",
            token_event_type=EventType.TOKEN_DELTA,
        )
        self.assertTrue(did_a)
        self.assertEqual(recovered_a, "Recovered final answer.")
        self.assertTrue(
            any(ev.event_type == EventType.TOKEN_DELTA and "Recovered final answer." in ev.payload.get("text", "") for ev in events_a)
        )

        # Case B: truncated mid-code on finish_reason="length"
        bus_b = EventBus()
        events_b = []
        bus_b.subscribe(lambda ev: events_b.append(ev))
        prefix = "```python\ndef greet(name):\n    return f'Hello,"
        rt_b = _FakeRuntime(
            scripts=[
                [
                    GenerationChunk(kind="token", text="return f'Hello, {name}'\n```"),
                    GenerationChunk(kind="done", finish_reason="stop"),
                ]
            ]
        )
        recovered_b, did_b = recover_or_continue_generation(
            runtime=rt_b,
            role="code",
            reasoning_effort="medium",
            messages=[{"role": "user", "content": "Write greet."}],
            text=prefix,
            reasoning_text="",
            finish_reason="length",
            degeneration_triggered=False,
            max_tokens=1000,
            bus=bus_b,
            run_id="r2",
            session_id="s1",
            token_event_type=EventType.TOKEN_DELTA,
        )
        self.assertTrue(did_b)
        self.assertEqual(recovered_b, "```python\ndef greet(name):\n    return f'Hello, {name}'\n```")
        delta_chunks = "".join(
            ev.payload.get("text", "") for ev in events_b if ev.event_type == EventType.TOKEN_DELTA
        )
        self.assertEqual(delta_chunks, " {name}'\n```")


class StateMachineQualityAndRecoveryTests(unittest.TestCase):
    def test_inspect_quality_and_critique_repair_preserves_code_instead_of_readme_fallback(self) -> None:
        trunc_code = "```python\nfrom fastapi import FastAPI\napp = FastAPI()\n\ndef ping():\n    return {'ok':"
        ok, reason = TurnStateMachine._inspect_response_quality(trunc_code, "Write a FastAPI ping endpoint")
        self.assertFalse(ok)
        self.assertIn("truncated", reason)

        fake_rt = _FakeRuntime(
            scripts=[
                [
                    GenerationChunk(kind="token", text="return {'ok': True}\n```"),
                    GenerationChunk(kind="done", finish_reason="stop"),
                ]
            ]
        )
        tm = TurnStateMachine()
        route = RouteDecision(
            primary_agent="slm_coding",
            mode=ExecutionMode.FAST_DIRECT,
            model_role="general",
            secondary_agents=(),
            confidence=0.95,
            stage_used="mock",
            needs_rag=False,
            latency_ms=1.0,
        )
        with patch("slm_harness.kernel.state_machine.get_runtime", return_value=fake_rt):
            repaired_text, repaired = tm._critique_and_repair_response(
                final_text=trunc_code,
                user_query="Write a FastAPI ping endpoint",
                run_id="run_q",
                session_id="sess_q",
                parent_span_id="",
                route_dec=route,
                artifacts=[],
                evidence_chunks=[],
                fallback_doc="fallback-doc",
                cancel_token=CancellationToken("run_q"),
                reasoning_effort="medium",
            )
        self.assertTrue(repaired)
        self.assertIn("def ping():", repaired_text)
        self.assertIn("True", repaired_text)
        self.assertIn("```", repaired_text)
        self.assertNotIn("README", repaired_text)

    def test_architect_error_is_contained_inside_run_turn_try_except(self) -> None:
        tm = TurnStateMachine()
        with patch.object(
            tm, "_try_handle_agentic_software_architect_turn", side_effect=RuntimeError("boom in architect")
        ):
            outcome = tm.run_turn("build project X", session_id="arch_err_sess")
        self.assertTrue(bool(outcome.error))
        self.assertIn("boom in architect", outcome.error or "")


class ApiServerCooperativeQueueAndReasoningTests(unittest.TestCase):
    def test_concurrent_same_session_requests_serialize_without_preemption(self) -> None:
        app = FastAPI()
        mount_harness_routes(app)

        order_log: list[tuple[str, str, str]] = []
        req1_started = threading.Event()

        class _FakeKernel:
            def __init__(self, bus: EventBus) -> None:
                self.bus = bus

            def run_turn(
                self,
                user_query: str = "",
                session_id: str = "",
                run_id: str = "",
                cancel_token: CancellationToken = None,
                **kwargs,
            ):
                order_log.append(("start", run_id, user_query))
                if user_query == "first request":
                    req1_started.set()
                    time.sleep(0.18)
                self.bus.emit(
                    EventType.REASONING_DELTA,
                    run_id,
                    session_id,
                    text=f"Thinking about {user_query}",
                    agent="general",
                )
                ans = f"Completed answer for: {user_query}"
                self.bus.emit(
                    EventType.TOKEN_DELTA,
                    run_id,
                    session_id,
                    text=ans,
                    agent="general",
                )
                order_log.append(("end", run_id, user_query))
                return SimpleNamespace(
                    cancelled=bool(cancel_token and cancel_token.cancelled),
                    final_text=ans,
                    agent_used="general",
                    mode=ExecutionMode.FAST_DIRECT,
                    model_id="mock-model",
                    ttft_ms=1.0,
                    tok_per_sec=10.0,
                    total_ms=10.0,
                    citations=[],
                    artifacts=[],
                    structured_output=None,
                    error="",
                    pending_clarification=None,
                )

        shared_bus = EventBus()
        fake_kernel = _FakeKernel(shared_bus)
        fake_runtime = SimpleNamespace(status=lambda: {"models": {"qwen": {"loaded": True}}})

        results: dict[str, dict] = {}

        def _invoke(key: str, query: str, rid: str) -> None:
            with TestClient(app) as client:
                resp = client.post(
                    "/api/harness/chat",
                    json={"session_id": "same_sess", "req_id": rid, "message": query},
                )
                frames = []
                for line in resp.text.splitlines():
                    if line.startswith("data: "):
                        frames.append(json.loads(line[6:]))
                results[key] = {"status": resp.status_code, "frames": frames}

        with (
            patch("slm_harness.surfaces.api_server.get_event_bus", return_value=shared_bus),
            patch("slm_harness.surfaces.api_server.get_kernel", return_value=fake_kernel),
            patch("slm_harness.surfaces.api_server.get_runtime", return_value=fake_runtime),
        ):
            t1 = threading.Thread(target=_invoke, args=("r1", "first request", "rid_one"))
            t1.start()
            self.assertTrue(req1_started.wait(timeout=2.0))
            t2 = threading.Thread(target=_invoke, args=("r2", "second request", "rid_two"))
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

        # Request 1 finished completely BEFORE Request 2 started, neither cancelled!
        self.assertEqual(
            order_log,
            [
                ("start", "rid_one", "first request"),
                ("end", "rid_one", "first request"),
                ("start", "rid_two", "second request"),
                ("end", "rid_two", "second request"),
            ],
        )
        done1 = [f for f in results["r1"]["frames"] if f.get("type") == "done"]
        done2 = [f for f in results["r2"]["frames"] if f.get("type") == "done"]
        self.assertTrue(done1 and "Completed answer for: first request" in done1[-1].get("response", ""))
        self.assertTrue(done2 and "Completed answer for: second request" in done2[-1].get("response", ""))

    def test_reasoning_only_outcome_has_nonempty_fallback_and_cached_status(self) -> None:
        app = FastAPI()
        mount_harness_routes(app)

        shared_bus = EventBus()

        class _ReasoningOnlyKernel:
            def run_turn(
                self,
                user_query: str = "",
                session_id: str = "",
                run_id: str = "",
                **kwargs,
            ):
                shared_bus.emit(
                    EventType.REASONING_DELTA,
                    run_id,
                    session_id,
                    text="Detailed chain of thought reasoning steps.",
                    agent="general",
                )
                return SimpleNamespace(
                    cancelled=False,
                    final_text="",
                    agent_used="general",
                    mode=ExecutionMode.FAST_DIRECT,
                    model_id="mock-model",
                    ttft_ms=1.0,
                    tok_per_sec=10.0,
                    total_ms=5.0,
                    citations=[],
                    artifacts=[],
                    structured_output=None,
                    error="",
                    pending_clarification=None,
                )

        with (
            patch("slm_harness.surfaces.api_server.get_event_bus", return_value=shared_bus),
            patch("slm_harness.surfaces.api_server.get_kernel", return_value=_ReasoningOnlyKernel()),
            patch(
                "slm_harness.surfaces.api_server.get_runtime",
                return_value=SimpleNamespace(status=lambda: {"models": {"qwen": {"loaded": True}}}),
            ),
            TestClient(app) as client,
        ):
            resp = client.post(
                "/api/harness/chat",
                json={"session_id": "reason_sess", "req_id": "rid_reason", "message": "i need only reasoning"},
            )
            frames = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
            reasoning_frames = [f for f in frames if f.get("type") == "reasoning"]
            done_frames = [f for f in frames if f.get("type") == "done"]
            self.assertTrue(reasoning_frames)
            self.assertTrue(done_frames)
            self.assertIn("Detailed chain of thought reasoning steps.", done_frames[-1].get("response", ""))
            self.assertIn("Detailed chain of thought reasoning steps.", done_frames[-1].get("reasoning", ""))

            status_resp = client.get("/api/runs/rid_reason/status").json()
            self.assertEqual(status_resp["status"], "completed")
            self.assertIn("Detailed chain of thought reasoning steps.", status_resp["payload"]["response"])
            self.assertIn("Detailed chain of thought reasoning steps.", status_resp["streamed_text"])
            self.assertIn("Detailed chain of thought reasoning steps.", status_resp["reasoning"])
            self.assertIn("Detailed chain of thought reasoning steps.", _RUN_STATE_CACHE["rid_reason"].get("reasoning", ""))


class FrontendHoldQueueJsTests(unittest.TestCase):
    def test_app_js_syntax_and_no_legacy_empty_placeholder(self) -> None:
        app_js = REPO_ROOT / "website" / "app.js"
        chat_html = REPO_ROOT / "website" / "chat.html"
        proc = subprocess.run(
            ["/opt/homebrew/bin/node", "--check", str(app_js)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        js_src = app_js.read_text(encoding="utf-8")
        html_src = chat_html.read_text(encoding="utf-8")
        self.assertNotIn("No response text generated.", js_src)
        self.assertIn('id="held-inputs-dock"', html_src)

    def test_tactical_hold_queue_and_combine_workflow_in_node(self) -> None:
        js_path = str(REPO_ROOT / "website" / "app.js")
        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const src = fs.readFileSync(process.argv[1], "utf8");

// Extract from /* Chat Markdown Rendering ... or from Tactical Hold Queue section + helper deps cleanly,
// or evaluate top-level declarations safely inside a lightweight browser sandbox.
const elements = {};
function makeEl(id, extra = {}) {
  const cls = new Set();
  const el = {
    id,
    value: "",
    innerHTML: "",
    style: { display: "" },
    dataset: {},
    classList: {
      add: (...a) => a.forEach(x => cls.add(x)),
      remove: (...a) => a.forEach(x => cls.delete(x)),
      toggle: (x, force) => (force === undefined ? (cls.has(x) ? cls.delete(x) : cls.add(x)) : (force ? cls.add(x) : cls.delete(x))),
      contains: x => cls.has(x),
    },
    focus: () => {},
    querySelectorAll: () => [],
    querySelector: () => null,
    appendChild: () => {},
    remove: () => {},
    ...extra,
  };
  elements[id] = el;
  return el;
}

makeEl("chat-text-input");
makeEl("chat-send-btn");
makeEl("chat-stop-btn");
makeEl("chat-agent-override");
makeEl("held-inputs-dock");
makeEl("chat-messages-viewport", { scrollTop: 0, scrollHeight: 0 });
makeEl("chat-attachments-tray");

const fetchCalls = [];
let resolveStream1 = null;

const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  setInterval: () => 1,
  clearInterval: () => {},
  Date,
  Math,
  JSON,
  Array,
  Object,
  String,
  Boolean,
  Number,
  Promise,
  URL,
  AbortController: class { constructor() { this.aborted = false; this.signal = {}; } abort() { this.aborted = true; } },
  TextDecoder: class { decode(b) { return Buffer.from(b || "").toString("utf8"); } },
  document: {
    getElementById: id => elements[id] || null,
    querySelectorAll: sel => [],
    querySelector: () => null,
    createElement: tag => makeEl("dyn_" + tag + "_" + Math.random()),
    addEventListener: () => {},
    body: makeEl("body"),
  },
  localStorage: {
    _d: {},
    getItem: k => (k in sandbox.localStorage._d ? sandbox.localStorage._d[k] : null),
    setItem: (k, v) => { sandbox.localStorage._d[k] = String(v); },
  },
  fetch: async (url, opts) => {
    fetchCalls.push({ url, body: opts && opts.body ? JSON.parse(opts.body) : null });
    return {
      ok: true,
      body: {
        getReader: () => ({
          read: async () => ({ done: true, value: undefined }),
          cancel: async () => {},
        }),
      },
      json: async () => ({ status: "done", response: "ok" }),
    };
  },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;

// Prepare clean globals expected by functions in app.js
const stubPrelude = `
var currentSessionId = "sess_1";
var chatSessions = [{ id: "sess_1", title: "New Chat", messages: [], isGenerating: false }];
var chatAttachments = [];
var reasoningEffortSetting = "medium";
var useHarnessEnabled = true;
var projectBuilderState = { selectedFolder: null };
var canvasModeEnabled = false;
function getOrCreateCurrentSession() { return chatSessions[0]; }
function saveChatSessionsToStorage() {}
function renderChatSessionList() {}
function appendMessageElementToViewport() {}
function autoResizeChatTextarea() {}
function renderAttachmentsTray() {}
function hideSlashCommandPalette() {}
function setHarnessStopButtonVisible(show) {
  const sendBtn = document.getElementById("chat-send-btn");
  if (sendBtn) sendBtn.classList.toggle("is-hold-queue", Boolean(show));
}
function getActiveHarnessContext() { return { origin: "http://localhost:8000", target: "desktop", label: "Desktop" }; }
`;

// Slice only sanitizeAssistantMarkdown + Hold Queue + handleChatSubmit prefix cleanly?
// Actually evaluate whole app.js EXCEPT window.addEventListener auto-boot if it crashes, or catch minor DOM-boot misses:
vm.createContext(sandbox);
vm.runInContext(stubPrelude, sandbox);

// Extract sanitizeAssistantMarkdown + Tactical Hold Queue + handleChatSubmit header cleanly for deterministic testing:
const sanitizeMatch = src.match(/function sanitizeAssistantMarkdown\([\s\S]*?\n\}\n/);
assert(sanitizeMatch, "sanitizeAssistantMarkdown not found");
vm.runInContext(sanitizeMatch[0], sandbox);

const sanitized = sandbox.sanitizeAssistantMarkdown("Part A\n</think>\nPart B");
assert(sanitized.includes("Part A") && sanitized.includes("Part B"), "sanitizeAssistantMarkdown dropped pre-</think> text: " + sanitized);

const holdStart = src.indexOf("/* Tactical Hold Queue & Combined Dispatch Manager */");
const typingMarker = src.indexOf("  // 2. Append live thinking card scoped strictly to reqId");
assert(holdStart >= 0 && typingMarker > holdStart, "Hold queue markers missing");
const holdAndSubmitHead = src.slice(holdStart, typingMarker) + "\n  window.__dispatchedPayloads = window.__dispatchedPayloads || [];\n  window.__dispatchedPayloads.push({ reqId, message, attachments, targetSessionId });\n}\n";
vm.runInContext(holdAndSubmitHead, sandbox);

(async () => {
  const sess = sandbox.chatSessions[0];
  // 1. First request starts
  await sandbox.handleChatSubmit(null, "build a Python calculator");
  assert.strictEqual(sandbox.__dispatchedPayloads.length, 1);
  // Simulate Request 1 actively streaming
  const ctrl1 = new sandbox.AbortController();
  sandbox.window.activeHarnessRunId = "run_1";
  sandbox.window.activeHarnessRuns["run_1"] = { reqId: "run_1", sessionId: "sess_1", abortController: ctrl1, forceQuit: false };

  // 2. Send two follow-up inputs while Request 1 is active -> put on hold without aborting Request 1
  elements["chat-text-input"].value = "add unit tests";
  await sandbox.handleChatSubmit(null);
  elements["chat-text-input"].value = "include CLI flags";
  await sandbox.handleChatSubmit(null);

  assert.strictEqual(ctrl1.aborted, false, "Request 1 must NOT be aborted when subsequent inputs arrive!");
  assert.strictEqual(sandbox.__dispatchedPayloads.length, 1, "Held inputs must wait for active request!");
  const hs = sandbox._ensureSessionHoldState(sess);
  assert.strictEqual(hs.items.length, 2);
  assert.strictEqual(elements["held-inputs-dock"].style.display, "block");
  assert(elements["held-inputs-dock"].innerHTML.includes("On Hold (2 inputs)"));
  assert(elements["chat-send-btn"].classList.contains("is-hold-queue"));

  // 3. Complete Request 1 normally while paused (default) -> stays docked with explicit Combine button
  delete sandbox.window.activeHarnessRuns["run_1"];
  sandbox.window.activeHarnessRunId = null;
  sess.isGenerating = false;
  sandbox._onSessionRunCompleted("sess_1", false);
  assert.strictEqual(hs.items.length, 2, "Paused hold queue must remain ready for user decision");
  assert(elements["held-inputs-dock"].innerHTML.includes("combine_prev"), "Combine with previous CTA missing");

  // 4. User clicks Combine with previous & work combinedly
  await sandbox.dispatchHeldInputs("combine_prev", "sess_1");
  assert.strictEqual(hs.items.length, 0);
  assert.strictEqual(elements["held-inputs-dock"].style.display, "none");
  assert.strictEqual(sandbox.__dispatchedPayloads.length, 2);
  const combined = sandbox.__dispatchedPayloads[1].message;
  assert(combined.includes("build a Python calculator"), "Combined prompt missing original input");
  assert(combined.includes("add unit tests"), "Combined prompt missing held input 1");
  assert(combined.includes("include CLI flags"), "Combined prompt missing held input 2");

  // 5. Test armed auto-combine on finish AND safety pause on Force Quit
  sandbox.window.activeHarnessRuns["run_2"] = { reqId: "run_2", sessionId: "sess_1", abortController: new sandbox.AbortController(), forceQuit: false };
  sess.isGenerating = true;
  await sandbox.handleChatSubmit(null, "also export JSON");
  sandbox.toggleHeldAutoCombine();
  delete sandbox.window.activeHarnessRuns["run_2"];
  sess.isGenerating = false;
  // Simulate Force Quit cancellation -> must NOT auto-dispatch, must reset paused=true
  sandbox._onSessionRunCompleted("sess_1", true);
  assert.strictEqual(sandbox.__dispatchedPayloads.length, 2, "Cancelled run must pause held queue rather than auto-firing");
  assert.strictEqual(sandbox._ensureSessionHoldState(sess).paused, true);

  // Now arm auto-combine again and complete cleanly -> auto-dispatches combined!
  sandbox.toggleHeldAutoCombine();
  assert.strictEqual(sandbox.__dispatchedPayloads.length, 3);
  assert(sandbox.__dispatchedPayloads[2].message.includes("also export JSON"));
  console.log("NODE_HOLD_QUEUE_TESTS_OK");
})();
"""
        proc = subprocess.run(
            ["/opt/homebrew/bin/node", "-e", node_script, js_path],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("NODE_HOLD_QUEUE_TESTS_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
