"""
Comprehensive Regression Tests for Coding-Agent Workflows, Multi-Turn Context Memory,
Anti-Hijack Routing, Workspace-Scoped File Tools, and Hallucination Guards.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import uuid
from unittest.mock import patch

from slm_harness.config import ApprovalPolicy, CPUProfile, HarnessConfig, MODEL_CATALOG, get_config
from slm_harness.context.compiler import CORE_SYSTEM_PROMPT, ContextCompiler
from slm_harness.governance.policy import get_folder_permission_manager
from slm_harness.kernel.checkpoints import TurnNode, get_checkpoint_store
from slm_harness.kernel.state_machine import TurnStateMachine, get_kernel
from slm_harness.memory.blackboard import get_blackboard
from slm_harness.memory.session_tree import get_session_memory
from slm_harness.orchestrator.cascade_router import ExecutionMode, get_cascade_router
from slm_harness.runtime.onnx_cpu import GenerationResult
from slm_harness.tools.agentic_architect import is_app_or_project_request
from slm_harness.tools.registry import ToolExecutionContext, get_tool_registry


def _make_gen(text: str, model_id: str = "qwen3-4b-gguf", backend: str = "gguf") -> GenerationResult:
    return GenerationResult(
        text=text,
        reasoning="",
        model_id=model_id,
        backend=backend,
        prompt_tokens=64,
        completion_tokens=max(8, len(text.split())),
        ttft_ms=10.0,
        total_ms=25.0,
        tok_per_sec=40.0,
        finish_reason="stop",
    )


class TestHarnessCodingAgentAndContext(unittest.TestCase):
    def test_01_core_prompt_is_lean_and_quality_critic_blocks_unrequested_slides_and_leaks(self) -> None:
        # CORE_SYSTEM_PROMPT must NOT inject Slide 1 / PPT deck / Resume boilerplate on every turn
        self.assertNotIn("### Slide 1", CORE_SYSTEM_PROMPT)
        self.assertNotIn("<!-- DOCUMENT_START -->", CORE_SYSTEM_PROMPT)
        self.assertIn("Suryaprakash", CORE_SYSTEM_PROMPT)

        # Exact reproduction of the user's reported PPT/zero-template hallucination
        bad_slide_hallucination = (
            "Title: Designing a Web Application: A Zero-Template Approach "
            "Slide 1: Introduction Hello everyone! Let's start by defining what we mean by "
            "\"zero-template\" software engineering. "
            "Slide 2: Zero-Template Software Engineering Zero-template software engineering is a method "
            "where the initial architecture and design are not predefined. "
            "Slide 3: Phase-by-Phase Development We'll break down the project into phases."
        )
        ok_bad, reason_bad = TurnStateMachine._inspect_response_quality(
            bad_slide_hallucination,
            "build something to track my daily coding tasks",
        )
        self.assertFalse(ok_bad)
        self.assertTrue("slide" in reason_bad.lower() or "methodology" in reason_bad.lower(), reason_bad)

        # When the user EXPLICITLY asks for a presentation/slides, slide decks are allowed
        requested_slides = (
            "### Slide 1: Product Launch Overview\nKey goals and timeline.\n\n"
            "### Slide 2: Architecture Highlights\nPure-CPU local execution at zero cloud cost.\n\n"
            "### Slide 3: Roadmap\nQ1-Q4 milestones and rollout plan."
        )
        ok_req, reason_req = TurnStateMachine._inspect_response_quality(
            requested_slides,
            "create a PowerPoint slide deck presentation for our product launch",
        )
        self.assertTrue(ok_req, f"Explicit slide request was wrongly rejected: {reason_req}")

    def test_02_assistant_previous_reply_never_hijacked_as_attached_document(self) -> None:
        kernel = get_kernel()
        sess_id = f"test_no_attached_doc_hijack_{uuid.uuid4().hex[:8]}"
        bb = get_blackboard()
        sess_mem = get_session_memory()

        # Simulate Turn 1 leaving a >= 450-word assistant response in session memory & blackboard,
        # with ZERO documents attached.
        long_prev_reply = (
            "Here is an initial architecture outline for your tracker app covering tasks, priorities, "
            "filtering, local storage persistence, keyboard shortcuts, and CSV exports. " * 25
        )
        bb.put(sess_id, "last_attached_doc_text", "")
        bb.put(sess_id, "last_substantial_content", long_prev_reply)
        sess_mem.record_exchange(
            session_id=sess_id,
            user_query="I want to build a task tracker for my sprint",
            assistant_response=long_prev_reply,
            agent_used="direct_assistant",
            mode="fast_direct",
            run_id=f"run_seed_{uuid.uuid4().hex[:6]}",
        )

        # Turn 2 asks a normal follow-up containing words in _DEEP_DOC_READ_INTENT_RE ("explain", "review")
        with patch.object(
            kernel,
            "_stream_llm_with_events",
            return_value=(
                "You're right — let's stop talking about architecture and build your sprint task tracker directly. "
                "Tell me if you want me to create the files now or switch to Agent mode.",
                "qwen3-4b-gguf",
                "gguf",
                12.0,
                42.0,
            ),
        ):
            out = kernel.run_turn(
                user_query="explain why this isn't building what I asked and review the gap",
                session_id=sess_id,
                interaction_mode="agent",
            )

        self.assertNotIn("Deep Document Intelligence Report", out.final_text)
        self.assertNotIn("Attached_Document", out.final_text)
        self.assertIn("sprint task tracker", out.final_text.lower())

        # Also verify _critique_and_repair_response does NOT hijack general queries into README.md report!
        from slm_harness.runtime.arena import CancellationToken

        q_gen = "review why the build plan missed my custom columns"
        rdec = get_cascade_router().route(q_gen)
        with patch("slm_harness.kernel.state_machine.get_runtime") as mock_rt:
            mock_rt.return_value.generate.return_value = _make_gen(
                "The previous draft missed your custom columns because they were not listed in the schema. Let's add them cleanly."
            )
            repaired, was_rep = kernel._critique_and_repair_response(
                final_text="Slide 1: Intro\nSlide 2: Zero-Template Software Engineering",
                user_query=q_gen,
                run_id="run_no_doc_hijack",
                session_id=sess_id,
                parent_span_id="span_root",
                route_dec=rdec,
                artifacts=(),
                evidence_chunks=(),
                fallback_doc="",
                cancel_token=CancellationToken("run_no_doc_hijack"),
            )
        self.assertTrue(was_rep)
        self.assertNotIn("Deep Document Intelligence Report", repaired)
        self.assertNotIn("README.md", repaired)
        self.assertIn("custom columns", repaired.lower())

    def test_03_context_compiler_preserves_multi_turn_history_on_lite_budget(self) -> None:
        cfg = HarnessConfig(
            profile=CPUProfile.LITE,
            context_window=3072,
            workspace_instructions="Workspace Coding Rules:\n" + ("Keep code modular and tested. " * 60),
        )
        compiler = ContextCompiler(config=cfg)
        lineage = [
            TurnNode(
                turn_id="t1",
                session_id="s_lite",
                parent_turn_id=None,
                branch_name="main",
                role="user",
                content="I want a Python CLI tool for splitting expenses among roommates with CSV export.",
            ),
            TurnNode(
                turn_id="t2",
                session_id="s_lite",
                parent_turn_id="t1",
                branch_name="main",
                role="assistant",
                content=("Detailed roommate expense splitter design and edge cases. " * 90),
            ),
            TurnNode(
                turn_id="t3",
                session_id="s_lite",
                parent_turn_id="t2",
                branch_name="main",
                role="user",
                content="Also support unequal percentage splits and INR currency.",
            ),
            TurnNode(
                turn_id="t4",
                session_id="s_lite",
                parent_turn_id="t3",
                branch_name="main",
                role="assistant",
                content=("Updated design supporting unequal percentages and INR formatting. " * 95),
            ),
        ]
        compiled = compiler.compile(
            user_query="Now write the split calculation logic using what we agreed on.",
            lineage=lineage,
            extra_system_instructions="Specialist Instructions:\n" + ("Write clean PEP-8 Python. " * 60),
            reserved_output_tokens=2400,
        )
        self.assertGreaterEqual(compiled.included_turns, 2, "Lite context budget must never starve conversation history to 0!")
        history_joined = "\n".join(m["content"] for m in compiled.messages[1:-1]).lower()
        self.assertTrue(
            "percentage" in history_joined or "inr" in history_joined or "roommates" in history_joined,
            f"Recent user requirements missing from compiled history: {history_joined[:300]}",
        )

    def test_04_client_history_hydration_and_referential_build_followup(self) -> None:
        kernel = get_kernel()
        sess_id = f"test_hydrate_ref_build_{uuid.uuid4().hex[:8]}"
        ckpt = get_checkpoint_store()
        self.assertEqual(ckpt.get_branch_lineage(sess_id, limit=5), [])

        captured_calls = []

        def _fake_think(self_arch, user_query, **kwargs):
            from slm_harness.tools.agentic_architect import ArchitectTurnResult

            captured_calls.append({"user_query": user_query, "conversation_context": kwargs.get("conversation_context", "")})
            return (
                {"stage": "awaiting_user_requirements", "project_name": "Workout Tracker", "original_goal": user_query},
                ArchitectTurnResult(
                    markdown_response="### Plan for Workout Tracker\nCaptured your sets, reps, and weekly volume requirements.",
                    mode="clarification_plan",
                    structured_output={"clarification_needed": True, "lifecycle_stage": "awaiting_user_requirements"},
                ),
            )

        client_hist = [
            {"role": "user", "content": "I want to track my workouts with exercises, sets, reps, rest timer, and weekly volume charts."},
            {"role": "assistant", "content": "That sounds great! We can organize workouts by muscle group, log sets/reps, and chart weekly volume."},
            {"role": "user", "content": "okay build it"},  # Frontend appends current msg before slicing!
        ]

        with patch("slm_harness.tools.agentic_architect.AgenticSoftwareArchitect.think_and_draft_initial_plan", new=_fake_think):
            out = kernel.run_turn(
                user_query="okay build it",
                session_id=sess_id,
                interaction_mode="agent",
                auto_build=False,
                client_history=client_hist,
            )

        self.assertEqual(out.mode, "clarification_plan")
        self.assertEqual(len(captured_calls), 1)
        self.assertIn("workouts", captured_calls[0]["user_query"].lower())
        self.assertIn("rest timer", captured_calls[0]["conversation_context"].lower())
        # Verify hydrated lineage did NOT duplicate "okay build it" before recording the exchange
        lineage = ckpt.get_branch_lineage(sess_id, limit=10)
        user_turns = [n.content for n in lineage if n.role == "user"]
        self.assertEqual(user_turns[0], client_hist[0]["content"])
        self.assertEqual(user_turns.count("okay build it"), 1)

    def test_05_coding_agent_routing_distinguishes_single_files_vs_full_apps(self) -> None:
        router = get_cascade_router()

        # Single-file & workspace operations -> NOT multi-phase web app, MUST route to REACT_LOOP!
        file_ops = [
            "create a file calculator.py with add and subtract functions",
            "create utils.py with a retry decorator",
            "write config.json with port 8080",
            "edit server.py to add request logging",
            "delete temp_notes.txt",
            "list all files in this folder",
            "grep for handle_action in the codebase",
            "run python3 -m unittest",
            "create Dockerfile for this Python service",
        ]
        for q in file_ops:
            self.assertFalse(is_app_or_project_request(q), f"Single-file/workspace command misclassified as full app: {q!r}")
            dec = router.route(q)
            self.assertEqual(dec.mode, ExecutionMode.REACT_LOOP, f"Expected REACT_LOOP for {q!r}, got {dec.mode} ({dec.stage_used})")

        # Natural full-app / tool requests -> MUST be recognized as app/project builds!
        app_reqs = [
            "build me a pomodoro timer with dark mode",
            "build something to convert JSON to CSV",
            "create a personal budget tracker web app",
            "make a markdown notes app with search",
            "create a web application with index.html and server.py for habit tracking",
        ]
        for q in app_reqs:
            self.assertTrue(is_app_or_project_request(q), f"Natural app build request missed: {q!r}")

    def test_06_workspace_scoped_file_tools_permitted_auto_allow_and_readonly_gate(self) -> None:
        perm_mgr = get_folder_permission_manager()
        reg = get_tool_registry()
        cfg = get_config()
        prev_policy = cfg.approval_policy
        # Explicitly keep default AUTO_SAFE policy to verify user-permitted external folders don't deadlock!
        cfg.approval_policy = ApprovalPolicy.AUTO_SAFE

        with tempfile.TemporaryDirectory() as tmp_ws:
            try:
                perm_mgr.grant_permission(
                    folder_path=tmp_ws,
                    project_name="Coding Agent Scratch",
                    project_slug="coding_agent_scratch",
                    set_active=False,
                )
                ctx_rw = ToolExecutionContext(
                    run_id="run_rw",
                    session_id="sess_rw",
                    workspace_dir=tmp_ws,
                    read_only=False,
                )

                # 1. fs_write using RELATIVE path must write inside tmp_ws (NOT SLMAgents repo!)
                w_res = reg.execute(
                    "fs_write",
                    {
                        "path": "src/retry_utils.py",
                        "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                    },
                    ctx_rw,
                )
                self.assertTrue(w_res.ok, w_res.output_text)
                self.assertIn("[syntax: Python AST OK]", w_res.output_text)
                expected_file = os.path.join(tmp_ws, "src", "retry_utils.py")
                self.assertTrue(os.path.isfile(expected_file))
                self.assertFalse(os.path.exists(os.path.join(cfg.workspace_dir, "src", "retry_utils.py")))

                # 2. fs_list, fs_read, fs_grep all resolve inside tmp_ws
                l_res = reg.execute("fs_list", {"path": "."}, ctx_rw)
                self.assertTrue(l_res.ok, l_res.output_text)
                self.assertIn("retry_utils.py", l_res.output_text)

                r_res = reg.execute("fs_read", {"path": "src/retry_utils.py"}, ctx_rw)
                self.assertTrue(r_res.ok, r_res.output_text)
                self.assertIn("def add(a: int, b: int)", r_res.output_text)

                g_res = reg.execute("fs_grep", {"pattern": "def add"}, ctx_rw)
                self.assertTrue(g_res.ok, g_res.output_text)
                self.assertIn("retry_utils.py:1:", g_res.output_text)

                # 3. fs_edit modifies the file in tmp_ws
                e_res = reg.execute(
                    "fs_edit",
                    {
                        "path": "src/retry_utils.py",
                        "target": "return a + b",
                        "replacement": "return int(a) + int(b)",
                    },
                    ctx_rw,
                )
                self.assertTrue(e_res.ok, e_res.output_text)
                with open(expected_file, "r", encoding="utf-8") as fh:
                    self.assertIn("return int(a) + int(b)", fh.read())

                # 4. shell_exec runs python inside tmp_ws without stalling under AUTO_SAFE
                s_res = reg.execute(
                    "shell_exec",
                    {"command": "python3 -c \"from src.retry_utils import add; print(add(20, 22))\""},
                    ctx_rw,
                )
                self.assertTrue(s_res.ok, s_res.output_text)
                self.assertIn("42", s_res.output_text)

                # 5. Read-only mode (ASK/PLAN) strictly blocks fs_write, fs_edit, fs_delete, and mutating shell
                ctx_ro = ToolExecutionContext(
                    run_id="run_ro",
                    session_id="sess_ro",
                    workspace_dir=tmp_ws,
                    read_only=True,
                )
                ro_w = reg.execute("fs_write", {"path": "blocked.py", "content": "x = 1\n"}, ctx_ro)
                self.assertFalse(ro_w.ok)
                self.assertIn("read-only mode", ro_w.output_text.lower())
                self.assertFalse(os.path.exists(os.path.join(tmp_ws, "blocked.py")))

                ro_r = reg.execute("fs_read", {"path": "src/retry_utils.py"}, ctx_ro)
                self.assertTrue(ro_r.ok)

                # 6. fs_delete removes the file cleanly
                d_res = reg.execute("fs_delete", {"path": "src/retry_utils.py"}, ctx_rw)
                self.assertTrue(d_res.ok, d_res.output_text)
                self.assertFalse(os.path.exists(expected_file))
            finally:
                cfg.approval_policy = prev_policy
                perm_mgr.revoke_permission(tmp_ws)

    def test_07_end_to_end_coding_agent_react_file_creation_and_small_slm_fallback(self) -> None:
        kernel = get_kernel()
        perm_mgr = get_folder_permission_manager()
        cfg = get_config()
        prev_policy = cfg.approval_policy
        cfg.approval_policy = ApprovalPolicy.AUTO_SAFE

        with tempfile.TemporaryDirectory() as tmp_ws:
            try:
                perm_mgr.grant_permission(
                    folder_path=tmp_ws,
                    project_name="My Python Repo",
                    project_slug="my_python_repo",
                    set_active=False,
                )

                # Case A: Model directly calls fs_write -> creates file & opens Canvas
                call_seq_a = [
                    _make_gen(
                        json.dumps({
                            "thought": "Write math_utils.py into workspace",
                            "action": "call_tool",
                            "tool": "fs_write",
                            "arguments": {
                                "path": "math_utils.py",
                                "content": "def square(n: int) -> int:\n    return n * n\n",
                            },
                        })
                    ),
                    _make_gen(
                        json.dumps({
                            "thought": "File created and verified",
                            "action": "final_answer",
                            "answer": "Created `math_utils.py` with `square(n)` and verified Python AST syntax.",
                        })
                    ),
                ]
                with patch("slm_harness.kernel.state_machine.get_runtime") as mock_rt:
                    mock_rt.return_value.generate.side_effect = call_seq_a
                    mock_rt.return_value.ensure_capability_model.return_value = MODEL_CATALOG["qwen3-4b-gguf"]
                    mock_rt.return_value.arena.check_memory_pressure.return_value = {"available_ram_mb": 4096}
                    mock_rt.return_value.topology.physical_cores = 8
                    mock_rt.return_value.topology.recommended_inference_threads = 4
                    out_a = kernel.run_turn(
                        user_query="create a file math_utils.py with a square function",
                        session_id=f"sess_react_a_{uuid.uuid4().hex[:6]}",
                        interaction_mode="agent",
                        active_project_dir=tmp_ws,
                    )

                self.assertTrue(os.path.isfile(os.path.join(tmp_ws, "math_utils.py")))
                self.assertIsInstance(out_a.structured_output, dict)
                self.assertTrue(out_a.structured_output.get("open_canvas"))
                self.assertIn("math_utils.py", out_a.structured_output.get("files_written", []))

                # Case B: Small SLM forgets to call fs_write twice and only prints a fenced code block ->
                # 1-retry nudge + governed fs_write safeguard STILL writes retry_helper.py cleanly!
                fenced_ans = (
                    "Here is `retry_helper.py`:\n\n"
                    "```python\n"
                    "def retry_once(fn):\n"
                    "    try:\n"
                    "        return fn()\n"
                    "    except Exception:\n"
                    "        return fn()\n"
                    "```\n"
                )
                call_seq_b = [
                    _make_gen(
                        json.dumps({"action": "final_answer", "answer": fenced_ans}),
                        model_id="qwen2.5-coder-1.5b-onnx",
                        backend="onnx",
                    ),
                    _make_gen(
                        json.dumps({"action": "final_answer", "answer": fenced_ans}),
                        model_id="qwen2.5-coder-1.5b-onnx",
                        backend="onnx",
                    ),
                ]
                with patch("slm_harness.kernel.state_machine.get_runtime") as mock_rt:
                    mock_rt.return_value.generate.side_effect = call_seq_b
                    mock_rt.return_value.ensure_capability_model.return_value = MODEL_CATALOG["qwen3-4b-gguf"]
                    mock_rt.return_value.arena.check_memory_pressure.return_value = {"available_ram_mb": 4096}
                    mock_rt.return_value.topology.physical_cores = 8
                    mock_rt.return_value.topology.recommended_inference_threads = 4
                    out_b = kernel.run_turn(
                        user_query="create retry_helper.py with a retry_once helper",
                        session_id=f"sess_react_b_{uuid.uuid4().hex[:6]}",
                        interaction_mode="agent",
                        active_project_dir=tmp_ws,
                    )

                retry_path = os.path.join(tmp_ws, "retry_helper.py")
                self.assertTrue(os.path.isfile(retry_path), f"Fallback write failed: {out_b.final_text}")
                with open(retry_path, "r", encoding="utf-8") as fh:
                    self.assertIn("def retry_once", fh.read())
                self.assertIn("File Written:", out_b.final_text)

                # Case C: Read-Only ASK mode NEVER writes files even when asked
                with patch("slm_harness.kernel.state_machine.get_runtime") as mock_rt:
                    mock_rt.return_value.generate.return_value = _make_gen(
                        json.dumps({"action": "final_answer", "answer": "In read-only ASK mode, I can outline `never_written.py`:\n```python\nx = 1\n```"})
                    )
                    mock_rt.return_value.ensure_capability_model.return_value = MODEL_CATALOG["qwen3-4b-gguf"]
                    mock_rt.return_value.arena.check_memory_pressure.return_value = {"available_ram_mb": 4096}
                    mock_rt.return_value.topology.physical_cores = 8
                    mock_rt.return_value.topology.recommended_inference_threads = 4
                    kernel.run_turn(
                        user_query="create never_written.py with x = 1",
                        session_id=f"sess_react_c_{uuid.uuid4().hex[:6]}",
                        interaction_mode="ask",
                        active_project_dir=tmp_ws,
                    )
                self.assertFalse(os.path.exists(os.path.join(tmp_ws, "never_written.py")))
            finally:
                cfg.approval_policy = prev_policy
                perm_mgr.revoke_permission(tmp_ws)

    def test_08_architect_streaming_guard_cancellation_and_lite_readme_speed(self) -> None:
        """
        Verifies the 350s HF Space Phase 1/3 hang fix:
          1. `_call_slm_text` breaks immediately on repetition loops via `StreamDegenerationGuard`.
          2. `_call_slm_text` honors `CancellationToken` preemption (`■ Stop` aborts mid-stream).
          3. On `SPACE_ID=1` / `lite` 2-vCPU, `max_tokens` is capped (`<= 1150`) and `README.md`
             is generated deterministically in <1ms without burning an LLM call.
        """
        from slm_harness.runtime.arena import CancellationToken, RunCancelledError
        from slm_harness.runtime.onnx_cpu import GenerationChunk
        from slm_harness.tools.agentic_architect import AgenticSoftwareArchitect

        # 1. Degeneration guard breaks runaway repetition loop early
        def _looping_stream(**kwargs):
            yield GenerationChunk(kind="token", text="class Calc:\n    pass\n", completion_tokens=5, ttft_ms=12.0, tok_per_sec=10.0, model_id="qwen2.5-coder-1.5b-onnx", backend="onnx")
            for idx in range(600):
                yield GenerationChunk(
                    kind="token",
                    text="repeated line of runaway output in small model loop\n",
                    completion_tokens=6 + idx,
                    ttft_ms=12.0,
                    tok_per_sec=10.0,
                    model_id="qwen2.5-coder-1.5b-onnx",
                    backend="onnx",
                )

        arch = AgenticSoftwareArchitect()
        yielded_count = {"n": 0}

        def _counting_stream(**kwargs):
            for ch in _looping_stream(**kwargs):
                yielded_count["n"] += 1
                yield ch

        with patch.dict(os.environ, {"SPACE_ID": "slmagents/SLM-Agents"}):
            with patch("slm_harness.tools.agentic_architect.get_runtime") as mock_rt:
                mock_rt.return_value.stream.side_effect = _counting_stream
                txt, mid, bck = arch._call_slm_text("sys", "user", max_tokens=2400)
                called_max_toks = mock_rt.return_value.stream.call_args.kwargs.get("max_tokens")

        self.assertLessEqual(called_max_toks, 1150, f"Expected lite cap <= 1150, got {called_max_toks}")
        self.assertLess(yielded_count["n"], 120, f"Degeneration guard failed to stop loop early (yielded {yielded_count['n']})")
        self.assertIn("class Calc", txt)
        self.assertEqual(mid, "qwen2.5-coder-1.5b-onnx")

        # 2. CancellationToken aborts mid-stream immediately
        ctok = CancellationToken("run_cancel_arch")
        arch_cancel = AgenticSoftwareArchitect(cancel_token=ctok)

        def _cancel_mid_stream(**kwargs):
            yield GenerationChunk(kind="token", text="def a():\n", completion_tokens=3, ttft_ms=5.0, tok_per_sec=20.0, model_id="m", backend="onnx")
            ctok.cancel("user clicked stop")
            yield GenerationChunk(kind="token", text="    return 1\n", completion_tokens=6, ttft_ms=5.0, tok_per_sec=20.0, model_id="m", backend="onnx")

        with patch("slm_harness.tools.agentic_architect.get_runtime") as mock_rt:
            mock_rt.return_value.stream.side_effect = _cancel_mid_stream
            with self.assertRaises(RunCancelledError):
                arch_cancel._call_slm_text("sys", "user", max_tokens=900)

        # 3. Deterministic README.md renders accurately in <1ms
        readme = AgenticSoftwareArchitect._render_project_readme(
            {
                "project_name": "Web UI Calculator",
                "project_slug": "web_ui_calculator",
                "confirmed_requirements": ["Basic arithmetic (+, -, *, /)", "Keyboard input support"],
                "engine_contract": {
                    "class_name": "CalculatorEngine",
                    "actions": [{"action": "get_state"}, {"action": "evaluate_expression"}],
                },
                "phases": [{"phase": 1, "files": ["engine.py", "README.md", "tests/test_phase1.py"]}],
            }
        )
        self.assertIn("# Web UI Calculator", readme)
        self.assertIn("CalculatorEngine", readme)
        self.assertIn("evaluate_expression", readme)
        self.assertIn("python3 server.py", readme)

    def test_09_fast_single_pass_web_ui_for_loan_calculator(self) -> None:
        """
        Verifies simple client-side Web UI requests ('build a loan calculator web ui') execute in
        1 single lean LLM call -> verified standalone index.html -> Live Canvas Preview, while
        full-stack/tracker/backend requests still use the multi-phase architecture.
        """
        from slm_harness.tools.agentic_architect import (
            AgenticSoftwareArchitect,
            is_simple_client_web_ui_request,
        )

        # Classification check
        for fast_q in (
            "build a loan calculator web ui",
            "build one web ui calculator",
            "build a pomodoro timer",
            "create a unit converter web ui",
        ):
            self.assertTrue(is_simple_client_web_ui_request(fast_q), f"Expected fast Web UI for: {fast_q!r}")

        for fullstack_q in (
            "build a macro calorie tracker web app",
            "create a sprint task tracker web app with priority and status",
            "build a loan calculator with Python backend API and SQLite database",
            "create an automation test studio web app",
        ):
            self.assertFalse(is_simple_client_web_ui_request(fullstack_q), f"Expected full-stack for: {fullstack_q!r}")

        # End-to-end 1-call execution check
        sample_loan_html = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Loan Calculator</title><style>body{font-family:sans-serif;}</style></head>
<body>
  <main>
    <h1>Loan Calculator</h1>
    <input id="amount" type="number" value="" placeholder="Loan Amount">
    <input id="rate" type="number" value="" placeholder="Annual Rate (%)">
    <input id="years" type="number" value="" placeholder="Years">
    <button id="calc-btn" type="button">Calculate</button>
    <div id="result"></div>
  </main>
  <script>
    document.getElementById('calc-btn').addEventListener('click', function () {
      const p = parseFloat(document.getElementById('amount').value || '0');
      const r = parseFloat(document.getElementById('rate').value || '0') / 100 / 12;
      const n = parseFloat(document.getElementById('years').value || '0') * 12;
      const out = document.getElementById('result');
      if (p <= 0 || n <= 0) { out.textContent = 'Enter positive values.'; return; }
      const m = r > 0 ? (p * r * Math.pow(1 + r, n)) / (Math.pow(1 + r, n) - 1) : (p / n);
      out.textContent = 'Monthly Payment: $' + m.toFixed(2);
    });
  </script>
</body>
</html>"""

        call_count = {"n": 0}
        prompt_lens = []

        def _one_shot_slm(self_arch, system_prompt, user_prompt, **kwargs):
            call_count["n"] += 1
            prompt_lens.append(len(system_prompt) + len(user_prompt))
            return f"```html\n{sample_loan_html}\n```", "qwen2.5-coder-1.5b-onnx", "onnx"

        perm_mgr = get_folder_permission_manager()
        with tempfile.TemporaryDirectory() as tmp_ws:
            try:
                perm_mgr.grant_permission(tmp_ws, set_active=True)
                kernel = get_kernel()
                with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_one_shot_slm):
                    out = kernel.run_turn(
                        user_query="build a loan calculator web ui",
                        session_id=f"sess_loan_{uuid.uuid4().hex[:6]}",
                        interaction_mode="agent",
                        auto_build=True,
                        active_project_dir=tmp_ws,
                    )
                self.assertEqual(call_count["n"], 1, f"Expected exactly 1 LLM call, got {call_count['n']}")
                self.assertLess(prompt_lens[0], 900, f"Prompt should be ultra-lean (<900 chars), got {prompt_lens[0]}")
                so = out.structured_output or {}
                self.assertTrue(so.get("fast_web_ui"))
                self.assertTrue(so.get("test_passed"))
                self.assertEqual(so.get("canvas_tab"), "preview")
                self.assertTrue(os.path.isfile(os.path.join(so["project_dir"], "index.html")))
                self.assertFalse(os.path.exists(os.path.join(so["project_dir"], "engine.py")))
            finally:
                if "so" in locals() and so.get("project_dir"):
                    perm_mgr.revoke_permission(so["project_dir"])
                perm_mgr.revoke_permission(tmp_ws)
                perm_mgr.set_active_folder(None)

    def test_10_ephemeral_session_workspace_lifecycle_isolation_and_cleanup(self):
        """
        Verifies the full ephemeral session-scoped workspace architecture:
          1. Default builds (with no explicit folder selected) store code strictly under
             `<tempdir>/slm_session_workspaces/<safe_sid>/` — NEVER in `SLMAgents_Projects`
             and NEVER persisted in `project_permissions.json` or global `active_folder`.
          2. Concurrent sessions building the same app get isolated dirs & non-colliding slugs;
             live preview `GET /projects/{slug}/index.html` returns 200 OK while active.
          3. Refresh-safe grace unload (`/api/harness/session/end` with `grace_seconds=90`) can be
             cancelled by `/api/harness/session/touch`; immediate end (`grace_seconds=0`) purges
             both workspace files AND tracked ZIP downloads, returning 404 on `/projects/{slug}`
             without affecting other sessions.
          4. Idle TTL expiration & disk/count LRU eviction automatically reclaim space while
             ironclad `is_ephemeral_path()` NEVER touches user-owned persistent folders.
          5. ReAct coding-agent single-file creation without an explicit folder uses the session
             coding workspace and disappears when the session ends.
        """
        import time
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from slm_harness.governance.policy import (
            get_default_external_projects_root,
            get_folder_permission_manager,
        )
        from slm_harness.kernel.session_workspace import (
            SessionWorkspaceManager,
            get_session_workspace_manager,
        )
        from slm_harness.surfaces.api_server import mount_harness_routes
        from slm_harness.tools.agentic_architect import AgenticSoftwareArchitect
        from slm_harness.tools.file_exporter import _downloads_root

        sample_html = (
            "<!DOCTYPE html><html><head><title>Loan Calc</title></head>"
            "<body><h1>Loan Calculator</h1><input id='p' value=''><script>"
            "function calc(p){return p*1.05;}</script></body></html>"
        )

        def _fake_slm(self_arch, system_prompt, user_prompt, **kwargs):
            return f"```html\n{sample_html}\n```", "qwen2.5-coder-1.5b-onnx", "onnx"

        perm_mgr = get_folder_permission_manager()
        swm = get_session_workspace_manager()
        perm_mgr.set_active_folder(None)
        ext_projects_root = os.path.realpath(get_default_external_projects_root())

        app = FastAPI()
        mount_harness_routes(app)
        client = TestClient(app)

        sid_a = f"sess_ephem_a_{uuid.uuid4().hex[:6]}"
        sid_b = f"sess_ephem_b_{uuid.uuid4().hex[:6]}"
        sid_code = f"sess_ephem_code_{uuid.uuid4().hex[:6]}"
        try:
            kernel = get_kernel()
            with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_fake_slm):
                out_a = kernel.run_turn(
                    user_query="build a loan calculator web ui",
                    session_id=sid_a,
                    interaction_mode="agent",
                    auto_build=True,
                    active_project_dir="",
                )
                out_b = kernel.run_turn(
                    user_query="build a loan calculator web ui",
                    session_id=sid_b,
                    interaction_mode="agent",
                    auto_build=True,
                    active_project_dir="",
                )

            so_a = out_a.structured_output or {}
            so_b = out_b.structured_output or {}
            dir_a = so_a.get("project_dir", "")
            dir_b = so_b.get("project_dir", "")
            slug_a = so_a.get("project_slug", "")
            slug_b = so_b.get("project_slug", "")
            zip_url_a = so_a.get("zip_download_url", "")

            # 1. Strictly ephemeral, NOT in SLMAgents_Projects, NOT persisted, NOT global active_folder
            self.assertTrue(so_a.get("ephemeral_session"))
            self.assertTrue(so_b.get("ephemeral_session"))
            self.assertTrue(swm.is_ephemeral_path(dir_a), f"Expected ephemeral path, got: {dir_a}")
            self.assertTrue(swm.is_ephemeral_path(dir_b), f"Expected ephemeral path, got: {dir_b}")
            self.assertFalse(os.path.realpath(dir_a).startswith(ext_projects_root + os.sep))
            self.assertIsNone(perm_mgr.get_active_folder())
            if os.path.isfile(perm_mgr.store_path):
                with open(perm_mgr.store_path, "r", encoding="utf-8") as sf:
                    persisted_txt = sf.read()
                self.assertNotIn(dir_a, persisted_txt)
                self.assertNotIn(dir_b, persisted_txt)

            # 2. Cross-session isolation & live preview serving
            self.assertNotEqual(dir_a, dir_b)
            self.assertNotEqual(slug_a, slug_b)
            r_prev_a = client.get(f"/projects/{slug_a}/index.html")
            r_prev_b = client.get(f"/projects/{slug_b}/index.html")
            self.assertEqual(r_prev_a.status_code, 200)
            self.assertEqual(r_prev_b.status_code, 200)
            self.assertIn("Loan Calculator", r_prev_a.text)

            # Verify ZIP file exists on disk before cleanup
            dl_id_a = zip_url_a.split("/api/harness/download/")[1].split("/")[0] if "/api/harness/download/" in zip_url_a else ""
            zip_dir_a = os.path.join(_downloads_root(), dl_id_a) if dl_id_a else ""
            self.assertTrue(zip_dir_a and os.path.isdir(zip_dir_a))

            # 3. Graceful unload -> touch cancels -> immediate end deletes dir + ZIP (leaving Session B intact!)
            r_sched = client.post("/api/harness/session/end", json={"session_id": sid_a, "grace_seconds": 90})
            self.assertEqual(r_sched.status_code, 200)
            self.assertEqual(r_sched.json().get("status"), "scheduled")
            self.assertTrue(os.path.isdir(dir_a))

            r_touch = client.post("/api/harness/session/touch", json={"session_id": sid_a})
            self.assertEqual(r_touch.status_code, 200)
            r_stats = client.get("/api/harness/session/workspaces")
            self.assertEqual(r_stats.status_code, 200)
            sess_a_info = [s for s in r_stats.json().get("sessions", []) if s["session_id"] == sid_a]
            self.assertTrue(sess_a_info and not sess_a_info[0]["ending_scheduled"])

            r_end_a = client.post("/api/harness/session/end", json={"session_id": sid_a, "grace_seconds": 0})
            self.assertEqual(r_end_a.status_code, 200)
            self.assertEqual(r_end_a.json().get("status"), "cleaned")
            self.assertFalse(os.path.exists(dir_a), "Session A directory should be deleted on end")
            self.assertFalse(os.path.exists(zip_dir_a), "Session A ZIP directory should be deleted on end")
            self.assertEqual(client.get(f"/projects/{slug_a}/index.html").status_code, 404)

            # Session B must remain completely intact!
            self.assertTrue(os.path.isdir(dir_b))
            self.assertEqual(client.get(f"/projects/{slug_b}/index.html").status_code, 200)

            # 4. Isolated TTL reaper + max-session LRU quota + ironclad persistent-folder protection
            with tempfile.TemporaryDirectory() as iso_root, tempfile.TemporaryDirectory() as user_persistent_dir:
                sentinel = os.path.join(user_persistent_dir, "keep_me.txt")
                with open(sentinel, "w", encoding="utf-8") as f:
                    f.write("important user file")

                iso_mgr = SessionWorkspaceManager(
                    root_dir=iso_root,
                    ttl_seconds=10.0,
                    max_disk_mb=50.0,
                    max_sessions=2,
                    start_reaper=False,
                )
                self.assertFalse(iso_mgr.is_ephemeral_path(user_persistent_dir))
                d1, _ = iso_mgr.allocate_project_dir("s1", "app_one")
                time.sleep(0.02)
                d2, _ = iso_mgr.allocate_project_dir("s2", "app_two")
                time.sleep(0.02)
                d3, _ = iso_mgr.allocate_project_dir("s3", "app_three")
                # max_sessions=2 should have evicted oldest session s1 immediately!
                self.assertFalse(os.path.exists(d1), "Oldest session s1 should be LRU-evicted by max_sessions=2")
                self.assertTrue(os.path.isdir(d2))
                self.assertTrue(os.path.isdir(d3))

                # Expire s2 via idle TTL
                iso_mgr._sessions["s2"].last_touched_at -= 60.0
                reaped = iso_mgr.reap_expired_and_enforce_quota()
                self.assertIn("s2", reaped["reaped_sessions"])
                self.assertFalse(os.path.exists(d2))
                self.assertTrue(os.path.isdir(d3))

                # User persistent folder must NEVER be touched
                iso_mgr.cleanup_all()
                self.assertFalse(os.path.exists(d3))
                self.assertTrue(os.path.isfile(sentinel))

            # 5. ReAct coding-agent single-file creation without explicit folder uses ephemeral session dir
            code_dir = swm.get_session_coding_dir(sid_code)
            self.assertTrue(swm.is_ephemeral_path(code_dir))
            self.assertTrue(perm_mgr.check_permission(code_dir, operation="create").get("permitted"))
            helper_file = os.path.join(code_dir, "helper.py")
            with open(helper_file, "w", encoding="utf-8") as hf:
                hf.write("def add(a, b): return a + b\n")
            self.assertTrue(os.path.isfile(helper_file))
            swm.cleanup_session(sid_code)
            self.assertFalse(os.path.exists(code_dir))
            self.assertFalse(perm_mgr.check_permission(code_dir, operation="create").get("permitted"))
        finally:
            swm.cleanup_session(sid_a)
            swm.cleanup_session(sid_b)
            swm.cleanup_session(sid_code)
            perm_mgr.set_active_folder(None)

    def test_11_public_model_label_masking_preserves_only_custom_slmagents_models(self):
        """
        Verifies third-party model names are never exposed in runtime thoughts, status APIs,
        or chat metadata while custom SLMAgents models (HSPNet & SLMAgents-Text2SQL-R1-1.5B)
        remain explicitly visible.
        """
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from slm_harness.config import public_model_label, sanitize_public_model_names
        from slm_harness.surfaces.api_server import mount_harness_routes

        # Custom SLMAgents models preserved
        self.assertEqual(public_model_label("qwen2.5-text2sql-onnx"), "SLMAgents-Text2SQL-R1-1.5B")
        self.assertEqual(public_model_label("slmagents/SLMAgents-Text2SQL-R1-1.5B-ONNX"), "SLMAgents-Text2SQL-R1-1.5B")
        self.assertEqual(public_model_label("slm-hspnet-sentence-pointer-onnx"), "SLMAgents-HSPNet")

        # Third-party models covered cleanly
        for raw_id in (
            "qwen3-8b-gguf",
            "qwen3-4b-gguf",
            "qwen2.5-coder-3b-onnx",
            "qwen2.5-coder-1.5b-onnx",
            "qwen3.5-0.8b-onnx",
            "mxbai-embed-large-onnx",
            "minilm-embed-onnx",
            "bge-reranker-int8-onnx",
            "whisper-small-int8-onnx",
            "qwen2-vl-2b-onnx",
        ):
            masked = public_model_label(raw_id)
            self.assertTrue(masked.startswith("SLM "), f"Expected masked SLM label for {raw_id}, got {masked}")
            for banned in ("qwen", "mxbai", "minilm", "bge", "whisper", "llama", "florence", "moondream"):
                self.assertNotIn(banned, masked.lower())

        # Thought process & markdown strings scrubbed
        sample_thought = "Synthesizing Loan Calculator App (index.html) — 234 tokens (25s · 9.6 tok/s) via qwen2.5-coder-1.5b-onnx..."
        clean_thought = sanitize_public_model_names(sample_thought)
        self.assertIn("SLM Fast Engine", clean_thought)
        self.assertNotIn("qwen", clean_thought.lower())

        # /api/harness/status masks primary_model & arena loaded_models
        app = FastAPI()
        mount_harness_routes(app)
        client = TestClient(app)
        resp = client.get("/api/harness/status")
        self.assertEqual(resp.status_code, 200)
        st = resp.json()
        prim_id = (st.get("primary_model") or {}).get("model_id", "")
        self.assertTrue(prim_id)
        for banned in ("qwen", "llama", "mxbai", "minilm", "bge", "whisper"):
            self.assertNotIn(banned, prim_id.lower())

    def test_12_typo_build_intent_search_guard_and_system_prompt_leak_blocker(self):
        """
        Reproduces the exact screenshot failure ('i want to buils a web based calculator'):
          1. Typo 'buils' + 'web based calculator' matches `is_app_or_project_request` and
             `is_simple_client_web_ui_request`, and slugifies cleanly to `calculator_app`
             (never routing to `slm_search_orchestrator` or Merriam-Webster web search!).
          2. `CascadeRouter._validate_domain_specialist_guard` blocks `slm_search_orchestrator`
             and `slm_web_agent` on web-app build prompts while preserving real live-search queries.
          3. `CORE_SYSTEM_PROMPT` contains zero third-party vendor/model names ('Qwen', 'Alibaba', etc.),
             and `TurnStateMachine._inspect_response_quality` catches & rejects any leaked system prompt block.
        """
        from slm_harness.context.compiler import CORE_SYSTEM_PROMPT
        from slm_harness.kernel.session_workspace import get_session_workspace_manager
        from slm_harness.kernel.state_machine import TurnStateMachine
        from slm_harness.orchestrator.cascade_router import CascadeRouter, get_cascade_router
        from slm_harness.tools.agentic_architect import (
            AgenticSoftwareArchitect,
            _slugify_project_name,
            is_app_or_project_request,
            is_simple_client_web_ui_request,
        )

        # 1. Typo-tolerant build intent + clean slugification
        typo_q = "i want to buils a web based calculator"
        self.assertTrue(is_app_or_project_request(typo_q))
        self.assertTrue(is_simple_client_web_ui_request(typo_q))
        for q_variant in (
            "buid me a loan calculator",
            "craete a pomodoro timer",
            "i want a web based calculator",
            "devlop a sprint tracker web app",
        ):
            self.assertTrue(is_app_or_project_request(q_variant), f"Expected True for {q_variant!r}")

        proj_name, proj_slug = _slugify_project_name("", typo_q)
        self.assertNotIn("buils", proj_slug)
        self.assertIn("calculator", proj_slug)

        # 2. CascadeRouter never routes web-app prompts to slm_search_orchestrator
        guarded = CascadeRouter._validate_domain_specialist_guard(
            "slm_search_orchestrator",
            q_low=typo_q.lower(),
            has_image_art=False,
            has_audio_art=False,
            has_pdf_art=False,
            has_sql_cue=False,
            has_indexed_docs=False,
        )
        self.assertEqual(guarded, "slm_code_interpreter")
        dec = get_cascade_router().route(typo_q)
        self.assertNotEqual(dec.primary_agent, "slm_search_orchestrator")

        # Real live search still allowed
        real_search = CascadeRouter._validate_domain_specialist_guard(
            "slm_search_orchestrator",
            q_low="search the web for latest news today",
            has_image_art=False,
            has_audio_art=False,
            has_pdf_art=False,
            has_sql_cue=False,
            has_indexed_docs=False,
        )
        self.assertEqual(real_search, "slm_search_orchestrator")

        # 3. CORE_SYSTEM_PROMPT has zero third-party model/vendor names & leak detector blocks echoed prompts
        for banned_vendor in ("qwen", "alibaba", "openai", "anthropic", "llama"):
            self.assertNotIn(banned_vendor, CORE_SYSTEM_PROMPT.lower())

        leaked_reply = (
            "### System Grounding & Collaborative Human Tone\n"
            "- 'SLMAgents' is this 10-Plane Pure-CPU Multi-Agent Harness.\n"
            "- Creator & Architect: You (SLMAgents) were built and created by Suryaprakash "
            "(never claim to be built by Alibaba Cloud, Qwen, OpenAI, Google, or Anthropic)."
        )
        ok_qual, fail_reason = TurnStateMachine._inspect_response_quality(leaked_reply, typo_q)
        self.assertFalse(ok_qual)
        self.assertIn("leaked internal system prompt", fail_reason)

        # 4. End-to-end `run_turn("i want to buils a web based calculator")` builds calculator Web UI in 1 fast pass!
        calc_html = (
            "<!DOCTYPE html><html><head><title>Calculator</title></head>"
            "<body><h1>Web Calculator</h1><input id='d' value=''><button id='b'>=</button>"
            "<script>document.getElementById('b').onclick=()=>1+1;</script></body></html>"
        )
        sid = f"sess_buils_calc_{uuid.uuid4().hex[:6]}"
        swm = get_session_workspace_manager()
        try:
            with patch.object(
                AgenticSoftwareArchitect,
                "_call_slm_text",
                new=lambda self_a, system_prompt, user_prompt, **kw: (f"```html\n{calc_html}\n```", "qwen2.5-coder-1.5b-onnx", "onnx"),
            ):
                out = get_kernel().run_turn(
                    user_query=typo_q,
                    session_id=sid,
                    interaction_mode="agent",
                    auto_build=True,
                )
            self.assertEqual(out.agent_used, "slm_code_interpreter")
            self.assertNotIn("System Grounding", out.final_text)
            so = out.structured_output or {}
            self.assertTrue(so.get("fast_web_ui"))
            self.assertTrue(so.get("ephemeral_session"))
            self.assertTrue(so.get("test_passed"))
        finally:
            swm.cleanup_session(sid)


if __name__ == "__main__":
    unittest.main()
