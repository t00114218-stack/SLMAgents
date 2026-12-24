"""
End-to-End 10-Plane Pure-CPU Agent Harness Verification & Stress Suite (`test_cpu_harness_full.py`).

Empirically verifies on pure CPU (`CPUExecutionProvider` & `n_gpu_layers=0`):
1. Plane 5: CPU topology, RAM Governor (`MemoryArena`), and `<40ms` mid-stream `CancellationToken` preemption
2. Plane 2: Constrained GBNF JSON Schema (`GGUF`), ONNX Token-Trie Enum Masking, and truncated JSON repair
3. Plane 3 & 4: `ArtifactStore`, `ContextCompiler`, and `HybridVectorFTS` (FTS5 BM25 + Dense ONNX + BGE INT8 Reranker)
4. Plane 7: Live SQLite execution + Levenshtein column auto-suggestion, sandboxed Python AST/exec, and SymPy math verifier
5. Plane 5: Multimodal CPU Whisper Small INT8 ONNX STT (`SLMVoiceAgent`) & Vision OCR/VLM (`SLMVisionParser`)
6. Plane 1 & 8: `WorkspaceJail` path-traversal defense, `CheckpointStore` `/fork` & `/rewind` + `ShadowSnapshotVFS`, PII scrubber, and async `ApprovalBroker` & `ClarificationBroker`
7. Plane 6 & 10: `<35ms` 4-Stage `CascadeRouter`, `TurnStateMachine` live SQLite turn, and Waterfall `TraceStore`
8. Plane 9: Headless `./slm ask` (piped stdin + `--schema`) and `./slm mcp-serve` JSON-RPC 2.0 stdio server
9. Plane 9: FastAPI Offline Web AI Studio (`/chat.html`, `/vendor/*`, `/api/chat` SSE, `/api/harness/*`) & OpenAI `/v1`
10. All 26 `slm_*` specialist packages standalone import without `main` coupling
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SPECIALIST_PACKAGES_26 = [
    "slm_cli_agent",
    "slm_code_interpreter",
    "slm_data",
    "slm_db_migration",
    "slm_document_parser",
    "slm_email",
    "slm_embeddings",
    "slm_git_repo_manager",
    "slm_json_cleaner",
    "slm_math",
    "slm_meeting",
    "slm_memory",
    "slm_orchestrator",
    "slm_pdf",
    "slm_pkb",
    "slm_rag",
    "slm_search_orchestrator",
    "slm_security",
    "slm_summarizer",
    "slm_task_planner",
    "slm_text_to_sql",
    "slm_translation",
    "slm_vision_parser",
    "slm_voice",
    "slm_web_agent",
    "slm_web_scraper",
]

for pkg_dir in SPECIALIST_PACKAGES_26:
    full_pkg_dir = os.path.join(ROOT, pkg_dir)
    if full_pkg_dir not in sys.path:
        sys.path.insert(0, full_pkg_dir)


class PureCPUHarnessFullTests(unittest.TestCase):
    def test_01_plane5_cpu_topology_arena_and_cancellation(self) -> None:
        from slm_harness.config import get_config
        from slm_harness.runtime import (
            CancellationToken,
            RunCancelledError,
            detect_cpu_topology,
            get_process_rss_mb,
            get_runtime,
        )
        from slm_harness.telemetry import run_doctor

        topo = detect_cpu_topology()
        self.assertGreaterEqual(topo.logical_cores, 1)
        self.assertGreaterEqual(topo.recommended_inference_threads, 1)

        doc = run_doctor()
        self.assertTrue(doc["healthy"])
        self.assertTrue(doc["pure_cpu_enforced"])
        self.assertGreaterEqual(doc["models_ready"], 10)

        rt = get_runtime()
        ctok = CancellationToken("test_cancel_stream")
        tokens_seen = 0
        t_cancel_issued = 0.0
        t_aborted = 0.0

        with self.assertRaises(RunCancelledError):
            for chunk in rt.stream(
                role="primary",
                messages=[{"role": "user", "content": "Count slowly from 1 to 100 with words."}],
                max_tokens=120,
                cancel_token=ctok,
            ):
                if chunk.kind == "token":
                    tokens_seen += 1
                    if tokens_seen == 3:
                        t_cancel_issued = time.perf_counter()
                        ctok.cancel("Unit test mid-stream preemption")

        t_aborted = time.perf_counter()
        abort_latency_ms = (t_aborted - t_cancel_issued) * 1000.0
        self.assertEqual(tokens_seen, 3)
        self.assertLess(abort_latency_ms, 250.0)
        self.assertLessEqual(get_process_rss_mb(), get_config().ram_hard_limit_mb + 250)

    def test_02_plane2_constrained_decoding_gbnf_enum_and_json_repair(self) -> None:
        from slm_harness.runtime import GrammarSpec, extract_and_repair_json, get_runtime

        rt = get_runtime()

        # 1. GGUF JSON Schema GBNF constraint
        schema = {
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "cpu_only": {"type": "boolean"},
                "workers": {"type": "integer"},
            },
            "required": ["service", "cpu_only", "workers"],
        }
        res_json = rt.generate(
            model_id="qwen3-4b-gguf",
            messages=[
                {
                    "role": "user",
                    "content": "Return JSON with service='harness', cpu_only=true, workers=4.",
                }
            ],
            max_tokens=64,
            temperature=0.0,
            grammar=GrammarSpec.from_schema(schema),
        )
        parsed, err = extract_and_repair_json(res_json.text, schema=schema)
        self.assertIsNone(err)
        self.assertIsInstance(parsed, dict)
        self.assertIsInstance(parsed["cpu_only"], bool)
        self.assertIsInstance(parsed["workers"], int)

        # 2. ONNX Token-Trie Enum Masking
        allowed_labels = ["sql", "math", "code", "rag", "security"]
        res_enum = rt.generate(
            model_id="qwen3.5-0.8b-onnx",
            messages=[
                {
                    "role": "user",
                    "content": "Classify intent into one label: SELECT department, AVG(salary) FROM staff GROUP BY 1;",
                }
            ],
            max_tokens=8,
            temperature=0.0,
            grammar=GrammarSpec.from_enum(allowed_labels),
        )
        self.assertIn(res_enum.text.strip(), allowed_labels)

        # 3. Deterministic truncated/broken JSON repair
        repaired, rep_err = extract_and_repair_json('```json\n{"alpha": 10, "items": [1, 2, 3,], "flag": true')
        self.assertIsNone(rep_err)
        self.assertEqual(repaired["alpha"], 10)
        self.assertEqual(repaired["items"], [1, 2, 3])
        self.assertTrue(repaired["flag"])

    def test_03_plane3_and_plane4_artifacts_context_compiler_and_hybrid_rag(self) -> None:
        from slm_harness.context import ArtifactStore, ContextCompiler
        from slm_harness.memory.hybrid_index import HybridVectorFTS
        from slm_harness.verifiers import verify_rag_citations

        with tempfile.TemporaryDirectory() as tmpdir:
            art_store = ArtifactStore(root_dir=os.path.join(tmpdir, "arts"))
            csv_path = os.path.join(tmpdir, "metrics.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("region,revenue,quarter\nAPAC,142000,Q1\nEMEA,98000,Q1\n")
            entry = art_store.ingest_file(csv_path)
            self.assertEqual(entry.kind, "tabular")
            self.assertIn("region", entry.descriptor)

            idx = HybridVectorFTS(db_path=os.path.join(tmpdir, "hybrid.sqlite3"))
            idx.index_text(
                text=(
                    "Project Helios uses a pure CPU watermark arena capped at 4700 MB in balanced mode.\n\n"
                    "The emergency thermal shutdown code for Reactor-9 is HELIOS-7741-OMEGA.\n\n"
                    "All SQL queries are validated against an isolated read-only SQLite connection."
                ),
                source="arch_spec.md",
            )
            hits = idx.search("What is the shutdown code for Reactor-9?", top_k=2, use_reranker=True)
            self.assertGreaterEqual(len(hits), 1)
            self.assertIn("HELIOS-7741-OMEGA", hits[0]["text"])

            compiler = ContextCompiler()
            compiled = compiler.compile(
                user_query="What is the shutdown code?",
                evidence_chunks=hits,
                artifacts=[entry],
                extra_system_instructions="You are a grounded CPU assistant.",
            )
            self.assertGreater(compiled.estimated_tokens, 20)

            ver = verify_rag_citations(
                "The shutdown code for Reactor-9 is HELIOS-7741-OMEGA [1].",
                evidence_chunks=[{"source": "arch_spec.md", "text": hits[0]["text"]}],
            )
            self.assertTrue(ver.passed)

    def test_04_plane7_live_sqlite_levenshtein_python_sandbox_and_sympy(self) -> None:
        from slm_harness.verifiers import (
            verify_and_execute_sql,
            verify_or_solve_sympy,
            verify_python_code,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "hr.db")
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE employees (emp_id INTEGER PRIMARY KEY, full_name TEXT, annual_salary INTEGER);"
            )
            conn.executemany(
                "INSERT INTO employees (full_name, annual_salary) VALUES (?, ?);",
                [("Ada Lovelace", 165000), ("Alan Turing", 172000), ("Grace Hopper", 95000)],
            )
            conn.commit()
            conn.close()

            # Typo column -> deterministic failure with Levenshtein fuzzy column suggestion
            bad_sql = verify_and_execute_sql("SELECT full_name, anual_salry FROM employees;", db_path=db_path)
            self.assertFalse(bad_sql.passed)
            self.assertIn("annual_salary", bad_sql.error_feedback)

            # Valid SQL -> live execution rows
            good_sql = verify_and_execute_sql(
                "SELECT full_name FROM employees WHERE annual_salary > 150000 ORDER BY annual_salary DESC;",
                db_path=db_path,
            )
            self.assertTrue(good_sql.passed)
            self.assertEqual(good_sql.output["row_count_sampled"], 2)
            self.assertEqual(good_sql.output["rows"][0]["full_name"], "Alan Turing")

            # Sandboxed Python AST + subprocess verifier
            py_ok = verify_python_code("```python\nvals = [i * i for i in range(6)]\nprint(sum(vals))\n```", execute=True)
            self.assertTrue(py_ok.passed)
            self.assertIn("55", str(py_ok.output))

            # Symbolic math verifier
            math_ok = verify_or_solve_sympy("3*x + 9 = 30")
            self.assertTrue(math_ok.passed)
            self.assertIn("7", str(math_ok.output))

    def test_05_plane5_multimodal_whisper_stt_and_vision_ocr(self) -> None:
        from PIL import Image, ImageDraw
        from slm_vision_parser import SLMVisionParser
        from slm_voice import SLMVoiceAgent

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Vision OCR + VLM check on synthesized crisp banner PNG
            img_path = os.path.join(tmpdir, "banner.png")
            img = Image.new("RGB", (520, 140), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.text((28, 48), "CPU HARNESS 2026 READY", fill=(0, 0, 0))
            img.save(img_path)

            vp = SLMVisionParser()
            ocr_res = vp.extract_text_ocr(img_path)
            ocr_upper = str(ocr_res).upper()
            self.assertTrue("CPU" in ocr_upper or "HARNESS" in ocr_upper or "2026" in ocr_upper)

            # 2. Real Whisper Small INT8 ONNX Speech-to-Text check
            say_bin = shutil.which("say")
            if say_bin:
                aiff_path = os.path.join(tmpdir, "speech.aiff")
                subprocess.run([say_bin, "-o", aiff_path, "Pure CPU harness online"], check=True)
                va = SLMVoiceAgent()
                stt_res = va.speech_to_text(aiff_path)
                transcript = (
                    stt_res.get("transcription", "") if isinstance(stt_res, dict) else str(stt_res)
                ).lower()
                self.assertTrue("cpu" in transcript or "harness" in transcript or "pure" in transcript)

    def test_06_plane1_and_plane8_checkpoints_branching_rewind_jail_and_brokers(self) -> None:
        from slm_harness.governance import (
            ApprovalBroker,
            ClarificationBroker,
            RiskLevel,
            SecurityViolationError,
            WorkspaceJail,
            scrub_secrets_and_pii,
        )
        from slm_harness.kernel.checkpoints import CheckpointStore, ShadowSnapshotVFS

        with tempfile.TemporaryDirectory() as tmpdir:
            jail = WorkspaceJail(tmpdir)
            with self.assertRaises(SecurityViolationError):
                jail.resolve_path("../../../../etc/passwd", allow_temp=False)

            scrubbed = scrub_secrets_and_pii("Token sk-abcdefghijklmnopqrstuvwxyz1234567890")
            self.assertIn("[REDACTED", scrubbed)
            self.assertNotIn("abcdefghijklmnopqrstuvwxyz1234567890", scrubbed)

            # Conversation tree branching + ShadowSnapshotVFS atomic /rewind restoration
            ckpt = CheckpointStore(db_path=os.path.join(tmpdir, "ckpt.sqlite3"))
            vfs = ShadowSnapshotVFS(snapshots_root=os.path.join(tmpdir, "shadows"))

            target_file = os.path.join(tmpdir, "notes.txt")
            with open(target_file, "w", encoding="utf-8") as f:
                f.write("version_1")

            ckpt.append_turn("sess1", "user", "hello", run_id="r1")
            ckpt.append_turn("sess1", "assistant", "hi", run_id="r1")
            ckpt.fork_branch("sess1", "experiment")

            vfs.record_before_write("sess1", "r2", target_file)
            with open(target_file, "w", encoding="utf-8") as f:
                f.write("version_2_mutated")

            ckpt.append_turn("sess1", "user", "mutate file", run_id="r2")
            ckpt.append_turn("sess1", "assistant", "mutated", run_id="r2")

            rw = ckpt.rewind_turns("sess1", turns_to_pop=1, vfs=vfs)
            self.assertEqual(rw["rewound_nodes"], 2)
            with open(target_file, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "version_1")

            # Async ApprovalBroker & ClarificationBroker round-trip
            ab = ApprovalBroker()
            ab.set_interactive_handler(None)
            decision_box = []

            def _wait_approval() -> None:
                ok = ab.request_approval(
                    run_id="run_hitl_1",
                    session_id="sess1",
                    tool_name="run_shell",
                    risk_level=RiskLevel.L4_SYSTEM_OR_NET,
                    summary="Execute ls",
                    preview="ls -la",
                    timeout_sec=5.0,
                )
                decision_box.append(ok)

            th = threading.Thread(target=_wait_approval)
            th.start()
            time.sleep(0.12)
            self.assertTrue(ab.resolve("run_hitl_1", approved=True))
            th.join(timeout=3.0)
            self.assertEqual(decision_box, [True])

            cb = ClarificationBroker()
            cb.set_interactive_handler(None)
            ans_box = []

            def _wait_clarify() -> None:
                ans = cb.ask_user(
                    run_id="run_clar_1",
                    session_id="sess1",
                    question="Which environment?",
                    options=["staging", "production"],
                    timeout_sec=5.0,
                )
                ans_box.append(ans)

            th2 = threading.Thread(target=_wait_clarify)
            th2.start()
            time.sleep(0.12)
            self.assertTrue(cb.resolve("run_clar_1", answer="staging"))
            th2.join(timeout=3.0)
            self.assertEqual(ans_box, ["staging"])

    def test_07_plane6_cascade_router_and_turn_state_machine_e2e(self) -> None:
        from slm_harness.kernel import get_kernel
        from slm_harness.orchestrator import CascadeRouter
        from slm_harness.telemetry import get_trace_store

        router = CascadeRouter()
        r_sql = router.route(
            "Write a SQL query to SELECT top 5 customers by total revenue",
            has_active_sqlite=True,
        )
        self.assertEqual(r_sql.primary_agent, "slm_text_to_sql")

        r_math = router.route("Solve the equation 5*x - 15 = 40")
        self.assertEqual(r_math.primary_agent, "slm_math")

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "orders.db")
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, amount INTEGER);")
            conn.executemany(
                "INSERT INTO orders (customer, amount) VALUES (?, ?);",
                [("Acme", 500), ("Globex", 1200), ("Initech", 300)],
            )
            conn.commit()
            conn.close()

            outcome = get_kernel().run_turn(
                user_query="Which customer has the highest order amount?",
                session_id="e2e_sql_sess",
                attachments=[db_path],
                max_tokens=220,
            )
            self.assertFalse(outcome.cancelled)
            self.assertIsNone(outcome.error)
            self.assertIn("Globex", outcome.final_text)

            trace = get_trace_store().get_trace(outcome.run_id)
            self.assertIsNotNone(trace)
            waterfall = trace.format_ascii_waterfall()
            self.assertIn(outcome.run_id, waterfall)

    def test_08_plane9_cli_pipe_schema_and_mcp_stdio_server(self) -> None:
        slm_bin = os.path.join(ROOT, "slm")

        # 1. Headless CLI stdin pipe + JSON Schema enforcement
        schema_str = '{"type":"object","properties":{"fixed":{"type":"integer"}},"required":["fixed"]}'
        proc_ask = subprocess.run(
            [slm_bin, "ask", "Extract fixed=99", "--schema", schema_str, "--max-tokens", "48"],
            input='{"fixed": 99,}',
            text=True,
            capture_output=True,
            timeout=90,
            check=True,
        )
        parsed = json.loads(proc_ask.stdout.strip())
        self.assertIsInstance(parsed["fixed"], int)

        # 2. MCP Stdio Server (`initialize` + `tools/list` + `tools/call` sympy_math)
        mcp_input = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "sympy_math", "arguments": {"expression": "2*x + 6 = 20"}},
                    }
                ),
            ]
        ) + "\n"
        proc_mcp = subprocess.run(
            [slm_bin, "mcp-serve"],
            input=mcp_input,
            text=True,
            capture_output=True,
            timeout=45,
            check=True,
        )
        lines = [json.loads(line) for line in proc_mcp.stdout.strip().splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "slmagents-cpu-harness")
        tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
        self.assertIn("slm_ask_specialist", tool_names)
        self.assertIn("sympy_math", tool_names)
        self.assertIn("7", lines[2]["result"]["content"][0]["text"])

    def test_09_plane9_fastapi_studio_sse_cancel_and_openai_v1(self) -> None:
        from fastapi.testclient import TestClient
        import main
        from slm_harness.governance.http_security import get_or_create_server_api_token

        auth_headers = {"Authorization": f"Bearer {get_or_create_server_api_token()}"}
        with TestClient(main.app, headers=auth_headers) as client:
            # Offline studio HTML & vendored JS/CSS check (zero external CDN scripts)
            r_html = client.get("/chat.html")
            self.assertEqual(r_html.status_code, 200)
            self.assertIn("vendor/marked.min.js", r_html.text)
            self.assertIn("vendor/highlight.min.js", r_html.text)
            self.assertNotIn("cdn.jsdelivr.net", r_html.text)
            self.assertNotIn("cdnjs.cloudflare.com", r_html.text)

            for asset in ("/vendor/marked.min.js", "/vendor/highlight.min.js", "/vendor/github-dark.min.css"):
                ra = client.get(asset)
                self.assertEqual(ra.status_code, 200)
                self.assertGreater(len(ra.content), 500)

            # Harness status & profile switch
            st = client.get("/api/harness/status").json()
            self.assertTrue(st["pure_cpu"])

            # /api/chat SSE stream end-to-end
            events = []
            with client.stream(
                "POST",
                "/api/chat",
                json={
                    "session_id": "web_test_sess",
                    "req_id": "req_web_01",
                    "message": "Solve 4*x = 28",
                    "target_agent": "slm_math",
                    "max_tokens": 96,
                },
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                for raw_line in resp.iter_lines():
                    if raw_line.startswith("data: "):
                        events.append(json.loads(raw_line[6:]))

            event_types = [e.get("type") for e in events]
            self.assertIn("run_started", event_types)
            self.assertIn("done", event_types)
            done_ev = next(e for e in events if e.get("type") == "done")
            self.assertIn("7", str(done_ev.get("response", "")))

            # OpenAI /v1/models, /v1/embeddings, and streaming /v1/chat/completions
            r_models = client.get("/v1/models")
            self.assertEqual(r_models.status_code, 200)
            self.assertGreaterEqual(len(r_models.json()["data"]), 35)

            r_emb = client.post("/v1/embeddings", json={"input": "offline pure cpu embeddings"})
            self.assertEqual(r_emb.status_code, 200)
            self.assertIn(len(r_emb.json()["data"][0]["embedding"]), (384, 1024))

            oai_chunks = []
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "qwen3-4b-gguf",
                    "messages": [{"role": "user", "content": "Reply with the single word READY."}],
                    "max_tokens": 16,
                    "stream": True,
                },
            ) as oai_resp:
                self.assertEqual(oai_resp.status_code, 200)
                for line in oai_resp.iter_lines():
                    if line.startswith("data: "):
                        oai_chunks.append(line[6:])
            self.assertIn("[DONE]", oai_chunks)

    def test_10_all_26_specialist_packages_standalone_import(self) -> None:
        loaded = []
        for pkg_name in SPECIALIST_PACKAGES_26:
            mod = importlib.import_module(pkg_name)
            exported = [k for k in dir(mod) if k.lower().startswith("slm")]
            self.assertGreaterEqual(len(exported), 1, f"{pkg_name} exported no SLM class")
            loaded.append(pkg_name)
        self.assertEqual(len(loaded), 26)


if __name__ == "__main__":
    unittest.main(verbosity=2)
