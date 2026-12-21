"""
Comprehensive Unit & Integration Tests for Surgical Code/UI Healing, Runtime Degeneration Guard,
Candidate File Contracts, and Harness Problem-Solving Tools (`fs_edit`, `fs_write`, `diagnose_project`).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from typing import Iterator
from unittest.mock import patch

from slm_harness.config import ApprovalPolicy, MODEL_CATALOG, get_config
from slm_harness.governance.policy import get_folder_permission_manager
from slm_harness.runtime.gguf_cpu import GGUFCPUBackend
from slm_harness.runtime.onnx_cpu import GenerationChunk, GenerationRequest
from slm_harness.tools import ToolExecutionContext, get_tool_registry
from slm_harness.tools.agentic_architect import AgenticSoftwareArchitect
from slm_harness.verifiers.code_healer import (
    apply_search_replace_patches,
    apply_whitespace_tolerant_replace,
    check_js_syntax_with_node,
    extract_js_dom_id_specs,
    find_js_runtime_issues,
    find_js_undefined_functions,
    heal_broken_html_file,
    heal_broken_js_file,
    heal_workspace_surgically,
    is_valid_unittest_module,
    parse_search_replace_blocks,
    python_truncation_reason,
    sanitize_offline_and_contrast_css,
    upsert_class_methods_in_python,
)


class CodeHealerAndHarnessProblemSolvingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = tempfile.mkdtemp(prefix="slm_healer_test_")
        self.proj_dir = os.path.join(self.tmp_root, "finance_test_app")
        os.makedirs(os.path.join(self.proj_dir, "tests"), exist_ok=True)
        self.perm_mgr = get_folder_permission_manager()
        self.prev_active = self.perm_mgr.get_active_folder()
        self.perm_mgr.grant_permission(
            self.proj_dir,
            {"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
            project_name="FinanceAnalyzer Pro",
            project_slug="finance_test_app",
            set_active=True,
        )

    def tearDown(self) -> None:
        self.perm_mgr.revoke_permission(self.proj_dir)
        self.perm_mgr.set_active_folder(self.prev_active or None)
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_gguf_generate_aborts_runaway_degeneration_early(self) -> None:
        """Verifies `GGUFCPUBackend.generate` stops runaway comment/token loops immediately instead of burning 2400 tokens."""
        backend_inst = object.__new__(GGUFCPUBackend)
        backend_inst.spec = MODEL_CATALOG["qwen3-4b-gguf"]

        emitted_count = {"n": 0}

        def _fake_stream(_req: GenerationRequest) -> Iterator[GenerationChunk]:
            phrase = " | L10: def _get_category_distribution(self):"
            for i in range(1, 300):
                emitted_count["n"] = i
                yield GenerationChunk(
                    kind="token",
                    text=phrase,
                    prompt_tokens=512,
                    completion_tokens=i * 8,
                    ttft_ms=42.0,
                    tok_per_sec=28.5,
                    model_id="qwen3-4b-gguf",
                    backend="gguf",
                )

        backend_inst.stream = _fake_stream  # type: ignore[method-assign]
        res = backend_inst.generate(GenerationRequest(prompt="test", max_tokens=2400))
        self.assertEqual(res.finish_reason, "degeneration_guard")
        self.assertLess(emitted_count["n"], 12, "Expected degeneration guard to abort stream within <12 repeats")
        self.assertEqual(res.prompt_tokens, 512)
        self.assertGreater(res.completion_tokens, 0)

    def test_candidate_contract_rejects_comment_only_python_and_blank_html(self) -> None:
        """Verifies `_is_candidate_file_acceptable` blocks `# Symbols:` comment-only overwrites and empty `<body>` HTML."""
        old_engine = (
            "class SpecificDomainEngine:\n"
            "    def handle_action(self, payload):\n"
            "        return {'status': 'ok'}\n"
        )
        comment_only = "# Symbols: L1: class SpecificDomainEngine: | L2: def handle_action(self, payload):\n"
        ok_py, reason_py = AgenticSoftwareArchitect._is_candidate_file_acceptable("engine.py", old_engine, comment_only)
        self.assertFalse(ok_py)
        self.assertIn("zero executable", reason_py)

        no_handle = "class SpecificDomainEngine:\n    def helper(self):\n        return 1\n"
        ok_nh, reason_nh = AgenticSoftwareArchitect._is_candidate_file_acceptable("engine.py", old_engine, no_handle)
        self.assertFalse(ok_nh)
        self.assertIn("handle_action", reason_nh)

        empty_test = "import unittest\nclass T(unittest.TestCase):\n    pass\n"
        ok_t, reason_t = AgenticSoftwareArchitect._is_candidate_file_acceptable("tests/test_project.py", "", empty_test)
        self.assertFalse(ok_t)
        self.assertIn("TestCase", reason_t)

        # Orphan top-level `def test_...(self):` without `class Test...` must be rejected (Bug B regression)
        orphan_self_test = "def test_get_state_with_no_transactions(self):\n    self.assertEqual(1, 1)\n"
        self.assertFalse(is_valid_unittest_module(orphan_self_test, "tests/test_phase1.py"))
        ok_o, reason_o = AgenticSoftwareArchitect._is_candidate_file_acceptable(
            "tests/test_phase1.py",
            "import unittest\nclass T(unittest.TestCase):\n    def test_a(self): assert True\n",
            orphan_self_test,
        )
        self.assertFalse(ok_o)
        self.assertIn("TestCase", reason_o)

        blank_html = "<!DOCTYPE html><html><head><title>X</title></head><body></body></html>"
        ok_h, reason_h = AgenticSoftwareArchitect._is_candidate_file_acceptable("index.html", "", blank_html)
        self.assertFalse(ok_h)
        self.assertIn("empty `<body>`", reason_h)

        # Verify `_summarize_file_for_context` never injects `# Symbols:` or `<!-- DOM IDs:` prefixes
        long_py = "class Foo:\n" + ("    def m(self):\n        return 1\n" * 150)
        summarized = AgenticSoftwareArchitect._summarize_file_for_context("engine.py", long_py, max_chars=900)
        self.assertNotIn("# Symbols:", summarized)

    def test_surgical_healer_repairs_blank_html_undefined_js_truncated_engine_and_tests(self) -> None:
        """Simulates all exact failure modes from `financeanalyzer_pro_app` and verifies surgical healing passes unittest & DOM/JS checks."""
        files = {
            "index.html": (
                "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<title>FinanceAnalyzer Pro</title>\n"
                "<style>\nbody { background: #0f172a; color: #e2e8f0; }\nbutton:focus {\n  outline: 2px solid #6366f1;\n}"
            ),
            "styles.css": (
                "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');\n"
                "body { background: #0f172a; color: #e2e8f0; margin: 0; }\n"
            ),
            "app.js": (
                "const fileInput = document.getElementById('transactionFile');\n"
                "const uploadBtn = document.getElementById('uploadBtn');\n"
                "const loading = document.getElementById('loading');\n"
                "const categoryChart = document.getElementById('categoryChart');\n"
                "uploadBtn.addEventListener('click', () => {\n"
                "  if (!fileInput.files.length) return;\n"
                "  hideLoading();\n"
                "  showNotification('Done', 'success');\n"
                "});\n"
                "function updateChart(data) {\n"
                "  const ctx = document.getElementById('categoryChart').getContext('2d');\n"
                "  new Chart(ctx, { type: 'bar', data: { labels: ['A'], datasets: [{ data: [10] }] } });\n"
                "}\n"
                "function initApp() {\n"
                "  fetchTransactionData().then(d => {\n"
                "    const c = categorizeTransaction('dining out', rules);\n"
                "    updateBalanceSummary(calculateTotalBalance(d));\n"
                "  }).catch(e => {\n"
                "    alert('Failed to load transaction data. Please try again later.');\n"
                "  });\n"
                "}\n"
                "function updateBalanceSummary(b) {\n"
                "  const el = document.getElementById('balance');\n"
                "  if (el) el.textContent = '$' + b.toFixed(2);\n"
                "}\n"
                "window.onload = initApp;\n"
            ),
            "engine.py": (
                "from typing import Dict, List, Any\n\n"
                "class SpecificDomainEngine:\n"
                "    def __init__(self):\n"
                "        self.transactions: List[Dict[str, Any]] = []\n"
                "        self.categories: Dict[str, Any] = {}\n"
                "        self.trends: Dict[str, Any] = {}\n"
                "        self.recommendations: List[Dict[str, Any]] = []\n\n"
                "    def handle_action(self, payload: Dict[str, Any]) -> Dict[str, Any]:\n"
                "        action = payload.get('action') or 'get_state'\n"
                "        params = payload.get('params', [])\n"
                "        if action == 'get_state':\n"
                "            return self._get_state()\n"
                "        if action == 'domain_specific_verb_1':\n"
                "            return self._categorize_transactions(params[0] if params else [], params[1] if len(params) > 1 else {})\n"
                "        if action == 'domain_specific_verb_2':\n"
                "            return self._generate_savings_recommendations(params[0] if params else {})\n"
                "        return {'status': 'error', 'message': 'Unknown'}\n\n"
                "    def _get_state(self) -> Dict[str, Any]:\n"
                "        return {\n"
                "            'status': 'ok',\n"
                "            'state': {'transactions': self.transactions, 'categories': self.categories, 'trends': self.trends, 'recommendations': self.recommendations},\n"
                "            'metrics': {\n"
                "                'transaction_count': len(self.transactions),\n"
                "                'category_distribution': self._get_category_distribution(),\n"
                "                'trend_summary': self._get_trend_summary(),\n"
                "                'recommendation_confidence_scores': self._get_recommendation_confidence(),\n"
                "            },\n"
                "        }\n\n"
                "    def _categorize_transactions(self, uploaded_transactions: List[Dict], categorization_rules: Dict) -> Dict[str, Any]:\n"
                "        # Aggregate\n"
            ),
            "tests/test_phase1.py": (
                "import os, sys, unittest\n"
                "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
                "from engine import SpecificDomainEngine\n"
                "class TestPhase1(unittest.TestCase):\n"
                "    def setUp(self):\n"
                "        self.engine = SpecificDomainEngine()\n"
                "    def test_empty(self):\n"
                "        res = self.engine.handle_action({'action': 'get_state'})\n"
                "        self.assertEqual(res['status'], 'ok')\n"
                "    def test_stub(self):\n"
                "        \"\"\"Docstring only before cutoff.\"\"\"\n"
                "        #\n"
            ),
            "tests/test_project.py": (
                "import os, sys, unittest\n"
                "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
                "from engine import SpecificDomainEngine\n"
                "class TestIntegration(unittest.TestCase):\n"
                "    def setUp(self):\n"
                "        self.engine = SpecificDomainEngine()\n"
                "    def test_pipe_rules(self):\n"
                "        txs = [{'date': '2024-01-15', 'amount': 100.0, 'description': 'dining at restaurant'}]\n"
                "        res = self.engine.handle_action({'action': 'domain_specific_verb_1', 'params': [txs, {'entertainment': 'dining|movie'}]})\n"
                "        self.assertEqual(res['status'], 'ok')\n"
                "        self.assertEqual(res['result']['categorized_transactions'][0]['category'], 'entertainment')\n"
                "        self.assertGreaterEqual\n"
            ),
        }
        for rel_p, txt in files.items():
            abs_p = os.path.join(self.proj_dir, rel_p)
            os.makedirs(os.path.dirname(abs_p), exist_ok=True)
            with open(abs_p, "w", encoding="utf-8") as fh:
                fh.write(txt)

        # Check DOM spec inference
        specs = {s["id"]: s["kind"] for s in extract_js_dom_id_specs(files["app.js"])}
        self.assertEqual(specs["transactionFile"], "file_input")
        self.assertEqual(specs["uploadBtn"], "button")
        self.assertEqual(specs["categoryChart"], "canvas")
        self.assertEqual(specs["loading"], "loading")
        self.assertEqual(specs["balance"], "stat")

        # Simulate exact 4B SLM behavior: Stage A returns ONLY `_categorize_transactions` (initially with a subtle bug),
        # Stage B returns helpers in small batches, and Stage 2b (`unittest` traceback pass) fixes the assertion!
        def _mock_slm_fn(sys_p: str, usr_p: str, max_tok: int, temp: float):
            if "completing ONE truncated class method" in sys_p:
                # Intentionally omit updating `self.transactions` first to prove `unittest` traceback loop repairs it!
                return (
                    "def _categorize_transactions(self, uploaded_transactions, categorization_rules):\n"
                    "    return {'status': 'ok', 'result': {'categorized_transactions': [], 'category_spending_breakdown': {}, 'monthly_trend_summary': {}}}\n",
                    "qwen3-4b-gguf",
                    "gguf",
                )
            if "implementing missing helper methods on an existing class" in sys_p:
                methods = (
                    "def _get_category_distribution(self):\n"
                    "    return dict(self.categories)\n\n"
                    "def _get_trend_summary(self):\n"
                    "    return dict(self.trends)\n\n"
                    "def _get_recommendation_confidence(self):\n"
                    "    return {r['category']: r['confidence'] for r in self.recommendations if 'category' in r}\n\n"
                    "def _generate_savings_recommendations(self, spending_patterns):\n"
                    "    breakdown = (spending_patterns or {}).get('category_spending_breakdown') or {}\n"
                    "    recs = [{'category': k, 'confidence': 0.85, 'recommendation': f'Optimize {k}'} for k in breakdown]\n"
                    "    self.recommendations = recs\n"
                    "    return {'status': 'ok', 'result': recs}\n"
                )
                return methods, "qwen3-4b-gguf", "gguf"
            if "fixing failing `unittest`" in sys_p:
                fixed_method = (
                    "def _categorize_transactions(self, uploaded_transactions, categorization_rules):\n"
                    "    categorized = []\n"
                    "    cat_spend = {}\n"
                    "    monthly = {}\n"
                    "    for tx in uploaded_transactions:\n"
                    "        desc = str(tx.get('description', '')).lower()\n"
                    "        amt = float(tx.get('amount', 0.0))\n"
                    "        dt = str(tx.get('date', '2024-01-01'))\n"
                    "        matched = 'misc'\n"
                    "        for cat, rule in (categorization_rules or {}).items():\n"
                    "            if isinstance(rule, str) and any(k.strip() in desc for k in rule.lower().split('|') if k.strip()):\n"
                    "                matched = cat\n"
                    "                break\n"
                    "        item = {'date': dt, 'amount': amt, 'description': tx.get('description', ''), 'category': matched}\n"
                    "        categorized.append(item)\n"
                    "        cat_spend[matched] = cat_spend.get(matched, 0.0) + amt\n"
                    "        ym = dt[:7]\n"
                    "        monthly[ym] = monthly.get(ym, 0.0) + amt\n"
                    "    self.transactions = categorized\n"
                    "    self.categories = dict(cat_spend)\n"
                    "    self.trends = dict(monthly)\n"
                    "    return {'status': 'ok', 'result': {'categorized_transactions': categorized, 'category_spending_breakdown': cat_spend, 'monthly_trend_summary': monthly}}\n"
                )
                return fixed_method, "qwen3-4b-gguf", "gguf"
            return "", "qwen3-4b-gguf", "gguf"

        def _write_disk(rel_p: str, content: str) -> None:
            abs_p = os.path.join(self.proj_dir, rel_p)
            os.makedirs(os.path.dirname(abs_p), exist_ok=True)
            with open(abs_p, "w", encoding="utf-8") as fh:
                fh.write(content)

        healed_files, changed = heal_workspace_surgically(
            project_dir=self.proj_dir,
            curated_spec={"project_name": "FinanceAnalyzer Pro", "project_slug": "finance_test_app"},
            all_files=files,
            errors=["blank body", "truncated engine"],
            slm_call_fn=_mock_slm_fn,
            write_fn=_write_disk,
        )
        self.assertIn("index.html", changed)
        self.assertIn("app.js", changed)
        self.assertIn("engine.py", changed)
        self.assertIn("<body>", healed_files["index.html"])
        self.assertEqual(find_js_undefined_functions(healed_files["app.js"], healed_files["index.html"]), [])
        ok_js, js_err = check_js_syntax_with_node(healed_files["app.js"])
        self.assertTrue(ok_js, js_err)
        self.assertEqual(python_truncation_reason(healed_files["tests/test_phase1.py"], "tests/test_phase1.py"), "")
        self.assertEqual(python_truncation_reason(healed_files["tests/test_project.py"], "tests/test_project.py"), "")

        arch = AgenticSoftwareArchitect(workspace_dir=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
        ok_diag, diag_errors, _, tests_run, _ = arch._run_phase_diagnostics(self.proj_dir, healed_files)
        self.assertTrue(ok_diag, diag_errors)
        self.assertGreaterEqual(tests_run, 3)

    def test_search_replace_patches_and_builtin_fs_edit_and_diagnose_project(self) -> None:
        """Verifies `===PATCH:===` blocks, indentation-tolerant `fs_edit`, syntax warnings, and `diagnose_project`."""
        patch_raw = (
            "===PATCH: calc.py===\n"
            "<<<<<<< SEARCH\n"
            "def compute_tax(amount):\n"
            "    return amount * 0.1\n"
            "=======\n"
            "def compute_tax(amount):\n"
            "    return round(amount * 0.15, 2)\n"
            ">>>>>>> REPLACE\n"
        )
        parsed = parse_search_replace_blocks(patch_raw)
        self.assertIn("calc.py", parsed)
        orig = "class Billing:\n    def compute_tax(amount):\n        return amount * 0.1\n"
        patched, count = apply_search_replace_patches(orig, parsed["calc.py"])
        self.assertEqual(count, 1)
        self.assertIn("    def compute_tax(amount):\n        return round(amount * 0.15, 2)", patched)

        # Test `fs_write`, indentation-tolerant `fs_edit`, and `diagnose_project` via ToolRegistry
        cfg = get_config()
        prev_policy = cfg.approval_policy
        cfg.approval_policy = ApprovalPolicy.AUTONOMOUS
        try:
            reg = get_tool_registry()
            ctx = ToolExecutionContext(
                run_id="r_tools",
                session_id="s_tools",
                workspace_dir=self.proj_dir,
            )
            calc_path = os.path.join(self.proj_dir, "engine.py")
            w_res = reg.execute(
                "fs_write",
                {
                    "path": calc_path,
                    "content": (
                        "class CalcEngine:\n"
                        "    def handle_action(self, payload):\n"
                        "        return {'status': 'ok', 'val': 1}\n"
                    ),
                },
                ctx,
            )
            self.assertTrue(w_res.ok, w_res.output_text)
            self.assertIn("[syntax: Python AST OK]", w_res.output_text)

            # Indentation-shifted target (0 spaces vs 4 spaces in file)
            e_res = reg.execute(
                "fs_edit",
                {
                    "path": calc_path,
                    "target": "def handle_action(self, payload):\n    return {'status': 'ok', 'val': 1}",
                    "replacement": "def handle_action(self, payload):\n    return {'status': 'ok', 'val': 42}",
                },
                ctx,
            )
            self.assertTrue(e_res.ok, e_res.output_text)
            self.assertIn("indent_tolerant", e_res.output_text)
            with open(calc_path, "r", encoding="utf-8") as fh:
                self.assertIn("    def handle_action(self, payload):\n        return {'status': 'ok', 'val': 42}", fh.read())

            d_res = reg.execute("diagnose_project", {"path": self.proj_dir}, ctx)
            self.assertTrue(d_res.ok, d_res.output_text)
            self.assertIn("DIAGNOSTICS PASS", d_res.output_text)
        finally:
            cfg.approval_policy = prev_policy

    def test_cdn_chart_stripping_undeclared_api_url_and_dark_css_conflict(self) -> None:
        """Verifies Bug C fixes: external CDN `<script>` removal, undeclared `API_URL` + `Chart` polyfills, and CSS contrast fix."""
        html_with_cdn = (
            "<!DOCTYPE html><html><head>"
            '<script src="https://cdn.jsdelivr.net/npm/chart.js@3.9.1/dist/chart.min.js"></script>'
            "</head><body><header><h1>Finance App</h1></header>"
            '<main><div id="categoryChart"></div><div id="loading" class="loading-overlay">Loading</div></main>'
            "</body></html>"
        )
        js_referencing_api_and_chart = (
            "async function loadData() { const r = await fetch(API_URL); return r.ok ? r.json() : []; }\n"
            "function draw() { const ctx = document.getElementById('categoryChart').getContext('2d'); new Chart(ctx, {}); }\n"
            "const loading = document.getElementById('loading');\n"
        )
        # External CDN chart.js must NOT trick `find_js_undefined_functions` into thinking `Chart` is locally available
        self.assertIn("Chart", find_js_undefined_functions(js_referencing_api_and_chart, html_with_cdn))
        self.assertTrue(any("API_URL" in e for e in find_js_runtime_issues(js_referencing_api_and_chart, html_with_cdn)))

        html_up = heal_broken_html_file(
            html_entry="index.html",
            html_code="<!DOCTYPE html><html><head><style>body{color:#fff",
            all_files={"app.js": js_referencing_api_and_chart, "styles.css": ":root { --bg-primary: #0f172a; --text-primary: #e2e8f0; }\nbody { background-color: var(--bg-primary); color: var(--text-primary); }\nbody { color: #1f2937; background-color: #f9fafb; }\n"},
            proj_name="Finance App",
            proj_slug="finance_app",
            slm_call_fn=lambda *_a: (html_with_cdn, "qwen3-4b-gguf", "gguf"),
        )
        self.assertNotIn("cdn.jsdelivr.net", html_up["index.html"])
        self.assertIn("<canvas id=\"categoryChart\"", html_up["index.html"])
        self.assertIn("display:none", html_up["index.html"])
        self.assertNotIn("#f9fafb", html_up["styles.css"])
        self.assertNotIn("#1f2937", html_up["styles.css"])

        healed_js = heal_broken_js_file(
            rel_path="app.js",
            js_code=js_referencing_api_and_chart,
            html_code=html_up["index.html"],
            proj_name="Finance App",
            proj_slug="finance_app",
            slm_call_fn=None,
        )
        self.assertIn("const API_URL =", healed_js)
        self.assertIn("window.Chart = class Chart", healed_js)
        self.assertEqual(find_js_runtime_issues(healed_js, html_up["index.html"]), [])

    def test_xray_runner_without_init_py_monotonic_rollback_and_arena_keep_hot(self) -> None:
        """Verifies X-Ray unittest runner works without `tests/__init__.py`, rolls back regressions, and Arena keeps hot LLM."""
        from slm_harness.verifiers.code_healer import _run_unittest_subprocess, parse_unittest_counts
        from slm_harness.runtime.arena import ArenaEntry, MemoryArena
        from slm_harness.config import HarnessConfig, MODEL_CATALOG
        import time

        # 1. X-Ray unittest discovery WITHOUT `tests/__init__.py` + monotonic rollback on regression
        files = {
            "engine.py": (
                "class SpecificDomainEngine:\n"
                "    def handle_action(self, payload):\n"
                "        act = payload.get('action')\n"
                "        if act == 'ping':\n"
                "            return {'status': 'ok', 'v': 1}\n"
                "        return {'status': 'ok', 'v': 0}\n"
            ),
            "tests/test_suite.py": (
                "import unittest\n"
                "from engine import SpecificDomainEngine\n"
                "class TestSuite(unittest.TestCase):\n"
                "    def test_ping_passes(self):\n"
                "        self.assertEqual(SpecificDomainEngine().handle_action({'action': 'ping'})['v'], 1)\n"
                "    def test_pong_fails_initially(self):\n"
                "        self.assertEqual(SpecificDomainEngine().handle_action({'action': 'pong'})['v'], 2)\n"
            ),
        }
        for rp, txt in files.items():
            ap = os.path.join(self.proj_dir, rp)
            os.makedirs(os.path.dirname(ap), exist_ok=True)
            with open(ap, "w", encoding="utf-8") as fh:
                fh.write(txt)

        ok0, out0 = _run_unittest_subprocess(self.proj_dir)
        self.assertFalse(ok0)
        self.assertNotIn("Start directory is not importable", out0)
        self.assertEqual(parse_unittest_counts(out0), (2, 1))

        # Pass 1 tries a REGRESSION breaking both tests (`2` failures > `1` failure) -> MUST roll back!
        # Pass 2 fixes `pong` while preserving `ping` (`0` failures) -> MUST commit!
        calls = {"n": 0}
        seen_prompts = []

        def _slm_monotonic(sys_p: str, usr_p: str, max_tok: int, temp: float):
            seen_prompts.append(usr_p)
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    "def handle_action(self, payload):\n"
                    "    return {'status': 'error', 'v': -1}\n",
                    "qwen3-4b-gguf",
                    "gguf",
                )
            return (
                "def handle_action(self, payload):\n"
                "    act = payload.get('action')\n"
                "    if act == 'ping':\n"
                "        return {'status': 'ok', 'v': 1}\n"
                "    if act == 'pong':\n"
                "        return {'status': 'ok', 'v': 2}\n"
                "    return {'status': 'ok', 'v': 0}\n",
                "qwen3-4b-gguf",
                "gguf",
            )

        def _wr(rp: str, txt: str) -> None:
            with open(os.path.join(self.proj_dir, rp), "w", encoding="utf-8") as fh:
                fh.write(txt)

        healed, _ = heal_workspace_surgically(
            project_dir=self.proj_dir,
            curated_spec={"project_name": "MonoTest", "project_slug": "mono_test"},
            all_files=files,
            errors=["unittest failed"],
            slm_call_fn=_slm_monotonic,
            write_fn=_wr,
        )
        self.assertEqual(calls["n"], 2)
        # Pass 2 prompt must still show `1 failing out of 2 tests` (proving Pass 1's 2-failure regression was rolled back!)
        self.assertIn("1 failing out of 2 tests", seen_prompts[1])
        ok_final, out_final = _run_unittest_subprocess(self.proj_dir)
        self.assertTrue(ok_final, out_final)
        self.assertIn("pong", healed["engine.py"])

        # 2. MemoryArena `check_memory_pressure(keep_model_id=...)` never evicts the hot primary LLM
        cfg = HarnessConfig(ram_soft_limit_mb=1)  # Force `rss > ram_soft_limit_mb`
        arena = MemoryArena(cfg)
        closed = []

        class _DummyRunner:
            def __init__(self, mid: str):
                self.mid = mid
            def close(self):
                closed.append(self.mid)

        spec_gguf = MODEL_CATALOG["qwen3-4b-gguf"]
        spec_vis = MODEL_CATALOG["qwen2-vl-2b-onnx"]
        arena._entries[spec_vis.model_id] = ArenaEntry(spec_vis, _DummyRunner(spec_vis.model_id), time.time(), time.time(), 10.0, 500.0)
        arena._entries[spec_gguf.model_id] = ArenaEntry(spec_gguf, _DummyRunner(spec_gguf.model_id), time.time(), time.time(), 10.0, 2500.0)
        arena.check_memory_pressure(keep_model_id=spec_gguf.model_id)
        self.assertIn(spec_gguf.model_id, arena._entries)
        self.assertNotIn(spec_vis.model_id, arena._entries)
        self.assertEqual(closed, [spec_vis.model_id])

    def test_base_http_handler_with_init_engine_persists_state_in_app_runner(self) -> None:
        """Verifies `ManagedAppRunner.execute_action` injects and persists `self.engine` for `BaseHTTPRequestHandler` apps."""
        from slm_harness.tools.app_runner import ManagedAppRunner

        with open(os.path.join(self.proj_dir, "engine.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "class SpecificDomainEngine:\n"
                "    def __init__(self):\n"
                "        self.items = []\n"
                "    def handle_action(self, payload):\n"
                "        if payload.get('action') == 'add':\n"
                "            self.items.append(payload.get('val'))\n"
                "        return {'status': 'ok', 'count': len(self.items)}\n"
            )
        with open(os.path.join(self.proj_dir, "server.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "import json\n"
                "from http.server import BaseHTTPRequestHandler\n"
                "from engine import SpecificDomainEngine\n\n"
                "class DemoServer(BaseHTTPRequestHandler):\n"
                "    def __init__(self, *args, **kwargs):\n"
                "        self.engine = SpecificDomainEngine()\n"
                "        super().__init__(*args, **kwargs)\n"
                "    def do_POST(self):\n"
                "        if self.path == '/api/action':\n"
                "            n = int(self.headers.get('Content-Length', 0))\n"
                "            body = json.loads(self.rfile.read(n).decode('utf-8'))\n"
                "            out = self.engine.handle_action(body)\n"
                "            self.send_response(200)\n"
                "            self.send_header('Content-Type', 'application/json')\n"
                "            self.end_headers()\n"
                "            self.wfile.write(json.dumps(out).encode('utf-8'))\n"
            )

        runner = ManagedAppRunner()
        r1 = runner.execute_action(self.proj_dir, "demo_app", {"action": "add", "val": "x"})
        r2 = runner.execute_action(self.proj_dir, "demo_app", {"action": "get_state"})
        self.assertEqual(r1["status"], "ok")
        self.assertEqual(r1["count"], 1)
        self.assertEqual(r2["count"], 1)


if __name__ == "__main__":
    unittest.main()
