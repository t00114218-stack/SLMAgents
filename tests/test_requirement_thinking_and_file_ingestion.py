"""
Automated Unit, API & Real-Playwright Integration Tests for:
  - `universal_file_ingestor.py` (PDF bank statements, XLSX, CSV, JSON, Base64 action & `/parse_file` endpoints)
  - `requirement_reasoner.py` (Symptom-to-outcome expansion, stub/contradiction/shadowed-method detection)
  - End-to-end Playwright `<input type="file" accept=".pdf,...">` functional verification & healing
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import tempfile
import unittest

import openpyxl
from fastapi import FastAPI
from fastapi.testclient import TestClient

from slm_harness.surfaces.api_server import mount_harness_routes
from slm_harness.tools.requirement_reasoner import (
    analyze_requirement_deeply,
    find_duplicate_python_class_methods,
    find_stub_and_contradiction_issues,
    is_capability_or_behavior_request,
)
from slm_harness.tools.universal_file_ingestor import (
    build_sample_pdf_bytes,
    extract_transactions_from_text_lines,
    parse_uploaded_file_bytes,
)
from slm_harness.verifiers.code_healer import (
    deduplicate_python_class_methods,
    heal_workspace_surgically,
)
from slm_harness.verifiers.ui_canvas_critic import inspect_built_app_ui


class RequirementThinkingAndFileIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = tempfile.mkdtemp(prefix="slm_req_ingest_")
        self.proj_dir = os.path.join(self.tmp_root, "finance_pdf_test")
        os.makedirs(self.proj_dir, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_universal_file_ingestor_pdf_indian_statement_csv_json_and_xlsx(self) -> None:
        """Verifies local CPU extraction across PDF bank statements, XLSX workbooks, CSV, and JSON."""
        pdf_bytes = build_sample_pdf_bytes()
        pdf_res = parse_uploaded_file_bytes("Acct_State_012026 (1).pdf", pdf_bytes)
        self.assertEqual(pdf_res["status"], "ok")
        self.assertEqual(pdf_res["file_type"], "pdf")
        self.assertEqual(len(pdf_res["transactions"]), 3)
        self.assertAlmostEqual(pdf_res["transactions"][0]["amount"], 85.50)
        self.assertAlmostEqual(pdf_res["transactions"][0]["balance"], 2414.50)

        # Borderless Indian bank statement text with dual dates, INR symbol, Dr suffix & running balance
        stmt_text = (
            "Statement of Account - Account Number 998877665544\n"
            "Opening Balance   75,000.00\n"
            "14/01/2026  14/01/2026  UPI-NETFLIX-112233      ₹ 649.00 Dr   74,351.00\n"
            "19/01/2026  POS SUPERMARKET GROCERY MART        1,850.25      72,500.75\n"
            "Closing Balance   72,500.75\n"
        )
        tx_rows = extract_transactions_from_text_lines(stmt_text)
        self.assertEqual(len(tx_rows), 2)
        self.assertEqual(tx_rows[0]["date"], "2026-01-14")
        self.assertAlmostEqual(tx_rows[0]["amount"], 649.00)
        self.assertAlmostEqual(tx_rows[1]["amount"], 1850.25)

        # XLSX workbook extraction
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Statement"
        ws.append(["Txn Date", "Narration", "Withdrawal", "Closing Balance"])
        ws.append(["2026-01-10", "Movie Cinema Tickets", "42.00", "958.00"])
        ws.append(["2026-01-12", "Water Utility Bill", "68.50", "889.50"])
        xbuf = io.BytesIO()
        wb.save(xbuf)
        xlsx_res = parse_uploaded_file_bytes("statement.xlsx", xbuf.getvalue())
        self.assertEqual(xlsx_res["status"], "ok")
        self.assertEqual(len(xlsx_res["transactions"]), 2)
        self.assertAlmostEqual(xlsx_res["transactions"][0]["amount"], 42.0)

        # API route verification (`/api/parse_file` + Base64 JSON)
        app = FastAPI()
        mount_harness_routes(app)
        client = TestClient(app)
        b64_pdf = "data:application/pdf;base64," + base64.b64encode(pdf_bytes).decode("ascii")
        resp = client.post(
            "/api/parse_file",
            json={"filename": "Acct_State_012026 (1).pdf", "content_base64": b64_pdf},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(len(body["transactions"]), 3)

    def test_requirement_reasoner_catches_stubs_duplicate_methods_and_expands_slices(self) -> None:
        """Verifies symptom-to-outcome thinking, anti-stub checks, and shadowed Python method deduplication."""
        self.assertTrue(is_capability_or_behavior_request("unable to choose pdfs in the app"))
        self.assertTrue(is_capability_or_behavior_request("pdf is not supporting"))
        self.assertTrue(is_capability_or_behavior_request("allow filtering by category"))
        self.assertFalse(is_capability_or_behavior_request("ui is blank screen now"))

        broken_files = {
            "index.html": '<html><body><input type="file" id="transactionFile" accept=".pdf,.csv,.json"><button id="uploadBtn">Upload</button></body></html>',
            "app.js": (
                "// For now, we'll simulate handling PDFs\n"
                "uploadBtn.addEventListener('click', () => {\n"
                "  const reader = new FileReader();\n"
                "  reader.onload = () => alert('Unsupported file format. Please upload a CSV or JSON file.');\n"
                "  reader.readAsText(file);\n"
                "});\n"
            ),
            "server.py": (
                "from http.server import BaseHTTPRequestHandler\n"
                "class Srv(BaseHTTPRequestHandler):\n"
                "    def do_POST(self):\n"
                "        # In a real app, parse PDF\n"
                "        pass\n"
                "    def do_POST(self):\n"
                "        if self.path == '/api/action':\n"
                "            return\n"
            ),
        }
        plan = analyze_requirement_deeply(
            user_request="unable to choose pdfs in the app",
            project_name="FinanceAnalyzer Pro",
            project_slug="finance_pdf_test",
            existing_files=broken_files,
        )
        self.assertIn("end_to_end_file_ingestion_and_domain_processing", plan.capabilities)
        self.assertGreaterEqual(len(plan.workspace_traps), 4)
        prompt_blk = plan.to_prompt_block()
        self.assertIn("parse_file", prompt_blk)
        self.assertIn("readAsDataURL", prompt_blk)

        dup_errs = find_duplicate_python_class_methods(broken_files["server.py"], "server.py")
        self.assertEqual(len(dup_errs), 1)
        deduped = deduplicate_python_class_methods(broken_files["server.py"], "server.py")
        self.assertEqual(find_duplicate_python_class_methods(deduped, "server.py"), [])
        self.assertIn("/api/action", deduped)

    def test_playwright_catches_pdf_alert_and_passes_after_surgical_healing(self) -> None:
        """Reproduces the exact screenshot bug (`Unsupported file format` alert on PDF) and verifies full healing."""
        files = {
            "index.html": (
                "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'><title>FinanceAnalyzer Pro</title>"
                "<link rel='stylesheet' href='styles.css'></head><body>"
                "<header><h1>FinanceAnalyzer Pro</h1></header><main>"
                "<input type='file' id='transactionFile' accept='.pdf,.csv,.json' multiple />"
                "<button id='uploadBtn'>Upload</button>"
                "<div id='loading' style='display:none;'>Loading...</div>"
                "<div id='transactionsList'></div>"
                "<div id='recommendationsList'></div>"
                "<div id='balance'>Balance: $0.00</div>"
                "<canvas id='categoryChart' width='480' height='220'></canvas>"
                "<canvas id='monthlyChart' width='480' height='220'></canvas>"
                "</main><script src='app.js'></script></body></html>\n"
            ),
            "styles.css": (
                "body { font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }\n"
                "button { background: #6366f1; color: #ffffff; border: none; padding: 10px 18px; border-radius: 6px; cursor: pointer; }\n"
                ".transaction-item, .recommendation-item { padding: 8px 12px; margin: 6px 0; background: #1e293b; border-radius: 6px; }\n"
            ),
            "app.js": (
                "const fileInput = document.getElementById('transactionFile');\n"
                "const uploadBtn = document.getElementById('uploadBtn');\n"
                "const loading = document.getElementById('loading');\n"
                "// For now, we'll simulate handling PDFs\n"
                "uploadBtn.addEventListener('click', () => {\n"
                "  loading.style.display = 'block';\n"
                "  const f = fileInput.files[0];\n"
                "  if (!f) return;\n"
                "  const r = new FileReader();\n"
                "  r.onload = () => {\n"
                "    if (!f.name.endsWith('.csv') && !f.name.endsWith('.json')) {\n"
                "      alert('Unsupported file format. Please upload a CSV or JSON file.');\n"
                "      return;\n"
                "    }\n"
                "  };\n"
                "  r.readAsText(f);\n"
                "});\n"
            ),
            "engine.py": (
                "class SpecificDomainEngine:\n"
                "    def __init__(self):\n"
                "        self.transactions = []\n"
                "        self.categories = {}\n"
                "        self.trends = {}\n"
                "        self.recommendations = []\n"
                "    def handle_action(self, payload):\n"
                "        act = payload.get('action') or 'get_state'\n"
                "        params = payload.get('params') or []\n"
                "        if act == 'get_state':\n"
                "            return {'status': 'ok', 'state': {'transactions': self.transactions, 'categories': self.categories, 'trends': self.trends, 'recommendations': self.recommendations}}\n"
                "        if act == 'domain_specific_verb_1':\n"
                "            txs = params[0] if params else []\n"
                "            cat_map = {}\n"
                "            mon_map = {}\n"
                "            out = []\n"
                "            for t in txs:\n"
                "                amt = float(t.get('amount') or 0)\n"
                "                desc = str(t.get('description') or '')\n"
                "                cat = 'utilities' if 'electric' in desc.lower() else 'entertainment'\n"
                "                row = {'date': str(t.get('date') or '2026-01-15'), 'amount': amt, 'description': desc, 'category': cat}\n"
                "                out.append(row)\n"
                "                cat_map[cat] = cat_map.get(cat, 0.0) + amt\n"
                "                ym = row['date'][:7]\n"
                "                mon_map[ym] = mon_map.get(ym, 0.0) + amt\n"
                "            self.transactions = out\n"
                "            self.categories = cat_map\n"
                "            self.trends = mon_map\n"
                "            return {'status': 'ok', 'result': {'categorized_transactions': out, 'category_spending_breakdown': cat_map, 'monthly_trend_summary': mon_map}}\n"
                "        if act == 'domain_specific_verb_2':\n"
                "            sp = (params[0] if params else {}).get('category_spending_breakdown') or {}\n"
                "            recs = [{'category': k, 'savings_potential': round(v * 0.15, 2), 'confidence': 0.88} for k, v in sp.items() if v > 0]\n"
                "            self.recommendations = recs\n"
                "            return {'status': 'ok', 'result': recs}\n"
                "        return {'status': 'error', 'message': 'unknown'}\n"
            ),
        }
        for rp, content in files.items():
            with open(os.path.join(self.proj_dir, rp), "w", encoding="utf-8") as fh:
                fh.write(content)

        # 1. Verify Playwright catches the exact broken PDF alert & stuck loading state BEFORE healing
        rep_before = inspect_built_app_ui(
            self.proj_dir,
            proj_slug="finance_pdf_test",
            html_entry="index.html",
            user_guidance="unable to choose pdfs in the app",
        )
        self.assertFalse(rep_before.passed)
        self.assertTrue(any("Unsupported file format" in c for c in rep_before.critical_issues), rep_before.critical_issues)

        # 2. Heal workspace surgically and verify all contradictions/stubs are eliminated
        def _wr(rp: str, txt: str) -> None:
            with open(os.path.join(self.proj_dir, rp), "w", encoding="utf-8") as fh:
                fh.write(txt)

        healed, changed = heal_workspace_surgically(
            project_dir=self.proj_dir,
            curated_spec={"project_name": "FinanceAnalyzer Pro", "project_slug": "finance_pdf_test"},
            all_files=files,
            errors=["unable to choose pdfs in the app"],
            slm_call_fn=None,
            write_fn=_wr,
        )
        self.assertIn("app.js", changed)
        self.assertEqual(find_stub_and_contradiction_issues(healed, "unable to choose pdfs in the app"), [])

        # 3. Verify real Playwright Chromium now uploads `Acct_Statement_Check.pdf`, parses 3 PDF rows,
        # syncs with `engine.py`, renders transactions + recommendations + total, and scores >= 95/100!
        rep_after = inspect_built_app_ui(
            self.proj_dir,
            proj_slug="finance_pdf_test",
            html_entry="index.html",
            user_guidance="unable to choose pdfs in the app",
        )
        self.assertTrue(rep_after.passed, rep_after.critical_issues)
        self.assertGreaterEqual(rep_after.score, 95)
        self.assertEqual(rep_after.critical_issues, [])

    def test_unwired_controls_detected_and_wired_across_html_and_js(self) -> None:
        """Verifies newly added dead HTML controls (`<input placeholder='Search...'>`, `<button>Export CSV</button>`) are detected and wired in `app.js`."""
        from slm_harness.tools.requirement_reasoner import find_unwired_interactive_html_controls

        files = {
            "index.html": (
                "<!DOCTYPE html><html><body>"
                "<input type='text' placeholder='Search transactions...' />"
                "<button>Export as CSV</button>"
                "<button id='refreshBtn'>Refresh</button>"
                "<div id='transactionsList'></div>"
                "<script src='app.js'></script></body></html>\n"
            ),
            "app.js": (
                "let currentTransactions = [{ date: '2026-01-15', description: 'Coffee', category: 'dining', amount: 6.5 }];\n"
                "document.getElementById('refreshBtn').addEventListener('click', () => {});\n"
            ),
        }
        for rp, txt in files.items():
            with open(os.path.join(self.proj_dir, rp), "w", encoding="utf-8") as fh:
                fh.write(txt)

        unwired = find_unwired_interactive_html_controls(files["index.html"], files["app.js"])
        self.assertEqual(len(unwired), 2)
        issues = find_stub_and_contradiction_issues(files, "add search box and export csv")
        self.assertTrue(any("ZERO event handlers" in i for i in issues), issues)

        def _wr(rp: str, txt: str) -> None:
            with open(os.path.join(self.proj_dir, rp), "w", encoding="utf-8") as fh:
                fh.write(txt)

        healed, changed = heal_workspace_surgically(
            project_dir=self.proj_dir,
            curated_spec={"project_name": "Demo", "project_slug": "demo_app"},
            all_files=files,
            errors=["add search box and export csv"],
            slm_call_fn=None,
            write_fn=_wr,
        )
        self.assertIn("index.html", changed)
        self.assertIn("app.js", changed)
        self.assertEqual(find_unwired_interactive_html_controls(healed["index.html"], healed["app.js"]), [])
        self.assertIn("exportRecordsDownload", healed["app.js"])
        self.assertIn("applyLiveRowFilter", healed["app.js"])


if __name__ == "__main__":
    unittest.main()
