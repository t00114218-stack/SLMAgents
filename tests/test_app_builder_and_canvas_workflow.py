"""Comprehensive unit, API integration, and Canvas UI tests for seamless app building & live verification."""

import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient
from slm_harness.governance.http_security import get_or_create_server_api_token

from main import app
from slm_harness.governance.policy import get_folder_permission_manager
from slm_harness.kernel.events import EventType, get_event_bus
from slm_harness.kernel.state_machine import TurnStateMachine
from slm_harness.memory.blackboard import get_blackboard
from slm_harness.tools.agentic_architect import (
    AgenticSoftwareArchitect,
    classify_active_app_query,
    classify_lifecycle_reply,
    is_iterative_project_modification,
    is_ui_self_improve_request,
    resolve_active_project_for_query,
)
from slm_harness.tools.project_builder import LocalProjectBuilder
from slm_harness.verifiers.ui_canvas_critic import inspect_built_app_ui


def _mock_curated_spec_json(proj_name: str = "Macro Tracker App") -> str:
    return json.dumps({
        "project_name": proj_name,
        "complexity": "large",
        "confirmed_requirements": [
            "Track meals and macros with empty initial state",
            "Expose /api/health and /api/action endpoints",
            "Provide interactive HTML/CSS/JS dashboard wired to engine",
        ],
        "engine_contract": {
            "class_name": "MacroTrackerEngine",
            "state_summary": "Starts empty with zero dummy meals",
            "actions": [
                {"action": "get_state", "params": [], "returns": "meals and totals"},
                {"action": "add_meal", "params": ["name", "calories"], "returns": "updated totals"},
                {"action": "reset_all", "params": [], "returns": "cleared state"},
            ],
        },
        "ui_contract": {
            "theme_style": "Clean light Studio",
            "views_and_controls": ["Meal form", "Summary KPIs", "Reset button"],
        },
        "phases": [
            {
                "phase": 1,
                "title": "Core Engine & Domain Tests",
                "objective": "Implement MacroTrackerEngine and Phase 1 tests",
                "files": ["engine.py", "README.md", "tests/test_phase1.py"],
                "verification": "Unit tests for empty state and add_meal",
            },
            {
                "phase": 2,
                "title": "HTTP Server & API Tests",
                "objective": "Implement non-blocking server.py wired to engine",
                "files": ["server.py", "tests/test_phase2.py"],
                "verification": "Import & route verification",
            },
            {
                "phase": 3,
                "title": "Interactive Frontend & E2E Tests",
                "objective": "Build index.html, styles.css, app.js and end-to-end test",
                "files": ["index.html", "styles.css", "app.js", "tests/test_project.py"],
                "verification": "DOM alignment + JS check + full unittest",
            },
        ],
    })


_MOCK_ENGINE_PY = """\"\"\"Macro Tracker Engine.\"\"\"


class MacroTrackerEngine:
    def __init__(self) -> None:
        self.meals = []

    def handle_action(self, payload: dict) -> dict:
        action = str((payload or {}).get("action") or "get_state")
        if action == "get_state":
            total = sum(int(m.get("calories") or 0) for m in self.meals)
            return {"status": "ok", "meals": list(self.meals), "total_calories": total}
        if action == "add_meal":
            name = str(payload.get("name") or "").strip()
            cal = int(payload.get("calories") or 0)
            if not name or cal <= 0:
                return {"status": "error", "message": "Meal name and positive calories required."}
            self.meals.append({"name": name, "calories": cal})
            total = sum(int(m["calories"]) for m in self.meals)
            return {"status": "ok", "meals": list(self.meals), "total_calories": total}
        if action == "reset_all":
            self.meals = []
            return {"status": "ok", "meals": [], "total_calories": 0}
        return {"status": "error", "message": f"Unknown action: {action}"}
"""

_MOCK_TEST_PHASE1 = """import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import MacroTrackerEngine


class TestPhase1(unittest.TestCase):
    def test_empty_initial_and_add_meal(self):
        eng = MacroTrackerEngine()
        st0 = eng.handle_action({"action": "get_state"})
        self.assertEqual(st0["meals"], [])
        st1 = eng.handle_action({"action": "add_meal", "name": "Oats", "calories": 320})
        self.assertEqual(st1["status"], "ok")
        self.assertEqual(st1["total_calories"], 320)
"""

_MOCK_SERVER_PY = """import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from engine import MacroTrackerEngine

ENGINE = MacroTrackerEngine()


class AppHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')

    def do_POST(self):
        if self.path == "/api/action":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            res = ENGINE.handle_action(body)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(res).encode("utf-8"))


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8080), AppHandler).serve_forever()
"""

_MOCK_TEST_PHASE2 = """import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server


class TestPhase2(unittest.TestCase):
    def test_server_engine_wired(self):
        res = server.ENGINE.handle_action({"action": "get_state"})
        self.assertEqual(res["status"], "ok")
"""

_MOCK_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Macro Tracker</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <main id="app-shell">
    <h1>Macro Tracker</h1>
    <input id="meal-name-input" type="text" value="">
    <input id="meal-cal-input" type="number" value="">
    <button id="add-meal-btn" type="button">Add Meal</button>
    <div id="meal-total-display">0</div>
  </main>
  <script src="app.js"></script>
</body>
</html>
"""

_MOCK_STYLES_CSS = """body { font-family: system-ui, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
#app-shell { max-width: 720px; margin: 24px auto; padding: 16px; }
"""

_MOCK_APP_JS = """const API_URL = window.location.pathname.includes('/projects/')
  ? '/api/projects/macro_tracker_app/action'
  : '/api/action';

async function syncState() {
  const res = await fetch(API_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'get_state' })
  });
  const data = await res.json();
  const out = document.getElementById('meal-total-display');
  if (out) out.textContent = String(data.total_calories || 0);
}

const addBtn = document.getElementById('add-meal-btn');
if (addBtn) {
  addBtn.addEventListener('click', async () => {
    const nameEl = document.getElementById('meal-name-input');
    const calEl = document.getElementById('meal-cal-input');
    await fetch(API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'add_meal', name: nameEl.value, calories: Number(calEl.value) })
    });
    await syncState();
  });
}
"""

_MOCK_TEST_PROJECT = """import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import MacroTrackerEngine


class TestProjectE2E(unittest.TestCase):
    def test_reset_flow(self):
        eng = MacroTrackerEngine()
        eng.handle_action({"action": "add_meal", "name": "Eggs", "calories": 210})
        res = eng.handle_action({"action": "reset_all"})
        self.assertEqual(res["total_calories"], 0)
        self.assertEqual(res["meals"], [])
"""


def _mock_slm_text(self, system_prompt="", user_prompt="", **kwargs):
    up = user_prompt or ""
    if '"engine_contract"' in up or "User Inputs & Requirements to Incorporate" in up:
        return _mock_curated_spec_json(), "mock-slm", "mock"

    if "Verification Errors to Fix:" in up:
        return (
            f"===FILE: engine.py===\n```python\n{_MOCK_ENGINE_PY}\n```\n"
            f"===FILE: server.py===\n```python\n{_MOCK_SERVER_PY}\n```\n"
            f"===FILE: index.html===\n```html\n{_MOCK_INDEX_HTML}\n```\n"
            f"===FILE: styles.css===\n```css\n{_MOCK_STYLES_CSS}\n```\n"
            f"===FILE: app.js===\n```javascript\n{_MOCK_APP_JS}\n```"
        ), "mock-slm", "mock"

    # Match ONLY the exact requested output section (not `existing_files` or `extra_context` earlier in prompt)
    if "Write COMPLETE, runnable source code for ONLY" in up:
        req_tail = up.rsplit("Write COMPLETE, runnable source code for ONLY", 1)[-1]
    elif "Write the COMPLETE file " in up:
        req_tail = up.rsplit("Write the COMPLETE file ", 1)[-1]
    else:
        req_tail = up[-200:]

    if "README.md" in req_tail and "engine.py" not in req_tail:
        return "===FILE: README.md===\n# Macro Tracker App\nZero-template macro tracker.\n", "mock-slm", "mock"
    if "tests/test_phase1.py" in req_tail:
        return f"===FILE: tests/test_phase1.py===\n```python\n{_MOCK_TEST_PHASE1}\n```", "mock-slm", "mock"
    if "engine.py" in req_tail:
        return f"===FILE: engine.py===\n```python\n{_MOCK_ENGINE_PY}\n```", "mock-slm", "mock"
    if "tests/test_phase2.py" in req_tail:
        return f"===FILE: tests/test_phase2.py===\n```python\n{_MOCK_TEST_PHASE2}\n```", "mock-slm", "mock"
    if "server.py" in req_tail:
        return f"===FILE: server.py===\n```python\n{_MOCK_SERVER_PY}\n```", "mock-slm", "mock"
    if "index.html" in req_tail and "styles.css" in req_tail:
        return (
            f"===FILE: index.html===\n```html\n{_MOCK_INDEX_HTML}\n```\n"
            f"===FILE: styles.css===\n```css\n{_MOCK_STYLES_CSS}\n```"
        ), "mock-slm", "mock"
    if "index.html" in req_tail:
        return f"===FILE: index.html===\n```html\n{_MOCK_INDEX_HTML}\n```", "mock-slm", "mock"
    if "styles.css" in req_tail:
        return f"===FILE: styles.css===\n```css\n{_MOCK_STYLES_CSS}\n```", "mock-slm", "mock"
    if "app.js" in req_tail:
        return f"===FILE: app.js===\n```javascript\n{_MOCK_APP_JS}\n```", "mock-slm", "mock"
    if "tests/test_project.py" in req_tail:
        return f"===FILE: tests/test_project.py===\n```python\n{_MOCK_TEST_PROJECT}\n```", "mock-slm", "mock"
    return "{}", "mock-slm", "mock"


class AgenticArchitectSeamlessAndVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = tempfile.mkdtemp(prefix="slm_seamless_test_")
        self.perm_mgr = get_folder_permission_manager()
        self.prev_active = self.perm_mgr.get_active_folder()

    def tearDown(self) -> None:
        real_root = os.path.realpath(self.tmp_root)
        for g in list(self.perm_mgr.list_granted_folders() or []):
            fp = str((g or {}).get("folder_path") or "")
            if fp and (os.path.realpath(fp) == real_root or os.path.realpath(fp).startswith(real_root + os.sep)):
                self.perm_mgr.revoke_permission(fp)
        self.perm_mgr.revoke_permission(self.tmp_root)
        self.perm_mgr.set_active_folder(self.prev_active or None)
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_seamless_auto_build_emits_live_canvas_artifacts_per_phase_and_completes(self):
        self.perm_mgr.grant_permission(
            self.tmp_root,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True},
            set_active=True,
            create_if_missing=True,
        )
        run_id = f"run_seamless_{uuid.uuid4().hex[:8]}"
        session_id = f"sess_seamless_{uuid.uuid4().hex[:8]}"
        bus = get_event_bus()
        q = bus.subscribe_run_queue(run_id)

        kernel = TurnStateMachine()
        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_mock_slm_text):
            outcome = kernel.run_turn(
                user_query="build a macro calorie tracker web app",
                session_id=session_id,
                run_id=run_id,
                interaction_mode="agent",
                auto_build=True,
            )

        events = []
        while not q.empty():
            events.append(q.get_nowait())
        bus.unsubscribe_run_queue(run_id, q)

        self.assertEqual(outcome.mode, "phased_development_completed")
        so = outcome.structured_output
        self.assertEqual(so["lifecycle_stage"], "completed")
        self.assertTrue(so["test_passed"], msg=f"diag_errors={so.get('diag_errors')}\nstdout={so.get('test_stdout')}")
        self.assertGreaterEqual(so["tests_run"], 3)
        self.assertTrue(os.path.isfile(os.path.join(so["project_dir"], ".slm_project_spec.json")))
        self.assertTrue(os.path.isfile(os.path.join(so["project_dir"], "index.html")))
        self.assertTrue(so.get("zip_download_url"))

        canvas_events = [
            ev.payload for ev in events
            if ev.event_type == EventType.ARTIFACT_CREATED and ev.payload.get("kind") == "project_canvas_update"
        ]
        self.assertEqual(len(canvas_events), 3, f"Expected 1 live Canvas event per phase, got {len(canvas_events)}")
        self.assertEqual([ce["completed_phase"] for ce in canvas_events], [1, 2, 3])
        self.assertIn("engine.py", canvas_events[0]["changed_files"])
        self.assertIn("server.py", canvas_events[1]["changed_files"])
        self.assertIn("app.js", canvas_events[2]["changed_files"])
        self.assertEqual(canvas_events[2]["canvas_tab"], "preview")

    def test_auto_build_disabled_and_plan_mode_preserve_permission_gate(self):
        self.perm_mgr.grant_permission(
            self.tmp_root,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True},
            set_active=True,
            create_if_missing=True,
        )
        draft_json = json.dumps({
            "project_name": "Habit Pulse App",
            "complexity": "large",
            "architectural_thinking": "Modular tracker",
            "proposed_phases": [
                {"phase": 1, "title": "Engine", "goal": "Core", "key_components": ["engine.py"]},
                {"phase": 2, "title": "API", "goal": "HTTP", "key_components": ["server.py"]},
            ],
            "questions_for_user": ["Q1"],
            "requirement_presets": ["Preset A", "Preset B", "Preset C"],
        })
        kernel = TurnStateMachine()
        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", return_value=(draft_json, "mock-slm", "mock")):
            out_agent_off = kernel.run_turn(
                user_query="build a habit tracker web app",
                session_id=f"sess_gate_{uuid.uuid4().hex[:6]}",
                interaction_mode="agent",
                auto_build=False,
            )
            out_plan = kernel.run_turn(
                user_query="build a habit tracker web app",
                session_id=f"sess_plan_{uuid.uuid4().hex[:6]}",
                interaction_mode="plan",
                auto_build=True,
            )

        self.assertEqual(out_agent_off.structured_output["lifecycle_stage"], "awaiting_user_requirements")
        self.assertFalse(out_agent_off.structured_output["dev_permission_granted"])
        self.assertIn("🚀 Auto-Build & Test Complete App Now", out_agent_off.structured_output["options"])
        self.assertEqual(out_plan.structured_output["lifecycle_stage"], "awaiting_user_requirements")
        self.assertEqual(os.listdir(self.tmp_root), [])

        # Direct security check on build_app_seamlessly
        with self.assertRaises(PermissionError):
            AgenticSoftwareArchitect().build_app_seamlessly(
                user_query="build something",
                explicit_agent_auto_build=False,
            )

        self.assertEqual(
            classify_lifecycle_reply("", "🚀 Auto-Build & Test Complete App Now", "awaiting_user_requirements"),
            "grant_permission_all_phases",
        )

    def test_truncation_completion_and_expanded_diagnostics(self):
        arch = AgenticSoftwareArchitect(workspace_dir=self.tmp_root)
        truncated_py = "def add(a, b):\n    return ("
        with patch.object(arch, "_call_slm_text", return_value=("return (a + b)\n", "mock", "mock")):
            fixed_py = arch._complete_truncated_code_if_needed("math_mod.py", truncated_py, "Demo")
        self.assertIn("a + b)", fixed_py)
        self.assertNotIn("return return", fixed_py)

        # Diagnostics must catch broken HTML/CSS/asset/server/action mismatches
        broken_dir = os.path.join(self.tmp_root, "broken_app")
        os.makedirs(os.path.join(broken_dir, "tests"), exist_ok=True)
        bad_files = {
            "engine.py": "class E:\n    def handle_action(self, payload):\n        act = payload.get('action')\n        if act == 'get_state': return {'status': 'ok'}\n        return {'status': 'error'}\n",
            "server.py": "print('missing routes')\n",
            "index.html": "<html><body><link rel='stylesheet' href='missing.css'><input id='a' type='text'>",
            "styles.css": "body { color: red;\n",
            "app.js": "document.getElementById('non_existent'); fetch('/api/action', {body: JSON.stringify({action: 'mystery_action'})});",
        }
        for rp, txt in bad_files.items():
            with open(os.path.join(broken_dir, rp), "w", encoding="utf-8") as fh:
                fh.write(txt)

        ok, errs, _, _, _ = arch._run_phase_diagnostics(broken_dir, bad_files)
        self.assertFalse(ok)
        joined = "\n".join(errs)
        self.assertIn("/api/health", joined)
        self.assertIn("</html>", joined)
        self.assertIn("missing.css", joined)
        self.assertIn("CSS brace mismatch", joined)
        self.assertIn("non_existent", joined)
        self.assertIn("mystery_action", joined)

    def test_iterative_active_project_edit_and_empty_rejection(self):
        proj_dir = os.path.join(self.tmp_root, "macro_tracker_app")
        os.makedirs(os.path.join(proj_dir, "tests"), exist_ok=True)
        self.perm_mgr.grant_permission(
            proj_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True},
            project_name="Macro Tracker",
            project_slug="macro_tracker_app",
            set_active=True,
            create_if_missing=True,
        )
        base_files = {
            "engine.py": _MOCK_ENGINE_PY,
            "server.py": _MOCK_SERVER_PY,
            "index.html": _MOCK_INDEX_HTML,
            "styles.css": _MOCK_STYLES_CSS,
            "app.js": _MOCK_APP_JS,
            "tests/test_project.py": _MOCK_TEST_PROJECT,
        }
        for rp, txt in base_files.items():
            abs_p = os.path.join(proj_dir, rp)
            os.makedirs(os.path.dirname(abs_p), exist_ok=True)
            with open(abs_p, "w", encoding="utf-8") as fh:
                fh.write(txt)

        # Follow-up intent matching with active canvas project vs unrelated topic
        self.assertTrue(is_iterative_project_modification("add dark theme toggle", has_active_project=True))
        self.assertFalse(is_iterative_project_modification("add dark theme toggle", has_active_project=False))
        self.assertFalse(is_iterative_project_modification("what is quantum entanglement?", has_active_project=True))

        sid = f"sess_iter_{uuid.uuid4().hex[:6]}"
        get_blackboard().put(sid, "project_lifecycle_state", {
            "stage": "completed",
            "project_name": "Macro Tracker",
            "project_slug": "macro_tracker_app",
            "project_dir": proj_dir,
            "completed_phase": 3,
            "total_phases": 3,
        })

        # Empty SLM output must report honest failure rather than faking success
        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", return_value=("Sorry I cannot decide.", "mock", "mock")):
            out_empty = TurnStateMachine().run_turn(
                user_query="add dark mode",
                session_id=sid,
                interaction_mode="agent",
                active_project_dir=proj_dir,
            )
        self.assertEqual(out_empty.mode, "iterative_slm_edit_empty")
        self.assertFalse(out_empty.structured_output["test_passed"])
        self.assertEqual(out_empty.structured_output["changed_files"], [])
        self.assertEqual(out_empty.structured_output["canvas_tab"], "terminal")

        # Real SLM edit emits ARTIFACT_CREATED, updates files + history + ZIP
        updated_css = _MOCK_STYLES_CSS + "\n.dark-mode { background: #0f172a; color: #f8fafc; }\n"
        rid = f"run_iter_{uuid.uuid4().hex[:8]}"
        q = get_event_bus().subscribe_run_queue(rid)
        with patch.object(
            AgenticSoftwareArchitect,
            "_call_slm_text",
            return_value=(f"===FILE: styles.css===\n```css\n{updated_css}\n```", "mock-slm", "mock"),
        ):
            out_ok = TurnStateMachine().run_turn(
                user_query="add dark mode styling",
                session_id=sid,
                run_id=rid,
                interaction_mode="agent",
                active_project_dir=proj_dir,
            )
        evs = []
        while not q.empty():
            evs.append(q.get_nowait())
        get_event_bus().unsubscribe_run_queue(rid, q)

        self.assertEqual(out_ok.mode, "iterative_slm_edit")
        self.assertTrue(out_ok.structured_output["test_passed"])
        self.assertEqual(out_ok.structured_output["changed_files"], ["styles.css"])
        self.assertEqual(out_ok.structured_output["canvas_tab"], "preview")
        self.assertTrue(out_ok.structured_output.get("zip_download_url"))
        with open(os.path.join(proj_dir, ".slm_project_spec.json"), encoding="utf-8") as sf:
            spec_disk = json.load(sf)
        self.assertEqual(len(spec_disk.get("modification_history") or []), 1)
        self.assertTrue(
            any(
                ev.event_type == EventType.ARTIFACT_CREATED
                and ev.payload.get("kind") == "project_canvas_update"
                and ev.payload.get("changed_files") == ["styles.css"]
                for ev in evs
            )
        )


class ApiServerProjectCanvasAndVerifyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = tempfile.mkdtemp(prefix="slm_api_proj_")
        self.proj_dir = os.path.join(self.tmp_root, "helper_demo_app")
        os.makedirs(os.path.join(self.proj_dir, "frontend"), exist_ok=True)
        os.makedirs(os.path.join(self.proj_dir, "tests"), exist_ok=True)
        self.perm_mgr = get_folder_permission_manager()
        self.prev_active = self.perm_mgr.get_active_folder()
        self.perm_mgr.grant_permission(
            self.proj_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True},
            project_name="Helper Demo App",
            project_slug="helper_demo_app",
            set_active=True,
            create_if_missing=True,
        )
        self.perm_mgr.register_project_location("helper_demo_app", self.proj_dir, "Helper Demo App")

        with open(os.path.join(self.proj_dir, "helpers.py"), "w", encoding="utf-8") as fh:
            fh.write("VERSION_TAG = 'v1'\n")
        with open(os.path.join(self.proj_dir, "engine.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "import helpers\n"
                "class DemoEngine:\n"
                "    def handle_action(self, payload):\n"
                "        act = (payload or {}).get('action', 'get_state')\n"
                "        if act == 'boom':\n"
                "            raise ValueError('controlled boom')\n"
                "        return {'status': 'ok', 'version': helpers.VERSION_TAG}\n"
            )
        with open(os.path.join(self.proj_dir, "frontend", "index.html"), "w", encoding="utf-8") as fh:
            fh.write("<!DOCTYPE html><html><body><h1 id='hdr'>Nested App</h1></body></html>\n")
        with open(os.path.join(self.proj_dir, "tests", "test_demo.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "import os, sys, unittest\n"
                "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
                "from engine import DemoEngine\n"
                "class T(unittest.TestCase):\n"
                "    def test_v(self):\n"
                "        self.assertEqual(DemoEngine().handle_action({'action': 'get_state'})['status'], 'ok')\n"
            )
        self.client = TestClient(app, headers={"Authorization": f"Bearer {get_or_create_server_api_token()}"})

    def tearDown(self) -> None:
        self.perm_mgr.revoke_permission(self.proj_dir)
        self.perm_mgr.set_active_folder(self.prev_active or None)
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_verify_op_no_store_nested_preview_and_referer_action_reload(self):
        # 1. Verify operation runs full diagnostics + unittest cleanly
        ver_res = LocalProjectBuilder.perform_permitted_folder_operation(self.proj_dir, operation="verify")
        self.assertEqual(ver_res["status"], "ok")
        self.assertTrue(ver_res["passed"])
        self.assertEqual(ver_res["tests_run"], 1)

        # 2. Nested `frontend/index.html` fallback & Cache-Control: no-store
        prev_res = self.client.get("/projects/helper_demo_app/index.html")
        self.assertEqual(prev_res.status_code, 200)
        self.assertIn("Nested App", prev_res.text)
        self.assertIn("no-store", prev_res.headers.get("cache-control", ""))

        # 3. Referer-aware `/api/action` and `/api/health`
        h_res = self.client.get("/api/health", headers={"Referer": "http://localhost:8000/projects/helper_demo_app/index.html"})
        self.assertEqual(h_res.status_code, 200)
        self.assertEqual(h_res.json()["project_slug"], "helper_demo_app")

        a1 = self.client.post(
            "/api/action",
            json={"action": "get_state"},
            headers={"Referer": "http://localhost:8000/projects/helper_demo_app/index.html"},
        )
        self.assertEqual(a1.status_code, 200)
        self.assertEqual(a1.json()["version"], "v1")

        # 4. Modifying helper `.py` invalidates cache and reloads cleanly!
        time.sleep(0.02)
        with open(os.path.join(self.proj_dir, "helpers.py"), "w", encoding="utf-8") as fh:
            fh.write("VERSION_TAG = 'v2'\n")
        os.utime(os.path.join(self.proj_dir, "helpers.py"), (time.time() + 2, time.time() + 2))
        a2 = self.client.post("/api/projects/helper_demo_app/action", json={"action": "get_state"})
        self.assertEqual(a2.status_code, 200)
        self.assertEqual(a2.json()["version"], "v2")

        # 5. Runtime error in `handle_action` returns JSON error object instead of HTTP 500
        a_err = self.client.post("/api/projects/helper_demo_app/action", json={"action": "boom"})
        self.assertEqual(a_err.status_code, 200)
        self.assertEqual(a_err.json()["status"], "error")
        self.assertIn("controlled boom", a_err.json()["message"])

    def test_api_chat_auto_build_streams_artifact_created_sse(self):
        build_root = tempfile.mkdtemp(prefix="slm_sse_autobuild_")
        try:
            self.perm_mgr.grant_permission(
                build_root,
                permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True},
                set_active=True,
                create_if_missing=True,
            )
            req_id = f"req_sse_{uuid.uuid4().hex[:8]}"
            with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_mock_slm_text):
                res = self.client.post(
                    "/api/chat",
                    json={
                        "message": "build a macro calorie tracker web app",
                        "session_id": f"sess_sse_{uuid.uuid4().hex[:6]}",
                        "req_id": req_id,
                        "interaction_mode": "agent",
                        "auto_build": True,
                        "client_surface": "web",
                    },
                )
            self.assertEqual(res.status_code, 200)
            frames = []
            for raw_line in res.text.splitlines():
                if raw_line.startswith("data: "):
                    try:
                        frames.append(json.loads(raw_line[6:]))
                    except Exception:
                        pass
            artifact_frames = [
                f for f in frames
                if f.get("type") == "artifact_created" and (f.get("payload") or {}).get("kind") == "project_canvas_update"
            ]
            done_frames = [f for f in frames if f.get("type") == "done"]
            self.assertEqual(len(artifact_frames), 3, f"Expected 3 artifact_created SSE frames, got {len(artifact_frames)}")
            self.assertGreaterEqual(len(done_frames), 1)
            done_so = done_frames[-1].get("structured_output") or {}
            self.assertTrue(done_so.get("test_passed"))
            self.assertEqual(done_so.get("lifecycle_stage"), "completed")
            self.assertTrue(os.path.isdir(done_so.get("project_dir", "")))
        finally:
            self.perm_mgr.revoke_permission(build_root)
            shutil.rmtree(build_root, ignore_errors=True)

    def test_always_live_preview_fallback_engine_console_and_html_takeover(self):
        py_only_dir = os.path.join(self.tmp_root, "py_backend_only")
        os.makedirs(py_only_dir, exist_ok=True)
        with open(os.path.join(py_only_dir, "engine.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "def handle_action(payload):\n"
                "    return {'status': 'ok', 'kind': 'backend_only', 'echo': (payload or {}).get('action')}\n"
            )
        self.perm_mgr.grant_permission(
            py_only_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True},
            project_name="Python Backend Only",
            project_slug="py_backend_only",
            set_active=True,
            create_if_missing=True,
        )
        self.perm_mgr.register_project_location("py_backend_only", py_only_dir, "Python Backend Only")
        try:
            st = self.client.get("/api/projects/builder/state")
            self.assertEqual(st.status_code, 200)
            st_json = st.json()
            self.assertTrue(st_json.get("active_live_url"))
            self.assertEqual((st_json.get("latest_project") or {}).get("has_html"), False)

            # `/projects/{slug}/index.html` and `/api/projects/builder/live-preview` never 404 before HTML exists
            r_slug = self.client.get("/projects/py_backend_only/index.html")
            self.assertEqual(r_slug.status_code, 200)
            self.assertIn("Live Backend / Phase Build Active", r_slug.text)
            self.assertIn("Interactive Engine Console", r_slug.text)

            r_lp = self.client.get("/api/projects/builder/live-preview", params={"folder_path": py_only_dir})
            self.assertEqual(r_lp.status_code, 200)
            self.assertIn("Interactive Engine Console", r_lp.text)

            r_stat = self.client.get("/api/projects/builder/live-preview-status", params={"folder_path": py_only_dir})
            self.assertEqual(r_stat.status_code, 200)
            self.assertFalse(r_stat.json()["has_html"])

            # Once real `index.html` is written, live-preview and `/projects/{slug}/index.html` seamlessly serve it
            with open(os.path.join(py_only_dir, "index.html"), "w", encoding="utf-8") as fh:
                fh.write("<!DOCTYPE html><html><body><h1 id='real-ui'>Real App Ready</h1></body></html>\n")

            r_stat_2 = self.client.get("/api/projects/builder/live-preview-status", params={"folder_path": py_only_dir})
            self.assertTrue(r_stat_2.json()["has_html"])
            r_lp_2 = self.client.get("/api/projects/builder/live-preview", params={"folder_path": py_only_dir})
            self.assertEqual(r_lp_2.status_code, 200)
            self.assertIn("Real App Ready", r_lp_2.text)
        finally:
            self.perm_mgr.revoke_permission(py_only_dir)
            shutil.rmtree(py_only_dir, ignore_errors=True)


class CanvasLiveFrontendVmTests(unittest.TestCase):
    def test_canvas_live_artifact_updates_status_bar_and_preserves_view(self):
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js is required for Canvas frontend VM test")
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        js_harness = r"""
const fs = require('fs');
const vm = require('vm');
const path = require('path');

const html = fs.readFileSync(path.join(process.argv[1], 'website', 'chat.html'), 'utf8');
const scripts = [];
const re = /<script([^>]*)>([\s\S]*?)<\/script>/gi;
let m;
while ((m = re.exec(html)) !== null) {
  if (!m[1].includes('ld+json') && m[2].trim()) scripts.push(m[2]);
}
const canvasScript = scripts.find(s => s.includes('openAgenticCodeCanvas'));
if (!canvasScript) throw new Error('Canvas script block not found in chat.html');

function makeEl(id) {
  return {
    id,
    style: { display: 'none', width: '52%' },
    value: '',
    textContent: '',
    innerHTML: '',
    href: '#',
    src: '',
    dataset: {},
    scrollTop: 0,
    scrollHeight: 100,
    children: [],
    classList: { toggle: () => {}, contains: () => false },
    appendChild(child) { this.children.push(child); return child; },
    addEventListener() {},
    focus() {},
    querySelectorAll() { return []; },
  };
}

const elements = {};
const idsNeeded = [
  'agentic-code-canvas', 'canvas-project-title', 'canvas-project-dir',
  'canvas-preview-url-bar', 'canvas-external-link', 'canvas-live-preview-iframe',
  'canvas-change-status-bar', 'canvas-changed-files-pills', 'canvas-test-status-pill',
  'canvas-ui-score-pill', 'canvas-btn-improve-ui',
  'canvas-pane-preview', 'canvas-pane-code', 'canvas-pane-terminal',
  'canvas-tab-btn-preview', 'canvas-tab-btn-code', 'canvas-tab-btn-terminal',
  'canvas-file-tree', 'canvas-active-file-label', 'canvas-file-stats-label',
  'canvas-code-textarea', 'canvas-terminal-output', 'canvas-save-status'
];
for (const id of idsNeeded) elements[id] = makeEl(id);
elements['canvas-live-preview-iframe'].contentDocument = {
  body: { innerText: 'Revenue: undefined' },
  documentElement: { clientWidth: 1200, scrollWidth: 1650 },
  styleSheets: [],
  querySelectorAll: () => []
};
let improveUiCalls = [];

const sandbox = {
  console,
  Date,
  Set,
  Array,
  Math,
  Number,
  String,
  Boolean,
  JSON,
  Event: function(n) { this.type = n; },
  setTimeout,
  setInterval: () => 1,
  clearInterval: () => {},
  fetch: async (url, opts) => {
    const body = opts && opts.body ? JSON.parse(opts.body) : {};
    if (url.includes('/api/projects/builder/fs-op') && body.operation === 'list') {
      return {
        json: async () => ({
          status: 'ok',
          files: [{ rel_path: 'engine.py', size_bytes: 120 }, { rel_path: 'styles.css', size_bytes: 80 }]
        })
      };
    }
    if (url.includes('/api/projects/builder/fs-op') && body.operation === 'read') {
      return { json: async () => ({ status: 'ok', content: '# code for ' + body.rel_path, size_bytes: 20 }) };
    }
    if (url.includes('/api/projects/builder/improve-ui')) {
      improveUiCalls.push(body);
      return {
        ok: true,
        status: 200,
        json: async () => ({
          status: 'ok',
          ui_score: 94,
          ui_passed: true,
          changed_files: ['styles.css', 'app.js'],
          ui_report: {
            score: 94,
            passed: true,
            history: [{ iteration: 1, score: 58, passed: false }, { iteration: 2, score: 94, passed: true }]
          },
          structured_output: { tests_run: 4, test_passed: true, ui_score: 94, ui_passed: true }
        })
      };
    }
    return { ok: true, status: 200, json: async () => ({ status: 'ok' }) };
  },
  document: {
    getElementById: (id) => elements[id] || null,
    createElement: (tag) => makeEl(tag),
    querySelectorAll: () => [],
    addEventListener: () => {},
  },
  window: null,
};
sandbox.window = sandbox;
sandbox.location = { origin: 'http://localhost:8000', search: '' };
vm.createContext(sandbox);
vm.runInContext(canvasScript, sandbox);

(async () => {
  elements['canvas-pin-preview-btn'] = elements['canvas-pin-preview-btn'] || makeEl('button');
  // 1. Phase 1 artifact update arrives (code activeTab, live_url falls back to workspace live-preview URL)
  sandbox.updateAgenticCodeCanvasFromArtifact({
    project_name: 'Macro Tracker',
    project_slug: 'macro_tracker',
    project_dir: '/tmp/macro_tracker',
    live_url: '',
    changed_files: ['engine.py', 'tests/test_phase1.py'],
    tests_run: 2,
    test_passed: true,
    test_stdout: 'Ran 2 tests in 0.01s\nOK',
    canvas_tab: 'code'
  });
  await new Promise(r => setTimeout(r, 40));

  if (elements['agentic-code-canvas'].style.display !== 'flex') throw new Error('Canvas did not open on artifact event');
  if (elements['canvas-pane-preview'].style.display !== 'flex') throw new Error('Live Preview pane hidden during Phase 1 code tab');
  if (elements['canvas-pane-code'].style.display !== 'flex') throw new Error('Code pane not visible during Phase 1 code tab');
  if (!elements['canvas-live-preview-iframe'].src.includes('/projects/macro_tracker/index.html')) {
    throw new Error('Expected live preview iframe URL even without live_url field, got ' + elements['canvas-live-preview-iframe'].src);
  }
  if (elements['canvas-change-status-bar'].style.display !== 'flex') throw new Error('Change status bar stayed hidden');
  if (!elements['canvas-test-status-pill'].textContent.includes('2 tests passed')) {
    throw new Error('Unexpected test pill: ' + elements['canvas-test-status-pill'].textContent);
  }
  if (elements['canvas-changed-files-pills'].children.length !== 2) throw new Error('Expected 2 changed file pills');
  if (elements['canvas-active-file-label'].textContent !== 'engine.py') {
    throw new Error('Expected active file engine.py fallback, got ' + elements['canvas-active-file-label'].textContent);
  }

  // 2. User stays on 'code' tab inspecting styles.css; passing Phase 3 artifact update preserves activeTab='code' AND keeps Live Preview visible
  sandbox.window._canvasState.activeFile = 'styles.css';
  sandbox.updateAgenticCodeCanvasFromArtifact({
    project_name: 'Macro Tracker',
    project_slug: 'macro_tracker',
    project_dir: '/tmp/macro_tracker',
    live_url: '/projects/macro_tracker/index.html',
    changed_files: ['styles.css'],
    tests_run: 4,
    test_passed: true,
    lifecycle_stage: 'completed',
    canvas_tab: 'preview'
  });
  await new Promise(r => setTimeout(r, 40));
  if (sandbox.window._canvasState.activeTab !== 'code') {
    throw new Error('Live artifact tick yanked user off active code tab -> ' + sandbox.window._canvasState.activeTab);
  }
  if (elements['canvas-pane-preview'].style.display !== 'flex') {
    throw new Error('Live Preview pane did not stay docked while viewing Code tab');
  }
  if (!elements['canvas-live-preview-iframe'].src.includes('_t=')) {
    throw new Error('Preview iframe URL was not cache-busted');
  }

  // 3. Failing verification switches user to terminal so errors are visible immediately, while Live Preview remains visible
  sandbox.updateAgenticCodeCanvasFromArtifact({
    project_name: 'Macro Tracker',
    project_slug: 'macro_tracker',
    project_dir: '/tmp/macro_tracker',
    live_url: '/projects/macro_tracker/index.html',
    changed_files: ['styles.css'],
    tests_run: 4,
    test_passed: false,
    diag_errors: ['CSS brace mismatch'],
    canvas_tab: 'terminal'
  });
  await new Promise(r => setTimeout(r, 40));
  if (sandbox.window._canvasState.activeTab !== 'terminal') {
    throw new Error('Expected terminal focus on failed verification, got ' + sandbox.window._canvasState.activeTab);
  }
  if (elements['canvas-pane-preview'].style.display !== 'flex' || elements['canvas-pane-terminal'].style.display !== 'flex') {
    throw new Error('Expected both Live Preview and Terminal panes visible on failure');
  }
  if (!elements['canvas-terminal-output'].textContent.includes('CSS brace mismatch')) {
    throw new Error('Diagnostic error not printed in terminal output');
  }

  // 3b. Manual workspace without slug still gets /api/projects/builder/live-preview iframe URL
  await sandbox.openAgenticCodeCanvas({ project_name: 'Custom Dir', project_dir: '/tmp/custom dir' }, 'code');
  if (!elements['canvas-live-preview-iframe'].src.includes('/api/projects/builder/live-preview?folder_path=')) {
    throw new Error('Expected live-preview fallback URL for folder_path without slug, got ' + elements['canvas-live-preview-iframe'].src);
  }
  if (elements['canvas-pane-preview'].style.display !== 'flex') {
    throw new Error('Expected Live Preview visible on custom workspace');
  }
  sandbox.toggleCanvasAlwaysPreview();
  if (elements['canvas-pane-preview'].style.display !== 'none') throw new Error('Toggle did not unpin split preview');
  sandbox.toggleCanvasAlwaysPreview();
  if (elements['canvas-pane-preview'].style.display !== 'flex') throw new Error('Toggle did not re-pin split preview');

  // 4. UI Score pill updates on low-score tick & triggerCanvasUiSelfImprove sends live iframe observations
  sandbox.updateAgenticCodeCanvasFromArtifact({
    project_name: 'Macro Tracker',
    project_slug: 'macro_tracker',
    project_dir: '/tmp/macro_tracker',
    live_url: '/projects/macro_tracker/index.html',
    changed_files: ['styles.css'],
    tests_run: 4,
    test_passed: true,
    ui_score: 62,
    ui_passed: false,
    canvas_tab: 'preview'
  });
  await new Promise(r => setTimeout(r, 40));
  if (elements['canvas-ui-score-pill'].style.display !== 'inline-block' || !elements['canvas-ui-score-pill'].textContent.includes('62/100')) {
    throw new Error('Expected UI score pill 62/100, got ' + elements['canvas-ui-score-pill'].textContent);
  }
  await sandbox.triggerCanvasUiSelfImprove();
  if (improveUiCalls.length !== 1) throw new Error('Expected 1 improve-ui call, got ' + improveUiCalls.length);
  const obsSent = improveUiCalls[0].canvas_observations || [];
  if (!obsSent.some(s => s.includes('horizontal overflow')) || !obsSent.some(s => s.includes('undefined'))) {
    throw new Error('Expected live iframe overflow & undefined observations, got ' + JSON.stringify(obsSent));
  }
  if (!elements['canvas-ui-score-pill'].textContent.includes('94/100')) {
    throw new Error('Expected UI score pill updated to 94/100 after self-improve, got ' + elements['canvas-ui-score-pill'].textContent);
  }
  console.log('CANVAS_VM_OK');
})().catch(e => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run([node_bin, "-e", js_harness, root], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, msg=f"Canvas VM test failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("CANVAS_VM_OK", proc.stdout)


class UiCanvasSelfImproveLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.perm_mgr = get_folder_permission_manager()
        self.prev_active = self.perm_mgr.get_active_folder()
        self.tmp_root = tempfile.mkdtemp(prefix="slm_ui_critic_")
        self.proj_dir = os.path.join(self.tmp_root, "broken_ui_demo")
        os.makedirs(os.path.join(self.proj_dir, "tests"), exist_ok=True)
        self.perm_mgr.grant_permission(
            self.proj_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
            project_name="Broken UI Demo",
            project_slug="broken_ui_demo",
            set_active=True,
            create_if_missing=True,
        )
        self.perm_mgr.register_project_location("broken_ui_demo", self.proj_dir, "Broken UI Demo")

        with open(os.path.join(self.proj_dir, "engine.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "class DemoWidgetEngine:\n"
                "    def __init__(self):\n"
                "        self.items = []\n"
                "    def handle_action(self, payload):\n"
                "        act = (payload or {}).get('action', 'get_state')\n"
                "        if act == 'add_item':\n"
                "            label = str((payload or {}).get('label') or '').strip()\n"
                "            if label:\n"
                "                self.items.append({'label': label})\n"
                "        return {'items': list(self.items), 'count': len(self.items)}\n"
            )
        with open(os.path.join(self.proj_dir, "tests", "test_app.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "import os, sys, unittest\n"
                "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
                "from engine import DemoWidgetEngine\n"
                "class TestWidget(unittest.TestCase):\n"
                "    def test_add_item(self):\n"
                "        e = DemoWidgetEngine()\n"
                "        res = e.handle_action({'action': 'add_item', 'label': 'Alpha'})\n"
                "        self.assertEqual(res['count'], 1)\n"
            )
        self._write_broken_ui()

    def tearDown(self) -> None:
        self.perm_mgr.revoke_permission(self.proj_dir)
        self.perm_mgr.set_active_folder(self.prev_active or None)
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def _write_broken_ui(self) -> None:
        with open(os.path.join(self.proj_dir, "styles.css"), "w", encoding="utf-8") as fh:
            fh.write("/* intentionally unstyled */\n")
        with open(os.path.join(self.proj_dir, "app.js"), "w", encoding="utf-8") as fh:
            fh.write("missingBootHook();\n")
        with open(os.path.join(self.proj_dir, "index.html"), "w", encoding="utf-8") as fh:
            fh.write(
                "<!DOCTYPE html><html><head><link rel='stylesheet' href='styles.css'></head><body>"
                "<div style='width: 2200px'><h1>Broken Demo</h1><p id='status'>undefined</p>"
                "<input id='item-input' type='text' value=''/><button id='add-btn' type='button'>Add</button></div>"
                "<script src='app.js'></script></body></html>\n"
            )

    @staticmethod
    def _mock_ui_repair_slm(self_arch, system_prompt="", user_prompt="", **kwargs):
        return (
            "===FILE: index.html===\n"
            "```html\n"
            "<!DOCTYPE html>\n"
            "<html lang='en'>\n"
            "<head>\n"
            "  <meta charset='UTF-8'>\n"
            "  <meta name='viewport' content='width=device-width, initial-scale=1.0'>\n"
            "  <title>Polished Demo Workspace</title>\n"
            "  <link rel='stylesheet' href='styles.css'>\n"
            "</head>\n"
            "<body>\n"
            "  <main class='app-shell'>\n"
            "    <header class='app-header'><h1>Demo Task Console</h1><p id='status' class='status-pill'>Ready · 0 items</p></header>\n"
            "    <section class='controls-row'>\n"
            "      <input id='item-input' type='text' placeholder='Enter task label...' value=''>\n"
            "      <button id='add-btn' type='button'>Add Item</button>\n"
            "    </section>\n"
            "    <ul id='items-list' class='items-list'></ul>\n"
            "  </main>\n"
            "  <script src='app.js'></script>\n"
            "</body>\n"
            "</html>\n"
            "```\n\n"
            "===FILE: styles.css===\n"
            "```css\n"
            ":root { color-scheme: light; }\n"
            "* { box-sizing: border-box; }\n"
            "body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #f8fafc; color: #0f172a; padding: 24px; }\n"
            ".app-shell { max-width: 720px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 24px; }\n"
            ".app-header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }\n"
            ".status-pill { font-size: 13px; padding: 4px 10px; border-radius: 999px; background: #eef2ff; color: #3730a3; margin: 0; }\n"
            ".controls-row { display: flex; gap: 10px; flex-wrap: wrap; }\n"
            "input { flex: 1; min-width: 180px; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; }\n"
            "button { background: #4f46e5; color: #ffffff; border: none; border-radius: 8px; padding: 10px 16px; font-weight: 600; cursor: pointer; }\n"
            ".items-list { margin-top: 16px; padding-left: 18px; }\n"
            "```\n\n"
            "===FILE: app.js===\n"
            "```javascript\n"
            "async function refreshState() {\n"
            "  const status = document.getElementById('status');\n"
            "  try {\n"
            "    const res = await fetch('/api/projects/broken_ui_demo/action', {\n"
            "      method: 'POST',\n"
            "      headers: { 'Content-Type': 'application/json' },\n"
            "      body: JSON.stringify({ action: 'get_state' })\n"
            "    });\n"
            "    if (!res.ok) return;\n"
            "    const data = await res.json();\n"
            "    if (status) status.textContent = 'Items: ' + String(data.count || 0);\n"
            "  } catch (err) {}\n"
            "}\n"
            "document.addEventListener('DOMContentLoaded', () => {\n"
            "  refreshState();\n"
            "  const btn = document.getElementById('add-btn');\n"
            "  if (btn) {\n"
            "    btn.addEventListener('click', async () => {\n"
            "      const inp = document.getElementById('item-input');\n"
            "      const label = (inp && inp.value || '').trim() || 'Sample Item';\n"
            "      try {\n"
            "        await fetch('/api/projects/broken_ui_demo/action', {\n"
            "          method: 'POST',\n"
            "          headers: { 'Content-Type': 'application/json' },\n"
            "          body: JSON.stringify({ action: 'add_item', label })\n"
            "        });\n"
            "      } catch (err) {}\n"
            "      if (inp) inp.value = '';\n"
            "      await refreshState();\n"
            "    });\n"
            "  }\n"
            "});\n"
            "```\n",
            "mock-slm",
            "mock",
        )

    def test_real_playwright_detects_broken_ui_and_slm_self_improves_until_good(self):
        # 1. Real headless browser critic catches runtime error, 0 CSS rules, horizontal overflow & leaked 'undefined'
        initial_rep = inspect_built_app_ui(
            project_dir=self.proj_dir,
            proj_slug="broken_ui_demo",
            html_entry="index.html",
            target_score=85,
        )
        self.assertTrue(
            initial_rep.backend_used.startswith("playwright"),
            f"Expected real headless Playwright Chrome critic, got {initial_rep.backend_used}",
        )
        self.assertFalse(initial_rep.passed)
        self.assertLess(initial_rep.score, 85)
        self.assertTrue(any("missingBootHook" in e for e in initial_rep.page_errors), initial_rep.page_errors)
        self.assertTrue(initial_rep.desktop_metrics.get("horizontalOverflow"), initial_rep.desktop_metrics)
        self.assertEqual(initial_rep.desktop_metrics.get("cssRulesCount"), 0)
        self.assertTrue(os.path.isfile(initial_rep.screenshot_path))

        # 2. Run iterative UI self-improvement until score >= 85 and live ARTIFACT_CREATED updates emit per pass
        bus = get_event_bus()
        run_id = f"ui_loop_{uuid.uuid4().hex[:8]}"
        q = bus.subscribe_run_queue(run_id)
        arch = AgenticSoftwareArchitect(workspace_dir=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=self._mock_ui_repair_slm):
            _, res = arch.improve_ui_until_good(
                project_dir=self.proj_dir,
                instruction="check ui on canvas and improve it until it is good",
                session_id="ui_loop_sess",
                run_id=run_id,
                max_iterations=3,
                target_score=85,
            )

        events = []
        while not q.empty():
            events.append(q.get_nowait())
        bus.unsubscribe_run_queue(run_id, q)

        so = res.structured_output or {}
        rep = so.get("ui_report") or {}
        self.assertEqual(res.mode, "ui_self_improved")
        self.assertTrue(so.get("ui_passed"), rep)
        self.assertGreaterEqual(so.get("ui_score", 0), 85)
        self.assertTrue(so.get("test_passed"))
        self.assertEqual(rep.get("iterations_run"), 2)
        self.assertFalse(rep["history"][0]["passed"])
        self.assertTrue(rep["history"][1]["passed"])

        ev_list = [
            e for e in events
            if e.event_type == EventType.ARTIFACT_CREATED and e.payload.get("kind") == "project_canvas_update"
        ]
        self.assertEqual(len(ev_list), 2, f"Expected Pass 1 fail + Pass 2 good Canvas artifacts, got {len(ev_list)}")
        self.assertFalse(ev_list[0].payload.get("ui_passed"))
        self.assertTrue(ev_list[1].payload.get("ui_passed"))
        self.assertGreaterEqual(ev_list[1].payload.get("ui_score", 0), 85)

    def test_api_inspect_improve_screenshot_and_state_machine_routing(self):
        self.assertTrue(is_ui_self_improve_request("it should be able to check ui on canvas and self improve until it is good"))
        self.assertTrue(is_ui_self_improve_request("check ui on canvas and fix overflow"))
        self.assertFalse(is_ui_self_improve_request("optimize SQLite query in engine.py"))

        client = TestClient(app, headers={"Authorization": f"Bearer {get_or_create_server_api_token()}"})

        # Reject engine directory inspection cleanly
        bad_res = client.post("/api/projects/builder/inspect-ui", json={"folder_path": os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))})
        self.assertEqual(bad_res.status_code, 400)

        # Inspect broken UI via API + fetch generated PNG screenshot
        insp_res = client.post(
            "/api/projects/builder/inspect-ui",
            json={
                "folder_path": self.proj_dir,
                "project_slug": "broken_ui_demo",
                "canvas_observations": ["Live Canvas preview has horizontal overflow."],
            },
        )
        self.assertEqual(insp_res.status_code, 200)
        insp_data = insp_res.json()
        self.assertFalse(insp_data["ui_passed"])
        self.assertIn("Live Canvas preview has horizontal overflow.", insp_data["ui_report"]["canvas_observations"])

        shot_res = client.get("/api/projects/broken_ui_demo/ui-screenshot")
        self.assertEqual(shot_res.status_code, 200)
        self.assertEqual(shot_res.headers.get("content-type"), "image/png")
        self.assertIn("no-store", shot_res.headers.get("cache-control", ""))

        # Reset broken files & trigger API improve-ui endpoint
        self._write_broken_ui()
        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=self._mock_ui_repair_slm):
            imp_res = client.post(
                "/api/projects/builder/improve-ui",
                json={"folder_path": self.proj_dir, "project_slug": "broken_ui_demo", "max_iterations": 3, "target_score": 85},
            )
        self.assertEqual(imp_res.status_code, 200)
        imp_data = imp_res.json()
        self.assertTrue(imp_data["ui_passed"])
        self.assertGreaterEqual(imp_data["ui_score"], 85)
        self.assertTrue(any(f in imp_data["changed_files"] for f in ("index.html", "styles.css", "app.js")))

        # Reset broken files & verify TurnStateMachine natural-language chat routing calls UI self-improvement loop
        self._write_broken_ui()
        stm = TurnStateMachine()
        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=self._mock_ui_repair_slm):
            out = stm.run_turn(
                "check ui on canvas and self improve until it is good",
                session_id=f"ui_stm_{uuid.uuid4().hex[:8]}",
                interaction_mode="agent",
                active_project_dir=self.proj_dir,
            )
        self.assertEqual(out.mode, "ui_self_improved")
        self.assertTrue(out.structured_output.get("ui_passed"))
        self.assertGreaterEqual(out.structured_output.get("ui_score", 0), 85)


class ContextualAppFollowupAndTypoRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.perm_mgr = get_folder_permission_manager()
        self.prev_active = self.perm_mgr.get_active_folder()
        self.tmp_root = tempfile.mkdtemp(prefix="slm_ctx_app_")
        self.fin_dir = os.path.join(self.tmp_root, "personal_finance_optimizer_app")
        self.habit_dir = os.path.join(self.tmp_root, "habit_tracker_app")
        for d in (self.fin_dir, self.habit_dir):
            os.makedirs(os.path.join(d, "tests"), exist_ok=True)

        self.perm_mgr.grant_permission(
            self.fin_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
            project_name="Personal Finance Optimizer",
            project_slug="personal_finance_optimizer_app",
            set_active=True,
            create_if_missing=True,
        )
        self.perm_mgr.register_project_location("personal_finance_optimizer_app", self.fin_dir, "Personal Finance Optimizer")
        self.perm_mgr.grant_permission(
            self.habit_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
            project_name="Habit Tracker",
            project_slug="habit_tracker_app",
            set_active=False,
            create_if_missing=True,
        )
        self.perm_mgr.register_project_location("habit_tracker_app", self.habit_dir, "Habit Tracker")

        with open(os.path.join(self.fin_dir, "engine.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "class FinanceOptimizerEngine:\n"
                "    def handle_action(self, payload):\n"
                "        return {'savings_rate': 0.25, 'status': 'ok'}\n"
            )
        with open(os.path.join(self.fin_dir, "tests", "test_fin.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "import os, sys, unittest\n"
                "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
                "from engine import FinanceOptimizerEngine\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertEqual(FinanceOptimizerEngine().handle_action({})['status'], 'ok')\n"
            )
        with open(os.path.join(self.fin_dir, "styles.css"), "w", encoding="utf-8") as fh:
            fh.write(
                "body { margin: 0; font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; }\n"
                ".panel { max-width: 760px; margin: 24px auto; padding: 20px; background: #fff; border-radius: 12px; }\n"
                "button { background: #4f46e5; color: #fff; padding: 8px 14px; border: none; border-radius: 8px; }\n"
            )
        with open(os.path.join(self.fin_dir, "index.html"), "w", encoding="utf-8") as fh:
            fh.write(
                "<!DOCTYPE html><html><head><title>Personal Finance Optimizer</title>"
                "<link rel='stylesheet' href='styles.css'></head>"
                "<body><main class='panel'><h1>Personal Finance Optimizer</h1>"
                "<p>Ready to optimize budgets.</p><button type='button'>Optimize</button></main></body></html>\n"
            )
        with open(os.path.join(self.habit_dir, "engine.py"), "w", encoding="utf-8") as fh:
            fh.write("class HabitEngine:\n    def handle_action(self, p): return {'ok': True}\n")

    def tearDown(self) -> None:
        self.perm_mgr.revoke_permission(self.fin_dir)
        self.perm_mgr.revoke_permission(self.habit_dir)
        self.perm_mgr.set_active_folder(self.prev_active or None)
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_contextual_active_app_routing_and_typo_tolerance(self):
        # 1. Typo + partial name ("rin finance optimizer") resolves specifically to personal_finance_optimizer_app even without active_project_dir
        matched_dir, ctx = resolve_active_project_for_query(
            "rin finance optimizer",
            active_project_dir=self.habit_dir,
            perm_mgr=self.perm_mgr,
            default_projects_root=self.tmp_root,
        )
        self.assertEqual(os.path.realpath(matched_dir), os.path.realpath(self.fin_dir))
        self.assertEqual(classify_active_app_query("rin finance optimizer", matched_dir, ctx, has_active_project=True), "run_verify")
        self.assertEqual(classify_active_app_query("opne it", self.fin_dir, ctx, has_active_project=True), "run_verify")
        self.assertEqual(classify_active_app_query("finance optimizer", self.fin_dir, ctx, has_active_project=True), "run_verify")

        # 2. Natural contextual feature / bug prompts without rigid leading verb classify as modify
        self.assertEqual(classify_active_app_query("dark mode", self.fin_dir, ctx, has_active_project=True), "modify")
        self.assertEqual(classify_active_app_query("the chart button doesn't work", self.fin_dir, ctx, has_active_project=True), "modify")
        self.assertEqual(classify_active_app_query("add SIP calculator to finance optimizer", self.fin_dir, ctx, has_active_project=True), "modify")

        # 3. Unrelated chat, trivia, and brand-new unrelated app builds are NOT hijacked
        self.assertEqual(classify_active_app_query("hi", self.fin_dir, ctx, has_active_project=True), "none")
        self.assertEqual(classify_active_app_query("who built you", self.fin_dir, ctx, has_active_project=True), "none")
        self.assertEqual(classify_active_app_query("what is the capital of France", self.fin_dir, ctx, has_active_project=True), "none")
        self.assertEqual(classify_active_app_query("build a brand new tic tac toe web game", self.fin_dir, ctx, has_active_project=True), "none")

        # 4. End-to-end TurnStateMachine: "rin finance optimizer" executes tests, audits UI, and mounts Canvas (instead of direct_assistant refusal!)
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        stale_legacy_path = os.path.join(repo_root, "projects", "personal_finance_optimizer_app")
        stm = TurnStateMachine()
        bus = get_event_bus()
        run_id = f"run_rin_{uuid.uuid4().hex[:8]}"
        q = bus.subscribe_run_queue(run_id)
        out = stm.run_turn(
            "rin finance optimizer",
            session_id=f"sess_rin_{uuid.uuid4().hex[:8]}",
            run_id=run_id,
            interaction_mode="agent",
            active_project_dir=stale_legacy_path,
        )
        events = []
        while not q.empty():
            events.append(q.get_nowait())
        bus.unsubscribe_run_queue(run_id, q)

        self.assertEqual(out.mode, "active_app_verified")
        self.assertEqual(out.structured_output.get("project_slug"), "personal_finance_optimizer_app")
        self.assertTrue(out.structured_output.get("test_passed"))
        self.assertTrue(out.structured_output.get("open_canvas"))
        self.assertTrue(any(e.event_type == EventType.ARTIFACT_CREATED for e in events))

        # 5. End-to-end TurnStateMachine: short contextual noun/style phrase "dark mode" routes to iterative_slm_edit
        def _mock_dark_mode(self_arch, system_prompt="", user_prompt="", **kwargs):
            return (
                "===FILE: styles.css===\n"
                "```css\n"
                "body { margin: 0; font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; }\n"
                ".panel { max-width: 760px; margin: 24px auto; padding: 20px; background: #1e293b; border-radius: 12px; }\n"
                "button { background: #6366f1; color: #fff; padding: 8px 14px; border: none; border-radius: 8px; }\n"
                "```\n",
                "mock-slm",
                "mock",
            )

        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_mock_dark_mode):
            out_dark = stm.run_turn(
                "dark mode",
                session_id=f"sess_dark_{uuid.uuid4().hex[:8]}",
                interaction_mode="agent",
                active_project_dir=self.fin_dir,
            )
        self.assertEqual(out_dark.mode, "iterative_slm_edit")
        self.assertIn("styles.css", out_dark.structured_output.get("changed_files", []))
        self.assertTrue(out_dark.structured_output.get("test_passed"))


class LiveAppRunnerAndCanvasRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.perm_mgr = get_folder_permission_manager()
        self.prev_active = self.perm_mgr.get_active_folder()
        self.tmp_root = tempfile.mkdtemp(prefix="slm_run_app_")
        self.noise_dir = os.path.join(self.tmp_root, "empty_noise_dir")
        self.flask_dir = os.path.join(self.tmp_root, "flask_budget_app")
        self.stdlib_dir = os.path.join(self.tmp_root, "stdlib_notes_app")
        os.makedirs(self.noise_dir, exist_ok=True)
        os.makedirs(os.path.join(self.flask_dir, "tests"), exist_ok=True)
        os.makedirs(os.path.join(self.stdlib_dir, "tests"), exist_ok=True)

        with open(os.path.join(self.flask_dir, "server.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "from flask import Flask, jsonify, request\n"
                "app = Flask(__name__)\n"
                "ITEMS = []\n"
                "@app.route('/api/health')\n"
                "def health():\n"
                "    return jsonify({'status': 'ok'})\n"
                "@app.route('/api/action', methods=['POST'])\n"
                "def action():\n"
                "    data = request.get_json(force=True, silent=True) or {}\n"
                "    act = data.get('action', 'get_state')\n"
                "    if act == 'add':\n"
                "        ITEMS.append(data.get('name', 'item'))\n"
                "    return jsonify({'status': 'ok', 'items': list(ITEMS), 'count': len(ITEMS)})\n"
            )
        with open(os.path.join(self.flask_dir, "index.html"), "w", encoding="utf-8") as fh:
            fh.write("<!DOCTYPE html><html><body><main><h1>Flask Budget</h1><p>Ready</p></main></body></html>\n")
        with open(os.path.join(self.flask_dir, "tests", "test_ok.py"), "w", encoding="utf-8") as fh:
            fh.write("import unittest\nclass T(unittest.TestCase):\n    def test_pass(self): self.assertTrue(True)\n")

        with open(os.path.join(self.stdlib_dir, "server.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "import json\n"
                "from http.server import BaseHTTPRequestHandler\n"
                "class AppHandler(BaseHTTPRequestHandler):\n"
                "    def do_GET(self):\n"
                "        body = json.dumps({'status': 'ok'}).encode('utf-8')\n"
                "        self.send_response(200)\n"
                "        self.send_header('Content-Type', 'application/json')\n"
                "        self.send_header('Content-Length', str(len(body)))\n"
                "        self.end_headers()\n"
                "        self.wfile.write(body)\n"
                "    def do_POST(self):\n"
                "        n = int(self.headers.get('Content-Length', '0') or '0')\n"
                "        raw = self.rfile.read(n).decode('utf-8', 'replace')\n"
                "        data = json.loads(raw or '{}')\n"
                "        body = json.dumps({'status': 'ok', 'echo': data.get('action')}).encode('utf-8')\n"
                "        self.send_response(200)\n"
                "        self.send_header('Content-Type', 'application/json')\n"
                "        self.send_header('Content-Length', str(len(body)))\n"
                "        self.end_headers()\n"
                "        self.wfile.write(body)\n"
            )
        with open(os.path.join(self.stdlib_dir, "index.html"), "w", encoding="utf-8") as fh:
            fh.write("<!DOCTYPE html><html><body><main><h1>Stdlib Notes</h1></main></body></html>\n")

        self.perm_mgr.grant_permission(
            self.flask_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
            project_name="Flask Budget App",
            project_slug="flask_budget_app",
            set_active=True,
            create_if_missing=True,
        )
        self.perm_mgr.register_project_location("flask_budget_app", self.flask_dir, "Flask Budget App")
        self.perm_mgr.grant_permission(
            self.stdlib_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
            project_name="Stdlib Notes App",
            project_slug="stdlib_notes_app",
            set_active=False,
            create_if_missing=True,
        )
        self.perm_mgr.register_project_location("stdlib_notes_app", self.stdlib_dir, "Stdlib Notes App")
        self.perm_mgr.grant_permission(
            self.noise_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
            project_name="Empty Noise",
            project_slug="empty_noise_dir",
            set_active=False,
            create_if_missing=True,
        )

    def tearDown(self) -> None:
        from slm_harness.tools.app_runner import get_app_runner

        runner = get_app_runner()
        runner.stop_app(self.flask_dir)
        runner.stop_app(self.stdlib_dir)
        for d in (self.flask_dir, self.stdlib_dir, self.noise_dir):
            self.perm_mgr.revoke_permission(d)
        self.perm_mgr.set_active_folder(self.prev_active or None)
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_run_app_routing_priority_and_pruning(self):
        from slm_harness.governance.policy import FolderPermissionManager
        from slm_harness.orchestrator.cascade_router import CascadeRouter, ExecutionMode

        router = CascadeRouter()
        for q in ("run the app", "start app", "launch the server", "stop the app"):
            dec = router.route(q)
            self.assertEqual(dec.primary_agent, "slm_cli_agent", msg=f"Query {q!r} routed to {dec.primary_agent}")
            self.assertEqual(dec.mode, ExecutionMode.REACT_LOOP)
            self.assertNotEqual(dec.primary_agent, "slm_web_agent")
        self.assertNotEqual(router.route("what is a local server").stage_used, "stage1_run_app_intent")

        # Empty noise dir should never beat a built app even when active folder or candidates[0] has noise
        matched_dir, _ = resolve_active_project_for_query(
            "run the app",
            active_project_dir="",
            perm_mgr=self.perm_mgr,
            default_projects_root=self.tmp_root,
        )
        self.assertIn(os.path.realpath(matched_dir), (os.path.realpath(self.flask_dir), os.path.realpath(self.stdlib_dir)))

        # Deleted temp folders are automatically pruned when FolderPermissionManager loads store
        store_path = os.path.join(self.tmp_root, "perms.json")
        dead_dir = os.path.join(self.tmp_root, "deleted_temp_app")
        os.makedirs(dead_dir, exist_ok=True)
        pm = FolderPermissionManager(store_path=store_path)
        pm.grant_permission(dead_dir, project_name="Dead App", project_slug="dead_app", create_if_missing=True)
        shutil.rmtree(dead_dir)
        pm_reloaded = FolderPermissionManager(store_path=store_path)
        self.assertEqual(pm_reloaded.list_granted_folders(), [])
        self.assertIsNone(pm_reloaded.get_active_folder())

    def test_live_app_runner_api_routes_and_state_machine_run_stop(self):
        client = TestClient(app, headers={"Authorization": f"Bearer {get_or_create_server_api_token()}"})

        # 1. Start Flask-compat app via /api/projects/builder/run -> state & action proxy
        r_run = client.post("/api/projects/builder/run", json={"folder_path": self.flask_dir, "project_slug": "flask_budget_app"})
        self.assertEqual(r_run.status_code, 200)
        d_run = r_run.json()
        self.assertTrue(d_run.get("running"), msg=d_run)
        self.assertTrue(d_run.get("health_ok"), msg=d_run)
        self.assertTrue(d_run.get("action_ok"), msg=d_run)

        r_st = client.get("/api/projects/builder/run-status", params={"folder_path": self.flask_dir, "project_slug": "flask_budget_app"})
        self.assertEqual(r_st.status_code, 200)
        self.assertTrue(r_st.json().get("running"))

        r_add = client.post("/api/projects/flask_budget_app/action", json={"action": "add", "name": "Groceries"})
        self.assertEqual(r_add.status_code, 200)
        self.assertEqual(r_add.json().get("items"), ["Groceries"])
        r_get = client.post("/api/projects/flask_budget_app/action", json={"action": "get_state"})
        self.assertEqual(r_get.json().get("count"), 1)

        r_state = client.get("/api/projects/builder/state")
        self.assertEqual(r_state.status_code, 200)
        self.assertTrue((r_state.json().get("latest_project") or {}).get("runtime_status", {}).get("running"))

        r_stop = client.post("/api/projects/builder/stop", json={"folder_path": self.flask_dir, "project_slug": "flask_budget_app"})
        self.assertEqual(r_stop.status_code, 200)
        self.assertFalse(r_stop.json().get("running"))

        # 2. Stdlib BaseHTTPRequestHandler app also starts cleanly
        r_std = client.post("/api/projects/builder/run", json={"folder_path": self.stdlib_dir, "project_slug": "stdlib_notes_app"})
        self.assertEqual(r_std.status_code, 200)
        self.assertTrue(r_std.json().get("running"), msg=r_std.json())
        client.post("/api/projects/builder/stop", json={"folder_path": self.stdlib_dir, "project_slug": "stdlib_notes_app"})

        # 3. End-to-end TurnStateMachine "run the app" & "stop the app" with empty active_project_dir
        stm = TurnStateMachine()
        sess = f"sess_run_app_{uuid.uuid4().hex[:8]}"
        out_run = stm.run_turn("run the app", session_id=sess, interaction_mode="agent", active_project_dir="")
        self.assertEqual(out_run.mode, "active_app_verified")
        self.assertEqual(out_run.agent_used, "slm_cli_agent")
        self.assertTrue(out_run.structured_output.get("app_running"))

        out_stop = stm.run_turn("stop the app", session_id=sess, interaction_mode="agent", active_project_dir="")
        self.assertEqual(out_stop.mode, "active_app_stopped")
        self.assertFalse(out_stop.structured_output.get("app_running"))

        # 4. Graceful empty-workspace response when no built app exists anywhere
        empty_only = os.path.join(self.tmp_root, "no_apps_here")
        os.makedirs(empty_only, exist_ok=True)
        with patch("slm_harness.kernel.state_machine.resolve_active_project_for_query", return_value=("", {})), \
             patch("slm_harness.tools.project_builder.LocalProjectBuilder._find_latest_existing_project", return_value=("", "", "")):
            out_missing = stm.run_turn("run the app", session_id=f"sess_miss_{uuid.uuid4().hex[:8]}", interaction_mode="agent", active_project_dir=empty_only)
        self.assertEqual(out_missing.mode, "active_app_missing")
        self.assertEqual(out_missing.agent_used, "slm_cli_agent")
        self.assertNotEqual(out_missing.agent_used, "slm_web_agent")

    def test_canvas_live_run_controls_and_app_card_button(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(root, "website", "app.js"), encoding="utf-8") as fh:
            app_js = fh.read()
        self.assertIn("runCanvasActiveApp", app_js)
        self.assertIn("Run App", app_js)

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin)
        js_harness = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const root = process.argv[1];
const html = fs.readFileSync(path.join(root, 'website', 'chat.html'), 'utf8');
const scripts = [...html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)]
  .filter(m => !m[1].includes('application/ld+json') && m[2].trim());
const scriptMatch = scripts.find(m => m[2].includes('runCanvasActiveApp'));
if (!scriptMatch) throw new Error('Canvas script block not found');
const scriptCode = scriptMatch[2];

function makeEl(id) {
  return {
    id, style: {}, dataset: {}, value: '', textContent: '', innerHTML: '', src: '', srcdoc: '',
    href: '', disabled: false, title: '', scrollTop: 0, scrollHeight: 100, children: [],
    classList: { add() {}, remove() {} },
    appendChild(c) { this.children.push(c); },
    focus() {},
    querySelectorAll() { return []; },
  };
}
const elements = {};
for (const id of [
  'agentic-code-canvas', 'canvas-project-title', 'canvas-project-dir', 'canvas-live-preview-iframe',
  'canvas-preview-url-bar', 'canvas-external-link', 'canvas-pane-preview', 'canvas-pane-code',
  'canvas-pane-terminal', 'canvas-tab-btn-preview', 'canvas-tab-btn-code', 'canvas-tab-btn-terminal',
  'canvas-change-status-bar', 'canvas-changed-files-pills', 'canvas-test-status-pill',
  'canvas-ui-score-pill', 'canvas-runtime-pill', 'canvas-btn-run-app', 'canvas-pin-preview-btn',
  'canvas-terminal-output', 'canvas-file-list'
]) elements[id] = makeEl(id);

const fetchCalls = [];
const sandbox = {
  console, setTimeout, clearTimeout, encodeURIComponent, decodeURIComponent, JSON, Array, Object, Boolean, Number, String, Date, Promise, Error, Math,
  location: { origin: 'http://127.0.0.1:8000', pathname: '/chat', search: '' },
  document: {
    getElementById: (id) => elements[id] || null,
    createElement: (tag) => makeEl(tag),
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener: () => {},
  },
  localStorage: { getItem: () => null, setItem: () => {} },
  fetch: async (url, opts) => {
    fetchCalls.push({ url, opts });
    if (url === '/api/projects/builder/run') {
      return {
        json: async () => ({
          status: 'ok', running: true, port: 51234, project_dir: '/tmp/flask_budget_app',
          project_slug: 'flask_budget_app', live_url: '/projects/flask_budget_app/index.html',
          execution_mode: 'subprocess', logs: '[runner] Live health check passed (200 OK)'
        })
      };
    }
    if (url === '/api/projects/builder/stop') {
      return {
        json: async () => ({
          status: 'ok', running: false, project_dir: '/tmp/flask_budget_app',
          project_slug: 'flask_budget_app', logs: '[runner] Stopped application process cleanly.'
        })
      };
    }
    return { json: async () => ({ status: 'ok', files: [] }) };
  },
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(scriptCode, sandbox);

(async () => {
  await sandbox.runCanvasActiveApp({
    project_name: 'Flask Budget App',
    project_slug: 'flask_budget_app',
    project_dir: '/tmp/flask_budget_app',
    live_url: '/projects/flask_budget_app/index.html',
  });
  if (!sandbox.window._canvasState.appRunning) throw new Error('Expected appRunning=true after runCanvasActiveApp');
  if (!elements['canvas-btn-run-app'].textContent.includes('Stop App')) throw new Error('Expected Stop App label, got ' + elements['canvas-btn-run-app'].textContent);
  if (!elements['canvas-runtime-pill'].textContent.includes('Running :51234')) throw new Error('Expected Running :51234 pill, got ' + elements['canvas-runtime-pill'].textContent);
  if (!elements['canvas-terminal-output'].textContent.includes('Live health check passed')) throw new Error('Expected runtime logs in terminal');
  if (elements['canvas-pane-preview'].style.display !== 'flex') throw new Error('Expected Live Preview visible');

  await sandbox.stopCanvasActiveApp();
  if (sandbox.window._canvasState.appRunning) throw new Error('Expected appRunning=false after stopCanvasActiveApp');
  if (!elements['canvas-btn-run-app'].textContent.includes('Run App')) throw new Error('Expected Run App label after stop');
  if (!elements['canvas-runtime-pill'].textContent.includes('App Stopped')) throw new Error('Expected App Stopped pill');
  console.log('CANVAS_RUN_VM_OK');
})().catch(e => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run([node_bin, "-e", js_harness, root], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, msg=f"Canvas Run VM failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("CANVAS_RUN_VM_OK", proc.stdout)


class BlankUiAndScreenshotHealingTests(unittest.TestCase):
    def setUp(self) -> None:
        from slm_harness.governance.policy import get_folder_permission_manager

        self.perm_mgr = get_folder_permission_manager()
        self.prev_active = self.perm_mgr.get_active_folder()
        self.tmp_root = tempfile.mkdtemp(prefix="slm_heal_tests_")
        self.proj_dir = os.path.join(self.tmp_root, "financeanalyzer_pro_app")
        os.makedirs(os.path.join(self.proj_dir, "tests"), exist_ok=True)
        self.perm_mgr.grant_permission(
            self.proj_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True, "full_access": True},
            project_name="FinanceAnalyzer Pro",
            project_slug="financeanalyzer_pro_app",
            set_active=True,
            create_if_missing=True,
        )
        self.perm_mgr.register_project_location("financeanalyzer_pro_app", self.proj_dir, "FinanceAnalyzer Pro")

    def tearDown(self) -> None:
        from slm_harness.tools.app_runner import get_app_runner

        get_app_runner().stop_app(self.proj_dir)
        self.perm_mgr.revoke_permission(self.proj_dir)
        self.perm_mgr.set_active_folder(self.prev_active or None)
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    @staticmethod
    def _write_tiny_png(path: str) -> None:
        import base64

        png_1x1 = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        )
        with open(path, "wb") as fh:
            fh.write(png_1x1)

    def test_truncation_undefined_methods_and_html_body_detection(self):
        from slm_harness.tools.agentic_architect import (
            AgenticSoftwareArchitect,
            _find_undefined_self_methods,
            _python_ast_trailing_truncation_reason,
            check_html_css_structure,
            code_looks_truncated_for_file,
        )

        # Python AST-valid yet truncated patterns observed in production failure
        self.assertTrue(
            code_looks_truncated_for_file(
                "engine.py",
                "class FinanceEngine:\n    def categorize(self):\n        # Aggregate\n",
            )
        )
        self.assertTrue(code_looks_truncated_for_file("tests/test_phase1.py", "def test_a():\n    assert True\n#\n"))
        self.assertTrue(code_looks_truncated_for_file("tests/test_phase2.py", "def test_b():\n    seasonal_rec\n"))
        self.assertTrue(
            code_looks_truncated_for_file("tests/test_project.py", "class T:\n    def test_c(self):\n        self.assertGreaterEqual\n")
        )
        self.assertFalse(_python_ast_trailing_truncation_reason("def ok():\n    return 1\n", "engine.py"))

        undef = _find_undefined_self_methods(
            "class FinanceEngine:\n    def handle_action(self, p):\n        return {'d': self._get_category_distribution()}\n",
            "engine.py",
        )
        self.assertTrue(any("_get_category_distribution" in u for u in undef), msg=undef)

        # Unclosed <style>, missing </head>, missing <body>, and empty <body></body>
        broken_html = "<!DOCTYPE html><html lang='en'><head><style>body { color: #fff;\n"
        self.assertTrue(code_looks_truncated_for_file("index.html", broken_html))
        self.assertTrue(check_html_css_structure({"index.html": broken_html}, "index.html"))
        empty_body_html = "<!DOCTYPE html><html lang='en'><head><title>X</title></head><body>   </body></html>"
        errs_empty = check_html_css_structure({"index.html": empty_body_html}, "index.html")
        self.assertTrue(any("empty `<body>`" in e for e in errs_empty), msg=errs_empty)

        # Non-destructive filter rejects regressing valid files with truncated code
        ok_reg, _ = AgenticSoftwareArchitect._is_candidate_file_acceptable(
            "engine.py",
            "class E:\n    def handle_action(self, p):\n        return {'status': 'ok'}\n",
            "class E:\n    def handle_action(self, p):\n        # Aggregate\n",
        )
        self.assertFalse(ok_reg)

        # Smoke test rejects engine.py whose get_state returns {'status': 'error'}
        arch = AgenticSoftwareArchitect(workspace_dir=self.proj_dir)
        bad_engine = "class E:\n    def handle_action(self, p):\n        return {'status': 'error', 'message': 'broken'}\n"
        with open(os.path.join(self.proj_dir, "engine.py"), "w", encoding="utf-8") as fh:
            fh.write(bad_engine)
        ok_d, errs_d, _, _, _ = arch._run_phase_diagnostics(self.proj_dir, {"engine.py": bad_engine})
        self.assertFalse(ok_d)
        self.assertTrue(any("get_state returned error status" in e for e in errs_d), msg=errs_d)

    def test_screenshot_app_bug_routes_and_heals_end_to_end_vs_general_photo_qa(self):
        from slm_harness.tools.agentic_architect import AgenticSoftwareArchitect
        from slm_harness.tools.media_doc_intelligence import MediaDocAnalysisOutcome, MediaDocIntelligenceEngine

        # Seed the exact broken structure from financeanalyzer_pro_app:
        # unclosed <style> / no <body> in index.html, truncated engine.py, truncated test_project.py
        with open(os.path.join(self.proj_dir, ".slm_project_spec.json"), "w", encoding="utf-8") as fh:
            json.dump({"project_name": "FinanceAnalyzer Pro", "project_slug": "financeanalyzer_pro_app", "total_phases": 1, "completed_phase": 1}, fh)
        with open(os.path.join(self.proj_dir, "styles.css"), "w", encoding="utf-8") as fh:
            fh.write(":root{--bg:#0f172a;--fg:#f8fafc}body{margin:0;background:var(--bg);color:var(--fg);font-family:sans-serif}.card{padding:16px}\n")
        with open(os.path.join(self.proj_dir, "index.html"), "w", encoding="utf-8") as fh:
            fh.write("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"UTF-8\">\n<title>FinanceAnalyzer Pro</title>\n<style>\nbody { background: #0c0c24;\n")
        with open(os.path.join(self.proj_dir, "engine.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "class FinanceEngine:\n"
                "    def __init__(self):\n        self.items = []\n"
                "    def handle_action(self, payload):\n"
                "        try:\n"
                "            if payload.get('action') == 'get_state':\n"
                "                return {'status': 'ok', 'summary': self._get_category_distribution(), 'items': self.items}\n"
                "            return {'status': 'ok', 'items': self.items}\n"
                "        except Exception as exc:\n            return {'status': 'error', 'message': str(exc)}\n"
                "    def _helper(self):\n        # Aggregate\n"
            )
        with open(os.path.join(self.proj_dir, "server.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "import json\nfrom http.server import BaseHTTPRequestHandler\nfrom engine import FinanceEngine\n"
                "_ENG = FinanceEngine()\nclass H(BaseHTTPRequestHandler):\n"
                "    def do_GET(self):\n        # /api/health\n        pass\n"
                "    def do_POST(self):\n        # /api/action\n        _ENG.handle_action({})\n"
                "if __name__ == '__main__':\n    pass\n"
            )
        with open(os.path.join(self.proj_dir, "app.js"), "w", encoding="utf-8") as fh:
            fh.write(
                "const API_URL = window.location.pathname.includes('/projects/') ? '/api/projects/financeanalyzer_pro_app/action' : '/api/action';\n"
                "document.addEventListener('DOMContentLoaded', () => {\n"
                "  const btn = document.getElementById('add-btn');\n"
                "  if (btn) btn.addEventListener('click', () => {});\n"
                "});\n"
            )
        with open(os.path.join(self.proj_dir, "tests", "test_project.py"), "w", encoding="utf-8") as fh:
            fh.write(
                "import os, sys, unittest\n"
                "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
                "from engine import FinanceEngine\n"
                "class TestFin(unittest.TestCase):\n"
                "    def test_state(self):\n"
                "        res = FinanceEngine().handle_action({'action': 'get_state'})\n"
                "        self.assertGreaterEqual\n"
            )

        canvas_shot = os.path.join(self.tmp_root, "canvas_shot.png")
        photo_img = os.path.join(self.tmp_root, "bridge.png")
        self._write_tiny_png(canvas_shot)
        self._write_tiny_png(photo_img)

        fixed_engine = (
            "class FinanceEngine:\n"
            "    def __init__(self):\n        self.items = []\n"
            "    def _get_category_distribution(self):\n        return {'total': len(self.items)}\n"
            "    def handle_action(self, payload):\n"
            "        act = str((payload or {}).get('action') or 'get_state')\n"
            "        if act == 'add':\n"
            "            self.items.append({'name': payload.get('name', 'Item'), 'amount': float(payload.get('amount') or 0)})\n"
            "        return {'status': 'ok', 'summary': self._get_category_distribution(), 'items': list(self.items)}\n"
        )
        fixed_html = (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"UTF-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
            "<title>FinanceAnalyzer Pro</title>\n<link rel=\"stylesheet\" href=\"styles.css\">\n</head>\n"
            "<body>\n<main class=\"card\" style=\"max-width:920px;margin:24px auto;\">\n"
            "<h1>FinanceAnalyzer Pro</h1>\n<p>Track and categorize transactions cleanly.</p>\n"
            "<input id=\"tx-input\" type=\"text\" value=\"\" placeholder=\"Expense\">\n"
            "<button id=\"add-btn\" type=\"button\">Add Entry</button>\n"
            "<div id=\"status-box\">Ready</div>\n</main>\n"
            "<script src=\"app.js\"></script>\n</body>\n</html>\n"
        )
        fixed_test = (
            "import os, sys, unittest\n"
            "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
            "from engine import FinanceEngine\n"
            "class TestFin(unittest.TestCase):\n"
            "    def test_state(self):\n"
            "        res = FinanceEngine().handle_action({'action': 'get_state'})\n"
            "        self.assertEqual(res.get('status'), 'ok')\n"
            "        self.assertGreaterEqual(res.get('summary', {}).get('total', -1), 0)\n"
        )

        def _smart_heal_slm(self_arch, system_prompt="", user_prompt="", **kwargs):
            # Simulate initial pass fixing engine + partial html while focused single-file repair finishes tests & html
            if "Verification Errors to Fix in `tests/test_project.py`" in user_prompt:
                return f"===FILE: tests/test_project.py===\n```python\n{fixed_test}```\n", "qwen3-4b-gguf", "gguf"
            if "Verification Errors to Fix in `index.html`" in user_prompt:
                return f"===FILE: index.html===\n```html\n{fixed_html}```\n", "qwen3-4b-gguf", "gguf"
            if "Verification Errors to Fix in `engine.py`" in user_prompt or "Verification Errors to Fix:" in user_prompt:
                return (
                    f"===FILE: engine.py===\n```python\n{fixed_engine}```\n"
                    f"===FILE: index.html===\n```html\n{fixed_html}```\n",
                    "qwen3-4b-gguf",
                    "gguf",
                )
            # Initial modify pass fixes engine.py & index.html, intentionally leaving tests/test_project.py to repair pass!
            return (
                f"===FILE: engine.py===\n```python\n{fixed_engine}```\n"
                f"===FILE: index.html===\n```html\n{fixed_html}```\n",
                "qwen3-4b-gguf",
                "gguf",
            )

        vision_calls: List[str] = []

        def _mock_analyze_image(self_md, image_path, user_query="", display_name=None, step_callback=None):
            vision_calls.append(os.path.basename(image_path))
            if os.path.basename(image_path) == "canvas_shot.png":
                return MediaDocAnalysisOutcome(
                    modality="image_file",
                    title="canvas_shot.png",
                    thoughts=["Extracted DevTools blank body telemetry"],
                    markdown_response="OCR report",
                    structured_data={
                        "ocr_text": "localhost:80o0/projects/financeanalyzer_pro_app/index.html <!DOCTYPE html> <head></head> <body></body>",
                        "vlm_caption": "Dark browser DevTools showing empty <body></body>",
                    },
                    agent_id="slm_vision_parser",
                )
            return MediaDocAnalysisOutcome(
                modality="image_file",
                title="bridge.png",
                thoughts=["Analyzed bridge photo"],
                markdown_response=(
                    "## Image Visual & OCR Report: bridge.png\n\n"
                    "This photograph depicts the Golden Gate Bridge spanning across calm bay water at golden hour sunset with clear sky visibility."
                ),
                structured_data={
                    "ocr_text": "",
                    "vlm_caption": "Golden Gate Bridge spanning bay water",
                },
                agent_id="slm_vision_parser",
            )

        stm = TurnStateMachine()
        with patch.object(MediaDocIntelligenceEngine, "analyze_image_file", new=_mock_analyze_image), \
             patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_smart_heal_slm):
            out_bug = stm.run_turn(
                "body is still empty .. ui is still blank",
                attachments=[canvas_shot],
                session_id=f"sess_heal_{uuid.uuid4().hex[:8]}",
                interaction_mode="agent",
                active_project_dir=self.proj_dir,
            )
            self.assertEqual(out_bug.mode, "iterative_slm_edit", msg=out_bug.final_text)
            self.assertTrue(out_bug.structured_output.get("test_passed"), msg=out_bug.structured_output.get("diag_errors"))
            self.assertTrue(out_bug.structured_output.get("ui_passed"), msg=out_bug.structured_output.get("ui_report"))
            self.assertIn("Iterative SLM Update Verified", out_bug.final_text)

            vision_calls.clear()
            out_photo = stm.run_turn(
                "what is in this photo?",
                attachments=[photo_img],
                session_id=f"sess_photo_{uuid.uuid4().hex[:8]}",
                interaction_mode="agent",
                active_project_dir=self.proj_dir,
            )
            self.assertEqual(out_photo.agent_used, "slm_vision_parser")
            self.assertIn("Golden Gate Bridge", out_photo.final_text)
            self.assertEqual(vision_calls, ["bridge.png"])


