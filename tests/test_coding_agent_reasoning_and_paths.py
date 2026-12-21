import json
import os
import shutil
import tempfile
import unittest
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app
from slm_harness.governance.policy import get_folder_permission_manager
from slm_harness.kernel.events import EventType, get_event_bus
from slm_harness.kernel.state_machine import TurnStateMachine
from slm_harness.tools.agentic_architect import (
    AgenticSoftwareArchitect,
    classify_active_app_query,
    classify_lifecycle_reply,
    resolve_active_project_for_query,
)
from slm_harness.tools.codebase_intel import (
    build_project_architecture_map,
    check_cross_layer_payload_alignment,
    compute_workspace_diff_summary,
    extract_html_ui_map,
    extract_python_engine_contract,
    format_file_with_line_numbers,
)
from slm_harness.verifiers.code_healer import (
    apply_search_replace_patches_detailed,
    apply_whitespace_tolerant_replace,
    heal_workspace_surgically,
)
from slm_harness.verifiers.ui_canvas_critic import inspect_built_app_ui


_SEED_ENGINE = """class TaskBoardEngine:
    def __init__(self):
        self.tasks = []

    def handle_action(self, payload):
        data = payload or {}
        action = str(data.get("action") or "get_state")
        if action == "get_state":
            return {"status": "ok", "tasks": list(self.tasks), "count": len(self.tasks)}
        if action == "add_task":
            title = str(data.get("title") or "").strip()
            if not title:
                return {"status": "error", "message": "Title required"}
            item = {"id": len(self.tasks) + 1, "title": title, "priority": str(data.get("priority") or "medium")}
            self.tasks.append(item)
            return {"status": "ok", "tasks": list(self.tasks), "count": len(self.tasks)}
        return {"status": "error", "message": f"Unknown action: {action}"}
"""

_SEED_SERVER = """import json
from urllib.parse import urlparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from engine import TaskBoardEngine

ENGINE = TaskBoardEngine()


class BoardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "ok"}')
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/action":
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length) or b"{}")
            res = ENGINE.handle_action(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(res).encode("utf-8"))
            return
        self.send_response(404)
        self.end_headers()


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8080), BoardHandler).serve_forever()
"""

_SEED_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Task Board</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <main id="board-shell" class="board-container">
    <h1>Task Board</h1>
    <div class="controls-row">
      <input id="task-title-input" type="text" value="" placeholder="Enter task title">
      <button id="add-task-btn" type="button">Add Task</button>
    </div>
    <ul id="task-list" class="task-list"></ul>
  </main>
  <script src="app.js"></script>
</body>
</html>
"""

_SEED_CSS = """:root {
  --bg: #f8fafc;
  --fg: #0f172a;
  --accent: #2563eb;
}
body { margin: 0; font-family: system-ui, sans-serif; background: var(--bg); color: var(--fg); }
.board-container { max-width: 800px; margin: 24px auto; padding: 20px; }
.controls-row { display: flex; gap: 8px; margin-bottom: 16px; }
button { background: var(--accent); color: #fff; border: none; border-radius: 6px; padding: 8px 14px; cursor: pointer; }
"""

_SEED_JS = """const API_URL = window.location.pathname.includes('/projects/')
  ? '/api/projects/task_board_app/action'
  : '/api/action';

async function refreshTasks() {
  const res = await fetch(API_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'get_state' })
  });
  const data = await res.json();
  const ul = document.getElementById('task-list');
  if (ul) {
    ul.innerHTML = (data.tasks || []).map(t => `<li>${t.title}</li>`).join('');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const btn = document.getElementById('add-task-btn');
  if (btn) {
    btn.addEventListener('click', async () => {
      const inp = document.getElementById('task-title-input');
      const title = (inp && inp.value || '').trim();
      if (!title) return;
      await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'add_task', title })
      });
      if (inp) inp.value = '';
      await refreshTasks();
    });
  }
  refreshTasks();
});
"""

_SEED_TEST = """import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import TaskBoardEngine


class TestTaskBoard(unittest.TestCase):
    def test_empty_and_add(self):
        eng = TaskBoardEngine()
        st0 = eng.handle_action({"action": "get_state"})
        self.assertEqual(st0["tasks"], [])
        st1 = eng.handle_action({"action": "add_task", "title": "Write tests"})
        self.assertEqual(st1["status"], "ok")
        self.assertEqual(st1["count"], 1)
"""


def _write_seed_project(proj_dir: str, slug: str = "task_board_app", name: str = "Task Board") -> None:
    os.makedirs(os.path.join(proj_dir, "tests"), exist_ok=True)
    files = {
        "engine.py": _SEED_ENGINE,
        "server.py": _SEED_SERVER,
        "index.html": _SEED_HTML,
        "styles.css": _SEED_CSS,
        "app.js": _SEED_JS.replace("task_board_app", slug),
        "tests/test_project.py": _SEED_TEST,
        "legacy.txt": "temporary unused note\n",
    }
    for rel, content in files.items():
        p = os.path.join(proj_dir, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(content)
    with open(os.path.join(proj_dir, ".slm_project_spec.json"), "w", encoding="utf-8") as sf:
        json.dump({
            "project_name": name,
            "project_slug": slug,
            "completed_phase": 3,
            "total_phases": 3,
            "curated_spec": {"project_name": name, "project_slug": slug},
        }, sf, indent=2)


class CodebaseIntelAndHealerTests(unittest.TestCase):
    def test_architecture_map_cross_layer_payload_check_and_diff_summary(self):
        files = {
            "engine.py": _SEED_ENGINE,
            "server.py": _SEED_SERVER,
            "index.html": _SEED_HTML,
            "styles.css": _SEED_CSS,
            "app.js": _SEED_JS,
            "tests/test_project.py": _SEED_TEST,
        }
        eng_contract = extract_python_engine_contract(_SEED_ENGINE, "engine.py")
        self.assertTrue(eng_contract["syntax_ok"])
        actions_by_name = {a["action"]: a for a in eng_contract["actions"]}
        self.assertIn("add_task", actions_by_name)
        self.assertIn("title", actions_by_name["add_task"]["input_keys"])
        self.assertIn("tasks", actions_by_name["add_task"]["return_keys"])

        html_map = extract_html_ui_map(_SEED_HTML, "index.html")
        self.assertIn("task-title-input", html_map["dom_ids"])
        self.assertIn("board-container", html_map["classes"])

        arch_map = build_project_architecture_map(files, project_name="Task Board", project_slug="task_board_app")
        brief = arch_map.to_architect_brief(max_chars=3800)
        self.assertIn("TaskBoardEngine", brief)
        self.assertIn("action='add_task'", brief)
        self.assertIn("task-title-input", brief)

        # Aligned payload keys produce 0 issues
        self.assertEqual(check_cross_layer_payload_alignment(files), [])

        # Mismatched payload keys (app.js sends `label` while engine.py reads `title`/`priority`) must be caught
        mismatched = dict(files)
        mismatched["app.js"] = _SEED_JS.replace(
            "{ action: 'add_task', title }",
            "{ action: 'add_task', wrong_label_field: title }",
        )
        issues = check_cross_layer_payload_alignment(mismatched)
        self.assertTrue(any("add_task" in err and "wrong_label_field" in err for err in issues), issues)

        # Line-numbered formatting & unified diff summary (modified + created + deleted)
        numbered = format_file_with_line_numbers("a = 1\nb = 2\n", max_chars=200)
        self.assertIn("1 | a = 1", numbered)
        self.assertIn("2 | b = 2", numbered)

        after_files = dict(files)
        after_files["styles.css"] = _SEED_CSS + "\n.badge { color: #059669; }\n"
        after_files["helpers.py"] = "def fmt(x): return str(x)\n"
        after_files.pop("tests/test_project.py")
        diff = compute_workspace_diff_summary(files, after_files, ["styles.css", "helpers.py", "tests/test_project.py"])
        self.assertGreater(diff["total_added"], 0)
        self.assertGreater(diff["total_removed"], 0)
        statuses = {f["path"]: f["status"] for f in diff["files"]}
        self.assertEqual(statuses["styles.css"], "modified")
        self.assertEqual(statuses["helpers.py"], "created")
        self.assertEqual(statuses["tests/test_project.py"], "deleted")
        self.assertIn("+def fmt(x):", diff["unified_diff"])

    def test_tier4_patch_matching_detailed_hints_and_domain_agnostic_healer(self):
        # Tier-4 collapsed-whitespace match
        src = "def greet(name):\n    return   f'Hello, {name}!'\n"
        res, matched = apply_whitespace_tolerant_replace(
            src,
            "return f'Hello, {name}!'",
            "return f'Hi, {name}!'",
        )
        self.assertTrue(matched)
        self.assertIn("Hi, {name}!", res)

        # Detailed patch failure reports closest actual lines
        updated, cnt, failed = apply_search_replace_patches_detailed(
            _SEED_ENGINE,
            [("        if action == 'nonexistent_add_task':\n            pass", "        pass")],
        )
        self.assertEqual(cnt, 0)
        self.assertEqual(updated, _SEED_ENGINE)
        self.assertEqual(len(failed), 1)
        self.assertIn("add_task", failed[0]["closest_lines"])

        # Non-finance file-upload app MUST NOT be overwritten with hardcoded finance transaction JS
        tmp_dir = tempfile.mkdtemp(prefix="slm_notes_upload_")
        try:
            notes_files = {
                "engine.py": (
                    "class NotesEngine:\n"
                    "    def __init__(self):\n        self.notes = []\n"
                    "    def handle_action(self, payload):\n"
                    "        return {'status': 'ok', 'notes': self.notes}\n"
                ),
                "index.html": (
                    "<!DOCTYPE html><html><head><title>Markdown Notes</title></head><body>"
                    "<main><h1>Markdown Notes</h1><input id='md-file' type='file' accept='.md,.txt'>"
                    "<button id='upload-btn' type='button'>Load Note</button><div id='note-view'></div></main>"
                    "<script src='app.js'></script></body></html>\n"
                ),
                "app.js": (
                    "const API_URL = window.location.pathname.includes('/projects/') ? '/api/projects/notes_app/action' : '/api/action';\n"
                    "// In a real implementation we would read markdown\n"
                    "document.getElementById('upload-btn').addEventListener('click', () => {});\n"
                ),
            }
            for k, v in notes_files.items():
                with open(os.path.join(tmp_dir, k), "w", encoding="utf-8") as fh:
                    fh.write(v)
            def _safe_write(rp: str, txt: str) -> None:
                with open(os.path.join(tmp_dir, rp), "w", encoding="utf-8") as wfh:
                    wfh.write(txt)

            healed, _ = heal_workspace_surgically(
                project_dir=tmp_dir,
                curated_spec={"project_name": "Markdown Notes", "project_slug": "notes_app"},
                all_files=dict(notes_files),
                errors=["`app.js` contains a non-functional stub"],
                slm_call_fn=lambda sys_p, usr_p, mt, t: ("", "mock", "mock"),
                write_fn=_safe_write,
            )
            self.assertNotIn("categorization_rules", healed["app.js"])
            self.assertNotIn("Transactions", healed["app.js"])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class RoutingAndIntentPrecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = tempfile.mkdtemp(prefix="slm_routing_prec_")
        self.habit_dir = os.path.join(self.tmp_root, "habit_tracker_app")
        self.fin_dir = os.path.join(self.tmp_root, "personal_finance_optimizer_app")
        _write_seed_project(self.habit_dir, slug="habit_tracker_app", name="Habit Tracker")
        _write_seed_project(self.fin_dir, slug="personal_finance_optimizer_app", name="Personal Finance Optimizer")
        self.perm_mgr = get_folder_permission_manager()
        self.prev_active = self.perm_mgr.get_active_folder()
        for pdir, slug, name in [
            (self.habit_dir, "habit_tracker_app", "Habit Tracker"),
            (self.fin_dir, "personal_finance_optimizer_app", "Personal Finance Optimizer"),
        ]:
            self.perm_mgr.grant_permission(
                pdir,
                permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True},
                project_name=name,
                project_slug=slug,
                set_active=False,
                create_if_missing=True,
            )
            self.perm_mgr.register_project_location(slug, pdir, name)

    def tearDown(self) -> None:
        self.perm_mgr.revoke_permission(self.habit_dir)
        self.perm_mgr.revoke_permission(self.fin_dir)
        self.perm_mgr.set_active_folder(self.prev_active or None)
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_intent_classifier_separates_modify_run_ask_undo_and_none(self):
        # Previously misrouted as run_verify ("show", "open", "start") MUST now route to modify
        for prompt in [
            "show totals in INR on the app",
            "open a modal when clicking a row in this app",
            "start with dark theme by default",
            "show a confirmation dialog before deleting",
            "can we support keyboard shortcuts?",
            "persist tasks in sqlite so they survive reload",
            "allow dragging items between columns",
            "instead of cards use a sortable table",
            "add an undo button to the toolbar",
        ]:
            self.assertEqual(
                classify_active_app_query(prompt, self.habit_dir, has_active_project=True),
                "modify",
                msg=f"Expected 'modify' for: {prompt!r}",
            )

        # Read-only codebase Q&A
        for prompt in [
            "explain how engine.py works",
            "what endpoints and actions does this app expose?",
            "walk me through the architecture of this app",
            "list all actions in the backend",
        ]:
            self.assertEqual(
                classify_active_app_query(prompt, self.habit_dir, has_active_project=True),
                "ask_app",
                msg=f"Expected 'ask_app' for: {prompt!r}",
            )

        # Explicit undo / revert commands
        for prompt in ["undo last change", "revert previous edit", "undo", "roll back the last modification"]:
            self.assertEqual(
                classify_active_app_query(prompt, self.habit_dir, has_active_project=True),
                "undo",
                msg=f"Expected 'undo' for: {prompt!r}",
            )

        # True run / preview / stop commands still route to run_verify
        for prompt in ["run the app", "open it", "start the server", "show preview", "stop the app"]:
            self.assertEqual(
                classify_active_app_query(prompt, self.habit_dir, has_active_project=True),
                "run_verify",
                msg=f"Expected 'run_verify' for: {prompt!r}",
            )

        # Unrelated prompts & brand-new builds return none
        for prompt in ["hi", "who built you", "what is quantum entanglement?", "build a brand new chess game web app"]:
            self.assertEqual(
                classify_active_app_query(prompt, self.habit_dir, has_active_project=True),
                "none",
                msg=f"Expected 'none' for: {prompt!r}",
            )

        # Edit plan approval lifecycle classifier (including undo overriding draft plan!)
        self.assertEqual(classify_lifecycle_reply("", "✅ Approve & Apply This Change Plan Now", "awaiting_edit_plan_approval"), "approve_edit_plan")
        self.assertEqual(classify_lifecycle_reply("approve", "", "awaiting_edit_plan_approval"), "approve_edit_plan")
        self.assertEqual(classify_lifecycle_reply("also add a search box", "", "awaiting_edit_plan_approval"), "refine_edit_plan")
        self.assertEqual(classify_lifecycle_reply("cancel", "", "awaiting_edit_plan_approval"), "cancel")
        self.assertEqual(classify_lifecycle_reply("undo last change", "", "awaiting_edit_plan_approval"), "undo")

    def test_explicit_active_project_not_hijacked_by_incidental_single_word(self):
        # User has habit_tracker_app open and mentions "personal" (1/3 tokens of personal_finance_optimizer_app)
        resolved, _ = resolve_active_project_for_query(
            "add personal goals to this app",
            active_project_dir=self.habit_dir,
            perm_mgr=self.perm_mgr,
            default_projects_root=self.tmp_root,
        )
        self.assertEqual(os.path.realpath(resolved), os.path.realpath(self.habit_dir))

        # Explicit multi-word switch ("rin finance optimizer") still switches to finance optimizer
        switched, _ = resolve_active_project_for_query(
            "rin finance optimizer",
            active_project_dir=self.habit_dir,
            perm_mgr=self.perm_mgr,
            default_projects_root=self.tmp_root,
        )
        self.assertEqual(os.path.realpath(switched), os.path.realpath(self.fin_dir))


class CodingAgentAllPathsEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_root = tempfile.mkdtemp(prefix="slm_coding_paths_")
        self.proj_dir = os.path.join(self.tmp_root, "task_board_app")
        _write_seed_project(self.proj_dir, slug="task_board_app", name="Task Board")
        self.perm_mgr = get_folder_permission_manager()
        self.prev_active = self.perm_mgr.get_active_folder()
        self.perm_mgr.grant_permission(
            self.proj_dir,
            permissions={"create": True, "edit": True, "delete": True, "run": True, "execute": True},
            project_name="Task Board",
            project_slug="task_board_app",
            set_active=True,
            create_if_missing=True,
        )
        self.perm_mgr.register_project_location("task_board_app", self.proj_dir, "Task Board")

    def tearDown(self) -> None:
        self.perm_mgr.revoke_permission(self.proj_dir)
        self.perm_mgr.set_active_folder(self.prev_active or None)
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_multistep_change_plan_patch_retry_create_delete_fulfillment_and_undo(self):
        """
        Tests the full Coding-Agent iterative editing pipeline:
          1. Structured JSON Change Plan (edit engine.py + index.html + app.js, create helpers.py, delete legacy.txt)
          2. Failed-patch auto-retry with closest_lines hints on engine.py
          3. Post-edit Fulfillment Audit catching a planned DOM ID omitted on pass 1 and completing it
          4. Diff summary (+added/-removed) + live REASONING_DELTA & PLAN_CREATED events
          5. Atomic Undo via conversational "undo last change" AND API `/api/projects/builder/undo`
        """
        call_log = []
        engine_attempts = [0]
        html_attempts = [0]

        updated_engine_patch_good = (
            "===PATCH: engine.py===\n"
            "<<<<<<< SEARCH\n"
            "        return {\"status\": \"error\", \"message\": f\"Unknown action: {action}\"}\n"
            "=======\n"
            "        if action == \"filter_tasks\":\n"
            "            prio = str(data.get(\"priority\") or \"\").strip().lower()\n"
            "            items = [t for t in self.tasks if not prio or t.get(\"priority\") == prio]\n"
            "            return {\"status\": \"ok\", \"tasks\": items, \"count\": len(items)}\n"
            "        return {\"status\": \"error\", \"message\": f\"Unknown action: {action}\"}\n"
            ">>>>>>> REPLACE\n"
        )
        updated_engine_patch_bad = (
            "===PATCH: engine.py===\n"
            "<<<<<<< SEARCH\n"
            "        return {'status': 'error', 'msg': 'NONEXISTENT LINE'}\n"
            "=======\n"
            "        pass\n"
            ">>>>>>> REPLACE\n"
        )
        html_pass1_missing_id = _SEED_HTML.replace(
            "<ul id=\"task-list\" class=\"task-list\"></ul>",
            "<div class=\"filter-bar\">Filter</div>\n    <ul id=\"task-list\" class=\"task-list\"></ul>",
        )
        html_pass2_with_id = _SEED_HTML.replace(
            "<ul id=\"task-list\" class=\"task-list\"></ul>",
            "<select id=\"priority-filter\"><option value=\"\">All</option><option value=\"high\">High</option></select>\n    <ul id=\"task-list\" class=\"task-list\"></ul>",
        )
        updated_js = _SEED_JS + (
            "\nconst prioSel = document.getElementById('priority-filter');\n"
            "if (prioSel) {\n"
            "  prioSel.addEventListener('change', async () => {\n"
            "    await fetch(API_URL, {\n"
            "      method: 'POST',\n"
            "      headers: { 'Content-Type': 'application/json' },\n"
            "      body: JSON.stringify({ action: 'filter_tasks', priority: prioSel.value })\n"
            "    });\n"
            "  });\n"
            "}\n"
        )

        def _mock_coding_agent_slm(self_arch, system_prompt="", user_prompt="", **kwargs):
            call_log.append(user_prompt[:120])
            if "Exact Codebase Architecture Map:" in user_prompt and "file_steps" in user_prompt:
                plan = {
                    "analysis": "TaskBoardEngine only supports get_state and add_task; needs filter_tasks and UI filter.",
                    "reasoning": "Add filter_tasks in engine.py, add #priority-filter in index.html, wire app.js, create helpers.py, delete legacy.txt.",
                    "new_or_updated_actions": [
                        {"action": "filter_tasks", "input_keys": ["priority"], "return_keys": ["status", "tasks", "count"]}
                    ],
                    "new_or_updated_dom_ids": ["priority-filter"],
                    "file_steps": [
                        {"path": "helpers.py", "operation": "create", "changes": "Create priority normalization helper"},
                        {"path": "engine.py", "operation": "edit", "changes": "Add filter_tasks action"},
                        {"path": "index.html", "operation": "edit", "changes": "Add #priority-filter select"},
                        # Intentionally mislabel existing `app.js` as "create" to verify auto-normalization to "edit" + verbatim file view!
                        {"path": "app.js", "operation": "create", "changes": "Wire #priority-filter change to filter_tasks"},
                        {"path": "legacy.txt", "operation": "delete", "changes": "Remove obsolete note"},
                    ],
                    "acceptance_checks": ["filter_tasks filters by priority", "#priority-filter present in DOM"],
                }
                return json.dumps(plan), "mock-coder", "mock"

            if "Current Step Target: `helpers.py`" in user_prompt:
                return "===FILE: helpers.py===\n```python\ndef normalize_priority(p: str) -> str:\n    return (p or 'medium').strip().lower()\n```\n", "mock-coder", "mock"

            if "Current Step Target: `engine.py`" in user_prompt:
                engine_attempts[0] += 1
                # First attempt emits intentionally mismatched SEARCH block to exercise Patch-Retry!
                return updated_engine_patch_bad, "mock-coder", "mock"

            if "could not be applied because the SEARCH text did not match `engine.py`" in user_prompt:
                engine_attempts[0] += 1
                return updated_engine_patch_good, "mock-coder", "mock"

            if "Current Step Target: `index.html`" in user_prompt:
                html_attempts[0] += 1
                if html_attempts[0] == 1:
                    # Omit #priority-filter on pass 1 to verify Fulfillment Audit catches & completes it!
                    return f"===FILE: index.html===\n```html\n{html_pass1_missing_id}\n```", "mock-coder", "mock"
                return f"===FILE: index.html===\n```html\n{html_pass2_with_id}\n```", "mock-coder", "mock"

            if "Current Step Target: `app.js`" in user_prompt:
                # Must see existing `app.js` verbatim (NOT "(New file — does not exist yet)") even though plan said "create"
                self.assertIn("(EDIT)", user_prompt)
                self.assertIn("refreshTasks", user_prompt)
                return f"===FILE: app.js===\n```javascript\n{updated_js}\n```", "mock-coder", "mock"

            return "", "mock-coder", "mock"

        sid = f"sess_ca_{uuid.uuid4().hex[:6]}"
        rid = f"run_ca_{uuid.uuid4().hex[:6]}"
        bus = get_event_bus()
        q = bus.subscribe_run_queue(rid)
        stm = TurnStateMachine()

        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_mock_coding_agent_slm):
            out = stm.run_turn(
                "add priority filter dropdown and remove legacy.txt",
                session_id=sid,
                run_id=rid,
                interaction_mode="agent",
                active_project_dir=self.proj_dir,
            )

        events = []
        while not q.empty():
            events.append(q.get_nowait())
        bus.unsubscribe_run_queue(rid, q)

        self.assertEqual(out.mode, "iterative_slm_edit", msg=out.final_text)
        self.assertTrue(out.structured_output.get("test_passed"), msg=out.structured_output.get("diag_errors"))
        # Patch-retry fired on engine.py (2 calls) & Fulfillment Audit fired on index.html (2 calls)
        self.assertEqual(engine_attempts[0], 2, "Expected patch-retry on engine.py")
        self.assertEqual(html_attempts[0], 2, "Expected fulfillment audit retry on index.html")
        # Create + edit + delete all succeeded on disk
        self.assertTrue(os.path.isfile(os.path.join(self.proj_dir, "helpers.py")))
        self.assertFalse(os.path.exists(os.path.join(self.proj_dir, "legacy.txt")))
        with open(os.path.join(self.proj_dir, "engine.py"), encoding="utf-8") as fh:
            self.assertIn("filter_tasks", fh.read())
        with open(os.path.join(self.proj_dir, "index.html"), encoding="utf-8") as fh:
            self.assertIn("priority-filter", fh.read())
        # Diff summary & reasoning/plan events emitted
        diff = out.structured_output.get("diff_summary") or {}
        self.assertGreater(diff.get("total_added", 0), 0)
        self.assertTrue(any(e.event_type == EventType.REASONING_DELTA and e.payload.get("text") for e in events))
        self.assertTrue(any(e.event_type == EventType.PLAN_CREATED for e in events))

        # Conversational Atomic Undo restores engine.py, index.html, legacy.txt AND deletes newly created helpers.py!
        out_undo = stm.run_turn(
            "undo last change",
            session_id=sid,
            interaction_mode="agent",
            active_project_dir=self.proj_dir,
        )
        self.assertEqual(out_undo.mode, "iterative_slm_undo", msg=out_undo.final_text)
        self.assertFalse(os.path.exists(os.path.join(self.proj_dir, "helpers.py")))
        self.assertTrue(os.path.isfile(os.path.join(self.proj_dir, "legacy.txt")))
        with open(os.path.join(self.proj_dir, "engine.py"), encoding="utf-8") as fh:
            self.assertNotIn("filter_tasks", fh.read())

    def test_plan_mode_gates_existing_app_edit_and_ask_mode_is_readonly(self):
        stm = TurnStateMachine()
        sid = f"sess_plan_ask_{uuid.uuid4().hex[:6]}"
        css_path = os.path.join(self.proj_dir, "styles.css")

        def _read_css() -> str:
            with open(css_path, encoding="utf-8") as fh:
                return fh.read()

        orig_css = _read_css()

        # 1. ASK Mode answers grounded in actual files with ZERO disk writes
        def _mock_ask_slm(self_arch, system_prompt="", user_prompt="", **kwargs):
            self.assertIn("TaskBoardEngine", user_prompt)
            self.assertIn("add_task", user_prompt)
            return "In `engine.py`, `TaskBoardEngine.handle_action` supports `get_state` and `add_task`.", "mock-slm", "mock"

        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_mock_ask_slm):
            out_ask = stm.run_turn(
                "explain how engine.py works",
                session_id=sid,
                interaction_mode="ask",
                active_project_dir=self.proj_dir,
            )
        self.assertEqual(out_ask.mode, "active_app_qa")
        self.assertTrue(out_ask.structured_output.get("read_only"))
        self.assertIn("TaskBoardEngine", out_ask.final_text)
        self.assertEqual(_read_css(), orig_css)

        # 2. PLAN Mode on existing app proposes Change Plan with ZERO disk writes, then executes on approval
        new_css = orig_css + "\nbody.dark { --bg: #0f172a; --fg: #f8fafc; }\n"

        def _mock_plan_then_apply(self_arch, system_prompt="", user_prompt="", **kwargs):
            if "Exact Codebase Architecture Map:" in user_prompt and "file_steps" in user_prompt:
                return json.dumps({
                    "analysis": "styles.css uses :root tokens; adding body.dark overrides cleanly.",
                    "reasoning": "Update styles.css with dark theme variables.",
                    "file_steps": [{"path": "styles.css", "operation": "edit", "changes": "Add body.dark theme variables"}],
                    "acceptance_checks": ["body.dark styles present"],
                }), "mock-slm", "mock"
            return f"===FILE: styles.css===\n```css\n{new_css}\n```", "mock-slm", "mock"

        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_mock_plan_then_apply):
            out_plan = stm.run_turn(
                "add dark theme styling to styles.css",
                session_id=sid,
                interaction_mode="plan",
                active_project_dir=self.proj_dir,
            )
            self.assertEqual(out_plan.mode, "iterative_edit_plan")
            self.assertEqual(out_plan.structured_output.get("lifecycle_stage"), "awaiting_edit_plan_approval")
            self.assertTrue(out_plan.structured_output.get("read_only"))
            # Disk MUST remain untouched during PLAN Mode
            self.assertEqual(_read_css(), orig_css)

            # User approves the change plan -> executes and writes styles.css!
            out_exec = stm.run_turn(
                "approve",
                clarification_choice="✅ Approve & Apply This Change Plan Now",
                session_id=sid,
                interaction_mode="plan",
                active_project_dir=self.proj_dir,
            )
            self.assertEqual(out_exec.mode, "iterative_slm_edit")
            self.assertIn("body.dark", _read_css())

            # Starting ANOTHER Plan Mode draft and then immediately saying "undo last change"
            # must cancel the draft plan AND revert the prior styles.css edit atomically!
            out_plan2 = stm.run_turn(
                "add compact spacing to styles.css",
                session_id=sid,
                interaction_mode="plan",
                active_project_dir=self.proj_dir,
            )
            self.assertEqual(out_plan2.structured_output.get("lifecycle_stage"), "awaiting_edit_plan_approval")

            out_undo_from_plan = stm.run_turn(
                "undo last change",
                session_id=sid,
                interaction_mode="agent",
                active_project_dir=self.proj_dir,
            )
            self.assertEqual(out_undo_from_plan.mode, "iterative_slm_undo")
            self.assertEqual(_read_css(), orig_css)

            # Re-apply once more to verify the REST API undo endpoint too
            out_reapply = stm.run_turn(
                "add dark theme styling to styles.css",
                session_id=sid,
                interaction_mode="agent",
                active_project_dir=self.proj_dir,
            )
            self.assertEqual(out_reapply.mode, "iterative_slm_edit")
            self.assertIn("body.dark", _read_css())

        # 3. API Undo endpoint (`POST /api/projects/builder/undo`) atomically restores styles.css!
        client = TestClient(app)
        resp = client.post(
            "/api/projects/builder/undo",
            json={"folder_path": self.proj_dir, "project_slug": "task_board_app", "session_id": sid},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["mode"], "iterative_slm_undo")
        self.assertIn("styles.css", body["restored_files"])
        self.assertEqual(_read_css(), orig_css)

    def test_server_http_querystring_check_and_playwright_backend_error_detection(self):
        # 1. `_run_phase_diagnostics` catches a server.py that serves `/` (200) but 404s on `/?_t=1`
        bad_server = """import json
from http.server import BaseHTTPRequestHandler
from engine import TaskBoardEngine
ENGINE = TaskBoardEngine()
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/health":
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}'); return
        if self.path == "/":
            self.send_response(200); self.end_headers(); self.wfile.write(b"<html></html>"); return
        self.send_response(404); self.end_headers()
    def do_POST(self):
        if self.path == "/api/action":
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n) or b"{}")
            self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(ENGINE.handle_action(body)).encode())
            return
        self.send_response(404); self.end_headers()
"""
        with open(os.path.join(self.proj_dir, "server.py"), "w", encoding="utf-8") as fh:
            fh.write(bad_server)

        arch = AgenticSoftwareArchitect(workspace_dir=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
        files_now = arch._read_existing_project_files(self.proj_dir)
        ok, errs, _, _, _ = arch._run_phase_diagnostics(self.proj_dir, files_now)
        self.assertFalse(ok)
        self.assertTrue(any("?_t=1" in e and "urlparse" in e for e in errs), errs)

        # Restore working server.py -> diagnostics pass
        with open(os.path.join(self.proj_dir, "server.py"), "w", encoding="utf-8") as fh:
            fh.write(_SEED_SERVER)
        files_fixed = arch._read_existing_project_files(self.proj_dir)
        ok2, errs2, _, _, _ = arch._run_phase_diagnostics(self.proj_dir, files_fixed)
        self.assertTrue(ok2, errs2)

        # 2. Playwright UI critic detects HTTP-200 backend `{"status": "error", "message": "Unknown action..."}` on click!
        broken_action_js = """const API_URL = '/api/projects/task_board_app/action';
document.addEventListener('DOMContentLoaded', () => {
  const btn = document.getElementById('add-task-btn');
  if (btn) {
    btn.addEventListener('click', async () => {
      await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'ghost_nonexistent_action', title: 'Test' })
      });
    });
  }
});
"""
        with open(os.path.join(self.proj_dir, "app.js"), "w", encoding="utf-8") as fh:
            fh.write(broken_action_js)
        rep = inspect_built_app_ui(
            project_dir=self.proj_dir,
            proj_slug="task_board_app",
            html_entry="index.html",
            target_score=85,
        )
        self.assertTrue(rep.backend_used.startswith("playwright"), rep.backend_used)
        self.assertTrue(
            any("ghost_nonexistent_action" in issue or "Unknown action" in issue for issue in rep.critical_issues),
            f"Expected Playwright to surface backend action error, got: {rep.critical_issues}",
        )

    def test_improve_design_never_refuses_and_anti_gutting_guard_protects_html_and_css(self):
        """
        Reproduces the exact two real-world UI bugs:
          1. 'can you improve the design' on an already technically-passing app MUST actually upgrade styles.css
             rather than returning 'No edits required — UI already passed Canvas quality checks'.
          2. 'this ui is not good' MUST reject destructive HTML gutting (120L -> 30L / dropped DOM IDs),
             retry non-destructively, and ensure styles.css is upgraded.
          3. Canvas UI Critic MUST report honest visual-craft suggestions instead of rubber-stamping 100/100 on raw HTML.
        """
        # Build a rich 80-line index.html with 8 DOM IDs and raw minimal CSS
        rich_html = (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            "  <meta charset=\"UTF-8\">\n"
            "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
            "  <title>Task Board</title>\n"
            "  <link rel=\"stylesheet\" href=\"styles.css\">\n"
            "</head>\n<body>\n"
            "  <main id=\"board-shell\" class=\"board-container\">\n"
            "    <header id=\"board-header\"><h1>Task Board</h1><span id=\"task-count\">0</span></header>\n"
            "    <section id=\"stats-section\">\n"
            "      <div id=\"metric-total\">Total: 0</div>\n"
            "      <div id=\"metric-open\">Open: 0</div>\n"
            "    </section>\n"
            "    <section id=\"form-section\">\n"
            "      <div class=\"controls-row\">\n"
            "        <input id=\"task-title-input\" type=\"text\" value=\"\" placeholder=\"Enter task title\">\n"
            "        <select id=\"priority-select\"><option value=\"medium\">Medium</option><option value=\"high\">High</option></select>\n"
            "        <button id=\"add-task-btn\" type=\"button\">Add Task</button>\n"
            "      </div>\n"
            "    </section>\n"
            "    <section id=\"list-section\">\n"
            "      <ul id=\"task-list\" class=\"task-list\"></ul>\n"
            "    </section>\n"
            + "".join(f"    <!-- section detail line {i} -->\n" for i in range(45))
            + "  </main>\n  <script src=\"app.js\"></script>\n</body>\n</html>\n"
        )
        raw_css = (
            "body { margin: 0; font-family: system-ui, sans-serif; background: #fff; color: #111; }\n"
            ".board-container { max-width: 900px; margin: 16px auto; }\n"
            "ul { list-style: none; padding: 0; }\n"
        )
        with open(os.path.join(self.proj_dir, "index.html"), "w", encoding="utf-8") as fh:
            fh.write(rich_html)
        with open(os.path.join(self.proj_dir, "styles.css"), "w", encoding="utf-8") as fh:
            fh.write(raw_css)

        # 1. Anti-gutting unit check: 80L / 8 DOM IDs -> 15L / 2 DOM IDs MUST be rejected!
        gutted_html = (
            "<!DOCTYPE html><html><head><title>Task Board</title><link rel=\"stylesheet\" href=\"styles.css\"></head>"
            "<body><main id=\"board-shell\"><h1>Task Board</h1><input id=\"task-title-input\" value=\"\">"
            "<button id=\"add-task-btn\">Add</button><ul id=\"task-list\"></ul></main><script src=\"app.js\"></script></body></html>\n"
        )
        ok_gut, gut_reason = AgenticSoftwareArchitect._is_candidate_file_acceptable("index.html", rich_html, gutted_html)
        self.assertFalse(ok_gut)
        self.assertTrue("DOM IDs" in gut_reason or "shrank" in gut_reason, gut_reason)

        # 2. Honest visual-craft critic check: raw browser-default inputs/buttons MUST NOT score 100/100
        raw_rep = inspect_built_app_ui(
            project_dir=self.proj_dir,
            proj_slug="task_board_app",
            html_entry="index.html",
            target_score=85,
        )
        self.assertLess(raw_rep.score, 100, "Raw unstyled controls must not get a rubber-stamp 100/100")
        self.assertTrue(any("button" in s.lower() or "input" in s.lower() or "layout" in s.lower() for s in raw_rep.suggestions), raw_rep.suggestions)

        # 3. Screenshot 1 fix: "can you improve the design" on an already technically-passing app MUST actually edit styles.css!
        polished_css = (
            ":root { --bg: #0f172a; --card: #1e293b; --fg: #f8fafc; --accent: #6366f1; --border: #334155; }\n"
            "body { margin: 0; font-family: Inter, system-ui, sans-serif; background: var(--bg); color: var(--fg); }\n"
            ".board-container { max-width: 960px; margin: 32px auto; padding: 24px; display: grid; gap: 20px; }\n"
            "#board-header, #stats-section, #form-section, #list-section { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; box-shadow: 0 8px 24px rgba(0,0,0,0.22); }\n"
            ".controls-row { display: flex; gap: 12px; flex-wrap: wrap; }\n"
            "input, select { padding: 10px 14px; border-radius: 8px; border: 1px solid var(--border); background: #0f172a; color: var(--fg); }\n"
            "button { padding: 10px 18px; border-radius: 8px; border: none; background: var(--accent); color: #fff; font-weight: 600; cursor: pointer; }\n"
        )

        def _mock_design_upgrade(self_arch, system_prompt="", user_prompt="", **kwargs):
            return f"===FILE: styles.css===\n```css\n{polished_css}\n```", "mock-designer", "mock"

        stm = TurnStateMachine()
        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_mock_design_upgrade):
            out_design = stm.run_turn(
                "can you improve the design",
                session_id=f"sess_design_{uuid.uuid4().hex[:6]}",
                interaction_mode="agent",
                active_project_dir=self.proj_dir,
            )
        self.assertEqual(out_design.mode, "ui_self_improved")
        self.assertIn("styles.css", out_design.structured_output.get("changed_files", []))
        self.assertNotIn("No edits required", out_design.final_text)
        self.assertTrue(out_design.structured_output.get("ui_passed"))
        self.assertEqual(out_design.structured_output.get("ui_score"), 100)

        # 4. Screenshot 2 fix: "this ui is not good" rejects gutted HTML, retries non-destructively, AND auto-injects styles.css!
        html_retry_seen = [False]

        def _mock_bad_ui_complaint(self_arch, system_prompt="", user_prompt="", **kwargs):
            if "Exact Codebase Architecture Map:" in user_prompt and "file_steps" in user_prompt:
                # Deliberately omit styles.css from plan to confirm auto-injection!
                return json.dumps({
                    "analysis": "Layout needs better hierarchy and modern visual system.",
                    "reasoning": "Polish HTML container hierarchy and upgrade styles.css.",
                    "file_steps": [{"path": "index.html", "operation": "edit", "changes": "Refine layout classes"}],
                    "acceptance_checks": ["All DOM IDs preserved", "Polished styling applied"],
                }), "mock-coder", "mock"
            if "Your previous update to `index.html` was REJECTED" in user_prompt:
                html_retry_seen[0] = True
                upgraded_html = rich_html.replace('class="board-container"', 'class="board-container elevated-grid"')
                return f"===FILE: index.html===\n```html\n{upgraded_html}\n```", "mock-coder", "mock"
            if "Current Step Target: `index.html`" in user_prompt:
                # Attempt 1 tries to destructively gut index.html!
                return f"===FILE: index.html===\n```html\n{gutted_html}\n```", "mock-coder", "mock"
            if "Current Step Target: `styles.css`" in user_prompt:
                upgraded_css = polished_css + "\n.elevated-grid { gap: 24px; }\n"
                return f"===FILE: styles.css===\n```css\n{upgraded_css}\n```", "mock-coder", "mock"
            return "", "mock-coder", "mock"

        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", new=_mock_bad_ui_complaint):
            out_ui_fix = stm.run_turn(
                "this ui is not good",
                session_id=f"sess_uifix_{uuid.uuid4().hex[:6]}",
                interaction_mode="agent",
                active_project_dir=self.proj_dir,
            )
        self.assertEqual(out_ui_fix.mode, "iterative_slm_edit", msg=out_ui_fix.final_text)
        self.assertTrue(html_retry_seen[0], "Expected anti-gutting guard to reject gutted index.html and trigger non-destructive retry")
        self.assertIn("styles.css", out_ui_fix.structured_output.get("changed_files", []))
        self.assertIn("index.html", out_ui_fix.structured_output.get("changed_files", []))
        with open(os.path.join(self.proj_dir, "index.html"), encoding="utf-8") as fh:
            final_html = fh.read()
        self.assertIn("elevated-grid", final_html)
        self.assertIn("metric-total", final_html)
        self.assertIn("priority-select", final_html)
        self.assertTrue(out_ui_fix.structured_output.get("test_passed"))

    def test_broken_script_js_404_and_improve_ui_design_recovers_end_to_end(self):
        """
        Reproduces the exact 15/100 failure screenshot:
          - `index.html` links missing `script.js` and `style.css` while disk has `app.js` & `styles.css` -> HTTP 404!
          - User runs `improve ui design`, and SLM emits a bare ```css``` block without `===FILE:===` header.
          - Harness deterministically repairs `script.js` -> `app.js` & `style.css` -> `styles.css`,
            passes Playwright with zero 404s, applies the CSS visual upgrade via bare-fence fallback,
            and never prints the contradictory "No edits required — UI already passed" message!
        """
        broken_asset_html = _SEED_HTML.replace('href="styles.css"', 'href="style.css"').replace('src="app.js"', 'src="script.js"')
        with open(os.path.join(self.proj_dir, "index.html"), "w", encoding="utf-8") as fh:
            fh.write(broken_asset_html)

        # Confirm initial Playwright audit sees the 404 on script.js & fails
        rep_before = inspect_built_app_ui(
            project_dir=self.proj_dir,
            proj_slug="task_board_app",
            html_entry="index.html",
            target_score=85,
        )
        self.assertFalse(rep_before.passed)
        self.assertTrue(any("script.js" in err for err in rep_before.network_errors), rep_before.network_errors)

        # SLM outputs ONLY a bare ```css``` fence (no ===FILE: styles.css=== header!)
        bare_css_reply = (
            "Here is the upgraded design system:\n"
            "```css\n"
            ":root { --bg: #0f172a; --card: #1e293b; --fg: #f8fafc; --accent: #6366f1; --border: #334155; }\n"
            "body { margin: 0; font-family: Inter, system-ui, sans-serif; background: var(--bg); color: var(--fg); }\n"
            ".board-container { max-width: 860px; margin: 28px auto; padding: 24px; background: var(--card); border: 1px solid var(--border); border-radius: 14px; box-shadow: 0 10px 28px rgba(0,0,0,0.25); }\n"
            ".controls-row { display: flex; gap: 10px; margin-bottom: 18px; }\n"
            "input { flex: 1; padding: 10px 14px; border-radius: 8px; border: 1px solid var(--border); background: #0f172a; color: var(--fg); }\n"
            "button { padding: 10px 16px; border-radius: 8px; border: none; background: var(--accent); color: #fff; font-weight: 600; cursor: pointer; }\n"
            "```\n"
        )
        stm = TurnStateMachine()
        with patch.object(AgenticSoftwareArchitect, "_call_slm_text", return_value=(bare_css_reply, "mock-slm", "mock")):
            out = stm.run_turn(
                "improve ui design",
                session_id=f"sess_404_{uuid.uuid4().hex[:6]}",
                interaction_mode="agent",
                active_project_dir=self.proj_dir,
            )

        self.assertEqual(out.mode, "ui_self_improved", msg=out.final_text)
        so = out.structured_output or {}
        self.assertTrue(so.get("test_passed"), msg=so.get("diag_errors"))
        self.assertTrue(so.get("ui_passed"), msg=so.get("ui_report"))
        self.assertEqual(so.get("ui_score"), 100)
        self.assertIn("index.html", so.get("changed_files", []))
        self.assertIn("styles.css", so.get("changed_files", []))
        self.assertNotIn("No edits required", out.final_text)

        with open(os.path.join(self.proj_dir, "index.html"), encoding="utf-8") as fh:
            healed_html = fh.read()
        self.assertIn('src="app.js"', healed_html)
        self.assertIn('href="styles.css"', healed_html)
        self.assertNotIn("script.js", healed_html)
        with open(os.path.join(self.proj_dir, "styles.css"), encoding="utf-8") as fh:
            self.assertIn("box-shadow", fh.read())


if __name__ == "__main__":
    unittest.main()
