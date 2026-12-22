"""
Comprehensive End-to-End Test Suite for SLMAgents VS Code & Antigravity Coding Plugins.

Covers:
  1. `.vsix` (VS Code + Antigravity IDE / Open VSX) & native Antigravity plugin packaging,
     XML/JSON schema integrity, PNG icon validity, and zero third-party model names.
  2. Live stdio subprocess tests of `./slm mcp-serve` across BOTH `jsonl` and `Content-Length`
     JSON-RPC 2.0 framings, plus the exact `mcp_config.json` bootstrap command shipped in the
     native Antigravity plugin.
  3. Deep coding & app-testing workflows:
     - `slm_diagnose_and_test_app` catching Python syntax, JS syntax, DOM wiring, and failing tests
       with structured `{file, line, column, severity, message}` diagnostics
     - `slm_fix_code_issues` surgically healing broken workspace files to green `passed: True`
     - `slm_generate_unit_tests` synthesizing & executing both Python (`unittest`) and JS (`node:test`) suites
     - `slm_verify_sql` (`SLMAgents-Text2SQL-R1-1.5B` + SQLite `EXPLAIN QUERY PLAN`)
  4. Headless Node.js execution of `ide_extensions/vscode-slmagents/extension.js` against a mocked
     `vscode` API: activation, all 7 commands, `CodeLensProvider`, `DiagnosticCollection` Problems
     panel population & clearing, Webview Studio HTML verification, and automatic stdio MCP fallback.
  5. FastAPI HTTP endpoints (`/api/ide/*`, `/api/installers/download/vscode-vsix`,
     `/api/installers/download/antigravity-plugin`, `/api/stats/downloads`) + Open VSX & VS Code
     Marketplace Gallery response parsers and zero-double-counting arithmetic.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestVSCodeAndAntigravityPlugins(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_offline = os.environ.get("SLM_OFFLINE")
        os.environ["SLM_OFFLINE"] = "1"

    def tearDown(self) -> None:
        if self._prev_offline is None:
            os.environ.pop("SLM_OFFLINE", None)
        else:
            os.environ["SLM_OFFLINE"] = self._prev_offline

    def test_01_packaging_schemas_and_zero_third_party_models(self) -> None:
        from scripts.package_ide_plugins import AGY_PLUGIN_DIR, VSCODE_EXT_DIR, package_all
        from scripts.publish_ide_plugins import ALLOWED_AGY_PLUGIN_KEYS, validate_plugin_bundles

        with tempfile.TemporaryDirectory(prefix="slm_pkg_test_") as tmp_out:
            built = package_all(Path(tmp_out))
            vsix_path = Path(built["vsix_path"])
            agy_zip_path = Path(built["antigravity_zip_path"])

            self.assertTrue(vsix_path.is_file())
            self.assertTrue(agy_zip_path.is_file())

            errors = validate_plugin_bundles(vsix_path, agy_zip_path)
            self.assertEqual(errors, [], f"Validation errors: {errors}")

            # Inspect OPC .vsix XML manifest & package.json
            with zipfile.ZipFile(vsix_path, "r") as zf:
                manifest_xml = zf.read("extension.vsixmanifest").decode("utf-8")
                root = ET.fromstring(manifest_xml)
                ns = {"vsx": "http://schemas.microsoft.com/developer/vsx-schema/2011"}
                ident = root.find("./vsx:Metadata/vsx:Identity", ns)
                self.assertIsNotNone(ident)
                self.assertEqual(ident.attrib.get("Id"), "slmagents-coding-studio")
                self.assertEqual(ident.attrib.get("Publisher"), "slmagents")
                self.assertEqual(ident.attrib.get("Version"), "0.2.2")

                pkg_json = json.loads(zf.read("extension/package.json").decode("utf-8"))
                cmd_ids = {c["command"] for c in pkg_json["contributes"]["commands"]}
                self.assertEqual(
                    cmd_ids,
                    {
                        "slmagents.openStudio",
                        "slmagents.buildApp",
                        "slmagents.testWorkspace",
                        "slmagents.generateTests",
                        "slmagents.fixIssues",
                        "slmagents.verifySql",
                        "slmagents.askSpecialist",
                    },
                )

            # Inspect Native Antigravity Plugin zip & strict top-level keys
            with zipfile.ZipFile(agy_zip_path, "r") as azf:
                anames = set(azf.namelist())
                for expected in (
                    "slmagents/plugin.json",
                    "slmagents/mcp_config.json",
                    "slmagents/assets/logo.svg",
                    "slmagents/skills/slmagents-build-and-test/SKILL.md",
                    "slmagents/agents/slmagents-app-tester.md",
                    "slmagents/rules/AGENTS.md",
                ):
                    self.assertIn(expected, anames)
                pjson = json.loads(azf.read("slmagents/plugin.json").decode("utf-8"))
                self.assertTrue(set(pjson.keys()).issubset(ALLOWED_AGY_PLUGIN_KEYS))
                self.assertEqual(pjson["name"], "slmagents")
                self.assertEqual(len(pjson["suggestedPrompts"]), 3)

            # Dry-run CLI publisher check
            dry_proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "publish_ide_plugins.py"), "--dry-run"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(dry_proc.returncode, 0, dry_proc.stderr or dry_proc.stdout)
            dry_report = json.loads(dry_proc.stdout)
            self.assertTrue(dry_report["ok"])
            self.assertTrue(dry_report["dry_run"])
            self.assertTrue((VSCODE_EXT_DIR / "assets" / "icon.png").is_file())
            self.assertTrue((AGY_PLUGIN_DIR / "plugin.json").is_file())

    def test_02_mcp_stdio_jsonl_and_content_length_plus_antigravity_bootstrap(self) -> None:
        env = dict(os.environ)
        env["SLM_OFFLINE"] = "1"
        env["PYTHONPATH"] = str(REPO_ROOT)

        proc = subprocess.Popen(
            [sys.executable, "-m", "slm_harness.surfaces.cli_tui", "mcp-serve"],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            # 1. JSONL initialize request
            init_req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
            }
            proc.stdin.write((json.dumps(init_req) + "\n").encode("utf-8"))
            proc.stdin.flush()
            line1 = proc.stdout.readline().decode("utf-8")
            resp1 = json.loads(line1)
            self.assertEqual(resp1["id"], 1)
            self.assertEqual(resp1["result"]["protocolVersion"], "2025-03-26")
            self.assertEqual(resp1["result"]["serverInfo"]["name"], "slmagents-harness")

            # 2. Content-Length framed tools/list request over the same stream
            list_req_bytes = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}).encode("utf-8")
            framed = f"Content-Length: {len(list_req_bytes)}\r\n\r\n".encode("ascii") + list_req_bytes
            proc.stdin.write(framed)
            proc.stdin.flush()

            hdr = proc.stdout.readline().decode("ascii").strip()
            self.assertTrue(hdr.lower().startswith("content-length:"), f"Unexpected header: {hdr}")
            body_len = int(hdr.split(":", 1)[1].strip())
            blank = proc.stdout.readline()
            self.assertIn(blank, (b"\r\n", b"\n"))
            body_bytes = proc.stdout.read(body_len)
            resp2 = json.loads(body_bytes.decode("utf-8"))
            tool_names = {t["name"] for t in resp2["result"]["tools"]}
            for required_tool in (
                "slm_ide_chat",
                "slm_build_app",
                "slm_diagnose_and_test_app",
                "slm_generate_unit_tests",
                "slm_fix_code_issues",
                "slm_verify_sql",
                "slm_ask_specialist",
            ):
                self.assertIn(required_tool, tool_names)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
            proc.terminate()
            proc.wait(timeout=5)

        # 3. Also test the exact command + args shipped in `ide_extensions/antigravity-plugin/slmagents/mcp_config.json`
        mcp_cfg = json.loads(
            (REPO_ROOT / "ide_extensions" / "antigravity-plugin" / "slmagents" / "mcp_config.json").read_text(encoding="utf-8")
        )
        srv = mcp_cfg["mcpServers"]["slmagents-harness"]
        boot_env = dict(os.environ)
        boot_env.update(srv.get("env") or {})
        boot_env["SLMAGENTS_HOME"] = str(REPO_ROOT)
        boot_proc = subprocess.Popen(
            [srv["command"], *srv["args"]],
            cwd=str(REPO_ROOT),
            env=boot_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            assert boot_proc.stdin is not None and boot_proc.stdout is not None
            boot_proc.stdin.write(b'{"jsonrpc":"2.0","id":99,"method":"ping","params":{}}\n')
            boot_proc.stdin.flush()
            pong = json.loads(boot_proc.stdout.readline().decode("utf-8"))
            self.assertEqual(pong["id"], 99)
            self.assertEqual(pong["result"], {})
        finally:
            for stream in (boot_proc.stdin, boot_proc.stdout, boot_proc.stderr):
                if stream is not None:
                    stream.close()
            boot_proc.terminate()
            boot_proc.wait(timeout=5)

    def test_03_diagnose_heal_unit_test_generation_and_sql_verification(self) -> None:
        from slm_harness.surfaces.mcp_server import (
            ide_diagnose_and_test_app,
            ide_fix_code_issues,
            ide_generate_unit_tests,
            ide_verify_sql,
        )

        with tempfile.TemporaryDirectory(prefix="slm_ide_workflow_") as tmpdir:
            # 1. Create an application folder with an intentional JS truncation + broken HTML DOM ID
            js_file = Path(tmpdir) / "app.js"
            html_file = Path(tmpdir) / "index.html"
            py_mod = Path(tmpdir) / "calculator.py"

            js_file.write_text(
                "function updateTotal() {\n"
                "  const el = document.getElementById('result-box');\n"
                "  if (el) el.textContent = '42';\n",  # Missing closing '}'!
                encoding="utf-8",
            )
            html_file.write_text(
                "<!DOCTYPE html><html><head><title>App</title></head>"
                "<body><div id='result-box'>0</div><script src='app.js'></script></body></html>\n",
                encoding="utf-8",
            )
            py_mod.write_text(
                textwrap.dedent(
                    """\
                    def add_numbers(a, b):
                        return a + b

                    def reset_counter():
                        return 0

                    class ScoreTracker:
                        def __init__(self):
                            self.score = 0

                        def increment(self):
                            self.score += 1
                            return self.score
                    """
                ),
                encoding="utf-8",
            )

            # Diagnose -> must fail due to truncated app.js and report structured diagnostic for Problems pane
            diag1 = ide_diagnose_and_test_app(tmpdir)
            self.assertTrue(diag1["ok"])
            self.assertFalse(diag1["passed"])
            self.assertGreaterEqual(len(diag1["errors"]), 1)
            self.assertGreaterEqual(len(diag1["diagnostics"]), 1)
            self.assertTrue(any("app.js" in d["file"] or "app.js" in d["message"] for d in diag1["diagnostics"]))

            # Auto-fix -> surgically closes truncated JS block and re-verifies green!
            fixed = ide_fix_code_issues(tmpdir)
            self.assertTrue(fixed["ok"])
            self.assertTrue(fixed["passed"], f"Expected surgical auto-fix pass, got: {fixed}")
            self.assertIn("app.js", fixed["changed_files"])

            # Generate & run Python unit tests for `calculator.py`
            py_tests = ide_generate_unit_tests(str(py_mod), write_to_disk=True, run_generated_tests=True)
            self.assertTrue(py_tests["ok"])
            self.assertTrue(py_tests["passed"], py_tests.get("test_output", ""))
            self.assertTrue(Path(py_tests["test_file"]).is_file())

            # Generate & run Node unit tests for a CommonJS JS module (`formatter.js`)
            fmt_js = Path(tmpdir) / "formatter.js"
            fmt_js.write_text(
                "function formatUsd(amount) { return '$' + Number(amount).toFixed(2); }\n"
                "module.exports = { formatUsd };\n",
                encoding="utf-8",
            )
            js_tests = ide_generate_unit_tests(str(fmt_js), write_to_disk=True, run_generated_tests=True)
            self.assertTrue(js_tests["ok"])
            self.assertTrue(js_tests["passed"], js_tests.get("test_output", ""))
            self.assertTrue(Path(js_tests["test_file"]).is_file())

            # Full workspace diagnostic now executes both Python unittest AND Node `node --test` suites!
            diag_all = ide_diagnose_and_test_app(tmpdir, run_external_runners=True)
            self.assertTrue(diag_all["passed"], diag_all["summary"])
            self.assertGreaterEqual(diag_all["tests_run"], 2)

            # SQL verification against a real SQLite DB
            db_path = Path(tmpdir) / "ledger.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE invoices (id INTEGER PRIMARY KEY, client TEXT, amount REAL, paid INTEGER)")
            conn.commit()
            conn.close()

            sql_ok = ide_verify_sql(
                "SELECT client, SUM(amount) AS total_due FROM invoices WHERE paid = 0 GROUP BY client",
                str(db_path),
            )
            self.assertTrue(sql_ok["passed"], sql_ok)
            self.assertEqual(sql_ok["model"], "SLMAgents-Text2SQL-R1-1.5B")
            self.assertGreater(len(sql_ok["explain_plan"]), 0)

            sql_bad = ide_verify_sql("SELECT nonexistent_col FROM invoices", str(db_path))
            self.assertFalse(sql_bad["passed"])
            self.assertIn("nonexistent_col", sql_bad["error"])

    def test_04_vscode_extension_headless_nodejs_runtime_and_stdio_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slm_vscode_ext_vm_") as tmp_ws:
            sample_py = Path(tmp_ws) / "billing.py"
            broken_py = Path(tmp_ws) / "broken_mod.py"
            sample_py.write_text(
                "def calculate_tax(amount, rate=0.15):\n"
                "    return round(amount * rate, 2)\n\n"
                "def _private_helper():\n"
                "    return True\n\n"
                "class InvoiceEngine:\n"
                "    def total(self):\n"
                "        return 100\n",
                encoding="utf-8",
            )
            broken_py.write_text("def bad_fn(:\n    pass\n", encoding="utf-8")

            node_driver = Path(tmp_ws) / "_run_vscode_test.cjs"
            node_driver.write_text(
                textwrap.dedent(
                    f"""\
                    "use strict";
                    const Module = require("module");
                    const fs = require("fs");
                    const path = require("path");
                    const assert = require("assert");

                    const wsRoot = {json.dumps(tmp_ws)};
                    const repoRoot = {json.dumps(str(REPO_ROOT))};
                    const samplePy = {json.dumps(str(sample_py))};
                    const brokenPy = {json.dumps(str(broken_py))};

                    const registeredCommands = new Map();
                    const problemEntries = new Map();
                    let codeLensProvider = null;
                    let webviewProvider = null;
                    let openedDocs = [];

                    const vscodeMock = {{
                      StatusBarAlignment: {{ Right: 2, Left: 1 }},
                      DiagnosticSeverity: {{ Error: 0, Warning: 1, Information: 2, Hint: 3 }},
                      Uri: {{
                        file: (p) => ({{ scheme: "file", fsPath: p, toString: () => "file://" + p }}),
                      }},
                      Range: class Range {{
                        constructor(sl, sc, el, ec) {{
                          this.start = {{ line: sl, character: sc }};
                          this.end = {{ line: el, character: ec }};
                        }}
                      }},
                      Diagnostic: class Diagnostic {{
                        constructor(range, message, severity) {{
                          this.range = range;
                          this.message = message;
                          this.severity = severity;
                        }}
                      }},
                      CodeLens: class CodeLens {{
                        constructor(range, command) {{
                          this.range = range;
                          this.command = command;
                        }}
                      }},
                      window: {{
                        activeTextEditor: {{
                          document: {{
                            uri: {{ scheme: "file", fsPath: samplePy }},
                            getText: () => fs.readFileSync(samplePy, "utf8"),
                          }},
                        }},
                        createOutputChannel: () => ({{
                          appendLine: () => {{}},
                          append: () => {{}},
                          dispose: () => {{}},
                        }}),
                        createStatusBarItem: () => ({{
                          text: "",
                          tooltip: "",
                          command: "",
                          show: () => {{}},
                          dispose: () => {{}},
                        }}),
                        registerWebviewViewProvider: (id, provider) => {{
                          webviewProvider = {{ id, provider }};
                          return {{ dispose: () => {{}} }};
                        }},
                        showInformationMessage: () => Promise.resolve(),
                        showWarningMessage: () => Promise.resolve(),
                        showErrorMessage: () => Promise.resolve(),
                        showTextDocument: (doc) => {{
                          openedDocs.push(doc.uri.fsPath);
                          return Promise.resolve();
                        }},
                      }},
                      workspace: {{
                        workspaceFolders: [{{ uri: {{ fsPath: wsRoot }} }}],
                        getConfiguration: () => ({{
                          get: (key, defVal) => {{
                            if (key === "serverUrl") return "http://127.0.0.1:19"; // Force stdio MCP fallback!
                            // Leave slmRepoPath & pythonPath EMPTY ("") to verify zero-config auto-discovery!
                            return defVal !== undefined ? defVal : "";
                          }},
                        }}),
                        openTextDocument: (uri) => Promise.resolve({{ uri, getText: () => fs.readFileSync(uri.fsPath, "utf8") }}),
                        onDidSaveTextDocument: () => ({{ dispose: () => {{}} }}),
                      }},
                      languages: {{
                        createDiagnosticCollection: () => ({{
                          clear: () => problemEntries.clear(),
                          set: (uri, diags) => problemEntries.set(uri.fsPath, diags),
                          dispose: () => {{}},
                        }}),
                        registerCodeLensProvider: (_sel, provider) => {{
                          codeLensProvider = provider;
                          return {{ dispose: () => {{}} }};
                        }},
                      }},
                      commands: {{
                        registerCommand: (id, fn) => {{
                          registeredCommands.set(id, fn);
                          return {{ dispose: () => {{}} }};
                        }},
                        executeCommand: async (id, ...args) => {{
                          if (registeredCommands.has(id)) return await registeredCommands.get(id)(...args);
                          return null;
                        }},
                      }},
                    }};

                    const origLoad = Module._load;
                    Module._load = function (request, parent, isMain) {{
                      if (request === "vscode") return vscodeMock;
                      return origLoad.apply(this, arguments);
                    }};

                    const ext = require(path.join(repoRoot, "ide_extensions", "vscode-slmagents", "extension.js"));

                    (async () => {{
                      const ctx = {{ subscriptions: [], extensionUri: vscodeMock.Uri.file(repoRoot) }};
                      const api = ext.activate(ctx);

                      // 1. Verify all 7 commands registered
                      assert.strictEqual(registeredCommands.size, 7);
                      assert.ok(webviewProvider && webviewProvider.id === "slmagents.studioView");

                      // 2. Verify Webview HTML renders STRICTLY ONE single textbox (like Copilot / Kilo Code / Claude) & zero third-party model names
                      const postedMessages = [];
                      let onWebviewMsg = null;
                      webviewProvider.provider.resolveWebviewView({{
                        webview: {{
                          options: {{}},
                          html: "",
                          postMessage: (m) => {{ postedMessages.push(m); }},
                          onDidReceiveMessage: (cb) => {{ onWebviewMsg = cb; }},
                        }},
                      }});
                      const html = webviewProvider.provider.getHtml();
                      assert.strictEqual((html.match(/<textarea\\b/gi) || []).length, 1, "Must have strictly 1 single textarea");
                      assert.strictEqual((html.match(/<input\\b/gi) || []).length, 0, "Must have 0 extra input boxes");
                      assert.ok(html.includes("SLMAgents-Text2SQL-R1-1.5B"));
                      assert.ok(html.includes("SLMAgents-HSPNet"));
                      assert.strictEqual(/qwen|llama|whisper|minilm|mxbai|florence|moondream/i.test(html), false);

                      // 2a. Compile AND execute the REAL <script> inside webview.html in Node vm, simulating typing "hi" + pressing Enter AND clicking Send button!
                      const vm = require("vm");
                      const scriptMatch = html.match(/<script>([\\s\\S]*?)<\\/script>/i);
                      assert.ok(scriptMatch && scriptMatch[1], "Expected <script> block in webview HTML");
                      const compiledScript = new vm.Script(scriptMatch[1], {{ filename: "webview-inline.js" }});

                      const domListeners = {{}};
                      const makeEl = (id) => ({{
                        id,
                        value: "",
                        textContent: "",
                        innerHTML: "",
                        title: "",
                        className: "",
                        scrollHeight: 40,
                        scrollTop: 0,
                        style: {{}},
                        classList: {{ toggle: () => {{}} }},
                        children: [],
                        appendChild(child) {{ this.children.push(child); }},
                        querySelectorAll: () => [],
                        getAttribute: () => "",
                        addEventListener(ev, fn) {{
                          domListeners[id + ":" + ev] = fn;
                        }},
                      }});
                      const els = {{
                        "thread": makeEl("thread"),
                        "welcome": makeEl("welcome"),
                        "chat-input": makeEl("chat-input"),
                        "send-btn": makeEl("send-btn"),
                        "mode-btn": makeEl("mode-btn"),
                        "ctx-pill": makeEl("ctx-pill"),
                        "new-chat-btn": makeEl("new-chat-btn"),
                        "thinking": makeEl("thinking"),
                      }};
                      const webviewSentToExt = [];
                      let winMsgHandler = null;
                      const sandbox = {{
                        acquireVsCodeApi: () => ({{
                          postMessage: (m) => webviewSentToExt.push(m),
                        }}),
                        document: {{
                          getElementById: (id) => els[id] || makeEl(id),
                          createElement: (tag) => makeEl(tag),
                          querySelectorAll: () => [],
                        }},
                        window: {{
                          addEventListener: (ev, fn) => {{ if (ev === "message") winMsgHandler = fn; }},
                        }},
                        console,
                      }};
                      compiledScript.runInNewContext(sandbox);
                      assert.strictEqual(webviewSentToExt[0].type, "ready");

                      // Simulate user typing "hi" and pressing Enter in #chat-input!
                      els["chat-input"].value = "hi";
                      let prevented = false;
                      domListeners["chat-input:keydown"]({{
                        key: "Enter",
                        keyCode: 13,
                        shiftKey: false,
                        isComposing: false,
                        preventDefault: () => {{ prevented = true; }},
                      }});
                      assert.strictEqual(prevented, true);
                      const chatFromEnter = webviewSentToExt.find((m) => m.type === "chat" && m.text === "hi");
                      assert.ok(chatFromEnter, "Pressing Enter must dispatch chat message 'hi'");
                      // Deliver backend result back into webview window & verify send button resets and user can click ↑ too!
                      winMsgHandler({{ data: {{ type: "result", data: {{ ok: true, reply: "Hello from CPU!", model_label: "SLM Core Engine" }} }} }});
                      els["chat-input"].value = "/test";
                      domListeners["send-btn:click"]();
                      const chatFromClick = webviewSentToExt.find((m) => m.type === "chat" && m.text === "/test");
                      assert.ok(chatFromClick, "Clicking ↑ send button must dispatch chat message '/test'");

                      // 2b. Send "hi" through the single chat box with zero slmRepoPath config (exact user screenshot scenario!)
                      await onWebviewMsg({{ type: "chat", text: "hi", mode: "agent", includeActiveFile: true }});
                      const hiResult = postedMessages.filter((m) => m.type === "result").pop();
                      assert.ok(hiResult && hiResult.data && hiResult.data.ok === true, "Expected 'hi' chat turn to succeed without code=1");
                      assert.strictEqual(hiResult.data.action, "greeting");

                      // 3. Verify CodeLens generation on Python functions, classes & methods (skipping _private_helper)
                      const lenses = codeLensProvider.provideCodeLenses(vscodeMock.window.activeTextEditor.document);
                      assert.strictEqual(lenses.length, 6); // 3 public symbols (calculate_tax, InvoiceEngine, total) * 2 lenses each

                      // 4. Send "/test" through the single chat box -> populates Problems panel for broken_mod.py!
                      await onWebviewMsg({{ type: "chat", text: "/test", mode: "agent", includeActiveFile: true }});
                      assert.strictEqual(api.client.lastTransport, "stdio-mcp");
                      assert.ok(problemEntries.size >= 1, "Expected Problems panel DiagnosticCollection to have entries");

                      // Remove broken_mod.py -> "/test" in single chat box clears Problems panel!
                      fs.unlinkSync(brokenPy);
                      await onWebviewMsg({{ type: "chat", text: "/test", mode: "agent", includeActiveFile: true }});
                      assert.strictEqual(problemEntries.size, 0, "Expected Problems panel to clear on green pass");

                      // 5. Send "/gentests" through the single chat box -> writes & opens `tests/test_billing.py`
                      await onWebviewMsg({{ type: "chat", text: "/gentests", mode: "agent", includeActiveFile: true }});
                      const lastResult = postedMessages.filter((m) => m.type === "result").pop();
                      assert.ok(lastResult && lastResult.data && lastResult.data.passed === true);
                      assert.ok(fs.existsSync(lastResult.data.test_file));
                      assert.ok(openedDocs.includes(lastResult.data.test_file));

                      ext.deactivate();
                      console.log(JSON.stringify({{ ok: true, transport: api.client.lastTransport, lenses: lenses.length }}));
                    }})().catch((err) => {{
                      console.error(err);
                      ext.deactivate();
                      process.exit(1);
                    }});
                    """
                ),
                encoding="utf-8",
            )

            proc = subprocess.run(
                ["node", str(node_driver)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, f"Node extension VM test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
            out_json = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertTrue(out_json["ok"])
            self.assertEqual(out_json["transport"], "stdio-mcp")
            self.assertEqual(out_json["lenses"], 6)

    def test_05_fastapi_routes_plugin_downloads_and_marketplace_stats_tracking(self) -> None:
        from fastapi.testclient import TestClient
        import main
        from slm_harness.telemetry.ide_plugin_stats import (
            collect_ide_plugin_download_stats,
            parse_open_vsx_response,
            parse_vscode_marketplace_response,
            read_direct_plugin_downloads,
            split_github_release_downloads,
        )

        # 1. Unit-verify Open VSX, VS Code Marketplace, and GitHub Release splitters
        ovsx_parsed = parse_open_vsx_response({"version": "0.2.0", "downloadCount": 142})
        self.assertTrue(ovsx_parsed["published"])
        self.assertEqual(ovsx_parsed["downloads"], 142)

        vsce_parsed = parse_vscode_marketplace_response(
            {
                "results": [
                    {
                        "extensions": [
                            {
                                "versions": [{"version": "0.2.0"}],
                                "statistics": [
                                    {"statisticName": "install", "value": 210},
                                    {"statisticName": "updateCount", "value": 35},
                                ],
                            }
                        ]
                    }
                ]
            }
        )
        self.assertTrue(vsce_parsed["published"])
        self.assertEqual(vsce_parsed["installs"], 210)
        self.assertEqual(vsce_parsed["updates"], 35)
        self.assertEqual(vsce_parsed["downloads"], 245)

        non_plug, plug_only = split_github_release_downloads(
            [
                {
                    "assets": [
                        {"name": "SLMAgents-2.0-macOS-Installer.dmg", "download_count": 50},
                        {"name": "slmagents-coding-studio-0.2.0.vsix", "download_count": 19},
                        {"name": "slmagents-antigravity-plugin-0.2.0.zip", "download_count": 11},
                    ]
                }
            ]
        )
        self.assertEqual(non_plug, 50)
        self.assertEqual(plug_only, 30)

        # 2. End-to-end FastAPI TestClient verification
        with tempfile.TemporaryDirectory(prefix="slm_ide_api_") as tmpdir:
            stats_file = os.path.join(tmpdir, "ide_plugin_downloads.json")
            prev_stats_env = os.environ.get("SLM_IDE_PLUGIN_STATS_FILE")
            os.environ["SLM_IDE_PLUGIN_STATS_FILE"] = stats_file
            try:
                client = TestClient(main.app)

                # Verify catalog exposes both new plugin bundles
                cat = client.get("/api/installers").json()
                cat_ids = {item["id"] for item in cat["installers"]}
                self.assertIn("vscode-vsix", cat_ids)
                self.assertIn("antigravity-plugin", cat_ids)

                # Download both plugin bundles & verify binary archive integrity + counter increment
                r_vsix = client.get("/api/installers/download/vscode-vsix")
                self.assertEqual(r_vsix.status_code, 200)
                with zipfile.ZipFile(io.BytesIO(r_vsix.content), "r") as zf:
                    self.assertIn("extension/package.json", zf.namelist())

                r_agy = client.get("/api/installers/download/antigravity-plugin")
                self.assertEqual(r_agy.status_code, 200)
                with zipfile.ZipFile(io.BytesIO(r_agy.content), "r") as zf:
                    self.assertIn("slmagents/plugin.json", zf.namelist())

                direct_state = read_direct_plugin_downloads()
                self.assertEqual(direct_state["vscode_vsix"], 1)
                self.assertEqual(direct_state["antigravity_plugin"], 1)

                agg = collect_ide_plugin_download_stats(github_plugin_releases_override=30, offline=True)
                self.assertEqual(agg["direct_portal"], 2)
                self.assertEqual(agg["github_releases"], 30)
                self.assertEqual(agg["total_downloads"], 32)

                # Verify `/api/stats/downloads` includes `ide_plugins` in ecosystem total
                dl_resp = client.get("/api/stats/downloads?refresh=true")
                self.assertEqual(dl_resp.status_code, 200)
                dl_data = dl_resp.json()
                self.assertIn("ide_plugins", dl_data)
                self.assertGreaterEqual(dl_data["ide_plugins"]["total_downloads"], 2)
                expected_sum = (
                    dl_data["pypi"]["totals"]["with_mirrors"]
                    + dl_data["huggingface"]["total_downloads"]
                    + dl_data["github"]["total_downloads"]
                    + dl_data["ide_plugins"]["total_downloads"]
                )
                self.assertEqual(dl_data["ecosystem_total_with_mirrors"], expected_sum)

                # Verify `/api/ide/diagnose-and-test` & `/api/ide/verify-sql` HTTP routes
                mod_file = Path(tmpdir) / "service.py"
                mod_file.write_text("def ping():\n    return 'pong'\n", encoding="utf-8")
                r_diag = client.post("/api/ide/diagnose-and-test", json={"project_dir": tmpdir})
                self.assertEqual(r_diag.status_code, 200)
                self.assertTrue(r_diag.json()["passed"])

                r_sql = client.post(
                    "/api/ide/verify-sql",
                    json={
                        "question_or_sql": "SELECT id, title FROM tasks WHERE done = 1",
                        "schema_or_db_path": "CREATE TABLE tasks (id INT, title TEXT, done INT);",
                    },
                )
                self.assertEqual(r_sql.status_code, 200)
                self.assertTrue(r_sql.json()["passed"])
            finally:
                if prev_stats_env is None:
                    os.environ.pop("SLM_IDE_PLUGIN_STATS_FILE", None)
                else:
                    os.environ["SLM_IDE_PLUGIN_STATS_FILE"] = prev_stats_env

    def test_06_build_app_ephemeral_and_workspace_verified_end_to_end(self) -> None:
        from slm_harness.kernel.session_workspace import get_session_workspace_manager
        from slm_harness.surfaces.mcp_server import ide_build_app, ide_diagnose_and_test_app

        ws_mgr = get_session_workspace_manager()
        # 1. Default `ide_build_app` (no `target_folder`) must isolate inside ephemeral session workspace & clean up
        sess_id = "ide_ephemeral_build_test_01"
        try:
            res_eph = ide_build_app(
                prompt="Build a web based unit converter calculator UI",
                target_folder="",
                session_id=sess_id,
            )
            self.assertTrue(res_eph["ok"])
            self.assertTrue(res_eph["ephemeral_session"])
            if res_eph.get("project_dir"):
                self.assertTrue(ws_mgr.is_ephemeral_path(res_eph["project_dir"]))
                diag_built = ide_diagnose_and_test_app(res_eph["project_dir"])
                self.assertTrue(diag_built["passed"], diag_built["summary"])
            # Ensure public model label never leaks third-party vendor strings
            self.assertNotRegex(res_eph.get("model_label", ""), r"(?i)qwen|llama|whisper|minilm|mxbai")
        finally:
            ws_mgr.cleanup_session(sess_id)

        # 2. Explicit `target_folder` writes into the caller's workspace folder and passes diagnostics
        with tempfile.TemporaryDirectory(prefix="slm_ide_explicit_build_") as explicit_ws:
            res_ws = ide_build_app(
                prompt="Build a web based tip calculator UI",
                target_folder=explicit_ws,
                session_id="ide_explicit_build_test_02",
            )
            self.assertTrue(res_ws["ok"])
            self.assertFalse(res_ws["ephemeral_session"])
            if res_ws.get("project_dir") and os.path.isdir(res_ws["project_dir"]):
                diag_ws = ide_diagnose_and_test_app(res_ws["project_dir"])
                self.assertTrue(diag_ws["passed"], diag_ws["summary"])


if __name__ == "__main__":
    unittest.main()
