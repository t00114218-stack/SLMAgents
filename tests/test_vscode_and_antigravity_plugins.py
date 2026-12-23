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
                pkg_json = json.loads(zf.read("extension/package.json").decode("utf-8"))
                self.assertEqual(ident.attrib.get("Version"), pkg_json["version"])
                self.assertEqual(pkg_json["version"], "0.3.0")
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
                        "slmagents.reportIssue",
                        "slmagents.runPythonApp",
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
                    const sessionsFile = path.join(wsRoot, "ide_sessions_test.json");
                    process.env.SLM_IDE_SESSIONS_FILE = sessionsFile;
                    process.env.SLM_IDE_RESTORE_DIR = path.join(wsRoot, "_restore_points_test");

                    const registeredCommands = new Map();
                    const problemEntries = new Map();
                    let codeLensProvider = null;
                    let webviewProvider = null;
                    let openedDocs = [];
                    let openedExternalUrls = [];
                    let authCalls = [];
                    let inputBoxQueue = [];
                    let infoModalChoice = undefined;
                    let terminalCommandsSent = [];

                    const vscodeMock = {{
                      StatusBarAlignment: {{ Right: 2, Left: 1 }},
                      ViewColumn: {{ One: 1, Two: 2, Beside: -2 }},
                      DiagnosticSeverity: {{ Error: 0, Warning: 1, Information: 2, Hint: 3 }},
                      Uri: {{
                        file: (p) => ({{ scheme: "file", fsPath: p, toString: () => "file://" + p }}),
                        parse: (u) => ({{ scheme: "https", toString: () => String(u) }}),
                      }},
                      env: {{
                        openExternal: (uri) => {{
                          openedExternalUrls.push(uri.toString());
                          return Promise.resolve(true);
                        }},
                      }},
                      authentication: {{
                        getSession: async (providerId, scopes, opts) => {{
                          authCalls.push({{ providerId, scopes, opts }});
                          if (opts && opts.createIfNone) {{
                            return {{
                              id: "gh_sess_1",
                              accessToken: "mock_oauth_user_session_token",
                              account: {{ id: "101", label: "developer-user" }},
                            }};
                          }}
                          return null;
                        }},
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
                        registerWebviewViewProvider: (id, provider, options) => {{
                          webviewProvider = {{ id, provider, options }};
                          return {{ dispose: () => {{}} }};
                        }},
                        showInformationMessage: (_msg, ...items) => {{
                          if (infoModalChoice !== undefined) return Promise.resolve(infoModalChoice);
                          const btns = items.filter((x) => typeof x === "string");
                          return Promise.resolve(btns[0]);
                        }},
                        showInputBox: (opts) => {{
                          if (inputBoxQueue.length > 0) return Promise.resolve(inputBoxQueue.shift());
                          return Promise.resolve(opts && opts.value ? opts.value : "");
                        }},
                        showWarningMessage: () => Promise.resolve(),
                        showErrorMessage: () => Promise.resolve(),
                        showTextDocument: (doc) => {{
                          openedDocs.push(doc.uri.fsPath);
                          return Promise.resolve();
                        }},
                        createWebviewPanel: (_type, title) => ({{
                          title,
                          webview: {{ html: "" }},
                          reveal: () => {{}},
                          onDidDispose: () => {{}},
                        }}),
                        createTerminal: (opts) => ({{
                          name: opts && opts.name,
                          cwd: opts && opts.cwd,
                          exitStatus: undefined,
                          show: () => {{}},
                          sendText: (cmd) => {{ terminalCommandsSent.push(cmd); }},
                        }}),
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

                      // 1. Verify all 9 commands registered + retainContextWhenHidden enabled so switching tabs never wipes chat
                      assert.strictEqual(registeredCommands.size, 9);
                      assert.ok(registeredCommands.has("slmagents.reportIssue"));
                      assert.ok(registeredCommands.has("slmagents.runPythonApp"));
                      assert.ok(webviewProvider && webviewProvider.id === "slmagents.studioView");
                      assert.strictEqual(
                        Boolean(
                          webviewProvider.options &&
                            webviewProvider.options.webviewOptions &&
                            webviewProvider.options.webviewOptions.retainContextWhenHidden
                        ),
                        true,
                        "registerWebviewViewProvider must set retainContextWhenHidden: true"
                      );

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
                        classList: {{
                          toggle: () => {{}},
                          add: () => {{}},
                          remove: () => {{}},
                          contains: () => false,
                        }},
                        contains: () => false,
                        children: [],
                        appendChild(child) {{ this.children.push(child); }},
                        insertBefore(child) {{ this.children.push(child); }},
                        remove() {{}},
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
                          getElementById: (id) => els[id] || (els[id] = makeEl(id)),
                          createElement: (tag) => makeEl(tag),
                          querySelectorAll: () => [],
                          addEventListener: () => {{}},
                        }},
                        window: {{
                          addEventListener: (ev, fn) => {{ if (ev === "message") winMsgHandler = fn; }},
                        }},
                        setInterval: () => 1,
                        clearInterval: () => {{}},
                        console,
                      }};
                      compiledScript.runInNewContext(sandbox);
                      assert.strictEqual(webviewSentToExt[0].type, "ready");
                      assert.ok(html.includes('data-mode="plan"'), "Webview must include Plan mode option");
                      assert.ok(html.includes('id="add-hf-btn"'), "Webview must include Add Model from Hugging Face URL option");
                      assert.ok(html.includes('id="attach-btn"'), "Webview must include file attachment button");
                      assert.ok(html.includes('id="report-issue-btn"'), "Webview top bar must include Report Issue icon button");
                      assert.ok(html.includes("<span>Restore</span>"), "Top-bar Restore button must display explicit 'Restore' text label");
                      assert.ok(html.includes("font-size: 13.8px"), "Webview must use comfortable readable >=13.8px base typography");
                      assert.ok(html.includes("M12 2L2 7l10 5 10-5-10-5z"), "Webview must use official SLMAgents 3-layer brand SVG");
                      assert.strictEqual(/[\\u{{1F300}}-\\u{{1FAFF}}]/u.test(html), false, "Webview must use standard SLMAgents SVGs with zero emojis");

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

                      // While still busy with 'hi', attach a file AND submit a second message ('fix the issues') -> must queue and auto-dispatch when 'hi' finishes!
                      winMsgHandler({{ data: {{ type: "attachmentsAdded", items: [{{ path: samplePy, name: "billing.py", kind: "file" }}] }} }});
                      els["chat-input"].value = "fix the issues";
                      domListeners["send-btn:click"]();
                      assert.strictEqual(
                        webviewSentToExt.filter((m) => m.type === "chat" && m.text === "fix the issues").length,
                        0,
                        "While busy, 'fix the issues' must queue until current turn completes"
                      );

                      // Deliver backend result for 'hi' (with a GFM Markdown table) -> queued 'fix the issues' (with attached billing.py!) must dispatch automatically!
                      winMsgHandler({{ data: {{ type: "context", activeBase: "index.html", hasSelection: false, workspaceName: "calculator_app" }} }});
                      assert.ok(
                        els["ctx-pill-icon"].innerHTML.includes("10 13 8 15 10 17"),
                        "Active file context pill must show file-code SVG icon instead of folder icon"
                      );
                      winMsgHandler({{
                        data: {{
                          type: "result",
                          data: {{
                            ok: true,
                            reply: "Hello from CPU!\\n\\n| File | Lines |\\n| --- | --- |\\n| index.html | 120 |",
                            model_label: "SLM Orchestrator",
                          }},
                        }},
                      }});
                      const renderedAgentCard = els["thread"].children.find((c) => c.className === "msg-agent");
                      const renderedBody = renderedAgentCard && renderedAgentCard.children.find((c) => c.className === "agent-body");
                      assert.ok(
                        renderedBody && renderedBody.innerHTML.includes('<table class="md-table">'),
                        "Markdown tables must render as clean HTML <table class='md-table'>"
                      );
                      const queuedDispatched = webviewSentToExt.find((m) => m.type === "chat" && m.text === "fix the issues");
                      assert.ok(queuedDispatched, "Queued message 'fix the issues' must auto-dispatch as soon as active turn completes");
                      assert.deepStrictEqual(Array.from(queuedDispatched.attachments), [samplePy]);
                      winMsgHandler({{ data: {{ type: "result", data: {{ ok: true, reply: "Fixed!", model_label: "SLM Orchestrator" }} }} }});

                      els["chat-input"].value = "/test";
                      domListeners["send-btn:click"]();
                      const chatFromClick = webviewSentToExt.find((m) => m.type === "chat" && m.text === "/test");
                      assert.ok(chatFromClick, "Clicking send button must dispatch chat message '/test'");

                      // 2a-scroll. Verify Smart Sticky Auto-Scroll: scrolling up during live thoughtEvent stream must NEVER yank scrollTop down!
                      els["thread"].clientHeight = 300;
                      els["thread"].scrollHeight = 1200;
                      els["thread"].scrollTop = 200;
                      domListeners["thread:wheel"]({{ deltaY: -45 }});
                      assert.strictEqual(
                        els["scroll-bottom-btn"].style.display,
                        "inline-flex",
                        "Scrolling up away from bottom must reveal floating Latest jump-to-bottom button"
                      );
                      winMsgHandler({{ data: {{ type: "thoughtEvent", event: {{ kind: "progress", text: "Synthesizing — 512 tokens..." }} }} }});
                      winMsgHandler({{ data: {{ type: "thoughtEvent", event: {{ kind: "step", text: "Verified DOM handlers..." }} }} }});
                      winMsgHandler({{ data: {{ type: "thoughtEvent", event: {{ kind: "file", rel_path: "engine.py", abs_path: "/tmp/engine.py" }} }} }});
                      winMsgHandler({{ data: {{ type: "thoughtEvent", event: {{ kind: "file", rel_path: "engine.py", abs_path: "/tmp/engine.py" }} }} }});
                      winMsgHandler({{ data: {{ type: "thoughtEvent", event: {{ kind: "file", rel_path: "engine.py", abs_path: "/tmp/engine.py" }} }} }});
                      const liveTurnCard = els["thread"].children[els["thread"].children.length - 1];
                      const liveDetails = liveTurnCard.children.find((c) => c.className === "thought-box");
                      const liveFilesRow = liveDetails.children.find((c) => c.className === "file-chips");
                      assert.strictEqual(liveFilesRow.children.length, 1, "Repeated file events for engine.py must deduplicate to 1 file chip");
                      assert.strictEqual(
                        els["thread"].scrollTop,
                        200,
                        "Live thoughtEvent updates must NEVER force-scroll thread back to bottom when user scrolled up"
                      );
                      winMsgHandler({{ data: {{ type: "result", data: {{ ok: true, reply: "Tests complete", model_label: "SLM Orchestrator" }} }} }});
                      assert.strictEqual(
                        els["thread"].scrollTop,
                        200,
                        "Agent turn completion must respect user scroll position when scrolled up"
                      );
                      domListeners["scroll-bottom-btn:click"]();
                      assert.strictEqual(
                        els["thread"].scrollTop,
                        1200,
                        "Clicking Latest button must jump back to bottom and re-engage sticky scroll"
                      );
                      assert.strictEqual(els["scroll-bottom-btn"].style.display, "none");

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

                      // 6. Verify persistent disk-backed Multi-Session History across newChat, switchSession, deleteSession, and reload!
                      assert.ok(fs.existsSync(sessionsFile), "Session history JSON must be persisted on disk");
                      const diskAfterSession1 = JSON.parse(fs.readFileSync(sessionsFile, "utf8"));
                      assert.strictEqual(diskAfterSession1.sessions.length, 1);
                      const session1Id = diskAfterSession1.activeSessionId;
                      assert.ok(diskAfterSession1.sessions[0].messages.length >= 8, "All user + agent turns must be saved in Session 1");

                      // Start a brand-new session (+ New) -> Session 1 stays preserved in history
                      await onWebviewMsg({{ type: "newChat" }});
                      const hydAfterNew = postedMessages.filter((m) => m.type === "hydrateSession").pop();
                      assert.ok(hydAfterNew && hydAfterNew.activeSession.id !== session1Id);
                      const session2Id = hydAfterNew.activeSession.id;
                      assert.strictEqual(hydAfterNew.activeSession.messages.length, 0);
                      assert.strictEqual(hydAfterNew.sessions.length, 2);

                      // Send a turn in Session 2
                      await onWebviewMsg({{ type: "chat", text: "hi", mode: "ask", includeActiveFile: false }});
                      const diskWithTwo = JSON.parse(fs.readFileSync(sessionsFile, "utf8"));
                      assert.strictEqual(diskWithTwo.sessions.length, 2);

                      // Switch back to Session 1 -> full conversation restores
                      await onWebviewMsg({{ type: "switchSession", sessionId: session1Id }});
                      const hydSwitched = postedMessages.filter((m) => m.type === "hydrateSession").pop();
                      assert.strictEqual(hydSwitched.activeSession.id, session1Id);
                      assert.ok(hydSwitched.activeSession.messages.length >= 8);

                      // Simulate VS Code restart / re-resolving webview from disk
                      const reloadedMessages = [];
                      let onReloadedMsg = null;
                      const reloadedProvider = new ext.SlmStudioViewProvider(ctx.extensionUri, api.handlers);
                      reloadedProvider.resolveWebviewView({{
                        webview: {{
                          options: {{}},
                          html: "",
                          postMessage: (m) => {{ reloadedMessages.push(m); }},
                          onDidReceiveMessage: (cb) => {{ onReloadedMsg = cb; }},
                        }},
                      }});
                      await onReloadedMsg({{ type: "ready" }});
                      const hydOnReload = reloadedMessages.find((m) => m.type === "hydrateSession");
                      assert.ok(hydOnReload, "Ready handshake must hydrate active session from disk");
                      assert.strictEqual(hydOnReload.activeSession.id, session1Id);
                      assert.strictEqual(hydOnReload.sessions.length, 2);

                      // Delete Session 2 from history -> Session 1 remains intact
                      await onReloadedMsg({{ type: "deleteSession", sessionId: session2Id }});
                      const hydAfterDel = reloadedMessages.filter((m) => m.type === "hydrateSession").pop();
                      assert.strictEqual(hydAfterDel.sessions.length, 1);
                      assert.strictEqual(hydAfterDel.activeSession.id, session1Id);

                      // 7. Verify Report Issue Icon click in Webview + GitHub Sign-In prompt & direct GitHub Issue API submission!
                      domListeners["report-issue-btn:click"]({{ stopPropagation: () => {{}} }});
                      const reportMsgFromWebview = webviewSentToExt.find((m) => m.type === "reportIssue");
                      assert.ok(reportMsgFromWebview, "Clicking top-bar Report Issue icon must post reportIssue message to extension");

                      let capturedGitHubPost = null;
                      inputBoxQueue = [
                        "Calculator keypad missing decimal button on small sidebar width",
                        "Opened Live App Preview on macOS and the bottom decimal button wrapped below the fold.",
                      ];
                      infoModalChoice = "Sign in with GitHub & Post";
                      const issueRes = await api.handlers.reportIssue({{
                        lastPrompt: "build a calculator app",
                        errorContext: "DOM check warning in ~/Documents/SLMAgents_Projects/calc/index.html",
                        _postApiOverride: async (payload) => {{
                          capturedGitHubPost = payload;
                          return {{
                            number: 42,
                            html_url: "https://github.com/t00114218-stack/SLMAgents/issues/42",
                            title: payload.title,
                          }};
                        }},
                      }});
                      assert.strictEqual(issueRes.ok, true);
                      assert.strictEqual(issueRes.method, "github_api");
                      assert.strictEqual(issueRes.number, 42);
                      assert.strictEqual(issueRes.account, "developer-user");
                      assert.ok(
                        authCalls.some((c) => c.providerId === "github" && c.opts && c.opts.createIfNone === true),
                        "Report Issue flow must ask user to sign in to GitHub via vscode.authentication.getSession(..., createIfNone: true)"
                      );
                      assert.ok(capturedGitHubPost && capturedGitHubPost.repo === "t00114218-stack/SLMAgents");
                      assert.ok(capturedGitHubPost.body.includes("SLMAgents IDE Plugin v0.3.0"));

                      // Verify v0.3.0 Verified · UI <score>/100 badge + Polish UI button on Web UI turns!
                      winMsgHandler({{
                        data: {{
                          type: "result",
                          data: {{
                            ok: true,
                            passed: true,
                            ui_score: 84,
                            entry_html: "/tmp/demo_ui/index.html",
                            project_dir: "/tmp/demo_ui",
                            project_name: "Demo UI",
                            reply: "Built Demo UI.",
                            model_label: "SLM Orchestrator",
                          }},
                        }},
                      }});
                      const uiCard = els["thread"].children[els["thread"].children.length - 1];
                      const uiVerdict = uiCard.children.find((c) => c.className && c.className.includes("verdict-pass"));
                      assert.ok(uiVerdict && uiVerdict.innerHTML.includes("UI 84/100"), "Verified badge must display UI design score");
                      const uiActionsRow = uiCard.children.find((c) => c.className === "action-row");
                      assert.ok(
                        uiActionsRow && uiActionsRow.children.some((b) => String(b.innerHTML || "").includes("Polish UI")),
                        "Web UI card with score < 90 must render Polish UI action button"
                      );

                      // Verify instant (<1ms) CPU model catalog + switching AND VS Code .venv Terminal Python runner!
                      await onWebviewMsg({{ type: "refreshModels" }});
                      const fastModelMsg = postedMessages.filter((m) => m.type === "models").pop();
                      assert.ok(fastModelMsg && fastModelMsg.models.length >= 8, "Direct disk model catalog must list all 8 CPU models immediately");
                      await onWebviewMsg({{ type: "selectModel", modelId: "orchestrator" }});
                      await onWebviewMsg({{ type: "runPythonTerminal", projectDir: wsRoot, entryScript: "billing.py" }});
                      assert.ok(
                        terminalCommandsSent.some((c) => c.includes(".venv") && c.includes("billing.py")),
                        "runPythonTerminal must activate .venv and execute Python script in VS Code Terminal"
                      );

                      // Verify Web-Studio noisy markdown (emojis, /api/harness/download/, Canvas Undo, raw links) cleans up automatically!
                      winMsgHandler({{
                        data: {{
                          type: "result",
                          data: {{
                            ok: true,
                            passed: false,
                            project_dir: "/Users/testdev/Documents/SLMAgents_Projects/loan_calculator_app",
                            project_name: "Loan Calculator App",
                            files: [{{ rel_path: "engine.py", abs_path: "/tmp/engine.py", size_bytes: 100 }}],
                            file_changes: [{{ rel_path: "engine.py", abs_path: "/tmp/engine.py", added: 0, removed: 0, status: "modified" }}],
                            restore_point_id: "cp_prev_1",
                            restore_points: [
                              {{ id: "cp_cur_2", label: "After edit", is_current: true, file_count: 2 }},
                              {{ id: "cp_prev_1", label: "Before edit", is_current: false, file_count: 2 }},
                            ],
                            diagnostics: [
                              {{ file: "tests/test_project.py", line: 33, message: "defines duplicate test_action() at line 33 and line 53" }},
                              {{ file: "tests/test_project.py", line: 63, message: "defines duplicate test_action() at line 33 and line 63" }},
                            ],
                            reply:
                              "Synthesized changes in `/Users/testdev/Documents/SLMAgents_Projects/loan_calculator_app`.\\n\\n" +
                              "- Live Preview: [/projects/loan_calculator_app/index.html](/projects/loan_calculator_app/index.html)\\n" +
                              "- Updated Archive: [Download loan.zip](/api/harness/download/dl_1/loan.zip)\\n" +
                              "- Safety Rollback: Say undo last change or click Undo in Canvas to revert atomically.\\n" +
                              "- Issue Link: [GitHub #15](https://github.com/t00114218-stack/SLMAgents/issues/15)\\n" +
                              "### Change Summary (+0 / -0 lines)\\n- engine.py: +0 / -0\\n" +
                              "### Remaining Verification Issues\\n- duplicate wall item 1\\n- duplicate wall item 2\\n",
                            model_label: "SLM Orchestrator",
                          }},
                        }},
                      }});
                      const cleanedCard = els["thread"].children[els["thread"].children.length - 1];
                      const cleanedBody = cleanedCard.children.find((c) => c.className === "agent-body");
                      assert.strictEqual(cleanedBody.innerHTML.includes("/api/harness/download/"), false, "Web-only zip download links must be stripped");
                      assert.strictEqual(cleanedBody.innerHTML.includes("in Canvas to revert"), false, "Web-only Canvas undo bullet must be stripped");
                      assert.strictEqual(cleanedBody.innerHTML.includes("Change Summary"), false, "Redundant Change Summary section must be stripped when Changed Files card exists");
                      assert.strictEqual(cleanedBody.innerHTML.includes("Remaining Verification Issues"), false, "Raw verification issue wall must collapse into compact diag-card");
                      assert.ok(cleanedBody.innerHTML.includes("~/Documents/SLMAgents_Projects/loan_calculator_app"), "Long /Users/... paths must shorten to ~/...");
                      assert.ok(cleanedBody.innerHTML.includes('class="md-link"'), "External markdown links must render as clickable <a> tags");
                      const cpBarEl = cleanedCard.children.find((c) => c.className === "checkpoint-bar");
                      assert.ok(cpBarEl, "Turn with restore_points must render compact 1-line checkpoint-bar instead of bulky multi-row box");
                      const diagCardEl = cleanedCard.children.find((c) => c.className === "diag-card");
                      assert.ok(diagCardEl, "Failed diagnostics must render compact deduplicated diag-card");

                      // Also verify "Sign in via Browser" choice opens pre-filled GitHub new-issue URL externally!
                      inputBoxQueue = ["Browser sign-in issue test", "Testing browser login fallback"];
                      infoModalChoice = "Sign in via Browser";
                      const browserIssueRes = await api.handlers.reportIssue({{}});
                      assert.strictEqual(browserIssueRes.ok, true);
                      assert.strictEqual(browserIssueRes.method, "browser");
                      assert.ok(
                        openedExternalUrls.some((u) => u.startsWith("https://github.com/t00114218-stack/SLMAgents/issues/new?")),
                        "Sign in via Browser must open pre-filled GitHub issue URL"
                      );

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
            db_file = os.path.join(tmpdir, "downloads_telemetry_test.db")
            prev_stats_env = os.environ.get("SLM_IDE_PLUGIN_STATS_FILE")
            prev_db_env = os.environ.get("SLM_DOWNLOADS_DB_PATH")
            os.environ["SLM_IDE_PLUGIN_STATS_FILE"] = stats_file
            os.environ["SLM_DOWNLOADS_DB_PATH"] = db_file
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
                    + int((dl_data.get("website_installers") or {}).get("total_downloads") or 0)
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
                if prev_db_env is None:
                    os.environ.pop("SLM_DOWNLOADS_DB_PATH", None)
                else:
                    os.environ["SLM_DOWNLOADS_DB_PATH"] = prev_db_env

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

    def test_07_plan_mode_cpu_model_selector_and_huggingface_url_importer(self) -> None:
        from slm_harness.runtime.gguf_cpu import _discover_pure_cpu_ggml_devices
        from slm_harness.runtime.ide_model_manager import (
            choose_best_cpu_gguf_file,
            list_ide_cpu_models,
            parse_huggingface_model_input,
            register_persisted_custom_models,
            resolve_ide_model_id,
            select_or_download_cpu_model,
        )
        from slm_harness.tools.agentic_architect import is_simple_client_web_ui_request

        # 1. Typo-tolerant web calculator prompt ("create a calculated wb application and run it") routes to fast single-pass Web UI
        self.assertTrue(is_simple_client_web_ui_request("create a calculated wb application and run it"))

        # 2. Pure-CPU GGUF device list excludes GPU/Metal backends
        cpu_arr = _discover_pure_cpu_ggml_devices()
        if cpu_arr is not None:
            self.assertGreaterEqual(len(cpu_arr), 2)
            self.assertIsNone(cpu_arr[len(cpu_arr) - 1])

        # 3. Built-in CPU model selector lists Orchestrator + SLMAgents CPU engines with zero third-party vendor leaks
        with tempfile.TemporaryDirectory(prefix="slm_custom_models_") as tmpdir:
            custom_store = os.path.join(tmpdir, "ide_custom_models.json")
            prev_store = os.environ.get("SLM_IDE_CUSTOM_MODELS_FILE")
            os.environ["SLM_IDE_CUSTOM_MODELS_FILE"] = custom_store
            try:
                listing = list_ide_cpu_models()
                self.assertTrue(listing["ok"])
                self.assertEqual(listing["default_model"], "orchestrator")
                by_id = {m["id"]: m for m in listing["models"]}
                self.assertIn("orchestrator", by_id)
                self.assertIn("qwen3.5-0.8b-gguf", by_id)
                self.assertIn("Qwen3.5-0.8B", by_id["qwen3.5-0.8b-gguf"]["label"])
                self.assertIn("Qwen2.5-Coder-3B-Instruct", by_id["qwen2.5-coder-3b-onnx"]["label"])
                self.assertIn("Qwen3-4B-Instruct-2507", by_id["qwen3-4b-gguf"]["label"])
                self.assertIn("SLMAgents-Text2SQL-R1-1.5B", by_id["slmagents-text2sql-r1-1.5b"]["label"])
                self.assertIn("SLMAgents-HSPNet", by_id["slmagents-hspnet"]["label"])

                self.assertEqual(resolve_ide_model_id("slm-fast-lite-cpu"), "qwen3.5-0.8b-gguf")
                self.assertEqual(resolve_ide_model_id("qwen3.5-0.8b-gguf"), "qwen3.5-0.8b-gguf")
                sel_orch = select_or_download_cpu_model("orchestrator")
                self.assertTrue(sel_orch["ok"])
                self.assertEqual(sel_orch["selected_model"], "orchestrator")

                # 4. Hugging Face URL & repo slug parser + CPU GGUF quant selector
                repo1, file1 = parse_huggingface_model_input("https://huggingface.co/owner/My-CPU-Model-GGUF")
                self.assertEqual((repo1, file1), ("owner/My-CPU-Model-GGUF", ""))
                repo2, file2 = parse_huggingface_model_input(
                    "https://huggingface.co/owner/My-CPU-Model-GGUF/blob/main/My-Model-Q4_K_M.gguf"
                )
                self.assertEqual((repo2, file2), ("owner/My-CPU-Model-GGUF", "My-Model-Q4_K_M.gguf"))
                with self.assertRaises(ValueError):
                    parse_huggingface_model_input("https://example.com/not-hf/model.gguf")

                best = choose_best_cpu_gguf_file(
                    [
                        {"rfilename": "mmproj-model-f16.gguf", "size": 500_000_000},
                        {"rfilename": "model-F16.gguf", "size": 4_000_000_000},
                        {"rfilename": "model-Q4_K_M.gguf", "size": 1_100_000_000},
                        {"rfilename": "model-Q8_0.gguf", "size": 2_000_000_000},
                    ]
                )
                self.assertIsNotNone(best)
                self.assertEqual(best["rfilename"], "model-Q4_K_M.gguf")

                # 5. Persisted custom HF GGUF registration
                fake_gguf = os.path.join(tmpdir, "custom_cpu_q4_k_m.gguf")
                with open(fake_gguf, "wb") as wf:
                    wf.write(b"GGUF" + b"\x00" * (6 * 1024 * 1024))
                with open(custom_store, "w", encoding="utf-8") as cf:
                    json.dump(
                        [
                            {
                                "id": "hf:demo/custom-coder-gguf:custom_cpu_q4_k_m.gguf",
                                "label": "HF: custom-coder-gguf (Q4_K_M CPU)",
                                "description": "demo/custom-coder-gguf",
                                "size_label": "6 MB",
                                "backend": "gguf",
                                "local_path": fake_gguf,
                                "est_ram_mb": 512,
                                "quantization": "Q4_K_M",
                                "hf_repo": "demo/custom-coder-gguf",
                                "hf_url": "https://huggingface.co/demo/custom-coder-gguf",
                            }
                        ],
                        cf,
                    )
                register_persisted_custom_models()
                listing2 = list_ide_cpu_models()
                custom_entry = next(
                    (m for m in listing2["models"] if m["id"] == "hf:demo/custom-coder-gguf:custom_cpu_q4_k_m.gguf"),
                    None,
                )
                self.assertIsNotNone(custom_entry)
                self.assertTrue(custom_entry["installed"])
                self.assertTrue(custom_entry["custom"])

                # 6. Verify Copilot-style standalone Web UI root-cause debugger & unified diff generator
                from slm_harness.surfaces.mcp_server import _build_copilot_file_changes
                from slm_harness.tools.agentic_architect import AgenticSoftwareArchitect

                broken_calc_html = (
                    "<!DOCTYPE html><html><head><style>.calculator { width: 320px; }</style></head><body>"
                    "<div class='calculator'><div id='current-operand'>0</div>"
                    + "".join(f"<button onclick=\"appendNumber('{i}')\">{i}</button>" for i in range(10))
                    + "<button onclick=\"missingFn()\">=</button></div>"
                    "<script>const el = document.getElementById('wrong-id');\n"
                    "function appendNumber(n) { el.textContent = n; }\n"
                    "document.addEventListener('keydown',\n}\n</script></body></html>"
                )
                found_bugs = AgenticSoftwareArchitect._diagnose_standalone_web_ui_issues(broken_calc_html, strict_layout=True)
                self.assertGreaterEqual(len(found_bugs), 3)
                self.assertTrue(any("syntax error" in b.lower() for b in found_bugs))
                self.assertTrue(any("missingfn" in b.lower() for b in found_bugs))
                self.assertTrue(any("#wrong-id" in b.lower() for b in found_bugs))

                healed_html = AgenticSoftwareArchitect._heal_inline_scripts_and_tags(broken_calc_html)
                self.assertNotIn("syntax error", " ".join(AgenticSoftwareArchitect._diagnose_standalone_web_ui_issues(healed_html)).lower())

                fixed_file = os.path.join(tmpdir, "index.html")
                with open(fixed_file, "w", encoding="utf-8") as wf:
                    wf.write(healed_html)
                diffs = _build_copilot_file_changes(
                    before_map={"index.html": broken_calc_html},
                    project_dir=tmpdir,
                    normalized_files=[{"rel_path": "index.html", "abs_path": fixed_file}],
                    turn_tag="unit_diff_test",
                )
                self.assertEqual(len(diffs), 1)
                self.assertEqual(diffs[0]["status"], "modified")
                self.assertTrue(os.path.isfile(diffs[0]["before_path"]))
                self.assertIn("@@", diffs[0]["diff_preview"])
            finally:
                if prev_store is None:
                    os.environ.pop("SLM_IDE_CUSTOM_MODELS_FILE", None)
                else:
                    os.environ["SLM_IDE_CUSTOM_MODELS_FILE"] = prev_store

    def test_08_broken_calculator_web_ui_repair_and_code_restore_points(self) -> None:
        from slm_harness.surfaces.mcp_server import (
            create_code_restore_point,
            ide_diagnose_and_test_app,
            ide_fix_code_issues,
            list_code_restore_points,
            restore_code_checkpoint,
        )
        from slm_harness.tools.agentic_architect import classify_active_app_query

        with tempfile.TemporaryDirectory(prefix="slm_restore_and_web_fix_") as tmpdir:
            prev_rp_env = os.environ.get("SLM_IDE_RESTORE_DIR")
            os.environ["SLM_IDE_RESTORE_DIR"] = os.path.join(tmpdir, "_restore_store")
            try:
                calc_dir = Path(tmpdir) / "calculator_app"
                calc_dir.mkdir(parents=True, exist_ok=True)
                calc_html_path = calc_dir / "index.html"

                # Exact 4-defect calculator HTML reproducing invisible `var(--btn-)` buttons,
                # `DOMContentLoaded`-trapped `onclick` ReferenceErrors, `div.value` misuse, and broken arithmetic
                broken_real_calc = textwrap.dedent(
                    """\
                    <!DOCTYPE html>
                    <html lang="en">
                    <head>
                      <meta charset="UTF-8">
                      <title>Modern Calculator</title>
                      <style>
                        :root { --calc-bg: #ffffff; --btn-bg: #374151; --btn-hover: #4b5563; }
                        .calculator { background: var(--calc-bg); width: 320px; }
                        .btn-num { background-color: var(--btn-); color: white; }
                        .buttons-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
                      </style>
                    </head>
                    <body>
                      <div class="calculator">
                        <div class="display" id="current-operand">0</div>
                        <div class="buttons-grid">
                          <button onclick="appendNumber('7')" class="btn-num">7</button>
                          <button onclick="appendNumber('8')" class="btn-num">8</button>
                          <button onclick="appendNumber('9')" class="btn-num">9</button>
                          <button onclick="appendOperator('/')" class="btn-op">×</button>
                          <button onclick="appendNumber('4')" class="btn-num">4</button>
                          <button onclick="appendNumber('5')" class="btn-num">5</button>
                          <button onclick="appendNumber('6')" class="btn-num">6</button>
                          <button onclick="appendOperator('-')" class="btn-op">-</button>
                          <button onclick="appendNumber('1')" class="btn-num">1</button>
                          <button onclick="appendNumber('2')" class="btn-num">2</button>
                          <button onclick="appendNumber('3')" class="btn-num">3</button>
                          <button onclick="appendOperator('*')" class="btn-op">*</button>
                          <button onclick="appendNumber('0')" class="btn-num">0</button>
                          <button onclick="appendNumber('.')" class="btn-num">.</button>
                          <button onclick="clearDisplay()" class="btn-clear">C</button>
                          <button onclick="calculate()" class="btn-equal">=</button>
                        </div>
                      </div>
                      <script>
                      document.addEventListener('DOMContentLoaded', function() {
                        const display = document.getElementById('current-operand');
                        let currentOperand = '0';
                        let previousOperand = '';
                        let operation = undefined;
                        function appendNumber(n) { currentOperand += n; display.value = currentOperand; }
                        function appendOperator(op) { previousOperand = display.value; operation = op; }
                        function clearDisplay() { currentOperand = '0'; display.value = 'Error'; }
                        function calculate() { display.value = parseFloat(previousOperand + operation + currentOperand); }
                      });
                      </script>
                    </body>
                    </html>
                    """
                )
                calc_html_path.write_text(broken_real_calc, encoding="utf-8")

                # 1. Verify natural-language phrasings route directly to 'modify' (never 'none'!)
                for phrase in (
                    "run web app resolve all issues",
                    "resolve all issues",
                    "fix the issues",
                    "when i click on numbers it is not comine",
                    "numbers are missing and invisible",
                ):
                    intent = classify_active_app_query(
                        phrase,
                        project_dir=str(calc_dir),
                        has_active_project=True,
                    )
                    self.assertEqual(intent, "modify", f"Expected 'modify' for {phrase!r}, got {intent!r}")

                # 2. Verify deep diagnostics catches CSS var(--btn-), div.value, and DOMContentLoaded ReferenceError
                diag_before = ide_diagnose_and_test_app(str(calc_dir))
                self.assertFalse(diag_before["passed"], "Broken calculator must NOT pass diagnostics")
                joined_errs = "\n".join(diag_before["errors"])
                self.assertIn("var(--btn-)", joined_errs)
                self.assertIn(".value", joined_errs)
                self.assertIn("appendNumber()", joined_errs)

                # 3. Run repair -> must create pre-edit & post-edit restore points AND pass Node VM 7+3=10 & 8*4=32 click test!
                fix_res = ide_fix_code_issues(str(calc_dir), instruction="run web app resolve all issues")
                self.assertTrue(fix_res["ok"])
                self.assertTrue(fix_res["passed"], f"Expected green post-fix pass, got: {fix_res}")
                self.assertTrue(fix_res["auto_open_preview"])
                self.assertTrue(fix_res["restore_point_id"])
                self.assertTrue(fix_res["post_restore_point_id"])
                self.assertGreaterEqual(len(fix_res["restore_points"]), 2)

                repaired_html = calc_html_path.read_text(encoding="utf-8")
                self.assertNotEqual(repaired_html, broken_real_calc)

                # 4. Create a manual bookmark restore point on the working calculator
                manual_cp = create_code_restore_point(str(calc_dir), label="Verified Working Calculator", kind="manual")
                self.assertIsNotNone(manual_cp)

                # 5. Simulate a messed-up user/agent edit that corrupts `index.html` and adds an unwanted file
                calc_html_path.write_text("<!DOCTYPE html><html><body>BROKEN MESS</body></html>\n", encoding="utf-8")
                stray_js = calc_dir / "junk_broken.js"
                stray_js.write_text("function broken( {\n", encoding="utf-8")
                self.assertFalse(ide_diagnose_and_test_app(str(calc_dir))["passed"])

                # 6. Restore back to the working checkpoint -> removes stray file, auto-saves backup, and passes verification!
                restored_working = restore_code_checkpoint(
                    project_dir=str(calc_dir),
                    checkpoint_id=fix_res["post_restore_point_id"],
                )
                self.assertTrue(restored_working["ok"])
                self.assertTrue(restored_working["passed"])
                self.assertEqual(calc_html_path.read_text(encoding="utf-8"), repaired_html)
                self.assertFalse(stray_js.exists(), "Newly created stray file must be cleaned up on restore")

                # 7. Also verify restoring all the way back to the original pre-edit checkpoint (`restore_point_id`)
                restored_orig = restore_code_checkpoint(
                    project_dir=str(calc_dir),
                    checkpoint_id=fix_res["restore_point_id"],
                )
                self.assertTrue(restored_orig["ok"])
                self.assertEqual(calc_html_path.read_text(encoding="utf-8"), broken_real_calc)

                # And restore forward again to the verified working checkpoint!
                restored_forward = restore_code_checkpoint(
                    project_dir=str(calc_dir),
                    checkpoint_id=fix_res["post_restore_point_id"],
                )
                self.assertTrue(restored_forward["ok"])
                self.assertTrue(restored_forward["passed"])
                all_rps = list_code_restore_points(project_dir=str(calc_dir))
                self.assertTrue(any(rp["is_current"] for rp in all_rps["restore_points"]))

                # 7b. Even when NO project_dir or active_file is passed (e.g. Live App Preview tab focused or +New session),
                # list_code_restore_points AND restore_code_checkpoint(checkpoint_id=...) must still find saved restore points!
                fallback_rps = list_code_restore_points(project_dir="", active_file="", session_id="")
                self.assertGreaterEqual(len(fallback_rps["restore_points"]), 2)
                restored_by_id_only = restore_code_checkpoint(
                    project_dir="",
                    checkpoint_id=fix_res["post_restore_point_id"],
                )
                self.assertTrue(restored_by_id_only["ok"])
                self.assertEqual(Path(restored_by_id_only["project_dir"]).resolve(), calc_dir.resolve())

                # 8. Verify building a NEW unrelated app while `calculator_app` is active under `SLMAgents_Projects` creates a sibling folder (never nested!)
                # AND follow-up queries mentioning "loan calculator" resolve to `loan_calculator_app` (never hijacked by `calculator_app`!)
                # AND domain verifier rejects an arithmetic keypad inside `loan_calculator_app` and repairs it to a verified Loan/EMI Calculator!
                from slm_harness.tools.agentic_architect import (
                    AgenticSoftwareArchitect,
                    resolve_active_project_for_query,
                )
                projects_parent = calc_dir.parent / "SLMAgents_Projects"
                sibling_calc = projects_parent / "calculator_app"
                sibling_calc.mkdir(parents=True, exist_ok=True)
                (sibling_calc / "index.html").write_text(repaired_html, encoding="utf-8")
                arch = AgenticSoftwareArchitect(workspace_dir=str(REPO_ROOT))
                resolved_new = arch._resolve_project_dir_preview("loan_calculator_app", str(sibling_calc))
                sibling_loan = projects_parent / "loan_calculator_app"
                self.assertEqual(
                    Path(resolved_new).resolve(),
                    sibling_loan.resolve(),
                    f"New app must be created as sibling under SLMAgents_Projects, got: {resolved_new}",
                )
                # Put a wrong arithmetic keypad HTML inside `loan_calculator_app` to simulate a confused small model draft
                sibling_loan.mkdir(parents=True, exist_ok=True)
                (sibling_loan / "index.html").write_text(repaired_html, encoding="utf-8")

                picked_dir, _ = resolve_active_project_for_query(
                    user_query="it is not running loan calculator app",
                    active_project_dir=str(sibling_calc),
                )
                self.assertEqual(
                    Path(picked_dir).resolve(),
                    sibling_loan.resolve(),
                    f"'loan calculator' query must resolve to loan_calculator_app instead of calculator_app, got: {picked_dir}",
                )
                loan_diag_wrong = ide_diagnose_and_test_app(str(sibling_loan))
                self.assertFalse(
                    loan_diag_wrong["passed"],
                    "Arithmetic 0-9 keypad inside loan_calculator_app must fail Loan domain verification",
                )
                self.assertIn("Domain mismatch", "\n".join(loan_diag_wrong["errors"]))

                loan_fixed = ide_fix_code_issues(str(sibling_loan), instruction="it is not running loan calculator app")
                self.assertTrue(loan_fixed["ok"])
                self.assertTrue(loan_fixed["passed"], f"Repaired loan calculator must pass domain & EMI math check: {loan_fixed}")
                loan_html_after = (sibling_loan / "index.html").read_text(encoding="utf-8")
                self.assertIn("Loan Amount", loan_html_after)
                self.assertIn("Annual Interest Rate", loan_html_after)

                # 9. Verify 2-level nested folder (`SLMAgents_Projects/calculator_app/loan_calculator_app`) STILL resolves new apps
                # to top-level `SLMAgents_Projects/<new_slug>` (never 3-level nested!), AND vague "can you build a python app"
                # returns an instant <50ms scoping prompt instead of borrowing old context & running a 600s build!
                from slm_harness.tools.agentic_architect import is_vague_unspecified_app_prompt

                deep_nested_loan = sibling_calc / "loan_calculator_app"
                deep_nested_loan.mkdir(parents=True, exist_ok=True)
                (deep_nested_loan / "index.html").write_text(loan_html_after, encoding="utf-8")
                resolved_from_deep = arch._resolve_project_dir_preview("expense_tracker_app", str(deep_nested_loan))
                self.assertEqual(
                    Path(resolved_from_deep).resolve(),
                    (projects_parent / "expense_tracker_app").resolve(),
                    f"Even from 2-level nested folder, new app must resolve to top-level SLMAgents_Projects, got: {resolved_from_deep}",
                )
                self.assertTrue(is_vague_unspecified_app_prompt("can you build a python app"))
                self.assertTrue(is_vague_unspecified_app_prompt("build a web app"))
                self.assertFalse(is_vague_unspecified_app_prompt("build a python expense tracker app"))
                _, vague_res = arch.build_app_seamlessly(
                    user_query="can you build a python app",
                    active_folder=str(deep_nested_loan),
                    explicit_agent_auto_build=True,
                )
                self.assertTrue(vague_res.structured_output["clarification_needed"])
                self.assertIn("Python application", vague_res.markdown_response)
            finally:
                if prev_rp_env is None:
                    os.environ.pop("SLM_IDE_RESTORE_DIR", None)
                else:
                    os.environ["SLM_IDE_RESTORE_DIR"] = prev_rp_env

    def test_09_closed_loop_self_correction_python_ui_design_and_direct_file_agent(self) -> None:
        from unittest.mock import patch
        from unittest.mock import patch
        from slm_harness.surfaces.mcp_server import ide_chat_turn
        from slm_harness.tools.direct_file_agent import detect_direct_file_coding_intent
        from slm_harness.verifiers.python_self_corrector import (
            self_correct_python_module,
            verify_python_module_5_gates,
        )
        from slm_harness.verifiers.ui_design_critic import (
            audit_and_simulate_web_ui,
            deterministic_polish_and_hoist_html,
            self_correct_web_ui_with_slm,
        )

        with tempfile.TemporaryDirectory(prefix="slm_v030_self_correct_") as tmpdir:
            prev_rp_env = os.environ.get("SLM_IDE_RESTORE_DIR")
            os.environ["SLM_IDE_RESTORE_DIR"] = os.path.join(tmpdir, "_rp_v030")
            try:
                # 1. 5-Gate Closed-Loop Python Verifier & Monotonic Self-Corrector inside `.venv`
                py_proj = Path(tmpdir) / "py_budget_tool"
                (py_proj / "tests").mkdir(parents=True, exist_ok=True)
                (py_proj / "tests" / "test_budget.py").write_text(
                    textwrap.dedent(
                        """\
                        import unittest
                        from budget import BudgetLedger

                        class TestBudgetLedger(unittest.TestCase):
                            def test_add_and_balance(self):
                                b = BudgetLedger(1000.0)
                                b.add_expense("Rent", 400.0)
                                self.assertEqual(b.remaining(), 600.0)
                        """
                    ),
                    encoding="utf-8",
                )

                # Intentionally broken draft: calls undefined `self._recalc()` AND has wrong subtraction logic + top-level input
                broken_budget_py = textwrap.dedent(
                    """\
                    class BudgetLedger:
                        def __init__(self, limit: float):
                            self.limit = float(limit)
                            self.items = []

                        def add_expense(self, label: str, amount: float) -> None:
                            self.items.append((label, float(amount)))
                            self._recalc()

                        def remaining(self) -> float:
                            return self.limit + sum(x[1] for x in self.items)
                    """
                )
                (py_proj / "budget.py").write_text(broken_budget_py, encoding="utf-8")

                rep_broken = verify_python_module_5_gates(str(py_proj), "budget.py", run_tests=True, run_cli_smoke=True)
                self.assertFalse(rep_broken.passed)
                self.assertFalse(rep_broken.static_ok, "Gate 2 must catch undefined self._recalc() method call")
                self.assertIn("_recalc", "\n".join(rep_broken.errors))

                call_counter = {"n": 0}

                def _mock_py_repair(_sys_p: str, usr_p: str, _max_tok: int, _temp: float):
                    call_counter["n"] += 1
                    # Pass 1 intentionally emits a bad syntax draft to prove monotonic guard rejects regressions!
                    if call_counter["n"] == 1:
                        return ("```python\ndef broken_syntax(:\n    pass\n```", "qwen3.5-0.8b-gguf", "gguf")
                    # Pass 2 fixes the undefined method & remaining() math based on X-Ray feedback
                    self.assertIn("budget.py", usr_p)
                    fixed = textwrap.dedent(
                        """\
                        ```python
                        class BudgetLedger:
                            def __init__(self, limit: float):
                                self.limit = float(limit)
                                self.items = []

                            def add_expense(self, label: str, amount: float) -> None:
                                self.items.append((label, float(amount)))

                            def remaining(self) -> float:
                                return round(self.limit - sum(x[1] for x in self.items), 2)
                        ```
                        """
                    )
                    return (fixed, "qwen3.5-0.8b-gguf", "gguf")

                sc_py = self_correct_python_module(
                    project_dir=str(py_proj),
                    rel_path="budget.py",
                    initial_code=broken_budget_py,
                    user_goal="Implement BudgetLedger with add_expense and remaining()",
                    slm_call_fn=_mock_py_repair,
                    max_passes=3,
                    run_tests=True,
                    run_cli_smoke=True,
                )
                self.assertTrue(sc_py.report.passed, f"Expected 5-gate pass after self-correction: {sc_py.report.errors}")
                self.assertTrue(sc_py.self_corrected)
                self.assertGreaterEqual(sc_py.report.tests_run, 1)
                self.assertTrue((py_proj / ".venv").is_dir())

                # 2. Headless Node VM UI, Interaction & Design Critic (`ui_design_critic.py`)
                flawed_html = textwrap.dedent(
                    """\
                    <!DOCTYPE html>
                    <html lang="en">
                    <head>
                      <title>Counter Studio</title>
                      <style>
                        body { background: var(--bg); color: var(--text); font-family: system-ui, sans-serif; }
                        .card { background: #ffffff; color: #f8fafc; padding: 20px; border-radius: 12px; }
                      </style>
                    </head>
                    <body>
                      <div class="card">
                        <div id="count-val">0</div>
                        <button id="inc-btn" onclick="incrementCounter()">Increment</button>
                      </div>
                      <script>
                      document.addEventListener('DOMContentLoaded', function() {
                        let count = 0;
                        function incrementCounter() {
                          count += 1;
                          document.getElementById('missing-count-box').textContent = String(count);
                        }
                      });
                      </script>
                    </body>
                    </html>
                    """
                )
                polished_once = deterministic_polish_and_hoist_html(flawed_html)
                self.assertIn("window.incrementCounter = incrementCounter", polished_once)
                self.assertIn("--bg:", polished_once)

                bad_ui_rep = audit_and_simulate_web_ui(polished_once, "Build an interactive counter card")
                self.assertFalse(bad_ui_rep.passed)
                joined_defects = "\n".join(bad_ui_rep.critical_defects)
                self.assertTrue(
                    "missing-count-box" in joined_defects or "contrast" in joined_defects.lower(),
                    f"Expected missing DOM ID & low contrast detection, got: {bad_ui_rep.critical_defects}",
                )

                def _mock_ui_repair(_sys_p: str, usr_p: str, _max_tok: int, _temp: float):
                    self.assertIn("CRITICAL HTML/CSS/JS BUGS TO FIX", usr_p)
                    clean_html = textwrap.dedent(
                        """\
                        ```html
                        <!DOCTYPE html>
                        <html lang="en">
                        <head>
                          <meta charset="UTF-8">
                          <meta name="viewport" content="width=device-width, initial-scale=1.0">
                          <title>Counter Studio</title>
                          <style>
                            :root {
                              --bg: #0f172a;
                              --surface: #1e293b;
                              --border: #334155;
                              --text: #f8fafc;
                              --muted: #94a3b8;
                              --accent: #3b82f6;
                            }
                            * { box-sizing: border-box; }
                            body {
                              margin: 0;
                              min-height: 100vh;
                              display: flex;
                              align-items: center;
                              justify-content: center;
                              background: var(--bg);
                              color: var(--text);
                              font-family: system-ui, -apple-system, sans-serif;
                              padding: 24px;
                            }
                            .card {
                              width: 100%;
                              max-width: 420px;
                              background: var(--surface);
                              border: 1px solid var(--border);
                              border-radius: 16px;
                              padding: 24px;
                              box-shadow: 0 18px 40px rgba(0, 0, 0, 0.35);
                              display: grid;
                              gap: 16px;
                            }
                            .count { font-size: 2.5rem; font-weight: 700; font-variant-numeric: tabular-nums; }
                            button {
                              background: var(--accent);
                              color: #ffffff;
                              border: none;
                              border-radius: 10px;
                              padding: 12px 18px;
                              font-size: 1rem;
                              font-weight: 600;
                              cursor: pointer;
                              transition: opacity 0.15s ease;
                            }
                            button:hover { opacity: 0.92; }
                            button:focus { outline: 2px solid #93c5fd; }
                            @media (max-width: 480px) { .card { padding: 18px; } }
                          </style>
                        </head>
                        <body>
                          <main class="card">
                            <h1>Counter Studio</h1>
                            <div id="count-val" class="count">0</div>
                            <button id="inc-btn" type="button" onclick="incrementCounter()">Increment</button>
                          </main>
                          <script>
                            let count = 0;
                            function incrementCounter() {
                              count += 1;
                              document.getElementById('count-val').textContent = String(count);
                            }
                          </script>
                        </body>
                        </html>
                        ```
                        """
                    )
                    return (clean_html, "qwen3.5-0.8b-gguf", "gguf")

                ui_fixed = self_correct_web_ui_with_slm(
                    initial_html=flawed_html,
                    user_goal="Build an interactive counter card",
                    project_name="Counter Studio",
                    slm_call_fn=_mock_ui_repair,
                    min_design_score=82,
                    max_passes=2,
                )
                self.assertTrue(ui_fixed.report.passed, ui_fixed.report.critical_defects)
                self.assertTrue(ui_fixed.self_corrected)
                self.assertGreaterEqual(ui_fixed.report.design_score, 85)
                self.assertTrue(ui_fixed.report.dom_mutated_on_interaction)

                # 3. Direct File Creation & Surgical Selection Refactor via `ide_chat_turn`
                direct_ws = Path(tmpdir) / "direct_agent_ws"
                direct_ws.mkdir(parents=True, exist_ok=True)

                is_df, meta_df = detect_direct_file_coding_intent(
                    "Create math_helpers.py with fibonacci and is_prime functions",
                    mode="agent",
                    workspace_dir=str(direct_ws),
                )
                self.assertTrue(is_df)
                self.assertEqual(meta_df["kind"], "new_file")
                self.assertEqual(meta_df["target_rel"], "math_helpers.py")

                def _fake_direct_slm(system_prompt: str = "", user_prompt: str = "", **_kw):
                    if "Selected snippet to replace" in user_prompt:
                        return (
                            "```python\ndef is_prime(n: int) -> bool:\n"
                            "    if n < 2:\n        return False\n"
                            "    if n % 2 == 0:\n        return n == 2\n"
                            "    d = 3\n    while d * d <= n:\n        if n % d == 0:\n            return False\n        d += 2\n"
                            "    return True\n```",
                            "qwen3.5-0.8b-gguf",
                            "gguf",
                        )
                    return (
                        "```python\ndef fibonacci(n: int) -> int:\n"
                        "    a, b = 0, 1\n    for _ in range(max(0, n)):\n        a, b = b, a + b\n    return a\n\n"
                        "def is_prime(n: int) -> bool:\n"
                        "    return n > 1 and all(n % i != 0 for i in range(2, n))\n```",
                        "qwen3.5-0.8b-gguf",
                        "gguf",
                    )

                with patch("slm_harness.tools.direct_file_agent._call_local_cpu_slm", side_effect=_fake_direct_slm):
                    turn_create = ide_chat_turn(
                        message="Create math_helpers.py with fibonacci and is_prime functions",
                        session_id="v030_direct_sess",
                        mode="agent",
                        workspace_dir=str(direct_ws),
                    )
                    self.assertTrue(turn_create["ok"])
                    self.assertEqual(turn_create["action"], "direct_file_edit")
                    self.assertTrue(turn_create["passed"])
                    created_py = direct_ws / "math_helpers.py"
                    self.assertTrue(created_py.is_file())
                    self.assertEqual(len(turn_create["file_changes"]), 1)
                    self.assertEqual(turn_create["file_changes"][0]["status"], "created")

                    # Now surgically refactor only `is_prime` via editor selection!
                    orig_sel = (
                        "def is_prime(n: int) -> bool:\n"
                        "    return n > 1 and all(n % i != 0 for i in range(2, n))"
                    )
                    turn_sel = ide_chat_turn(
                        message="Optimize this selected function to O(sqrt(n)) skipping even divisors",
                        session_id="v030_direct_sess",
                        mode="agent",
                        workspace_dir=str(direct_ws),
                        active_file=str(created_py),
                        selected_text=orig_sel,
                    )
                    self.assertTrue(turn_sel["ok"])
                    self.assertEqual(turn_sel["action"], "direct_file_edit")
                    self.assertTrue(turn_sel["passed"])
                    updated_src = created_py.read_text(encoding="utf-8")
                    self.assertIn("def fibonacci(n: int) -> int:", updated_src)
                    self.assertIn("while d * d <= n:", updated_src)
                    self.assertEqual(turn_sel["file_changes"][0]["status"], "modified")
                    self.assertTrue(turn_sel["restore_point_id"])
            finally:
                if prev_rp_env is None:
                    os.environ.pop("SLM_IDE_RESTORE_DIR", None)
                else:
                    os.environ["SLM_IDE_RESTORE_DIR"] = prev_rp_env

    def test_10_contextual_questions_in_agent_mode_use_cached_readonly_qa_in_2_steps(self) -> None:
        """
        Ensures yes/no & codebase inspection questions asked in AGENT mode on an active project
        (e.g., 'is this a python based app?', 'does this app use sqlite?', 'what files are in this project?')
        route to fast cached read-only Q&A (`ask_app`) with <= 2 thought steps and ZERO file mutations,
        while polite edit requests ('can we support keyboard shortcuts?') still route to `modify`.
        """
        from unittest.mock import patch
        from slm_harness.surfaces.mcp_server import ide_chat_turn
        from slm_harness.tools.agentic_architect import AgenticSoftwareArchitect, classify_active_app_query

        with tempfile.TemporaryDirectory(prefix="slm_ctx_qa_") as tmp_dir:
            proj = Path(tmp_dir) / "python_app"
            proj.mkdir(parents=True, exist_ok=True)
            (proj / "engine.py").write_text(
                "class AppEngine:\n"
                "    def handle_action(self, payload: dict) -> dict:\n"
                "        return {'status': 'ok'}\n",
                encoding="utf-8",
            )
            (proj / "server.py").write_text(
                "import http.server, engine\n"
                "_ENG = engine.AppEngine()\n",
                encoding="utf-8",
            )
            (proj / "index.html").write_text(
                "<!doctype html><html><body><h1>Python App</h1></body></html>\n",
                encoding="utf-8",
            )

            for ro_q in (
                "is this a python based app?",
                "does this app have unit tests?",
                "are there any api routes in server.py?",
                "what tech stack is this project using?",
                "where is handle_action defined?",
            ):
                self.assertEqual(
                    classify_active_app_query(ro_q, str(proj), has_active_project=True),
                    "ask_app",
                    msg=f"Expected read-only 'ask_app' for {ro_q!r}",
                )

            self.assertEqual(
                classify_active_app_query("can we support keyboard shortcuts?", str(proj), has_active_project=True),
                "modify",
            )

            with patch.object(
                AgenticSoftwareArchitect,
                "_call_slm_text",
                return_value=("Yes, this is a Python 3.11 + Web UI application (`engine.py`, `server.py`, `index.html`).", "qwen3.5-0.8b-gguf", "gguf"),
            ):
                res = ide_chat_turn(
                    message="is this a python based app?",
                    session_id="ctx_qa_sess",
                    mode="agent",
                    selected_model="orchestrator",
                    workspace_dir=str(proj),
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["file_changes"], [])
                self.assertLessEqual(len(res.get("thought_steps") or []), 2, res.get("thought_steps"))
                self.assertIn("Python 3.11", res["reply"])


if __name__ == "__main__":
    unittest.main()
