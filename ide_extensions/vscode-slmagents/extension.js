"use strict";

/**
 * SLMAgents — Pure-CPU Coding, App Builder & Test Verifier Extension
 * Compatible with Visual Studio Code (Marketplace) and Antigravity IDE (Open VSX).
 *
 * Zero external npm runtime dependencies: communicates with local SLMAgents
 * either via HTTP (`/api/ide/*`) or via embedded stdio JSON-RPC (`mcp-serve`).
 */

const vscode = require("vscode");
const http = require("http");
const https = require("https");
const cp = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const HTTP_TO_MCP_TOOL = {
  "/api/ide/build-app": "slm_build_app",
  "/api/ide/diagnose-and-test": "slm_diagnose_and_test_app",
  "/api/ide/generate-tests": "slm_generate_unit_tests",
  "/api/ide/fix-code": "slm_fix_code_issues",
  "/api/ide/verify-sql": "slm_verify_sql",
  "/api/ide/ask-specialist": "slm_ask_specialist",
};

function getWorkspaceRoot() {
  const folders = vscode.workspace.workspaceFolders;
  if (folders && folders.length > 0) {
    return folders[0].uri.fsPath;
  }
  const activeEditor = vscode.window.activeTextEditor;
  if (activeEditor && activeEditor.document && activeEditor.document.uri.scheme === "file") {
    return path.dirname(activeEditor.document.uri.fsPath);
  }
  return process.cwd();
}

function resolveSlmRepoPath() {
  const cfg = vscode.workspace.getConfiguration("slmagents");
  const configured = (cfg.get("slmRepoPath") || "").trim();
  const candidates = [
    configured,
    getWorkspaceRoot(),
    path.resolve(__dirname, "..", ".."),
    path.join(os.homedir(), ".slm_harness", "central_sync"),
    path.join(os.homedir(), ".slm_harness", "agents", "slm_harness", "src"),
  ].filter(Boolean);

  for (const cand of candidates) {
    if (fs.existsSync(path.join(cand, "slm_harness", "surfaces", "mcp_server.py"))) {
      return cand;
    }
  }
  return configured || getWorkspaceRoot();
}

function resolvePythonExecutable(repoPath) {
  const cfg = vscode.workspace.getConfiguration("slmagents");
  const configured = (cfg.get("pythonPath") || "").trim();
  if (configured && fs.existsSync(configured)) {
    return configured;
  }
  const venvCandidates = [
    path.join(repoPath, ".venv", "bin", "python"),
    path.join(repoPath, ".venv", "Scripts", "python.exe"),
    path.join(os.homedir(), ".slm_harness", "agents", "slm_harness", "venv", "bin", "python"),
  ];
  for (const cand of venvCandidates) {
    if (fs.existsSync(cand)) {
      return cand;
    }
  }
  return process.platform === "win32" ? "python" : "python3";
}

class SlmHarnessClient {
  constructor(outputChannel) {
    this.output = outputChannel;
    this.mcpProc = null;
    this.mcpInitialized = false;
    this.nextRpcId = 1;
    this.pending = new Map();
    this.stdoutBuffer = "";
    this.lastTransport = "idle";
  }

  getServerUrl() {
    const cfg = vscode.workspace.getConfiguration("slmagents");
    return (cfg.get("serverUrl") || "http://127.0.0.1:7860").replace(/\/+$/, "");
  }

  httpPostJson(endpoint, payload, timeoutMs = 4500) {
    return new Promise((resolve, reject) => {
      let parsedUrl;
      try {
        parsedUrl = new URL(this.getServerUrl() + endpoint);
      } catch (err) {
        return reject(err);
      }
      const lib = parsedUrl.protocol === "https:" ? https : http;
      const bodyStr = JSON.stringify(payload || {});
      const req = lib.request(
        {
          hostname: parsedUrl.hostname,
          port: parsedUrl.port || (parsedUrl.protocol === "https:" ? 443 : 80),
          path: parsedUrl.pathname + parsedUrl.search,
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "Content-Length": Buffer.byteLength(bodyStr),
          },
          timeout: timeoutMs,
        },
        (res) => {
          let chunks = "";
          res.setEncoding("utf8");
          res.on("data", (chunk) => {
            chunks += chunk;
          });
          res.on("end", () => {
            if (res.statusCode && res.statusCode >= 200 && res.statusCode < 300) {
              try {
                resolve(JSON.parse(chunks));
              } catch (e) {
                reject(new Error(`Invalid JSON from SLMAgents HTTP server: ${e.message}`));
              }
            } else {
              reject(new Error(`HTTP ${res.statusCode}: ${chunks.slice(0, 200)}`));
            }
          });
        }
      );
      req.on("timeout", () => {
        req.destroy(new Error("HTTP request timed out"));
      });
      req.on("error", (err) => reject(err));
      req.write(bodyStr);
      req.end();
    });
  }

  ensureMcpProcess() {
    if (this.mcpProc && !this.mcpProc.killed) {
      return this.mcpProc;
    }
    const repoPath = resolveSlmRepoPath();
    const pyExe = resolvePythonExecutable(repoPath);
    const env = Object.assign({}, process.env, {
      PYTHONPATH: repoPath + (process.env.PYTHONPATH ? path.delimiter + process.env.PYTHONPATH : ""),
      PYTHONUNBUFFERED: "1",
    });

    this.output.appendLine(`[SLMAgents] Starting Pure-CPU stdio MCP server: ${pyExe} -m slm_harness.surfaces.cli_tui mcp-serve (cwd=${repoPath})`);
    this.mcpProc = cp.spawn(pyExe, ["-m", "slm_harness.surfaces.cli_tui", "mcp-serve"], {
      cwd: fs.existsSync(repoPath) ? repoPath : process.cwd(),
      env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    this.mcpInitialized = false;
    this.stdoutBuffer = "";

    this.mcpProc.stdout.setEncoding("utf8");
    this.mcpProc.stdout.on("data", (chunk) => {
      this.stdoutBuffer += chunk;
      let nlIdx;
      while ((nlIdx = this.stdoutBuffer.indexOf("\n")) !== -1) {
        const line = this.stdoutBuffer.slice(0, nlIdx).trim();
        this.stdoutBuffer = this.stdoutBuffer.slice(nlIdx + 1);
        if (!line || !line.startsWith("{")) {
          continue;
        }
        try {
          const msg = JSON.parse(line);
          if (msg.id !== undefined && this.pending.has(msg.id)) {
            const { resolve, reject, timer } = this.pending.get(msg.id);
            clearTimeout(timer);
            this.pending.delete(msg.id);
            if (msg.error) {
              reject(new Error(msg.error.message || JSON.stringify(msg.error)));
            } else {
              resolve(msg.result);
            }
          }
        } catch (err) {
          this.output.appendLine(`[SLMAgents MCP parse note] ${err.message}`);
        }
      }
    });

    this.mcpProc.stderr.setEncoding("utf8");
    this.mcpProc.stderr.on("data", (chunk) => {
      this.output.append(chunk);
    });

    this.mcpProc.on("exit", (code) => {
      this.output.appendLine(`[SLMAgents] MCP server exited (code=${code})`);
      this.mcpProc = null;
      this.mcpInitialized = false;
      for (const [, entry] of this.pending.entries()) {
        clearTimeout(entry.timer);
        entry.reject(new Error(`SLMAgents MCP server exited (code=${code})`));
      }
      this.pending.clear();
    });

    return this.mcpProc;
  }

  sendMcpRpc(method, params, timeoutMs = 120000) {
    const proc = this.ensureMcpProcess();
    const id = this.nextRpcId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`SLMAgents MCP RPC '${method}' timed out after ${timeoutMs}ms`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      const packet = JSON.stringify({ jsonrpc: "2.0", id, method, params: params || {} }) + "\n";
      proc.stdin.write(packet, "utf8");
    });
  }

  async callMcpTool(toolName, args) {
    if (!this.mcpInitialized) {
      await this.sendMcpRpc(
        "initialize",
        {
          protocolVersion: "2024-11-05",
          capabilities: {},
          clientInfo: { name: "slmagents-coding-studio", version: "0.2.0" },
        },
        25000
      );
      this.mcpInitialized = true;
    }
    const res = await this.sendMcpRpc("tools/call", { name: toolName, arguments: args || {} }, 180000);
    if (res && res.structuredContent && typeof res.structuredContent === "object") {
      return res.structuredContent;
    }
    if (res && Array.isArray(res.content) && res.content.length >= 2) {
      try {
        return JSON.parse(res.content[1].text);
      } catch (_) {
        return { ok: !res.isError, summary: res.content[0].text };
      }
    }
    return { ok: true, summary: JSON.stringify(res || {}) };
  }

  async invoke(endpoint, payload, httpTimeoutMs = 4500) {
    try {
      const httpRes = await this.httpPostJson(endpoint, payload, httpTimeoutMs);
      this.lastTransport = "http";
      return httpRes;
    } catch (_) {
      const mcpTool = HTTP_TO_MCP_TOOL[endpoint];
      if (!mcpTool) {
        throw new Error(`Unsupported IDE endpoint: ${endpoint}`);
      }
      this.lastTransport = "stdio-mcp";
      return await this.callMcpTool(mcpTool, payload);
    }
  }

  dispose() {
    if (this.mcpProc && !this.mcpProc.killed) {
      this.mcpProc.kill();
      this.mcpProc = null;
    }
  }
}

function applyDiagnosticsToProblemsPanel(collection, baseDir, diagnosticsList) {
  collection.clear();
  if (!Array.isArray(diagnosticsList) || diagnosticsList.length === 0) {
    return;
  }
  const byFile = new Map();
  for (const item of diagnosticsList) {
    const relFile = (item.file || "").trim();
    const absPath = relFile
      ? path.isAbsolute(relFile)
        ? relFile
        : path.join(baseDir, relFile)
      : path.join(baseDir, "README.md");
    const lineIdx = Math.max(0, Number(item.line || 1) - 1);
    const colIdx = Math.max(0, Number(item.column || 1) - 1);
    const range = new vscode.Range(lineIdx, colIdx, lineIdx, colIdx + 80);
    const diag = new vscode.Diagnostic(
      range,
      String(item.message || "SLMAgents verification issue"),
      vscode.DiagnosticSeverity.Error
    );
    diag.source = "SLMAgents Verifier";
    if (!byFile.has(absPath)) {
      byFile.set(absPath, []);
    }
    byFile.get(absPath).push(diag);
  }
  for (const [filePath, diags] of byFile.entries()) {
    collection.set(vscode.Uri.file(filePath), diags);
  }
}

class SlmCodeLensProvider {
  provideCodeLenses(document) {
    const cfg = vscode.workspace.getConfiguration("slmagents");
    if (!cfg.get("enableCodeLens", true)) {
      return [];
    }
    const lenses = [];
    const text = document.getText() || "";
    const lines = text.split(/\r?\n/);
    const pyOrJsSymbol = /^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function)\s+([A-Za-z_$][A-Za-z0-9_$]*)/;

    for (let i = 0; i < lines.length && lenses.length < 36; i++) {
      const match = pyOrJsSymbol.exec(lines[i]);
      if (!match) {
        continue;
      }
      const symName = match[1];
      if (symName.startsWith("_")) {
        continue;
      }
      const range = new vscode.Range(i, 0, i, lines[i].length);
      lenses.push(
        new vscode.CodeLens(range, {
          title: "$(beaker) SLMAgents: Generate & Run Tests",
          command: "slmagents.generateTests",
          arguments: [document.uri],
        })
      );
      lenses.push(
        new vscode.CodeLens(range, {
          title: "$(check) Diagnose & Fix",
          command: "slmagents.fixIssues",
          arguments: [document.uri],
        })
      );
    }
    return lenses;
  }
}

class SlmStudioViewProvider {
  constructor(extensionUri, handlers) {
    this.extensionUri = extensionUri;
    this.handlers = handlers;
    this.view = null;
  }

  resolveWebviewView(webviewView) {
    this.view = webviewView;
    webviewView.webview.options = {
      enableScripts: true,
    };
    webviewView.webview.html = this.getHtml();
    webviewView.webview.onDidReceiveMessage(async (msg) => {
      if (!msg || !msg.type) {
        return;
      }
      try {
        this.postMessage({ type: "busy", label: `Running ${msg.type}...` });
        let result = null;
        if (msg.type === "buildApp") {
          result = await this.handlers.buildApp(msg.prompt, Boolean(msg.writeToWorkspace));
        } else if (msg.type === "testWorkspace") {
          result = await this.handlers.testWorkspace();
        } else if (msg.type === "generateTests") {
          result = await this.handlers.generateTests();
        } else if (msg.type === "fixIssues") {
          result = await this.handlers.fixIssues(msg.instruction || "");
        } else if (msg.type === "verifySql") {
          result = await this.handlers.verifySql(msg.query || "", msg.schema || "");
        } else if (msg.type === "askSpecialist") {
          result = await this.handlers.askSpecialist(msg.query || "", msg.agent || "auto");
        }
        if (result) {
          this.postResult(result);
        }
      } catch (err) {
        this.postMessage({ type: "error", message: err.message || String(err) });
      }
    });
  }

  postMessage(payload) {
    if (this.view && this.view.webview) {
      this.view.webview.postMessage(payload);
    }
  }

  postResult(result) {
    this.postMessage({ type: "result", data: result });
  }

  getHtml() {
    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SLMAgents Coding &amp; Test Studio</title>
<style>
  body {
    font-family: var(--vscode-font-family, -apple-system, BlinkMacSystemFont, sans-serif);
    font-size: 12.5px;
    color: var(--vscode-foreground);
    background: var(--vscode-sideBar-background);
    padding: 10px 12px 18px;
    margin: 0;
    line-height: 1.45;
  }
  .pill {
    display: inline-block;
    font-size: 10.5px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.16);
    color: #10b981;
    border: 1px solid rgba(16, 185, 129, 0.35);
    margin-bottom: 8px;
  }
  h3 {
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin: 12px 0 6px;
    opacity: 0.9;
  }
  .card {
    border: 1px solid var(--vscode-panel-border, rgba(128,128,128,0.28));
    border-radius: 7px;
    padding: 9px 10px;
    margin-bottom: 10px;
    background: var(--vscode-editor-background);
  }
  textarea, input, select {
    width: 100%;
    box-sizing: border-box;
    background: var(--vscode-input-background);
    color: var(--vscode-input-foreground);
    border: 1px solid var(--vscode-input-border, rgba(128,128,128,0.35));
    border-radius: 5px;
    padding: 6px 7px;
    font-size: 12px;
    font-family: inherit;
    margin-bottom: 6px;
  }
  button {
    width: 100%;
    background: var(--vscode-button-background);
    color: var(--vscode-button-foreground);
    border: none;
    border-radius: 5px;
    padding: 6px 9px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    margin-bottom: 5px;
  }
  button.secondary {
    background: var(--vscode-button-secondaryBackground, rgba(128,128,128,0.22));
    color: var(--vscode-button-secondaryForeground, var(--vscode-foreground));
  }
  button:hover { opacity: 0.92; }
  .chk {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11.5px;
    margin-bottom: 7px;
  }
  .chk input { width: auto; margin: 0; }
  pre {
    white-space: pre-wrap;
    word-break: break-word;
    background: var(--vscode-textCodeBlock-background, rgba(0,0,0,0.2));
    padding: 8px;
    border-radius: 6px;
    font-size: 11.2px;
    max-height: 280px;
    overflow-y: auto;
    margin: 6px 0 0;
  }
  .status-pass { color: #10b981; font-weight: 700; }
  .status-fail { color: #f87171; font-weight: 700; }
</style>
</head>
<body>
  <div class="pill">● Pure-CPU Local Harness · 0 GPU · $0 API</div>

  <div class="card">
    <h3>1. Build &amp; Verify Application</h3>
    <textarea id="build-prompt" rows="3" placeholder="e.g. Build an interactive loan amortization calculator Web UI with unit tests"></textarea>
    <label class="chk">
      <input type="checkbox" id="write-ws" />
      <span>Write into open workspace (unchecked = ephemeral session sandbox)</span>
    </label>
    <button onclick="sendBuild()">Build &amp; Test Application</button>
  </div>

  <div class="card">
    <h3>2. Test &amp; Auto-Fix Workspace</h3>
    <button onclick="post({ type: 'testWorkspace' })">Run Diagnostics &amp; Unit Tests</button>
    <button class="secondary" onclick="post({ type: 'generateTests' })">Generate &amp; Run Unit Tests (Active File)</button>
    <input id="fix-instr" type="text" placeholder="Optional repair instruction..." />
    <button class="secondary" onclick="sendFix()">Diagnose &amp; Auto-Fix Issues</button>
  </div>

  <div class="card">
    <h3>3. SQL Verifier &amp; Specialists</h3>
    <input id="sql-q" type="text" placeholder="Natural-language request or SELECT query..." />
    <input id="sql-schema" type="text" placeholder="Optional .db path or CREATE TABLE DDL..." />
    <button class="secondary" onclick="sendSql()">Verify SQL (SLMAgents-Text2SQL-R1-1.5B)</button>
    <select id="spec-agent">
      <option value="auto">Auto Cascade Router (&lt;35ms)</option>
      <option value="slm_rag">SLMAgents-HSPNet Pointer RAG</option>
      <option value="slm_code_interpreter">SLM Code Interpreter (AST Verified)</option>
      <option value="slm_math">SLM Math Verifier (SymPy)</option>
      <option value="slm_security">SLM Security Audit</option>
    </select>
    <input id="spec-q" type="text" placeholder="Ask coding, HSPNet RAG, or architecture question..." />
    <button class="secondary" onclick="sendSpec()">Ask Local Specialist</button>
  </div>

  <div class="card">
    <h3>Verification &amp; Execution Output</h3>
    <div id="out-badge">Ready.</div>
    <pre id="out-log">Select an action above or click a CodeLens above any Python/JS function.</pre>
  </div>

  <script>
    const vscode = acquireVsCodeApi();
    function post(msg) { vscode.postMessage(msg); }
    function sendBuild() {
      const prompt = document.getElementById('build-prompt').value.trim();
      if (!prompt) return;
      post({ type: 'buildApp', prompt, writeToWorkspace: document.getElementById('write-ws').checked });
    }
    function sendFix() {
      post({ type: 'fixIssues', instruction: document.getElementById('fix-instr').value.trim() });
    }
    function sendSql() {
      const query = document.getElementById('sql-q').value.trim();
      if (!query) return;
      post({ type: 'verifySql', query, schema: document.getElementById('sql-schema').value.trim() });
    }
    function sendSpec() {
      const query = document.getElementById('spec-q').value.trim();
      if (!query) return;
      post({ type: 'askSpecialist', query, agent: document.getElementById('spec-agent').value });
    }
    window.addEventListener('message', (event) => {
      const msg = event.data || {};
      const badge = document.getElementById('out-badge');
      const log = document.getElementById('out-log');
      if (msg.type === 'busy') {
        badge.className = '';
        badge.textContent = '⏳ ' + (msg.label || 'Working...');
      } else if (msg.type === 'error') {
        badge.className = 'status-fail';
        badge.textContent = '✖ Error';
        log.textContent = msg.message || 'Operation failed';
      } else if (msg.type === 'result') {
        const d = msg.data || {};
        const ok = d.passed !== undefined ? Boolean(d.passed) : Boolean(d.ok !== false);
        badge.className = ok ? 'status-pass' : 'status-fail';
        badge.textContent = ok ? '✔ VERIFIED / PASSED' : '⚠ ISSUES DETECTED (See Problems Panel)';
        log.textContent = d.summary || d.response || JSON.stringify(d, null, 2);
      }
    });
  </script>
</body>
</html>`;
  }
}

let activeClient = null;

function activate(context) {
  const output = vscode.window.createOutputChannel("SLMAgents");
  const diagnostics = vscode.languages.createDiagnosticCollection("slmagents");
  const client = new SlmHarnessClient(output);
  activeClient = client;

  const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  statusBar.text = "$(pulse) SLMAgents CPU";
  statusBar.tooltip = "SLMAgents Pure-CPU Coding & Application Test Verifier — Click to run workspace diagnostics";
  statusBar.command = "slmagents.testWorkspace";
  statusBar.show();

  let studioProvider = null;

  const handlers = {
    async buildApp(promptArg, writeToWorkspace = false) {
      const prompt =
        promptArg ||
        (await vscode.window.showInputBox({
          prompt: "Describe the application or interactive Web UI to build & test with SLMAgents",
          placeHolder: "e.g. Build a responsive Pomodoro & task tracker Web UI with unit tests",
        }));
      if (!prompt) {
        return null;
      }
      const targetFolder = writeToWorkspace ? getWorkspaceRoot() : "";
      statusBar.text = "$(sync~spin) SLMAgents Building...";
      try {
        const res = await client.invoke(
          "/api/ide/build-app",
          {
            prompt,
            target_folder: targetFolder,
            session_id: "vscode_studio_session",
          },
          180000
        );
        if (studioProvider) {
          studioProvider.postResult(res);
        }
        const msg = res.project_dir
          ? `SLMAgents built & verified project in ${res.project_dir}`
          : "SLMAgents build completed.";
        vscode.window.showInformationMessage(msg);
        return res;
      } finally {
        statusBar.text = "$(pulse) SLMAgents CPU";
      }
    },

    async testWorkspace(uriArg) {
      const targetPath =
        uriArg && uriArg.fsPath ? uriArg.fsPath : getWorkspaceRoot();
      statusBar.text = "$(sync~spin) SLMAgents Testing...";
      try {
        const res = await client.invoke(
          "/api/ide/diagnose-and-test",
          {
            project_dir: targetPath,
            run_external_runners: true,
          },
          30000
        );
        applyDiagnosticsToProblemsPanel(diagnostics, res.project_dir || targetPath, res.diagnostics || []);
        if (studioProvider) {
          studioProvider.postResult(res);
        }
        if (res.passed) {
          vscode.window.showInformationMessage(
            `SLMAgents Verified: ${res.files_checked || 0} file(s), ${res.tests_run || 0} test(s) PASSED (${res.test_ms || 0} ms).`
          );
        } else {
          vscode.window.showWarningMessage(
            `SLMAgents caught ${(res.errors || []).length} issue(s) — check the Problems panel.`
          );
        }
        return res;
      } finally {
        statusBar.text = "$(pulse) SLMAgents CPU";
      }
    },

    async generateTests(uriArg) {
      let filePath = uriArg && uriArg.fsPath ? uriArg.fsPath : "";
      if (!filePath && vscode.window.activeTextEditor) {
        filePath = vscode.window.activeTextEditor.document.uri.fsPath;
      }
      if (!filePath) {
        vscode.window.showWarningMessage("Open a Python (.py) or JavaScript (.js) file first to generate unit tests.");
        return null;
      }
      statusBar.text = "$(sync~spin) SLMAgents Generating Tests...";
      try {
        const res = await client.invoke(
          "/api/ide/generate-tests",
          {
            file_path: filePath,
            write_to_disk: true,
            run_generated_tests: true,
          },
          60000
        );
        if (studioProvider) {
          studioProvider.postResult(res);
        }
        if (res.ok && res.test_file && fs.existsSync(res.test_file)) {
          const doc = await vscode.workspace.openTextDocument(vscode.Uri.file(res.test_file));
          await vscode.window.showTextDocument(doc, { preview: false });
          vscode.window.showInformationMessage(
            `SLMAgents generated & ran ${path.basename(res.test_file)} (${res.passed ? "PASSED" : "Needs review"}).`
          );
        } else if (!res.ok) {
          vscode.window.showErrorMessage(res.error || "Unit test generation failed.");
        }
        return res;
      } finally {
        statusBar.text = "$(pulse) SLMAgents CPU";
      }
    },

    async fixIssues(instructionOrUri) {
      let targetPath = getWorkspaceRoot();
      let instruction = "";
      if (instructionOrUri && typeof instructionOrUri === "object" && instructionOrUri.fsPath) {
        targetPath = instructionOrUri.fsPath;
      } else if (typeof instructionOrUri === "string") {
        instruction = instructionOrUri;
      }
      statusBar.text = "$(sync~spin) SLMAgents Healing...";
      try {
        const res = await client.invoke(
          "/api/ide/fix-code",
          {
            target_path: targetPath,
            instruction,
          },
          90000
        );
        applyDiagnosticsToProblemsPanel(diagnostics, res.project_dir || targetPath, res.diagnostics || []);
        if (studioProvider) {
          studioProvider.postResult(res);
        }
        if (res.passed) {
          vscode.window.showInformationMessage(
            `SLMAgents Auto-Fix PASSED (${(res.changed_files || []).length} file(s) repaired).`
          );
        } else {
          vscode.window.showWarningMessage(
            `SLMAgents repaired ${(res.changed_files || []).length} file(s); ${(res.remaining_errors || []).length} issue(s) remain.`
          );
        }
        return res;
      } finally {
        statusBar.text = "$(pulse) SLMAgents CPU";
      }
    },

    async verifySql(queryArg, schemaArg) {
      const query =
        queryArg ||
        (await vscode.window.showInputBox({
          prompt: "Enter a natural-language SQL request or raw SQL query to verify via SLMAgents-Text2SQL-R1-1.5B",
          placeHolder: "e.g. SELECT customer_id, SUM(total) FROM orders GROUP BY customer_id",
        }));
      if (!query) {
        return null;
      }
      const res = await client.invoke(
        "/api/ide/verify-sql",
        {
          question_or_sql: query,
          schema_or_db_path: schemaArg || "",
        },
        45000
      );
      if (studioProvider) {
        studioProvider.postResult(res);
      }
      if (res.passed) {
        vscode.window.showInformationMessage(`SLMAgents SQL Verified: ${res.sql}`);
      } else {
        vscode.window.showWarningMessage(`SQL verification caught an error: ${res.error || "Check schema"}`);
      }
      return res;
    },

    async askSpecialist(queryArg, agentArg) {
      const query =
        queryArg ||
        (await vscode.window.showInputBox({
          prompt: "Ask SLMAgents (HSPNet RAG, Code Interpreter, Math, or Architecture)",
          placeHolder: "e.g. Review the active module for edge cases and test coverage",
        }));
      if (!query) {
        return null;
      }
      const res = await client.invoke(
        "/api/ide/ask-specialist",
        {
          query,
          agent: agentArg && agentArg !== "auto" ? agentArg : undefined,
        },
        90000
      );
      if (studioProvider) {
        studioProvider.postResult(res);
      }
      return res;
    },
  };

  studioProvider = new SlmStudioViewProvider(context.extensionUri, handlers);

  context.subscriptions.push(
    output,
    diagnostics,
    statusBar,
    client,
    vscode.window.registerWebviewViewProvider("slmagents.studioView", studioProvider),
    vscode.languages.registerCodeLensProvider(
      [{ language: "python" }, { language: "javascript" }, { language: "typescript" }],
      new SlmCodeLensProvider()
    ),
    vscode.commands.registerCommand("slmagents.openStudio", async () => {
      await vscode.commands.executeCommand("workbench.view.extension.slmagents-explorer");
    }),
    vscode.commands.registerCommand("slmagents.buildApp", (p) => handlers.buildApp(p, false)),
    vscode.commands.registerCommand("slmagents.testWorkspace", (u) => handlers.testWorkspace(u)),
    vscode.commands.registerCommand("slmagents.generateTests", (u) => handlers.generateTests(u)),
    vscode.commands.registerCommand("slmagents.fixIssues", (u) => handlers.fixIssues(u)),
    vscode.commands.registerCommand("slmagents.verifySql", (q, s) => handlers.verifySql(q, s)),
    vscode.commands.registerCommand("slmagents.askSpecialist", (q, a) => handlers.askSpecialist(q, a)),
    vscode.workspace.onDidSaveTextDocument((doc) => {
      const cfg = vscode.workspace.getConfiguration("slmagents");
      if (cfg.get("autoTestOnSave", false) && doc && doc.uri && doc.uri.scheme === "file") {
        handlers.testWorkspace(vscode.Uri.file(path.dirname(doc.uri.fsPath)));
      }
    })
  );

  output.appendLine("[SLMAgents] Coding & Test Studio extension v0.2.0 activated.");
  return { client, handlers, diagnostics, studioProvider };
}

function deactivate() {
  if (activeClient) {
    activeClient.dispose();
    activeClient = null;
  }
}

module.exports = {
  activate,
  deactivate,
  SlmHarnessClient,
  SlmCodeLensProvider,
  SlmStudioViewProvider,
  applyDiagnosticsToProblemsPanel,
};
