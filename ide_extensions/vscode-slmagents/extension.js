"use strict";

/**
 * SLMAgents — Pure-CPU Coding Agent & Test Verifier Extension
 * Compatible with Visual Studio Code (Marketplace) and Antigravity IDE (Open VSX).
 *
 * Single-input conversational coding agent (like GitHub Copilot Chat, Kilo Code,
 * and Claude Code) backed by SLMAgents' local Pure-CPU 10-Plane Harness.
 */

const vscode = require("vscode");
const http = require("http");
const https = require("https");
const cp = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const HTTP_TO_MCP_TOOL = {
  "/api/ide/chat": "slm_ide_chat",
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
  return "";
}

function getActiveEditorContext() {
  const ed = vscode.window.activeTextEditor;
  if (!ed || !ed.document || ed.document.uri.scheme !== "file") {
    return { activeFile: "", activeBase: "", selectedText: "" };
  }
  let selectedText = "";
  if (ed.selection && !ed.selection.isEmpty && typeof ed.document.getText === "function") {
    try {
      selectedText = ed.document.getText(ed.selection) || "";
    } catch (_) {
      selectedText = "";
    }
  }
  const fp = ed.document.uri.fsPath || "";
  return {
    activeFile: fp,
    activeBase: fp ? path.basename(fp) : "",
    selectedText,
  };
}

function resolveSlmRepoPath() {
  const cfg = vscode.workspace.getConfiguration("slmagents");
  const configured = (cfg.get("slmRepoPath") || "").trim();
  const home = os.homedir();
  const candidates = [
    configured,
    process.env.SLMAGENTS_HOME || "",
    getWorkspaceRoot(),
    path.resolve(__dirname, "..", ".."),
    path.join(home, "Documents", "SLMAgents"),
    path.join(home, "SLMAgents"),
    path.join(home, "Desktop", "SLMAgents"),
    path.join(home, "projects", "SLMAgents"),
    path.join(home, "code", "SLMAgents"),
    path.join(home, ".slm_harness", "central_sync"),
    path.join(home, ".slm_harness", "agents", "slm_harness", "src"),
    "/Applications/SLMAgents.app/Contents/Resources",
  ].filter(Boolean);

  for (const cand of candidates) {
    if (fs.existsSync(path.join(cand, "slm_harness", "surfaces", "mcp_server.py"))) {
      return cand;
    }
  }
  return configured || getWorkspaceRoot() || home;
}

function resolvePythonExecutable(repoPath) {
  const cfg = vscode.workspace.getConfiguration("slmagents");
  const configured = (cfg.get("pythonPath") || "").trim();
  if (configured && fs.existsSync(configured)) {
    return configured;
  }
  const home = os.homedir();
  const venvCandidates = [
    path.join(repoPath, ".venv", "bin", "python"),
    path.join(repoPath, ".venv", "Scripts", "python.exe"),
    path.join(home, "Documents", "SLMAgents", ".venv", "bin", "python"),
    path.join(home, "SLMAgents", ".venv", "bin", "python"),
    path.join(home, ".slm_harness", "agents", "slm_harness", "venv", "bin", "python"),
    "/opt/homebrew/bin/python3",
    "/usr/local/bin/python3",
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
    this.lastStderr = "";
    this.lastTransport = "idle";
  }

  getServerUrl() {
    const cfg = vscode.workspace.getConfiguration("slmagents");
    return (cfg.get("serverUrl") || "http://127.0.0.1:7860").replace(/\/+$/, "");
  }

  httpPostJson(endpoint, payload, timeoutMs = 3500) {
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
      SLMAGENTS_HOME: repoPath,
      PYTHONPATH: repoPath + (process.env.PYTHONPATH ? path.delimiter + process.env.PYTHONPATH : ""),
      PYTHONUNBUFFERED: "1",
    });

    this.lastStderr = "";
    this.output.appendLine(
      `[SLMAgents] Spawning local CPU MCP engine: ${pyExe} -m slm_harness.surfaces.cli_tui mcp-serve (repo=${repoPath})`
    );
    this.mcpProc = cp.spawn(pyExe, ["-m", "slm_harness.surfaces.cli_tui", "mcp-serve"], {
      cwd: fs.existsSync(repoPath) ? repoPath : os.homedir(),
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
      this.lastStderr = (this.lastStderr + chunk).slice(-1200);
      this.output.append(chunk);
    });

    this.mcpProc.on("exit", (code) => {
      const detail = this.lastStderr.trim() ? `: ${this.lastStderr.trim().split("\n").slice(-3).join(" | ")}` : "";
      this.output.appendLine(`[SLMAgents] MCP server exited (code=${code})${detail}`);
      this.mcpProc = null;
      this.mcpInitialized = false;
      for (const [, entry] of this.pending.entries()) {
        clearTimeout(entry.timer);
        entry.reject(new Error(`SLMAgents local engine exited (code=${code})${detail}`));
      }
      this.pending.clear();
    });

    return this.mcpProc;
  }

  sendMcpRpc(method, params, timeoutMs = 180000) {
    const proc = this.ensureMcpProcess();
    const id = this.nextRpcId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`SLMAgents RPC '${method}' timed out after ${Math.round(timeoutMs / 1000)}s`));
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
          clientInfo: { name: "slmagents-coding-studio", version: "0.2.1" },
        },
        25000
      );
      this.mcpInitialized = true;
    }
    const res = await this.sendMcpRpc("tools/call", { name: toolName, arguments: args || {} }, 240000);
    if (res && res.structuredContent && typeof res.structuredContent === "object") {
      return res.structuredContent;
    }
    if (res && Array.isArray(res.content) && res.content.length >= 2) {
      try {
        return JSON.parse(res.content[1].text);
      } catch (_) {
        return { ok: !res.isError, reply: res.content[0].text, summary: res.content[0].text };
      }
    }
    return { ok: true, summary: JSON.stringify(res || {}) };
  }

  async invoke(endpoint, payload, httpTimeoutMs = 3500) {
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

  cancelActiveRun() {
    if (this.mcpProc && !this.mcpProc.killed) {
      this.mcpProc.kill();
      this.mcpProc = null;
      this.mcpInitialized = false;
    }
  }

  dispose() {
    this.cancelActiveRun();
  }
}

function applyDiagnosticsToProblemsPanel(collection, baseDir, diagnosticsList) {
  collection.clear();
  if (!Array.isArray(diagnosticsList) || diagnosticsList.length === 0) {
    return;
  }
  const effBase = baseDir || getWorkspaceRoot() || process.cwd();
  const byFile = new Map();
  for (const item of diagnosticsList) {
    const relFile = (item.file || "").trim();
    const absPath = relFile
      ? path.isAbsolute(relFile)
        ? relFile
        : path.join(effBase, relFile)
      : path.join(effBase, "README.md");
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
    this.sessionId = "vscode_chat_" + Date.now().toString(36);
  }

  resolveWebviewView(webviewView) {
    this.view = webviewView;
    webviewView.webview.options = {
      enableScripts: true,
    };
    webviewView.webview.html = this.getHtml();
    this.syncEditorContext();

    webviewView.webview.onDidReceiveMessage(async (msg) => {
      if (!msg || !msg.type) {
        return;
      }
      if (msg.type === "ready") {
        this.syncEditorContext();
        return;
      }
      if (msg.type === "newChat") {
        this.sessionId = "vscode_chat_" + Date.now().toString(36);
        return;
      }
      if (msg.type === "stop") {
        this.handlers.cancelActive();
        this.postMessage({ type: "stopped" });
        return;
      }
      if (msg.type === "openFile" && msg.path) {
        this.handlers.openFileInEditor(msg.path);
        return;
      }
      if (msg.type === "chat") {
        const text = String(msg.text || "").trim();
        if (!text) {
          return;
        }
        try {
          this.postMessage({ type: "busy" });
          const res = await this.handlers.chatTurn({
            message: text,
            mode: msg.mode || "agent",
            includeActiveFile: msg.includeActiveFile !== false,
            sessionId: this.sessionId,
          });
          this.postResult(res);
        } catch (err) {
          this.postMessage({ type: "error", message: err.message || String(err) });
        }
      }
    });
  }

  syncEditorContext() {
    const ctx = getActiveEditorContext();
    const ws = getWorkspaceRoot();
    this.postMessage({
      type: "context",
      activeFile: ctx.activeFile,
      activeBase: ctx.activeBase,
      hasSelection: Boolean(ctx.selectedText),
      workspaceName: ws ? path.basename(ws) : "",
    });
  }

  postMessage(payload) {
    if (this.view && this.view.webview) {
      this.view.webview.postMessage(payload);
    }
  }

  postResult(result, userEcho) {
    this.postMessage({ type: "result", data: result, userEcho: userEcho || "" });
  }

  getHtml() {
    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SLMAgents</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    height: 100vh;
    margin: 0;
    padding: 0;
    overflow: hidden;
    font-family: var(--vscode-font-family, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif);
    font-size: 12.5px;
    color: var(--vscode-foreground);
    background: var(--vscode-sideBar-background);
    display: flex;
    flex-direction: column;
  }

  /* Slim Top Header (Copilot / Claude / Kilo style) */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 7px 12px;
    border-bottom: 1px solid var(--vscode-panel-border, rgba(128,128,128,0.22));
    flex-shrink: 0;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11.5px;
    font-weight: 600;
    opacity: 0.92;
  }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10b981;
  }
  .icon-btn {
    background: transparent;
    color: var(--vscode-foreground);
    border: 1px solid var(--vscode-panel-border, rgba(128,128,128,0.28));
    border-radius: 5px;
    padding: 2px 8px;
    font-size: 11px;
    cursor: pointer;
    opacity: 0.85;
  }
  .icon-btn:hover {
    opacity: 1;
    background: var(--vscode-toolbar-hoverBackground, rgba(128,128,128,0.16));
  }

  /* Conversation Thread */
  #thread {
    flex: 1;
    overflow-y: auto;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  /* Clean Empty State */
  #welcome {
    margin: auto 0;
    padding: 10px 4px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .w-title {
    font-size: 14px;
    font-weight: 700;
    margin: 0;
  }
  .w-sub {
    font-size: 12px;
    opacity: 0.75;
    line-height: 1.45;
    margin: 0;
  }
  .chips {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-top: 4px;
  }
  .chip {
    text-align: left;
    background: var(--vscode-editor-background);
    color: var(--vscode-foreground);
    border: 1px solid var(--vscode-panel-border, rgba(128,128,128,0.25));
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 11.8px;
    cursor: pointer;
    transition: border-color 0.12s;
  }
  .chip:hover {
    border-color: var(--vscode-focusBorder, #3b82f6);
  }

  /* Chat Messages */
  .msg-user {
    align-self: flex-end;
    max-width: 92%;
    background: var(--vscode-button-secondaryBackground, rgba(128,128,128,0.2));
    color: var(--vscode-foreground);
    border: 1px solid var(--vscode-panel-border, rgba(128,128,128,0.25));
    border-radius: 10px 10px 3px 10px;
    padding: 8px 11px;
    line-height: 1.45;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .msg-agent {
    align-self: stretch;
    background: transparent;
    padding: 2px 0 6px;
    line-height: 1.5;
    word-break: break-word;
  }
  .agent-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11px;
    font-weight: 600;
    opacity: 0.72;
    margin-bottom: 5px;
  }
  .agent-body h3, .agent-body h4 {
    font-size: 12.5px;
    margin: 8px 0 4px;
  }
  .agent-body p {
    margin: 0 0 7px;
  }
  .agent-body ul {
    margin: 4px 0 8px 18px;
    padding: 0;
  }
  .agent-body li {
    margin-bottom: 3px;
  }
  .agent-body code {
    font-family: var(--vscode-editor-font-family, ui-monospace, SFMono-Regular, Menlo, monospace);
    font-size: 11.4px;
    background: var(--vscode-textCodeBlock-background, rgba(128,128,128,0.18));
    padding: 1px 4px;
    border-radius: 4px;
  }
  .agent-body pre {
    background: var(--vscode-textCodeBlock-background, rgba(0,0,0,0.26));
    border: 1px solid var(--vscode-panel-border, rgba(128,128,128,0.22));
    border-radius: 7px;
    padding: 8px 10px;
    overflow-x: auto;
    margin: 6px 0;
  }
  .agent-body pre code {
    background: transparent;
    padding: 0;
  }
  .verdict {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 6px;
    margin-top: 6px;
  }
  .verdict-pass {
    background: rgba(16, 185, 129, 0.14);
    color: #10b981;
    border: 1px solid rgba(16, 185, 129, 0.3);
  }
  .verdict-fail {
    background: rgba(248, 113, 113, 0.14);
    color: #f87171;
    border: 1px solid rgba(248, 113, 113, 0.3);
  }
  .file-link {
    display: inline-block;
    margin-top: 5px;
    font-size: 11px;
    color: var(--vscode-textLink-foreground, #38bdf8);
    cursor: pointer;
    text-decoration: underline;
  }
  .thinking {
    font-size: 11.5px;
    opacity: 0.72;
    display: none;
    align-items: center;
    gap: 6px;
    padding: 4px 2px;
  }

  /* Single Bottom Composer Box (Strictly 1 Textbox) */
  .composer-outer {
    padding: 8px 10px 10px;
    border-top: 1px solid var(--vscode-panel-border, rgba(128,128,128,0.22));
    background: var(--vscode-sideBar-background);
    flex-shrink: 0;
  }
  .composer-box {
    background: var(--vscode-input-background);
    border: 1px solid var(--vscode-input-border, rgba(128,128,128,0.38));
    border-radius: 9px;
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .composer-box:focus-within {
    border-color: var(--vscode-focusBorder, #3b82f6);
  }
  .ctx-row {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .ctx-pill {
    font-size: 10.8px;
    padding: 1px 7px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.14);
    color: var(--vscode-foreground);
    border: 1px solid rgba(56, 189, 248, 0.32);
    cursor: pointer;
    user-select: none;
  }
  .ctx-pill.off {
    opacity: 0.45;
    background: transparent;
    border-style: dashed;
  }
  #chat-input {
    width: 100%;
    border: none;
    outline: none;
    resize: none;
    background: transparent;
    color: var(--vscode-input-foreground);
    font-family: inherit;
    font-size: 12.5px;
    line-height: 1.42;
    min-height: 36px;
    max-height: 140px;
    padding: 2px 0;
  }
  .composer-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .mode-btn {
    background: transparent;
    color: var(--vscode-foreground);
    border: none;
    border-radius: 5px;
    padding: 2px 6px;
    font-size: 11px;
    font-weight: 600;
    opacity: 0.78;
    cursor: pointer;
  }
  .mode-btn:hover {
    opacity: 1;
    background: rgba(128,128,128,0.16);
  }
  .send-btn {
    background: var(--vscode-button-background);
    color: var(--vscode-button-foreground);
    border: none;
    border-radius: 6px;
    width: 26px;
    height: 24px;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  .send-btn:hover { opacity: 0.92; }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand"><span class="dot"></span><span>SLMAgents · Pure-CPU</span></div>
    <button class="icon-btn" onclick="resetChat()" title="Start a new chat">+ New</button>
  </div>

  <div id="thread">
    <div id="welcome">
      <p class="w-title">What would you like to build or test?</p>
      <p class="w-sub">Runs 100% locally on your CPU (<code>SLMAgents-HSPNet</code> &amp; <code>SLMAgents-Text2SQL-R1-1.5B</code> · 0 GPU · $0 API).</p>
      <div class="chips">
        <button class="chip" onclick="quickSend('Build an interactive web calculator app with unit tests')">Build an interactive web application</button>
        <button class="chip" onclick="quickSend('/test')">Run workspace diagnostics &amp; unit tests (/test)</button>
        <button class="chip" onclick="quickSend('/gentests')">Generate &amp; run unit tests for active file (/gentests)</button>
        <button class="chip" onclick="quickSend('/fix')">Diagnose &amp; auto-fix workspace issues (/fix)</button>
      </div>
    </div>
  </div>

  <div class="composer-outer">
    <div id="thinking" class="thinking">⏳ Running locally on CPU...</div>
    <div class="composer-box">
      <div class="ctx-row">
        <span id="ctx-pill" class="ctx-pill" onclick="toggleCtx()" title="Toggle active editor file context">📁 Workspace</span>
      </div>
      <textarea id="chat-input" rows="2" placeholder="Ask SLMAgents to build, edit, test, or fix code... (/test, /gentests, /fix, /sql)"></textarea>
      <div class="composer-footer">
        <button id="mode-btn" class="mode-btn" onclick="toggleMode()" title="Switch between Agent (build/edit/test) and Ask (read-only)">⚡ Agent</button>
        <button id="send-btn" class="send-btn" onclick="handleSendOrStop()" title="Send (Enter)">↑</button>
      </div>
    </div>
  </div>

  <script>
    const vscode = acquireVsCodeApi();
    let mode = 'agent';
    let includeActiveFile = true;
    let isBusy = false;
    let activeLabel = 'Workspace';

    const thread = document.getElementById('thread');
    const welcome = document.getElementById('welcome');
    const input = document.getElementById('chat-input');
    const sendBtn = document.getElementById('send-btn');
    const modeBtn = document.getElementById('mode-btn');
    const ctxPill = document.getElementById('ctx-pill');
    const thinking = document.getElementById('thinking');

    function escHtml(s) {
      return String(s || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    }

    function renderMarkdown(md) {
      let src = String(md || '');
      const blocks = [];
      src = src.replace(/\x60\x60\x60([A-Za-z0-9_-]*)\n([\s\S]*?)\x60\x60\x60/g, (_, _lang, code) => {
        const idx = blocks.length;
        blocks.push('<pre><code>' + escHtml(code.replace(/\n$/, '')) + '</code></pre>');
        return '@@CODEBLOCK_' + idx + '@@';
      });
      const lines = src.split('\n');
      const out = [];
      let inList = false;
      for (let raw of lines) {
        if (/^@@CODEBLOCK_\d+@@$/.test(raw.trim())) {
          if (inList) { out.push('</ul>'); inList = false; }
          out.push(raw.trim());
          continue;
        }
        let ln = escHtml(raw);
        ln = ln.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
        ln = ln.replace(/\x60([^\x60]+)\x60/g, '<code>$1</code>');
        if (/^#{1,4}\s+/.test(ln)) {
          if (inList) { out.push('</ul>'); inList = false; }
          out.push('<h3>' + ln.replace(/^#{1,4}\s+/, '') + '</h3>');
        } else if (/^\s*[-*]\s+/.test(ln)) {
          if (!inList) { out.push('<ul>'); inList = true; }
          out.push('<li>' + ln.replace(/^\s*[-*]\s+/, '') + '</li>');
        } else if (!ln.trim()) {
          if (inList) { out.push('</ul>'); inList = false; }
        } else {
          if (inList) { out.push('</ul>'); inList = false; }
          out.push('<p>' + ln + '</p>');
        }
      }
      if (inList) out.push('</ul>');
      let html = out.join('\n');
      blocks.forEach((b, i) => {
        html = html.replace('@@CODEBLOCK_' + i + '@@', b);
      });
      return html;
    }

    function autoGrow() {
      input.style.height = 'auto';
      input.style.height = Math.min(140, Math.max(36, input.scrollHeight)) + 'px';
    }
    input.addEventListener('input', autoGrow);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (!isBusy) sendChat();
      }
    });

    function toggleMode() {
      mode = mode === 'agent' ? 'ask' : 'agent';
      modeBtn.textContent = mode === 'agent' ? '⚡ Agent' : '💬 Ask';
    }

    function toggleCtx() {
      includeActiveFile = !includeActiveFile;
      ctxPill.classList.toggle('off', !includeActiveFile);
    }

    function setBusy(b) {
      isBusy = b;
      thinking.style.display = b ? 'flex' : 'none';
      sendBtn.textContent = b ? '■' : '↑';
      sendBtn.title = b ? 'Stop generation' : 'Send (Enter)';
    }

    function appendUserBubble(text) {
      if (welcome) welcome.style.display = 'none';
      const div = document.createElement('div');
      div.className = 'msg-user';
      div.textContent = text;
      thread.appendChild(div);
      thread.scrollTop = thread.scrollHeight;
    }

    function appendAgentMessage(data, isErr) {
      if (welcome) welcome.style.display = 'none';
      const wrap = document.createElement('div');
      wrap.className = 'msg-agent';

      const hdr = document.createElement('div');
      hdr.className = 'agent-hdr';
      const engineName = (data && data.model_label) ? data.model_label : 'SLM Core Engine';
      hdr.innerHTML = '<span>SLMAgents</span><span>' + escHtml(engineName) + '</span>';
      wrap.appendChild(hdr);

      const body = document.createElement('div');
      body.className = 'agent-body';
      if (isErr) {
        body.innerHTML = '<div class="verdict verdict-fail">✖ ' + escHtml(data) + '</div>';
      } else {
        const text = (data && (data.reply || data.summary || data.response || data.error)) || JSON.stringify(data, null, 2);
        body.innerHTML = renderMarkdown(text);

        if (data && typeof data.passed === 'boolean') {
          const v = document.createElement('div');
          v.className = 'verdict ' + (data.passed ? 'verdict-pass' : 'verdict-fail');
          v.textContent = data.passed ? '✔ Verification Passed' : '⚠ Issues sent to IDE Problems panel';
          wrap.appendChild(v);
        }
        if (data && data.test_file) {
          const link = document.createElement('div');
          link.className = 'file-link';
          link.textContent = '📄 Open ' + data.test_file.split(/[\\\\/]/).pop();
          link.onclick = () => vscode.postMessage({ type: 'openFile', path: data.test_file });
          wrap.appendChild(link);
        }
      }
      wrap.insertBefore(body, wrap.children[1] || null);
      thread.appendChild(wrap);
      thread.scrollTop = thread.scrollHeight;
    }

    function handleSendOrStop() {
      if (isBusy) {
        vscode.postMessage({ type: 'stop' });
      } else {
        sendChat();
      }
    }

    function quickSend(text) {
      input.value = text;
      sendChat();
    }

    function sendChat() {
      const text = input.value.trim();
      if (!text || isBusy) return;
      appendUserBubble(text);
      input.value = '';
      autoGrow();
      setBusy(true);
      vscode.postMessage({
        type: 'chat',
        text,
        mode,
        includeActiveFile,
      });
    }

    function resetChat() {
      Array.from(thread.querySelectorAll('.msg-user, .msg-agent')).forEach((n) => n.remove());
      if (welcome) welcome.style.display = 'flex';
      setBusy(false);
      vscode.postMessage({ type: 'newChat' });
    }

    window.addEventListener('message', (event) => {
      const msg = event.data || {};
      if (msg.type === 'context') {
        if (msg.activeBase) {
          activeLabel = msg.hasSelection ? ('✂ ' + msg.activeBase + ' (selection)') : ('📄 ' + msg.activeBase);
        } else {
          activeLabel = '📁 ' + (msg.workspaceName || 'Workspace');
        }
        ctxPill.textContent = activeLabel;
      } else if (msg.type === 'busy') {
        setBusy(true);
      } else if (msg.type === 'stopped') {
        setBusy(false);
      } else if (msg.type === 'error') {
        setBusy(false);
        appendAgentMessage(msg.message || 'Request failed', true);
      } else if (msg.type === 'result') {
        setBusy(false);
        if (msg.userEcho) appendUserBubble(msg.userEcho);
        appendAgentMessage(msg.data || {}, false);
      }
    });

    vscode.postMessage({ type: 'ready' });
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
  statusBar.tooltip = "SLMAgents Pure-CPU Coding Agent — Click to run workspace diagnostics";
  statusBar.command = "slmagents.testWorkspace";
  statusBar.show();

  let studioProvider = null;

  const handlers = {
    cancelActive() {
      client.cancelActiveRun();
      statusBar.text = "$(pulse) SLMAgents CPU";
    },

    async openFileInEditor(filePath) {
      if (filePath && fs.existsSync(filePath)) {
        const doc = await vscode.workspace.openTextDocument(vscode.Uri.file(filePath));
        await vscode.window.showTextDocument(doc, { preview: false });
      }
    },

    async chatTurn({ message, mode = "agent", includeActiveFile = true, sessionId = "vscode_agent_session" }) {
      const edCtx = includeActiveFile ? getActiveEditorContext() : { activeFile: "", selectedText: "" };
      const wsRoot = getWorkspaceRoot();
      statusBar.text = "$(sync~spin) SLMAgents Working...";
      try {
        const res = await client.invoke(
          "/api/ide/chat",
          {
            message,
            session_id: sessionId,
            mode,
            workspace_dir: wsRoot,
            active_file: edCtx.activeFile,
            selected_text: edCtx.selectedText,
          },
          180000
        );
        if (Array.isArray(res.diagnostics)) {
          applyDiagnosticsToProblemsPanel(diagnostics, res.project_dir || wsRoot, res.diagnostics);
        }
        if (res.action === "generate_tests" && res.ok && res.test_file && fs.existsSync(res.test_file)) {
          await handlers.openFileInEditor(res.test_file);
        }
        return res;
      } finally {
        statusBar.text = "$(pulse) SLMAgents CPU";
      }
    },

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
          studioProvider.postResult(res, prompt);
        }
        return res;
      } finally {
        statusBar.text = "$(pulse) SLMAgents CPU";
      }
    },

    async testWorkspace(uriArg) {
      const targetPath =
        uriArg && uriArg.fsPath ? uriArg.fsPath : getWorkspaceRoot() || process.cwd();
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
          studioProvider.postResult(res, "/test");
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
          studioProvider.postResult(res, `/gentests ${path.basename(filePath)}`);
        }
        if (res.ok && res.test_file && fs.existsSync(res.test_file)) {
          await handlers.openFileInEditor(res.test_file);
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
      let targetPath = getWorkspaceRoot() || process.cwd();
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
          studioProvider.postResult(res, instruction ? `/fix ${instruction}` : "/fix");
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
        studioProvider.postResult(res, `/sql ${query}`);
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
        studioProvider.postResult(res, query);
      }
      return res;
    },
  };

  studioProvider = new SlmStudioViewProvider(context.extensionUri, handlers);

  const editorChangeSub =
    typeof vscode.window.onDidChangeActiveTextEditor === "function"
      ? vscode.window.onDidChangeActiveTextEditor(() => {
          if (studioProvider) {
            studioProvider.syncEditorContext();
          }
        })
      : { dispose: () => {} };

  context.subscriptions.push(
    output,
    diagnostics,
    statusBar,
    client,
    editorChangeSub,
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

  output.appendLine("[SLMAgents] Coding Agent extension v0.2.1 activated.");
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
  resolveSlmRepoPath,
  resolvePythonExecutable,
};
