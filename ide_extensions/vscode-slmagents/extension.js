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
          clientInfo: { name: "slmagents-coding-studio", version: "0.2.2" },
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
    return fs.readFileSync(path.join(__dirname, "webview.html"), "utf8");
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

  output.appendLine("[SLMAgents] Coding Agent extension v0.2.2 activated.");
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
