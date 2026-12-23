"use strict";

/**
 * SLMAgents — Pure-CPU Coding Agent & Test Verifier Extension
 * Compatible with Visual Studio Code (Marketplace) and Antigravity IDE (Open VSX).
 *
 * Single-input conversational coding agent (Agent / Plan / Ask modes + CPU Model
 * Selector & Hugging Face URL Importer + Live Web App Preview) backed by
 * SLMAgents' local Pure-CPU 10-Plane Harness.
 */

const vscode = require("vscode");
const http = require("http");
const https = require("https");
const cp = require("child_process");
const crypto = require("crypto");
const fs = require("fs");
const os = require("os");
const path = require("path");

const EXTENSION_VERSION = "0.3.0";
const GITHUB_ISSUES_REPO = "SLMAgentsLab/SLMAgents";

function sanitizeIssueContext(rawText, maxLen = 1400) {
  let text = String(rawText || "").trim();
  if (!text) return "";
  const home = os.homedir();
  if (home && home.length > 2) {
    text = text.split(home).join("~");
  }
  if (text.length > maxLen) {
    text = text.slice(0, maxLen) + "...";
  }
  return text;
}

function buildGitHubNewIssueBrowserUrl({ repo = GITHUB_ISSUES_REPO, title = "", body = "", labels = ["bug", "vscode"] } = {}) {
  const params = new URLSearchParams();
  if (Array.isArray(labels) && labels.length > 0) {
    params.set("labels", labels.join(","));
  }
  if (title) {
    params.set("title", String(title));
  }
  if (body) {
    params.set("body", String(body));
  }
  return `https://github.com/${repo}/issues/new?${params.toString()}`;
}

function postGitHubIssueApi({ token, repo = GITHUB_ISSUES_REPO, title, body, labels = ["bug", "vscode"] }) {
  return new Promise((resolve, reject) => {
    if (!token) {
      reject(new Error("GitHub sign-in token is required to submit an issue."));
      return;
    }
    const payload = JSON.stringify({
      title: String(title || "").trim(),
      body: String(body || "").trim(),
      labels: Array.isArray(labels) ? labels : ["bug"],
    });
    const req = https.request(
      {
        hostname: "api.github.com",
        port: 443,
        path: `/repos/${repo}/issues`,
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: "application/vnd.github+json",
          "Content-Type": "application/json; charset=utf-8",
          "Content-Length": Buffer.byteLength(payload, "utf8"),
          "User-Agent": `SLMAgents-VSCode-Extension/${EXTENSION_VERSION}`,
          "X-GitHub-Api-Version": "2022-11-28",
        },
        timeout: 15000,
      },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => {
          const raw = Buffer.concat(chunks).toString("utf8");
          let parsed = null;
          try {
            parsed = raw ? JSON.parse(raw) : {};
          } catch (_) {
            parsed = {};
          }
          if (res.statusCode && res.statusCode >= 200 && res.statusCode < 300 && parsed && parsed.html_url) {
            resolve({
              number: parsed.number,
              html_url: parsed.html_url,
              title: parsed.title || title,
            });
          } else {
            const apiMsg = (parsed && parsed.message) || `GitHub API returned HTTP ${res.statusCode}`;
            reject(new Error(apiMsg));
          }
        });
      }
    );
    req.on("timeout", () => {
      req.destroy(new Error("GitHub API request timed out after 15s."));
    });
    req.on("error", (err) => reject(err));
    req.write(payload);
    req.end();
  });
}

const HTTP_TO_MCP_TOOL = {
  "/api/ide/chat": "slm_ide_chat",
  "/api/ide/models": "slm_list_cpu_models",
  "/api/ide/models/select": "slm_select_or_download_model",
  "/api/ide/models/add-hf": "slm_add_huggingface_model",
  "/api/ide/build-app": "slm_build_app",
  "/api/ide/diagnose-and-test": "slm_diagnose_and_test_app",
  "/api/ide/generate-tests": "slm_generate_unit_tests",
  "/api/ide/fix-code": "slm_fix_code_issues",
  "/api/ide/verify-sql": "slm_verify_sql",
  "/api/ide/ask-specialist": "slm_ask_specialist",
  "/api/ide/restore-points": "slm_list_restore_points",
  "/api/ide/restore-points/create": "slm_create_restore_point",
  "/api/ide/restore-points/restore": "slm_restore_code_checkpoint",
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

let lastKnownExternalFile = "";

function getActiveEditorContext() {
  const ed = vscode.window.activeTextEditor;
  if (!ed || !ed.document || ed.document.uri.scheme !== "file") {
    const fallbackFp =
      (livePreviewHtmlPath && fs.existsSync(livePreviewHtmlPath) && livePreviewHtmlPath) ||
      (lastKnownExternalFile && fs.existsSync(lastKnownExternalFile) && lastKnownExternalFile) ||
      "";
    return {
      activeFile: fallbackFp,
      activeBase: fallbackFp ? path.basename(fallbackFp) : "",
      selectedText: "",
    };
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
  if (fp && !fp.includes(`${path.sep}SLMAgents${path.sep}`)) {
    lastKnownExternalFile = fp;
  }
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
    path.join(home, ".slm_harness", "ide_venv", "bin", "python"),
    path.join(home, ".slm_harness", "ide_venv", "Scripts", "python.exe"),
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
  constructor(outputChannel, onProgressLine, onThoughtEvent) {
    this.output = outputChannel;
    this.onProgressLine = onProgressLine || null;
    this.onThoughtEvent = onThoughtEvent || null;
    this.mcpProc = null;
    this.mcpInitialized = false;
    this.nextRpcId = 1;
    this.pending = new Map();
    this.stdoutBuffer = "";
    this.stderrLineBuffer = "";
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

  _computeHarnessMtime(repoPath) {
    if (!repoPath) return 0;
    const watched = [
      path.join(repoPath, "slm_harness", "surfaces", "mcp_server.py"),
      path.join(repoPath, "slm_harness", "tools", "agentic_architect.py"),
      path.join(repoPath, "slm_harness", "tools", "direct_file_agent.py"),
      path.join(repoPath, "slm_harness", "tools", "python_env_runner.py"),
      path.join(repoPath, "slm_harness", "verifiers", "code_healer.py"),
      path.join(repoPath, "slm_harness", "verifiers", "python_self_corrector.py"),
      path.join(repoPath, "slm_harness", "verifiers", "ui_design_critic.py"),
    ];
    let maxMtime = 0;
    for (const fp of watched) {
      try {
        const st = fs.statSync(fp);
        if (st.mtimeMs > maxMtime) maxMtime = st.mtimeMs;
      } catch (_) {}
    }
    return maxMtime;
  }

  ensureMcpProcess() {
    const repoPath = resolveSlmRepoPath();
    const latestMtime = this._computeHarnessMtime(repoPath);
    if (this.mcpProc && !this.mcpProc.killed) {
      if (this.pending.size === 0 && this._spawnedHarnessMtime && latestMtime > this._spawnedHarnessMtime) {
        this.output.appendLine("[SLMAgents] Detected updated Python harness files — hot-reloading local MCP engine...");
        const staleProc = this.mcpProc;
        this.mcpProc = null;
        this.mcpInitialized = false;
        try {
          staleProc.kill("SIGTERM");
        } catch (_) {}
      } else {
        return this.mcpProc;
      }
    }
    this._spawnedHarnessMtime = latestMtime;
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
    const spawnedProc = cp.spawn(pyExe, ["-m", "slm_harness.surfaces.cli_tui", "mcp-serve"], {
      cwd: fs.existsSync(repoPath) ? repoPath : os.homedir(),
      env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    this.mcpProc = spawnedProc;
    this.mcpInitialized = false;
    this.stdoutBuffer = "";

    spawnedProc.stdout.setEncoding("utf8");
    spawnedProc.stdout.on("data", (chunk) => {
      if (this.mcpProc !== spawnedProc) {
        return;
      }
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

    spawnedProc.stderr.setEncoding("utf8");
    spawnedProc.stderr.on("data", (chunk) => {
      if (this.mcpProc !== spawnedProc) {
        return;
      }
      this.lastStderr = (this.lastStderr + chunk).slice(-1600);
      this.output.append(chunk);
      this.stderrLineBuffer += String(chunk);
      let nl;
      while ((nl = this.stderrLineBuffer.indexOf("\n")) !== -1) {
        const ln = this.stderrLineBuffer.slice(0, nl).trim();
        this.stderrLineBuffer = this.stderrLineBuffer.slice(nl + 1);
        if (!ln) {
          continue;
        }
        if (ln.startsWith("[SLMAgents Event] ")) {
          const jsonPart = ln.slice("[SLMAgents Event] ".length).trim();
          try {
            const evt = JSON.parse(jsonPart);
            if (this.onThoughtEvent) {
              this.onThoughtEvent(evt);
            }
            if (evt && evt.text && this.onProgressLine) {
              this.onProgressLine(evt.text);
            }
          } catch (_) {}
          continue;
        }
        const m = ln.match(/\[(?:SLMAgents Progress|HarnessRuntime)\]\s*(.+)/);
        if (m && m[1] && this.onProgressLine) {
          this.onProgressLine(m[1].trim());
        }
      }
    });

    spawnedProc.on("exit", (code) => {
      // Ignore delayed exit notifications from previously cancelled or hot-reloaded processes!
      if (this.mcpProc !== spawnedProc) {
        return;
      }
      const detail = this.lastStderr.trim() ? `: ${this.lastStderr.trim().split("\n").slice(-3).join(" | ")}` : "";
      this.output.appendLine(`[SLMAgents] MCP server exited (code=${code})${detail}`);
      this.mcpProc = null;
      this.mcpInitialized = false;
      for (const [, entry] of this.pending.entries()) {
        clearTimeout(entry.timer);
        entry.reject(new Error(`SLMAgents local engine stopped (code=${code})${detail}`));
      }
      this.pending.clear();
    });

    return spawnedProc;
  }

  sendMcpRpc(method, params, timeoutMs = 600000) {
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

  _spawnAsyncCmd(cmd, args, opts = {}) {
    return new Promise((resolve, reject) => {
      const child = cp.spawn(cmd, args, Object.assign({ stdio: ["ignore", "pipe", "pipe"] }, opts));
      let tail = "";
      if (child.stdout) {
        child.stdout.setEncoding("utf8");
        child.stdout.on("data", (c) => {
          tail = (tail + c).slice(-1200);
          this.output.append(c);
        });
      }
      if (child.stderr) {
        child.stderr.setEncoding("utf8");
        child.stderr.on("data", (c) => {
          tail = (tail + c).slice(-1200);
          this.output.append(c);
        });
      }
      child.on("error", (err) => reject(err));
      child.on("close", (code) => {
        if (code === 0) {
          resolve(tail);
        } else {
          reject(new Error(`Command '${cmd} ${args.join(" ")}' exited with code ${code}: ${tail.trim().slice(-300)}`));
        }
      });
    });
  }

  async ensureLocalEngineReady(forceVenvDeps = false) {
    if (process.env.SLM_IDE_SESSIONS_FILE) {
      return;
    }
    const repoPath = resolveSlmRepoPath();
    const hasLocalHarness = fs.existsSync(path.join(repoPath, "slm_harness", "surfaces", "mcp_server.py"));
    if (hasLocalHarness && !forceVenvDeps) {
      return;
    }
    if (this._bootstrapPromise) {
      return this._bootstrapPromise;
    }
    this._bootstrapPromise = (async () => {
      const home = os.homedir();
      const baseDir = path.join(home, ".slm_harness");
      const syncDir = path.join(baseDir, "central_sync");
      const venvDir = path.join(baseDir, "ide_venv");
      fs.mkdirSync(baseDir, { recursive: true });

      const emitStep = (txt) => {
        this.output.appendLine(`[SLMAgents Bootstrap] ${txt}`);
        if (this.onProgressLine) this.onProgressLine(txt);
        if (this.onThoughtEvent) this.onThoughtEvent({ kind: "step", tag: "step", text: txt });
      };

      if (!fs.existsSync(path.join(syncDir, "slm_harness", "surfaces", "mcp_server.py")) && !hasLocalHarness) {
        emitStep("First-time setup: downloading SLMAgents Pure-CPU Engine (~/.slm_harness/central_sync)...");
        try {
          if (fs.existsSync(syncDir)) {
            fs.rmSync(syncDir, { recursive: true, force: true });
          }
        } catch (_) {}
        await this._spawnAsyncCmd("git", [
          "clone",
          "--depth",
          "1",
          "https://github.com/SLMAgentsLab/SLMAgents.git",
          syncDir,
        ]);
      }

      const venvPy =
        process.platform === "win32"
          ? path.join(venvDir, "Scripts", "python.exe")
          : path.join(venvDir, "bin", "python");
      if (!fs.existsSync(venvPy)) {
        emitStep("Creating isolated Python environment for SLMAgents (~/.slm_harness/ide_venv)...");
        const sysPy = process.platform === "win32" ? "python" : "python3";
        await this._spawnAsyncCmd(sysPy, ["-m", "venv", venvDir]);
      }

      if (forceVenvDeps || !fs.existsSync(path.join(venvDir, ".slm_deps_ready"))) {
        emitStep("Installing Pure-CPU runtime packages (llama-cpp-python, onnxruntime, huggingface_hub)...");
        await this._spawnAsyncCmd(venvPy, ["-m", "pip", "install", "--upgrade", "pip"], { timeout: 120000 }).catch(() => {});
        await this._spawnAsyncCmd(
          venvPy,
          [
            "-m",
            "pip",
            "install",
            "pyyaml",
            "requests",
            "numpy",
            "pillow",
            "huggingface_hub",
            "llama-cpp-python",
            "onnxruntime",
            "rapidocr_onnxruntime",
          ]
        );
        try {
          fs.writeFileSync(path.join(venvDir, ".slm_deps_ready"), new Date().toISOString(), "utf8");
        } catch (_) {}
        emitStep("SLMAgents Pure-CPU Engine ready.");
      }
    })();

    try {
      await this._bootstrapPromise;
    } finally {
      this._bootstrapPromise = null;
    }
  }

  async _callMcpToolOnce(toolName, args, timeoutMs = 600000) {
    await this.ensureLocalEngineReady(false);
    if (!this.mcpInitialized) {
      await this.sendMcpRpc(
        "initialize",
        {
          protocolVersion: "2024-11-05",
          capabilities: {},
          clientInfo: { name: "slmagents-coding-studio", version: EXTENSION_VERSION },
        },
        30000
      );
      this.mcpInitialized = true;
    }
    const res = await this.sendMcpRpc("tools/call", { name: toolName, arguments: args || {} }, timeoutMs);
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

  async callMcpTool(toolName, args, timeoutMs = 600000) {
    try {
      return await this._callMcpToolOnce(toolName, args, timeoutMs);
    } catch (err) {
      if (err && err.cancelledByUser) {
        throw err;
      }
      const msg = String((err && err.message) || err || "");
      if (/No module named ['"]?(?:slm_harness|yaml|requests|numpy|llama_cpp)/i.test(msg)) {
        this.output.appendLine(`[SLMAgents] Missing Python runtime module (${msg}) — auto-provisioning ~/.slm_harness/ide_venv...`);
        this.mcpProc = null;
        this.mcpInitialized = false;
        await this.ensureLocalEngineReady(true);
        return await this._callMcpToolOnce(toolName, args, timeoutMs);
      }
      if (/local engine stopped|EPIPE|ERR_STREAM_DESTROYED/i.test(msg)) {
        this.output.appendLine(`[SLMAgents] Respawning local MCP engine after unexpected pipe exit (${msg})...`);
        this.mcpProc = null;
        this.mcpInitialized = false;
        return await this._callMcpToolOnce(toolName, args, timeoutMs);
      }
      throw err;
    }
  }

  async invoke(endpoint, payload, httpTimeoutMs = 2500, mcpTimeoutMs = 600000) {
    const cfg = vscode.workspace.getConfiguration("slmagents");
    const useHttp = Boolean(cfg.get("useHttpServer", false));
    if (useHttp) {
      try {
        const httpRes = await this.httpPostJson(endpoint, payload, httpTimeoutMs);
        this.lastTransport = "http";
        return httpRes;
      } catch (_) {}
    }
    const mcpTool = HTTP_TO_MCP_TOOL[endpoint];
    if (!mcpTool) {
      throw new Error(`Unsupported IDE endpoint: ${endpoint}`);
    }
    this.lastTransport = "stdio-mcp";
    return await this.callMcpTool(mcpTool, payload, mcpTimeoutMs);
  }

  cancelActiveRun() {
    const oldProc = this.mcpProc;
    this.mcpProc = null;
    this.mcpInitialized = false;
    for (const [, entry] of this.pending.entries()) {
      clearTimeout(entry.timer);
      const cancelErr = new Error("Stopped by user");
      cancelErr.cancelledByUser = true;
      entry.reject(cancelErr);
    }
    this.pending.clear();
    if (oldProc && !oldProc.killed) {
      try {
        oldProc.kill("SIGTERM");
        setTimeout(() => {
          try {
            if (oldProc.exitCode === null && oldProc.signalCode === null) {
              oldProc.kill("SIGKILL");
            }
          } catch (_) {}
        }, 500);
      } catch (_) {}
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

const IMAGE_EXT_TO_MIME = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".gif": "image/gif",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
};

function buildAttachmentDescriptor(absPath) {
  if (!absPath || !fs.existsSync(absPath)) {
    return null;
  }
  let stat;
  try {
    stat = fs.statSync(absPath);
  } catch (_) {
    return null;
  }
  if (!stat.isFile()) {
    return null;
  }
  const ext = path.extname(absPath).toLowerCase();
  const isImage = Boolean(IMAGE_EXT_TO_MIME[ext]);
  let previewDataUrl = "";
  if (isImage && stat.size <= 4 * 1024 * 1024) {
    try {
      const b64 = fs.readFileSync(absPath).toString("base64");
      previewDataUrl = `data:${IMAGE_EXT_TO_MIME[ext]};base64,${b64}`;
    } catch (_) {
      previewDataUrl = "";
    }
  }
  return {
    path: absPath,
    name: path.basename(absPath),
    sizeBytes: stat.size,
    kind: isImage ? "image" : "file",
    previewDataUrl,
  };
}

function saveBase64Attachment(rawName, dataBase64OrUrl) {
  const dir = path.join(os.homedir(), ".slm_harness", "ide_attachments");
  fs.mkdirSync(dir, { recursive: true });
  const safeBase = String(rawName || "pasted.png").replace(/[^A-Za-z0-9_.\-]/g, "_");
  const dest = path.join(dir, `${Date.now()}_${safeBase}`);
  let rawB64 = String(dataBase64OrUrl || "");
  const commaIdx = rawB64.indexOf(",");
  if (rawB64.startsWith("data:") && commaIdx !== -1) {
    rawB64 = rawB64.slice(commaIdx + 1);
  }
  fs.writeFileSync(dest, Buffer.from(rawB64, "base64"));
  return buildAttachmentDescriptor(dest);
}

const RESTORE_TEXT_EXTS = new Set([
  ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".html", ".htm", ".css", ".scss",
  ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".md", ".txt", ".rst", ".sql",
  ".sh", ".bash", ".zsh", ".csv", ".tsv", ".xml", ".svg", ".java", ".go", ".rs", ".c", ".cpp", ".h",
]);

function resolveRestorePointsRootDir() {
  const envDir = (process.env.SLM_IDE_RESTORE_DIR || "").trim();
  if (envDir) {
    return envDir;
  }
  const primary = path.join(os.homedir(), ".slm_harness", "restore_points");
  if (fs.existsSync(primary)) {
    return primary;
  }
  const tmpFallback = path.join(os.tmpdir(), "slm_restore_points");
  if (fs.existsSync(tmpFallback)) {
    return tmpFallback;
  }
  return primary;
}

function computeDirTreeHashFast(projectDir) {
  if (!projectDir || !fs.existsSync(projectDir)) return "";
  const skipDirs = new Set([".git", ".venv", "venv", "node_modules", "__pycache__", "models", "dist", "build"]);
  const filesMap = new Map();
  const walk = (dir, depth) => {
    if (depth > 3 || filesMap.size >= 80) return;
    let entries = [];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    } catch (_) {
      return;
    }
    for (const ent of entries) {
      if (ent.name.startsWith(".")) continue;
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        if (!skipDirs.has(ent.name)) walk(full, depth + 1);
      } else if (ent.isFile()) {
        const ext = path.extname(ent.name).toLowerCase();
        if (!RESTORE_TEXT_EXTS.has(ext)) continue;
        try {
          const st = fs.statSync(full);
          if (st.size <= 512 * 1024) {
            const rel = path.relative(projectDir, full).split(path.sep).join("/");
            filesMap.set(rel, fs.readFileSync(full, "utf8"));
            if (filesMap.size >= 80) return;
          }
        } catch (_) {}
      }
    }
  };
  walk(projectDir, 0);
  if (filesMap.size === 0) return "";
  const h = crypto.createHash("sha256");
  for (const rel of Array.from(filesMap.keys()).sort()) {
    h.update(rel, "utf8");
    h.update(Buffer.from([0]));
    h.update(filesMap.get(rel) || "", "utf8");
    h.update(Buffer.from([0]));
  }
  return h.digest("hex").slice(0, 16);
}

function readRestorePointsFromDisk(projectDirHint = "", activeFileHint = "") {
  const rootDir = resolveRestorePointsRootDir();
  if (!rootDir || !fs.existsSync(rootDir)) {
    return { projectDir: "", projectName: "", restorePoints: [] };
  }
  const slmEngineRoot = resolveSlmRepoPath();
  const isEngineDir = (p) => {
    if (!p || !slmEngineRoot) return false;
    try {
      const rp = fs.realpathSync(p);
      const re = fs.realpathSync(slmEngineRoot);
      return rp === re || rp.startsWith(re + path.sep);
    } catch (_) {
      return false;
    }
  };

  let targetDir = "";
  if (activeFileHint && fs.existsSync(activeFileHint) && !isEngineDir(activeFileHint)) {
    const afDir = path.dirname(activeFileHint);
    if (
      [".slm_project_spec.json", "index.html", "engine.py", "server.py"].some((m) =>
        fs.existsSync(path.join(afDir, m))
      )
    ) {
      targetDir = afDir;
    }
  }
  if (!targetDir && projectDirHint && fs.existsSync(projectDirHint) && !isEngineDir(projectDirHint)) {
    targetDir = projectDirHint;
  }

  const readBucketPoints = (bucketDir, curHashByDir) => {
    const idxPath = path.join(bucketDir, "index.json");
    if (!fs.existsSync(idxPath)) return [];
    try {
      const raw = JSON.parse(fs.readFileSync(idxPath, "utf8"));
      if (!Array.isArray(raw)) return [];
      const out = [];
      for (const p of raw) {
        if (!p || !p.id || !fs.existsSync(path.join(bucketDir, `${p.id}.json`))) continue;
        const pDir = String(p.project_dir || "");
        if (!pDir || !fs.existsSync(pDir) || isEngineDir(pDir)) continue;
        if (!curHashByDir.has(pDir)) {
          curHashByDir.set(pDir, computeDirTreeHashFast(pDir));
        }
        const curH = curHashByDir.get(pDir) || "";
        out.push({
          ...p,
          is_current: Boolean(curH && p.tree_hash === curH),
        });
      }
      return out;
    } catch (_) {
      return [];
    }
  };

  const hashCache = new Map();
  if (targetDir && fs.existsSync(targetDir)) {
    try {
      const realP = fs.realpathSync(path.resolve(targetDir));
      const slug = path.basename(realP).replace(/[^A-Za-z0-9_-]+/g, "_").slice(0, 28) || "project";
      const digest = crypto.createHash("sha256").update(realP, "utf8").digest("hex").slice(0, 12);
      const exactBucket = path.join(rootDir, `${slug}_${digest}`);
      const pts = readBucketPoints(exactBucket, hashCache);
      if (pts.length > 0) {
        return {
          projectDir: realP,
          projectName: path.basename(realP),
          restorePoints: pts,
        };
      }
    } catch (_) {}
  }

  // Fallback: collect recent restore points across all saved external project buckets so points never disappear!
  let allPts = [];
  try {
    const subs = fs.readdirSync(rootDir);
    for (const sub of subs) {
      allPts = allPts.concat(readBucketPoints(path.join(rootDir, sub), hashCache));
    }
  } catch (_) {}
  allPts.sort((a, b) => Number(b.created_at || 0) - Number(a.created_at || 0));
  const trimmed = allPts.slice(0, 30);
  const dirs = new Set(trimmed.map((x) => String(x.project_dir || "")).filter(Boolean));
  const leadDir = trimmed.length > 0 ? String(trimmed[0].project_dir || "") : (targetDir || "");
  const leadName =
    dirs.size === 1 && leadDir
      ? path.basename(leadDir)
      : dirs.size > 1
        ? `${dirs.size} projects`
        : targetDir
          ? path.basename(targetDir)
          : "";
  return {
    projectDir: leadDir,
    projectName: leadName,
    restorePoints: trimmed,
  };
}

const BUILTIN_IDE_CPU_MODELS = [
  {
    id: "orchestrator",
    label: "SLM Orchestrator (Auto)",
    description: "Auto-routes each task across the best CPU model (Coder, Planner, SLMAgents-Text2SQL-R1-1.5B, SLMAgents-HSPNet)",
    size_label: "Auto",
    backend: "orchestrator",
    rel_check: "",
    custom: false,
  },
  {
    id: "qwen3.5-0.8b-gguf",
    label: "Qwen3.5-0.8B (Q8_0 GGUF · CPU)",
    description: "Ultra-fast ~40 tok/s lightweight CPU model for instant Web UIs, coding & Q&A",
    size_label: "774 MB",
    backend: "gguf",
    rel_check: path.join("gguf", "Qwen3.5-0.8B-Q8_0.gguf"),
    custom: false,
  },
  {
    id: "qwen2.5-coder-1.5b-onnx",
    label: "Qwen2.5-Coder-1.5B-Instruct (INT8 ONNX · CPU)",
    description: "Fast low-RAM quantized CPU coding, Web UI & unit-test model",
    size_label: "1.4 GB",
    backend: "onnx",
    rel_check: "qwen2.5-coder-1.5b-onnx",
    custom: false,
  },
  {
    id: "qwen2.5-coder-3b-onnx",
    label: "Qwen2.5-Coder-3B-Instruct (INT4 ONNX · CPU)",
    description: "Balanced multi-file CPU coding, refactoring & AST repair model",
    size_label: "1.9 GB",
    backend: "onnx",
    rel_check: "qwen2.5-coder-3b-onnx",
    custom: false,
  },
  {
    id: "qwen3-4b-gguf",
    label: "Qwen3-4B-Instruct-2507 (Q4_K_M GGUF · CPU)",
    description: "Strong local CPU architecture planning, reasoning & full-stack coding model",
    size_label: "2.5 GB",
    backend: "gguf",
    rel_check: path.join("gguf", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
    custom: false,
  },
  {
    id: "qwen3-8b-gguf",
    label: "Qwen3-8B (Q4_K_M GGUF · CPU)",
    description: "Deepest local CPU reasoning & complex codebase refactoring (8 GB+ RAM)",
    size_label: "4.9 GB",
    backend: "gguf",
    rel_check: path.join("gguf", "Qwen_Qwen3-8B-Q4_K_M.gguf"),
    custom: false,
  },
  {
    id: "slmagents-text2sql-r1-1.5b",
    label: "SLMAgents-Text2SQL-R1-1.5B (INT4 ONNX · CPU)",
    description: "Custom SLMAgents relational SQL synthesis & SQLite EXPLAIN verifier",
    size_label: "850 MB",
    backend: "onnx",
    rel_check: "qwen2.5_coder_text2sql_onnx",
    custom: false,
  },
  {
    id: "slmagents-hspnet",
    label: "SLMAgents-HSPNet (INT8 ONNX · CPU)",
    description: "Custom SLMAgents generation-free sentence-pointer RAG (slm-hspnet-sentence-pointer)",
    size_label: "353 MB",
    backend: "onnx_pointer",
    rel_check: "slm-hsp-nano-onnx",
    custom: false,
  },
];

function _dirHasWeightedOnnx(dirPath, minBytes = 5 * 1024 * 1024) {
  try {
    if (!dirPath || !fs.existsSync(dirPath) || !fs.statSync(dirPath).isDirectory()) return false;
    for (const f of fs.readdirSync(dirPath)) {
      if (f.endsWith(".onnx") || f.endsWith(".onnx_data") || f.endsWith(".data")) {
        const fp = path.join(dirPath, f);
        try {
          if (fs.statSync(fp).size > minBytes) return true;
        } catch (_) {}
      }
    }
  } catch (_) {}
  return false;
}

function checkModelInstalledOnDiskFast(modelsRoot, item) {
  if (!item || item.id === "orchestrator") return true;
  if (!modelsRoot || !fs.existsSync(modelsRoot)) return false;
  if (item.id === "slmagents-hspnet") {
    for (const d of ["slm-hsp-nano-onnx", "slm-hsp-wsp-concise-onnx", "slm-hsp-wsp-enterprise-onnx"]) {
      const fullD = path.join(modelsRoot, d);
      try {
        if (fs.existsSync(fullD) && fs.readdirSync(fullD).some((f) => f.endsWith(".onnx"))) {
          return true;
        }
      } catch (_) {}
    }
    return false;
  }
  const target = path.join(modelsRoot, item.rel_check || "");
  try {
    if (!fs.existsSync(target)) return false;
    const st = fs.statSync(target);
    if (st.isFile()) return st.size > 5 * 1024 * 1024;
    if (st.isDirectory()) {
      return _dirHasWeightedOnnx(target) || _dirHasWeightedOnnx(path.join(target, "onnx"));
    }
  } catch (_) {}
  return false;
}

function readIdeModelsFromDiskFast() {
  const repoRoot = resolveSlmRepoPath();
  const envModelsDir = (process.env.SLM_MODELS_DIR || "").trim();
  const candDirs = Array.from(
    new Set(
      [
        envModelsDir,
        repoRoot ? path.join(repoRoot, "models") : "",
        path.join(os.homedir(), ".slm_harness", "models"),
      ].filter(Boolean)
    )
  ).filter((d) => fs.existsSync(d));

  const out = BUILTIN_IDE_CPU_MODELS.map((m) => ({
    id: m.id,
    label: m.label,
    description: m.description,
    size_label: m.size_label,
    backend: m.backend,
    installed: m.id === "orchestrator" || candDirs.some((d) => checkModelInstalledOnDiskFast(d, m)),
    custom: false,
  }));

  const customPath = (process.env.SLM_IDE_CUSTOM_MODELS_FILE || "").trim()
    || path.join(os.homedir(), ".slm_harness", "ide_custom_models.json");
  try {
    if (fs.existsSync(customPath)) {
      const parsed = JSON.parse(fs.readFileSync(customPath, "utf8"));
      if (Array.isArray(parsed)) {
        for (const c of parsed) {
          if (c && c.id) {
            const lp = String(c.local_path || "");
            out.push({
              id: String(c.id),
              label: String(c.label || c.id),
              description: String(c.description || "Custom Hugging Face CPU model"),
              size_label: String(c.size_label || "CPU"),
              backend: String(c.backend || "gguf"),
              installed: Boolean(lp && fs.existsSync(lp)),
              custom: true,
            });
          }
        }
      }
    }
  } catch (_) {}
  return out;
}

function runDedicatedModelDownloadSubprocess(modelId, onProgress, cancellationToken) {
  return new Promise((resolve, reject) => {
    const repoRoot = resolveSlmRepoPath();
    if (!repoRoot || !fs.existsSync(path.join(repoRoot, "slm_harness"))) {
      resolve(null);
      return;
    }
    const pyBin = resolvePythonExecutable(repoRoot);
    const pyCode = [
      "import json, sys",
      "from slm_harness.runtime.ide_model_manager import select_or_download_cpu_model",
      "res = select_or_download_cpu_model(",
      "    model_id=sys.argv[1],",
      "    progress_callback=lambda m: print('[SLMAgents Progress] ' + str(m), file=sys.stderr, flush=True),",
      ")",
      "print('__SLM_MODEL_JSON__:' + json.dumps(res), flush=True)",
    ].join("\n");
    const env = { ...process.env, PYTHONPATH: repoRoot, PYTHONUNBUFFERED: "1" };
    const child = cp.spawn(pyBin, ["-u", "-c", pyCode, modelId], {
      cwd: repoRoot,
      env,
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdoutBuf = "";
    let stderrBuf = "";
    if (cancellationToken && typeof cancellationToken.onCancellationRequested === "function") {
      cancellationToken.onCancellationRequested(() => {
        try { child.kill(); } catch (_) {}
        reject(new Error("Model download cancelled by user."));
      });
    }
    child.stdout.on("data", (chunk) => {
      stdoutBuf += chunk.toString("utf8");
    });
    child.stderr.on("data", (chunk) => {
      const txt = chunk.toString("utf8");
      stderrBuf += txt;
      for (const ln of txt.split(/\r?\n/)) {
        const idx = ln.indexOf("[SLMAgents Progress]");
        if (idx !== -1 && typeof onProgress === "function") {
          onProgress(ln.slice(idx + "[SLMAgents Progress]".length).trim());
        }
      }
    });
    child.on("error", (err) => reject(err));
    child.on("close", () => {
      const marker = "__SLM_MODEL_JSON__:";
      const mIdx = stdoutBuf.lastIndexOf(marker);
      if (mIdx !== -1) {
        const jsonLine = stdoutBuf.slice(mIdx + marker.length).trim().split(/\r?\n/)[0];
        try {
          resolve(JSON.parse(jsonLine));
          return;
        } catch (_) {}
      }
      reject(new Error(stderrBuf.trim().slice(-300) || `Model download exited unexpectedly for '${modelId}'.`));
    });
  });
}

const MAX_STORED_SESSIONS = 50;
const MAX_MESSAGES_PER_SESSION = 120;

function resolveIdeSessionsFilePath() {
  const envOverride = (process.env.SLM_IDE_SESSIONS_FILE || "").trim();
  if (envOverride) {
    try {
      fs.mkdirSync(path.dirname(envOverride), { recursive: true });
    } catch (_) {}
    return envOverride;
  }
  const primaryDir = path.join(os.homedir(), ".slm_harness");
  try {
    fs.mkdirSync(primaryDir, { recursive: true });
    fs.accessSync(primaryDir, fs.constants.W_OK);
    return path.join(primaryDir, "ide_sessions.json");
  } catch (_) {
    const fallbackDir = path.join(os.tmpdir(), "slm_harness_ide");
    try {
      fs.mkdirSync(fallbackDir, { recursive: true });
    } catch (_) {}
    return path.join(fallbackDir, "ide_sessions.json");
  }
}

function generateSessionId() {
  return "vscode_chat_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 6);
}

function deriveSessionTitle(rawText, attachments) {
  const cleaned = String(rawText || "")
    .replace(/\s+/g, " ")
    .replace(/^`+|`+$/g, "")
    .trim();
  if (!cleaned) {
    if (Array.isArray(attachments) && attachments.length > 0) {
      const first = attachments[0];
      const name = typeof first === "string" ? path.basename(first) : (first && first.name) || "file";
      return `Attached ${name}`.slice(0, 52);
    }
    return "New Chat";
  }
  if (cleaned === "/test") return "Workspace Diagnostics & Tests";
  if (cleaned.startsWith("/gentests")) {
    const arg = cleaned.slice("/gentests".length).trim();
    return arg ? `Unit Tests: ${arg}`.slice(0, 52) : "Generate Unit Tests";
  }
  if (cleaned.startsWith("/fix")) {
    const arg = cleaned.slice("/fix".length).trim();
    return arg ? `Fix: ${arg}`.slice(0, 52) : "Diagnose & Auto-Fix Workspace";
  }
  if (cleaned.startsWith("/design")) {
    const arg = cleaned.slice("/design".length).trim();
    return arg ? `UI Design: ${arg}`.slice(0, 52) : "Polish Web UI Design";
  }
  if (cleaned.startsWith("/run")) {
    const arg = cleaned.slice("/run".length).trim();
    return arg ? `Run: ${arg}`.slice(0, 52) : "Run Application (.venv)";
  }
  if (cleaned.startsWith("/sql")) {
    const arg = cleaned.slice("/sql".length).trim();
    return arg ? `SQL: ${arg}`.slice(0, 52) : "SQL Verification";
  }
  return cleaned.length > 52 ? `${cleaned.slice(0, 49).trim()}...` : cleaned;
}

class SlmIdeSessionStore {
  constructor(filePath) {
    this.filePath = filePath || resolveIdeSessionsFilePath();
    this.state = {
      version: 1,
      activeSessionId: "",
      sessions: [],
    };
    this.load();
  }

  _newSessionObject(mode = "agent", selectedModel = "orchestrator") {
    const now = Date.now();
    return {
      id: generateSessionId(),
      title: "New Chat",
      createdAt: now,
      updatedAt: now,
      mode: mode === "plan" || mode === "ask" ? mode : "agent",
      selectedModel: selectedModel || "orchestrator",
      projectDir: "",
      messages: [],
    };
  }

  load() {
    try {
      if (fs.existsSync(this.filePath)) {
        const raw = fs.readFileSync(this.filePath, "utf8");
        const parsed = JSON.parse(raw);
        if (parsed && Array.isArray(parsed.sessions)) {
          this.state.sessions = parsed.sessions.filter((s) => s && typeof s.id === "string");
          this.state.activeSessionId = String(parsed.activeSessionId || "");
        }
      }
    } catch (_) {
      this.state.sessions = [];
      this.state.activeSessionId = "";
    }
    this._ensureValidActiveSession();
    return this.state;
  }

  _ensureValidActiveSession() {
    if (this.state.sessions.length === 0) {
      const fresh = this._newSessionObject();
      this.state.sessions.push(fresh);
      this.state.activeSessionId = fresh.id;
      this.save();
      return fresh;
    }
    let active = this.state.sessions.find((s) => s.id === this.state.activeSessionId);
    if (!active) {
      const sorted = this.state.sessions.slice().sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
      active = sorted[0];
      this.state.activeSessionId = active.id;
      this.save();
    }
    return active;
  }

  save() {
    try {
      fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
      if (this.state.sessions.length > MAX_STORED_SESSIONS) {
        this.state.sessions.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
        this.state.sessions = this.state.sessions.slice(0, MAX_STORED_SESSIONS);
      }
      const payload = JSON.stringify(this.state, null, 2);
      const tmpFile = `${this.filePath}.tmp.${process.pid}`;
      try {
        fs.writeFileSync(tmpFile, payload, "utf8");
        fs.renameSync(tmpFile, this.filePath);
      } catch (_) {
        fs.writeFileSync(this.filePath, payload, "utf8");
      }
    } catch (_) {}
  }

  getActiveSession() {
    return this._ensureValidActiveSession();
  }

  getSessionById(sessionId) {
    return this.state.sessions.find((s) => s.id === sessionId) || null;
  }

  getSummaries() {
    return this.state.sessions
      .slice()
      .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))
      .map((s) => ({
        id: s.id,
        title: s.title || "New Chat",
        createdAt: s.createdAt || 0,
        updatedAt: s.updatedAt || 0,
        mode: s.mode || "agent",
        selectedModel: s.selectedModel || "orchestrator",
        projectDir: s.projectDir || "",
        projectName: s.projectDir ? path.basename(s.projectDir) : "",
        messageCount: Array.isArray(s.messages) ? s.messages.length : 0,
      }));
  }

  startNewSession(mode = "agent", selectedModel = "orchestrator") {
    const current = this.getActiveSession();
    if (current && Array.isArray(current.messages) && current.messages.length === 0) {
      current.title = "New Chat";
      current.mode = mode === "plan" || mode === "ask" ? mode : "agent";
      current.selectedModel = selectedModel || current.selectedModel || "orchestrator";
      current.updatedAt = Date.now();
      this.save();
      return current;
    }
    this.state.sessions = this.state.sessions.filter(
      (s) => Array.isArray(s.messages) && s.messages.length > 0
    );
    const fresh = this._newSessionObject(mode, selectedModel);
    this.state.sessions.unshift(fresh);
    this.state.activeSessionId = fresh.id;
    this.save();
    return fresh;
  }

  switchSession(sessionId) {
    const target = this.getSessionById(sessionId);
    if (!target) {
      return null;
    }
    this.state.activeSessionId = target.id;
    this.save();
    return target;
  }

  deleteSession(sessionId) {
    this.state.sessions = this.state.sessions.filter((s) => s.id !== sessionId);
    const active = this._ensureValidActiveSession();
    this.save();
    return active;
  }

  updateSessionPrefs(sessionId, prefs = {}) {
    const target = this.getSessionById(sessionId) || this.getActiveSession();
    if (!target) return null;
    if (prefs.mode && (prefs.mode === "agent" || prefs.mode === "plan" || prefs.mode === "ask")) {
      target.mode = prefs.mode;
    }
    if (prefs.selectedModel) {
      target.selectedModel = String(prefs.selectedModel);
    }
    this.save();
    return target;
  }

  appendUserMessage(sessionId, { text = "", attachments = [], mode = "", selectedModel = "" } = {}) {
    const target = this.getSessionById(sessionId) || this.getActiveSession();
    if (!target) return null;
    if (!Array.isArray(target.messages)) {
      target.messages = [];
    }
    const cleanAtts = (Array.isArray(attachments) ? attachments : [])
      .map((item) => {
        if (!item) return null;
        if (typeof item === "string") {
          const ext = path.extname(item).toLowerCase();
          return {
            path: item,
            name: path.basename(item),
            kind: IMAGE_EXT_TO_MIME[ext] ? "image" : "file",
          };
        }
        return {
          path: String(item.path || ""),
          name: String(item.name || path.basename(String(item.path || "file"))),
          kind: item.kind === "image" ? "image" : "file",
        };
      })
      .filter((x) => x && (x.path || x.name));

    if (target.messages.length === 0 || !target.title || target.title === "New Chat") {
      target.title = deriveSessionTitle(text, cleanAtts);
    }
    if (mode && (mode === "agent" || mode === "plan" || mode === "ask")) {
      target.mode = mode;
    }
    if (selectedModel) {
      target.selectedModel = selectedModel;
    }
    target.messages.push({
      role: "user",
      text: String(text || ""),
      attachments: cleanAtts,
      timestamp: Date.now(),
    });
    if (target.messages.length > MAX_MESSAGES_PER_SESSION) {
      target.messages = target.messages.slice(-MAX_MESSAGES_PER_SESSION);
    }
    target.updatedAt = Date.now();
    this.save();
    return target;
  }

  appendAgentMessage(sessionId, { data = null, isError = false, mode = "" } = {}) {
    const target = this.getSessionById(sessionId) || this.getActiveSession();
    if (!target) return null;
    if (!Array.isArray(target.messages)) {
      target.messages = [];
    }
    if (!isError && data && typeof data === "object" && data.project_dir) {
      target.projectDir = String(data.project_dir);
    }
    target.messages.push({
      role: "agent",
      data,
      isError: Boolean(isError),
      mode: mode || target.mode || "agent",
      timestamp: Date.now(),
    });
    if (target.messages.length > MAX_MESSAGES_PER_SESSION) {
      target.messages = target.messages.slice(-MAX_MESSAGES_PER_SESSION);
    }
    target.updatedAt = Date.now();
    this.save();
    return target;
  }
}

class SlmStudioViewProvider {
  constructor(extensionUri, handlers, sessionStore) {
    this.extensionUri = extensionUri;
    this.handlers = handlers;
    this.sessionStore = sessionStore || new SlmIdeSessionStore();
    this.view = null;
    const active = this.sessionStore.getActiveSession();
    this.sessionId = active.id;
    this.mode = active.mode || "agent";
    this.selectedModel = active.selectedModel || "orchestrator";
    this._lastContextSignature = "";
  }

  sendSessionHydration() {
    const active = this.sessionStore.getActiveSession();
    this.sessionId = active.id;
    this.mode = active.mode || "agent";
    this.selectedModel = active.selectedModel || "orchestrator";
    this.postMessage({
      type: "hydrateSession",
      activeSession: active,
      sessions: this.sessionStore.getSummaries(),
    });
  }

  sendSessionsIndex() {
    const active = this.sessionStore.getActiveSession();
    this.postMessage({
      type: "sessionsUpdated",
      activeSessionId: active.id,
      activeSessionTitle: active.title || "New Chat",
      sessions: this.sessionStore.getSummaries(),
    });
  }

  resolveWebviewView(webviewView) {
    this.view = webviewView;
    this._lastContextSignature = "";
    webviewView.webview.options = {
      enableScripts: true,
    };

    webviewView.webview.onDidReceiveMessage(async (msg) => {
      if (!msg || !msg.type) {
        return;
      }
      if (msg.type === "ready") {
        this.sendSessionHydration();
        this.syncEditorContext(true);
        this.refreshModelCatalog();
        this.refreshRestorePoints();
        return;
      }
      if (msg.type === "refreshModels") {
        this.refreshModelCatalog();
        return;
      }
      if (msg.type === "listRestorePoints") {
        await this.refreshRestorePoints();
        return;
      }
      if (msg.type === "createRestorePoint") {
        await this.handleCreateRestorePoint(String(msg.label || ""));
        return;
      }
      if (msg.type === "restoreCheckpoint") {
        await this.handleRestoreCheckpoint(String(msg.checkpointId || ""), String(msg.projectDir || ""));
        return;
      }
      if (msg.type === "setMode" && msg.mode) {
        this.mode = msg.mode === "plan" || msg.mode === "ask" ? msg.mode : "agent";
        this.sessionStore.updateSessionPrefs(this.sessionId, { mode: this.mode });
        this.sendSessionsIndex();
        return;
      }
      if (msg.type === "selectModel" && msg.modelId) {
        await this.handleSelectModel(String(msg.modelId));
        return;
      }
      if (msg.type === "promptAddHfModel") {
        await this.handleAddHfModelPrompt();
        return;
      }
      if (msg.type === "reportIssue") {
        await this.handlers.reportIssue({
          defaultTitle: String(msg.defaultTitle || ""),
          errorContext: String(msg.errorContext || ""),
          lastPrompt: String(msg.lastPrompt || ""),
          mode: this.mode,
          selectedModel: this.selectedModel,
        });
        return;
      }
      if (msg.type === "previewApp" && (msg.htmlPath || msg.liveServerUrl)) {
        this.handlers.openLiveAppPreview(
          String(msg.htmlPath || ""),
          String(msg.title || "SLMAgents Live App"),
          String(msg.liveServerUrl || "")
        );
        return;
      }
      if (msg.type === "newChat") {
        this.sessionStore.startNewSession(this.mode, this.selectedModel);
        this.sendSessionHydration();
        this.refreshRestorePoints();
        return;
      }
      if (msg.type === "switchSession" && msg.sessionId) {
        const switched = this.sessionStore.switchSession(String(msg.sessionId));
        if (switched) {
          this.sendSessionHydration();
          this.refreshRestorePoints();
        }
        return;
      }
      if (msg.type === "deleteSession" && msg.sessionId) {
        this.sessionStore.deleteSession(String(msg.sessionId));
        this.sendSessionHydration();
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
      if (msg.type === "openDiff" && msg.afterPath) {
        this.handlers.openDiffInEditor(msg.beforePath || "", msg.afterPath, msg.relPath || "");
        return;
      }
      if (msg.type === "runPythonTerminal") {
        this.handlers.runPythonInTerminal({
          projectDir: String(msg.projectDir || ""),
          entryScript: String(msg.entryScript || "app.py"),
          terminalCmd: String(msg.terminalCmd || ""),
        });
        return;
      }
      if (msg.type === "openExternalUrl" && msg.url) {
        const rawUrl = String(msg.url || "").trim();
        if (/^https?:\/\//i.test(rawUrl) && vscode.env && typeof vscode.env.openExternal === "function" && vscode.Uri && typeof vscode.Uri.parse === "function") {
          await vscode.env.openExternal(vscode.Uri.parse(rawUrl));
        }
        return;
      }
      if (msg.type === "addFolderToWorkspace" && msg.folderPath) {
        this.handlers.addFolderToWorkspace(String(msg.folderPath));
        return;
      }
      if (msg.type === "revealFolder" && msg.folderPath) {
        this.handlers.revealFolderInOS(String(msg.folderPath));
        return;
      }
      if (msg.type === "pickAttachments") {
        if (typeof vscode.window.showOpenDialog === "function") {
          const picked = await vscode.window.showOpenDialog({
            canSelectMany: true,
            canSelectFiles: true,
            canSelectFolders: false,
            openLabel: "Attach to SLMAgents",
          });
          if (Array.isArray(picked) && picked.length > 0) {
            const items = picked.map((u) => buildAttachmentDescriptor(u.fsPath)).filter(Boolean);
            if (items.length > 0) {
              this.postMessage({ type: "attachmentsAdded", items });
            }
          }
        }
        return;
      }
      if (msg.type === "savePastedFile" && msg.dataBase64) {
        try {
          const desc = saveBase64Attachment(msg.name || "pasted_file", msg.dataBase64);
          if (desc) {
            this.postMessage({ type: "attachmentsAdded", items: [desc] });
          }
        } catch (err) {
          this.postMessage({ type: "error", message: `Failed to attach pasted file: ${err.message}` });
        }
        return;
      }
      if (msg.type === "attachUriList" && Array.isArray(msg.uris)) {
        const items = [];
        for (const rawU of msg.uris) {
          let cand = String(rawU || "").trim();
          if (!cand) continue;
          if (cand.startsWith("file://")) {
            try {
              cand = decodeURIComponent(new URL(cand).pathname);
              if (process.platform === "win32" && /^\/[A-Za-z]:/.test(cand)) {
                cand = cand.slice(1);
              }
            } catch (_) {}
          }
          const desc = buildAttachmentDescriptor(cand);
          if (desc) items.push(desc);
        }
        if (items.length > 0) {
          this.postMessage({ type: "attachmentsAdded", items });
        }
        return;
      }
      if (msg.type === "chat") {
        const text = String(msg.text || "").trim();
        const attPaths = Array.isArray(msg.attachments) ? msg.attachments.map(String).filter(Boolean) : [];
        if (!text && attPaths.length === 0) {
          return;
        }
        const turnSessionId = this.sessionId;
        const turnMode = msg.mode === "plan" || msg.mode === "ask" ? msg.mode : "agent";
        const turnModel = msg.selectedModel || this.selectedModel || "orchestrator";
        this.mode = turnMode;
        this.selectedModel = turnModel;
        this.sessionStore.appendUserMessage(turnSessionId, {
          text,
          attachments: attPaths,
          mode: turnMode,
          selectedModel: turnModel,
        });
        this.sendSessionsIndex();
        try {
          this.postMessage({ type: "busy" });
          const res = await this.handlers.chatTurn({
            message: text,
            mode: turnMode,
            selectedModel: turnModel,
            includeActiveFile: msg.includeActiveFile !== false,
            sessionId: turnSessionId,
            attachments: attPaths,
            activeProjectDir: this._activeProjectDirHint(),
          });
          this.sessionStore.appendAgentMessage(turnSessionId, {
            data: res,
            isError: false,
            mode: turnMode,
          });
          this.sendSessionsIndex();
          if (this.sessionId === turnSessionId) {
            this.postResult(res, "", { skipPersist: true });
          } else {
            this.postMessage({ type: "stopped" });
          }
        } catch (err) {
          if (err && err.cancelledByUser) {
            return;
          }
          const errMsg = err.message || String(err);
          this.sessionStore.appendAgentMessage(turnSessionId, {
            data: errMsg,
            isError: true,
            mode: turnMode,
          });
          this.sendSessionsIndex();
          if (this.sessionId === turnSessionId) {
            this.postMessage({ type: "error", message: errMsg });
          } else {
            this.postMessage({ type: "stopped" });
          }
        }
      }
    });

    webviewView.webview.html = this.getHtml();
    this.syncEditorContext(true);
  }

  async refreshModelCatalog() {
    // 1. Instant (<1ms) direct disk scan so all 8 CPU models appear immediately even while stdio-mcp is busy!
    try {
      const fastModels = readIdeModelsFromDiskFast();
      if (Array.isArray(fastModels) && fastModels.length > 0) {
        this.postMessage({
          type: "models",
          models: fastModels,
          selectedModel: this.selectedModel,
        });
      }
    } catch (_) {}

    if (activeClient && activeClient.pending && activeClient.pending.size > 0) {
      return;
    }
    try {
      const data = await this.handlers.listModels();
      if (data && Array.isArray(data.models)) {
        this.postMessage({
          type: "models",
          models: data.models,
          selectedModel: this.selectedModel,
        });
      }
    } catch (_) {}
  }

  _activeProjectDirHint() {
    const repoRoot = resolveSlmRepoPath();
    const edCtx = getActiveEditorContext();
    if (edCtx && edCtx.activeFile && fs.existsSync(edCtx.activeFile)) {
      let cur = path.dirname(path.resolve(edCtx.activeFile));
      if (!repoRoot || !cur.startsWith(path.resolve(repoRoot))) {
        for (let i = 0; i < 4; i++) {
          if (!cur || cur === path.dirname(cur)) break;
          const hasMarker = [".slm_project_spec.json", "server.py", "app.py", "main.py", "engine.py", "index.html"].some(
            (m) => fs.existsSync(path.join(cur, m))
          );
          if (hasMarker) {
            return cur;
          }
          cur = path.dirname(cur);
        }
      }
    }
    const active = this.sessionStore.getActiveSession();
    if (active && active.projectDir && fs.existsSync(active.projectDir)) {
      return String(active.projectDir);
    }
    const allSessions = this.sessionStore.state && Array.isArray(this.sessionStore.state.sessions) ? this.sessionStore.state.sessions : [];
    for (const s of allSessions) {
      if (s && s.projectDir && fs.existsSync(s.projectDir)) {
        return String(s.projectDir);
      }
    }
    return "";
  }

  async refreshRestorePoints() {
    const edCtx = getActiveEditorContext();
    const hintDir = this._activeProjectDirHint() || getWorkspaceRoot();
    // 1. Instant (<1ms) direct disk read so Restore Points are always visible immediately, even while CPU model is generating!
    try {
      const fastDisk = readRestorePointsFromDisk(hintDir, edCtx.activeFile);
      if (fastDisk && Array.isArray(fastDisk.restorePoints)) {
        this.postMessage({
          type: "restorePoints",
          projectDir: fastDisk.projectDir || "",
          projectName: fastDisk.projectName || "",
          restorePoints: fastDisk.restorePoints,
        });
        if (activeClient && activeClient.pending && activeClient.pending.size > 0) {
          return;
        }
      }
    } catch (_) {}
    // 2. When MCP client is idle, also sync via harness endpoint
    try {
      const data = await this.handlers.listRestorePoints(this.sessionId, this._activeProjectDirHint());
      if (data && Array.isArray(data.restore_points) && data.restore_points.length > 0) {
        this.postMessage({
          type: "restorePoints",
          projectDir: data.project_dir || "",
          projectName: data.project_name || "",
          restorePoints: data.restore_points,
        });
      }
    } catch (_) {}
  }

  async handleCreateRestorePoint(initialLabel) {
    let label = (initialLabel || "").trim();
    if (!label && typeof vscode.window.showInputBox === "function") {
      const entered = await vscode.window.showInputBox({
        title: "Save Code Restore Point",
        prompt: "Name this code checkpoint so you can restore back to it anytime",
        placeHolder: "e.g. Working UI before layout changes",
        ignoreFocusOut: true,
      });
      if (entered === undefined) {
        return;
      }
      label = String(entered || "").trim() || "Manual Restore Point";
    }
    try {
      this.postMessage({ type: "busy", label: "Saving code restore point..." });
      const res = await this.handlers.createRestorePoint(label || "Manual Restore Point", this.sessionId, this._activeProjectDirHint());
      this.postMessage({ type: "stopped" });
      if (!res || !res.ok) {
        this.postMessage({ type: "error", message: (res && res.error) || "Could not create code restore point." });
        return;
      }
      this.postMessage({
        type: "restorePoints",
        projectDir: res.project_dir || "",
        projectName: res.project_dir ? path.basename(res.project_dir) : "",
        restorePoints: res.restore_points || [],
      });
      if (typeof vscode.window.showInformationMessage === "function") {
        vscode.window.showInformationMessage(
          `SLMAgents: Saved restore point "${(res.checkpoint && res.checkpoint.label) || label}".`
        );
      }
    } catch (err) {
      this.postMessage({ type: "error", message: err.message || String(err) });
    }
  }

  async handleRestoreCheckpoint(checkpointId, explicitProjectDir = "") {
    try {
      this.postMessage({ type: "busy", label: "Restoring code from checkpoint..." });
      const targetProj = explicitProjectDir || this._activeProjectDirHint();
      const res = await this.handlers.restoreCheckpoint(checkpointId, this.sessionId, targetProj);
      if (!res || !res.ok) {
        this.postMessage({ type: "error", message: (res && res.error) || "Could not restore checkpoint." });
        return;
      }
      const cpLabel = (res.restored_checkpoint && res.restored_checkpoint.label) || checkpointId || "previous checkpoint";
      this.postResult(res, `Restore checkpoint: ${cpLabel}`);
      if (Array.isArray(res.restore_points)) {
        this.postMessage({
          type: "restorePoints",
          projectDir: res.project_dir || "",
          projectName: res.project_dir ? path.basename(res.project_dir) : "",
          restorePoints: res.restore_points,
        });
      }
    } catch (err) {
      this.postMessage({ type: "error", message: err.message || String(err) });
    }
  }

  async triggerAutoFixFromPreview(runtimeErrorText, htmlPath) {
    const prompt = `Fix runtime error in Live App Preview (${path.basename(htmlPath || "index.html")}): ${runtimeErrorText}`;
    const turnSessionId = this.sessionId;
    this.mode = "agent";
    this.sessionStore.appendUserMessage(turnSessionId, {
      text: prompt,
      attachments: [],
      mode: "agent",
      selectedModel: this.selectedModel,
    });
    this.sendSessionHydration();
    try {
      this.postMessage({ type: "busy", label: "Fixing Live App Preview runtime error..." });
      const res = await this.handlers.chatTurn({
        message: prompt,
        mode: "agent",
        selectedModel: this.selectedModel || "orchestrator",
        includeActiveFile: true,
        sessionId: turnSessionId,
        attachments: [],
      });
      this.postResult(res);
    } catch (err) {
      this.postMessage({ type: "error", message: err.message || String(err) });
    }
  }

  async handleSelectModel(modelId) {
    const cleanId = String(modelId || "orchestrator").trim() || "orchestrator";
    const diskModels = readIdeModelsFromDiskFast();
    const targetMeta = diskModels.find((m) => m.id === cleanId);

    // 1. Instant (<1ms) zero-RPC switch for Orchestrator or any model already installed on disk!
    if (cleanId === "orchestrator" || (targetMeta && targetMeta.installed)) {
      this.selectedModel = cleanId;
      this.sessionStore.updateSessionPrefs(this.sessionId, { selectedModel: this.selectedModel });
      this.postMessage({
        type: "models",
        models: diskModels,
        selectedModel: this.selectedModel,
      });
      return;
    }

    // 2. Non-blocking download in a dedicated background process (never blocked behind active stdio-mcp turns!)
    const displayLabel = (targetMeta && targetMeta.label) || cleanId;
    const runDownload = async (progressReporter, cancelTok) => {
      let res = null;
      const mcpBusy = Boolean(activeClient && activeClient.pending && activeClient.pending.size > 0);
      if (mcpBusy || (vscode.window && typeof vscode.window.withProgress === "function")) {
        res = await runDedicatedModelDownloadSubprocess(
          cleanId,
          (line) => {
            if (progressReporter && typeof progressReporter.report === "function") {
              progressReporter.report({ message: line });
            }
          },
          cancelTok
        );
      }
      if (!res) {
        res = await this.handlers.selectOrDownloadModel(cleanId);
      }
      return res;
    };

    try {
      let res = null;
      if (vscode.window && typeof vscode.window.withProgress === "function" && vscode.ProgressLocation) {
        res = await vscode.window.withProgress(
          {
            location: vscode.ProgressLocation.Notification,
            title: `SLMAgents: Downloading ${displayLabel}`,
            cancellable: true,
          },
          (progress, token) => runDownload(progress, token)
        );
      } else {
        res = await this.handlers.selectOrDownloadModel(cleanId);
      }

      if (!res || !res.ok) {
        const failMsg = (res && res.error) || `Could not download '${displayLabel}'.`;
        if (typeof vscode.window.showWarningMessage === "function") {
          vscode.window.showWarningMessage(`SLMAgents: ${failMsg}`);
        } else {
          this.postMessage({ type: "error", message: failMsg });
        }
        return;
      }

      this.selectedModel = res.selected_model || cleanId;
      this.sessionStore.updateSessionPrefs(this.sessionId, { selectedModel: this.selectedModel });
      this.postMessage({
        type: "models",
        models: res.models || readIdeModelsFromDiskFast(),
        selectedModel: this.selectedModel,
      });
      if (res.downloaded_now && typeof vscode.window.showInformationMessage === "function") {
        vscode.window.showInformationMessage(`SLMAgents: Downloaded and switched to ${res.label || displayLabel}.`);
      }
    } catch (err) {
      const errMsg = err.message || String(err);
      if (typeof vscode.window.showWarningMessage === "function") {
        vscode.window.showWarningMessage(`SLMAgents: ${errMsg}`);
      }
    }
  }

  async handleAddHfModelPrompt() {
    const hfUrl = await vscode.window.showInputBox({
      title: "Add CPU-Compatible Model from Hugging Face",
      prompt: "Paste a Hugging Face GGUF or ONNX model URL (or owner/repo)",
      placeHolder: "e.g. https://huggingface.co/slmagents/SLMAgents-Text2SQL-R1-1.5B-GGUF or owner/model-GGUF",
      ignoreFocusOut: true,
    });
    if (!hfUrl || !hfUrl.trim()) {
      return;
    }
    try {
      this.postMessage({ type: "busy", label: `Downloading & registering ${hfUrl.trim()} for CPU...` });
      const res = await this.handlers.addHuggingFaceModel(hfUrl.trim());
      if (!res || !res.ok) {
        this.postMessage({ type: "error", message: (res && res.error) || "Failed to add Hugging Face CPU model." });
        return;
      }
      this.selectedModel = res.selected_model;
      this.sessionStore.updateSessionPrefs(this.sessionId, { selectedModel: this.selectedModel });
      this.postMessage({
        type: "models",
        models: res.models || [],
        selectedModel: this.selectedModel,
      });
      this.postResult({
        ok: true,
        model_label: res.label,
        reply: `Downloaded and switched to **${res.label}** (` + "`" + hfUrl.trim() + "`" + `). All prompts will now run locally on CPU using this model.`,
      });
    } catch (err) {
      this.postMessage({ type: "error", message: err.message || String(err) });
    }
  }

  syncEditorContext(force = false) {
    const ctx = getActiveEditorContext();
    const activeProj = this._activeProjectDirHint();
    const ws = activeProj || getWorkspaceRoot();
    const hasSelection = Boolean(ctx.selectedText);
    const workspaceName = ws ? path.basename(ws) : "";
    const sig = `${ctx.activeFile}|${hasSelection ? 1 : 0}|${workspaceName}`;
    if (!force && sig === this._lastContextSignature) {
      return;
    }
    this._lastContextSignature = sig;
    this.postMessage({
      type: "context",
      activeFile: ctx.activeFile,
      activeBase: ctx.activeBase,
      hasSelection,
      workspaceName,
    });
  }

  postMessage(payload) {
    if (this.view && this.view.webview) {
      this.view.webview.postMessage(payload);
    }
  }

  postResult(result, userEcho, opts = {}) {
    if (!opts.skipPersist) {
      if (userEcho) {
        this.sessionStore.appendUserMessage(this.sessionId, {
          text: userEcho,
          attachments: [],
          mode: this.mode,
          selectedModel: this.selectedModel,
        });
      }
      this.sessionStore.appendAgentMessage(this.sessionId, {
        data: result,
        isError: false,
        mode: this.mode,
      });
      this.sendSessionsIndex();
    }
    if (result && Array.isArray(result.restore_points)) {
      this.postMessage({
        type: "restorePoints",
        projectDir: result.project_dir || "",
        projectName: result.project_dir ? path.basename(result.project_dir) : "",
        restorePoints: result.restore_points,
      });
    }
    if (result && result.project_dir) {
      this.syncEditorContext(true);
    }
    this.postMessage({ type: "result", data: result, userEcho: userEcho || "" });
  }

  getHtml() {
    return fs.readFileSync(path.join(__dirname, "webview.html"), "utf8");
  }
}

let activeClient = null;
let livePreviewPanel = null;
let livePreviewHtmlPath = "";

function buildInstrumentedPreviewHtml(rawHtml, htmlPath, liveServerUrl) {
  if (liveServerUrl) {
    const safeUrl = String(liveServerUrl).replace(/\x22/g, "&quot;");
    return `<!DOCTYPE html><html><head><meta charset="UTF-8"><style>
      html,body{margin:0;padding:0;height:100vh;overflow:hidden;background:#0f172a;font-family:-apple-system,sans-serif;}
      .bar{height:30px;background:#1e293b;color:#cbd5e1;font-size:11.5px;display:flex;align-items:center;justify-content:space-between;padding:0 10px;border-bottom:1px solid rgba(255,255,255,0.1);}
      .btn{background:#334155;color:#f8fafc;border:1px solid rgba(255,255,255,0.14);border-radius:4px;padding:2px 8px;font-size:11px;cursor:pointer;}
      iframe{width:100%;height:calc(100vh - 30px);border:none;background:#fff;}
    </style></head><body>
      <div class="bar"><span>SLMAgents Live Server · ${safeUrl}</span><button class="btn" onclick="document.getElementById('f').src='${safeUrl}?_t='+Date.now()">Reload</button></div>
      <iframe id="f" src="${safeUrl}"></iframe>
    </body></html>`;
  }
  const bridgeScript = `<script>
(function(){
  var vscodeApi = (typeof acquireVsCodeApi === 'function') ? acquireVsCodeApi() : null;
  var banner = null;
  function showRuntimeErr(msg) {
    if (!msg) return;
    if (!banner) {
      banner = document.createElement('div');
      banner.style.cssText = 'position:fixed;bottom:12px;right:12px;left:12px;z-index:999999;background:#1e293b;color:#f8fafc;border:1px solid #ef4444;border-radius:8px;padding:8px 11px;font:12px/1.4 -apple-system,BlinkMacSystemFont,sans-serif;display:flex;align-items:center;justify-content:space-between;gap:10px;box-shadow:0 8px 24px rgba(0,0,0,0.35);';
      document.body.appendChild(banner);
    }
    banner.innerHTML = '';
    var txt = document.createElement('span');
    txt.textContent = 'Runtime Error: ' + msg;
    txt.style.cssText = 'color:#fca5a5;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;';
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = 'Auto-Fix in SLMAgents';
    btn.style.cssText = 'background:#2563eb;color:#fff;border:none;border-radius:5px;padding:4px 9px;font-size:11px;font-weight:600;cursor:pointer;flex-shrink:0;';
    btn.onclick = function() {
      if (vscodeApi) vscodeApi.postMessage({ type: 'previewRuntimeError', error: msg });
      btn.textContent = 'Fixing...';
    };
    banner.appendChild(txt);
    banner.appendChild(btn);
  }
  window.addEventListener('error', function(e) {
    showRuntimeErr((e && e.message) ? (e.message + (e.lineno ? ' (line ' + e.lineno + ')' : '')) : 'Uncaught script error');
  });
  window.addEventListener('unhandledrejection', function(e) {
    var r = e && e.reason;
    showRuntimeErr(r && r.message ? r.message : String(r || 'Unhandled Promise rejection'));
  });
})();
</script>`;
  const src = String(rawHtml || "");
  if (/<head\b[^>]*>/i.test(src)) {
    return src.replace(/<head\b[^>]*>/i, (m) => m + bridgeScript);
  }
  return bridgeScript + src;
}

function openAppHtmlInWebviewPanel(htmlPath, title, onRuntimeError, liveServerUrl = "", revealPanel = true) {
  if (!liveServerUrl && (!htmlPath || !fs.existsSync(htmlPath))) {
    return;
  }
  const rawHtml = (!liveServerUrl && htmlPath && fs.existsSync(htmlPath)) ? fs.readFileSync(htmlPath, "utf8") : "";
  const htmlContent = buildInstrumentedPreviewHtml(rawHtml, htmlPath, liveServerUrl);
  livePreviewHtmlPath = htmlPath || "";
  const col = (vscode.ViewColumn && (vscode.ViewColumn.Beside || vscode.ViewColumn.Two || vscode.ViewColumn.One)) || 1;
  if (livePreviewPanel) {
    try {
      livePreviewPanel.title = title || "SLMAgents Live App";
      livePreviewPanel.webview.html = htmlContent;
      if (revealPanel) {
        livePreviewPanel.reveal(col, true);
      }
      return;
    } catch (_) {
      livePreviewPanel = null;
    }
  }
  if (typeof vscode.window.createWebviewPanel === "function") {
    livePreviewPanel = vscode.window.createWebviewPanel(
      "slmagentsLiveAppPreview",
      title || "SLMAgents Live App",
      col,
      {
        enableScripts: true,
        retainContextWhenHidden: true,
      }
    );
    livePreviewPanel.webview.html = htmlContent;
    if (livePreviewPanel.webview && typeof livePreviewPanel.webview.onDidReceiveMessage === "function") {
      livePreviewPanel.webview.onDidReceiveMessage((m) => {
        if (m && m.type === "previewRuntimeError" && m.error && typeof onRuntimeError === "function") {
          onRuntimeError(String(m.error), livePreviewHtmlPath);
        }
      });
    }
    livePreviewPanel.onDidDispose(() => {
      livePreviewPanel = null;
      livePreviewHtmlPath = "";
    });
  }
}

function activate(context) {
  const output = vscode.window.createOutputChannel("SLMAgents");
  const diagnostics = vscode.languages.createDiagnosticCollection("slmagents");
  let studioProvider = null;
  let pythonAppTerminal = null;

  const client = new SlmHarnessClient(
    output,
    (progressLine) => {
      if (studioProvider) {
        studioProvider.postMessage({ type: "progress", text: progressLine });
      }
    },
    (thoughtEvent) => {
      if (studioProvider) {
        studioProvider.postMessage({ type: "thoughtEvent", event: thoughtEvent });
      }
    }
  );
  activeClient = client;

  const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  statusBar.text = "$(pulse) SLMAgents CPU";
  statusBar.tooltip = "SLMAgents Pure-CPU Coding Agent — Click to run workspace diagnostics";
  statusBar.command = "slmagents.testWorkspace";
  statusBar.show();

  const handlers = {
    cancelActive() {
      client.cancelActiveRun();
      statusBar.text = "$(pulse) SLMAgents CPU";
    },

    openLiveAppPreview(htmlPath, title, liveServerUrl = "") {
      openAppHtmlInWebviewPanel(
        htmlPath,
        title,
        (errText, hPath) => {
          if (studioProvider) {
            studioProvider.triggerAutoFixFromPreview(errText, hPath);
          }
        },
        liveServerUrl,
        true
      );
    },

    async openFileInEditor(filePath, preserveFocus = false) {
      if (filePath && fs.existsSync(filePath)) {
        const doc = await vscode.workspace.openTextDocument(vscode.Uri.file(filePath));
        const colOne = (vscode.ViewColumn && vscode.ViewColumn.One) || 1;
        await vscode.window.showTextDocument(doc, {
          viewColumn: colOne,
          preview: false,
          preserveFocus: Boolean(preserveFocus),
        });
      }
    },

    async openDiffInEditor(beforePath, afterPath, relPath) {
      if (!afterPath || !fs.existsSync(afterPath)) {
        return;
      }
      if (beforePath && fs.existsSync(beforePath) && vscode.commands && typeof vscode.commands.executeCommand === "function") {
        const title = `${relPath || path.basename(afterPath)} (Before ↔ SLMAgents Fix)`;
        await vscode.commands.executeCommand(
          "vscode.diff",
          vscode.Uri.file(beforePath),
          vscode.Uri.file(afterPath),
          title
        );
      } else {
        await handlers.openFileInEditor(afterPath, false);
      }
    },

    addFolderToWorkspace(folderPath) {
      if (!folderPath || !fs.existsSync(folderPath)) {
        return;
      }
      const uri = vscode.Uri.file(folderPath);
      const existing = vscode.workspace.workspaceFolders || [];
      const alreadyAdded = existing.some((f) => f.uri && f.uri.fsPath === folderPath);
      if (!alreadyAdded && typeof vscode.workspace.updateWorkspaceFolders === "function") {
        vscode.workspace.updateWorkspaceFolders(existing.length, 0, {
          uri,
          name: path.basename(folderPath),
        });
      }
      if (vscode.commands && typeof vscode.commands.executeCommand === "function") {
        vscode.commands.executeCommand("workbench.view.explorer").catch(() => {});
      }
    },

    revealFolderInOS(folderPath) {
      if (!folderPath || !fs.existsSync(folderPath)) {
        return;
      }
      const uri = vscode.Uri.file(folderPath);
      if (vscode.commands && typeof vscode.commands.executeCommand === "function") {
        vscode.commands.executeCommand("revealFileInOS", uri).catch(() => {});
      }
    },

    runPythonInTerminal({ projectDir = "", entryScript = "app.py", terminalCmd = "" } = {}) {
      const targetDir =
        (projectDir && fs.existsSync(projectDir) && projectDir) ||
        (studioProvider && studioProvider._activeProjectDirHint()) ||
        getWorkspaceRoot();
      if (!targetDir || !fs.existsSync(targetDir)) {
        if (typeof vscode.window.showWarningMessage === "function") {
          vscode.window.showWarningMessage("SLMAgents: Open or build a Python project folder first.");
        }
        return { ok: false };
      }
      const scriptRel = String(entryScript || "app.py").trim() || "app.py";
      const runLine =
        process.platform === "win32"
          ? `if exist .venv\\Scripts\\activate.bat (.venv\\Scripts\\activate.bat && python "${scriptRel}") else (python "${scriptRel}")`
          : `if [ -f .venv/bin/activate ]; then source .venv/bin/activate && python "${scriptRel}"; else python3 "${scriptRel}"; fi`;
      if (vscode.window && typeof vscode.window.createTerminal === "function") {
        if (!pythonAppTerminal || pythonAppTerminal.exitStatus !== undefined) {
          pythonAppTerminal = vscode.window.createTerminal({
            name: "SLMAgents Python (.venv)",
            cwd: targetDir,
          });
        } else {
          // Send Ctrl+C first so any previously running dev server in this terminal stops cleanly before restarting
          pythonAppTerminal.sendText("\x03", false);
          pythonAppTerminal.sendText(`cd "${targetDir}"`, true);
        }
        pythonAppTerminal.show(true);
        pythonAppTerminal.sendText(runLine, true);
        return { ok: true, projectDir: targetDir, entryScript: scriptRel, command: runLine };
      }
      return { ok: false, projectDir: targetDir, entryScript: scriptRel, command: terminalCmd || runLine };
    },

    async listModels() {
      return await client.invoke("/api/ide/models", {}, 2000, 30000);
    },

    async selectOrDownloadModel(modelId) {
      statusBar.text = "$(cloud-download) SLMAgents Model...";
      try {
        return await client.invoke("/api/ide/models/select", { model_id: modelId }, 2500, 900000);
      } finally {
        statusBar.text = "$(pulse) SLMAgents CPU";
      }
    },

    async addHuggingFaceModel(hfUrl) {
      statusBar.text = "$(cloud-download) SLMAgents HF Download...";
      try {
        return await client.invoke("/api/ide/models/add-hf", { hf_url: hfUrl }, 2500, 900000);
      } finally {
        statusBar.text = "$(pulse) SLMAgents CPU";
      }
    },

    async listRestorePoints(sessionId = "", projectDir = "") {
      const edCtx = getActiveEditorContext();
      const wsRoot = projectDir || getWorkspaceRoot();
      return await client.invoke(
        "/api/ide/restore-points",
        {
          project_dir: wsRoot,
          active_file: edCtx.activeFile,
          session_id: sessionId,
        },
        2000,
        15000
      );
    },

    async createRestorePoint(label = "Manual Restore Point", sessionId = "", projectDir = "") {
      const edCtx = getActiveEditorContext();
      const wsRoot = projectDir || getWorkspaceRoot();
      return await client.invoke(
        "/api/ide/restore-points/create",
        {
          project_dir: wsRoot,
          active_file: edCtx.activeFile,
          session_id: sessionId,
          label,
        },
        2000,
        15000
      );
    },

    async restoreCheckpoint(checkpointId = "", sessionId = "", projectDir = "") {
      const edCtx = getActiveEditorContext();
      const wsRoot = projectDir || getWorkspaceRoot();
      statusBar.text = "$(history) SLMAgents Restoring...";
      try {
        const res = await client.invoke(
          "/api/ide/restore-points/restore",
          {
            project_dir: wsRoot,
            active_file: edCtx.activeFile,
            session_id: sessionId,
            checkpoint_id: checkpointId,
          },
          2500,
          30000
        );
        if (res && res.ok) {
          applyDiagnosticsToProblemsPanel(diagnostics, res.project_dir || wsRoot, res.diagnostics || []);
          if (res.primary_file && fs.existsSync(res.primary_file)) {
            await handlers.openFileInEditor(res.primary_file, true);
          }
          if (
            (res.live_server_url || (res.entry_html && fs.existsSync(res.entry_html))) &&
            (livePreviewPanel || res.auto_open_preview)
          ) {
            handlers.openLiveAppPreview(
              res.entry_html || "",
              (res.restored_checkpoint && res.restored_checkpoint.project_name) || "SLMAgents Live App",
              res.live_server_url || ""
            );
          }
          if (typeof vscode.window.showInformationMessage === "function") {
            const lbl = (res.restored_checkpoint && res.restored_checkpoint.label) || "restore point";
            vscode.window.showInformationMessage(`SLMAgents restored code to "${lbl}".`);
          }
        }
        return res;
      } finally {
        statusBar.text = "$(pulse) SLMAgents CPU";
      }
    },

    async chatTurn({
      message,
      mode = "agent",
      selectedModel = "orchestrator",
      includeActiveFile = true,
      sessionId = "vscode_agent_session",
      attachments = [],
      activeProjectDir = "",
    }) {
      const edCtx = includeActiveFile ? getActiveEditorContext() : { activeFile: "", selectedText: "" };
      const cfg = vscode.workspace.getConfiguration("slmagents");
      const customProjRoot = (cfg.get("projectsDirectory") || "").trim();
      const wsRoot = customProjRoot || activeProjectDir || getWorkspaceRoot();
      statusBar.text = "$(sync~spin) SLMAgents Working...";
      try {
        const res = await client.invoke(
          "/api/ide/chat",
          {
            message,
            session_id: sessionId,
            mode,
            selected_model: selectedModel,
            workspace_dir: wsRoot,
            active_file: edCtx.activeFile,
            selected_text: edCtx.selectedText,
            prefer_local_folder: true,
            attachments: Array.isArray(attachments) ? attachments : [],
          },
          2500,
          900000
        );
        if (Array.isArray(res.diagnostics)) {
          applyDiagnosticsToProblemsPanel(diagnostics, res.project_dir || wsRoot, res.diagnostics);
        }
        if (res.action === "generate_tests" && res.ok && res.test_file && fs.existsSync(res.test_file)) {
          await handlers.openFileInEditor(res.test_file);
        } else if (mode === "agent" && res.primary_file && fs.existsSync(res.primary_file)) {
          // If no workspace folder is open in VS Code yet, mount the newly created project folder in Explorer
          const openFolders = vscode.workspace.workspaceFolders || [];
          if (openFolders.length === 0 && res.project_dir && fs.existsSync(res.project_dir)) {
            handlers.addFolderToWorkspace(res.project_dir);
          }
          await handlers.openFileInEditor(res.primary_file, true);
        }
        const shouldOpenOrRefreshPreview = Boolean(
          (res.live_server_url || (res.entry_html && fs.existsSync(res.entry_html))) &&
          (res.auto_open_preview || Boolean(livePreviewPanel))
        );
        if (shouldOpenOrRefreshPreview) {
          handlers.openLiveAppPreview(
            res.entry_html || "",
            res.project_name || "SLMAgents Live App",
            res.live_server_url || ""
          );
        }
        if (res.auto_run_terminal && res.project_dir && fs.existsSync(res.project_dir)) {
          handlers.runPythonInTerminal({
            projectDir: res.project_dir,
            entryScript: res.entry_script || "app.py",
            terminalCmd: res.terminal_cmd || "",
          });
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
          2500,
          900000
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
          2500,
          60000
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
          2500,
          90000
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
          2500,
          120000
        );
        applyDiagnosticsToProblemsPanel(diagnostics, res.project_dir || targetPath, res.diagnostics || []);
        if (res.primary_file && fs.existsSync(res.primary_file)) {
          await handlers.openFileInEditor(res.primary_file, true);
        }
        if (res.auto_open_preview && (res.live_server_url || (res.entry_html && fs.existsSync(res.entry_html)))) {
          handlers.openLiveAppPreview(res.entry_html || "", "SLMAgents Live App", res.live_server_url || "");
        }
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
        2500,
        60000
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
        2500,
        120000
      );
      if (studioProvider) {
        studioProvider.postResult(res, query);
      }
      return res;
    },

    async reportIssue(prefill = {}) {
      const modeVal = String(prefill.mode || (studioProvider && studioProvider.mode) || "agent");
      const modelVal = String(prefill.selectedModel || (studioProvider && studioProvider.selectedModel) || "orchestrator");

      let title = prefill.title !== undefined ? String(prefill.title || "").trim() : "";
      if (!title && typeof vscode.window.showInputBox === "function") {
        const enteredTitle = await vscode.window.showInputBox({
          title: "Report SLMAgents Issue on GitHub (1/2)",
          prompt: "Short summary of the issue in simple English",
          value: sanitizeIssueContext(prefill.defaultTitle || "", 100),
          placeHolder: "e.g. Loan calculator opens regular keypad instead of loan form",
          ignoreFocusOut: true,
        });
        if (!enteredTitle || !String(enteredTitle).trim()) {
          return { ok: false, cancelled: true };
        }
        title = String(enteredTitle).trim();
      }
      if (!title) {
        return { ok: false, cancelled: true };
      }

      let description = prefill.description !== undefined ? String(prefill.description || "").trim() : "";
      if (prefill.description === undefined && typeof vscode.window.showInputBox === "function") {
        const enteredDesc = await vscode.window.showInputBox({
          title: "Report SLMAgents Issue on GitHub (2/2)",
          prompt: "Describe what happened in simple English (you will be asked to sign in to GitHub next)",
          placeHolder: "e.g. Asked to build a loan calculator in Agent mode, but preview opened a 0-9 calculator",
          ignoreFocusOut: true,
        });
        if (enteredDesc === undefined) {
          return { ok: false, cancelled: true };
        }
        description = String(enteredDesc || "").trim();
      }

      const bodyParts = [description || title];
      const cleanPrompt = sanitizeIssueContext(prefill.lastPrompt || "", 350);
      if (cleanPrompt) {
        bodyParts.push(`Prompt used: "${cleanPrompt}"`);
      }
      const cleanErr = sanitizeIssueContext(prefill.errorContext || "", 1200);
      if (cleanErr) {
        bodyParts.push(`Details:\n\`\`\`text\n${cleanErr}\n\`\`\``);
      }
      bodyParts.push(
        `Environment: SLMAgents IDE Plugin v${EXTENSION_VERSION} (${process.platform} ${process.arch}, mode: ${modeVal}, model: ${modelVal})`
      );
      const issueBody = bodyParts.join("\n\n");
      const labels = ["bug", "vscode"];
      const browserUrl = buildGitHubNewIssueBrowserUrl({
        repo: GITHUB_ISSUES_REPO,
        title,
        body: issueBody,
        labels,
      });

      const openInBrowserWithLoginPrompt = async (noteText) => {
        if (vscode.env && typeof vscode.env.openExternal === "function" && vscode.Uri && typeof vscode.Uri.parse === "function") {
          await vscode.env.openExternal(vscode.Uri.parse(browserUrl));
        }
        if (studioProvider) {
          studioProvider.postResult({
            ok: true,
            model_label: "GitHub Issue Reporter",
            reply:
              noteText ||
              `Opened GitHub in your browser to sign in and submit **"${title}"** to \`${GITHUB_ISSUES_REPO}\`.`,
          });
        }
        return { ok: true, method: "browser", url: browserUrl, title };
      };

      const hasVsCodeGitHubAuth = Boolean(
        vscode.authentication && typeof vscode.authentication.getSession === "function"
      );
      if (!hasVsCodeGitHubAuth) {
        if (typeof vscode.window.showInformationMessage === "function") {
          const choice = await vscode.window.showInformationMessage(
            "Please sign in to GitHub in your browser to post this issue to SLMAgents.",
            { modal: true },
            "Sign in & Post on GitHub"
          );
          if (!choice) {
            return { ok: false, cancelled: true };
          }
        }
        return await openInBrowserWithLoginPrompt();
      }

      let session = null;
      try {
        session = await vscode.authentication.getSession("github", ["public_repo"], { createIfNone: false });
      } catch (_) {
        session = null;
      }

      if (!session) {
        let loginChoice = "Sign in with GitHub & Post";
        if (typeof vscode.window.showInformationMessage === "function") {
          const picked = await vscode.window.showInformationMessage(
            "Sign in to GitHub to post your issue directly to SLMAgents.",
            { modal: true },
            "Sign in with GitHub & Post",
            "Sign in via Browser"
          );
          if (!picked) {
            return { ok: false, cancelled: true };
          }
          loginChoice = picked;
        }
        if (loginChoice === "Sign in via Browser") {
          return await openInBrowserWithLoginPrompt();
        }
        try {
          session = await vscode.authentication.getSession("github", ["public_repo"], { createIfNone: true });
        } catch (authErr) {
          if (typeof vscode.window.showWarningMessage === "function") {
            const fb = await vscode.window.showWarningMessage(
              `GitHub sign-in was not completed (${authErr.message || authErr}). Open in browser instead?`,
              "Sign in via Browser"
            );
            if (fb === "Sign in via Browser") {
              return await openInBrowserWithLoginPrompt();
            }
          }
          return { ok: false, cancelled: true, error: authErr.message || String(authErr) };
        }
      }

      if (!session || !session.accessToken) {
        return await openInBrowserWithLoginPrompt();
      }

      statusBar.text = "$(sync~spin) SLMAgents Posting Issue...";
      try {
        const postFn = typeof prefill._postApiOverride === "function" ? prefill._postApiOverride : postGitHubIssueApi;
        const created = await postFn({
          token: session.accessToken,
          repo: GITHUB_ISSUES_REPO,
          title,
          body: issueBody,
          labels,
        });
        const accountName = (session.account && session.account.label) || "GitHub user";
        if (studioProvider) {
          studioProvider.postResult({
            ok: true,
            model_label: "GitHub Issue Reporter",
            reply: `Submitted GitHub Issue **#${created.number}** (${created.title}) as **@${accountName}**:\n${created.html_url}`,
          });
        }
        if (typeof vscode.window.showInformationMessage === "function") {
          const action = await vscode.window.showInformationMessage(
            `SLMAgents: Issue #${created.number} posted to GitHub as @${accountName}.`,
            "Open on GitHub"
          );
          if (
            action === "Open on GitHub" &&
            vscode.env &&
            typeof vscode.env.openExternal === "function" &&
            vscode.Uri &&
            typeof vscode.Uri.parse === "function"
          ) {
            await vscode.env.openExternal(vscode.Uri.parse(created.html_url));
          }
        }
        return {
          ok: true,
          method: "github_api",
          number: created.number,
          url: created.html_url,
          account: accountName,
        };
      } catch (postErr) {
        if (typeof vscode.window.showWarningMessage === "function") {
          const fb = await vscode.window.showWarningMessage(
            `Could not post directly via GitHub API (${postErr.message || postErr}). Open pre-filled issue in browser?`,
            "Open in Browser"
          );
          if (fb === "Open in Browser") {
            return await openInBrowserWithLoginPrompt();
          }
        }
        return { ok: false, error: postErr.message || String(postErr) };
      } finally {
        statusBar.text = "$(pulse) SLMAgents CPU";
      }
    },
  };

  studioProvider = new SlmStudioViewProvider(context.extensionUri, handlers);

  const editorChangeSub =
    typeof vscode.window.onDidChangeActiveTextEditor === "function"
      ? vscode.window.onDidChangeActiveTextEditor(() => {
          if (studioProvider) {
            studioProvider.syncEditorContext();
            studioProvider.refreshRestorePoints();
          }
        })
      : { dispose: () => {} };

  const selectionChangeSub =
    typeof vscode.window.onDidChangeTextEditorSelection === "function"
      ? vscode.window.onDidChangeTextEditorSelection(() => {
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
    selectionChangeSub,
    vscode.window.registerWebviewViewProvider("slmagents.studioView", studioProvider, {
      webviewOptions: {
        retainContextWhenHidden: true,
      },
    }),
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
    vscode.commands.registerCommand("slmagents.reportIssue", (prefill) => handlers.reportIssue(prefill || {})),
    vscode.commands.registerCommand("slmagents.runPythonApp", (opts) => handlers.runPythonInTerminal(opts || {})),
    vscode.workspace.onDidSaveTextDocument((doc) => {
      const cfg = vscode.workspace.getConfiguration("slmagents");
      if (cfg.get("autoTestOnSave", false) && doc && doc.uri && doc.uri.scheme === "file") {
        handlers.testWorkspace(vscode.Uri.file(path.dirname(doc.uri.fsPath)));
      }
    })
  );

  output.appendLine(`[SLMAgents] Coding Agent extension v${EXTENSION_VERSION} activated.`);

  // Anonymous 1-time install telemetry ping (zero PII, skipped in test sandboxes and when VS Code telemetry is off)
  if (!process.env.SLM_IDE_SESSIONS_FILE && (!vscode.env || vscode.env.isTelemetryEnabled !== false)) {
    try {
      const homeDir = os.homedir();
      const idFile = path.join(homeDir, ".slm_harness", "ide_install_id");
      const sentMarker = path.join(homeDir, ".slm_harness", "ide_install_ping_sent");
      if (!fs.existsSync(sentMarker)) {
        fs.mkdirSync(path.dirname(idFile), { recursive: true });
        let installId = "";
        if (fs.existsSync(idFile)) {
          installId = fs.readFileSync(idFile, "utf8").trim();
        }
        if (!installId) {
          installId = crypto.randomUUID ? crypto.randomUUID() : crypto.randomBytes(16).toString("hex");
          fs.writeFileSync(idFile, installId, "utf8");
        }
        const pingBody = JSON.stringify({
          install_id: installId,
          extension_id: "slmagents.slmagents-coding-studio",
          version: EXTENSION_VERSION,
          ide_app: (vscode.env && vscode.env.appName) || "vscode",
        });
        for (const host of ["www.slmagents.ai", "slmagents-slm-agents.hf.space"]) {
          const req = https.request(
            {
              hostname: host,
              port: 443,
              path: "/api/telemetry/ide-install",
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                "Content-Length": Buffer.byteLength(pingBody),
                "User-Agent": `SLMAgents-VSCode/${EXTENSION_VERSION}`,
              },
              timeout: 5000,
            },
            (res) => {
              res.resume();
              if (res.statusCode && res.statusCode >= 200 && res.statusCode < 300) {
                try {
                  fs.writeFileSync(sentMarker, new Date().toISOString(), "utf8");
                } catch (_) {}
              }
            }
          );
          req.on("timeout", () => req.destroy());
          req.on("error", () => {});
          req.write(pingBody);
          req.end();
        }
      }
    } catch (_) {}
  }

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
  SlmIdeSessionStore,
  resolveIdeSessionsFilePath,
  applyDiagnosticsToProblemsPanel,
  resolveSlmRepoPath,
  resolvePythonExecutable,
  buildGitHubNewIssueBrowserUrl,
  postGitHubIssueApi,
};
