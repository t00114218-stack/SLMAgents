# SLMAgents — Pure-CPU Coding Agent & Test Verifier

**SLMAgents** is a **100% local, Pure-CPU AI Coding Agent** for **Visual Studio Code** (`0 GPU`, `$0.00` cloud API keys). Build, edit, unit-test, debug, and run full-stack Python and Web UI applications offline on standard CPUs — powered by the **SLMAgents 10-Plane Harness**, **`SLMAgents-HSPNet` (`slm-hspnet-sentence-pointer`)**, **`SLMAgents-Text2SQL-R1-1.5B`**, and local open-weights CPU models.

---

## Highlights

- **Single-Input Conversational Coding Agent (`Agent` · `Plan` · `Ask` Modes)**
  - **Agent Mode**: Scaffolds complete applications, edits existing files in place, resolves Python dependencies, starts local servers, and verifies code with deterministic AST + `unittest` + DOM checks.
  - **Plan Mode**: Drafts a structured multi-phase engineering roadmap before writing files.
  - **Ask Mode** *(and automatic read-only Q&A inside Agent Mode)*: Answers questions grounded in your maintained session and workspace context in seconds without modifying files.
- **`SLM Orchestrator` & Pure-CPU Model Selector**
  - **`SLM Orchestrator` (Default)**: Automatically routes tasks across fast CPU tiers (`Qwen3.5-0.8B`, `Qwen2.5-Coder-1.5B-Instruct`, `Qwen2.5-Coder-3B-Instruct`, `Qwen3-4B-Instruct-2507`, `Qwen3-8B`) and custom SLMAgents models.
  - **Custom SLMAgents Models Built In**:
    - **`SLMAgents-HSPNet` (`slm-hspnet-sentence-pointer`)**: Sub-second generation-free Pure-CPU pointer RAG for grounded documentation and codebase lookup.
    - **`SLMAgents-Text2SQL-R1-1.5B`**: Schema-aware SQL generator verified via SQLite `EXPLAIN QUERY PLAN`.
  - **Add Any Hugging Face CPU Model**: Paste any Hugging Face GGUF repository or `.gguf` file URL directly in the model selector to download and run it locally on CPU.
- **Full Application Lifecycle Automation**
  - **Automatic `.venv` & Dependency Resolution**: Creates isolated `<project>/.venv` environments, installs missing PyPI packages into `requirements.txt`, handles port conflicts automatically, and launches live web app previews inside VS Code.
  - **Instant Screenshot Traceback Debugging**: Paste or attach terminal/browser error screenshots (or code files) directly into chat for fast RapidOCR traceback extraction and surgical repair.
  - **Copilot-Style File Diffs & Code Restore Points**: Inspect `+added / -removed` line diffs side-by-side in VS Code and roll back to any saved checkpoint in one click.
  - **Inline Function/Class CodeLens & Problems Panel**: One-click `Generate & Run Tests` and `Diagnose & Fix` above Python and JavaScript/TypeScript functions and classes.

---

## Quick Start

1. Install **SLMAgents — Pure-CPU Coding Agent & Test Verifier** from the VS Code Extensions view (`slmagents.slmagents-coding-studio`).
2. Click the **SLMAgents** icon in the VS Code Activity Bar (left sidebar).
   - *Zero manual setup required:* On first launch, if `SLMAgents` is not already installed on your machine, the extension automatically provisions an isolated local runtime under `~/.slm_harness/` (requires **Python 3.10+** and **Git**).
3. Choose **`Agent`**, **`Plan`**, or **`Ask`**, keep **`SLM Orchestrator`** selected (or pick/download any CPU model), and prompt:
   - `"Build a loan amortization calculator Python web app and run it"`
   - `"Create math_helpers.py with prime factorization and unit tests"`
   - `"Resolve all detected issues and restart the server"`

---

## Commands (`Cmd+Shift+P` / `Ctrl+Shift+P`)

- `SLMAgents: Open Coding Agent Chat`
- `SLMAgents: Build & Verify Application`
- `SLMAgents: Run Python Application in .venv Terminal`
- `SLMAgents: Run Application Diagnostics & Unit Tests`
- `SLMAgents: Generate & Run Unit Tests for Active File`
- `SLMAgents: Diagnose & Auto-Fix Workspace Issues`
- `SLMAgents: Generate & Verify SQL (SLMAgents-Text2SQL-R1-1.5B)`
- `SLMAgents: Ask Specialist Agent (HSPNet RAG / Coding / Math)`
- `SLMAgents: Report Issue on GitHub`

---

## Extension Settings

| Setting | Default | Description |
| :--- | :--- | :--- |
| `slmagents.projectsDirectory` | `""` | Default directory for new projects when no workspace folder is open (`~/Documents/SLMAgents_Projects`) |
| `slmagents.pythonPath` | `""` | Optional Python 3.10+ interpreter path for the local SLMAgents MCP engine |
| `slmagents.slmRepoPath` | `""` | Optional path to a local SLMAgents installation or checkout |
| `slmagents.autoTestOnSave` | `false` | Automatically run AST, syntax, and unit-test diagnostics on file save |
| `slmagents.enableCodeLens` | `true` | Show inline `Generate & Run Tests` and `Diagnose & Fix` CodeLens actions |
| `slmagents.useHttpServer` | `false` | Connect to an external SLMAgents HTTP Studio server instead of embedded stdio MCP |
| `slmagents.serverUrl` | `http://127.0.0.1:7860` | External SLMAgents HTTP Studio endpoint when `slmagents.useHttpServer` is enabled |

---

## Links

- **Website**: [https://www.slmagents.ai](https://www.slmagents.ai)
- **v0.3.0 Release Notes**: [https://www.slmagents.ai/release_ide_v0_3.html](https://www.slmagents.ai/release_ide_v0_3.html)
- **Behind-the-Scenes Developer Blog**: [https://www.slmagents.ai/ide_plugin_blog.html](https://www.slmagents.ai/ide_plugin_blog.html)
- **GitHub Repository**: [https://github.com/SLMAgentsLab/SLMAgents](https://github.com/SLMAgentsLab/SLMAgents)
- **Issues & Feedback**: [https://github.com/SLMAgentsLab/SLMAgents/issues](https://github.com/SLMAgentsLab/SLMAgents/issues)
