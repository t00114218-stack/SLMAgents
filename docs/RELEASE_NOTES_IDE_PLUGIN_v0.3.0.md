# SLMAgents Coding Studio `v0.3.0` — Pure-CPU Coding Agent for VS Code & Google Antigravity

**Release Date:** December 23, 2026 · **Tag:** `ide-plugins-v0.3.0` · **License:** MIT

Build, edit, unit-test, debug, and run full-stack Python (`.venv`) and Web UI applications **100% locally on standard laptop CPUs** (`0 GPU`, `$0.00` cloud API keys).

- **VS Code Marketplace:** https://marketplace.visualstudio.com/items?itemName=slmagents.slmagents-coding-studio
- **Web Release Notes:** https://www.slmagents.ai/release_ide_v0_3.html
- **Behind-the-Scenes Engineering Blog:** https://www.slmagents.ai/ide_plugin_blog.html
- **Direct Bundles:** [`slmagents-coding-studio-0.3.0.vsix`](https://github.com/SLMAgentsLab/SLMAgents/releases/download/ide-plugins-v0.3.0/slmagents-coding-studio-0.3.0.vsix) · [`slmagents-antigravity-plugin-0.3.0.zip`](https://github.com/SLMAgentsLab/SLMAgents/releases/download/ide-plugins-v0.3.0/slmagents-antigravity-plugin-0.3.0.zip)

---

## Highlights in `v0.3.0`

- **Single-Input Conversational Coding Sidebar (`Agent` · `Plan` · `Ask` Modes):**
  - Drag-and-drop or paste files and error screenshots, queue follow-up prompts while a turn is running, inspect live **Thought Process** telemetry and GitHub Copilot-style `+added / -removed` file diffs, and keep up to 50 persistent sessions on disk across sidebar tab switches.
  - Fast cached session Q&A answers read-only questions inside `Agent` mode on `Qwen3.5-0.8B` in **~5.9 seconds with zero unintended file edits**.
- **5-Gate Closed-Loop Self-Correcting Python & `.venv` Engine:**
  - Automatically provisions isolated `<project>/.venv` environments and maps 35+ non-stdlib AST imports to exact PyPI packages (`yaml -> pyyaml`, `PIL -> pillow`, `cv2 -> opencv-python`, `sklearn -> scikit-learn`).
  - Validates every change across `ast.parse`, `.venv` module imports, `unittest` suites, and non-interactive smoke runs (`stdin=DEVNULL`), running up to 3 localized X-ray traceback repair passes (`±8` lines) with **monotonic quality scoring** so retries never regress passing tests.
  - Includes `SO_REUSEADDR` port reuse, automatic free-port probing, and natural-language server stop/restart commands.
- **`~25 ms` Headless Node `vm` UI & WCAG Design Critic:**
  - Pure-CPU DOM and CSS runtime verifier—catching undefined `var(--...)` CSS variables, checking WCAG text contrast (`>= 3.5:1`) with a `0–100` UI Design Score, hoisting closure-trapped `onclick` handlers, simulating clicks and inputs, and cutting standalone Web UI build + verification latency from `652.8s` to **`18.5s`**.
- **Offline CPU `RapidOCR` Screenshot Traceback Debugger:**
  - Paste terminal or browser error screenshots into chat to extract `File "...", line N` stack frames locally in milliseconds and patch crashing lines automatically.
- **`SLM Orchestrator` & Pure-CPU Model Selector:**
  - `<35 ms` automatic routing across **`SLMAgents-HSPNet`** (`slm-hspnet-sentence-pointer`), **`SLMAgents-Text2SQL-R1-1.5B`** (with fail-closed SQLite `EXPLAIN QUERY PLAN` dry-runs), **`Qwen3.5-0.8B`**, **`Qwen2.5-Coder-1.5B-Instruct`**, **`Qwen2.5-Coder-3B-Instruct`**, **`Qwen3-4B-Instruct-2507`**, and **`Qwen3-8B`** (with automatic RAM-headroom fallback and custom Hugging Face `.gguf` URL imports).
- **Instant `<1 ms` Code Restore Points, CodeLens & Zero-Config First-Run Bootstrap:**
  - Automatic pre-edit checkpoints with `<1 ms` Node-direct 1-click rollback, inline `Generate & Run Tests` / `Diagnose & Fix` CodeLens, VS Code Problems panel diagnostics, automatic first-run `~/.slm_harness/` bootstrap for Marketplace installs, and a built-in GitHub Issue Reporter.

---

## Quick Install

```bash
# Install directly from the VS Code Marketplace:
code --install-extension slmagents.slmagents-coding-studio

# Or install from the attached .vsix bundle (VS Code / Antigravity / VSCodium):
code --install-extension slmagents-coding-studio-0.3.0.vsix
```
