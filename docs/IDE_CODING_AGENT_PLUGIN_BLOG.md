# Building a Pure-CPU Coding Agent for VS Code & Antigravity: 15 Real Failures and How We Solved Them

*What actually happens when you try to make `0.8B–8B` local CPU models build Python apps, manage `.venv` environments, design Web UIs, debug screenshots, and edit live workspaces inside VS Code like GitHub Copilot or Claude Code—with **$0 cloud APIs** and **zero GPUs**.*

- **VS Code Marketplace (`v0.3.0`):** https://marketplace.visualstudio.com/items?itemName=slmagents.slmagents-coding-studio
- **Live Portal & Downloads:** https://www.slmagents.ai/ide_plugin_blog.html
- **Open-Source Repository (MIT):** https://github.com/SLMAgentsLab/SLMAgents

---

## 1. Why Building a Local CPU Coding Agent Is Harder Than a Demo

Wrapping a cloud LLM API inside a VS Code sidebar takes an afternoon. Making a **100% local, pure-CPU coding agent** dependable inside a developer's everyday editor is a completely different engineering problem.

Cloud coding extensions lean on 200B+ frontier models to absorb messy prompts, sprawling conversation histories, and missing runtime checks. On a standard laptop CPU, you do not have that cushion. You are running quantized models between **0.8B and 8B parameters**—specifically `Qwen3.5-0.8B`, `Qwen2.5-Coder-1.5B-Instruct`, `Qwen2.5-Coder-3B-Instruct`, `Qwen3-4B-Instruct-2507`, and `Qwen3-8B`, paired with domain specialists like `SLMAgents-Text2SQL-R1-1.5B` for SQL verification and `SLMAgents-HSPNet` (`slm-hspnet-sentence-pointer`) for zero-generation grounded retrieval.

> **The core lesson from shipping `slmagents-coding-studio` (`v0.1.0` → `v0.3.0`):** You cannot trust a `0.8B` or `3B` CPU model to self-assess whether its code runs, whether its CSS buttons are visible, or whether a follow-up question requires rewriting four files. The harness around the model has to enforce those guarantees deterministically.

While dogfooding our VS Code extension and Google Antigravity IDE plugin across real app-building sessions, almost everything that could break did break at least once. Here is the candid list of **15 real failures we hit**—and the exact engineering fixes behind `v0.3.0`.

---

## 2. Architecture of the `v0.3.0` IDE Coding Engine

```text
Developer Prompt / Active Editor File / Selection / Pasted Traceback Screenshot
   │
   ▼
[1] Context & Typo Normalizer + 6-Turn Session Memory + RapidOCR Screenshot Parser
   │
   ▼
[2] Deterministic IDE Router (<35 ms CascadeRouter + Read-Only Q&A Guard)
   ├──► Read-Only Workspace Q&A ──► Cached File Summary on Qwen3.5-0.8B (~5.9s, 0 file edits)
   ├──► Direct File / Selection Edit ──► Restore Point + SEARCH/REPLACE + Unified Diff
   ├──► Python / Full-Stack App ──► Isolated .venv + 35-Pkg Import Resolver + Port Manager
   ├──► Standalone Web UI / /design ──► Single-Pass Synthesis (~18.5s, 0 external deps)
   └──► Specialist Verification ──► SLMAgents-Text2SQL-R1-1.5B (EXPLAIN) & SLMAgents-HSPNet
   │
   ▼
[3] Closed-Loop Self-Correction (Monotonic Quality Scoring — Never Regresses Working Code)
   ├──► Python 5-Gate Verifier: AST -> .venv Import -> Unittest -> Live HTTP/CLI Smoke Probe
   └──► Headless Node VM UI Critic (~25 ms): JS Syntax -> DOM IDs -> Click Sim -> WCAG Score (0–100)
```

---

## 3. Category A: Routing, Context & Multi-Project Accuracy Failures

### Issue 1: Asking *"is this a python based app?"* triggered an 11-step, 87-second rewrite of 4 project files
- **What Broke:** While inspecting an active Python + Web project in `Agent` mode, asking a simple yes/no question (`"is this a python based app?"`) routed into `AgenticSoftwareArchitect`, ran `Qwen3-4B-Instruct-2507` for 87 seconds, and started editing `engine.py`, `server.py`, `index.html`, and `app.js` to add an `is_python_based` API action. Similarly, a typo like `"how to run iit"` took 299 seconds and explained the Indian Institutes of Technology.
- **Root Cause:** Whenever an active project existed in the session, `Agent` mode treated non-slash prompts mentioning app terms as code-modification requests unless they matched a narrow prefix list.
- **How We Solved It:** Added an interrogative/read-only inspection guard (`is`, `are`, `does`, `what`, `why`, `how`, `where`, `explain` without code-mutation verbs) that answers directly from cached workspace file metadata on `Qwen3.5-0.8B` in **2 steps (~5.9s) with 0 file edits**, plus fuzzy typo normalization so `"how to run iit"` returns exact `.venv` run commands for the active project in `<50 ms`.

### Issue 2: Sibling project folder nesting (`calculator_app/loan_calculator_app`) & subset-token hijack
- **What Broke:** Building `"a loan calculator app"` right after `calculator_app` nested the new folder inside `calculator_app/loan_calculator_app`. Saying `"run the loan calculator app"` kept launching the old regular calculator.
- **Root Cause:** `_resolve_project_dir_preview` appended the new slug onto `workspaceFolders[0]` even when that directory was already a generated app inside `SLMAgents_Projects`, and `calculator_app` outscored `loan_calculator_app` (`55 > 50`) due to a `+25` active-folder bonus.
- **How We Solved It:** Allocated sibling folders cleanly under `~/Documents/SLMAgents_Projects/<project_slug>`, increased distinctive multi-token overlap weight (`overlap * 24` vs `+16` explicit bonus → `106 > 74`), and auto-switched the VS Code Live Preview panel when the active session project changed.

### Issue 3: Follow-up app prompts unexpectedly returned a 12-slide presentation deck (`Attached_Document`)
- **What Broke:** Multi-turn follow-ups containing words like `"explain details"` or `"review"` occasionally produced a 12-slide presentation report instead of code.
- **Root Cause:** `state_machine.py` merged the assistant's own prior Markdown reply into `fallback_doc`, triggering the document-intelligence branch, while slide-deck formatting rules were unconditionally appended to `CORE_SYSTEM_PROMPT`.
- **How We Solved It:** Separated `real_attached_doc` strictly from assistant chat history, gated slide/CV add-ons behind explicit export intent, and trimmed prompt overhead so `lite` CPU windows retain 6 full turns of coding context.

---

## 4. Category B: Python Lifecycle, `.venv` Dependencies, Server Ports & Debugging

### Issue 4: Generated Python apps lacked `.venv` isolation, crashed on third-party imports, or hung on `input()`
- **What Broke:** Early Python builds dropped `.py` files without creating `.venv`, crashed when module names differed from PyPI package names (`import yaml`, `import bs4`, `import PIL`, `import cv2`), or hung forever when CLI scripts called top-level `input()`.
- **Root Cause:** `ast.parse` syntax checks cannot validate virtual environments, missing wheels, or blocking stdin calls.
- **How We Solved It:** Built `python_env_runner.py` and the 5-Gate `python_self_corrector.py` verifier: every Python project provisions `<project_dir>/.venv`, resolves 35+ non-stdlib imports to PyPI packages (`yaml -> pyyaml`, `sklearn -> scikit-learn`, `dotenv -> python-dotenv`), guards against top-level `input()`, runs `unittest` + a live subprocess smoke probe (`stdin=DEVNULL`), and runs up to 3 X-ray traceback self-correction passes with **monotonic scoring** so a repair never regresses working tests.

### Issue 5: Clicking Stop killed the MCP engine (`code: null`), and restarting servers hit `Errno 48: Address already in use`
- **What Broke:** Clicking the red **Stop** button mid-run and then sending `"kill this and start the app.. http://127.0.0.1:50184"` failed with `SLMAgents local engine stopped (code: null)`, while terminals crashed with `Errno 48: Address already in use`.
- **Root Cause:** In `extension.js`, the async `close` event from the killed `mcpProc` fired *after* the new process spawned and wiped `mcpProc = null`. Meanwhile, Python HTTP servers bound fixed ports without `SO_REUSEADDR` or stale-listener cleanup.
- **How We Solved It:** Scoped child `close`/`exit` callbacks to the exact child instance (`if (mcpProc === child) mcpProc = null`) with automatic retry, enabled `allow_reuse_address = True` + dynamic free-port probing, and added natural-language port/server lifecycle commands (`kill`, `stop`, `restart`) that terminate stale listeners and hot-reload Live Preview.

### Issue 6: Pasting an error screenshot into chat didn't locate or patch the crashing line
- **What Broke:** Developers often paste a screenshot of a traceback and ask `"fix this"`. Without a cloud vision API, text-only local SLMs couldn't inspect the image.
- **Root Cause:** Attachments were saved to disk, but no local OCR pass extracted traceback frames before routing.
- **How We Solved It:** Wired offline CPU `RapidOCR` (`rapidocr_onnxruntime`) into the IDE attachment pipeline so traceback screenshots are transcribed locally on CPU, parsed for `File "...", line N` frames, and routed directly into surgical file patching.

---

## 5. Category C: Web UI Verification, Visual Design & Pure-CPU Speed

### Issue 7: Simple Web UI builds took `652.8s` (`3.3 tok/s`) by running a 9-file Python/Flask scaffold
- **What Broke:** Asking for a simple HTML/JS app triggered a 3-phase Python server + unittest pipeline with 1,900-token repair prompts and uninstalled `flask` imports.
- **Root Cause:** Client-side Web UI requests were routed through the backend architecture pipeline.
- **How We Solved It:** Built single-pass `build_fast_web_ui_app` (~140-token design-system prompt, zero external dependencies) and `build_fast_fullstack_python_web_app` (stdlib `ThreadingHTTPServer` + `engine.py` + `index.html`), cutting Web UI build + verification time from **652.8s to 18.5s**.

### Issue 8: Web UIs passed `node --check` despite invisible white buttons (`var(--btn-)`), dead `onclick` closures, `div.value` bugs, and wrong calculator domains
- **What Broke:** Generated HTML files passed syntax checks yet rendered invisible white-on-white buttons, threw `ReferenceError` on click (`onclick` functions trapped inside `DOMContentLoaded`), wrote `.value` on `<div>` screens, tripped static JS regex scanners on `/"/g`, or rendered a `0–9` arithmetic keypad when asked for a **Loan / EMI Calculator**.
- **Root Cause:** Static JS syntax checks never execute the DOM, resolve CSS custom properties, or test domain behavior.
- **How We Solved It:** Built `ui_design_critic.py`—a **~25 ms Headless Node `vm` UI & Design Critic** running on pure CPU. It catches undefined `var(--...)` CSS tokens, audits WCAG contrast (`>= 3.5:1`) with a `0–100` visual score, auto-hoists closure-trapped `onclick` handlers, simulates user input and clicks in a sandboxed DOM, and enforces domain checks (e.g., testing principal/rate/term EMI output on Loan Calculators).

### Issue 9: Pure-CPU GGUF startup stalls (`ggml_metal_init`) & hybrid E-core thread contention
- **What Broke:** Hybrid laptop CPUs experienced startup stalls and uneven decode speed when threads spilled onto efficiency cores.
- **How We Solved It:** Pinned `llama_model_params.devices` strictly to CPU in `gguf_cpu.py` and matched thread count to physical performance cores—delivering **70–75 tok/s** on `Qwen3.5-0.8B` (Q8_0) and **24.6 tok/s** with GBNF grammar constraints on 3B–4B coders.

---

## 6. Category D: IDE UX, Model Switching, Restore Points & Marketplace Publishing

### Issue 10: Clunky multi-box UI, lost chat on sidebar tab switch, forced auto-scroll hijack, and tiny 10px fonts
- **How We Solved It:** Rebuilt the sidebar into a single conversational coding box (`Agent`, `Plan`, `Ask` modes) with file drag-and-drop/paste chips, queued prompts while busy, `retainContextWhenHidden: true` + disk-persisted sessions (`~/.slm_harness/ide_sessions.json`), smart sticky-bottom scrolling (`↓ Latest` pill when scrolled up), `13.8px` typography, and Copilot-style `+added / -removed` file diff cards.

### Issue 11: Model dropdown stuck on `SLM Orchestrator` while busy & `Qwen3-8B` RAM headroom errors
- **How We Solved It:** Decoupled model selection into an instant `<1 ms` local commit forwarded per turn, displayed exact model names (`Qwen3.5-0.8B`, `Qwen2.5-Coder-1.5B-Instruct`, `Qwen2.5-Coder-3B-Instruct`, `Qwen3-4B-Instruct-2507`, `Qwen3-8B`, `SLMAgents-Text2SQL-R1-1.5B`, `SLMAgents-HSPNet`), supported custom Hugging Face `.gguf` URLs, and added automatic RAM-aware fallback on 8 GB laptops.

### Issue 12: Code Restore Points disappeared when Live Preview held focus or while tokens were streaming
- **How We Solved It:** Added automatic pre-edit snapshots before every file write, inline 1-click **Restore** bars on every response, and `<1 ms` direct Node.js disk lookup (`readRestorePointsFromDisk`) independent of `activeTextEditor` or busy Python stdio pipes.

### Issues 13–15: Inline SQLite FK verification, zero-config Marketplace bootstrap & real-time install telemetry
- **How We Solved It:** Added inline `REFERENCES` FK parsing + fail-closed `EXPLAIN QUERY PLAN` validation in `SLMAgents-Text2SQL-R1-1.5B` and pointer bounds guards in `SLMAgents-HSPNet`; built automatic first-run `~/.slm_harness/central_sync` + `~/.slm_harness/ide_venv` bootstrap for public Marketplace installs (plus in-IDE GitHub Issue Reporting); packaged cleanly via `@vscode/vsce`; and wired real-time install tracking across the VS Code Marketplace Gallery API, SQLite WAL, and SSE on `slmagents.ai`.

---

## 7. Before vs. After Summary

| Workflow / Failure Mode | Early Prototype (`v0.1–v0.2.4`) | SLMAgents Coding Studio (`v0.3.0`) |
| :--- | :--- | :--- |
| **Client-Side Web UI Build + Verify** | `652.8 s` (9-file Flask scaffold) | **`18.5 s`** single-pass + ~25 ms Node VM UI Critic |
| **Read-Only Question in Agent Mode** | `87.0 s` (11 steps, rewrote 4 files) | **`5.9 s`** (2 steps on `Qwen3.5-0.8B`, **0 file edits**) |
| **Python App & Dependency Lifecycle** | Raw `.py` files, no `.venv`, `Errno 48` | Auto `.venv` + 35-pkg resolver + 5-gate self-corrector |
| **Invisible CSS / Dead Clicks** | Passed `node --check` while broken | Caught & healed in `~25 ms` via DOM click simulation |
| **Rollback & Session Continuity** | Wiped on tab switch; blocked mid-turn | Disk-backed sessions + `<1 ms` Node Restore Points |
| **Cloud / GPU Cost** | `$0` · Pure CPU | **`$0` · Pure CPU** (`0.8B–8B` GGUF & INT8 ONNX) |

---

## 8. Install & Try It Locally

```bash
# 1. Install from VS Code Quick Open (Cmd+P / Ctrl+P)
ext install slmagents.slmagents-coding-studio

# 2. Or install from a downloaded .vsix in VS Code / Antigravity IDE
code --install-extension slmagents-coding-studio-0.3.0.vsix

# 3. Or run the 10-Plane Pure-CPU Harness as a stdio MCP Server
./slm mcp-serve
```
