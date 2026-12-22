# SLMAgents — Pure-CPU Coding, App Builder & Test Verifier

**SLMAgents Coding & Test Studio** brings the **10-Plane Pure-CPU SLMAgents Harness** directly into **Visual Studio Code** and **Antigravity IDE** (`Open VSX`) so you can **build, diagnose, unit-test, and auto-repair applications 100% locally on standard CPUs** (`0 GPU`, `$0.00` cloud API cost).

---

## Key Capabilities for Building & Testing Applications

1. **Interactive Coding & Test Studio Sidebar**:
   - **Build & Verify Applications**: Scaffold interactive Web UIs and multi-file Python/JS apps locally on CPU. Uses ephemeral session sandboxes by default so scratch builds never clutter your disk, or writes directly into your open workspace when toggled.
   - **Multi-Layer Workspace Diagnostics & Test Runner**: Runs Python `ast.parse`, contract import checks, JavaScript `node --check`, HTML/DOM wiring validation, Python `unittest` discovery, and Node `node --test` suites in one click.
   - **Native Problems Panel Integration**: Surfaces exact file, line, and column diagnostics inside the IDE **Problems** tab.
2. **Inline Function & Class CodeLens (`Generate & Run Tests` · `Diagnose & Fix`)**:
   - Appears automatically above Python (`def` / `class`) and JavaScript/TypeScript (`function` / `class`) symbols.
   - Synthesizes runnable `unittest` (`.py`) or `node:test` (`.js`) test suites under `tests/` and executes them immediately to verify pass status.
3. **Surgical Auto-Fix (`slmagents.fixIssues`)**:
   - Repairs syntax errors, missing imports, HTML/JS wiring mismatches, and failing unit tests, then re-runs verification automatically.
4. **Custom SLMAgents Models Built In**:
   - **`SLMAgents-Text2SQL-R1-1.5B`**: Generates schema-aware SQL queries and dry-run verifies them via SQLite `EXPLAIN QUERY PLAN`.
   - **`SLMAgents-HSPNet` (`slm-hspnet-sentence-pointer`)**: Sub-second generation-free Pure-CPU pointer RAG for grounded documentation and codebase Q&A.
5. **Dual Offline Transport (HTTP + Embedded Stdio MCP)**:
   - Connects automatically to a running local SLMAgents Studio server (`http://127.0.0.1:7860`) **or** seamlessly spawns `./slm mcp-serve` over stdio JSON-RPC 2.0 with zero manual server setup.

---

## Quick Start

1. Install SLMAgents locally (`pip install slm-orchestrator slm-code-interpreter slm-text-to-sql slm-sentence-pointer` or download the standalone OS installer from [https://www.slmagents.ai](https://www.slmagents.ai)).
2. Open the **SLMAgents Coding & Test Studio** icon in the Activity Bar, or run any command from the Command Palette (`Cmd+Shift+P` / `Ctrl+Shift+P`):
   - `SLMAgents: Build & Verify Application`
   - `SLMAgents: Run Application Diagnostics & Unit Tests`
   - `SLMAgents: Generate & Run Unit Tests for Active File`
   - `SLMAgents: Diagnose & Auto-Fix Workspace Issues`
   - `SLMAgents: Generate & Verify SQL (SLMAgents-Text2SQL-R1-1.5B)`
   - `SLMAgents: Ask Specialist Agent (HSPNet RAG / Coding / Math)`

---

## Extension Settings

| Setting | Default | Description |
| :--- | :--- | :--- |
| `slmagents.serverUrl` | `http://127.0.0.1:7860` | Local SLMAgents HTTP Studio URL (auto-falls back to stdio MCP when offline) |
| `slmagents.pythonPath` | `""` | Optional Python 3.10+ interpreter path |
| `slmagents.slmRepoPath` | `""` | Optional local SLMAgents installation or checkout directory |
| `slmagents.autoTestOnSave` | `false` | Automatically run diagnostics & unit tests on file save |
| `slmagents.enableCodeLens` | `true` | Show inline `Generate & Run Tests` and `Diagnose & Fix` CodeLens actions |

---

## Links

- **Website & Live Downloads**: [https://www.slmagents.ai](https://www.slmagents.ai)
- **GitHub Repository**: [https://github.com/t00114218-stack/SLMAgents](https://github.com/t00114218-stack/SLMAgents)
- **Hugging Face Models**: [https://huggingface.co/slmagents](https://huggingface.co/slmagents)
