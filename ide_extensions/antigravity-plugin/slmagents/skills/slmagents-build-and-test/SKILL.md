---
name: slmagents-build-and-test
description: Build, diagnose, unit-test, auto-repair, and SQL-verify applications locally on CPU using the SLMAgents 10-Plane Harness MCP tools (slm_build_app, slm_diagnose_and_test_app, slm_generate_unit_tests, slm_fix_code_issues, slm_verify_sql). Activate whenever the user asks to build, verify, unit-test, or auto-fix an application with SLMAgents.
---

# SLMAgents — Build, Test & Verify Applications Workflow

Use the `slmagents-harness` MCP server tools to build, test, and verify software applications 100% locally on standard CPUs (`0 GPU`, `$0` cloud API cost).

## Core Verification Playbook

1. **Scaffold or Build Python, Full-Stack & Web UI Applications (`slm_build_app` / `slm_ide_chat`)**:
   - Call `slm_build_app` with a clear natural-language `prompt`, or `slm_ide_chat` for interactive Python `.venv` apps, Full-Stack Python + Web UI apps (`engine.py` + `server.py` + `index.html` + `tests/test_app.py`), standalone Web UI design, and surgical direct-file or editor-selection edits.
   - Python modules are verified automatically across a 5-gate closed-loop self-correction pipeline (`ast.parse`, static undefined-method/top-level-`input()` guard, isolated `.venv` import probe, `unittest` suite, and CLI/`handle_action` smoke execution).
   - Web UIs are audited and interaction-tested in ~25 ms by the Pure-CPU Headless Node VM UI & Design Critic (CSS token coherence, WCAG contrast, global handler hoisting, DOM click/input simulation, and `0–100` design score; use `/design <goal>` in `slm_ide_chat` to iterate on UI craft).
   - Leave `target_folder` empty when prototyping so SLMAgents isolates generated code inside an auto-cleaned ephemeral session workspace; pass an explicit `target_folder` only when writing directly into the user's project directory.
2. **Run Deep Multi-Layer Diagnostics (`slm_diagnose_and_test_app`)**:
   - Call `slm_diagnose_and_test_app(project_dir=...)` after creating or modifying files.
   - This runs Python `ast.parse`, module import contract checks, JavaScript `node --check`, HTML/DOM element ID wiring checks, Python `unittest` suites, and Node `node --test` suites, returning structured `{file, line, column, severity, message}` diagnostics.
3. **Synthesize & Execute Unit Tests (`slm_generate_unit_tests`)**:
   - Call `slm_generate_unit_tests(file_path=..., write_to_disk=true, run_generated_tests=true)` on `.py` or `.js` modules to generate runnable unit tests and immediately confirm green execution.
4. **Auto-Repair Detected Failures (`slm_fix_code_issues`)**:
   - Whenever `slm_diagnose_and_test_app` reports `passed: false`, call `slm_fix_code_issues(target_path=..., instruction=...)` to surgically heal syntax, import, DOM wiring, or test issues and re-verify automatically.
5. **Verify Relational Queries (`slm_verify_sql`)**:
   - Call `slm_verify_sql(question_or_sql=..., schema_or_db_path=...)` to synthesize SQL via `SLMAgents-Text2SQL-R1-1.5B` and dry-run `EXPLAIN QUERY PLAN` in SQLite before shipping database queries.
6. **Grounded Specialist Queries (`slm_ask_specialist`)**:
   - Call `slm_ask_specialist(query=..., agent="slm_rag")` for sub-second `SLMAgents-HSPNet` generation-free pointer RAG or `"slm_math"` for SymPy-verified math.
7. **Report an Issue to GitHub (User GitHub Sign-In)**:
   - Whenever the user asks to report a bug or harness accuracy issue in SLMAgents, first check whether they are signed in to GitHub (`gh auth status`). If not signed in, ask the user to sign in (`gh auth login`) or open `https://github.com/t00114218-stack/SLMAgents/issues/new` in their browser so the issue is posted in simple plain English under their own GitHub account.
