# Changelog

## 0.3.0 — 2026-12-23

- **Self-Correcting Pure-CPU Coding Engine**: Multi-pass AST, `unittest`, DOM-wiring, and runtime self-correction across Python and Web UI applications.
- **Full App Lifecycle Operations**: Automatic `<project>/.venv` creation, PyPI dependency resolution (`requirements.txt`), port-conflict detection with automatic free-port fallback, and local server stop/restart commands.
- **Maintained Session Context Cache & Instant Read-Only Q&A**: Sub-millisecond workspace AST/DOM context caching and fast read-only codebase answers right inside `Agent` mode.
- **Instant RapidOCR Screenshot Debugging**: Sub-second traceback extraction from pasted terminal/browser screenshots without waiting on slow vision captioning.
- **Zero-Config Public First-Run Bootstrap**: Automatically provisions `~/.slm_harness/` when installed fresh from the VS Code Marketplace.
- **Code Restore Points & Copilot-Style File Diffs**: Automatic pre/post-edit checkpoints with 1-click atomic rollback and side-by-side VS Code diff views.

## 0.2.0 — 2026-12-22

- Unified single-input chat sidebar with `Agent`, `Plan`, and `Ask` modes, file/screenshot attachments, queued prompts while busy, session history, and CPU model selector (`SLM Orchestrator` + Hugging Face GGUF importer).
- Integrated `SLMAgents-HSPNet` (`slm-hspnet-sentence-pointer`) and `SLMAgents-Text2SQL-R1-1.5B` SQL verifier, inline CodeLens actions, and GitHub issue reporter.
