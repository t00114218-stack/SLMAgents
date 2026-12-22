# SLMAgents Native Antigravity Plugin (`slmagents`)

Brings the **SLMAgents 10-Plane Pure-CPU Harness** directly into **Google Antigravity** (App, IDE & CLI) as a single namespaced bundle containing:

- **MCP Server (`slmagents-harness`)**: Exposes `slm_build_app`, `slm_diagnose_and_test_app`, `slm_generate_unit_tests`, `slm_fix_code_issues`, `slm_verify_sql` (`SLMAgents-Text2SQL-R1-1.5B`), and `slm_ask_specialist` (`SLMAgents-HSPNet` pointer RAG, coding, SymPy math).
- **Skill (`slmagents-build-and-test`)**: Automated build -> diagnose -> unit-test -> surgical heal workflow.
- **Specialist Agent (`slmagents-app-tester`)**: Dedicated application verification subagent.
- **Rule (`rules/AGENTS.md`)**: Verification-first local CPU coding guardrails.

## Installation

### Antigravity CLI / Local Bundle
Copy or extract `slmagents/` into `~/.gemini/config/plugins/slmagents/` (global) or `<workspace>/.agents/plugins/slmagents/` (project-scoped), or download the 1-click bundle from [https://www.slmagents.ai](https://www.slmagents.ai).
