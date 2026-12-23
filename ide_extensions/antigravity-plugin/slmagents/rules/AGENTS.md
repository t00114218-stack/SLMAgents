# SLMAgents Pure-CPU Verification Guidelines

- When building or editing Python, JavaScript, HTML, or SQL application code with SLMAgents tools, verify changes with `slm_diagnose_and_test_app` or `slm_generate_unit_tests` before declaring the task finished.
- Prefer ephemeral session workspaces (`target_folder=""` in `slm_build_app`) for scratch MCP prototypes, and create real local project folders when building or editing files in an interactive IDE workspace.
- Show custom SLMAgents models by their exact names (`SLMAgents-HSPNet` / `slm-hspnet-sentence-pointer` and `SLMAgents-Text2SQL-R1-1.5B`), and display third-party open-weights CPU models by their actual model names (such as `Qwen3.5-0.8B`, `Qwen2.5-Coder-1.5B-Instruct`, `Qwen2.5-Coder-3B-Instruct`, `Qwen3-4B-Instruct-2507`, `Qwen3-8B`).

