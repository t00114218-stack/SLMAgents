# SLMAgents Pure-CPU Verification Guidelines

- When building or editing Python, JavaScript, HTML, or SQL application code with SLMAgents tools, verify changes with `slm_diagnose_and_test_app` or `slm_generate_unit_tests` before declaring the task finished.
- Prefer ephemeral session workspaces (`target_folder=""` in `slm_build_app`) for scratch prototypes unless the user asks to write files into a specific workspace folder.
- Reference only custom SLMAgents models (`SLMAgents-HSPNet` / `slm-hspnet-sentence-pointer` and `SLMAgents-Text2SQL-R1-1.5B`) and SLMAgents engine tiers (`SLM Core Engine`, `SLM Fast Engine`, `SLM Coder Engine`).
