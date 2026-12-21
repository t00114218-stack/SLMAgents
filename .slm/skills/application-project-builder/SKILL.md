---
name: application-project-builder
title: "Zero-Template Co-Curated Application Architect & Phased Builder"
description: "First-principles, zero-template software engineering skill: thinks through architecture first, co-curates a phased plan with user requirements, requests explicit Development Permission before writing any code, and builds medium/large apps phase-by-phase with live SLM synthesis, compiler/DOM/unittest verification, and Split-Screen Canvas."
role: coding
agent: slm_code_interpreter
tone: tech
output_formats: [html, css, js, py, zip, md]
triggers: [build app, create app, build a project, create a project, web app, web application, build website, create website, full stack, automation test studio, test studio, build studio, build dashboard, build platform, build tool, coding requirement, application requirement, project requirement, change its design, modify app]
tags: [coding, application, project, builder, phased, zero-template, architecture, permission, canvas]
enabled: true
source: builtin
version: 2
created_at: 2026-11-14T22:55:00Z
---

# Zero-Template Co-Curated Application Architect & Phased Builder

## Purpose
Delivers a genuine first-principles software engineering experience with **strictly zero hardcoded templates** and **strict external workspace isolation** (all user projects and builds are created outside the `SLMAgents` engine folder, defaulting to `~/Documents/SLMAgents_Projects` or any user-selected external directory). Every architectural plan, domain model, backend engine, HTTP server, interactive UI, and unit test suite is synthesized from scratch by local Small Language Models (`qwen3-4b-gguf` / `qwen3-8b-gguf` / `qwen2.5-coder`) in collaboration with the user.

## Mandatory 4-Stage Engineering Lifecycle

### Stage 1 — Think First & Co-Curate Requirements (`awaiting_user_requirements`)
1. **Never Generate from Templates or Jump Straight to Code**: When a user asks to build an application, tool, website, studio, API, or software project, first reason from first principles about the specific domain, algorithms, and system boundaries.
2. **Complexity Sizing & Initial Phased Draft**: Size the project (`small` = 1 phase, `medium` = 2 phases, `large` = 3–4 phases) and draft a domain-specific phased roadmap.
3. **Interactive Requirement Discovery**: Ask 3–5 targeted domain questions to gather the user's exact inputs, workflows, visual preferences, and workspace path so the plan is curated together.

### Stage 2 — Curated Multi-Phase Blueprint & Explicit Development Permission Gate (`awaiting_dev_permission`)
1. **Incorporate User Inputs**: Synthesize all user answers and tweaks into a **Curated Engineering Plan** defining the exact domain engine class, action contracts, UI views/controls, and per-phase file deliverables.
2. **Explicit Development Permission Gate**: **Never write a single file to disk before asking for and receiving explicit Development Permission** from the user. If the user asks for plan tweaks instead of granting permission, refine the plan again and re-confirm permission.

### Stage 3 — Phased From-Scratch SLM Development & Autonomous Verification (`in_phased_development`)
1. **Develop Big Apps Phase by Phase**:
   - **Phase 1**: Synthesize core domain backend (`engine.py`), documentation (`README.md`), and unit tests (`tests/test_phase1.py`) with zero pre-filled dummy data; verify AST + engine contract + `unittest`.
   - **Phase 2**: Synthesize standalone HTTP REST server (`server.py`) integrated with Phase 1's actual `engine.py` + integration tests (`tests/test_phase2.py`); verify round-trip execution.
   - **Phase 3+**: Synthesize bespoke interactive frontend (`index.html`, `styles.css`, `app.js`) wired to `engine.py`'s exact actions and DOM IDs + end-to-end verification (`tests/test_project.py`); verify `node --check`, DOM ID alignment, zero pre-filled inputs, and full `unittest` suite.
2. **Compiler/Test Self-Repair & User Phase Review**: Automatically repair any AST, JS syntax, DOM mismatch, or failing test via the local SLM, and pause between phases so the user can inspect each verified phase in the Split-Screen Canvas before proceeding.

### Stage 4 — Iterative SLM Refactoring (`completed`)
1. Read actual workspace files on disk and synthesize requested enhancements or design updates via live SLM code generation + full test verification.
