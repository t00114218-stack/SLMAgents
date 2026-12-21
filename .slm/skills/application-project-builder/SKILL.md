---
name: application-project-builder
title: "Phased Application Architect & Coding Builder"
description: "Hands-on software engineering skill: designs tailored architecture from scratch (zero hardcoded templates), builds applications and files cleanly in an external project folder, and verifies code with AST, JS syntax, DOM, and unit tests."
role: coding
agent: slm_code_interpreter
tone: tech
output_formats: [html, css, js, py, zip, md]
triggers: [build app, create app, build a project, create a project, web app, web application, build website, create website, full stack, automation test studio, test studio, build studio, build dashboard, build platform, build tool, coding requirement, application requirement, project requirement, change its design, modify app]
tags: [coding, application, project, builder, phased, architecture, permission, canvas]
enabled: true
source: builtin
version: 3
created_at: 2026-11-14T22:55:00Z
---

# Phased Application Architect & Coding Builder

## Direct Engineering Rules
- Write real, runnable, domain-specific code from scratch with **zero hardcoded templates** and zero placeholder stubs.
- Keep all user project files in the chosen external workspace folder outside the `SLMAgents` engine folder (defaulting to `~/Documents/SLMAgents_Projects` or any user-selected external directory).
- Never output presentation slides or methodology essays; directly produce concrete plans, code edits, or verified files.
- Verify Python (`ast.parse` + `unittest`), JavaScript (`node --check`), and HTML/DOM contracts before completing.
