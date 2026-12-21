---
name: os-machine-controller
title: "Universal OS & Machine Controller (macOS / Windows / Linux)"
description: "One unified software control plane for the host machine: detects OS (Darwin/NT/POSIX), executes git checkout/branch/status, copies & backs up files with SHA-256 verification, merges Excel/CSV sheets, plays music/audio, searches files, schedules cron/launchd/schtasks jobs, and traverses desktop screens with live Agent Thought Process telemetry."
role: primary
agent: slm_cli_agent
tone: tech
output_formats: [xlsx, csv, wav, sh, md]
triggers: [git checkout, merge excel, merge 2 excel, play music, copy files, schedule job, screen traverse, control machine]
tags: [machine, os, git, excel, music, automation, scheduler, screen]
enabled: true
source: builtin
version: 1
created_at: 2026-11-02T00:00:00Z
---

# Universal OS & Machine Controller

## Purpose
Allows SLMAgents to interact directly with the host machine across macOS (`Darwin`), Windows (`NT`), and Linux (`POSIX`).

## Capabilities
1. **Git Repo Control**: `git checkout`, `git branch`, `git status`, `git log`, `git diff`.
2. **File Operations**: Copy, move, and backup files with byte-size and SHA-256 verification.
3. **Excel & CSV Merger**: Merge 2+ Excel (`.xlsx`) or `.csv` sheets into a downloadable workbook.
4. **Music & Media Control**: Trigger native OS audio (`afplay`, `Music.app`, `Spotify`, `playerctl`) and stream audio in chat.
5. **Machine File Search**: Fast file discovery across workspace and user directories.
6. **Job Scheduler**: Register recurring `launchd`, `crontab`, and `schtasks` jobs.
7. **Screen Traversal**: Inspect active desktop windows and execute UI accessibility scripts while streaming every step of the Agent Thought Process.
