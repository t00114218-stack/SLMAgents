# How I Built a Pure-CPU Coding Agent for VS Code from Scratch: My Thought Process, the Plan, and Every Bug That Broke

*Notes from trying to make 0.8B–8B local CPU models feel like GitHub Copilot or Claude Code inside an IDE—without a GPU and without paying a cent in API tokens.*

**By Suryaprakash C V** · Creator of SLMAgents · December 2026

---

I wanted a coding agent inside VS Code and Antigravity that works the way I actually code every day. One single chat box on the side where I can say *"build me a Python loan calculator app"*, *"fix this traceback"*, or *"clean up the UI design"*—and it creates the files, sets up the Python virtual environment, runs the tests, fixes its own mistakes, and opens a live preview.

The catch was our one non-negotiable rule at SLMAgents: **it had to run 100% locally on an ordinary laptop CPU.** No cloud API keys. No GPU requirement. Just quantized local models between `0.8B` and `8B` parameters (`Qwen3.5-0.8B`, `Qwen2.5-Coder-1.5B-Instruct`, `Qwen2.5-Coder-3B-Instruct`, `Qwen3-4B-Instruct-2507`, `Qwen3-8B`) alongside our own specialist models (`SLMAgents-Text2SQL-R1-1.5B` for SQL and `SLMAgents-HSPNet` / `slm-hspnet-sentence-pointer` for zero-hallucination doc lookups).

If you have ever tried hooking a 1.5B or 3B local model up to an open-ended coding agent loop, you probably already know what happens: it takes four minutes to read the prompt, edits the wrong file, breaks working code while trying to fix a typo, and proudly says *"All done!"*

So before writing the engine, I stepped back and wrote down my thought process and a concrete plan from scratch. Here is how I thought about the problem, what the plan looked like, and the very real mess of bugs we had to solve once we actually used it day in and day out.

---

## Part 1: My Thought Process Before Writing Code

When you look at how cloud coding agents like Claude Code or GitHub Copilot Agent are built, they rely on one big luxury: a gigantic frontier model in a data center. Because the model is huge, you can stuff 15,000 tokens of system instructions, 20 tool definitions, directory trees, and chat history into every turn, and let the model figure out what tool to call next in a `while` loop.

Sitting down with a notebook and timing local CPU runs, three things became obvious right away:

1. **Reading huge prompts is what makes CPUs feel slow, not writing code.** On a normal laptop CPU, generating tokens runs at a very usable `25–75 tokens/sec`. What kills you is *prefill*—making the CPU chew through a 10,000-token system prompt on every single tool step. Five tool calls in a loop means waiting five minutes before anything useful happens.
2. **Small models write great code when you give them one small, clear job—and terrible code when you dump noise on them.** Hand `Qwen2.5-Coder-3B-Instruct` a focused 250-token prompt saying *"write a function with this signature that passes this check"*, and it nails it almost every time. Hand it six full files and fifteen JSON tool schemas, and it gets distracted, forgets variable names, or cuts off a closing brace.
3. **You can never trust a small model to grade its own homework.** A `0.8B` or `3B` model does not know when a task is too big for it. It doesn't know that a button it styled is white text on a white background, or that `import yaml` requires `pip install pyyaml`.

> That led to one simple rule that shaped everything else: **never waste CPU tokens asking a small neural model to decide or check something that normal deterministic code can verify in 25 milliseconds.**

---

## Part 2: The 6-Step Plan I Drew Up to Build It from Scratch

Instead of one big "let the LLM do everything" loop, I broke the coding agent down into six practical pieces where deterministic code does the heavy lifting around the small models:

### Step 1 — Put an instant router in front (`<35 ms`)
Before waking up any coder model, figure out what the user is actually asking for. Give the IDE three clear modes—**Ask** (just read and explain), **Plan** (sketch out the architecture and file changes before touching disk), and **Agent** (write, test, and run code). Add an **Orchestrator** option that automatically sends quick questions to `Qwen3.5-0.8B`, heavy code edits to `Qwen2.5-Coder-3B-Instruct` or `Qwen3-4B-Instruct-2507`, SQL queries to `SLMAgents-Text2SQL-R1-1.5B`, and doc questions to `SLMAgents-HSPNet`—while still letting the user pick a single CPU model or paste any Hugging Face `.gguf` link if they prefer.

### Step 2 — Keep a tiny, clean working memory instead of dumping whole files
Parse workspace files with an AST parser first and only feed the model a compact skeleton: imports, class and function names, HTML element IDs, and the exact lines selected in the editor—paired with a rolling 6-turn note tracking the active project folder, touched files, and last error. That keeps prompts tiny and fast on CPU while preserving conversation context.

### Step 3 — Treat small file edits differently from new app builds (and save Restore Points)
Changing ten lines in an existing file should apply a surgical `SEARCH/REPLACE` patch, not regenerate the whole project. Building a new app should pick the lightest architecture that fits (a single HTML/JS page for pure UI tools, a clean Python `.venv` project for scripts, or a lightweight stdlib Python + Web UI pair for full-stack apps). And before touching *any* file on disk, save an automatic Restore Point so the user can undo with one click.

### Step 4 — Build a closed-loop Python runner that creates `.venv` and fixes its own crashes
Don't stop when the model finishes printing Python code. Automatically create a local `.venv`, install needed packages, check syntax, check imports, run unit tests, and do a real smoke run of the app. If it crashes, pull out just the `±8` lines around the failing line in the traceback and give the model up to 3 focused repair tries. Most importantly: **score every retry** (`syntax OK -> imports OK -> how many tests passed`) and throw away any retry that makes the score worse.

### Step 5 — Verify Web UIs by actually simulating clicks and checking CSS, not just syntax
A webpage can have valid JavaScript syntax and still be completely broken or ugly. Build a tiny ~25 ms Node sandbox that loads the generated HTML/CSS, checks that all CSS variables exist and text has readable contrast, clicks the buttons, fills sample inputs, and checks that the output on screen actually updates.

### Step 6 — Keep the VS Code UI feeling alive and non-blocking
Give developers one clean chat box like Copilot or Claude Code: paste or attach files and screenshots, queue up your next message while a task is still running, see a collapsible live Thought Process and `+added / -removed` file diffs, and keep UI controls (scrolling, model switching, session history, Restore Points) instant even when the CPU is busy generating tokens.

On paper, that flow looked clean and simple:

```text
User Prompt / Active File / Pasted Error Screenshot
  │
  ├──► [Fast Pre-Check <35 ms] ──► Question only? Answer from cached context (Qwen3.5-0.8B, 0 edits)
  │
  ├──► [Save Restore Point] ─────► Surgical file patch OR right-sized new project (.venv / Web UI)
  │
  ├──► [Run Real Verifiers] ─────► Python 5-Gate .venv runner + ~25 ms Node DOM/CSS click simulator
  │
  └──► [Self-Correct if Broken] ─► Grab ±8 lines around crash -> retry up to 3x (never regress tests)
                                    │
                                    ▼
                        Show +added/-removed Diffs + Live App Preview
```

---

## Part 3: That Was the Plan. Here Is What Actually Broke (and How We Solved It)

Plans are great until you open VS Code and start throwing real, messy prompts at your own plugin for hours. Almost immediately, edge cases I hadn't thought of started popping up. Every single issue below happened to us during real testing—here is what went wrong and how we fixed each one.

### 1. Asking *"is this a python based app?"* caused an 87-second rewrite of 4 files
- **What went wrong:** I had just built a Python + Web app in `Agent` mode, and I casually asked in chat: *"is this a python based app?"* Because an active project was open in the session, the router assumed I wanted to modify the app. It woke up `Qwen3-4B-Instruct-2507`, ran for 11 steps (87 seconds!), and started editing `engine.py`, `server.py`, `index.html`, and `app.js` to add an `is_python_based` API endpoint! Even funnier, when I made a typo and asked *"how to run iit"*, it spent nearly five minutes explaining how to apply to the Indian Institutes of Technology.
- **How we solved it:** We put a read-only question guard right at the front of `Agent` mode. If a prompt is asking a question (`is`, `are`, `does`, `what`, `why`, `how`, `where`) without asking to change or build anything, it skips the code architect completely and answers from the cached file list on `Qwen3.5-0.8B` in **2 steps (~5.9 seconds) with zero file edits**. And fuzzy typo cleanup now catches *"how to run iit"* in under 50 ms and prints the exact `.venv` command for your current project.

### 2. It kept opening a regular `0–9` calculator when I asked for a Loan Calculator
- **What went wrong:** Two bugs collided here. First, I built a regular `calculator_app`. Next, I asked for a *"loan calculator app"*. Because VS Code still had `calculator_app` open, the agent created the new folder nested *inside* `calculator_app/loan_calculator_app`—and when I asked to run the loan calculator, its folder matcher gave `calculator_app` a bonus for being the open root folder (`55` points vs `50`), so it kept launching the old calculator! Second, when smaller models saw the word "calculator", they sometimes defaulted to drawing a `0–9` arithmetic keypad instead of Loan Amount, Interest Rate, Term, and Monthly EMI fields.
- **How we solved it:** We taught the workspace resolver to recognize generated app folders so new apps always become clean siblings under `~/Documents/SLMAgents_Projects/<app_name>`, fixed multi-word matching so `loan_calculator_app` cleanly outscores `calculator_app` (`106 > 74`), and added a domain check inside our UI verifier that rejects `0–9` keypads on Loan/Mortgage/EMI apps and actually tests EMI math (`principal=100000, rate=6.5%, term=10`).

### 3. Follow-up coding messages randomly turned into a 12-slide presentation
- **What went wrong:** Every once in a while, typing a follow-up like *"explain details"* or *"review this"* in the middle of building an app would return a 12-slide presentation report titled `Attached_Document` instead of code.
- **How we solved it:** Digging into `state_machine.py`, we found that the assistant's own previous Markdown answer was being copied into `fallback_doc`, tricking our document-reader pipeline into thinking the user had uploaded a file—while slide-formatting instructions were sitting inside the global system prompt. Separating real user file attachments from chat history and gating slide rules behind explicit export requests killed this bug permanently.

### 4. Python apps wouldn't run: missing `.venv`, mismatched package names, and `input()` hangs
- **What went wrong:** Early on, asking to run a generated Python app fell flat because there was no virtual environment created for the project, imports like `import yaml` or `import PIL` or `import cv2` failed (since their `pip` names are `pyyaml`, `pillow`, and `opencv-python`), and CLI apps with top-level `input()` froze the background test runner forever waiting for keyboard input.
- **How we solved it:** We built `python_env_runner.py` and `python_self_corrector.py`. Now every Python project automatically gets an isolated `.venv`, an AST scanner maps 35+ tricky import names to their real PyPI packages before installing, top-level unguarded `input()` calls are caught before execution, and smoke runs execute with `stdin=DEVNULL` alongside automated `unittest` checks.

### 5. Clicking Stop broke the next turn (`code: null`), and restarting servers hit `Address already in use`
- **What went wrong:** I clicked the red **Stop** button while a task was running and typed *"kill this and start the app.. http://127.0.0.1:50184"*. Instead of restarting, the chat showed `SLMAgents local engine stopped (code: null)`, and running the server in the terminal crashed with `Errno 48: Address already in use`.
- **How we solved it:** The Stop bug turned out to be a classic async race in `extension.js`: when we killed the old Python child process and immediately spawned a new one, the old process's delayed `close` event fired a few milliseconds later and set our global `mcpProc = null`, orphaning the brand-new engine! Tying each `close` listener strictly to its own child instance fixed the race. For servers, we enabled `SO_REUSEADDR`, added automatic free-port fallback, and taught the router to handle *"kill port 50184 and restart"* by cleanly terminating the old listener PID and refreshing Live Preview.

### 6. Pasting an error screenshot didn't fix the bug
- **What went wrong:** When something breaks, the most natural thing a developer does is screenshot the terminal or browser error, paste it into chat, and say *"fix this"*. Because our fast CPU coder models are text-only GGUF models rather than heavy cloud vision models, they couldn't read the screenshot.
- **How we solved it:** We wired offline CPU `RapidOCR` (`rapidocr_onnxruntime`) into the attachment pipeline. Whenever you paste an image into chat, RapidOCR extracts the text locally on CPU in milliseconds, pulls out any `File "...", line N` stack frames or port errors, and hands the exact broken file and line number straight to the code healer.

### 7. A simple HTML UI took 11 minutes (`652s`) because it tried building a 9-file Flask backend
- **What went wrong:** Asking for a simple interactive web UI originally ran our full 3-phase, 9-file Python server + test pipeline. On a 2-vCPU profile, chewing through 1,900-token repair prompts slowed generation down to `3.3 tok/s` (`652.8s` total!)—only to fail at the end because `flask` wasn't installed.
- **How we solved it:** We split app building into right-sized tracks upfront: pure frontend requests use a compact ~140-token single-pass HTML/CSS/JS builder (`build_fast_web_ui_app`), while full-stack requests use Python's built-in `ThreadingHTTPServer` with zero external web framework dependencies. Web UI build + verification time dropped from **652.8 seconds to 18.5 seconds**.

### 8. Web pages passed syntax checks with invisible white buttons and dead click handlers
- **What went wrong:** At one point I asked the agent 4 or 5 times across different sessions to fix a broken UI, and it kept saying *"Verified!"* even though nothing worked on screen. Why? Because `node --check` only checks JS syntax. It didn't catch a truncated CSS variable (`background: var(--btn-)`) that painted white text on white buttons, it didn't catch inline `onclick="calculate()"` attributes failing because `calculate` was hidden inside a `DOMContentLoaded` callback, and it didn't catch code writing `resultDiv.value = 42` on a `<div>` instead of `textContent`. (Even our static JS scanner once got tripped up by quote characters inside regexes like `str.replace(/"/g, '')`!)
- **How we solved it:** That frustration is why we built `ui_design_critic.py`. In ~25 ms inside Node's built-in `vm` module—no headless Chrome download needed—it checks that every `var(--...)` CSS variable is defined, checks WCAG text contrast so buttons are never invisible, scores layout quality from `0–100`, auto-exposes closure-trapped click handlers, types test numbers into inputs, clicks the buttons, and verifies the DOM actually changes before marking the build green.

### 9. Laptop CPU speed stuttered until we stopped threads from spilling onto efficiency cores
- **What went wrong:** On modern hybrid laptops (Performance cores + Efficiency cores), local GGUF inference had weird startup pauses and uneven token speeds.
- **How we solved it:** During token generation, all threads synchronize at every transformer layer—so even one thread landing on a slow Efficiency core drags the whole model down to E-core speed. Pinning `llama.cpp` strictly to pure-CPU physical performance cores in `gguf_cpu.py` bumped `Qwen3.5-0.8B` up to **70–75 tok/s** and made 3B–4B coder responses smooth and predictable.

### 10. Early IDE UX friction: lost chats on tab switch, auto-scroll fighting me, and tiny fonts
- **What went wrong:** Our first VS Code panel had multiple separate input boxes instead of one chat box. Worse, if you clicked over to the VS Code File Explorer and came back, your entire conversation vanished! And while a model was generating, a 1-second progress timer kept forcing `scrollTop = scrollHeight`, yanking the screen back to the bottom every time I tried to scroll up to read code—all rendered in tiny `10px` fonts.
- **How we solved it:** We stripped the UI down to one clean chat input with file drag-and-drop/paste and message queuing while busy, enabled `retainContextWhenHidden: true` backed by persistent disk sessions (`~/.slm_harness/ide_sessions.json`), bumped typography to a comfortable `13.8px`, added Copilot-style `+added / -removed` file diff cards, and made auto-scroll smart: the instant you scroll up, auto-scroll lets go and shows a small floating `↓ Latest` pill.

### 11. Model switching got stuck on Orchestrator, and 8B models dead-ended on 8 GB laptops
- **What went wrong:** Trying to switch the dropdown from `Orchestrator` to a specific CPU model while the engine was busy didn't register because the UI waited on the single-threaded Python stdio pipe. And if someone selected `Qwen3-8B` on an 8 GB RAM laptop without enough free memory headroom, every turn failed with a red download/RAM error box.
- **How we solved it:** Model selection now commits locally in under 1 ms in the extension host and rides along with the very next turn, displays exact model names (no vague aliases), and checks free RAM headroom first—gracefully stepping down to `Qwen2.5-Coder-3B-Instruct` or `Qwen2.5-Coder-1.5B-Instruct` instead of leaving the user stuck.

### 12. Restore Points disappeared right when Live Preview was focused
- **What went wrong:** Whenever a UI change looked bad in the Live App Preview tab and I clicked **Restore** to roll back, the restore list came up empty—or hung waiting if the model was still streaming tokens.
- **How we solved it:** In VS Code, clicking a webview preview tab makes `vscode.window.activeTextEditor` become `undefined`, so the extension forgot which project folder it was looking at! And listing checkpoints was routing through the busy Python pipe. We saved the active project path directly inside the session store, put a clear **Checkpoint saved · Restore · History (N)** bar right inside every code reply, and read checkpoint snapshots directly from disk in Node.js in under 1 ms.

### 13 & 14. Specialist SQL foreign keys, pointer bounds, and leftover scratch folders
- **What went wrong:** Two smaller harness issues surfaced during full-stack app tests: SQLite tables using inline `user_id INT REFERENCES users(id)` syntax missed join hints in `SLMAgents-Text2SQL-R1-1.5B`, and scratch tool runs left temporary folders cluttering the workspace.
- **How we solved it:** We expanded the SQL schema parser to catch inline column `REFERENCES` constraints with a mandatory read-only `EXPLAIN QUERY PLAN` check before returning any query (alongside strict sentence-ID bounds checks in `SLMAgents-HSPNet`), and added `SessionWorkspaceManager` so scratch runs clean themselves up automatically while real IDE projects stay neatly organized under `~/Documents/SLMAgents_Projects/`.

---

## Where Things Stand Today

| Everyday Task in VS Code | Where We Started | After the 6-Step Plan & Fixes (`v0.3.0`) |
| :--- | :--- | :--- |
| **Building & verifying a Web UI** | `652.8 s` (9-file Flask scaffold that crashed) | **`18.5 s`** single-pass build + `~25 ms` DOM/CSS click critic |
| **Asking *"is this a python based app?"*** | `87.0 s` (rewrote 4 project files by mistake) | **`5.9 s`** cached context answer on `Qwen3.5-0.8B` (**0 edits**) |
| **Running & fixing a Python app** | No `.venv`, crashed on `yaml`/`PIL` & port `Errno 48` | Auto `.venv` + 35-pkg resolver + 5-gate monotonic repair |
| **Debugging an error screenshot** | Ignored by text-only CPU models | Offline CPU `RapidOCR` extracts file & line -> surgical patch |
| **Undoing a bad edit mid-run** | Empty list when Preview tab had focus | `<1 ms` direct Node disk Restore Points + inline 1-click undo |

Building this made me appreciate one thing more than anything else: small local models aren't "too dumb for coding." When they fail inside an IDE, nine times out of ten it's because we handed them noisy context, skipped real execution checks, or asked a 1.5B model to do routing jobs that 50 lines of deterministic Python or Node can do in a few milliseconds.

Once you surround small CPU models with a thoughtful plan—fast routing, compact context, real `.venv` and DOM testing, monotonic retries, and instant rollbacks—you get a local coding assistant you can actually enjoy using every day on hardware you already own, completely free.

---

- **VS Code Extension:** https://marketplace.visualstudio.com/items?itemName=slmagents.slmagents-coding-studio
- **Live Article:** https://www.slmagents.ai/ide_plugin_blog.html
- **GitHub Repository (MIT):** https://github.com/SLMAgentsLab/SLMAgents

— **Suryaprakash C V** (`slmagents.ai`)
