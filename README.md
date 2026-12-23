---
title: "SLMAgents: Autonomous Local AI Agents on Standard CPUs"
emoji: 🎯
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
github_repo: SLMAgentsLab/SLMAgents
---

# SLMAgents — Autonomous Local AI Agents on Standard CPUs

<!-- Download & install counter badges hidden temporarily (uncomment to restore):
[![Downloads](https://img.shields.io/endpoint?style=flat-square&cacheSeconds=300&url=https%3A%2F%2Fraw.githubusercontent.com%2FSLMAgentsLab%2FSLMAgents%2Ftraffic-data%2Fbadge_downloads.json)](https://www.slmagents.ai/#ecosystem-spotlight)
[![VS Code Installs](https://img.shields.io/visual-studio-marketplace/i/slmagents.slmagents-coding-studio?style=flat-square&label=VS%20Code%20Installs&color=059669)](https://marketplace.visualstudio.com/items?itemName=slmagents.slmagents-coding-studio)
-->
[![VS Code Marketplace](https://img.shields.io/visual-studio-marketplace/v/slmagents.slmagents-coding-studio?style=flat-square&label=VS%20Code%20Marketplace&color=007ACC)](https://marketplace.visualstudio.com/items?itemName=slmagents.slmagents-coding-studio)
[![GitHub Stars](https://img.shields.io/github/stars/SLMAgentsLab/SLMAgents?style=flat-square&label=Stars&color=f59e0b)](https://github.com/SLMAgentsLab/SLMAgents/stargazers)
[![Contribute](https://img.shields.io/badge/Contribute-good%20first%20issues-059669?style=flat-square)](https://github.com/SLMAgentsLab/SLMAgents/contribute)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Pure CPU](https://img.shields.io/badge/Hardware-Pure%20CPU%20(0%20GPU)-09090b?style=flat-square)](#pure-cpu-ram-profiles)
[![Open in Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/spcv/SLM-Agents)
[![Models on HF](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg)](https://huggingface.co/slmagents)

> **Our Goal — Capable, Private AI for All People at Zero Cost:** Make powerful AI available to everyone on everyday laptop and server CPUs — running 27 autonomous AI agents 100% offline with zero GPU requirement, zero cloud subscriptions, and $0 API token cost, built openly with an open-source community.  
> Powered by hybrid pure-CPU `llama.cpp` GGUF (`n_gpu_layers=0`), quantized INT4/INT8 ONNX Runtime, and **HSPNet v2.1** (353 MB generation-free CPU RAG).

🌐 **Website & Installers**: [www.slmagents.ai](https://www.slmagents.ai/) · 🤗 **Live Demo**: [Hugging Face Space](https://huggingface.co/spaces/spcv/SLM-Agents) · 🤝 **Contribute**: [CONTRIBUTING.md](./CONTRIBUTING.md) & [`good first issue`s](https://github.com/SLMAgentsLab/SLMAgents/contribute)  
⭐ *If zero-cost offline CPU AI is useful to you, please **Star** this repo and click **Watch → Custom → Releases** to get notified of new offline models & agents!*

---

## 60-Second Quick Start (Try Locally at Full CPU Speed)

### Option 1: VS Code Coding Agent Extension *(v0.3.0 · Live on VS Code Marketplace)*
Install [**SLMAgents — Pure-CPU Coding Agent & Test Verifier**](https://marketplace.visualstudio.com/items?itemName=slmagents.slmagents-coding-studio) (`code --install-extension slmagents.slmagents-coding-studio`) directly from the Visual Studio Code Extensions view · [Release Notes v0.3.0](https://www.slmagents.ai/release_ide_v0_3.html) · [Developer Blog](https://www.slmagents.ai/ide_plugin_blog.html).

### Option 2: One-Click Native OS Installers *(No Python Setup Required)*
Download the standalone app + `./slm` CLI for **macOS (`.dmg`)**, **Windows (`.exe`)**, or **Linux (`.AppImage`)** from [www.slmagents.ai/#os-installers](https://www.slmagents.ai/#os-installers) or the [GitHub Releases](https://github.com/SLMAgentsLab/SLMAgents/releases) page.

### Option 3: Install Individual Agents from PyPI (`v0.2.0`)
```bash
pip install slm-sentence-pointer slm-text-to-sql slm-orchestrator slm-rag slm-summarizer slm-cli-agent slm-code-interpreter slm-document-parser slm-db-migration slm-embeddings slm-math
```

### Option 4: Clone & Run the Full 27-Agent Harness (`./slm`)
```bash
git clone https://github.com/SLMAgentsLab/SLMAgents.git
cd SLMAgents
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Inspect CPU cores, SIMD (NEON/AVX2/VNNI), RAM watermarks & installed models
./slm doctor

# 2. Download quantized pure-CPU models (~4.7 GB balanced profile)
python download_models.py --profile balanced

# 3. Launch Interactive Terminal Chat, Local Web Chat, or MCP Server
./slm chat                        # Rich terminal TUI with @file attachments
./slm serve --port 7860           # Local Web Chat (http://127.0.0.1:7860/chat.html) + OpenAI /v1 API
./slm mcp-serve                   # Native stdio MCP Server for Claude Desktop, Cursor & CLI agents
```

---

## What's New: VS Code & Antigravity Pure-CPU Coding Agent (`v0.3.0`)

**SLMAgents Coding Studio (`v0.3.0`)** brings a full self-correcting Pure-CPU coding agent (`Agent`, `Plan`, and `Ask` modes) directly into **Visual Studio Code** and **Google Antigravity IDE** at **$0.00 API cost**:

- 🧩 **VS Code Marketplace**: [`slmagents.slmagents-coding-studio`](https://marketplace.visualstudio.com/items?itemName=slmagents.slmagents-coding-studio) · [GitHub Release (`ide-plugins-v0.3.0`)](https://github.com/SLMAgentsLab/SLMAgents/releases/tag/ide-plugins-v0.3.0)
- 📋 **Release Notes & Engineering Story**: [v0.3.0 Release Notes](https://www.slmagents.ai/release_ide_v0_3.html) · [How We Built a Pure-CPU Coding Agent from Scratch](https://www.slmagents.ai/ide_plugin_blog.html)
- ⚙️ **Key Capabilities**: 5-gate `.venv` Python self-corrector + 35-package PyPI import resolver, `~25 ms` Headless Node `vm` UI & WCAG Design Critic (`18.5s` single-pass Web UI builds), `~5.9s` cached session Q&A (`0` unintended file edits), offline `RapidOCR` screenshot traceback debugging, `<1 ms` Code Restore Points, and `SLM Orchestrator` routing across `Qwen3.5-0.8B`–`Qwen3-8B`, `SLMAgents-Text2SQL-R1-1.5B`, and `SLMAgents-HSPNet`.

---

## What's New in v2.1: HSPNet (`slm_sentence_pointer`) — Generation-Free CPU RAG

Standard RAG pipelines run two heavy stages after retrieval: a pairwise cross-encoder reranker and a slow causal LLM that regenerates text already sitting in your documents.

**HSPNet** ([`slm_sentence_pointer/`](./slm_sentence_pointer)) replaces **both** with a **353 MB INT8 ONNX hierarchical pointer-offset network** that pinpoints exact sentence indices and character spans directly on CPU with **zero LLM token generation** and **zero hallucinated numbers**.

- 🤗 **INT8 ONNX Weights**: [`slmagents/slm-hspnet-sentence-pointer-onnx`](https://huggingface.co/slmagents/slm-hspnet-sentence-pointer-onnx)
- 📄 **Research Paper**: [HSPNet Technical Paper](https://www.slmagents.ai/hspnet_paper.html) · [Release Notes v2.1](https://www.slmagents.ai/release_v2_1.html)
- 🧪 **Live Browser Tester**: [Sentence Pointer Demo](https://www.slmagents.ai/sentence_pointer.html)

```python
from slm_sentence_pointer import SLMSentencePointer

pointer = SLMSentencePointer()
result = pointer.answer(
    query="What is the minimum monthly balance for Classic Savings?",
    documents=["Classic Savings requires an average monthly balance of INR 10,000 in metro branches and INR 5,000 in semi-urban branches."],
)
print(result["answer"])
```

---

## Why SLMAgents?

Small Language Models (`0.8B–8B`) fail when dropped into prompt-heavy loops built for 200B cloud APIs. **SLMAgents** moves reliability into the **10-Plane Pure-CPU Harness (`slm_harness`)**:

| Capability | Cloud API Wrappers | **SLMAgents 2.1 (`slm_harness`)** |
| :--- | :--- | :--- |
| **Hardware Required** | GPU cluster / paid API | **Standard CPU (`n_gpu_layers=0`)** — Apple Silicon, Intel, AMD |
| **Privacy & Offline** | Data leaves your machine | **100% Air-Gapped Local** — zero API keys, zero telemetry |
| **Routing Latency** | 500–2,000 ms LLM router call | **`<35 ms`** 4-stage Cascade Router (MIME → FTS5 → Embeddings → 0.8B Trie) |
| **Structured JSON** | Prompt praying + retries | **Token-level GBNF JSON-Schema grammar** + RFC 8259 repair |
| **Output Verification** | None | **Self-healing verifiers** (SQLite EXPLAIN, Python AST sandbox, SymPy, Citations) |
| **RAM Governance** | OOM crashes on laptops | **Watermark LRU `MemoryArena`** (`2.6 GB` / `4.7 GB` / `8.2 GB` hard caps) |
| **OpenAI & MCP Native** | Separate adapters | Built-in **`/v1/chat/completions`**, **`/v1/embeddings`**, and **`./slm mcp-serve`** |

---

## Headless CLI, Unix Pipes & OpenAI `/v1` API

```bash
# Exact symbolic math & equation solving
./slm ask "Solve 3*x + 9 = 30"

# Unix stdin pipe with strict JSON-Schema constrained output
cat broken.json | ./slm ask "Extract clean record" --schema '{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}'

# Query local SQLite databases directly (verified before returning)
./slm ask -f sales.db "Top 5 customers by revenue in 2025"

# OpenAI-compatible local endpoints (drop-in base_url="http://127.0.0.1:7860/v1")
./slm serve --host 127.0.0.1 --port 7860
```

---

## 10-Plane Pure-CPU Systems Architecture (`slm_harness/`)

| Plane | Subsystem | Capabilities |
| :--- | :--- | :--- |
| **Plane 1** | **Agentic Kernel** (`kernel/`) | Typed `EventBus`, `TurnStateMachine` (`FAST_DIRECT`, `REACT_LOOP`, `PLAN_DAG`, `EVALUATOR_OPTIMIZER`), SQLite WAL `CheckpointStore`, `/fork`, `/rewind`, `/undo` `ShadowSnapshotVFS`, mid-flight `SteerQueue` |
| **Plane 2** | **Constrained Decoding & Tools** (`runtime/constrained.py`, `tools/`) | JSON Schema → GBNF (`LlamaGrammar`), ONNX Token-Trie `ONNXPrefixEnumMasker`, RFC 8259 JSON repair, semantic `ToolRegistry`, MCP client & stdio server |
| **Plane 3** | **Context Engineering** (`context/`) | Static-prefix KV-cache `ContextCompiler`, content-addressed `ArtifactStore` (`artifact://<sha12>`), 256-token chunked prefill, `/compact` episodic summarizer |
| **Plane 4** | **4-Tier Cognitive Memory** (`memory/`) | T1 `TurnBlackboard`, T2 SQLite WAL `SessionMemoryManager`, T3 `HybridVectorFTS` (FTS5 BM25 + dense ONNX embeddings + RRF + INT8 reranker), T4 `ProceduralMemory` (`SLM.md`) |
| **Plane 5** | **Pure-CPU Compute & Multimodal** (`runtime/`) | P-core/SIMD thread auto-tuner, LRU `MemoryArena` RAM Governor with OOM tier step-down (`8B → 4B → 3B → 0.8B`), `<40ms` `CancellationToken`, `GGUFCPUBackend`, `ONNXCPUBackend`, `SLM Speech Engine` (STT), `SLM Vision Engine` (OCR + Vision) |
| **Plane 6** | **Cascade Router & DAG** (`orchestrator/`) | `<35ms` 4-stage `CascadeRouter`, topological `DAGScheduler`, declarative `.slm/skills/*/SKILL.md` loader, 27 standalone `slm_*` specialists |
| **Plane 7** | **Self-Healing Verifiers** (`verifiers/`) | `StreamDegenerationGuard`, sandboxed Python AST/exec verifier, live read-only SQLite verifier with Levenshtein column auto-suggestions, JSON Schema verifier, `[1]` RAG citation grounder, SymPy verifier, Playwright UI Critic |
| **Plane 8** | **Governance & HITL** (`governance/`) | `L0_PURE`–`L4_SYSTEM_OR_NET` risk policy, `WorkspaceJail`, POSIX `rlimit` subprocess sandbox, secret/PII scrubber (API keys, HF/PyPI tokens, SSN, Luhn cards), interactive `ApprovalBroker` & `ClarificationBroker` |
| **Plane 9** | **Unified Surfaces** (`surfaces/`, `website/`) | Interactive Rich TUI (`./slm chat`), Unix CLI (`./slm ask`), 100% air-gapped Web Chat (`chat.html`), OpenAI `/v1/*` API, `./slm mcp-serve` |
| **Plane 10** | **Telemetry & Ops** (`telemetry/`) | Hierarchical Waterfall Span Tracer (`/trace`), `./slm doctor`, `./slm bench`, quantized-only `download_models.py` & FP32 duplicate pruner (`./slm models --check-dups`) |

### Pure-CPU RAM Profiles

| Profile | Hard RAM Cap | Runtime Engine Tier | Target Hardware |
| :--- | :--- | :--- | :--- |
| **`lite`** | **2.6 GB** | **SLM Fast Engine** (`0.8B–1.5B` INT4 ONNX) + **HSPNet** / **SLMAgents-Text2SQL-R1-1.5B** | 8 GB RAM laptops, CI runners, edge VMs |
| **`balanced`** *(default)* | **4.7 GB** | **SLM Core Engine** (`3B–4B` Quantized CPU, ~24–26 tok/s) + **HSPNet** / **SLMAgents-Text2SQL-R1-1.5B** | 16 GB RAM laptops & workstations |
| **`power`** | **8.2 GB** | **SLM Power Engine** (`8B` Quantized CPU, hybrid reasoning) + **HSPNet** / **SLMAgents-Text2SQL-R1-1.5B** | 24 GB+ RAM multi-core desktops |

---

## All 27 Specialist Agents (`slm_*`)

| Package | Specialty | Install / Usage |
| :--- | :--- | :--- |
| [**`slm_harness`**](./slm_harness) | **10-Plane Pure-CPU Agent Harness (`./slm`)**: Cascade Router, GBNF grammars, `MemoryArena`, Verifiers, MCP & OpenAI `/v1` server | `pip install -e ./slm_harness` |
| [**`slm_sentence_pointer`**](./slm_sentence_pointer) | **NEW v2.1 · HSPNet Pointer-Offset RAG**: 353 MB INT8 ONNX generation-free CPU RAG with exact verbatim span grounding | `pip install slm-sentence-pointer` |
| [**`slm_orchestrator`**](./slm_orchestrator) | Autonomous multi-agent router & topological DAG workflow engine | `pip install slm-orchestrator` |
| [**`slm_rag`**](./slm_rag) | Local CPU RAG engine with hybrid BM25 + dense vectors, context distillation & `[1]` citation grounding | `pip install slm-rag` |
| [**`slm_text_to_sql`**](./slm_text_to_sql) | Reasoning Text-to-SQL powered by [**`SLMAgents-Text2SQL-R1-1.5B`**](https://huggingface.co/slmagents/SLMAgents-Text2SQL-R1-1.5B) ([GGUF](https://huggingface.co/slmagents/SLMAgents-Text2SQL-R1-1.5B-GGUF) · [MLX](https://huggingface.co/slmagents/SLMAgents-Text2SQL-R1-1.5B-MLX-8bit) · [ONNX](https://huggingface.co/slmagents/SLMAgents-Text2SQL-R1-1.5B-ONNX)) | `pip install slm-text-to-sql` |
| [**`slm_summarizer`**](./slm_summarizer) | Single-pass & Map-Reduce hierarchical document summarization | `pip install slm-summarizer` |
| [**`slm_cli_agent`**](./slm_cli_agent) | Natural-language to safe shell command translator with destructive-command blocklist | `pip install slm-cli-agent` |
| [**`slm_code_interpreter`**](./slm_code_interpreter) | Sandboxed Python code generation, execution & traceback self-repair | `pip install slm-code-interpreter` |
| [**`slm_document_parser`**](./slm_document_parser) | Layout-aware PDF/DOCX/PPTX/Excel visual chunker & structured exporter | `pip install slm-document-parser` |
| [**`slm_db_migration`**](./slm_db_migration) | Schema diffing & Alembic/SQL migration generator verified in SQLite | `pip install slm-db-migration` |
| [**`slm_git_repo_manager`**](./slm_git_repo_manager) | Safe git status, diff summarization, conventional commits & conflict helper | `pip install -e ./slm_git_repo_manager` |
| [**`slm_json_cleaner`**](./slm_json_cleaner) | Quote-aware malformed JSON & LLM output repair to strict schemas | `pip install -e ./slm_json_cleaner` |
| [**`slm_vision_parser`**](./slm_vision_parser) | Local OCR (RapidOCR) & vision analysis for screenshots, receipts & diagrams | `pip install -e ./slm_vision_parser` |
| [**`slm_data`**](./slm_data) | Multi-format CSV/TSV/Excel/Parquet/JSON statistical analyst & query runner | `pip install -e ./slm_data` |
| [**`slm_math`**](./slm_math) | Exact symbolic algebra, calculus & arithmetic verification via SymPy | `pip install slm-math` |
| [**`slm_security`**](./slm_security) | PII/secret redactor (Luhn cards, API/HF/PyPI/AWS keys) & injection auditor | `pip install -e ./slm_security` |
| [**`slm_embeddings`**](./slm_embeddings) | Fast batched 384-d quantized ONNX embeddings & cosine similarity server | `pip install slm-embeddings` |
| [**`slm_pdf`**](./slm_pdf) | Local PDF extraction & grounded document Q&A | `pip install -e ./slm_pdf` |
| [**`slm_pkb`**](./slm_pkb) | Obsidian/Markdown vault indexer with neural semantic backlink discovery | `pip install -e ./slm_pkb` |
| [**`slm_memory`**](./slm_memory) | Isolated SQLite WAL entity, preference & multi-turn session memory store | `pip install -e ./slm_memory` |
| [**`slm_task_planner`**](./slm_task_planner) | Goal decomposition into ordered multi-agent task DAGs | `pip install -e ./slm_task_planner` |
| [**`slm_email`**](./slm_email) | PII-scrubbed email triage, spam/phishing detection, action extraction & drafting | `pip install -e ./slm_email` |
| [**`slm_meeting`**](./slm_meeting) | Speaker-attributed transcript distillation into Markdown action/decision tables | `pip install -e ./slm_meeting` |
| [**`slm_voice`**](./slm_voice) | Local quantized ONNX speech-to-text & voice command pipeline | `pip install -e ./slm_voice` |
| [**`slm_translation`**](./slm_translation) | Offline multilingual translation across global & Indian languages | `pip install -e ./slm_translation` |
| [**`slm_web_agent`**](./slm_web_agent) | Headless Playwright browser automation & interactive DOM extraction | `pip install -e ./slm_web_agent` |
| [**`slm_web_scraper`**](./slm_web_scraper) | Noise-filtering HTML cleaner & schema-based structured extractor | `pip install -e ./slm_web_scraper` |
| [**`slm_search_orchestrator`**](./slm_search_orchestrator) | Multi-query search decomposition & local synthesis orchestrator | `pip install -e ./slm_search_orchestrator` |

---

## Python SDK Examples

```python
# 1. Route prompts across custom agents
from slm_orchestrator import SLMOrchestrator
orch = SLMOrchestrator()
selected = orch.route(
    agents=[
        {"name": "Billing Support", "description": "Handles invoices and payments"},
        {"name": "General Chat", "description": "General product questions"},
    ],
    question="I need help with my invoice",
)

# 2. Grounded Local RAG with Streaming
from slm_rag import SLMRag
rag = SLMRag()
answer = rag.answer(
    chunks=["NebulaCorp flagship product is AegisShield, released in 2025."],
    question="What is their flagship product?",
)

# 3. Verified Text-to-SQL
from slm_text_to_sql import SLMTextToSQL
sql_agent = SLMTextToSQL()
query = sql_agent.generate_sql(
    schema="CREATE TABLE employees (id INT, name VARCHAR(50), salary INT);",
    question="Get the names of employees earning more than 50000.",
)
```

---

## Research Papers & Benchmarks

1. **HSPNet: Hierarchical Sentence and Word-Offset Pointer Networks for Extractive RAG on Pure CPU** — [Read Paper](https://www.slmagents.ai/hspnet_paper.html)
2. **Building a 10-Plane Local AI Agent Harness at $0 Cost (0.8B–8B SLMs)** — [Read Paper](https://www.slmagents.ai/harness_blog.html)
3. **Context Distillation for CPU RAG: Controlled Study on Sub-3B Models** — [Read on Medium](https://medium.com/@slmagents/context-distillation-for-cpu-rag-a-controlled-study-on-sub-3b-models-f9244339c09f)

---

## Running the Test Suite

```bash
SLM_OFFLINE=1 python -m unittest discover -s tests -v
```

Covers all **10 harness planes**, all **27 specialist agents**, `DynamicBatchEngine`, Playwright Canvas UI verification, security/PII guards, and live pure-CPU ONNX inference (`82/82` passing).

---

## Contributing & License

Issues, benchmarks on your CPU hardware, and PRs are always welcome!  
Released under the [**MIT License**](./LICENSE).
