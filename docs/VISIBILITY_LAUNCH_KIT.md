# SLMAgents Visibility & Download Growth Launch Kit

Ready-to-paste copy, GitHub metadata, Hugging Face model card snippets, Awesome-list PR entries, and community launch posts tailored specifically for **SLMAgents v2.1** (`slm_harness` + **HSPNet** + 27 CPU agents).

---

## 1. GitHub Repository Settings (5-Minute Setup on `t00114218-stack/SLMAgents`)

Go to **Repo → About (gear icon)** and paste:

- **Description**:
  ```text
  Run 27 autonomous local AI agents 100% offline on standard CPUs (0 GPU, $0 API cost) — llama.cpp GGUF, INT4/INT8 ONNX, HSPNet CPU RAG, Text-to-SQL & MCP server.
  ```
- **Website**:
  ```text
  https://www.slmagents.ai
  ```
- **Topics (all 20 slots)**:
  ```text
  ai-agents, agents, slm, small-language-models, local-ai, offline-ai, cpu-inference, llama-cpp, gguf, onnx, rag, text-to-sql, mcp, mcp-server, agentic-ai, llm, python, pypi, privacy-first, open-source
  ```
- **Settings → Features**:
  - Enable **Discussions**
  - Pin a starter discussion titled: **`Welcome! Share your CPU hardware & tok/s benchmarks here`**

### GitHub Release `v2.1.0` Template (Attach `.dmg`, `.exe`, `.AppImage`)

- **Tag**: `v2.1.0`
- **Title**: `SLMAgents v2.1.0 — HSPNet Generation-Free CPU RAG & 10-Plane Agent Harness`
- **Body**:
  ```markdown
  ## Highlights in v2.1.0

  - **NEW · HSPNet (`slm_sentence_pointer`)**: 353 MB INT8 ONNX hierarchical sentence & word-offset pointer network for generation-free, reranker-free RAG on pure CPU ([Model on HF](https://huggingface.co/slmagents/slm-hspnet-sentence-pointer-onnx) · [Paper](https://www.slmagents.ai/hspnet_paper.html)).
  - **27 Verified Pure-CPU Specialist Agents**: Hardened security/PII redaction (Luhn card validation, HF/PyPI/API key scrubbing, safe git subprocesses), exact SymPy math verification, real quantized ONNX neural embeddings, and 82/82 automated tests passing.
  - **10-Plane Pure-CPU Harness (`slm_harness`)**: `<35ms` Cascade Router, GBNF JSON-Schema constrained decoding, Watermark LRU `MemoryArena`, OpenAI `/v1` server, and native stdio MCP server (`./slm mcp-serve`).

  ### Download & Run Locally (No GPU Required)
  Our hosted Hugging Face Space runs on limited free-tier CPU & RAM — grab the native installer below for full local speed and 100% privacy:
  - **macOS (Apple Silicon & Intel)**: `SLMAgents-2.0-macOS-Installer.dmg`
  - **Windows 10/11 (x86_64)**: `SLMAgents-2.0-Windows-Setup.exe`
  - **Linux (x86_64 & ARM64)**: `SLMAgents-2.0-Linux-x86_64.AppImage`
  ```

---

## 2. Hacker News (`Show HN`) Draft

- **Title** *(keep under 80 chars, factual, zero hype)*:
  ```text
  Show HN: SLMAgents – 27 local AI agents and generation-free CPU RAG without a GPU
  ```
- **URL**: `https://github.com/t00114218-stack/SLMAgents`
- **First Comment (post immediately after submitting)**:
  ```text
  Hi HN, I built SLMAgents because wrapping 1B–8B local models in prompt-heavy loops designed for cloud frontier APIs falls apart quickly on normal laptops without GPUs.

  Instead of relying on giant system prompts, SLMAgents moves reliability into a 10-plane pure-CPU systems harness (`slm_harness`, MIT licensed):

  1. Hybrid CPU Runtime + MemoryArena: Runs llama.cpp GGUF (n_gpu_layers=0) and INT4/INT8 ONNX Runtime side-by-side under hard RAM caps (2.6 GB lite / 4.7 GB balanced / 8.2 GB power) with LRU eviction so laptops don't OOM.
  2. HSPNet (v2.1, `slm_sentence_pointer`): A 353 MB INT8 ONNX pointer-offset network for closed-world document QA/RAG. Rather than running a slow cross-encoder reranker + autoregressive LLM generation just to copy policy/manual facts, HSPNet selects exact sentence indices and character offsets directly on CPU with zero token generation.
  3. Built-in Verifiers & Constrained Decoding: Token-level GBNF JSON-Schema enforcement, live read-only SQLite EXPLAIN checks (with Levenshtein column typo suggestions), sandboxed Python AST execution, and SymPy verification.
  4. Unified Surfaces: `./slm chat` TUI, `./slm ask --schema` Unix pipe CLI, local Web Chat + OpenAI `/v1` endpoints, and a native `./slm mcp-serve` stdio MCP server.

  The live demo on Hugging Face Spaces runs on free-tier CPU/RAM, so I also packaged standalone macOS/Windows/Linux installers and 7 PyPI packages if you want to benchmark it on your own CPU (`./slm doctor && ./slm bench`).

  Paper on HSPNet: https://www.slmagents.ai/hspnet_paper.html
  INT8 ONNX weights: https://huggingface.co/slmagents/slm-hspnet-sentence-pointer-onnx

  Happy to answer questions on CPU threading, GBNF grammars, pointer-network RAG trade-offs, or quantization choices!
  ```

---

## 3. Reddit `r/LocalLLaMA` Post Draft

- **Flair**: `Resources` or `Discussion`
- **Title**:
  ```text
  [Open Source] SLMAgents v2.1: 27 offline CPU-only AI agents + 353 MB INT8 ONNX generation-free RAG (HSPNet) — MIT, llama.cpp + ONNX, MCP server
  ```
- **Body**:
  ```markdown
  I've been building an open-source pure-CPU agent suite (**SLMAgents**, MIT license) focused on making 0.8B–8B models actually reliable on laptops and servers with **no GPU (`n_gpu_layers=0`)**.

  ### What's inside
  - **10-Plane CPU Harness (`slm_harness`)**: Manages hybrid `llama.cpp` GGUF (`Q4_K_M`) + INT4/INT8 ONNX models under strict RAM watermarks (`2.6 GB` / `4.7 GB` / `8.2 GB`), `<35 ms` 4-stage Cascade Routing, GBNF JSON-Schema constrained decoding, and self-healing verifiers (SQLite, Python AST sandbox, SymPy, citations).
  - **NEW in v2.1 — HSPNet (`slm_sentence_pointer`)**: A **353 MB INT8 ONNX** hierarchical sentence & word-offset pointer network that replaces both pairwise reranking and open-vocabulary LLM generation for extractive RAG over manuals, policies, and regulatory docs — zero hallucinated numbers, zero token cost.
  - **SLMAgents-Text2SQL-R1-1.5B**: Available in GGUF, MLX 8-bit, and INT4 ONNX.
  - **Drop-in interfaces**: `./slm chat` TUI, Unix stdin piping (`cat dirty.json | ./slm ask --schema ...`), local Web Chat + OpenAI `/v1` API, and `./slm mcp-serve` (stdio MCP server).

  ### Links
  - **GitHub (MIT)**: https://github.com/t00114218-stack/SLMAgents
  - **HSPNet INT8 ONNX model**: https://huggingface.co/slmagents/slm-hspnet-sentence-pointer-onnx
  - **Text2SQL-R1-1.5B GGUF**: https://huggingface.co/slmagents/SLMAgents-Text2SQL-R1-1.5B-GGUF
  - **Paper & OS Installers (macOS/Win/Linux)**: https://www.slmagents.ai

  *(Tip: Attach a 20-second screen recording showing `./slm chat` or HSPNet running on your laptop with Activity Monitor proving 0% GPU usage — video posts get 3–5× more engagement on r/LocalLLaMA!)*

  Would love feedback and CPU benchmark numbers (`./slm bench`) on different Intel/AMD/Apple Silicon machines!
  ```

---

## 4. Reddit `r/MachineLearning` (`[P]` Project) Draft for HSPNet

- **Title**:
  ```text
  [P] HSPNet: 353 MB INT8 ONNX Hierarchical Sentence & Word-Offset Pointer Network for Generation-Free Extractive RAG on CPU (Paper + Weights + Code)
  ```
- **Body**:
  ```markdown
  We open-sourced **HSPNet**, a four-level pointer-offset architecture decoupled from upstream retrieval that replaces both pairwise cross-encoder reranking and causal LLM generation for closed-world extractive QA/RAG over policy manuals, tariff schedules, and technical documentation:

  - **Level 1**: Shared cross-attention windows over `(query, candidate sentences)` with masked span-attention pooling and a focal recall gate.
  - **Level 2**: Intra-document cohesion graph (permutation-equivariant across documents) + 6-class answerability head.
  - **Level 3**: Autoregressive sentence-index pointer decoder with lower-bounded log-odds calibration and bidirectional discourse closure.
  - **Level 4**: Sub-sentence word-offset boundary predictor + closed-lexicon discourse realization guaranteeing closed-world literal grounding (all numbers, thresholds, dates, and identifiers are verbatim spans from source sentences).
  - Compiled into 4 dynamic-axis **INT8 ONNX** graphs (~353 MB total) for multi-core CPU inference.

  - **Paper**: https://www.slmagents.ai/hspnet_paper.html
  - **Code (MIT)**: https://github.com/t00114218-stack/SLMAgents/tree/main/slm_sentence_pointer
  - **INT8 ONNX Weights**: https://huggingface.co/slmagents/slm-hspnet-sentence-pointer-onnx
  - **Interactive Browser Tester**: https://www.slmagents.ai/sentence_pointer.html
  ```

---

## 5. Ready-to-Submit "Awesome List" Pull Requests

### A. `punkpeye/awesome-mcp-servers` (and `wong2/awesome-mcp-servers`)
- **Category**: Developer Tools / Local AI / Aggregators
- **Markdown Entry**:
  ```markdown
  - [SLMAgents](https://github.com/t00114218-stack/SLMAgents) 🐍 🏠 - Pure-CPU local AI agent harness (`./slm mcp-serve`) exposing 27 offline specialists (Text-to-SQL, HSPNet CPU RAG, Python sandbox, OCR, SymPy math, JSON repair) over stdio MCP with zero GPU or cloud API keys.
  ```

### B. `e2b-dev/awesome-ai-agents` / `kyrolabs/awesome-agents` / `awesome-local-ai`
- **Markdown Entry**:
  ```markdown
  - [SLMAgents](https://github.com/t00114218-stack/SLMAgents) - Open-source 10-Plane Pure-CPU Local AI Agent Harness (`llama.cpp` GGUF + INT4/INT8 ONNX) with 27 offline specialist agents, `<35ms` Cascade Router, GBNF JSON-Schema decoding, HSPNet generation-free CPU RAG, and native macOS/Windows/Linux installers.
  ```

### C. `awesome-rag` / `awesome-onnx`
- **Markdown Entry**:
  ```markdown
  - [SLMAgents / HSPNet](https://github.com/t00114218-stack/SLMAgents) - 353 MB INT8 ONNX hierarchical sentence & word-offset pointer network (`slm_sentence_pointer`) for generation-free, reranker-free RAG on pure CPU, plus 26 companion local SLM agents.
  ```

---

## 6. Hugging Face Model Card Top-of-Page CTA Snippet

Paste this near the top of your README on **`slmagents/SLMAgents-Text2SQL-R1-1.5B-GGUF`** (your top-downloaded model!), **`slmagents/SLMAgents-Text2SQL-R1-1.5B`**, and **`slmagents/slm-hspnet-sentence-pointer-onnx`** so Hugging Face downloaders convert into GitHub stars and full-app installs:

```markdown
> 🚀 **Run locally with the full 27-agent CPU Harness & Desktop App (MIT Open Source):**  
> ⭐ **GitHub**: [t00114218-stack/SLMAgents](https://github.com/t00114218-stack/SLMAgents) · 💻 **Native OS Installers (macOS / Windows / Linux)**: [www.slmagents.ai](https://www.slmagents.ai/#os-installers)
>
> ```bash
> git clone https://github.com/t00114218-stack/SLMAgents.git && cd SLMAgents && ./slm chat
> ```
```
