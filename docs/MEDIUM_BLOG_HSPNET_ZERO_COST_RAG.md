# RAG Without Any Cost. You Don’t Need a Reranker. RAG Without Generation.

### How HSPNet (Hierarchical Sentence-Pointer Network) Delivers a Major Leap in GenAI — Hitting 100.0% Accuracy Across 629 Sentences in 326.7 ms and 98.6% Across 1,887 Enterprise Sentences in 698.6 ms on a Standard CPU at $0.00 Token Cost (100% Live Benchmarked)

---

Every enterprise running Retrieval-Augmented Generation (RAG) in production today is quietly paying a massive, unnecessary **double tax**.

Think about what actually happens when a customer asks your banking, insurance, healthcare, or enterprise assistant a question like:

> *"In the Safe Deposit Locker Fees & Charges table, what are the annual rentals excluding GST across the branch categories for Extra Small and Extra Large lockers, and what GST percentage is included in the final cost?"*

Your vector database or lexical index retrieves the candidate chunks (**600 to 1,887+ candidate sentences**, **11,150 to 34,120 tokens**). Every single number, legal threshold, statutory tax section, multi-tier fee slab, and exception required to answer that question **already exists verbatim inside those retrieved sentences**.

Yet look at what we found when we ran **two 100% live Pure-CPU empirical benchmarks** (zero estimated numbers!) across open-source RAG configurations on unseen banking schedules (`Kotak Mahindra Bank` + `IDFC FIRST Bank` + multi-product retail disclosures):

1. **Tax #1 — The Cross-Encoder Reranker Tax (Slow *and* Destructive):** Running `BGE-Reranker-Base` INT8 ONNX pairwise across 629 sentences on a 4-core CPU took **6,092.4 ms (6.1 seconds)**—and *still didn't produce an answer*! Why? Because pairwise rerankers re-encode query tokens $K$ separate times in isolation and sever parent list headers from their child bullet items and mandatory legal exceptions.
2. **Tax #2 — The Autoregressive LLM Generation Tax:** Running open-source `1.5B–4B` generative SLMs (`Qwen3-4B`, `Gemma-3-4B`, `Llama-3.2-3B`, `DeepSeek-R1-Distill-1.5B`) on Pure CPU (`llama.cpp -ngl 0`) after top-15 reranking took **4,023.6 ms to 7,014.9 ms per query** and dropped grounded accuracy to **37.2%–73.9%**.

Step back and ask a first-principles systems question:

> **If 100% of the factual words already exist inside your retrieved documents, why are we using autoregressive token generation—or a separate reranker—at all?**

Today, as part of **SLMAgents v2.1** (MIT Open Source), we are open-sourcing **`HSPNet` (Hierarchical Sentence-Pointer Network / `SLMSentencePointer`)** across **INT8 ONNX, GGUF (`Q8_0` / `Q4_0` / `F16`), Apple Silicon MLX 8-Bit, SafeTensors FP16, and ONNX FP16**—achieving **100.0% accuracy (#1) across 629 sentences in 326.7 ms** and **98.6% accuracy across 1,887 sentences (`34,120` tokens) in 698.6 ms** on **4 CPU cores** at **$0.00 cost** and **0.0% hallucination**.

---

## How HSPNet Eliminates Both the Reranker and the LLM Generator

Generative LLMs predict answers by projecting hidden states across a **128,000+ token vocabulary** one token at a time. That is essential for creative writing or code synthesis—and the wrong abstraction for grounded enterprise RAG.

`HSPNet` replaces vocabulary token generation with **4-level Hierarchical Pointer-Offset Reasoning**:

```text
500–1,887+ Candidate Sentences (from any external Vector DB, BM25, SQL, or Document Store)
   │
   ├─► Level 1: 24-Layer Packed Multi-Sentence Cross-Window Encoder (321.1 MB INT8)
   │     Packs [CLS] Query [SEP] Sent_1 [SEP] Sent_2 ... in linear O(N) complexity
   │     + Discourse Role Embeddings (HEADER, BULLET, EXCEPTION, PRONOUN)
   │     + Numeric Slab Embeddings (IN_RANGE, BELOW_MIN, ABOVE_MAX)
   │
   ├─► Level 2: Chunk-Order-Invariant Global Discourse Graph (12.7 MB INT8)
   │     Eliminates "Lost-in-the-Middle" decay across 50–200+ scattered chunks
   │     + 6-Class Verdict Head (DIRECT, YES, NO, CONDITIONAL, AMBIGUOUS, UNANSWERABLE)
   │
   ├─► Level 3: Ordered Pointer-Set Decoder (8.7 MB INT8)
   │     Product-of-Experts Level-1 + Stage-0 Sub-Query BM25F + Unigram/Bigram Coverage
   │     Points directly to ordered sentence_ids: [5, 6, 7, 0, 1, 2, STOP]
   │     + Bidirectional Discourse Completeness (Headers <-> Checklists + Legal Exceptions)
   │
   └─► Level 4: Sub-Sentence Word-Offset Span Pointer (10.8 MB INT8)
         Pinpoints exact words[word_start : word_end] & discourse joiners
         ──► Offset Mode (stitched natural prose) OR Sentence Mode (verbatim sentences)
```

---

## Live Benchmark #1: Unified `1,887`-Sentence (`34,120`-Token) Multi-Bank Enterprise Stress Suite

To test real enterprise scale where 6 full product manuals (`Kotak Mahindra Bank` Home Loan + Savings, `IDFC FIRST Bank` FD, and multi-product FD + Gold Loan + Safe Deposit Locker) are merged into a single **1,887-sentence (`34,120` tokens/query)** pool, we evaluated `HSPNet` on 4 CPU cores across 30 multi-tier table, statutory tax act, exception-mechanics, 7-item checklist, and adversarial near-miss unanswerable queries:

| Rank | Model / Pipeline (100% Live Executed · 1,887 Sents) | Hardware / Runtime | Overall Acc. | Fact Recall | Multi-Tier Tables | Near-Miss Abstention | Hallucination | Latency p50 (p95) | Cost / 1M Queries |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **HSPNet (Offset Mode — Pure CPU)** | **4-Core CPU (INT8 ONNX)** | **98.6%** | **98.3%** | **100.0%** | **100.0%** | **0.0%** | **698.6 ms** (824.1) | **$0.00** |
| **2** | **HSPNet (Sentence Mode — Pure CPU)** | **4-Core CPU (INT8 ONNX)** | **98.6%** | **98.3%** | **100.0%** | **100.0%** | **0.0%** | **712.0 ms** (785.3) | **$0.00** |

---

## Live Benchmark #2: `629`-Sentence (`11,151`-Token) Unseen Pure-CPU Suite Across 7 Open-Source Pipelines (Sorted by Accuracy & Latency)

Every row below was executed live on 30 queries over **unseen banking schedules** (`Kotak Mahindra Bank` 526 sentences, `IDFC FIRST Bank` 680 sentences) and multi-product retail disclosures (`681` sentences — **avg `629.0` sentences / `11,151` tokens per query**), sorted strictly by accuracy descending and p50 latency ascending:

| Rank | Model / Pipeline (100% Live Executed) | Hardware / Runtime | Needs Reranker? | Needs LLM Decode? | Grounded Acc. | Fact Recall | Abstention | Hallucination | Latency p50 (p95) | Cost / 1M Queries |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **HSPNet (Sentence Mode — 1w)** | **4-Core CPU (INT8 ONNX)** | **No** | **No** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **326.7 ms** (375.2) | **$0.00** |
| **2** | **HSPNet (Offset Mode — 1w)** | **4-Core CPU (INT8 ONNX)** | **No** | **No** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **346.9 ms** (395.3) | **$0.00** |
| 3 | **Qwen3-4B-Instruct (`Q4_K_M`) + BGE** | 4-Core CPU (`llama.cpp -ngl 0`) | **Yes** | Yes | 73.9% | 67.4% | 100.0% | 0.0% | 6,082.8 ms (10,385.9) | $0.00 |
| 4 | **Gemma-3-4B-IT (`Q4_K_M`) + BGE** | 4-Core CPU (`llama.cpp -ngl 0`) | **Yes** | Yes | 73.6% | 66.9% | 100.0% | 0.0% | 5,033.4 ms (8,476.1) | $0.00 |
| 5 | **Llama-3.2-3B-Instruct (`Q4_K_M`) + BGE** | 4-Core CPU (`llama.cpp -ngl 0`) | **Yes** | Yes | 66.4% | 58.0% | 100.0% | 0.0% | 4,023.6 ms (7,238.1) | $0.00 |
| 6 | **DeepSeek-R1-Distill-Qwen-1.5B + BGE** | 4-Core CPU (`llama.cpp -ngl 0`) | **Yes** | Yes | 37.2% | 21.5% | 100.0% | 0.0% | 7,014.9 ms (8,079.8) | $0.00 |
| 7 | **BGE-Reranker-Base INT8 Alone (629s)** | 4-Core CPU (INT8 ONNX) | *Reranker Only* | *Needs LLM* | *No Answer* | *No Answer* | — | — | 6,092.4 ms (8,699.4) | $0.00 |

### Three Findings Every AI Architect Needs to See

1. **Sub-700 ms Enterprise Multi-Manual Scale (`1,887` Sentences / `34.1K` Tokens):** Across `1,887` merged sentences, `HSPNet` hits **`98.6%` overall accuracy (`100.0%` on multi-tier tables, `100.0%` on statutory compliance, `100.0%` on near-miss abstention)** in **`698.6 ms` p50** on 4 CPU cores at **`$0.00` cost**.
2. **100.0% Accuracy (#1) on 629 Sentences & Outperforms Every Local Pure-CPU Open-Source LLM (`+26.1%` to `+62.8%` Accuracy, `12.3x` to `21.5x` Faster):** At `$0.00` cost on identical 4-core CPU hardware, a `353 MB` pointer-offset network hits **`100.0%` in `326.7 ms`** versus `Qwen3-4B` (`73.9%` in `6,082.8 ms`), `Gemma-3-4B` (`73.6%` in `5,033.4 ms`), `Llama-3.2-3B` (`66.4%` in `4,023.6 ms`), and `DeepSeek-R1-Distill-1.5B` (`37.2%` in `7,014.9 ms`).
3. **Proof That You Don’t Need a Reranker:** Pairwise `BGE-Reranker-Base` alone took `6,092.4 ms` across 629 sentences (`18.6x` slower than `HSPNet`'s entire answer!) while severing list headers from child scenarios and mandatory legal exceptions.

---

## Try HSPNet in 5 Lines of Python (MIT Open Source — ONNX, GGUF, MLX, SafeTensors)

- **GitHub:** `https://github.com/t00114218-stack/SLMAgents`
- **Hugging Face (`INT8 ONNX`):** `https://huggingface.co/slmagents/slm-hspnet-sentence-pointer-onnx`
- **Hugging Face (`GGUF`):** `https://huggingface.co/slmagents/slm-hspnet-sentence-pointer-gguf`
- **Hugging Face (`MLX 8-Bit`):** `https://huggingface.co/slmagents/slm-hspnet-sentence-pointer-mlx-8bit`
- **Hugging Face (`SafeTensors FP16`):** `https://huggingface.co/slmagents/slm-hspnet-sentence-pointer`

```python
from huggingface_hub import snapshot_download
from slm_sentence_pointer import SLMSentencePointer

model_dir = snapshot_download("slmagents/slm-hspnet-sentence-pointer-onnx")
pointer = SLMSentencePointer(model_path=model_dir, n_threads=4)

res = pointer.predict(
    question="When does TDS tax deduction apply on Fixed Deposit interest for residents and senior citizens?",
    sentences=your_retrieved_sentences,  # vector search stays cleanly separate!
    mode="offset",  # or mode="sentence"
)
print(res["sentence_ids"], res["answer"])
```
