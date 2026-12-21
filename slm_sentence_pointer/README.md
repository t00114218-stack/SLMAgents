# SLM Sentence Pointer (`slm_sentence_pointer` / `HSPNet`)

`slm_sentence_pointer` implements **`HSPNet` (`HierarchicalSentencePointer`)**—a **353.2 MB 4-Level Pure-CPU INT8 ONNX engine for Zero-Cost, Reranker-Free, Generation-Free RAG**.

- **Hugging Face INT8 ONNX Weights:** https://huggingface.co/slmagents/slm-hspnet-sentence-pointer-onnx
- **Live Browser Benchmark UI:** `http://127.0.0.1:7860/sentence_pointer.html`
- **v2.1 Release Note & Paper:** `website/release_v2_1.html` · `website/hspnet_paper.html` · `docs/HSPNET_RESEARCH_PAPER.tex`

Instead of paying for a Cross-Encoder Reranker + Autoregressive LLM Decoder, pass **500+ retrieved candidate sentences (`~8,500–15,390` tokens)** directly to `SLMSentencePointer` (keeping vector search strictly separate). In **`317.8 ms` p50 (`339.8 ms` p95)** on 4 CPU cores at **$0.00 token cost**:

1. **Level 1 (`level1_window_encoder_int8.onnx`, 321.1 MB)**: 24-layer Cross-Window Token & Sentence Gate Encoder initialized from `mixedbread-ai/mxbai-embed-large-v1` with discourse-role (`HEADER`, `BULLET`, `EXCEPTION`, `PRONOUN`) and numeric-slab (`IN_RANGE`, `BELOW_MIN`, `ABOVE_MAX`) embeddings.
2. **Level 2 (`level2_global_graph_int8.onnx`, 12.7 MB)**: 4-layer Chunk-Order-Invariant Cross-Document Sentence Graph Transformer + 6-class Verdict Head (`99.88%` accuracy).
3. **Level 3 (`level3_pointer_decoder_int8.onnx`, 8.7 MB)**: 2-layer Autoregressive Ordered Pointer-Set Decoder outputting ordered `sentence_ids` up to `[STOP]` (`89.53%` Order EM, `98.08%` Checklist Recall) with bidirectional discourse completeness.
4. **Level 4 (`level4_word_offset_span_int8.onnx`, 10.8 MB)**: `WordOffsetSpanPointer` predicting sub-sentence word boundaries `words[word_start : word_end]` (`96.39%` IoU) and discourse joiners (`94.29%` accuracy).

---

## Quick Start (Pure-CPU Inference — Offset Mode & Sentence Mode)

```python
from huggingface_hub import snapshot_download
from slm_sentence_pointer import SLMSentencePointer

model_dir = snapshot_download("slmagents/slm-hspnet-sentence-pointer-onnx")
pointer = SLMSentencePointer(model_path=model_dir, n_threads=4)

result = pointer.predict(
    question="When does TDS tax deduction apply on Fixed Deposit interest for residents and senior citizens?",
    sentences=candidate_500_sentences,
    mode="offset",  # switch between "offset" (stitched word offsets) and "sentence" (verbatim ordered sentences)
)

print(result["verdict"])       # "DIRECT"
print(result["sentence_ids"])  # [5, 6, 7, 0, 1, 2]
print(result["answer"])        # Natural, grammatically complete answer with 0.0% hallucinated facts
```
