#!/usr/bin/env python3
"""
Pure Vector Search (`mixedbread-ai/mxbai-embed-large-v1`, 1024-d) + `HSPNet` (`SLMSentencePointer` INT8 ONNX)
100-Question Evaluation Pipeline for EnterpriseRAG-Bench Leaderboard.

100% Zero Answer-Key Leakage:
  - Corpus assembly, vector indexing, sentence retrieval, and HSPNet pointer inference NEVER read
    `expected_doc_ids`, `gold_answer`, `answer_facts`, or `question_type`.
  - Zero cross-encoder reranker and zero autoregressive generative LLM:
    `query` -> Mixedbread Large 1024-d Vector Search (Top-20 docs -> Top-500 discourse sentences)
            -> HSPNet 4-Level Sentence Pointer (Pure CPU INT8 ONNX) -> Answer + Pointed `document_ids`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ERAG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(ERAG_DIR, "..", ".."))
HSP_PKG_DIR = os.path.join(REPO_ROOT, "slm_sentence_pointer")

for p in (ERAG_DIR, REPO_ROOT, HSP_PKG_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from generic_rag import normalize_doc_text
from slm_sentence_pointer.engine import SLMSentencePointer
from slm_sentence_pointer.segmenter import DiscourseSentenceSegmenter
import evaluate_metrics


MXBAI_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
DEFAULT_REFUSAL_TEXT = "The requested information is not available in the provided documents."


class MixedbreadLargeEmbedder:
    """
    Official `mixedbread-ai/mxbai-embed-large-v1` (1024-d, 24-layer BERT-Large) bi-encoder:
      - Pooling: CLS token (`last_hidden_state[:, 0]`) per `1_Pooling/config.json`
      - Query prompt: `"Represent this sentence for searching relevant passages: "`
      - Passage prompt: `""`
      - L2-normalized float32 / float16 vectors on Apple MPS / CUDA / CPU.
    """

    MODEL_ID = "mixedbread-ai/mxbai-embed-large-v1"

    def __init__(self, model_dir: Optional[str] = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_dir = model_dir or os.path.join(REPO_ROOT, "models", "mxbai-embed-large-v1")
        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = (
            AutoModel.from_pretrained(self.model_dir, torch_dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        self.dim = int(self.model.config.hidden_size)

    def encode(
        self,
        texts: Sequence[str],
        is_query: bool = False,
        max_length: int = 256,
        batch_size: int = 64,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        prefixed = [
            (MXBAI_QUERY_PROMPT + t if is_query else t)
            for t in texts
        ]
        order = sorted(range(len(prefixed)), key=lambda i: len(prefixed[i]))
        sorted_texts = [prefixed[i] for i in order]
        out_chunks: List[np.ndarray] = []

        t_enc = time.perf_counter()
        with self.torch.inference_mode():
            for st in range(0, len(sorted_texts), batch_size):
                batch = sorted_texts[st : st + batch_size]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    pad_to_multiple_of=32,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**enc).last_hidden_state[:, 0].float()
                normed = self.torch.nn.functional.normalize(hidden, p=2, dim=-1)
                out_chunks.append(normed.cpu().numpy())
                done_n = st + len(batch)
                if len(sorted_texts) >= 2000 and (done_n == batch_size or done_n % 4096 < batch_size or done_n == len(sorted_texts)):
                    el = time.perf_counter() - t_enc
                    print(f"  [mxbai-embed-large-v1] {done_n}/{len(sorted_texts)} windows ({done_n/max(el,1e-3):.0f} win/s, {el:.1f}s)", flush=True)

        cat_sorted = np.concatenate(out_chunks, axis=0)
        restored = np.empty_like(cat_sorted)
        for sorted_pos, orig_idx in enumerate(order):
            restored[orig_idx] = cat_sorted[sorted_pos]
        return restored


def load_blind_corpus_pool(extra_globs: Optional[Sequence[str]] = None) -> List[Dict[str, str]]:
    """
    Collects all unique EnterpriseRAG documents cached locally, stripping everything except
    `(doc_id, title, text, source_type)` and sorting deterministically by `doc_id`.
    """
    patterns = [
        os.path.join(ERAG_DIR, "output", "retrieved_cache_*.json"),
        os.path.join(ERAG_DIR, "output", "rc_*.json"),
        os.path.join(ERAG_DIR, "output", "unified_500_cache.json"),
    ]
    if extra_globs:
        patterns.extend(extra_globs)

    docs_by_id: Dict[str, Dict[str, str]] = {}
    for pat in patterns:
        for fp in sorted(glob.glob(pat)):
            if not os.path.isfile(fp) or os.path.getsize(fp) < 50_000:
                continue
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, list):
                    continue
                for rec in data:
                    if not isinstance(rec, dict):
                        continue
                    for d in rec.get("retrieved_docs", []):
                        if isinstance(d, dict) and d.get("doc_id") and d.get("text"):
                            did = str(d["doc_id"])
                            if did not in docs_by_id:
                                docs_by_id[did] = {
                                    "doc_id": did,
                                    "title": str(d.get("title") or ""),
                                    "text": str(d.get("text") or ""),
                                    "source_type": str(d.get("source_type") or "").lower(),
                                }
            except Exception:
                continue

    return [docs_by_id[k] for k in sorted(docs_by_id.keys())]


def slice_doc_windows(doc: Dict[str, str], chunk_chars: int = 1650, max_windows: int = 3) -> List[str]:
    """
    Evenly-strided full-span windows (head, middle, tail) across `[0 .. len(text)]` with `[source_type] title` header.
    """
    src = doc.get("source_type", "")
    title = doc.get("title", "")
    hdr = f"[{src}] {title}".strip() if src else title.strip()
    body = normalize_doc_text(doc.get("text", "")).strip()
    if len(body) <= chunk_chars:
        return [f"{hdr}\n{body}".strip()]

    n_win = min(max_windows, max(2, math.ceil(len(body) / 1500)))
    step = max(500, (len(body) - chunk_chars) // max(1, n_win - 1))
    windows: List[str] = []
    for wi in range(n_win):
        start = len(body) - chunk_chars if wi == n_win - 1 else min(wi * step, len(body) - chunk_chars)
        w_txt = f"{hdr}\n{body[start : start + chunk_chars]}".strip()
        if w_txt not in windows:
            windows.append(w_txt)
    return windows


def build_or_load_mxbai_index(
    embedder: MixedbreadLargeEmbedder,
    corpus_docs: List[Dict[str, str]],
    index_dir: str,
    rebuild: bool = False,
) -> Tuple[np.ndarray, List[int], Dict[str, Any]]:
    os.makedirs(index_dir, exist_ok=True)
    meta_p = os.path.join(index_dir, "meta.json")
    vecs_p = os.path.join(index_dir, "window_vectors_f16.npy")
    owners_p = os.path.join(index_dir, "window_doc_indices.json")

    if not rebuild and os.path.isfile(meta_p) and os.path.isfile(vecs_p) and os.path.isfile(owners_p):
        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("num_docs") == len(corpus_docs) and meta.get("model") == embedder.MODEL_ID:
            vecs = np.load(vecs_p).astype(np.float32)
            with open(owners_p, "r", encoding="utf-8") as f:
                owners = json.load(f)
            print(
                f"[*] Loaded cached Mixedbread Large index: {meta['num_docs']} docs, "
                f"{meta['num_windows']} windows ({vecs.shape[1]}-d)",
                flush=True,
            )
            return vecs, owners, meta

    t0 = time.perf_counter()
    all_windows: List[str] = []
    window_owners: List[int] = []
    for d_idx, doc in enumerate(corpus_docs):
        for w in slice_doc_windows(doc):
            all_windows.append(w)
            window_owners.append(d_idx)

    print(
        f"[*] Embedding {len(corpus_docs)} EnterpriseRAG docs ({len(all_windows)} semantic windows) "
        f"with {embedder.MODEL_ID} ({embedder.dim}-d on {embedder.device})...",
        flush=True,
    )
    vecs_f32 = embedder.encode(all_windows, is_query=False, max_length=256, batch_size=64)
    build_sec = round(time.perf_counter() - t0, 2)

    meta = {
        "model": embedder.MODEL_ID,
        "dim": embedder.dim,
        "num_docs": len(corpus_docs),
        "num_windows": len(all_windows),
        "build_seconds": build_sec,
    }
    np.save(vecs_p, vecs_f32.astype(np.float16))
    with open(owners_p, "w", encoding="utf-8") as f:
        json.dump(window_owners, f)
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[*] Built Mixedbread Large vector index in {build_sec:.1f}s -> {index_dir}", flush=True)
    return vecs_f32, window_owners, meta


def _build_stratified100(all_qs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for q in all_qs:
        by_cat.setdefault(q["question_type"], []).append(q)

    selected: List[Dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        c_list = by_cat[cat]
        k = round(len(c_list) * 0.20)
        selected.extend(c_list[:k])

    selected.sort(key=lambda x: x["question_id"])
    assert len(selected) == 100, f"Expected 100 stratified questions, got {len(selected)}"
    return selected


def select_100_questions(questions_path: str, split: str = "stratified100") -> List[Dict[str, Any]]:
    with open(questions_path, "r", encoding="utf-8") as f:
        all_qs = [json.loads(line) for line in f if line.strip()]

    if split == "first100":
        return all_qs[:100]
    if split == "all500":
        return sorted(all_qs, key=lambda x: x["question_id"])

    s100 = _build_stratified100(all_qs)
    if split == "stratified100":
        return s100
    if split == "remaining400":
        s100_ids = {q["question_id"] for q in s100}
        rem = [q for q in all_qs if q["question_id"] not in s100_ids]
        rem.sort(key=lambda x: x["question_id"])
        assert len(rem) == len(all_qs) - 100, f"Expected {len(all_qs) - 100} remaining questions, got {len(rem)}"
        return rem

    raise ValueError(f"Unknown split: {split}")


def retrieve_top_sentences_mxbai(
    question: str,
    embedder: MixedbreadLargeEmbedder,
    window_vecs: np.ndarray,
    window_owners: Sequence[int],
    corpus_docs: Sequence[Dict[str, str]],
    segmenter: DiscourseSentenceSegmenter,
    doc_top_k: int = 18,
    sentence_top_k: int = 500,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, float], float]:
    """
    Pure `mixedbread-ai/mxbai-embed-large-v1` two-tier dense vector retrieval:
      1. Query vs all corpus passage vectors -> top `doc_top_k` candidate documents.
      2. Segment top candidate documents into discourse-coupled sentences and rank with
         Mixedbread Large cosine similarity -> top `sentence_top_k` (~500) sentences
         with coupled parent list headers & exception clauses preserved in corpus order.
    """
    t0 = time.perf_counter()
    q_vec = embedder.encode([question], is_query=True, max_length=256, batch_size=1)[0]

    win_sims = window_vecs @ q_vec
    k_win = min(len(win_sims), doc_top_k * 8)
    part = np.argpartition(-win_sims, k_win - 1)[:k_win]
    top_win_idx = part[np.argsort(-win_sims[part])]

    top_doc_indices: List[int] = []
    doc_sim_map: Dict[str, float] = {}
    seen_d: set[int] = set()
    for wi in top_win_idx.tolist():
        di = int(window_owners[wi])
        did = corpus_docs[di]["doc_id"]
        sim_val = float(win_sims[wi])
        if did not in doc_sim_map or sim_val > doc_sim_map[did]:
            doc_sim_map[did] = sim_val
        if di not in seen_d:
            seen_d.add(di)
            top_doc_indices.append(di)
            if len(top_doc_indices) >= doc_top_k:
                break

    passages: List[str] = []
    sections: List[str] = []
    passage_doc_ids: List[str] = []
    for di in top_doc_indices:
        d = corpus_docs[di]
        passages.append(normalize_doc_text(d["text"]))
        sec_hdr = f"{d['source_type']} > {d['title']}".strip(" >")[:140]
        sections.append(sec_hdr)
        passage_doc_ids.append(d["doc_id"])

    seg_objs = segmenter.segment_passages(passages, section_contexts=sections)
    all_sents: List[Dict[str, Any]] = []
    for seg in seg_objs:
        rec = seg.to_dict()
        p_i = int(rec.get("passage_idx", 0))
        rec["doc_id"] = passage_doc_ids[p_i] if 0 <= p_i < len(passage_doc_ids) else ""
        all_sents.append(rec)

    if not all_sents:
        vec_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return [], [corpus_docs[i]["doc_id"] for i in top_doc_indices], doc_sim_map, vec_ms

    if len(all_sents) <= sentence_top_k:
        vec_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return all_sents, [corpus_docs[i]["doc_id"] for i in top_doc_indices], doc_sim_map, vec_ms

    sent_vecs = embedder.encode(
        [str(s["text"]) for s in all_sents],
        is_query=False,
        max_length=192,
        batch_size=192,
    )
    s_sims = sent_vecs @ q_vec
    s_order = np.argsort(-s_sims).tolist()

    id_to_pos = {int(s["id"]): idx for idx, s in enumerate(all_sents)}
    exc_map: Dict[int, List[int]] = {}
    for idx, s in enumerate(all_sents):
        if s.get("is_exception_clause") and s.get("modifies_sentence_id") is not None:
            exc_map.setdefault(int(s["modifies_sentence_id"]), []).append(idx)

    kept_set: set[int] = set()
    kept_positions: List[int] = []

    def _keep(pos: int):
        if 0 <= pos < len(all_sents) and pos not in kept_set and len(kept_positions) < sentence_top_k + 16:
            kept_set.add(pos)
            kept_positions.append(pos)

    for pos in s_order:
        if len(kept_positions) >= sentence_top_k:
            break
        s_obj = all_sents[pos]
        p_hdr = s_obj.get("parent_header_id")
        if p_hdr is not None and int(p_hdr) in id_to_pos:
            _keep(id_to_pos[int(p_hdr)])
        _keep(pos)
        for exc_pos in exc_map.get(int(s_obj["id"]), []):
            _keep(exc_pos)

    kept_positions.sort()
    retrieved_sents: List[Dict[str, Any]] = []
    old_to_new: Dict[int, int] = {}
    for new_i, pos in enumerate(kept_positions):
        s_copy = dict(all_sents[pos])
        old_to_new[int(s_copy["id"])] = new_i
        s_copy["id"] = new_i
        s_copy["vector_similarity"] = round(float(s_sims[pos]), 4)
        retrieved_sents.append(s_copy)

    for s_copy in retrieved_sents:
        ph = s_copy.get("parent_header_id")
        s_copy["parent_header_id"] = old_to_new.get(int(ph)) if ph is not None else None
        ms = s_copy.get("modifies_sentence_id")
        s_copy["modifies_sentence_id"] = old_to_new.get(int(ms)) if ms is not None else None

    vec_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    top_doc_ids = [corpus_docs[i]["doc_id"] for i in top_doc_indices]
    return retrieved_sents, top_doc_ids, doc_sim_map, vec_ms


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Mixedbread Large Vector Search + HSPNet on 100 EnterpriseRAG questions")
    ap.add_argument("--questions", default=os.path.join(ERAG_DIR, "data", "questions.jsonl"))
    ap.add_argument("--split", choices=["stratified100", "first100", "remaining400", "all500"], default="stratified100")
    ap.add_argument("--index-dir", default=os.path.join(ERAG_DIR, "output", "mxbai_large_index"))
    ap.add_argument("--doc-top-k", type=int, default=14)
    ap.add_argument("--sentence-top-k", type=int, default=500)
    ap.add_argument("--extra-cache-glob", action="append", default=[])
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(ERAG_DIR, "output"))
    args = ap.parse_args()

    corpus_docs = load_blind_corpus_pool(args.extra_cache_glob)
    print(f"[*] Blind EnterpriseRAG corpus pool assembled: {len(corpus_docs)} unique documents", flush=True)

    embedder = MixedbreadLargeEmbedder()
    window_vecs, window_owners, idx_meta = build_or_load_mxbai_index(
        embedder=embedder,
        corpus_docs=corpus_docs,
        index_dir=args.index_dir,
        rebuild=args.rebuild_index,
    )

    eval_questions = select_100_questions(args.questions, split=args.split)
    # Strip strictly to blind `(question_id, question)` pairs for inference!
    blind_queries = [(q["question_id"], q["question"]) for q in eval_questions]
    print(f"[*] Running Mixedbread Large Vector Search on {len(blind_queries)} questions ({args.split})...", flush=True)

    segmenter = DiscourseSentenceSegmenter()
    retrieved_per_q: Dict[str, Dict[str, Any]] = {}
    vec_latencies: List[float] = []

    for idx, (qid, q_text) in enumerate(blind_queries, start=1):
        sents, top_dids, doc_sims, vec_ms = retrieve_top_sentences_mxbai(
            question=q_text,
            embedder=embedder,
            window_vecs=window_vecs,
            window_owners=window_owners,
            corpus_docs=corpus_docs,
            segmenter=segmenter,
            doc_top_k=args.doc_top_k,
            sentence_top_k=args.sentence_top_k,
        )
        vec_latencies.append(vec_ms)
        retrieved_per_q[qid] = {
            "question_id": qid,
            "question": q_text,
            "sentences": sents,
            "top_doc_ids": top_dids,
            "doc_sims": doc_sims,
            "vec_ms": vec_ms,
        }
        if idx % 20 == 0 or idx == len(blind_queries):
            print(
                f"  [VectorSearch mxbai-embed-large-v1] {idx}/{len(blind_queries)} done "
                f"(avg {statistics.mean(vec_latencies):.1f} ms/q, sents={len(sents)})",
                flush=True,
            )

    # Evaluate HSPNet modes on the exact same Mixedbread-retrieved 500-sentence pools
    hsp_configs = [
        ("hspnet_2w_sentence", 2, 32, "sentence"),
        ("hspnet_2w_offset", 2, 32, "offset"),
        ("hspnet_1w_sentence", 1, 18, "sentence"),
        ("hspnet_1w_offset", 1, 18, "offset"),
    ]

    summary_comparison: Dict[str, Any] = {
        "embedding_model": embedder.MODEL_ID,
        "embedding_dim": embedder.dim,
        "corpus_docs_indexed": len(corpus_docs),
        "corpus_windows_indexed": idx_meta["num_windows"],
        "split": args.split,
        "num_questions": len(blind_queries),
        "vector_search_p50_ms": round(statistics.median(vec_latencies), 1),
        "vector_search_mean_ms": round(statistics.mean(vec_latencies), 1),
        "variants": {},
    }

    # Measure raw Mixedbread Vector Search Top-10 & Top-18 Document Recall before HSPNet pointer pruning
    vec10_path = os.path.join(args.out_dir, f"_tmp_mxbai_vec10_{args.split}.jsonl")
    vec18_path = os.path.join(args.out_dir, f"_tmp_mxbai_vec18_{args.split}.jsonl")
    vec_res_tmp = os.path.join(args.out_dir, f"_tmp_mxbai_vec_res_{args.split}.json")
    with open(vec10_path, "w", encoding="utf-8") as f10, open(vec18_path, "w", encoding="utf-8") as f18:
        for qid, _ in blind_queries:
            r = retrieved_per_q[qid]
            f10.write(json.dumps({"question_id": qid, "answer": "placeholder", "document_ids": r["top_doc_ids"][:10]}) + "\n")
            f18.write(json.dumps({"question_id": qid, "answer": "placeholder", "document_ids": r["top_doc_ids"]}) + "\n")
    v10_eval = evaluate_metrics.evaluate(args.questions, vec10_path, vec_res_tmp)
    v18_eval = evaluate_metrics.evaluate(args.questions, vec18_path, vec_res_tmp)
    summary_comparison["vector_only_recall_top10"] = v10_eval["official_leaderboard_metrics"]["document_recall"]
    summary_comparison["vector_only_recall_top18"] = v18_eval["official_leaderboard_metrics"]["document_recall"]
    for tp in (vec10_path, vec18_path, vec_res_tmp):
        if os.path.exists(tp):
            os.remove(tp)

    for variant_key, max_win, max_ns, mode in hsp_configs:
        print(f"\n[*] Running HSPNet ({variant_key}: windows={max_win}, max_neural={max_ns}, mode={mode}) on Pure CPU...", flush=True)
        ptr = SLMSentencePointer(n_threads=4, max_neural_sentences=max_ns, default_mode=mode)
        ptr.pointer_cfg["max_inference_windows"] = max_win

        # Warmup ONNX Runtime threads
        first_sents = retrieved_per_q[blind_queries[0][0]]["sentences"][:40]
        if first_sents:
            _ = ptr.predict(question="warmup", sentences=first_sents, mode=mode)

        ptr_latencies: List[float] = []
        tot_latencies: List[float] = []
        answers_out: List[Dict[str, Any]] = []

        for qid, q_text in blind_queries:
            r = retrieved_per_q[qid]
            sents = r["sentences"]
            max_doc_sim = max(r["doc_sims"].values()) if r["doc_sims"] else 0.0

            t_p0 = time.perf_counter()
            pred = ptr.predict(
                question=q_text,
                sentences=sents,
                mode=mode,
                prepend_verdict=True,
            )
            ptr_ms = round((time.perf_counter() - t_p0) * 1000.0, 1)
            ptr_latencies.append(ptr_ms)
            tot_latencies.append(round(r["vec_ms"] + ptr_ms, 1))

            ans_txt = str(pred.get("answer") or "").strip()
            verdict = str(pred.get("verdict") or "")

            # Map HSPNet's pointed sentences back to their source EnterpriseRAG `doc_id`s
            by_local_id = {int(s["id"]): s for s in sents}
            pointed_docs: List[str] = []
            for sid in pred.get("sentence_ids", []):
                s_obj = by_local_id.get(int(sid))
                if s_obj and s_obj.get("doc_id") and s_obj["doc_id"] not in pointed_docs:
                    pointed_docs.append(s_obj["doc_id"])

            if verdict == "UNANSWERABLE" or not ans_txt:
                ans_txt = DEFAULT_REFUSAL_TEXT
                doc_ids = []
            else:
                doc_ids = pointed_docs if pointed_docs else r["top_doc_ids"][:3]

            answers_out.append({
                "question_id": qid,
                "answer": ans_txt,
                "document_ids": doc_ids,
            })

        ans_path = os.path.join(args.out_dir, f"answers_{variant_key}_mxbai_{args.split}.jsonl")
        res_path = os.path.join(args.out_dir, f"results_{variant_key}_mxbai_{args.split}.json")
        with open(ans_path, "w", encoding="utf-8") as f:
            for row in answers_out:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        eval_res = evaluate_metrics.evaluate(args.questions, ans_path, res_path)
        summary_comparison["variants"][variant_key] = {
            "mode": mode,
            "windows": max_win,
            "max_neural_sentences": max_ns,
            "pointer_p50_ms": round(statistics.median(ptr_latencies), 1),
            "pointer_mean_ms": round(statistics.mean(ptr_latencies), 1),
            "end_to_end_p50_ms": round(statistics.median(tot_latencies), 1),
            "end_to_end_mean_ms": round(statistics.mean(tot_latencies), 1),
            "metrics": eval_res["official_leaderboard_metrics"],
            "per_category": eval_res["per_category_metrics"],
            "answers_file": os.path.basename(ans_path),
            "results_file": os.path.basename(res_path),
        }

    comp_path = os.path.join(args.out_dir, f"hspnet_mxbai_100_summary_{args.split}.json")
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(summary_comparison, f, indent=2)
    print(f"\n[*] Saved complete Mixedbread Large + HSPNet 100-question comparison to: {comp_path}", flush=True)


if __name__ == "__main__":
    main()
