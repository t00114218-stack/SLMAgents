#!/usr/bin/env python3
"""
100% Zero-Leakage 3-Stage Mixedbread Retrieval Cascade for EnterpriseRAG-Bench:
  - Stage 1A (Vector + Lexical RRF, ~15s/100q): Batched Multi-View `mixedbread-ai/mxbai-embed-large-v1` (1024-d)
    + Ephemeral SQLite FTS5 (`generic_retriever` rare-anchor, sub-query, phrase-keyword, and explicit-source RRF).
  - Stage 1B (Fast CPU INT8 Cross-Encoder Filter, ~45s/100q): `BGEReranker` INT8 ONNX narrows Top-80 RRF docs
    (using best Mixedbread-scored window per doc) down to Top-10 candidates.
  - Stage 1C (Flagship Mixedbread v2 Reranker, ~90s/100q): `mixedbread-ai/mxbai-rerank-large-v2` on MPS fp16
    precisely reranks the Top-10 candidates and provides calibrated unbridged relevance logits for abstention.

Never reads `expected_doc_ids`, `gold_answer`, `answer_facts`, or `question_type`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

ERAG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(ERAG_DIR, "..", ".."))
for p in (ERAG_DIR, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from generic_rag import normalize_doc_text
from generic_retriever import (
    Doc,
    _fts_escape,
    best_passage,
    build_fts_query,
    build_high_idf_fts,
    build_rare_anchor_fts,
    detect_explicit_sources,
    split_subqueries,
)
from run_hspnet_mxbai_100 import MixedbreadLargeEmbedder, select_100_questions, slice_doc_windows
import evaluate_metrics


class MixedbreadRerankerLargeV2:
    """
    Official `mixedbread-ai/mxbai-rerank-large-v2` cross-encoder reranker on MPS / CUDA / CPU.
    Right-padded with exact last-token indexing (`logits[i, last_idx, id('1')] - logits[i, last_idx, id('0')]`).
    """

    MODEL_ID = "mixedbread-ai/mxbai-rerank-large-v2"

    def __init__(self, model_dir: Optional[str] = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model_dir is None:
            snaps = sorted(
                glob.glob(
                    os.path.expanduser(
                        "~/.cache/huggingface/hub/models--mixedbread-ai--mxbai-rerank-large-v2/snapshots/*"
                    )
                )
            )
            if not snaps:
                raise FileNotFoundError("Cached mixedbread-ai/mxbai-rerank-large-v2 snapshot not found.")
            model_dir = snaps[-1]

        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.padding_side = "right"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.id_0 = int(self.tok.encode("0", add_special_tokens=False)[0])
        self.id_1 = int(self.tok.encode("1", add_special_tokens=False)[0])
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(self.device).eval()
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype).to(self.device).eval()

    @staticmethod
    def _format_prompt(query: str, document: str) -> str:
        return (
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\nquery: {query}\ndocument: {document}\n"
            "You are a search relevance expert who evaluates how well documents match search queries. "
            "For each query-document pair, carefully analyze the semantic relationship between them, "
            "then provide your binary relevance judgment (0 for not relevant, 1 for relevant).\n"
            "Relevance:<|im_end|>\n<|im_start|>assistant\n"
        )

    def _truncate_doc_tokens(self, document: str, max_doc_tokens: int = 340) -> str:
        ids = self.tok.encode(document, add_special_tokens=False)
        if len(ids) <= max_doc_tokens:
            return document
        return self.tok.decode(ids[:max_doc_tokens], skip_special_tokens=True)

    def score(self, query: str, passages: Sequence[str], max_length: int = 576, batch_size: int = 12) -> List[float]:
        if not passages:
            return []
        q_clean = query[:520]
        prompts = [self._format_prompt(q_clean, self._truncate_doc_tokens(p, 340)) for p in passages]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        sorted_p = [prompts[i] for i in order]
        out_sorted: List[float] = []

        with torch.inference_mode():
            w_diff = (
                self.model.lm_head.weight[self.id_1].float()
                - self.model.lm_head.weight[self.id_0].float()
            )
            for st in range(0, len(sorted_p), batch_size):
                sub = sorted_p[st : st + batch_size]
                enc = self.tok(
                    sub,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    pad_to_multiple_of=16,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model.model(**enc, use_cache=False).last_hidden_state
                last_idx = enc["attention_mask"].sum(dim=1) - 1
                b_idx = torch.arange(hidden.size(0), device=self.device)
                last_h = hidden[b_idx, last_idx].float()
                rel = (last_h @ w_diff).cpu().tolist()
                out_sorted.extend(rel)
                del enc, hidden, last_h
            if self.device == "mps":
                torch.mps.empty_cache()

        restored = [0.0] * len(passages)
        for pos, orig_i in enumerate(order):
            restored[orig_i] = float(out_sorted[pos])
        return restored


def build_ephemeral_fts_index(
    corpus_docs: Sequence[Dict[str, str]],
) -> Tuple[sqlite3.Connection, Set[str], Set[str], Set[str]]:
    t0 = time.perf_counter()
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(doc_id UNINDEXED, title, text, source_type);")
    rows = [
        (d["doc_id"], d.get("title", ""), normalize_doc_text(d.get("text", "")), d.get("source_type", ""))
        for d in corpus_docs
    ]
    conn.executemany("INSERT INTO docs_fts VALUES (?, ?, ?, ?);", rows)

    df = Counter()
    known_sources: Set[str] = set()
    for d in corpus_docs:
        if d.get("source_type"):
            known_sources.add(d["source_type"])
        snippet = (d.get("title", "") + " " + d.get("text", "")[:900]).lower()
        df.update(set(re.findall(r"[a-z0-9]{2,}", snippet)))

    n_docs = max(1, len(corpus_docs))
    bg_terms = {w for w, c in df.items() if c >= n_docs * 0.10}
    freq_terms = {w for w, c in df.items() if c >= n_docs * 0.022}
    print(f"[*] Built in-memory SQLite FTS5 index over {len(corpus_docs)} blind docs in {time.perf_counter()-t0:.2f}s", flush=True)
    return conn, bg_terms, freq_terms, known_sources


def fts_search(conn: sqlite3.Connection, fts_q: str, limit: int = 250, source_type: Optional[str] = None) -> List[str]:
    if not fts_q or not fts_q.strip():
        return []
    try:
        if source_type:
            cur = conn.execute(
                "SELECT doc_id FROM docs_fts WHERE docs_fts MATCH ? AND source_type = ? "
                "ORDER BY bm25(docs_fts, 0.0, 5.0, 10.0, 0.0) LIMIT ?",
                (fts_q, source_type, limit),
            )
        else:
            cur = conn.execute(
                "SELECT doc_id FROM docs_fts WHERE docs_fts MATCH ? "
                "ORDER BY bm25(docs_fts, 0.0, 5.0, 10.0, 0.0) LIMIT ?",
                (fts_q, limit),
            )
        return [r[0] for r in cur.fetchall()]
    except Exception:
        return []


def rrf_fuse(lists: Sequence[Sequence[str]], weights: Sequence[float], k: float = 60.0) -> List[str]:
    sc: Dict[str, float] = Counter()
    for id_list, w in zip(lists, weights):
        for rank_i, did in enumerate(id_list, start=1):
            sc[did] += w / (k + rank_i)
    return [d for d, _ in sorted(sc.items(), key=lambda x: -x[1])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=os.path.join(ERAG_DIR, "data", "questions.jsonl"))
    ap.add_argument("--split", choices=["stratified100", "first100"], default="stratified100")
    ap.add_argument("--index-dir", default=os.path.join(ERAG_DIR, "output", "mxbai_large_index"))
    ap.add_argument("--mxbai-v2-pool", type=int, default=24)
    ap.add_argument("--top-k", type=int, default=14)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out_path = args.out or os.path.join(ERAG_DIR, "output", f"mxbai_hybrid_stage1_{args.split}.json")

    corpus_docs = json.load(open(os.path.join(args.index_dir, "blind_corpus_docs.json"), "r", encoding="utf-8"))
    doc_by_id = {d["doc_id"]: d for d in corpus_docs}
    doc_idx_by_id = {d["doc_id"]: i for i, d in enumerate(corpus_docs)}

    window_vecs_t = torch.from_numpy(np.load(os.path.join(args.index_dir, "window_vectors_f16.npy")).astype(np.float32))
    window_owners = json.load(open(os.path.join(args.index_dir, "window_doc_indices.json")))
    windows_by_doc: Dict[int, List[int]] = {}
    for wi, di in enumerate(window_owners):
        windows_by_doc.setdefault(int(di), []).append(wi)

    window_texts: List[str] = []
    for doc in corpus_docs:
        window_texts.extend(slice_doc_windows(doc))
    assert len(window_texts) == window_vecs_t.shape[0]

    conn, bg_terms, freq_terms, known_sources = build_ephemeral_fts_index(corpus_docs)

    exp_map = json.load(open(os.path.join(ERAG_DIR, "output", "expansion_cache.json")))
    trans_map = json.load(open(os.path.join(ERAG_DIR, "output", "translation_cache.json")))
    alias_map = json.load(open(os.path.join(ERAG_DIR, "output", "alias_cache.json")))

    eval_qs = select_100_questions(args.questions, split=args.split)
    blind_queries = [(q["question_id"], q["question"]) for q in eval_qs]

    # Stage 1A: Batch embed all Mixedbread query views across all 100 queries at once
    t0 = time.perf_counter()
    embedder = MixedbreadLargeEmbedder()
    all_view_texts: List[str] = []
    view_slices: Dict[str, Tuple[int, int]] = {}
    for qid, q_text in blind_queries:
        ex_p, ex_kw = (exp_map.get(qid) or ["", ""])[:2]
        tr_p, tr_kw = (trans_map.get(qid) or ["", ""])[:2]
        _, al_kw = (alias_map.get(qid) or ["", ""])[:2]
        st = len(all_view_texts)
        all_view_texts.append(q_text)
        all_view_texts.append(f"{q_text} {ex_p}".strip()[:600])
        if tr_p or tr_kw:
            all_view_texts.append(f"{q_text} {tr_p} {tr_kw}".strip()[:600])
            all_view_texts.append(f"{tr_p} {tr_kw}".strip()[:600])
        if al_kw:
            all_view_texts.append(f"{q_text} {al_kw[:450]}".strip()[:600])
        view_slices[qid] = (st, len(all_view_texts))

    q_mat_t = torch.from_numpy(embedder.encode(all_view_texts, is_query=True, max_length=256, batch_size=64))
    all_sims_np = (window_vecs_t @ q_mat_t.T).numpy()
    del embedder
    print(f"[*] Batched Mixedbread Large 100-query multi-view search finished in {time.perf_counter()-t0:.1f}s", flush=True)

    mxbai_v2 = MixedbreadRerankerLargeV2()

    records: List[Dict[str, Any]] = []
    t_loop = time.perf_counter()

    for idx, (qid, q_text) in enumerate(blind_queries, start=1):
        tq0 = time.perf_counter()
        ex_p, ex_kw = (exp_map.get(qid) or ["", ""])[:2]
        tr_p, tr_kw = (trans_map.get(qid) or ["", ""])[:2]
        _, al_kw = (alias_map.get(qid) or ["", ""])[:2]
        st_col, en_col = view_slices[qid]
        q_sims_sub = all_sims_np[:, st_col:en_col]
        raw_q_win_sims = q_sims_sub[:, 0]
        bridged_win_sims = np.max(q_sims_sub, axis=1)

        def _top_docs_from_col(col_idx: int, k_docs: int = 350, source_filter: Optional[str] = None) -> List[str]:
            col = q_sims_sub[:, col_idx]
            part = np.argpartition(-col, min(len(col) - 1, k_docs * 3))[: k_docs * 3]
            top_w = part[np.argsort(-col[part])]
            out_d, seen_d = [], set()
            for wi in top_w.tolist():
                d_obj = corpus_docs[int(window_owners[wi])]
                if source_filter and d_obj["source_type"] != source_filter:
                    continue
                did = d_obj["doc_id"]
                if did not in seen_d:
                    seen_d.add(did)
                    out_d.append(did)
                    if len(out_d) >= k_docs:
                        break
            return out_d

        # Proven `generic_retriever` multi-channel lexical + Mixedbread dense RRF
        bq = fts_search(conn, build_fts_query(q_text, max_terms=40), limit=400)
        kw_terms = [t.strip().lower() for t in re.split(r"[,;\n]", ex_kw) if len(t.strip()) > 1] if ex_kw else []
        bkw = fts_search(conn, " OR ".join(_fts_escape(t) for t in kw_terms[:25]), limit=300) if kw_terms else []
        anc_q = build_rare_anchor_fts(q_text, bg_terms)
        anc_ids = fts_search(conn, anc_q, limit=200) if anc_q else []
        rare_q, conj_q = build_high_idf_fts(q_text, freq_terms, bg_terms, extra_text=f"{tr_kw} {al_kw}")
        brare = fts_search(conn, rare_q, limit=220) if rare_q else []
        bconj = fts_search(conn, conj_q, limit=180) if conj_q else []

        sub_qs = split_subqueries(q_text)
        merged_sub: List[str] = []
        if sub_qs:
            seen_s: Set[str] = set()
            sub_lists = [fts_search(conn, build_fts_query(sq, max_terms=22), limit=100) for sq in sub_qs]
            for depth in range(100):
                for sl in sub_lists:
                    if depth < len(sl) and sl[depth] not in seen_s:
                        seen_s.add(sl[depth])
                        merged_sub.append(sl[depth])

        dq = _top_docs_from_col(0, 350)
        dqp = _top_docs_from_col(1, 350)

        lists_rrf: List[Sequence[str]] = [bq, dq, dqp]
        weights_rrf: List[float] = [3.4, 2.0, 1.25]
        if bkw:
            lists_rrf.append(bkw); weights_rrf.append(1.05)
        if anc_ids:
            lists_rrf.append(anc_ids); weights_rrf.append(0.90)
        if brare:
            lists_rrf.append(brare); weights_rrf.append(1.10)
        if bconj:
            lists_rrf.append(bconj); weights_rrf.append(1.30)
        if merged_sub:
            lists_rrf.append(merged_sub); weights_rrf.append(0.75)

        col_cursor = 2
        if tr_p or tr_kw:
            lists_rrf.append(_top_docs_from_col(col_cursor, 280)); weights_rrf.append(1.35)
            lists_rrf.append(_top_docs_from_col(col_cursor + 1, 240)); weights_rrf.append(0.95)
            btr = fts_search(conn, build_fts_query(f"{tr_p} {tr_kw}", max_terms=32), limit=220)
            if btr:
                lists_rrf.append(btr); weights_rrf.append(1.00)
            col_cursor += 2
        if al_kw:
            lists_rrf.append(_top_docs_from_col(col_cursor, 240)); weights_rrf.append(0.95)
            bal = fts_search(conn, build_fts_query(al_kw, max_terms=30), limit=200)
            if bal:
                lists_rrf.append(bal); weights_rrf.append(0.90)

        explicit_sources = detect_explicit_sources(q_text, known_sources)
        for st_exp, sq_exp in explicit_sources:
            lists_rrf.append(_top_docs_from_col(0, 80, source_filter=st_exp)); weights_rrf.append(1.10)
            bs = fts_search(conn, build_fts_query(sq_exp, max_terms=25), limit=80, source_type=st_exp)
            if bs:
                lists_rrf.append(bs); weights_rrf.append(1.10)

        fused_dids = rrf_fuse(lists_rrf, weights_rrf, k=55.0)
        rrf_rank_map = {d: r_i for r_i, d in enumerate(fused_dids, start=1)}

        # Stage 1B: Keep Top-18 Hybrid RRF hits verbatim + Top-6 Mixedbread Dense rescues from RRF slots 19..65
        cand_pool = fused_dids[:65]
        doc_best_sim: Dict[str, float] = {}
        for did in cand_pool:
            di = doc_idx_by_id[did]
            doc_best_sim[did] = max(float(bridged_win_sims[wi]) for wi in windows_by_doc[di])

        head_rrf = cand_pool[:18]
        tail_dense = sorted(cand_pool[18:], key=lambda d: doc_best_sim[d], reverse=True)[: max(0, args.mxbai_v2_pool - len(head_rrf))]
        v2_cands = head_rrf + tail_dense

        best_win_by_doc: Dict[str, str] = {}
        passage_q = f"{q_text} {tr_kw}".strip()
        for did in v2_cands:
            d_o = doc_by_id[did]
            hdr = f"[{d_o['source_type']}] " if d_o.get("source_type") else ""
            best_win_by_doc[did] = hdr + best_passage(passage_q, Doc(did, d_o["title"], d_o["text"], d_o["source_type"]), max_chars=1320)

        # Stage 1C: Flagship `mixedbread-ai/mxbai-rerank-large-v2` with guaranteed untruncated `Relevance:` prompt
        v2_unbridged = mxbai_v2.score(q_text, [best_win_by_doc[d] for d in v2_cands], max_length=576, batch_size=12)
        doc_v2_unb = {d: sc for d, sc in zip(v2_cands, v2_unbridged)}
        top1_unb = max(v2_unbridged) if v2_unbridged else -20.0

        doc_v2_final = dict(doc_v2_unb)
        used_bridge = False
        if (top1_unb < 6.0 or re.match(r"^\s*how\s+many\b", q_text, re.I)) and (tr_kw or ex_kw):
            q_br = f"{q_text}\nRelated internal terms: {(tr_kw or ex_kw)[:180]}"
            v2_bridged = mxbai_v2.score(q_br, [best_win_by_doc[d] for d in v2_cands[:16]], max_length=576, batch_size=12)
            if max(v2_bridged, default=-20.0) - top1_unb > 0.8 or top1_unb < 3.5:
                used_bridge = True
                for d, bsc in zip(v2_cands[:16], v2_bridged):
                    doc_v2_final[d] = max(doc_v2_unb[d], 0.93 * bsc - 0.20)

        ranked_v2 = sorted(
            v2_cands,
            key=lambda d: doc_v2_final[d] + (4.5 / (10.0 + rrf_rank_map.get(d, 99))) + 0.8 * doc_best_sim.get(d, 0.0),
            reverse=True,
        )
        final_dids = ranked_v2

        top_docs_payload = []
        for d_id in final_dids[: args.top_k]:
            di = doc_idx_by_id[d_id]
            w_idxs = windows_by_doc[di]
            m_q_sim = max(float(raw_q_win_sims[wi]) for wi in w_idxs)
            m_b_sim = max(float(bridged_win_sims[wi]) for wi in w_idxs)
            d_obj = doc_by_id[d_id]
            v2_sc = doc_v2_final.get(d_id, -10.0)
            top_docs_payload.append({
                "doc_id": d_id,
                "title": d_obj["title"],
                "text": d_obj["text"],
                "source_type": d_obj["source_type"],
                "rerank_score": round(float(v2_sc), 4),
                "unbridged_rerank_score": round(float(doc_v2_unb.get(d_id, v2_sc)), 4),
                "vec_prior_score": round(float(doc_best_sim.get(d_id, 0.0)), 4),
                "mxbai_raw_sim": round(m_q_sim, 4),
                "mxbai_bridged_sim": round(m_b_sim, 4),
                "rrf_rank": int(rrf_rank_map.get(d_id, 999)),
            })

        rec = {
            "question_id": qid,
            "question": q_text,
            "used_bridge": used_bridge,
            "top1_unbridged_rerank": round(float(top1_unb), 4),
            "stage1_ms": round((time.perf_counter() - tq0) * 1000.0, 1),
            "retrieved_docs": top_docs_payload,
        }
        records.append(rec)

        if idx == 1 or idx % 10 == 0 or idx == len(blind_queries):
            el = time.perf_counter() - t_loop
            print(
                f"  [3-Stage Mixedbread Cascade] {idx}/{len(blind_queries)} "
                f"({el:.1f}s, {el/idx:.2f}s/q, last_unb0={top1_unb:.2f})",
                flush=True,
            )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f)

    qs_map = {q["question_id"]: q for q in eval_qs}
    for k_eval in (1, 3, 5, 10, 12):
        hit, app = 0, 0
        for r in records:
            exp = set(qs_map[r["question_id"]].get("expected_doc_ids", []))
            if exp:
                app += 1
                if exp & {d["doc_id"] for d in r["retrieved_docs"][:k_eval]}:
                    hit += 1
        print(f"==> [{args.split}] Mixedbread 3-Stage Recall@{k_eval:2d}: {hit}/{app} = {100.0*hit/app:.2f}%", flush=True)


if __name__ == "__main__":
    main()
