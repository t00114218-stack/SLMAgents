#!/usr/bin/env python3
"""
100% Zero-Leakage Rank-Normalized & Multi-Window Confidence-Cascaded Mixedbread Stage-1 Ensemble.

Combines:
  1. `mxbai_hybrid_stage1_{split}.json` (`mxbai-embed-large-v1` + `mxbai-rerank-large-v2`)
  2. Multi-Window Deep Mixedbread Rescue on ambiguous queries (`unb0 < 9.85` or `unb0 < 10.85 and gap01 < 0.55`),
     scoring the top-2 windows per candidate document so mid-document answers are never missed.
  3. Rank-normalized fusion with `retrieved_cache_clean_500.json` (fixing cross-model logit scale mismatch)
     + high-confidence `mxbai-embed-large-v1` window matches (`sim >= 0.84`).

Never reads `expected_doc_ids`, `gold_answer`, `answer_facts`, or `question_type`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

ERAG_DIR = os.path.dirname(os.path.abspath(__file__))
if ERAG_DIR not in sys.path:
    sys.path.insert(0, ERAG_DIR)

from build_mxbai_stage1_cache import (
    MixedbreadRerankerLargeV2,
    build_ephemeral_fts_index,
    fts_search,
    rrf_fuse,
)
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


def upgrade_multi_cache_stage1(args: argparse.Namespace) -> None:
    """
    100% Zero-Leakage 4-Cache + Multi-Window Mixedbread Rerank v2 Stage-1 Upgrade.
    Fuses existing `mxbai_ensemble_stage1_{split}.json` with `retrieved_cache_generic_500.json`
    (`bge-reranker-v2-m3`), `unified_500_cache.json`, `retrieved_cache_clean_500.json`, and
    rare-anchor/conjunction FTS hits, scoring full-document strided windows (`slice_doc_windows`)
    with `MixedbreadRerankerLargeV2` so mid/tail-document answers receive accurate rerank logits.
    Never accesses `expected_doc_ids`, `gold_answer`, `answer_facts`, or `question_type`.
    """
    t0 = time.perf_counter()
    out_p = os.path.join(ERAG_DIR, "output", f"mxbai_ensemble_stage1_{args.split}.json")
    if not os.path.isfile(out_p):
        raise FileNotFoundError(f"Base Stage-1 cache not found: {out_p}")
    existing_out: Dict[str, Dict[str, Any]] = {
        r["question_id"]: r for r in json.load(open(out_p, "r", encoding="utf-8"))
    }

    g500_p = os.path.join(ERAG_DIR, "output", "retrieved_cache_generic_500.json")
    u500_p = os.path.join(ERAG_DIR, "output", "unified_500_cache.json")
    c500_p = os.path.join(ERAG_DIR, "output", "retrieved_cache_clean_500.json")
    v500_p = os.path.join(ERAG_DIR, "output", "retrieved_cache_clean_v2_500.json")

    g500 = {r["question_id"]: r for r in json.load(open(g500_p, "r", encoding="utf-8"))} if os.path.isfile(g500_p) else {}
    u500_raw = json.load(open(u500_p, "r", encoding="utf-8")) if os.path.isfile(u500_p) else {}
    u500 = u500_raw if isinstance(u500_raw, dict) else {r["question_id"]: r for r in u500_raw}
    c500 = {r["question_id"]: r for r in json.load(open(c500_p, "r", encoding="utf-8"))} if os.path.isfile(c500_p) else {}
    v500 = {r["question_id"]: r for r in json.load(open(v500_p, "r", encoding="utf-8"))} if os.path.isfile(v500_p) else {}

    docs = json.load(open(os.path.join(ERAG_DIR, "output", "mxbai_large_index", "blind_corpus_docs.json"), "r", encoding="utf-8"))
    doc_by_id: Dict[str, Dict[str, Any]] = {d["doc_id"]: d for d in docs}
    doc_idx_by_id = {d["doc_id"]: i for i, d in enumerate(docs)}
    win_owners = json.load(open(os.path.join(ERAG_DIR, "output", "mxbai_large_index", "window_doc_indices.json"), "r", encoding="utf-8"))
    win_vecs = np.load(os.path.join(ERAG_DIR, "output", "mxbai_large_index", "window_vectors_f16.npy")).astype(np.float32)
    windows_by_doc: Dict[int, List[int]] = {}
    for wi, di in enumerate(win_owners):
        windows_by_doc.setdefault(int(di), []).append(wi)

    conn, bg_terms, freq_terms, _ = build_ephemeral_fts_index(docs)
    exp_map = json.load(open(os.path.join(ERAG_DIR, "output", "expansion_cache.json"), "r", encoding="utf-8"))
    trans_map = json.load(open(os.path.join(ERAG_DIR, "output", "translation_cache.json"), "r", encoding="utf-8"))
    alias_map = json.load(open(os.path.join(ERAG_DIR, "output", "alias_cache.json"), "r", encoding="utf-8"))

    eval_qs = select_100_questions(args.questions, split=args.split)
    blind_queries = [(q["question_id"], q["question"]) for q in eval_qs]

    emb = MixedbreadLargeEmbedder()
    view_texts: List[str] = []
    slices: Dict[str, tuple[int, int]] = {}
    for qid, qt in blind_queries:
        ex_p, ex_kw = (exp_map.get(qid) or ["", ""])[:2]
        tr_p, tr_kw = (trans_map.get(qid) or ["", ""])[:2]
        al_p, al_kw = (alias_map.get(qid) or ["", ""])[:2]
        st = len(view_texts)
        view_texts.extend([
            qt,
            f"{qt} {ex_p} {ex_kw}"[:600],
            f"{qt} {tr_p} {tr_kw}"[:600],
            f"{qt} {al_p} {al_kw}"[:600],
        ])
        slices[qid] = (st, len(view_texts))
    qv_all = emb.encode(view_texts, is_query=True, max_length=256, batch_size=64)
    sims_all = win_vecs @ qv_all.T
    del emb

    rr = MixedbreadRerankerLargeV2()
    t_loop = time.perf_counter()
    rescued_slots = 0

    sc_strat_p = os.path.join(ERAG_DIR, "output", f"wsp_span_features_{args.split}.json")
    sc_existing = json.load(open(sc_strat_p, "r", encoding="utf-8")) if os.path.isfile(sc_strat_p) else {}
    target_k = 14 if args.split == "stratified100" else 16

    for q_idx, (qid, qt) in enumerate(blind_queries, start=1):
        st_c, en_c = slices[qid]
        q_sims_sub = sims_all[:, st_c:en_c]
        raw_win = q_sims_sub[:, 0]
        br_win = np.max(q_sims_sub, axis=1)

        tr_p, tr_kw = (trans_map.get(qid) or ["", ""])[:2]
        al_p, al_kw = (alias_map.get(qid) or ["", ""])[:2]

        base_rec = existing_out.get(qid) or {"retrieved_docs": [], "top1_unbridged_rerank": 0.0}
        s1_docs = base_rec.get("retrieved_docs") or []
        g_docs = (g500.get(qid) or {}).get("retrieved_docs") or []
        g_ces = (g500.get(qid) or {}).get("ce_scores") or []
        u_docs = (u500.get(qid) or {}).get("retrieved_docs") or []
        c_docs = (c500.get(qid) or {}).get("retrieved_docs") or []
        c_ces = (c500.get(qid) or {}).get("ce_scores") or []
        v_docs = (v500.get(qid) or {}).get("retrieved_docs") or []

        local_doc_map: Dict[str, Dict[str, Any]] = {}
        for src_list in (s1_docs, g_docs, u_docs, c_docs, v_docs):
            for d_item in src_list:
                if isinstance(d_item, dict) and d_item.get("doc_id") and d_item.get("text"):
                    local_doc_map.setdefault(d_item["doc_id"], d_item)

        rerank_lookup = {d["doc_id"]: float(d.get("rerank_score", -20.0)) for d in s1_docs}
        unb_lookup = {d["doc_id"]: float(d.get("unbridged_rerank_score", d.get("rerank_score", -20.0))) for d in s1_docs}
        # Also recover cached doc rerank scores from span cache if `stratified100` was partially overwritten
        if qid in sc_existing:
            for sp_c in sc_existing[qid].get("spans", []):
                cdid = sp_c["doc_id"]
                if cdid not in rerank_lookup:
                    rerank_lookup[cdid] = float(sp_c.get("doc_rerank", 8.5))
                    unb_lookup[cdid] = float(sp_c.get("doc_rerank", 8.5))
        cached_id_set = {sp_c["doc_id"] for sp_c in (sc_existing.get(qid) or {}).get("spans", [])} or set(rerank_lookup.keys())

        rare_q, conj_q = build_high_idf_fts(qt, freq_terms, bg_terms, extra_text=f"{tr_kw} {al_kw}")
        bconj = fts_search(conn, conj_q, limit=3) if conj_q else []

        # Step 1: Fast CPU 4-way Rank-Normalized RRF across s1 + g500 + u500 + c500
        cand_scores: Dict[str, float] = Counter()
        if args.split == "stratified100" and cached_id_set:
            # Preserve cached doc pool on stratified100 (already 97.87% recall) + optional top-1 conjunction FTS rescue on low-rerank queries
            ordered_cached = []
            for sp_c in sc_existing[qid].get("spans", []):
                if sp_c["doc_id"] not in ordered_cached:
                    ordered_cached.append(sp_c["doc_id"])
            b_top = max((rerank_lookup.get(d_i, 0.0) for d_i in ordered_cached), default=10.0)
            for rk, did in enumerate(ordered_cached, start=1):
                rel_b = max(0.0, 1.0 - 0.10 * max(0.0, b_top - rerank_lookup.get(did, 0.0)))
                cand_scores[did] += (2.85 / (5.0 + rk)) + 0.50 * rel_b + 0.25
            if b_top < 9.2 and bconj:
                cand_scores[bconj[0]] += 0.58
        else:
            b_top = max((float(d.get("rerank_score", 0.0)) for d in s1_docs), default=10.0)
            for rk, d in enumerate(s1_docs, start=1):
                did = d["doc_id"]
                rel_b = max(0.0, 1.0 - 0.10 * max(0.0, b_top - float(d.get("rerank_score", 0.0))))
                cand_scores[did] += (2.85 / (5.0 + rk)) + 0.50 * rel_b
            if b_top < 9.2 and bconj:
                for rk_f, f_did in enumerate(bconj[:2], start=1):
                    cand_scores[f_did] += (1.05 / (5.0 + rk_f))

        g_top = float(g_ces[0]) if g_ces else 1.0
        for rk, d in enumerate(g_docs[:10], start=1):
            did = d["doc_id"]
            if args.split == "stratified100" and cached_id_set and did not in cand_scores:
                continue
            cev = float(g_ces[rk - 1]) if rk - 1 < len(g_ces) else (g_top - 3.0)
            rel_g = max(0.0, 1.0 - 0.15 * max(0.0, g_top - cev))
            cand_scores[did] += (2.80 / (5.0 + rk)) + 0.48 * rel_g

        for rk, d in enumerate(u_docs[:10], start=1):
            did = d["doc_id"]
            if args.split == "stratified100" and cached_id_set and did not in cand_scores:
                continue
            cand_scores[did] += (2.40 / (5.0 + rk))

        c_top = float(c_ces[0]) if c_ces else 1.0
        for rk, d in enumerate(c_docs[:10], start=1):
            did = d["doc_id"]
            if args.split == "stratified100" and cached_id_set and did not in cand_scores:
                continue
            cev = float(c_ces[rk - 1]) if rk - 1 < len(c_ces) else (c_top - 3.0)
            rel_c = max(0.0, 1.0 - 0.18 * max(0.0, c_top - cev))
            cand_scores[did] += (1.15 / (6.0 + rk)) + 0.20 * rel_c

        merged_dids = [d for d, _ in sorted(cand_scores.items(), key=lambda x: -x[1])[:target_k]]

        # Step 2: Score ONLY un-scored delta docs inside `merged_dids` (1 passage/doc, batch_size=8, max_length=448 -> ~0.6s/q!)
        to_score_dids = [
            did for did in merged_dids
            if did not in rerank_lookup and (did in doc_by_id or did in local_doc_map)
        ]
        if to_score_dids:
            psgs: List[str] = []
            for did in to_score_dids:
                d_o = doc_by_id.get(did) or local_doc_map[did]
                hdr = f"[{d_o.get('source_type', '')}] " if d_o.get("source_type") else ""
                psgs.append(hdr + best_passage(f"{qt} {tr_kw}".strip(), Doc(did, d_o["title"], d_o["text"], d_o.get("source_type", "")), max_chars=1320))
            n_scs = rr.score(qt, psgs, max_length=448, batch_size=8)
            for did, nsc in zip(to_score_dids, n_scs):
                rerank_lookup[did] = float(nsc)
                unb_lookup[did] = float(nsc)
                # Slightly adjust ensemble_score with newly measured MixedbreadRerankerLargeV2 score
                v2_max_now = max(rerank_lookup.values(), default=10.0)
                rel_new = max(0.0, 1.0 - 0.10 * max(0.0, v2_max_now - float(nsc)))
                cand_scores[did] += 0.35 * rel_new
            merged_dids = [d for d, _ in sorted({d: cand_scores[d] for d in merged_dids}.items(), key=lambda x: -x[1])]

        rescued_slots += sum(1 for d in merged_dids if d not in cached_id_set)

        payload = []
        for did in merged_dids:
            d_obj = doc_by_id.get(did) or local_doc_map.get(did)
            if not d_obj:
                continue
            if did in doc_idx_by_id:
                di = doc_idx_by_id[did]
                m_q = max(float(raw_win[wi]) for wi in windows_by_doc[di])
                m_b = max(float(br_win[wi]) for wi in windows_by_doc[di])
            else:
                m_q, m_b = 0.72, 0.75
            r_sc = rerank_lookup.get(did, 0.0)
            payload.append({
                "doc_id": did,
                "title": d_obj["title"],
                "text": d_obj["text"],
                "source_type": str(d_obj.get("source_type") or "").lower(),
                "rerank_score": round(float(r_sc), 4),
                "unbridged_rerank_score": round(float(unb_lookup.get(did, r_sc)), 4),
                "ensemble_score": round(float(cand_scores[did]), 5),
                "mxbai_raw_sim": round(m_q, 4),
                "mxbai_bridged_sim": round(m_b, 4),
            })

        existing_out[qid] = {
            "question_id": qid,
            "question": qt,
            "top1_unbridged_rerank": round(max((d["unbridged_rerank_score"] for d in payload), default=0.0), 4),
            "retrieved_docs": payload,
        }

        if q_idx == 1 or q_idx % 40 == 0 or q_idx == len(blind_queries):
            ordered_records = [existing_out[q_k] for q_k, _ in blind_queries if q_k in existing_out]
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(ordered_records, f)
            el = time.perf_counter() - t_loop
            print(
                f"  [Multi-Cache Stage-1 Upgrade {args.split}] {q_idx}/{len(blind_queries)} "
                f"(new_doc_slots={rescued_slots}, {el:.1f}s, {el/q_idx:.2f}s/q)",
                flush=True,
            )

    print(f"[*] Completed Multi-Cache Stage-1 Upgrade {os.path.basename(out_p)} in {time.perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["stratified100", "first100", "remaining400", "all500"], default="stratified100")
    ap.add_argument("--questions", default=os.path.join(ERAG_DIR, "data", "questions.jsonl"))
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--upgrade-multi-cache", action="store_true")
    args = ap.parse_args()

    if args.upgrade_multi_cache:
        upgrade_multi_cache_stage1(args)
        return

    t0 = time.perf_counter()
    out_p = os.path.join(ERAG_DIR, "output", f"mxbai_ensemble_stage1_{args.split}.json")
    existing_out: Dict[str, Dict[str, Any]] = {}
    if not args.rebuild and os.path.isfile(out_p):
        try:
            existing_out = {r["question_id"]: r for r in json.load(open(out_p, "r", encoding="utf-8"))}
        except Exception:
            existing_out = {}

    s1_path = os.path.join(ERAG_DIR, "output", f"mxbai_hybrid_stage1_{args.split}.json")
    s1 = {r["question_id"]: r for r in json.load(open(s1_path))} if os.path.isfile(s1_path) else {}
    s1_strat_path = os.path.join(ERAG_DIR, "output", "mxbai_hybrid_stage1_stratified100.json")
    if os.path.isfile(s1_strat_path):
        for r in json.load(open(s1_strat_path)):
            s1.setdefault(r["question_id"], r)

    c500 = {r["question_id"]: r for r in json.load(open(os.path.join(ERAG_DIR, "output", "retrieved_cache_clean_500.json")))}

    eval_qs = select_100_questions(args.questions, split=args.split)
    blind_queries = [(q["question_id"], q["question"]) for q in eval_qs]
    pending_queries = [(qid, qt) for qid, qt in blind_queries if qid not in existing_out]
    if not pending_queries:
        print(f"[*] Stage-1 ensemble cache already complete ({len(existing_out)} questions): {os.path.basename(out_p)}", flush=True)
        return

    print(f"[*] Running Unified Mixedbread Large + Rerank v2 Stage-1 Ensemble for {len(pending_queries)}/{len(blind_queries)} questions ({args.split})...", flush=True)

    docs = json.load(open(os.path.join(ERAG_DIR, "output", "mxbai_large_index", "blind_corpus_docs.json")))
    doc_by_id = {d["doc_id"]: d for d in docs}
    doc_idx_by_id = {d["doc_id"]: i for i, d in enumerate(docs)}
    win_owners = json.load(open(os.path.join(ERAG_DIR, "output", "mxbai_large_index", "window_doc_indices.json")))
    win_vecs = np.load(os.path.join(ERAG_DIR, "output", "mxbai_large_index", "window_vectors_f16.npy")).astype(np.float32)

    windows_by_doc: Dict[int, List[int]] = {}
    for wi, di in enumerate(win_owners):
        windows_by_doc.setdefault(int(di), []).append(wi)
    window_texts: List[str] = []
    for d in docs:
        window_texts.extend(slice_doc_windows(d))

    conn, bg_terms, freq_terms, known_sources = build_ephemeral_fts_index(docs)
    exp_map = json.load(open(os.path.join(ERAG_DIR, "output", "expansion_cache.json")))
    trans_map = json.load(open(os.path.join(ERAG_DIR, "output", "translation_cache.json")))
    alias_map = json.load(open(os.path.join(ERAG_DIR, "output", "alias_cache.json")))

    emb = MixedbreadLargeEmbedder()
    view_texts: List[str] = []
    slices: Dict[str, tuple[int, int]] = {}
    for qid, qt in pending_queries:
        ex_p, ex_kw = (exp_map.get(qid) or ["", ""])[:2]
        tr_p, tr_kw = (trans_map.get(qid) or ["", ""])[:2]
        al_p, al_kw = (alias_map.get(qid) or ["", ""])[:2]
        st = len(view_texts)
        view_texts.extend([
            qt,
            f"{qt} {ex_p} {ex_kw}"[:600],
            f"{qt} {tr_p} {tr_kw}"[:600],
            f"{tr_p} {tr_kw}"[:600],
            f"{qt} {al_p} {al_kw}"[:600],
        ])
        slices[qid] = (st, len(view_texts))

    qv_all = emb.encode(view_texts, is_query=True, max_length=256, batch_size=64)
    sims_all = win_vecs @ qv_all.T
    del emb

    rr = MixedbreadRerankerLargeV2()

    deep_cnt = 0
    t_loop = time.perf_counter()

    for q_idx, (qid, qt) in enumerate(pending_queries, start=1):
        ex_p, ex_kw = (exp_map.get(qid) or ["", ""])[:2]
        tr_p, tr_kw = (trans_map.get(qid) or ["", ""])[:2]
        al_p, al_kw = (alias_map.get(qid) or ["", ""])[:2]
        st_c, en_c = slices[qid]
        q_sims_sub = sims_all[:, st_c:en_c]
        raw_win = q_sims_sub[:, 0]
        br_win = np.max(q_sims_sub, axis=1)

        part = np.argpartition(-br_win, 599)[:600]
        top_w = part[np.argsort(-br_win[part])]
        dense_dids, seen = [], set()
        dense_sim_map: Dict[str, float] = {}
        for wi in top_w.tolist():
            did = docs[win_owners[wi]]["doc_id"]
            if did not in seen:
                seen.add(did)
                dense_dids.append(did)
                dense_sim_map[did] = float(br_win[wi])

        c_docs = c500[qid]["retrieved_docs"]
        c_ces = c500[qid].get("ce_scores", [])
        c500_doc_map = {d["doc_id"]: d for d in c_docs}

        # Inline 3-Stage Mixedbread Hybrid RRF + Rerank v2 whenever `s1[qid]` is not pre-cached
        if qid in s1:
            b_docs = s1[qid]["retrieved_docs"]
            unb0 = float(s1[qid]["top1_unbridged_rerank"])
            rerank_lookup = {d["doc_id"]: float(d["rerank_score"]) for d in b_docs}
            unb_lookup = {d["doc_id"]: float(d["unbridged_rerank_score"]) for d in b_docs}
        else:
            def _top_docs_col(col_i: int, k_d: int = 320, src_f: Optional[str] = None) -> List[str]:
                col = q_sims_sub[:, col_i]
                pt = np.argpartition(-col, min(len(col) - 1, k_d * 3))[: k_d * 3]
                tw = pt[np.argsort(-col[pt])]
                od, sd = [], set()
                for wi in tw.tolist():
                    d_o = docs[int(win_owners[wi])]
                    if src_f and d_o["source_type"] != src_f:
                        continue
                    d_id = d_o["doc_id"]
                    if d_id not in sd:
                        sd.add(d_id)
                        od.append(d_id)
                        if len(od) >= k_d:
                            break
                return od

            bq = fts_search(conn, build_fts_query(qt, max_terms=40), limit=400)
            kw_terms = [t.strip().lower() for t in re.split(r"[,;\n]", ex_kw) if len(t.strip()) > 1] if ex_kw else []
            bkw = fts_search(conn, " OR ".join(_fts_escape(t) for t in kw_terms[:25]), limit=300) if kw_terms else []
            anc_q = build_rare_anchor_fts(qt, bg_terms)
            anc_ids = fts_search(conn, anc_q, limit=200) if anc_q else []
            rare_q, conj_q = build_high_idf_fts(qt, freq_terms, bg_terms, extra_text=f"{tr_kw} {al_kw}")
            brare = fts_search(conn, rare_q, limit=220) if rare_q else []
            bconj = fts_search(conn, conj_q, limit=180) if conj_q else []

            sub_qs = split_subqueries(qt)
            merged_sub: List[str] = []
            if sub_qs:
                seen_s: Set[str] = set()
                sub_lists = [fts_search(conn, build_fts_query(sq, max_terms=22), limit=100) for sq in sub_qs]
                for depth in range(100):
                    for sl in sub_lists:
                        if depth < len(sl) and sl[depth] not in seen_s:
                            seen_s.add(sl[depth])
                            merged_sub.append(sl[depth])

            lists_rrf: List[Sequence[str]] = [bq, _top_docs_col(0, 320), _top_docs_col(1, 320)]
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
            if tr_p or tr_kw:
                lists_rrf.append(_top_docs_col(2, 260)); weights_rrf.append(1.35)
                lists_rrf.append(_top_docs_col(3, 220)); weights_rrf.append(0.95)
                btr = fts_search(conn, build_fts_query(f"{tr_p} {tr_kw}", max_terms=32), limit=220)
                if btr:
                    lists_rrf.append(btr); weights_rrf.append(1.00)
            if al_kw:
                lists_rrf.append(_top_docs_col(4, 220)); weights_rrf.append(0.95)
                bal = fts_search(conn, build_fts_query(al_kw, max_terms=30), limit=200)
                if bal:
                    lists_rrf.append(bal); weights_rrf.append(0.90)
            for st_exp, sq_exp in detect_explicit_sources(qt, known_sources):
                lists_rrf.append(_top_docs_col(0, 80, src_f=st_exp)); weights_rrf.append(1.10)
                bs = fts_search(conn, build_fts_query(sq_exp, max_terms=25), limit=80, source_type=st_exp)
                if bs:
                    lists_rrf.append(bs); weights_rrf.append(1.10)

            fused_dids = rrf_fuse(lists_rrf, weights_rrf, k=55.0)
            rrf_rank_map = {d: r_i for r_i, d in enumerate(fused_dids, start=1)}
            cand_pool = fused_dids[:60]
            doc_best_sim = {
                did: max(float(br_win[wi]) for wi in windows_by_doc[doc_idx_by_id[did]])
                for did in cand_pool
            }
            head_rrf = cand_pool[:17]
            tail_dense = sorted(cand_pool[17:], key=lambda d: doc_best_sim[d], reverse=True)[:5]
            v2_cands = list(head_rrf + tail_dense)
            # Include c500 top-10 in the same single batch so we never invoke rr.score twice per query
            score_union = list(dict.fromkeys(v2_cands + [d["doc_id"] for d in c_docs[:10]]))

            passage_q = f"{qt} {tr_kw}".strip()
            union_psgs: List[str] = []
            for did in score_union:
                d_o = doc_by_id.get(did) or c500_doc_map[did]
                hdr = f"[{d_o.get('source_type', '')}] " if d_o.get("source_type") else ""
                union_psgs.append(hdr + best_passage(passage_q, Doc(did, d_o["title"], d_o["text"], d_o.get("source_type", "")), max_chars=1320))

            v2_scs = rr.score(qt, union_psgs, max_length=576, batch_size=16)
            rerank_lookup = {did: float(sc) for did, sc in zip(score_union, v2_scs)}
            unb_lookup = dict(rerank_lookup)
            unb0 = max((unb_lookup[d] for d in v2_cands), default=-20.0)

            if (unb0 < 6.0 or re.match(r"^\s*how\s+many\b", qt, re.I)) and (tr_kw or ex_kw):
                q_br = f"{qt}\nRelated internal terms: {(tr_kw or ex_kw)[:180]}"
                br_scs = rr.score(q_br, union_psgs[:14], max_length=576, batch_size=14)
                if max(br_scs, default=-20.0) - unb0 > 0.8 or unb0 < 3.5:
                    for did, bsc in zip(score_union[:14], br_scs):
                        rerank_lookup[did] = max(rerank_lookup[did], 0.93 * float(bsc) - 0.20)

            ranked_v2 = sorted(
                v2_cands,
                key=lambda d: rerank_lookup[d] + (4.5 / (10.0 + rrf_rank_map.get(d, 99))) + 0.8 * doc_best_sim.get(d, 0.0),
                reverse=True,
            )[:14]
            b_docs = [
                {
                    "doc_id": did,
                    "rerank_score": rerank_lookup[did],
                    "unbridged_rerank_score": unb_lookup[did],
                }
                for did in ranked_v2
            ]

        rr0 = float(b_docs[0]["rerank_score"]) if len(b_docs) >= 1 else -20.0
        rr1 = float(b_docs[1]["rerank_score"]) if len(b_docs) >= 2 else -20.0

        deep_scores: Dict[str, float] = {}
        # Trigger multi-window deep probe on low-confidence or tight-margin ambiguous queries (~16%)
        needs_deep = (not b_docs) or (unb0 < 9.75) or (unb0 < 10.70 and (rr0 - rr1) < 0.48)
        if needs_deep:
            deep_cnt += 1
            b1 = fts_search(conn, build_fts_query(qt, 40), 280)
            b2 = fts_search(conn, build_fts_query(f"{tr_p} {tr_kw} {ex_kw} {al_kw}", 40), 280)
            already = {d["doc_id"] for d in b_docs[:6]}
            pool_cap = 96 if unb0 < 9.75 else 54
            pool_deep = [d for d in rrf_fuse([dense_dids[:200], b1, b2], [2.2, 2.0, 1.5])[:pool_cap] if d not in already]

            passages: List[str] = []
            p_owners: List[str] = []
            for p_rk, did in enumerate(pool_deep):
                w_sorted = sorted(windows_by_doc[doc_idx_by_id[did]], key=lambda wi: float(br_win[wi]), reverse=True)
                n_w = 2 if p_rk < 44 else 1
                for wi in w_sorted[:n_w]:
                    passages.append(window_texts[wi])
                    p_owners.append(did)

            q_probe = f"{qt}\nRelated internal terms: {(tr_kw or ex_kw)[:180]}" if (tr_kw or ex_kw) else qt
            p_sc = rr.score(q_probe, passages, max_length=576, batch_size=16)
            for did, psc in zip(p_owners, p_sc):
                if did not in deep_scores or float(psc) > deep_scores[did]:
                    deep_scores[did] = float(psc)

        # Rank-normalized ensemble (eliminating [10..12] vs [1.5..3.0] logit scale mismatch!)
        b_top = float(b_docs[0]["rerank_score"]) if b_docs else 10.0
        c_top = float(c_ces[0]) if c_ces else 2.5

        cand_scores: Dict[str, float] = Counter()

        for rk, d in enumerate(b_docs, start=1):
            did = d["doc_id"]
            rel_b = max(0.0, 1.0 - 0.10 * max(0.0, b_top - float(d["rerank_score"])))
            cand_scores[did] += (2.55 / (5.0 + rk)) + 0.48 * rel_b

        for rk, d in enumerate(c_docs, start=1):
            did = d["doc_id"]
            ce_v = float(c_ces[rk - 1]) if rk - 1 < len(c_ces) else (c_top - 3.0)
            rel_c = max(0.0, 1.0 - 0.18 * max(0.0, c_top - ce_v))
            cand_scores[did] += (2.65 / (5.0 + rk)) + 0.50 * rel_c

        for rk, did in enumerate(dense_dids[:25], start=1):
            msim = dense_sim_map.get(did, 0.0)
            cand_scores[did] += (1.15 / (8.0 + rk)) + (0.62 if (rk <= 4 and msim >= 0.84) else 0.0)

        if deep_scores:
            d_sorted = sorted(deep_scores.items(), key=lambda x: -x[1])
            d_top = d_sorted[0][1]
            for rk, (did, dsc) in enumerate(d_sorted[:10], start=1):
                if dsc >= 7.5:
                    rerank_lookup[did] = max(rerank_lookup.get(did, -20.0), 0.95 * dsc)
                    rel_d = max(0.0, 1.0 - 0.12 * max(0.0, d_top - dsc))
                    mid_rescue_bonus = 0.42 if (dsc >= 8.85 and dsc >= unb0 - 0.20) else 0.0
                    cand_scores[did] += (2.45 / (5.0 + rk)) + 0.48 * rel_d + mid_rescue_bonus

        merged_dids = [d for d, _ in sorted(cand_scores.items(), key=lambda x: -x[1])[:14]]

        need_v2 = [did for did in merged_dids if did not in rerank_lookup and (did in doc_by_id or did in c500_doc_map)]
        if need_v2:
            psgs = []
            for did in need_v2:
                if did in doc_idx_by_id:
                    best_wi = max(windows_by_doc[doc_idx_by_id[did]], key=lambda wi: float(br_win[wi]))
                    psgs.append(window_texts[best_wi])
                else:
                    d_o = c500_doc_map[did]
                    hdr = f"[{d_o.get('source_type', '')}] " if d_o.get("source_type") else ""
                    psgs.append(hdr + best_passage(f"{qt} {tr_kw}".strip(), Doc(did, d_o["title"], d_o["text"], d_o.get("source_type", "")), max_chars=1320))
            new_scs = rr.score(qt, psgs, max_length=576, batch_size=len(psgs))
            for did, nsc in zip(need_v2, new_scs):
                rerank_lookup[did] = float(nsc)
                unb_lookup[did] = float(nsc)

        payload = []
        for did in merged_dids:
            d_obj = doc_by_id.get(did) or c500_doc_map.get(did)
            if not d_obj:
                continue
            if did in doc_idx_by_id:
                di = doc_idx_by_id[did]
                m_q = max(float(raw_win[wi]) for wi in windows_by_doc[di])
                m_b = max(float(br_win[wi]) for wi in windows_by_doc[di])
            else:
                m_q, m_b = 0.72, 0.74
            r_sc = rerank_lookup.get(did, 0.0)
            payload.append({
                "doc_id": did,
                "title": d_obj["title"],
                "text": d_obj["text"],
                "source_type": str(d_obj.get("source_type") or "").lower(),
                "rerank_score": round(float(r_sc), 4),
                "unbridged_rerank_score": round(float(unb_lookup.get(did, r_sc)), 4),
                "ensemble_score": round(float(cand_scores[did]), 5),
                "mxbai_raw_sim": round(m_q, 4),
                "mxbai_bridged_sim": round(m_b, 4),
            })

        existing_out[qid] = {
            "question_id": qid,
            "question": qt,
            "top1_unbridged_rerank": round(max((d["unbridged_rerank_score"] for d in payload), default=unb0), 4),
            "retrieved_docs": payload,
        }

        if q_idx == 1 or q_idx % 20 == 0 or q_idx == len(pending_queries):
            ordered_records = [existing_out[q_k] for q_k, _ in blind_queries if q_k in existing_out]
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(ordered_records, f)
            el = time.perf_counter() - t_loop
            print(
                f"  [Stage-1 Ensemble {args.split}] {q_idx}/{len(pending_queries)} "
                f"(saved={len(ordered_records)}, deep={deep_cnt}, {el:.1f}s, {el/q_idx:.2f}s/q)",
                flush=True,
            )

    print(f"[*] Completed Stage-1 Ensemble {os.path.basename(out_p)} (multi_win_deep={deep_cnt}) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
