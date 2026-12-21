#!/usr/bin/env python3
"""
Build a 100% zero-leakage per-sentence `MixedbreadRerankerLargeV2` + `MixedbreadLargeEmbedder` cache
(`leaderboard/enterprise_rag/output/wsp_sentence_v2_cache_all500.json`) for intact grammatical
sentences of top candidate documents (`cand_dids`) on MPS, so Stage-2 WSP ranks the exact
answer-bearing sentences at #1-#3 and stops cleanly instead of dumping full passages.
"""
import json
import os
import re
import sys
import time
import numpy as np
import torch

REPO_ROOT = os.getcwd()
ERAG_DIR = os.path.join(REPO_ROOT, "leaderboard", "enterprise_rag")
sys.path.insert(0, ERAG_DIR)

import run_wsp_hspnet_100 as rw
from build_mxbai_stage1_cache import MixedbreadRerankerLargeV2
from run_hspnet_mxbai_100 import MixedbreadLargeEmbedder


def main() -> None:
    out_dir = os.path.join(ERAG_DIR, "output")
    s1_path = os.path.join(out_dir, "mxbai_ensemble_stage1_all500.json")
    sc_path = os.path.join(out_dir, "wsp_span_features_all500.json")
    cache_out = os.path.join(out_dir, "wsp_sentence_v2_cache_all500.json")

    s1_recs = json.load(open(s1_path, "r", encoding="utf-8"))
    sc_map = json.load(open(sc_path, "r", encoding="utf-8"))

    existing = json.load(open(cache_out, "r", encoding="utf-8")) if os.path.isfile(cache_out) else {}

    t0 = time.perf_counter()
    q_texts = []
    s_texts = []
    q_slices = {}
    s_meta = {}

    for rec in s1_recs:
        qid = rec["question_id"]
        if qid in existing:
            continue
        qt = rec["question"]
        ql = qt.lower()
        docs = (rec.get("retrieved_docs") or [])[:10]
        if not docs:
            existing[qid] = {}
            continue
        foc_q, foc_raw, loc_raw, _ = rw.parse_question_roles(qt)
        all_q_st = rw.expand_tech_stems_fast(foc_raw, ql) | rw.expand_tech_stems_fast(loc_raw, ql)

        ce = sc_map.get(qid) or {"spans": []}
        # Already cached v2 probes so we don't re-score identical spans
        cached_v2 = {}
        for sp in ce.get("spans") or []:
            v2v = float(sp.get("v2_span_score", -20.0))
            if v2v > -19.0:
                key_p = (sp["doc_id"], (sp.get("clean_text") or "")[:36].lower().rstrip("."))
                cached_v2[key_p] = max(cached_v2.get(key_p, -20.0), v2v)

        q_idx = len(q_texts)
        q_texts.extend([qt, foc_q])
        q_slices[qid] = q_idx

        st_i = len(s_texts)
        meta_q = []
        # Collect intact grammatical sentences from top-5 retrieved docs (pre-capped at 36/doc by lexical+section relevance if huge)
        for d in docs[:5]:
            did = d["doc_id"]
            tit = (d.get("title") or "")[:55]
            doc_cands = []
            for sec, cl, _ in rw._stage2_segment_clean_lines(d, ql, False, False):
                if sec == "title" or rw._IRRELEVANT_SENT_RE.search(cl):
                    continue
                sec_pen = -0.5 if rw._LOW_SIGNAL_SEC_RE.search((sec or "").lower()) else 0.0
                for p in rw._split_intact_clauses(cl, allow_semicolon=False):
                    pol = rw._polish_grammatical_sentence(rw._strip_qa_wrapper_in_review(p, False))
                    if not pol or rw._is_zero_fact_smalltalk_question(pol) or rw._IRRELEVANT_SENT_RE.search(pol):
                        continue
                    if len(pol.split()) < 3 and not rw.extract_entities_plus(pol):
                        continue
                    st_l = rw.expand_tech_stems_fast(rw.extract_content_stems(f"{sec} {pol}"), f"{sec} {pol}".lower())
                    ov = len(st_l & all_q_st) / max(1, len(all_q_st))
                    has_num = 0.15 if re.search(r"\d", pol) else 0.0
                    is_pay = 0.25 if rw._PAYLOAD_ROLE_RE.search(sec or "") else 0.0
                    ctx_s = f"[{tit} > {sec[:45]}] {pol}" if sec and sec != tit else f"[{tit}] {pol}"
                    probe = pol[:36].lower().rstrip(".")
                    doc_cands.append((ov + has_num + is_pay + sec_pen, did, probe, ctx_s))
            doc_cands.sort(key=lambda x: -x[0])
            for _, did_c, probe, ctx_s in doc_cands[:36]:
                if (did_c, probe) in cached_v2:
                    existing.setdefault(qid, {})[f"{did_c}||{probe}"] = round(cached_v2[(did_c, probe)], 4)
                    continue
                s_texts.append(ctx_s)
                meta_q.append((did_c, probe, ctx_s))
        s_meta[qid] = (st_i, len(s_texts), meta_q)

    print(f"[*] Prepared {len(q_texts)//2} queries and {len(s_texts)} uncached sentences in {time.perf_counter()-t0:.1f}s", flush=True)

    if s_texts:
        t1 = time.perf_counter()
        emb = MixedbreadLargeEmbedder()
        qv = emb.encode(q_texts, is_query=True, max_length=128, batch_size=64)
        sv = emb.encode(s_texts, is_query=False, max_length=160, batch_size=128)
        del emb
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        print(f"[*] Phase 1 (MPS Embedder) finished in {time.perf_counter()-t1:.1f}s", flush=True)

        t2 = time.perf_counter()
        rr = MixedbreadRerankerLargeV2()
        done = 0
        for rec in s1_recs:
            qid = rec["question_id"]
            if qid not in s_meta:
                continue
            qt = rec["question"]
            qi = q_slices[qid]
            st_i, en_i, meta_q = s_meta[qid]
            q_entry = existing.setdefault(qid, {})
            if st_i < en_i:
                sims = np.maximum(sv[st_i:en_i] @ qv[qi], sv[st_i:en_i] @ qv[qi + 1])
                top_k = np.argsort(-sims)[:12]
                cands = [meta_q[int(i)][2] for i in top_k]
                scs = rr.score(qt, cands, max_length=192, batch_size=32)
                for idx_k, sc_v in zip(top_k, scs):
                    did_c, probe, _ = meta_q[int(idx_k)]
                    k_str = f"{did_c}||{probe}"
                    q_entry[k_str] = round(float(sc_v), 4)
            done += 1
            if done % 50 == 0 or done == len(s_meta):
                with open(cache_out, "w", encoding="utf-8") as f:
                    json.dump(existing, f)
                print(f"  [Phase 2 MPS Rerank-v2] {done}/{len(s_meta)} queries ({time.perf_counter()-t2:.1f}s)", flush=True)

    with open(cache_out, "w", encoding="utf-8") as f:
        json.dump(existing, f)
    print(f"[*] Saved {cache_out} ({len(existing)} queries) in {time.perf_counter()-t0:.1f}s total!", flush=True)


if __name__ == "__main__":
    main()
