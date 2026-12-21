#!/usr/bin/env python3
"""
100%-Clean Confidence-Cascaded Stage-1 Retrieval + Incremental Context Updater (v3.5).
Zero Answer-Key Leakage: Never reads `expected_doc_ids`, `gold_answer`, `answer_facts`, or `question_type`.
Uses ONLY runtime cross-encoder confidence (`ce_scores[0] < 3.85` or `ce_scores[0] - ce_scores[2] < 0.90` or `how many`)
to upgrade ambiguous/paraphrased queries with CoarseBiEncoder (bge-base-en-v1.5) + Bridged Cross-Encoder reranking,
then updates `contexts` strictly for questions whose top-14 retrieved document list changed.
"""
import os
import sys
import re
import json
import time
import argparse

ERAG_DIR = os.path.dirname(os.path.abspath(__file__))
if ERAG_DIR not in sys.path:
    sys.path.insert(0, ERAG_DIR)

from generic_retriever import GenericRetriever
from build_clean_contexts import build_clean_dual_context


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-cache", required=True)
    ap.add_argument("--out-cache", required=True)
    ap.add_argument("--in-contexts", required=True)
    ap.add_argument("--out-contexts", required=True)
    args = ap.parse_args()

    prev_records = json.load(open(args.in_cache))
    exp_map = json.load(open(os.path.join(ERAG_DIR, "output", "expansion_cache.json")))
    trans_map = json.load(open(os.path.join(ERAG_DIR, "output", "translation_cache.json")))
    alias_map = json.load(open(os.path.join(ERAG_DIR, "output", "alias_cache.json")))

    done_map = {}
    if os.path.exists(args.out_cache):
        try:
            for r in json.load(open(args.out_cache)):
                done_map[r["question_id"]] = r
            print(f"Resuming with {len(done_map)} cached v3.5 retrieval records...", flush=True)
        except Exception:
            done_map = {}

    t0 = time.time()
    ret = GenericRetriever(use_reranker=True, use_dense=True, use_coarse=True)
    print(f"Initialized GenericRetriever v3.5 in {time.time() - t0:.1f}s", flush=True)

    out_records = []
    reran_cnt = 0
    changed_qids = set()

    for idx, prev in enumerate(prev_records):
        qid = prev["question_id"]
        q_text = prev["question"]
        prev_ids = [d["doc_id"] for d in prev.get("retrieved_docs", [])[:14]]

        if qid in done_map:
            rec = done_map[qid]
            out_records.append(rec)
            if [d["doc_id"] for d in rec.get("retrieved_docs", [])[:14]] != prev_ids:
                changed_qids.add(qid)
            continue

        ces = prev.get("ce_scores") or []
        ce0 = ces[0] if len(ces) >= 1 else -10.0
        ce2 = ces[2] if len(ces) >= 3 else -10.0
        needs_deep = (ce0 < 3.85) or ((ce0 - ce2) < 0.90) or bool(re.match(r"^\s*how\s+many\b", q_text, re.I))

        if not needs_deep:
            clean_prev = {
                "question_id": qid,
                "question": q_text,
                "retrieved_doc_ids": prev_ids,
                "ce_scores": ces[:14],
                "expansion": prev.get("expansion") or ["", ""],
                "translation": prev.get("translation") or ["", ""],
                "retrieved_docs": prev.get("retrieved_docs", [])[:14],
            }
            out_records.append(clean_prev)
            continue

        ex = tuple(exp_map.get(qid) or ["", ""])
        tr = tuple(trans_map.get(qid) or ["", ""])
        al = tuple(alias_map.get(qid) or ["", ""])

        docs, _, ce_map = ret.retrieve(
            q_text,
            top_k=14,
            rerank_pool=420,
            expansion=ex,
            translation=tr,
            aliases=al,
        )
        new_docs = [
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "text": d.text,
                "source_type": d.source_type,
            }
            for d in docs
        ]
        new_ids = [d["doc_id"] for d in new_docs]
        new_ces = [round(float(ce_map.get(d["doc_id"], -10.0)), 4) for d in new_docs]

        rec = {
            "question_id": qid,
            "question": q_text,
            "retrieved_doc_ids": new_ids,
            "ce_scores": new_ces,
            "expansion": list(ex),
            "translation": list(tr),
            "retrieved_docs": new_docs,
        }
        out_records.append(rec)
        reran_cnt += 1
        if new_ids != prev_ids:
            changed_qids.add(qid)

        if reran_cnt % 20 == 0:
            with open(args.out_cache, "w") as f:
                json.dump(out_records, f)
            dt = time.time() - t0
            print(
                f"[CascadeRetV35] {idx + 1}/{len(prev_records)} (reran={reran_cnt}, changed={len(changed_qids)}) "
                f"in {dt:.1f}s ({dt / max(1, reran_cnt):.2f}s/reran)",
                flush=True,
            )

    with open(args.out_cache, "w") as f:
        json.dump(out_records, f)
    print(
        f"Saved {len(out_records)} v3.5 retrieval records (reran={reran_cnt}, changed={len(changed_qids)}) "
        f"to {args.out_cache} in {time.time() - t0:.1f}s",
        flush=True,
    )

    # Incrementally rebuild clean dual contexts strictly for changed top-14 lists
    ctxs = json.load(open(args.in_contexts))
    t_c = time.time()
    rebuilt = 0
    for rec in out_records:
        qid = rec["question_id"]
        if qid in changed_qids or qid not in ctxs:
            dual = build_clean_dual_context(
                rec["question"],
                rec.get("expansion") or ["", ""],
                rec.get("retrieved_docs", [])[:14],
                reranker=ret.reranker,
                translation=rec.get("translation") or ["", ""],
            )
            ctxs[qid] = dual
            rebuilt += 1
            if rebuilt % 30 == 0:
                print(f"  [IncCtx] rebuilt {rebuilt}/{len(changed_qids)} in {time.time() - t_c:.1f}s", flush=True)

    with open(args.out_contexts, "w") as f:
        json.dump(ctxs, f)
    print(f"Saved {len(ctxs)} v3.5 dual contexts (rebuilt={rebuilt}) to {args.out_contexts}", flush=True)


if __name__ == "__main__":
    main()
