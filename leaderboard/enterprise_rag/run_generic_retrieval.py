#!/usr/bin/env python3
"""
Stage 1 (generic): retrieval with GenericRetriever, measuring recall and writing a cache for Stage 2.

Usage:
  python run_generic_retrieval.py --no-expansion --output output/retrieved_cache_generic_noexp.json
  python run_generic_retrieval.py --output output/retrieved_cache_clean_500.json
"""
import os
import sys
import json
import time
import argparse
from collections import defaultdict

_curr_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _curr_dir)

from generic_retriever import GenericRetriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=os.path.join(_curr_dir, "data", "questions.jsonl"))
    ap.add_argument("--output", default=os.path.join(_curr_dir, "output", "retrieved_cache_generic.json"))
    ap.add_argument("--model", default=None, help="GGUF model for query expansion")
    ap.add_argument("--no-expansion", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--expansion-cache", default=os.path.join(_curr_dir, "output", "expansion_cache.json"))
    ap.add_argument("--translation-cache", default=os.path.join(_curr_dir, "output", "translation_cache.json"))
    ap.add_argument("--alias-cache", default=os.path.join(_curr_dir, "output", "alias_cache.json"))
    ap.add_argument("--top-k", type=int, default=14)
    ap.add_argument("--pool", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--every", type=int, default=1, help="Take every N-th question (representative subset)")
    ap.add_argument("--qids", default="", help="Optional comma-separated qids for targeted verification")
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.questions) if l.strip()]
    if args.qids:
        wanted = set(args.qids.split(","))
        qs = [q for q in qs if q["question_id"] in wanted]
    else:
        qs = qs[:: args.every]
        if args.limit:
            qs = qs[: args.limit]

    exp_cache = {}
    if os.path.exists(args.expansion_cache):
        exp_cache = json.load(open(args.expansion_cache))

    trans_cache = {}
    if not args.no_expansion and os.path.exists(args.translation_cache):
        trans_cache = json.load(open(args.translation_cache))

    alias_cache = {}
    if not args.no_expansion and os.path.exists(args.alias_cache):
        alias_cache = json.load(open(args.alias_cache))

    need_llm = not args.no_expansion and any(q["question_id"] not in exp_cache for q in qs)
    llm = None
    if need_llm:
        from generic_rag import LocalLLM, DEFAULT_MODEL
        llm = LocalLLM(args.model or DEFAULT_MODEL, n_ctx=4096)
    ret = GenericRetriever(llm=llm, use_reranker=not args.no_rerank)

    records = []
    partial = args.output + ".partial.jsonl"
    done = {}
    if os.path.exists(partial):
        for l in open(partial):
            if l.strip():
                o = json.loads(l)
                done[o["question_id"]] = o
        print(f"Resuming retrieval: {len(done)} already in {partial}", flush=True)

    ranks = defaultdict(list)
    cov_hits = defaultdict(int)
    cov_k_hits = defaultdict(int)
    cov_tot = defaultdict(int)
    t0 = time.time()
    for i, q in enumerate(qs):
        qid = q["question_id"]
        exp_ids = set(q.get("expected_doc_ids", []))
        qtype = q.get("question_type", "verification")
        if qid in done:
            rec = done[qid]
            records.append(rec)
            ids = rec["retrieved_doc_ids"]
            if exp_ids:
                ranks[qtype].append(next((j for j, d in enumerate(ids[:10]) if d in exp_ids), None))
                cov_hits[qtype] += len(exp_ids & set(ids[:10]))
                cov_k_hits[qtype] += len(exp_ids & set(ids))
                cov_tot[qtype] += len(exp_ids)
            continue
        expansion = ("", "") if args.no_expansion else (tuple(exp_cache[qid]) if qid in exp_cache else None)
        translation = ("", "") if args.no_expansion else (tuple(trans_cache[qid]) if qid in trans_cache else ("", ""))
        aliases = ("", "") if args.no_expansion else (tuple(alias_cache[qid]) if qid in alias_cache else ("", ""))
        docs, exp, ce = ret.retrieve(
            q["question"],
            top_k=args.top_k,
            rerank_pool=args.pool,
            expansion=expansion,
            translation=translation,
            aliases=aliases,
        )
        if not args.no_expansion:
            exp_cache[qid] = list(exp)
        ids = [d.doc_id for d in docs]
        rank = next((j for j, d in enumerate(ids[:10]) if d in exp_ids), None)
        if exp_ids:
            ranks[qtype].append(rank)
            cov_hits[qtype] += len(exp_ids & set(ids[:10]))
            cov_k_hits[qtype] += len(exp_ids & set(ids))
            cov_tot[qtype] += len(exp_ids)
        rec = {
            "question_id": qid,
            "question": q["question"],
            "question_type": qtype,
            "expected_doc_ids": list(exp_ids),
            "retrieved_doc_ids": ids,
            "ce_scores": [round(ce.get(d, 0.0), 4) for d in ids],
            "expansion": list(exp),
            "translation": list(translation),
            "retrieved_docs": [d.to_dict() for d in docs],
        }
        records.append(rec)
        with open(partial, "a") as pf:
            pf.write(json.dumps(rec) + "\n")
        if (i + 1) % 25 == 0 or i + 1 == len(qs):
            el = time.time() - t0
            print(f"[{i + 1}/{len(qs)}] {el:.0f}s ({el / (i + 1):.2f}s/q)", flush=True)
            if not args.no_expansion and need_llm:
                json.dump(exp_cache, open(args.expansion_cache, "w"))

    if not args.no_expansion and need_llm:
        json.dump(exp_cache, open(args.expansion_cache, "w"))
    json.dump(records, open(args.output, "w"))
    if os.path.exists(partial):
        os.remove(partial)

    def rec_at(lst, k):
        return 100.0 * sum(1 for r in lst if r is not None and r < k) / max(1, len(lst))

    allr = [r for v in ranks.values() for r in v]
    print(f"\n{'category':26s} {'n':>4s} {'R@1':>6s} {'R@3':>6s} {'R@5':>6s} {'R@8':>6s} {'R@10':>6s} {'Cov@10':>8s} {'Cov@K':>8s}")
    for c in sorted(ranks):
        v = ranks[c]
        cv = 100.0 * cov_hits[c] / max(1, cov_tot[c])
        cvk = 100.0 * cov_k_hits[c] / max(1, cov_tot[c])
        print(f"{c:26s} {len(v):4d} {rec_at(v,1):6.1f} {rec_at(v,3):6.1f} {rec_at(v,5):6.1f} {rec_at(v,8):6.1f} {rec_at(v,10):6.1f} {cv:7.1f}% {cvk:7.1f}%")
    tot_cv = 100.0 * sum(cov_hits.values()) / max(1, sum(cov_tot.values()))
    tot_cvk = 100.0 * sum(cov_k_hits.values()) / max(1, sum(cov_tot.values()))
    print(f"{'ALL':26s} {len(allr):4d} {rec_at(allr,1):6.1f} {rec_at(allr,3):6.1f} {rec_at(allr,5):6.1f} {rec_at(allr,8):6.1f} {rec_at(allr,10):6.1f} {tot_cv:7.1f}% {tot_cvk:7.1f}%")
    print(f"time {time.time() - t0:.0f}s ({(time.time() - t0)/max(1, len(qs)):.2f}s/q)")


if __name__ == "__main__":
    main()
