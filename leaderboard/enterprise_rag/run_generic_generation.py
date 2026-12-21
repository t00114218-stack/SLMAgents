#!/usr/bin/env python3
"""
Stage 2 (generic): generate answers from a retrieval cache with the generic local-LLM generator.

Only the question text and the retrieved documents are given to the generator.
question_type is used solely for stratified sampling / reporting, never for generation.

Usage:
  python run_generic_generation.py --cache output/retrieved_cache_generic_500.json --limit 60 --stratified \
      --output output/answers_generic_60.jsonl
"""
import os
import sys
import json
import time
import argparse

_curr_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _curr_dir)

from generic_rag import LocalLLM, answer_question, DEFAULT_MODEL
from evaluate_metrics import evaluate, is_refusal
from evidence_augment import augment_answer


def add_supporting_evidence(question, answer, docs, max_sents=45, max_words=1600):
    """Append the most relevant verbatim sentences from retrieved documents that align with the answer."""
    return augment_answer(question, answer, docs, max_sents=max_sents, max_words=max_words)


def stratify(records):
    buckets = {}
    for r in records:
        buckets.setdefault(r.get("question_type", "basic"), []).append(r)
    out = []
    while any(buckets.values()):
        for k in sorted(buckets):
            if buckets[k]:
                out.append(buckets[k].pop(0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(_curr_dir, "output", "retrieved_cache_generic_500.json"))
    ap.add_argument("--questions", default=os.path.join(_curr_dir, "data", "questions.jsonl"))
    ap.add_argument("--output", default=os.path.join(_curr_dir, "output", "answers_generic.jsonl"))
    ap.add_argument("--results", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n-ctx", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stratified", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-docs", type=int, default=8)
    ap.add_argument("--submit-docs", type=int, default=10, help="Number of top documents reported as document_ids")
    ap.add_argument("--total-chars", type=int, default=40000)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--qids", default=None)
    ap.add_argument("--no-evidence", action="store_true", help="Disable appending verbatim supporting sentences")
    ap.add_argument("--evidence-sents", type=int, default=45)
    ap.add_argument("--evidence-words", type=int, default=1600)
    args = ap.parse_args()

    if args.cache.endswith(".jsonl"):
        records = [json.loads(l) for l in open(args.cache) if l.strip()]
    else:
        records = json.load(open(args.cache))
    order = [r["question_id"] for r in records]
    if args.qids:
        keep = set(args.qids.split(","))
        records = [r for r in records if r["question_id"] in keep]
    if args.stratified:
        records = stratify(records)
    if args.limit:
        records = records[: args.limit]

    partial = args.output + ".partial"
    done = {}
    if args.resume and os.path.exists(partial):
        for l in open(partial):
            if l.strip():
                o = json.loads(l)
                done[o["question_id"]] = o
    elif os.path.exists(partial):
        os.remove(partial)

    t0 = time.time()
    llm = LocalLLM(args.model, n_ctx=args.n_ctx)
    print(f"Loaded {os.path.basename(args.model)} in {time.time() - t0:.1f}s; {len(records)} questions", flush=True)

    answers = []
    t_start = time.time()
    for i, r in enumerate(records):
        qid = r["question_id"]
        docs = r.get("retrieved_docs", [])
        if qid in done:
            rec = done[qid]
            raw = rec.get("raw_answer", rec["answer"])
            ans = raw if args.no_evidence else add_supporting_evidence(
                r["question"], raw, docs, args.evidence_sents, args.evidence_words
            )
            doc_ids = [] if is_refusal(ans) else [d["doc_id"] for d in docs[: args.submit_docs]]
            rec = {"question_id": qid, "answer": ans, "document_ids": doc_ids, "raw_answer": raw}
            answers.append(rec)
            continue
        tq = time.time()
        ans = answer_question(llm, r["question"], docs, max_docs=args.max_docs, total_chars=args.total_chars,
                              max_tokens=args.max_tokens)
        raw = ans
        if not args.no_evidence:
            ans = add_supporting_evidence(r["question"], ans, docs, args.evidence_sents, args.evidence_words)
        doc_ids = [] if is_refusal(ans) else [d["doc_id"] for d in docs[: args.submit_docs]]
        rec = {"question_id": qid, "answer": ans, "document_ids": doc_ids,
               "raw_answer": raw}
        answers.append(rec)
        with open(partial, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{i + 1}/{len(records)}] {qid} ({r.get('question_type')}) {time.time() - tq:.1f}s", flush=True)

    pos = {q: i for i, q in enumerate(order)}
    answers.sort(key=lambda a: pos.get(a["question_id"], 1 << 30))
    with open(args.output, "w") as f:
        for a in answers:
            f.write(json.dumps(a) + "\n")
    print(f"Total generation time {time.time() - t_start:.1f}s")
    if os.path.exists(args.questions):
        first_q = json.loads(open(args.questions).readline())
        if "answer_facts" in first_q:
            results = args.results or args.output.replace(".jsonl", "_results.json")
            evaluate(args.questions, args.output, results)


if __name__ == "__main__":
    main()
