#!/usr/bin/env python3
"""
EnterpriseRAG-Bench End-to-End Generic Runner
=============================================
Runs generic hybrid retrieval + generic local-LLM grounded generation without using
question_type, source_types, or hardcoded synonym/entity rules.
"""

import os
import sys
import json
import time
import argparse

_curr_dir = os.path.dirname(os.path.abspath(__file__))
if _curr_dir not in sys.path:
    sys.path.insert(0, _curr_dir)

from generic_retriever import GenericRetriever
from generic_rag import LocalLLM, answer_question, DEFAULT_MODEL
from run_generic_generation import add_supporting_evidence
from evaluate_metrics import evaluate, is_refusal


def main():
    ap = argparse.ArgumentParser(description="SLMAgents Generic EnterpriseRAG-Bench Runner")
    ap.add_argument("--questions", default=os.path.join(_curr_dir, "data", "questions.jsonl"))
    ap.add_argument("--output", default=os.path.join(_curr_dir, "output", "answers.jsonl"))
    ap.add_argument("--results", default=os.path.join(_curr_dir, "output", "results.json"))
    ap.add_argument("--expansions", default=os.path.join(_curr_dir, "output", "expansion_cache.json"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    questions = [json.loads(l) for l in open(args.questions) if l.strip()]
    if args.sample and not args.full:
        questions = questions[: args.sample]

    exp_cache = json.load(open(args.expansions)) if os.path.exists(args.expansions) else {}
    llm = LocalLLM(args.model)
    retriever = GenericRetriever(llm=llm, use_reranker=True, use_dense=True)

    done = {}
    if args.skip_existing and os.path.exists(args.output):
        for l in open(args.output):
            if l.strip():
                o = json.loads(l)
                done[o["question_id"]] = o

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    mode = "a" if done else "w"
    with open(args.output, mode, encoding="utf-8") as out_f:
        for i, q in enumerate(questions, 1):
            qid = q["question_id"]
            if qid in done:
                continue
            t0 = time.time()
            exp = None
            if qid in exp_cache:
                e = exp_cache[qid]
                exp = (e.get("passage", ""), e.get("keywords", ""))
            docs_obj, _, _ = retriever.retrieve(q["question"], top_k=args.top_k, expansion=exp)
            docs = [d.to_dict() for d in docs_obj]
            ans = answer_question(llm, q["question"], docs, max_docs=args.top_k)
            ans = add_supporting_evidence(q["question"], ans, docs, max_sents=22, max_words=750)
            doc_ids = [] if is_refusal(ans) else [d["doc_id"] for d in docs[: args.top_k]]
            rec = {"question_id": qid, "answer": ans, "document_ids": doc_ids}
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            print(f"[{i}/{len(questions)}] {qid} ({time.time() - t0:.1f}s)", flush=True)

    evaluate(args.questions, args.output, args.results)


if __name__ == "__main__":
    main()
