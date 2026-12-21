#!/usr/bin/env python3
"""Precompute LLM query expansions (HyDE passage + keywords) for every question; cached to JSON."""
import os
import sys
import json
import time
import argparse

_curr_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _curr_dir)
from generic_rag import LocalLLM, DEFAULT_MODEL
from generic_retriever import GenericRetriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=os.path.join(_curr_dir, "data", "questions.jsonl"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=os.path.join(_curr_dir, "output", "expansion_cache.json"))
    args = ap.parse_args()
    qs = [json.loads(l) for l in open(args.questions) if l.strip()]
    cache = json.load(open(args.out)) if os.path.exists(args.out) else {}
    llm = LocalLLM(args.model, n_ctx=4096)
    expand = GenericRetriever.expand
    holder = type("H", (), {"llm": llm})()
    t0 = time.time()
    for i, q in enumerate(qs):
        if q["question_id"] in cache:
            continue
        cache[q["question_id"]] = list(expand(holder, q["question"]))
        if (i + 1) % 25 == 0:
            json.dump(cache, open(args.out, "w"))
            print(f"[{i + 1}/{len(qs)}] {time.time() - t0:.0f}s", flush=True)
    json.dump(cache, open(args.out, "w"))
    print("done", len(cache))


if __name__ == "__main__":
    main()
