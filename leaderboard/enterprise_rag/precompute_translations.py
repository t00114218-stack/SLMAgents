#!/usr/bin/env python3
"""
Clean, zero-leakage Technical De-Paraphrasing Query Translator worker.
Reads ONLY `question_id` and `question` from `questions.jsonl`.
Translates everyday paraphrased phrasing into standard technical/operational vocabulary
without inventing fictional acronyms, fake ticket IDs, or fake dates.
"""
import os
import sys
import json
import re
import time
import argparse

ERAG_DIR = os.path.dirname(os.path.abspath(__file__))
if ERAG_DIR not in sys.path:
    sys.path.insert(0, ERAG_DIR)

from llama_cpp import Llama
from generic_rag import DEFAULT_MODEL


TRANSLATE_SYSTEM = (
    "You are a search query translator for a software and AI infrastructure company internal search engine "
    "(Slack, email, meeting transcripts, tickets, wiki docs, PRs, CRM notes).\n"
    "Employees often describe technical, cloud, operational, or commercial concepts in everyday paraphrased language "
    "instead of the standard engineering/business terms used in internal documents.\n"
    "CRITICAL RULES:\n"
    "1. NEVER invent fictional internal acronyms, fake PR/ticket numbers, fake dates, or made-up module names.\n"
    "2. Translate EVERY paraphrased phrase in the question into real-world standard engineering, ML/LLM, cloud, SRE, "
    "security, networking, HTTP status code, hardware, regional, time/unit, and commercial terms.\n"
    "Output format:\n"
    "TECHNICAL_REWRITE: <1-2 sentences restating the exact question using standard technical and operational vocabulary>\n"
    "SYNONYM_TERMS: <20-28 comma-separated single technical words, abbreviations, codes, and 2-word technical phrases>"
)


def translate_one(llm: Llama, question: str) -> list:
    r = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": TRANSLATE_SYSTEM},
            {"role": "user", "content": f"Question: {question}"},
        ],
        max_tokens=220,
        temperature=0.0,
    )
    out = (r["choices"][0]["message"]["content"] or "").strip()
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL).strip()
    m1 = re.search(r"TECHNICAL_REWRITE:\s*(.*?)(?:\n\s*SYNONYM_TERMS:|$)", out, re.S | re.I)
    m2 = re.search(r"SYNONYM_TERMS:\s*(.*)$", out, re.S | re.I)
    rew = m1.group(1).strip() if m1 else out.strip()
    syn = m2.group(1).strip() if m2 else ""
    return [rew, syn]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=os.path.join(ERAG_DIR, "data", "questions.jsonl"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    qs = [json.loads(l) for l in open(args.questions) if l.strip()][args.start:args.end]
    cache = json.load(open(args.out)) if os.path.exists(args.out) else {}

    llm = Llama(
        model_path=DEFAULT_MODEL,
        n_ctx=2048,
        n_batch=512,
        n_threads=args.threads,
        n_gpu_layers=-1,
        flash_attn=True,
        verbose=False,
        seed=0,
    )

    t0 = time.time()
    for idx, q in enumerate(qs):
        qid = q["question_id"]
        if qid in cache:
            continue
        cache[qid] = translate_one(llm, q["question"])
        if (idx + 1) % 25 == 0 or idx + 1 == len(qs):
            with open(args.out, "w") as f:
                json.dump(cache, f)
            dt = time.time() - t0
            print(f"[Translate {args.start}..{args.end}] {idx + 1}/{len(qs)} in {dt:.1f}s ({dt / max(1, idx + 1):.2f}s/q)", flush=True)


if __name__ == "__main__":
    main()
