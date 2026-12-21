#!/usr/bin/env python3
"""
Clean, zero-leakage Phrase-Substitution Query Expander (`alias_cache.json`).
Reads ONLY `question_id` and `question` from `questions.jsonl`.
Identifies descriptive/paraphrased noun phrases in the question and maps each to
standard technical, cloud, ML/systems, SRE, security, or commercial terminology
WITHOUT repeating the surface words of the question.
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


ALIAS_SYSTEM = (
    "You are an expert technical & enterprise search lexical bridge.\n"
    "Users often ask questions using everyday descriptive paraphrases instead of the exact technical, engineering, "
    "ML/systems, cloud, SRE, networking, security, HR, or commercial terms written in internal tickets, pull requests, "
    "wiki runbooks, Slack channels, emails, call transcripts, and CRM notes.\n"
    "Task:\n"
    "1. Identify 4 to 7 descriptive phrases or concepts in the user's Question.\n"
    "2. For each phrase, list 3 to 5 standard industry/engineering synonyms, abbreviations, CLI/metric terms, or "
    "canonical artifact titles that DO NOT simply repeat the user's words (for instance, mapping 'temporary web login token' "
    "to 'JWT, OAuth bearer, session cookie', or 'quarterly client review presentation' to 'QBR deck, renewal slide pack').\n"
    "3. Never invent fake ticket numbers, fake company names, or fictional dates.\n"
    "Output format (plain text):\n"
    "MAPPINGS:\n"
    "- <question phrase> -> <3-5 concrete non-overlapping technical/enterprise equivalents>\n"
    "SEARCH_TERMS: <22-30 comma-separated high-signal technical nouns, standard acronyms, and 2-word phrases>"
)


def generate_aliases(llm: Llama, question: str) -> list:
    r = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": ALIAS_SYSTEM},
            {"role": "user", "content": f"Question: {question}"},
        ],
        max_tokens=240,
        temperature=0.0,
    )
    out = (r["choices"][0]["message"]["content"] or "").strip()
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL).strip()

    rhs_parts = []
    for m in re.finditer(r"->\s*([^\n]+)", out):
        rhs_parts.append(m.group(1).strip())
    m_st = re.search(r"SEARCH_TERMS:\s*(.*)$", out, re.S | re.I)
    st = m_st.group(1).strip() if m_st else ""
    combined_terms = ", ".join([x for x in (rhs_parts + ([st] if st else [])) if x])
    return [out, combined_terms]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=os.path.join(ERAG_DIR, "data", "questions.jsonl"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(ERAG_DIR, "output", "alias_cache.json"))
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
        cache[qid] = generate_aliases(llm, q["question"])
        if (idx + 1) % 25 == 0 or idx + 1 == len(qs):
            with open(args.out, "w") as f:
                json.dump(cache, f)
            dt = time.time() - t0
            print(f"[Aliases {args.start}..{args.end}] {idx + 1}/{len(qs)} in {dt:.1f}s ({dt / max(1, idx + 1):.2f}s/q)", flush=True)


if __name__ == "__main__":
    main()
