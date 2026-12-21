#!/usr/bin/env python3
"""
Clean, zero-leakage Stage-2 context builder.
Inputs: ONLY `question` text and `retrieved_docs` from GenericRetriever cache.
Never reads `expected_doc_ids`, `gold_answer`, `answer_facts`, or `question_type`,
and uses zero domain-specific wordlists.

Produces two views per question:
  1. `focused_ctx` (~25k chars): guaranteed per-doc budgets across all 10 retrieved docs,
     with paragraph selection driven by 50/50 corpus-local IDF overlap + TorchReranker (bge-reranker-v2-m3).
  2. `equal_digest` (~12.5k chars): equal-weight (~1,250 chars/doc) top cross-encoder excerpts across
     all 10 docs so multi-document synthesis/verification gives equal visibility to Docs 3..10.
"""
import os
import sys
import json
import math
import re
import time
import argparse
from collections import Counter

ERAG_DIR = os.path.dirname(os.path.abspath(__file__))
if ERAG_DIR not in sys.path:
    sys.path.insert(0, ERAG_DIR)

from generic_rag import normalize_doc_text, _split_paragraphs, _tokens, _stem, _STOP
from generic_retriever import TorchReranker


def unpack_doc(text: str) -> str:
    t = normalize_doc_text(text or "")
    t = re.sub(r"\r\n?", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def _z_norm(vals: list) -> list:
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-6:
        return [0.0 for _ in vals]
    return [(v - lo) / (hi - lo) for v in vals]


def _select_ranked_paras(paras: list, comb: list, cap: int) -> str:
    n_p = len(paras)
    if n_p == 0:
        return ""
    order = sorted(range(n_p), key=lambda i: (-comb[i], i))
    chosen = set()
    total = 0
    if len(paras[0]) < cap * 0.24:
        chosen.add(0)
        total += len(paras[0])
    for i in order:
        for j in (i, i + 1, i - 1):
            if 0 <= j < n_p and j not in chosen:
                if total + len(paras[j]) > cap and chosen:
                    continue
                chosen.add(j)
                total += len(paras[j])
        if total >= cap * 0.94:
            break
    if not chosen:
        chosen.add(order[0])
    out_p, prev = [], None
    for j in sorted(chosen):
        if prev is not None and j != prev + 1:
            out_p.append("[...]")
        out_p.append(paras[j])
        prev = j
    return "\n\n".join(out_p)


def build_clean_dual_context(
    question: str,
    expansion: list,
    docs: list,
    reranker: TorchReranker,
    translation: list = None,
) -> dict:
    docs = docs[:14]
    if not docs:
        return {"focused_ctx": "", "equal_digest": ""}

    parsed = []
    para_df = Counter()
    n_paras = 0
    for di, d in enumerate(docs):
        title = (d.get("title") or "").strip() or f"Document {di + 1}"
        stype = (d.get("source_type") or "doc").strip()
        norm = unpack_doc(d.get("text") or "")
        paras = _split_paragraphs(norm, max_para_chars=880)
        for p in paras:
            para_df.update({_stem(w) for w in _tokens(p)})
            n_paras += 1
        parsed.append({
            "di": di,
            "doc_id": d.get("doc_id", ""),
            "title": title,
            "stype": stype,
            "norm": norm,
            "paras": paras,
            "full_low": (title + "\n" + norm).lower(),
        })
    idf = {w: math.log(1.0 + n_paras / (1.0 + c)) for w, c in para_df.items()}

    # Purely statistical rarity promotion (zero domain wordlists):
    # If a mid-sentence capitalized proper noun (excluding calendar months/days) or code/ticket identifier
    # in `question` appears in only 1 or 2 of the retrieved docs, promote those exact-entity docs to the top.
    _CALENDAR_WORDS = {
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december", "jan", "feb", "mar", "apr",
        "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    }
    q_no_init = re.sub(r"(?:^|(?<=[.?!]\s))['\"(\[]*[A-Z][a-z]+\b", " ", question)
    rare_doc_hits = []
    cand_anchors = set()
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9]{2,})\b", q_no_init):
        wl = m.group(1).lower()
        if wl not in _STOP and wl not in _CALENDAR_WORDS:
            cand_anchors.add(wl)
    for m in re.finditer(r"\b[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)+\b", question):
        tok = m.group(0).lower()
        if "_" in tok or "." in tok or re.match(r"^[a-z]{2,8}-\d+$", tok):
            cand_anchors.add(tok)

    for anc in sorted(cand_anchors):
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(anc) + r"(?![a-z0-9])")
        hits = [p["di"] for p in parsed if pat.search(p["full_low"])]
        if 1 <= len(hits) <= 2:
            rare_doc_hits.extend(hits)

    promoted = []
    for di in rare_doc_hits:
        if di not in promoted:
            promoted.append(di)
    ordered_indices = promoted + [p["di"] for p in parsed if p["di"] not in promoted]
    chosen_docs = [parsed[i] for i in ordered_indices]

    # Guaranteed per-doc caps across top-12 docs in focused_ctx + all 14 docs in equal_digest
    base_caps = [5200, 4000, 3200, 2600, 2200, 1900, 1650, 1450, 1300, 1200, 1100, 1000, 950, 900]
    digest_cap = 1280
    rollover = 0

    exp_kw = expansion[1] if expansion and len(expansion) > 1 and expansion[1] else ""
    tr_txt = " ".join(x for x in (translation or []) if x)
    q_lex_str = f"{question} {tr_txt} {exp_kw}".strip()
    q_stems = {_stem(w) for w in _tokens(q_lex_str)}

    plans = []
    ce_passages = []
    ce_refs = []

    for idx, p in enumerate(chosen_docs):
        bcap = base_caps[idx] if idx < len(base_caps) else 1200
        bonus = min(2000 if idx == 0 else 1200, max(0, rollover))
        cap = bcap + bonus
        paras = p["paras"]
        lex_scores = []
        for para in paras:
            p_stems = {_stem(w) for w in _tokens(para)}
            s = sum(idf.get(w, 1.0) for w in (q_stems & p_stems))
            s /= math.sqrt(max(30, len(para)) / 30.0) ** 0.5
            lex_scores.append(s)

        used_len = len(p["norm"])
        if used_len <= cap:
            rollover += (bcap - used_len)
        else:
            rollover -= bonus

        p_idx = len(plans)
        need_ce = len(paras) > 1 and (used_len > cap or used_len > digest_cap)
        plans.append({
            "p": p,
            "cap": cap,
            "full_fits_cap": used_len <= cap or not paras,
            "full_fits_digest": used_len <= digest_cap or not paras,
            "lex_scores": lex_scores,
            "ce_scores": None,
        })
        if need_ce and reranker is not None:
            if idx < 6 or len(paras) <= 16:
                cand_pis = list(range(len(paras)))
            else:
                # Top-12 lexical + last 2 paragraphs (captures conclusions/final replies)
                top_lex = sorted(range(len(paras)), key=lambda i: -lex_scores[i])[:12]
                tail_pis = [len(paras) - 2, len(paras) - 1]
                cand_pis = sorted(set(top_lex + [x for x in tail_pis if x >= 0]))
            for pi in cand_pis:
                ce_refs.append((p_idx, pi))
                ce_passages.append(f"{p['title']} ({p['stype']})\n{paras[pi]}")

    if ce_passages and reranker is not None:
        ce_logits = reranker.score(question, ce_passages, max_length=352, batch=40)
        per_plan = {}
        for (p_idx, pi), logit in zip(ce_refs, ce_logits):
            per_plan.setdefault(p_idx, {})[pi] = logit
        for p_idx, cmap in per_plan.items():
            n_p = len(plans[p_idx]["p"]["paras"])
            lo_val = min(cmap.values()) - 2.0
            plans[p_idx]["ce_scores"] = [cmap.get(pi, lo_val) for pi in range(n_p)]

    focused_blocks = []
    digest_blocks = []
    for idx, plan in enumerate(plans):
        p = plan["p"]
        paras = p["paras"]
        n_p = len(paras)
        if n_p > 0:
            n_lex = _z_norm(plan["lex_scores"])
            n_ce = _z_norm(plan["ce_scores"]) if plan["ce_scores"] is not None else n_lex
            comb = [0.45 * n_lex[i] + 0.55 * n_ce[i] for i in range(n_p)]
            # Thread/ticket final messages frequently hold the final decision, negotiated counter-proposal, or resolution
            if p["stype"] in ("gmail", "slack", "jira", "linear", "github") and n_p >= 2:
                comb[-1] += 0.28
                if n_p >= 3:
                    comb[-2] += 0.18
        else:
            comb = []

        f_body = p["norm"] if plan["full_fits_cap"] else _select_ranked_paras(paras, comb, plan["cap"])
        d_body = p["norm"] if plan["full_fits_digest"] else _select_ranked_paras(paras, comb, digest_cap)

        hdr = f"### Document {idx + 1} ({p['stype']}): {p['title']}"
        if idx < 14:
            focused_blocks.append(f"{hdr}\n{f_body.strip()}")
        digest_blocks.append(f"{hdr}\n{d_body.strip()}")

    return {
        "focused_ctx": "\n\n".join(focused_blocks),
        "equal_digest": "\n\n".join(digest_blocks),
        "ordered_indices": ordered_indices,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="Clean GenericRetriever output JSON list")
    ap.add_argument("--out", required=True, help="Output dual-context JSON map")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    records = json.load(open(args.cache))
    if args.limit > 0:
        records = records[:args.limit]

    t0 = time.time()
    print(f"Loading TorchReranker on MPS for {len(records)} clean retrieval records...", flush=True)
    reranker = TorchReranker()
    print(f"Loaded TorchReranker on {reranker.device} in {time.time() - t0:.1f}s", flush=True)

    out = {}
    f_lens, d_lens = [], []
    for idx, rec in enumerate(records):
        qid = rec["question_id"]
        q_text = rec["question"]
        exp = rec.get("expansion") or ["", ""]
        trans = rec.get("translation") or ["", ""]
        docs = rec.get("retrieved_docs", [])[:14]
        dual = build_clean_dual_context(q_text, exp, docs, reranker=reranker, translation=trans)
        out[qid] = dual
        f_lens.append(len(dual["focused_ctx"]))
        d_lens.append(len(dual["equal_digest"]))
        if (idx + 1) % 50 == 0 or idx + 1 == len(records):
            dt = time.time() - t0
            print(
                f"  [{idx + 1}/{len(records)}] {dt:.1f}s ({dt / max(1, idx + 1):.2f}s/q) | "
                f"avg focused={sum(f_lens)/len(f_lens):.0f}c, digest={sum(d_lens)/len(d_lens):.0f}c",
                flush=True,
            )

    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"Saved {len(out)} clean dual contexts to {args.out} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
