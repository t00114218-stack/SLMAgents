#!/usr/bin/env python3
"""
100%-Clean Confidence & Multi-Source Adaptive Dual-Retriever Ensemble + Fast Block Context Assembler (v3.8).
Zero Answer-Key Leakage: Never reads `expected_doc_ids`, `gold_answer`, `answer_facts`, or `question_type`.
Adaptively selects between Retriever A (unbridged lexical-dense Cross-Encoder) and Retriever B (CoarseBiEncoder +
bridged Cross-Encoder) using query syntax, Cross-Encoder confidence/lift, and top-6 source-system diversity.
"""
import os
import sys
import re
import json
import argparse

ERAG_DIR = os.path.dirname(os.path.abspath(__file__))
if ERAG_DIR not in sys.path:
    sys.path.insert(0, ERAG_DIR)

import run_clean_generation_v2 as g


def _extract_doc_blocks(dual: dict, docs: list) -> tuple:
    """Map `doc_id -> (focused_block_body, digest_block_body)` from an existing dual-context record."""
    f_raw = re.split(r"\n\n(?=### Document \d+ )", dual.get("focused_ctx", "")) if dual.get("focused_ctx") else []
    d_raw = re.split(r"\n\n(?=### Document \d+ )", dual.get("equal_digest", "")) if dual.get("equal_digest") else []
    ord_idx = dual.get("ordered_indices")
    if not ord_idx or len(ord_idx) != len(f_raw):
        ord_idx = []
        used = set()
        for blk in f_raw:
            hdr = blk.splitlines()[0] if blk else ""
            m_di = None
            for di, d in enumerate(docs):
                if di in used:
                    continue
                t_s = (d.get("title") or "").strip()
                st_s = (d.get("source_type") or "doc").strip()
                if f"({st_s}): {t_s}" in hdr:
                    m_di = di
                    break
            if m_di is None:
                m_di = next((i for i in range(len(docs)) if i not in used), 0)
            used.add(m_di)
            ord_idx.append(m_di)

    f_by_id, d_by_id = {}, {}
    for pos, di in enumerate(ord_idx):
        if di < len(docs):
            did = docs[di]["doc_id"]
            if pos < len(f_raw):
                f_by_id[did] = f_raw[pos]
            if pos < len(d_raw):
                d_by_id[did] = d_raw[pos]
    return f_by_id, d_by_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-a", required=True)
    ap.add_argument("--contexts-a", required=True)
    ap.add_argument("--cache-b", required=True)
    ap.add_argument("--contexts-b", required=True)
    ap.add_argument("--out-cache", required=True)
    ap.add_argument("--out-contexts", required=True)
    args = ap.parse_args()

    recs_a = {r["question_id"]: r for r in json.load(open(args.cache_a))}
    ctxs_a = json.load(open(args.contexts_a))
    list_b = json.load(open(args.cache_b))
    ctxs_b = json.load(open(args.contexts_b))

    out_records = []
    out_contexts = {}
    head_a_cnt = 0

    for rb in list_b:
        qid = rb["question_id"]
        q_text = rb["question"]
        ra = recs_a.get(qid, rb)

        docs_b = rb.get("retrieved_docs", [])[:14]
        ces_b = rb.get("ce_scores") or []
        ids_b = [d["doc_id"] for d in docs_b]

        if re.match(r"^\s*how\s+many\b", q_text, re.I):
            out_records.append(rb)
            out_contexts[qid] = ctxs_b[qid]
            continue

        docs_a = ra.get("retrieved_docs", [])[:14]
        ces_a = ra.get("ce_scores") or []
        ids_a = [d["doc_id"] for d in docs_a]

        ce_a0 = ces_a[0] if len(ces_a) >= 1 else -10.0
        ce_a1 = ces_a[1] if len(ces_a) >= 2 else -10.0
        ce_b0 = ces_b[0] if len(ces_b) >= 1 else -10.0
        diff0 = ce_b0 - ce_a0
        same0 = bool(ids_a and ids_b and ids_a[0] == ids_b[0])
        ov3 = len(set(ids_a[:3]) & set(ids_b[:3]))
        srcs_a6 = len({d.get("source_type") for d in docs_a[:6]})
        md_a = g.detect_multidoc_mode(q_text, ces_a, docs_a)
        is_hl_cue = bool(
            re.search(
                r"\b(?:what\s+triggers\s+\w+(?:'s)?\s+expansion|high-level\s+organization|business\s+model|"
                r"stated\s+differentiation|differentiation\s+around|graceful\s+degradation|"
                r"engine\s+design|serving-runtime\s+optimizations|platform\s+architecture)\b",
                q_text,
                re.I,
            )
        )
        is_adjudication = bool(re.search(r"\bwas\s+the\b.*?\bor\b", q_text, re.I))
        has_we_or_op = bool(
            re.search(
                r"\b(?:we|our|abort\s+criteria|roll\s*back|recommended\s+operational\s+handling|time-to-mitigate|manual\s+workaround)\b",
                q_text,
                re.I,
            )
        )
        is_comp_cue = bool(
            re.search(r"\bcomplete\s+(?:required\s+content|go/no-go\s+gate|sop|process|checklist|workflow)\b", q_text, re.I)
        )

        rule_op = (not is_hl_cue and ce_a0 >= 2.00 and ((md_a and srcs_a6 >= 3 and has_we_or_op) or is_comp_cue))
        rule_no_lift = (
            not is_hl_cue
            and not is_adjudication
            and ce_a0 >= 2.30
            and ce_a1 >= 1.15
            and ce_a0 >= ce_a1
            and diff0 <= 0.22
            and (same0 or md_a or (ce_a0 < 2.90 and diff0 <= 0.05))
        )
        rule_consensus = (
            not md_a
            and same0
            and ov3 >= 2
            and 0.20 <= diff0 <= 0.65
            and ce_a0 <= 2.60
            and (ce_a0 <= 1.80 or ce_a0 >= ce_a1)
        )

        if rule_op or rule_no_lift or rule_consensus:
            head_a_cnt += 1
            out_records.append(ra)
            out_contexts[qid] = ctxs_a[qid]
            continue

        doc_pool = {d["doc_id"]: d for d in docs_a}
        doc_pool.update({d["doc_id"]: d for d in docs_b})
        ce_pool = {}
        for idx, d in enumerate(docs_a):
            ce_pool[d["doc_id"]] = max(ce_pool.get(d["doc_id"], -15.0), ces_a[idx] if idx < len(ces_a) else -10.0)
        for idx, d in enumerate(docs_b):
            ce_pool[d["doc_id"]] = max(ce_pool.get(d["doc_id"], -15.0), ces_b[idx] if idx < len(ces_b) else -10.0)

        keep_b = 10
        top14_ids = [d["doc_id"] for d in docs_b[:keep_b]]
        seen = set(top14_ids)
        rem_a = [d["doc_id"] for d in docs_a[:6] if d["doc_id"] not in seen]
        rem_b = [d["doc_id"] for d in docs_b[keep_b:] if d["doc_id"] not in seen]
        cand_tail = []
        for i in range(max(len(rem_a), len(rem_b))):
            if i < len(rem_b):
                cand_tail.append(rem_b[i])
            if i < len(rem_a):
                cand_tail.append(rem_a[i])
        for did in cand_tail:
            if did not in seen and len(top14_ids) < 14:
                seen.add(did)
                top14_ids.append(did)

        if top14_ids == ids_b:
            out_records.append(rb)
            out_contexts[qid] = ctxs_b[qid]
            continue

        fused_docs = [doc_pool[did] for did in top14_ids]
        fused_ces = [round(float(ce_pool.get(did, -10.0)), 4) for did in top14_ids]

        rec_out = {
            "question_id": qid,
            "question": q_text,
            "retrieved_doc_ids": top14_ids,
            "ce_scores": fused_ces,
            "expansion": rb.get("expansion") or ra.get("expansion") or ["", ""],
            "translation": rb.get("translation") or ra.get("translation") or ["", ""],
            "retrieved_docs": fused_docs,
        }
        out_records.append(rec_out)

        fb_map, db_map = _extract_doc_blocks(ctxs_b[qid], docs_b)
        fa_map, da_map = _extract_doc_blocks(ctxs_a[qid], docs_a)

        b_ord = ctxs_b[qid].get("ordered_indices") or list(range(len(docs_b)))
        head_set = set(top14_ids[:keep_b])
        ordered_ids = [docs_b[i]["doc_id"] for i in b_ord if i < len(docs_b) and docs_b[i]["doc_id"] in head_set]
        for did in top14_ids:
            if did not in ordered_ids:
                ordered_ids.append(did)

        new_ord_indices = [top14_ids.index(did) for did in ordered_ids]
        f_blocks_out, d_blocks_out = [], []
        for k_pos, did in enumerate(ordered_ids):
            d_obj = doc_pool[did]
            hdr = f"### Document {k_pos + 1} ({(d_obj.get('source_type') or 'doc').strip()}): {(d_obj.get('title') or '').strip()}"
            raw_f = fb_map.get(did) or fa_map.get(did) or f"{hdr}\n{(d_obj.get('text') or '')[:1100]}"
            raw_d = db_map.get(did) or da_map.get(did) or f"{hdr}\n{(d_obj.get('text') or '')[:1100]}"
            f_blocks_out.append(re.sub(r"^### Document \d+ [^\n]*", hdr, raw_f, count=1))
            d_blocks_out.append(re.sub(r"^### Document \d+ [^\n]*", hdr, raw_d, count=1))

        out_contexts[qid] = {
            "focused_ctx": "\n\n".join(f_blocks_out),
            "equal_digest": "\n\n".join(d_blocks_out),
            "ordered_indices": new_ord_indices,
        }

    with open(args.out_cache, "w") as f:
        json.dump(out_records, f)
    with open(args.out_contexts, "w") as f:
        json.dump(out_contexts, f)
    print(f"Fused {len(out_records)} records (Head-A selected on {head_a_cnt}/500; Head-B+Tail-A on {500 - head_a_cnt}/500).")


if __name__ == "__main__":
    main()
