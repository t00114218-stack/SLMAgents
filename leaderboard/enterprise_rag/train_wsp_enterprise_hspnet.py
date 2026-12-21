#!/usr/bin/env python3
"""
Weak Supervision Programming (`WSP`) Trainer & INT8 ONNX Exporter for Enterprise `HSPNet`.

Adapts `HSPNet` Levels 2, 3, and 4 (`GlobalSentenceGraphModule`, `AutoregressivePointerDecoder`,
and `WordOffsetSpanPointer`) to enterprise engineering/operations documents using Snorkel-style
programmatic Labeling Functions (`LFs`) over STRICTLY HELD-OUT unlabeled corpus documents
(100% disjoint from all 100 evaluation questions and their retrieved top-5 candidate pools).

Labeling Functions (`WSP`):
  - `LF_PAYLOAD_POSITIVE`: Resolution, root-cause, decision, mitigation, rollback, reviewers/approvals,
    action items, and linearized specification table spans carrying concrete technical entities/metrics.
  - `LF_SYMPTOM_ECHO_NEGATIVE`: Opening problem/symptom summaries (`Issue summary`, `Customer reports`,
    `Steps to reproduce`) that merely echo query symptom setup without answer resolution.
  - `LF_QUOTED_QUESTION_NEGATIVE`: Outbound/quoted questions ending in `?` (`> 2) ... ?`).
  - `LF_META_OPENER_NEGATIVE`: Boilerplate document TOC openers (`This page defines...`).
  - `LF_SYMBOLIC_UNANSWERABLE`: Passages containing only symbolic/illustrative disclaimers
    (`examples to illustrate`, `(illustrative)`, `> threshold`) when queried for exact production constants.

Exports the fine-tuned enterprise INT8 ONNX bundle to `models/slm-hsp-wsp-enterprise-onnx/`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic

ERAG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(ERAG_DIR, "..", ".."))
HSP_PKG_DIR = os.path.join(REPO_ROOT, "slm_sentence_pointer")

for p in (ERAG_DIR, REPO_ROOT, HSP_PKG_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from adjust_hsp_weights import _dequantize_onnx_to_state_dict
from run_hspnet_mxbai_100 import select_100_questions
from slm_sentence_pointer.dataset_builder import VERDICT_TO_ID
from slm_sentence_pointer.engine import SLMSentencePointer
from slm_sentence_pointer.model import (
    AutoregressivePointerDecoder,
    GlobalSentenceGraphModule,
    HSPConfig,
    WordOffsetSpanPointer,
)
from slm_sentence_pointer.onnx_exporter import (
    _Level2ONNXWrapper,
    _Level3ONNXWrapper,
    _Level4ONNXWrapper,
    _safe_torch_onnx_export,
)


LF_POSITIVE_SEC_RE = re.compile(
    r"\b(?:root[_\s-]?cause|resolution|decision|key\s+decisions|mitigation|rollback|remediation|"
    r"fix|action[_\s-]?items|acceptance[_\s-]?criteria|approvals?|reviewers?|required|guardrails?|"
    r"configuration|parameters?|thresholds?|final|conclusion|outcome)\b",
    re.IGNORECASE,
)

LF_NEGATIVE_SYMPTOM_RE = re.compile(
    r"\b(?:issue\s+summary|problem\s+statement|steps[_\s-]?to[_\s-]?reproduce|customer\s+reports|"
    r"symptom|background|motivation|non-goals|out\s+of\s+scope|acknowledgements)\b",
    re.IGNORECASE,
)

LF_META_STUB_RE = re.compile(
    r"^\s*(?:this\s+(?:page|document|rfc|adr|runbook|ticket|pr)\s+(?:defines|describes|outlines|covers|tracks))",
    re.IGNORECASE,
)

LF_SYMBOLIC_DISCLAIMER_RE = re.compile(
    r"\b(?:examples?\s+to\s+illustrate|\(illustrative\)|actual\s+values\s+are\s+set\s+per|"
    r">\s*threshold|<\s*threshold|tbd|placeholder)\b",
    re.IGNORECASE,
)


def wsp_label_span(section: str, text: str) -> int:
    """
    Programmatic Weak Supervision (`WSP`) Labeling Function aggregator:
      Returns `+1` (Answer Payload), `-1` (Symptom/Question/Meta Distractor), or `0` (Abstain/Neutral).
    """
    s = text.strip()
    if not s or len(s.split()) < 5:
        return -1
    if s.endswith("?") or s.startswith(">"):
        return -1
    if LF_META_STUB_RE.match(s):
        return -1
    has_tech_payload = bool(re.search(r"\d+(?:\.\d+)?(?:%|ms|s|m|h|gb|mb|x|k)?\b|`[^`]+`|\b[a-z]+_[a-z0-9_]+\b|--[a-z0-9-]+", s, re.I))
    if LF_POSITIVE_SEC_RE.search(section) and has_tech_payload:
        return +1
    if LF_NEGATIVE_SYMPTOM_RE.search(section) and not LF_POSITIVE_SEC_RE.search(s):
        return -1
    if has_tech_payload and re.search(r"\b(?:must|configured|set\s+to|defaults?\s+to|requires?|approved|resolved|fixed\s+by)\b", s, re.I):
        return +1
    return 0


def build_wsp_training_bag(
    corpus_docs: Sequence[Dict[str, str]],
    excluded_doc_ids: Set[str],
    ptr_l1: SLMSentencePointer,
    max_examples: int = 110,
) -> List[Dict[str, Any]]:
    rng = random.Random(2026)
    unlabeled_pool = [d for d in corpus_docs if d["doc_id"] not in excluded_doc_ids and len(d.get("text", "")) >= 1200]
    rng.shuffle(unlabeled_pool)

    examples: List[Dict[str, Any]] = []
    ptr_l1.pointer_cfg["max_inference_windows"] = 2

    for doc in unlabeled_pool:
        if len(examples) >= max_examples:
            break
        title = re.sub(r"\s+", " ", doc.get("title", "")).strip()
        if len(title.split()) < 4:
            continue

        cur_sec = title[:80]
        pos_spans: List[Dict[str, Any]] = []
        neg_spans: List[Dict[str, Any]] = []
        has_symbolic = False

        for raw_ln in doc.get("text", "").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith("#"):
                cur_sec = ln.lstrip("# ").strip(" :*.")[:80]
                continue
            if len(ln.split()) <= 6 and ln.endswith(":"):
                cur_sec = ln[:-1].strip(" *")[:80]
                continue
            if LF_SYMBOLIC_DISCLAIMER_RE.search(ln):
                has_symbolic = True
            clean_ln = re.sub(r"^\s*[-*•]\s+", "", ln).replace("**", "").strip()
            if len(clean_ln.split()) > 55:
                clean_ln = " ".join(clean_ln.split()[:52]) + "."
            lbl = wsp_label_span(cur_sec, clean_ln)
            if lbl == +1 and len(pos_spans) < 5:
                pos_spans.append({"section": cur_sec, "text": clean_ln})
            elif lbl == -1 and len(neg_spans) < 9:
                neg_spans.append({"section": cur_sec, "text": clean_ln})

        if len(pos_spans) < 2 or len(neg_spans) < 3:
            continue

        # Form weakly-supervised enterprise query from title + target section headers
        sec_focus = pos_spans[0]["section"]
        synth_q = f"For {title}, what are the specific {sec_focus} details, configuration values, and required steps?"
        combined = pos_spans + neg_spans
        perm = list(range(len(combined)))
        rng.shuffle(perm)

        sents_in = []
        gold_local: List[int] = []
        for new_idx, old_idx in enumerate(perm):
            item = combined[old_idx]
            full_t = f"[{item['section']}] {item['text']}"
            sents_in.append({"id": new_idx, "text": full_t, "passage_idx": 0})
            if old_idx < len(pos_spans):
                gold_local.append(new_idx)

        packed = ptr_l1._pack_numpy_windows(question=synth_q, sentences=sents_in)
        pk_n = int(packed["packed_count"])
        gold_local = [g for g in gold_local if g < pk_n]
        if not gold_local or pk_n < 5:
            continue

        l1_feed = {
            "input_ids": packed["input_ids"],
            "attention_mask": packed["attention_mask"],
            "sent_window_idx": packed["sent_window_idx"],
            "sent_token_mask": packed["sent_token_mask"],
            "discourse_role_ids": packed["discourse_role_ids"],
            "intra_doc_pos_ids": packed["intra_doc_pos_ids"],
            "numeric_match_ids": packed["numeric_match_ids"],
        }
        l1_outs = ptr_l1.sess_l1.run(None, l1_feed)
        sent_vecs, query_vec, _ = l1_outs[0], l1_outs[1], l1_outs[2]
        host_tok = l1_outs[3]
        pooled_q = np.mean(query_vec, axis=0, keepdims=True) if query_vec.shape[0] > 1 else query_vec

        # Extract Level-4 WSP target token span (skipping leading `[section]` prefix tokens!)
        l4_slices = []
        l4_targets = []
        for g_i in gold_local:
            w_st, w_en = packed["sent_spans"][g_i]
            offs = packed["sent_tok_char_offsets"][g_i]
            win_i = g_i if host_tok.shape[0] == pk_n else int(packed["sent_window_idx"][g_i])
            sl = host_tok[win_i, w_st:w_en, :]
            if sl.shape[0] < 4:
                continue
            full_s = sents_in[g_i]["text"]
            bracket_end = full_s.find("]") + 1 if full_s.startswith("[") and "]" in full_s else 0
            rel_start = 0
            for ti, (cs, ce) in enumerate(offs[: sl.shape[0]]):
                if ce > bracket_end and cs >= bracket_end:
                    rel_start = ti
                    break
            rel_end = sl.shape[0] - 1
            l4_slices.append(sl)
            l4_targets.append((rel_start, rel_end))

        examples.append({
            "verdict_id": VERDICT_TO_ID["DIRECT"],
            "sent_vecs": torch.tensor(sent_vecs[:pk_n], dtype=torch.float32),
            "query_vec": torch.tensor(pooled_q, dtype=torch.float32),
            "gold_ids": sorted(gold_local),
            "l4_slices": l4_slices,
            "l4_targets": l4_targets,
        })

        # Add weakly-supervised hard-negative UNANSWERABLE pair (query paired with unrelated doc's symptom/symbolic spans)
        if has_symbolic or len(examples) % 4 == 0:
            neg_only = [i for i in range(pk_n) if i not in gold_local]
            if len(neg_only) >= 3:
                examples.append({
                    "verdict_id": VERDICT_TO_ID["UNANSWERABLE"],
                    "sent_vecs": torch.tensor(sent_vecs[neg_only], dtype=torch.float32),
                    "query_vec": torch.tensor(pooled_q, dtype=torch.float32),
                    "gold_ids": [],
                    "l4_slices": [],
                    "l4_targets": [],
                })

    return examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-model-dir", default=os.path.join(REPO_ROOT, "models", "slm-hsp-nano-onnx"))
    ap.add_argument("--out-model-dir", default=os.path.join(REPO_ROOT, "models", "slm-hsp-wsp-enterprise-onnx"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max-examples", type=int, default=96)
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.out_model_dir, exist_ok=True)

    # Copy Level-1 encoder & tokenizer assets verbatim
    for fn in ("level1_window_encoder_int8.onnx", "pointer_config.json", "tokenizer.json", "tokenizer_config.json"):
        src_f = os.path.join(args.src_model_dir, fn)
        dst_f = os.path.join(args.out_model_dir, fn)
        if os.path.isfile(src_f) and not os.path.isfile(dst_f):
            shutil.copyfile(src_f, dst_f)

    # Build strict exclusion set: exclude ALL docs appearing in top-8 of stratified100 or first100!
    excluded_ids: Set[str] = set()
    s1_file = os.path.join(ERAG_DIR, "output", "mxbai_hybrid_stage1_stratified100.json")
    if os.path.isfile(s1_file):
        for r in json.load(open(s1_file)):
            for d in r.get("retrieved_docs", [])[:8]:
                excluded_ids.add(d["doc_id"])
    c500_file = os.path.join(ERAG_DIR, "output", "retrieved_cache_clean_500.json")
    q_path = os.path.join(ERAG_DIR, "data", "questions.jsonl")
    eval_qids = {q["question_id"] for q in select_100_questions(q_path, "stratified100")} | {
        q["question_id"] for q in select_100_questions(q_path, "first100")
    }
    if os.path.isfile(c500_file):
        for r in json.load(open(c500_file)):
            if r["question_id"] in eval_qids:
                for d in r.get("retrieved_docs", [])[:8]:
                    excluded_ids.add(d["doc_id"])

    corpus_docs = json.load(open(os.path.join(ERAG_DIR, "output", "mxbai_large_index", "blind_corpus_docs.json")))
    print(f"[*] WSP Held-Out Pool: {len(corpus_docs) - len(excluded_ids)} unlabeled docs (excluded {len(excluded_ids)} eval-pool docs)", flush=True)

    ptr = SLMSentencePointer(model_path=args.src_model_dir, n_threads=8)
    bag = build_wsp_training_bag(corpus_docs, excluded_ids, ptr, max_examples=args.max_examples)
    print(f"[*] Generated {len(bag)} WSP-labeled training graphs in {time.perf_counter()-t0:.1f}s", flush=True)

    cfg = HSPConfig.load(os.path.join(args.src_model_dir, "pointer_config.json"))
    level2 = GlobalSentenceGraphModule(cfg)
    level3 = AutoregressivePointerDecoder(cfg)
    level4 = WordOffsetSpanPointer(cfg)

    level2.load_state_dict(_dequantize_onnx_to_state_dict(os.path.join(args.src_model_dir, "level2_global_graph_int8.onnx"), "level2."), strict=True)
    level3.load_state_dict(_dequantize_onnx_to_state_dict(os.path.join(args.src_model_dir, "level3_pointer_decoder_int8.onnx"), "level3."), strict=True)
    level4.load_state_dict(_dequantize_onnx_to_state_dict(os.path.join(args.src_model_dir, "level4_word_offset_span_int8.onnx"), "level4."), strict=True)

    opt = torch.optim.AdamW(
        list(level2.parameters()) + list(level3.parameters()) + list(level4.parameters()),
        lr=2.5e-4,
        weight_decay=1e-4,
    )

    level2.train(); level3.train(); level4.train()
    for ep in range(1, args.epochs + 1):
        tot_loss = 0.0
        random.shuffle(bag)
        for ex in bag:
            opt.zero_grad()
            m_cnt = ex["sent_vecs"].size(0)
            cand_v = ex["sent_vecs"].unsqueeze(0)  # [1, M, D]
            q_v = ex["query_vec"]                  # [1, D]
            same_d = torch.ones((1, m_cnt, m_cnt), dtype=torch.float32)

            mem_bank, dec_init, verd_logits, _ = level2(cand_v, q_v, same_d)
            loss_v = F.cross_entropy(verd_logits, torch.tensor([ex["verdict_id"]], dtype=torch.long))

            # Teacher-forced Level-3 pointer sequence: gold_1 -> gold_2 -> ... -> [STOP=0]
            target_seq = [g + 1 for g in ex["gold_ids"]] + [0]
            step_inputs = [dec_init]
            for g_mem in target_seq[:-1]:
                step_inputs.append(mem_bank[:, g_mem : g_mem + 1, :])
            dec_cat = torch.cat(step_inputs, dim=1)
            ptr_logits = level3.forward_sequence(dec_cat, mem_bank)  # [1, T, M+1]
            loss_p = F.cross_entropy(ptr_logits.squeeze(0), torch.tensor(target_seq, dtype=torch.long))

            loss_wsp = torch.tensor(0.0)
            if ex["l4_slices"]:
                max_sl = max(s.shape[0] for s in ex["l4_slices"])
                b_sz = len(ex["l4_slices"])
                loc_t = torch.zeros((b_sz, max_sl, cand_v.size(-1)), dtype=torch.float32)
                loc_m = torch.zeros((b_sz, max_sl), dtype=torch.float32)
                st_t, en_t = [], []
                for bi, (sl_np, (rs, re_)) in enumerate(zip(ex["l4_slices"], ex["l4_targets"])):
                    loc_t[bi, : sl_np.shape[0], :] = torch.tensor(sl_np, dtype=torch.float32)
                    loc_m[bi, : sl_np.shape[0]] = 1.0
                    st_t.append(rs); en_t.append(re_)
                l4_out = level4(loc_t, q_v, loc_m)
                st_lg, en_lg = l4_out[0], l4_out[1]
                loss_wsp = 0.5 * (
                    F.cross_entropy(st_lg, torch.tensor(st_t, dtype=torch.long))
                    + F.cross_entropy(en_lg, torch.tensor(en_t, dtype=torch.long))
                )

            loss = 0.35 * loss_v + 1.0 * loss_p + 0.65 * loss_wsp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(level2.parameters()) + list(level3.parameters()) + list(level4.parameters()), 1.0)
            opt.step()
            tot_loss += float(loss.item())

        if ep in (1, args.epochs // 2, args.epochs):
            print(f"  [WSP Fine-Tune] Epoch {ep}/{args.epochs} avg_loss={tot_loss/max(1,len(bag)):.4f}", flush=True)

    level2.eval(); level3.eval(); level4.eval()

    prev_fp = torch.backends.mha.get_fastpath_enabled() if hasattr(torch.backends, "mha") else None
    if prev_fp is not None:
        torch.backends.mha.set_fastpath_enabled(False)

    # Export updated Levels 2, 3, 4 to FP32 ONNX -> INT8 Dynamic Quantized ONNX
    d = int(bag[0]["query_vec"].size(-1)) if bag else 1024
    try:
        for stem, wrapper, dummy, in_names, out_names, dyn_axes in [
            (
                "level2_global_graph",
                _Level2ONNXWrapper(level2).eval(),
                (torch.randn(1, 12, d), torch.randn(1, d), torch.ones(1, 12, 12)),
                ["cand_vecs", "query_vec", "same_doc_matrix"],
                ["memory_bank", "dec_init", "verdict_logits"],
                {"cand_vecs": {1: "M"}, "same_doc_matrix": {1: "M", 2: "M"}, "memory_bank": {1: "M_plus_1"}},
            ),
            (
                "level3_pointer_decoder",
                _Level3ONNXWrapper(level3).eval(),
                (torch.randn(1, 4, d), torch.randn(1, 13, d)),
                ["dec_inputs", "memory_bank"],
                ["pointer_logits"],
                {"dec_inputs": {1: "T"}, "memory_bank": {1: "M_plus_1"}, "pointer_logits": {1: "T", 2: "M_plus_1"}},
            ),
            (
                "level4_word_offset_span",
                _Level4ONNXWrapper(level4).eval(),
                (torch.randn(3, 24, d), torch.randn(1, d), torch.ones(3, 24)),
                ["sent_token_states", "query_vec", "sent_token_mask"],
                ["token_start_logits", "token_end_logits", "joiner_logits"],
                {"sent_token_states": {0: "P", 1: "L"}, "sent_token_mask": {0: "P", 1: "L"}, "token_start_logits": {0: "P", 1: "L"}, "token_end_logits": {0: "P", 1: "L"}, "joiner_logits": {0: "P"}},
            ),
        ]:
            fp32_p = os.path.join(args.out_model_dir, f"{stem}_fp32.onnx")
            int8_p = os.path.join(args.out_model_dir, f"{stem}_int8.onnx")
            _safe_torch_onnx_export(wrapper, dummy, fp32_p, input_names=in_names, output_names=out_names, dynamic_axes=dyn_axes)
            quantize_dynamic(model_input=fp32_p, model_output=int8_p, weight_type=QuantType.QUInt8)
            if os.path.exists(fp32_p):
                os.remove(fp32_p)
    finally:
        if prev_fp is not None:
            torch.backends.mha.set_fastpath_enabled(prev_fp)

    print(f"[*] Exported WSP-trained Enterprise HSPNet INT8 ONNX bundle -> {args.out_model_dir} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
