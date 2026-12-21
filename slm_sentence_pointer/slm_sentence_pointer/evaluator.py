"""
5-Metric Structural Evaluation Suite for Sentence-Pointer & Ordering Models.

Measures production-critical metrics that standard ROUGE/BLEU miss:
1. EM-Order: Exact ordered sequence match (`pred_ids == gold_ids`).
2. Set-F1: Unordered sentence selection precision/recall/F1.
3. Order-Kendall-Tau: Pairwise ordering correlation on multi-sentence answers.
4. Exception-Safety-Recall: % of mandatory 'However / Except / Unless' qualifiers included.
5. Coherence-Pass-Rate: % of assembled outputs free of orphan bullets, duplicate sentences, or missing headers.
6. Abstention-F1 & Verdict-Accuracy: Accuracy on `[]` unanswerables and 6-class verdicts.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple


def kendall_tau_order_score(gold_ids: Sequence[int], pred_ids: Sequence[int]) -> float:
    """
    Normalized pairwise ordering agreement in [0.0, 1.0] over the intersection of predicted
    and gold sentence IDs (returns 1.0 when >=2 items are in identical relative order).
    """
    gold_pos = {sid: idx for idx, sid in enumerate(gold_ids)}
    common = [sid for sid in pred_ids if sid in gold_pos]
    n = len(common)
    if n < 2:
        return 1.0 if (len(gold_ids) <= 1 and set(gold_ids) == set(pred_ids)) else 0.0

    concordant = 0
    total_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_pairs += 1
            if gold_pos[common[i]] < gold_pos[common[j]]:
                concordant += 1
    return concordant / max(1, total_pairs)


def check_assembled_coherence(pred_ids: Sequence[int], sentences: Sequence[Dict]) -> bool:
    """
    Verifies that replacing `pred_ids` with sentences produces a clean, self-contained answer:
    - No duplicate/repeated sentence IDs or identical normalized sentence text
    - No orphan bullet item picked without its parent list header
    - No out-of-range sentence IDs
    """
    if not pred_ids:
        return True

    by_id = {int(s["id"]): s for s in sentences}
    seen_ids: set[int] = set()
    seen_norm_texts: set[str] = set()

    for pos, sid in enumerate(pred_ids):
        isid = int(sid)
        if isid not in by_id or isid in seen_ids:
            return False
        seen_ids.add(isid)

        s_meta = by_id[isid]
        norm_txt = re.sub(r"\W+", "", re.sub(r"^\[[^\]]+\]\s*", "", str(s_meta.get("text", ""))).lower())
        if norm_txt in seen_norm_texts:
            return False
        seen_norm_texts.add(norm_txt)

        # Check orphan bullet without parent header preceding it
        parent_hdr = s_meta.get("parent_header_id")
        if s_meta.get("is_bullet_item") and parent_hdr is not None:
            if int(parent_hdr) not in pred_ids[:pos]:
                return False

    return True


def evaluate_pointer_predictions(
    examples: Sequence[object],
    predictions: Sequence[Dict[str, object]],
) -> Dict[str, float]:
    """
    Computes the full 5-metric + abstention/verdict benchmark report over `(PointerExample, pred_dict)` pairs.
    """
    n_total = max(1, len(examples))
    em_order_hits = 0
    verdict_hits = 0
    set_f1_sum = 0.0
    multi_tau_scores: List[float] = []

    exc_required_total = 0
    exc_included_hits = 0
    coherence_hits = 0

    noans_tp = 0
    noans_fp = 0
    noans_fn = 0

    for ex, pred in zip(examples, predictions):
        gold_ids = [int(x) for x in ex.sentence_ids]
        pred_ids = [int(x) for x in pred.get("sentence_ids", [])]
        gold_verdict = str(ex.verdict)
        pred_verdict = str(pred.get("verdict", "DIRECT"))

        if pred_ids == gold_ids:
            em_order_hits += 1
        if pred_verdict == gold_verdict:
            verdict_hits += 1

        # Unordered Set-F1
        g_set, p_set = set(gold_ids), set(pred_ids)
        if not g_set and not p_set:
            set_f1_sum += 1.0
        elif g_set and p_set:
            inter = len(g_set & p_set)
            prec = inter / len(p_set)
            rec = inter / len(g_set)
            set_f1_sum += (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        # Multi-sentence ordering Kendall's Tau
        if len(gold_ids) >= 2:
            multi_tau_scores.append(kendall_tau_order_score(gold_ids, pred_ids))

        # Mandatory Exception-Clause Safety Recall
        by_id = {int(s["id"]): s for s in ex.sentences}
        for gid in gold_ids:
            if by_id.get(gid, {}).get("is_exception_clause"):
                exc_required_total += 1
                if gid in p_set:
                    exc_included_hits += 1

        # Structural Coherence Pass
        if check_assembled_coherence(pred_ids, ex.sentences):
            coherence_hits += 1

        # Abstention F1 (empty prediction on UNANSWERABLE)
        gold_noans = len(gold_ids) == 0
        pred_noans = len(pred_ids) == 0
        if gold_noans and pred_noans:
            noans_tp += 1
        elif (not gold_noans) and pred_noans:
            noans_fp += 1
        elif gold_noans and (not pred_noans):
            noans_fn += 1

    noans_prec = noans_tp / max(1, noans_tp + noans_fp)
    noans_rec = noans_tp / max(1, noans_tp + noans_fn)
    abstention_f1 = (
        (2 * noans_prec * noans_rec / (noans_prec + noans_rec))
        if (noans_prec + noans_rec) > 0
        else (1.0 if (noans_tp + noans_fp + noans_fn == 0) else 0.0)
    )

    return {
        "EM_Order": round(100.0 * em_order_hits / n_total, 2),
        "Set_F1": round(100.0 * set_f1_sum / n_total, 2),
        "Order_Kendall_Tau": round(
            100.0 * (sum(multi_tau_scores) / len(multi_tau_scores)) if multi_tau_scores else 100.0, 2
        ),
        "Exception_Safety_Recall": round(
            100.0 * (exc_included_hits / exc_required_total) if exc_required_total else 100.0, 2
        ),
        "Coherence_Pass_Rate": round(100.0 * coherence_hits / n_total, 2),
        "Abstention_F1": round(100.0 * abstention_f1, 2),
        "Verdict_Accuracy": round(100.0 * verdict_hits / n_total, 2),
    }
