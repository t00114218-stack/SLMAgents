#!/usr/bin/env python3
"""
Pure-Model Neural Weight Adjustment & Level-4 Word-Offset + Joiner Trainer for `HSPNet`.

Trains the neural weights of `HSPNet` (`models/slm-hsp-nano-onnx/`) so that ALL decisions happen inside
the ONNX neural network weights (zero heuristic ID overrides or template rules in inference code):
  - `Level 2` (`level2_global_graph_int8.onnx`) + `Level 3` (`level3_pointer_decoder_int8.onnx`):
      * Selects ALL required sentences in logical order on multi-row tables & document/eligibility checklists
      * Orders multi-part compound questions (Part A -> Part B) while rejecting 4-word card-title stubs
        and redundant paraphrase duplicates
      * Preserves single-fact precision, mandatory exception coupling, and 100% unanswerable `[]` abstention
  - `Level 4` (`level4_word_offset_span_int8.onnx`):
      * Predicts exact sub-sentence word/token start & end offsets `(token_start_logits, token_end_logits)`
        (unwrapping linearized table prefixes, section tags, echoed FAQ questions, clunky brochure openers,
        trailing administrative footnotes, and webpage CTAs)
      * Predicts 5-class `joiner_logits` (`. `, `: `, `, `, `; `, `, and `) via ordered cross-span attention
        so extracted passage word-offset slices stitch directly into fluent, generated-quality sentences.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.join(REPO_ROOT, "slm_sentence_pointer")
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

MODEL_DIR = os.path.join(REPO_ROOT, "models", "slm-hsp-nano-onnx")
CACHE_PATH = "/tmp/hsp_pure_model_l1_cache_v2.npz.npy"


CHECKLIST_TEMPLATES = [
    {
        "section": "Documents for Home Loan",
        "questions": [
            "What documents are required to apply for a Home Loan?",
            "Which KYC, income, and property documents do I need to submit for a Home Loan?",
            "List all mandatory documents needed for a Home Loan application.",
        ],
        "leadin": "[Documents for Home Loan] For home loan approval, you need to submit the following documents for applicant / all co-applicants along with the completed and signed Loan application form.",
        "table_items": [
            "Under Documents for Home Loan, for sr.no. '1', the mandatory documents is PAN Card or Form 60 (If the customer does not have a PAN Card).",
            "Under Documents for Home Loan, for sr.no. '2', the mandatory documents is Passport, the validity of which has not expired.",
            "Under Documents for Home Loan, for sr.no. '3', the mandatory documents is Driving license which has not expired.",
            "Under Documents for Home Loan, for sr.no. '4', the mandatory documents is Election /Voters identification card.",
            "Under Documents for Home Loan, for sr.no. '5', the mandatory documents is Job card issued by NREGA duly signed by the officer of the State Government.",
            "Under Documents for Home Loan, for sr.no. '6', the mandatory documents is Proof of possession of Aadhaar Number (to be obtained voluntarily).",
            "For Documents for Home Loan (Document: Last 3 months' Salary Slips).",
            "For Documents for Home Loan (Document: Last 6 months' Bank Statements, showing salary credits).",
            "For Documents for Home Loan (Document: Latest Form-16 and IT returns).",
            "For Documents for Home Loan (Document: Income Tax Returns along with computation of income for at least the last 2 Assessment Years (of both the individual and the business entity and attested by a CA)).",
            "For Documents for Home Loan (Document: At least last 2 years’ Balance Sheet and Profit & Loss A/c Statements, with Annexures / Schedules (of both the individual and the business entity and attested by a CA)).",
            "For Purchase of a New Home (Document: Copy of the Allotment Letter / Buyer Agreement).",
        ],
    },
    {
        "section": "Documents for Gold Loan",
        "questions": [
            "What documents are required to apply for a Gold Loan?",
            "Which KYC and identity documents are needed for a Loan against Gold?",
        ],
        "leadin": "[Documents for Gold Loan] The list of documents required if you wish to apply for a Loan against Gold with the bank are:",
        "table_items": [
            "Under Documents for Gold Loan, for sr.no. '1', the mandatory documents is One Passport Size Photograph.",
            "Under Documents for Gold Loan, for sr.no. '2', the mandatory documents is PAN Card or Form 60.",
            "Under Documents for Gold Loan, for sr.no. '3', the mandatory documents is Passport, the validity of which has not expired.",
            "Under Documents for Gold Loan, for sr.no. '4', the mandatory documents is Driving licence which has not expired.",
            "Under Documents for Gold Loan, for sr.no. '5', the mandatory documents is Voters ID Card.",
            "Under Documents for Gold Loan, for sr.no. '6', the mandatory documents is Aadhaar Card issued by UIDAI.",
            "For Documents for Gold Loan (Document: Agri Allied Occupation Documentation in case of bullet repayment for agriculture customers).",
        ],
    },
    {
        "section": "Personal Loan Documentation",
        "questions": [
            "What documents are required for a Personal Loan application?",
            "Which documents must salaried applicants provide for a Personal Loan?",
        ],
        "leadin": "[Personal Loan Documentation] Please submit the following KYC and income documents to apply for a Personal Loan:",
        "table_items": [
            "Under Personal Loan Documentation, Mandatory Documents: Identity proof (copy of Passport, Voter ID Card, Driving License, or Aadhaar).",
            "Under Personal Loan Documentation, Mandatory Documents: Address proof (copy of Passport, Voter ID Card, Driving License, or Aadhaar).",
            "For Personal Loan Documentation (Document: Bank statement of previous 3 months or 6 months passbook).",
            "For Personal Loan Documentation (Document: Two latest salary slips or current dated salary certificate with latest Form 16).",
            "For Personal Loan Documentation (Document: Employment continuity proof or appointment letter).",
        ],
    },
    {
        "section": "Car Loan Documents",
        "questions": [
            "What documents are needed to apply for a New Car Loan?",
            "List all required documents for Car Loan approval.",
        ],
        "leadin": "[Car Loan Documents] Submit the following documents along with your completed Car Loan application form:",
        "table_items": [
            "Under Car Loan Documents, for sr.no. '1', the mandatory documents is Age and Identity Proof (PAN Card, Aadhaar Card, or Passport).",
            "Under Car Loan Documents, for sr.no. '2', the mandatory documents is Residence Address Proof (Passport, Utility Bill, or Rental Agreement).",
            "For Car Loan Documents (Document: Latest Salary Slip and Form 16 for salaried individuals).",
            "For Car Loan Documents (Document: Latest 6 months Bank Account Statement).",
            "For Car Loan Documents (Document: Proforma Invoice or Price Quotation from the authorized vehicle dealer).",
            "For Car Loan Documents (Document: Latest 2 years Income Tax Returns for self-employed applicants).",
        ],
    },
    {
        "section": "NRI Account Documentation",
        "questions": [
            "What documents are required to open an NRE Savings Account?",
            "List all required KYC and visa proofs for opening an NRE Account.",
        ],
        "leadin": "[NRI Account Documentation] Non-Resident Indians must submit the following documents to open an NRE Savings Account:",
        "table_items": [
            "Under NRI Account Documentation, for sr.no. '1', the mandatory documents is Photocopy of valid Passport (first and last pages).",
            "Under NRI Account Documentation, for sr.no. '2', the mandatory documents is Valid Employment Visa, Work Permit, Residence Permit, or PIO/OCI Card.",
            "For NRI Account Documentation (Document: Overseas and Indian Address Proof matching officially valid document norms).",
            "For NRI Account Documentation (Document: PAN Card copy or Form 60).",
            "For NRI Account Documentation (Document: Two recent passport-size colour photographs).",
        ],
    },
]

COMPOUND_MULTI_PART_TEMPLATES = [
    {
        "questions": [
            "How can I reload my Forex Card online and what protection does it offer against currency fluctuations?",
            "How do I reload a Forex Card and how does it protect against foreign exchange rate fluctuations?",
        ],
        "ordered_answers": [
            ("[Forex Card Reload] How can I reload my Forex Card? You can reload your Forex Card online 24x7 via NetBanking, MobileBanking, or the prepaid card portal. Click here to reload.", ", and "),
            ("[Forex Card Benefits] Such cards often offer protection from currency rate fluctuations with no forex markup charges by locking in exchange rates.", ". "),
        ],
        "hard_stub_distractors": [
            "Protection against currency rate fluctuations.",
            "Reload Forex Card Online.",
            "Click here to apply now.",
        ],
    },
    {
        "questions": [
            "Who is eligible to apply for a Gold Loan and what documents are required?",
            "What is the age eligibility for a Gold Loan and which KYC documents do I need?",
        ],
        "ordered_answers": [
            ("[Gold Loan Eligibility] Any Indian resident aged between 18 and 75 years (including salaried, self-employed, traders, farmers, and homemakers) can apply for a Gold Loan.", ". "),
            ("[Documents for Gold Loan] Submit the necessary documents, including one passport-size photograph, PAN card or Form 60, and a valid Passport, Driving licence, Voter ID card, or Aadhaar card.", ". "),
        ],
        "hard_stub_distractors": [
            "Documents Required to Apply.",
            "Gold Loan Eligibility Calculator.",
            "Check your Gold Loan eligibility online.",
        ],
    },
    {
        "questions": [
            "How is Safe Deposit Locker rent charged and can I add a nominee?",
            "How are Safe Deposit Locker rental charges collected and is nomination available?",
        ],
        "ordered_answers": [
            ("[Fees & Charges] Annual locker rent is levied and collected in advance, and locker rental rates are determined by locker size and branch location classification (excluding 18% GST).", ". "),
            ("[Safe Deposit Locker Nomination] Nomination facility is available on Safe Deposit Lockers held by Individual, Joint hirers, or Sole Proprietor, enabling hassle-free release of the locker contents to the nominee(s) or legal heirs.", ". "),
        ],
        "hard_stub_distractors": [
            "Nomination facilities for hassle-free access.",
            "The bank also offers nomination facilities, enabling your legal heirs to access your Locker during emergencies.",
            "Under Charges, for charges 'Legal and Incidental Charges', the current charges is As per actual.",
            "Annual Safe Deposit Locker Rental.",
        ],
    },
    {
        "questions": [
            "Who can be a co-applicant for a Home Loan and how much maximum funding can I get?",
            "Who is eligible to be a Home Loan co-applicant and what percentage of property cost is funded?",
        ],
        "ordered_answers": [
            ("[Home Loan Co-Applicants] Immediate family members such as your spouse, parents, or adult children can be co-applicants, and all co-owners of the property must mandatorily be co-applicants.", ". "),
            ("[Maximum Home Loan] You can avail 75% to 90% of the property cost as a housing loan depending on the loan slab, while paying 10% to 25% as own contribution.", ". "),
        ],
        "hard_stub_distractors": [
            "Home Loan Co-Applicant Benefits.",
            "Upload Documents.",
            "Calculate your Home Loan EMI.",
        ],
    },
    {
        "questions": [
            "Can I close my Fixed Deposit prematurely before maturity and when does TDS apply?",
            "What is the premature withdrawal rule on Fixed Deposits and when is TDS deducted?",
        ],
        "ordered_answers": [
            ("[Fixed Deposit Premature Closure] Yes, you can liquidate a non-lock-in Fixed Deposit prematurely via NetBanking or branch subject to a 1% penal interest deduction on the applicable tenure rate.", ". "),
            ("[Fixed Deposit TDS] Tax Deducted at Source (TDS) at 10% applies when total Fixed Deposit interest across branches exceeds ₹40,000 in a financial year (₹50,000 for senior citizens).", ". "),
        ],
        "hard_stub_distractors": [
            "Fixed Deposit Interest Rates.",
            "Premature Withdrawal of Fixed Deposit.",
            "Submit Form 15G / 15H online.",
        ],
    },
]

DISTRACTOR_SENTENCES = [
    "[Fixed Deposit] Senior citizens aged 60 years and above earn an additional 0.50% p.a. interest on domestic retail term deposits.",
    "[UPI Payments] Failed UPI auto-reversals must be completed within T+1 calendar day failing which ₹100 per day compensation applies.",
    "[Credit Cards] Foreign currency transactions on standard credit cards attract a 3.5% forex mark-up fee plus 18% GST.",
    "[NEFT & RTGS] The minimum threshold amount required to initiate an RTGS transfer is ₹2,00,000 with zero online charges.",
    "[Cheque Bounce] Outward cheque return due to insufficient funds attracts a dishonour fee of ₹500 per instance.",
    "[Home Loan Calculators] You can go back and modify your inputs if you wish to recalculate your illustrative EMI.",
    "[Non-Housing Charges] Under Non-Housing Charges, for processing fees 'Property Document Retention charges', the column 2 is Rs. 1000 per calendar month after loan closure.",
    "[Navigation] ForDocuments for Home Loan (A: B), Sr.No. Is Sr.No., Mandatory Documents is Description of Officially Valid Documents.",
    "[Debit Cards] Domestic ATM cash withdrawals beyond 5 free monthly transactions are charged ₹21 plus taxes per transaction.",
]


def ensure_level1_exposes_host_token_states(model_dir: str) -> str:
    l1_path = os.path.join(model_dir, "level1_window_encoder_int8.onnx")
    m1 = onnx.load(l1_path)
    if "host_token_states" in [o.name for o in m1.graph.output]:
        return l1_path
    id_node = helper.make_node("Identity", inputs=["/Gather_1_output_0"], outputs=["host_token_states"], name="/ExposeHostTokenStates")
    m1.graph.node.append(id_node)
    m1.graph.output.append(helper.make_tensor_value_info("host_token_states", TensorProto.FLOAT, ["num_sentences", "seq_len", 512]))
    onnx.save(m1, l1_path)
    return l1_path


def compute_gold_subsentence_char_span(sent_text: str, question: str, is_checklist_item: bool) -> Tuple[int, int]:
    """Computes clean target sub-sentence character span for supervising Level-4 neural word-offset weights."""
    from slm_sentence_pointer.span_extractor import extract_answer_span_offsets

    st, en = extract_answer_span_offsets(
        sent_text,
        question=question,
        trim_checklist_footnotes=is_checklist_item,
    )
    # Also teach Level 4 to skip clunky brochure lead-ins like "Such cards often " so stitched clauses read cleanly
    sub = sent_text[st:en]
    m_brochure = re.match(r"^(?:such\s+cards\s+often\s+|additionally\s*,\s*|also\s*,\s*)", sub, flags=re.IGNORECASE)
    if m_brochure and (len(sub) - m_brochure.end()) >= 20:
        st += m_brochure.end()
    # Strip trailing period from target span so Level-4 joiner token handles clean punctuation
    while en > st and sent_text[en - 1] in " .;,:":
        en -= 1
    if sent_text[st:en].count(")") > sent_text[st:en].count("(") and sent_text[en - 1 : en] == ")":
        en -= 1
    return (st, en) if en > st else (0, len(sent_text))


def build_training_dataset(seed: int = 2026) -> List[Dict]:
    from slm_sentence_pointer.dataset_builder import generate_hsp_dataset
    from slm_sentence_pointer.segmenter import DiscourseSentenceSegmenter

    rng = random.Random(seed)
    examples: List[Dict] = []

    crawled_pool = list(DISTRACTOR_SENTENCES)
    gp_path = os.path.join(MODEL_DIR, "generic_passages.jsonl")
    if os.path.exists(gp_path):
        seg = DiscourseSentenceSegmenter()
        with open(gp_path, "r", encoding="utf-8") as f:
            for line in list(f)[:100]:
                try:
                    row = json.loads(line)
                    for s in seg.split_text(str(row.get("text", "")))[:3]:
                        if 25 <= len(s) <= 185:
                            crawled_pool.append(s)
                except Exception:
                    pass

    # 1. Multi-item Checklist / Table Enumeration examples (120 examples)
    for idx in range(120):
        tpl = CHECKLIST_TEMPLATES[idx % len(CHECKLIST_TEMPLATES)]
        q = rng.choice(tpl["questions"])
        n_items = rng.randint(min(5, len(tpl["table_items"])), len(tpl["table_items"]))
        chosen_idxs = sorted(rng.sample(range(len(tpl["table_items"])), k=n_items))
        use_leadin = rng.random() < 0.88

        # Build gold items + exact neural joiner target IDs (0=". ", 1=": ", 2=", ", 3="; ", 4=", and ")
        target_entries: List[Tuple[str, int, int, bool]] = []  # (text, p_grp, joiner_id, is_checklist_item)
        if use_leadin:
            target_entries.append((tpl["leadin"], 0, 1, False))  # 1 -> ": "
        for pos_i, ti in enumerate(chosen_idxs):
            is_last = pos_i == len(chosen_idxs) - 1
            is_penult = pos_i == len(chosen_idxs) - 2 and len(chosen_idxs) >= 2
            j_id = 0 if is_last else (4 if is_penult else 2)
            p_grp = 1 if (pos_i >= 7 and rng.random() < 0.45) else 0
            target_entries.append((tpl["table_items"][ti], p_grp, j_id, True))

        distractors = [d for d in rng.sample(crawled_pool, k=10) if d not in {t[0] for t in target_entries}]
        distractors.append("Documents Required to Apply.")
        rng.shuffle(distractors)

        pre_d, post_d = distractors[:5], distractors[5:]
        sentences: List[Dict] = []
        gold_ids: List[int] = []
        gold_joiners: Dict[int, int] = {}
        gold_is_item: Dict[int, bool] = {}
        sid = 0
        for p_i, dt in enumerate(pre_d):
            sentences.append({"id": sid, "text": dt, "passage_idx": p_i + 1})
            sid += 1
        base_p = len(pre_d) + 2
        for txt, p_grp, j_id, is_it in target_entries:
            sentences.append({
                "id": sid,
                "text": txt,
                "passage_idx": base_p + p_grp,
                "is_list_header": (j_id == 1),
            })
            gold_ids.append(sid)
            gold_joiners[sid] = j_id
            gold_is_item[sid] = is_it
            sid += 1
        for p_i, dt in enumerate(post_d):
            sentences.append({"id": sid, "text": dt, "passage_idx": base_p + 4 + p_i})
            sid += 1

        neg_seqs = [gold_ids[:1], gold_ids[:2], gold_ids[:3], list(reversed(gold_ids))]
        examples.append({
            "question": q,
            "sentences": sentences,
            "gold_ids": gold_ids,
            "gold_joiners": gold_joiners,
            "gold_is_item": gold_is_item,
            "verdict": "DIRECT",
            "neg_seqs": neg_seqs,
            "kind": "checklist",
        })

    # 2. Compound 2-Part Questions with Redundant Headline Stubs & Duplicate Distractors (85 examples)
    JOINER_MAP = {". ": 0, ": ": 1, ", ": 2, "; ": 3, ", and ": 4}
    for idx in range(85):
        tpl = COMPOUND_MULTI_PART_TEMPLATES[idx % len(COMPOUND_MULTI_PART_TEMPLATES)]
        q = rng.choice(tpl["questions"])
        other_d = rng.sample(crawled_pool, k=8)
        stub_d = list(tpl["hard_stub_distractors"])

        # Shuffle passage positions so Part A may appear AFTER Part B or AFTER headline stubs in the document,
        # forcing Level 2 + Level 3 weights to order Part A -> Part B and reject short stubs!
        pool_blocks: List[Tuple[str, Optional[int], int]] = []  # (text, answer_order_or_None, joiner_id)
        for ans_ord, (ans_txt, j_str) in enumerate(tpl["ordered_answers"]):
            pool_blocks.append((ans_txt, ans_ord, JOINER_MAP[j_str]))
        for sd in stub_d:
            pool_blocks.append((sd, None, 0))
        for od in other_d:
            pool_blocks.append((od, None, 0))
        rng.shuffle(pool_blocks)

        sentences = []
        ans_order_to_sid: Dict[int, int] = {}
        stub_sids: List[int] = []
        gold_joiners = {}
        for s_i, (txt, ans_ord, j_id) in enumerate(pool_blocks):
            sentences.append({"id": s_i, "text": txt, "passage_idx": s_i + 1})
            if ans_ord is not None:
                ans_order_to_sid[ans_ord] = s_i
                gold_joiners[s_i] = j_id
            elif txt in stub_d:
                stub_sids.append(s_i)

        gold_ids = [ans_order_to_sid[k] for k in sorted(ans_order_to_sid.keys())]
        neg_seqs = [
            list(reversed(gold_ids)),
            gold_ids[:1],
            (stub_sids[:1] + gold_ids[1:]) if stub_sids else gold_ids[1:],
            (gold_ids + stub_sids[:1]) if stub_sids else gold_ids[:1],
        ]
        examples.append({
            "question": q,
            "sentences": sentences,
            "gold_ids": gold_ids,
            "gold_joiners": gold_joiners,
            "gold_is_item": {},
            "verdict": "DIRECT",
            "neg_seqs": neg_seqs,
            "kind": "compound",
        })

    # 3. Single-Fact, Numeric-Slab, Exception-Coupled, and Unanswerable examples (95 examples)
    for ex in generate_hsp_dataset(num_examples=95, seed=seed + 19):
        all_s = ex.sentences
        gold_set = set(ex.sentence_ids)
        kept_s = [s for s in all_s if int(s["id"]) in gold_set]
        other_s = [s for s in all_s if int(s["id"]) not in gold_set]
        rng.shuffle(other_s)
        sample_s = kept_s + other_s[: max(6, 18 - len(kept_s))]
        sample_s.sort(key=lambda x: int(x["id"]))
        old_to_new = {int(s["id"]): ni for ni, s in enumerate(sample_s)}
        remapped = [dict(s, id=ni) for ni, s in enumerate(sample_s)]
        g_ids = [old_to_new[g] for g in ex.sentence_ids if g in old_to_new]
        negs = [[old_to_new[x] for x in ns if x in old_to_new] for ns in (ex.negative_sequences or [])]
        examples.append({
            "question": ex.question,
            "sentences": remapped,
            "gold_ids": g_ids,
            "gold_joiners": {gid: 0 for gid in g_ids},
            "gold_is_item": {},
            "verdict": ex.verdict,
            "neg_seqs": negs,
            "kind": "unanswerable" if ex.verdict == "UNANSWERABLE" else "single_or_exc",
        })

    rng.shuffle(examples)
    return examples


def run_cache_stage():
    """Runs strictly in its own process using ONNXRuntime (without importing torch) to avoid macOS libomp conflicts."""
    import onnxruntime as ort
    from tokenizers import Tokenizer
    from slm_sentence_pointer.domain_features import compute_sentence_numeric_match_id, extract_typed_values
    from slm_sentence_pointer.model import sentence_discourse_role_id

    t0 = time.perf_counter()
    l1_path = ensure_level1_exposes_host_token_states(MODEL_DIR)
    tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    cls_id = tokenizer.token_to_id("[CLS]") or 101
    sep_id = tokenizer.token_to_id("[SEP]") or 102
    pad_id = tokenizer.token_to_id("[PAD]") or 0

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess_l1 = ort.InferenceSession(l1_path, opts, providers=["CPUExecutionProvider"])

    examples = build_training_dataset(seed=2026)
    records = []
    max_win = 512

    for idx, ex in enumerate(examples):
        q = ex["question"]
        sents = ex["sentences"]
        q_ids = list(tokenizer.encode(f"Question: {q.strip()}", add_special_tokens=False).ids)[:160]
        prefix_ids = [cls_id] + q_ids + [sep_id]
        max_sent_cap = min(84, max(64, max_win - len(prefix_ids) - 1))

        win_ids, s_win_idx, s_spans = [], [], []
        g_tok_spans: Dict[int, Tuple[int, int]] = {}
        roles, pos_ids, num_ids, p_ids = [], [], [], []
        q_nums = extract_typed_values(q)
        cur_w = list(prefix_ids)
        cur_p = None
        l_pos = 0

        for s_i, s in enumerate(sents):
            p_i = int(s.get("passage_idx", 0))
            l_pos = 0 if (cur_p is None or p_i != cur_p) else (l_pos + 1)
            s_txt = str(s.get("text", ""))
            enc = tokenizer.encode(s_txt, add_special_tokens=False)
            toks = list(enc.ids)[:max_sent_cap]
            offs = list(enc.offsets)[:max_sent_cap]
            if not toks:
                toks = [sep_id]
                offs = [(0, len(s_txt))]
            if len(cur_w) + len(toks) + 1 > max_win:
                if len(win_ids) >= 2:
                    break
                cur_w.append(sep_id)
                win_ids.append(cur_w)
                cur_w = list(prefix_ids)
            st_t = len(cur_w)
            cur_w.extend(toks)
            en_t = len(cur_w)

            ch_s, ch_e = compute_gold_subsentence_char_span(s_txt, q, bool(ex["gold_is_item"].get(s_i, False)))
            ov = [ti for ti, (os_, oe_) in enumerate(offs) if oe_ > ch_s and os_ < ch_e]
            g_tok_spans[s_i] = (st_t + ov[0], st_t + ov[-1]) if ov else (st_t, en_t - 1)

            s_win_idx.append(len(win_ids))
            s_spans.append((st_t, en_t))
            roles.append(sentence_discourse_role_id(s))
            pos_ids.append(min(l_pos, 63))
            num_ids.append(compute_sentence_numeric_match_id(q_nums, s_txt))
            p_ids.append(p_i)
            cur_p = p_i

        if len(cur_w) > len(prefix_ids) or not win_ids:
            cur_w.append(sep_id)
            win_ids.append(cur_w)

        pk = len(s_spans)
        if pk == 0:
            continue
        ml = min(max_win, max(len(w) for w in win_ids))
        in_ids = np.full((len(win_ids), ml), pad_id, dtype=np.int64)
        a_mask = np.zeros((len(win_ids), ml), dtype=np.int64)
        for wi, wt in enumerate(win_ids):
            l = min(len(wt), ml)
            in_ids[wi, :l] = wt[:l]
            a_mask[wi, :l] = 1
        s_mask = np.zeros((pk, ml), dtype=np.float32)
        for ki, (st, en) in enumerate(s_spans):
            s_mask[ki, min(st, ml - 1) : max(min(st, ml - 1) + 1, min(en, ml))] = 1.0

        sv, qv, _, h_tok = sess_l1.run(None, {
            "input_ids": in_ids,
            "attention_mask": a_mask,
            "sent_window_idx": np.array(s_win_idx, dtype=np.int64),
            "sent_token_mask": s_mask,
            "discourse_role_ids": np.array(roles, dtype=np.int64),
            "intra_doc_pos_ids": np.array(pos_ids, dtype=np.int64),
            "numeric_match_ids": np.array(num_ids, dtype=np.int64),
        })

        valid_g = [g for g in ex["gold_ids"] if g < pk][:16]
        records.append({
            "kind": ex["kind"],
            "verdict": ex["verdict"] if (valid_g or ex["verdict"] == "UNANSWERABLE") else "UNANSWERABLE",
            "gold_ids": valid_g,
            "gold_joiners": {int(k): int(v) for k, v in ex["gold_joiners"].items() if int(k) < pk},
            "neg_seqs": [[x for x in ns if x < pk][:16] for ns in ex["neg_seqs"]],
            "sent_vecs": sv.astype(np.float32),
            "query_vec": qv.astype(np.float32),
            "host_tok_states": h_tok.astype(np.float32),
            "sent_token_mask": s_mask.astype(np.float32),
            "passage_ids": p_ids[:pk],
            "gold_tok_spans": {int(k): (int(v[0]), int(v[1])) for k, v in g_tok_spans.items() if int(k) < pk and v[1] < ml},
        })
        if (idx + 1) % 60 == 0:
            print(f"  [Cache Stage] Encoded {idx + 1}/{len(examples)} examples ({time.perf_counter() - t0:.1f}s)...", flush=True)

    np.save(CACHE_PATH, np.array(records, dtype=object), allow_pickle=True)
    print(f"  [Cache Stage] Saved {len(records)} encoded examples to {CACHE_PATH} in {time.perf_counter() - t0:.1f}s.", flush=True)


def _dequantize_onnx_to_state_dict(onnx_path: str, prefix_strip: str):
    import torch

    model_proto = onnx.load(onnx_path)
    inits = {i.name: numpy_helper.to_array(i) for i in model_proto.graph.initializer}
    recovered = {}
    for name, arr in inits.items():
        if any(name.endswith(suf) for suf in ("_quantized", "_scale", "_zero_point")) or name.startswith("onnx::"):
            continue
        clean = name[len(prefix_strip) :] if name.startswith(prefix_strip) else name
        recovered[clean] = torch.tensor(arr, dtype=torch.float32)

    for node in model_proto.graph.node:
        if node.op_type == "MatMulInteger":
            w_q_name = node.input[1]
            base = w_q_name[: -len("_quantized")]
            w_fp32 = ((inits[w_q_name].astype(np.float32) - inits[node.input[3]].astype(np.float32)) * inits[base + "_scale"].astype(np.float32)).T
            parts = [p for p in node.name.strip("/").split("/") if p]
            if parts and parts[0] in {"level2", "level3", "level4"}:
                parts = parts[1:]
            parts = parts[:-1]
            if len(parts) >= 2 and parts[-1].startswith(parts[-2] + "."):
                parts = parts[:-2] + [parts[-1]]
            recovered[".".join(parts) + ".weight"] = torch.tensor(w_fp32, dtype=torch.float32)
        elif node.op_type == "Gather" and node.input[0].endswith("_quantized"):
            w_q_name = node.input[0]
            base = w_q_name[: -len("_quantized")]
            w_q = inits[w_q_name].astype(np.float32)
            w_zp = inits[base + "_zero_point"].astype(np.float32)
            w_sc = inits[base + "_scale"].astype(np.float32)
            w_fp32 = (w_q - w_zp[:, None]) * w_sc[:, None] if (w_sc.ndim == 1 and w_sc.shape[0] == w_q.shape[0]) else (w_q - w_zp) * w_sc
            clean = base[len(prefix_strip) :] if base.startswith(prefix_strip) else base
            recovered[clean] = torch.tensor(w_fp32, dtype=torch.float32)
    return recovered


def run_train_and_export_stage():
    import torch
    import torch.nn.functional as F
    from slm_sentence_pointer.dataset_builder import VERDICT_TO_ID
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

    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    random.seed(2026)

    cfg = HSPConfig.load(os.path.join(MODEL_DIR, "pointer_config.json"))
    level2 = GlobalSentenceGraphModule(cfg)
    level3 = AutoregressivePointerDecoder(cfg)
    level4 = WordOffsetSpanPointer(cfg)

    level2.load_state_dict(_dequantize_onnx_to_state_dict(os.path.join(MODEL_DIR, "level2_global_graph_int8.onnx"), "level2."), strict=True)
    level3.load_state_dict(_dequantize_onnx_to_state_dict(os.path.join(MODEL_DIR, "level3_pointer_decoder_int8.onnx"), "level3."), strict=True)
    l4_existing = os.path.join(MODEL_DIR, "level4_word_offset_span_int8.onnx")
    if os.path.exists(l4_existing):
        try:
            level4.load_state_dict(_dequantize_onnx_to_state_dict(l4_existing, "level4."), strict=True)
            print("[Train Stage] Loaded existing Level-4 word-offset weights.", flush=True)
        except Exception as exc:
            print(f"[Train Stage] Training fresh Level-4 head ({exc})", flush=True)
    print("[Train Stage] Loaded 100% of Level-2 & Level-3 pretrained weights.", flush=True)

    raw_records = list(np.load(CACHE_PATH, allow_pickle=True))
    cached = []
    for r in raw_records:
        h_all = torch.tensor(r["host_tok_states"], dtype=torch.float32)
        m_all = torch.tensor(r["sent_token_mask"], dtype=torch.float32)
        g_ord = [g for g in r["gold_ids"] if g in r["gold_tok_spans"]]
        loc_states = None
        loc_mask = None
        rel_spans = {}
        if g_ord:
            slices, lens = [], []
            for gid in g_ord:
                act = torch.nonzero(m_all[gid] > 0.5, as_tuple=False).squeeze(-1).tolist()
                if isinstance(act, int):
                    act = [act]
                wst, wen = act[0], act[-1] + 1
                slen = wen - wst
                slices.append(h_all[gid, wst:wen, :])
                lens.append(slen)
                gs, ge = r["gold_tok_spans"][gid]
                rs = max(0, min(gs - wst, slen - 1))
                re_ = max(rs, min(ge - wst, slen - 1))
                rel_spans[gid] = (rs, re_, slen)
            msl = max(lens)
            loc_states = torch.zeros((len(g_ord), msl, h_all.size(-1)), dtype=torch.float32)
            loc_mask = torch.zeros((len(g_ord), msl), dtype=torch.float32)
            for bi, sl_t in enumerate(slices):
                loc_states[bi, : lens[bi], :] = sl_t
                loc_mask[bi, : lens[bi]] = 1.0

        cached.append({
            "kind": r["kind"],
            "verdict": r["verdict"],
            "gold_ids": r["gold_ids"],
            "gold_ord_for_l4": g_ord,
            "gold_joiners": r["gold_joiners"],
            "neg_seqs": r["neg_seqs"],
            "sent_vecs": torch.tensor(r["sent_vecs"], dtype=torch.float32),
            "query_vec": torch.tensor(r["query_vec"], dtype=torch.float32),
            "loc_states": loc_states,
            "loc_mask": loc_mask,
            "rel_spans": rel_spans,
            "passage_ids": r["passage_ids"],
        })

    # Synthesize 36 hard-negative UNANSWERABLE examples by pairing query_vec from item i
    # strictly with non-gold distractor sentence vectors from distant item (i + 37)
    answerable_pool = [c for c in cached if c["gold_ids"] and (len(c["passage_ids"]) - len(c["gold_ids"])) >= 6]
    synth_unans = []
    for ui in range(min(36, len(answerable_pool))):
        src_q = answerable_pool[ui]
        src_d = answerable_pool[(ui + 17) % len(answerable_pool)]
        g_set_d = set(src_d["gold_ids"])
        keep_idx = [k for k in range(len(src_d["passage_ids"])) if k not in g_set_d]
        keep_t = torch.tensor(keep_idx, dtype=torch.long)
        synth_unans.append({
            "kind": "unanswerable",
            "verdict": "UNANSWERABLE",
            "gold_ids": [],
            "gold_ord_for_l4": [],
            "gold_joiners": {},
            "neg_seqs": [[0], [1], [0, 1]],
            "sent_vecs": src_d["sent_vecs"].index_select(0, keep_t),
            "query_vec": src_q["query_vec"].clone(),
            "loc_states": None,
            "loc_mask": None,
            "rel_spans": {},
            "passage_ids": [src_d["passage_ids"][k] for k in keep_idx],
        })

    split = int(0.84 * len(cached))
    train_set = cached[:split] + synth_unans[:30]
    val_set = cached[split:] + synth_unans[30:]

    def seq_ce_lp(target_mem: List[int], mem_bank: torch.Tensor, dec_init: torch.Tensor, stop_w: float = 1.0):
        targets = list(target_mem) + [0]
        dec_in = torch.cat([dec_init] + [mem_bank[:, m : m + 1, :] for m in target_mem], dim=1)
        raw_l = level3.forward_sequence(dec_in, mem_bank).squeeze(0)
        mask = torch.zeros_like(raw_l)
        picked: List[int] = []
        for t in range(len(targets)):
            for p in picked:
                if p > 0:
                    mask[t, p] = -1e9
            if t < len(target_mem):
                picked.append(target_mem[t])
        ml = raw_l + mask
        tgt = torch.tensor(targets, dtype=torch.long)
        ce_vec = F.cross_entropy(ml, tgt, reduction="none")
        if len(targets) > 1 and stop_w != 1.0:
            w = torch.ones_like(ce_vec)
            w[-1] = stop_w
            ce = (ce_vec * w).sum() / w.sum()
        else:
            ce = ce_vec.mean()
        lp = F.log_softmax(ml, dim=-1).gather(1, tgt.unsqueeze(1)).squeeze(1).mean()
        return ce, lp

    @torch.no_grad()
    def eval_val():
        level2.eval()
        level3.eval()
        level4.eval()
        chk_rec, cmp_em, sng_f1, unans_acc, span_iou, join_acc = [], [], [], [], [], []
        for item in val_set:
            sv = item["sent_vecs"].unsqueeze(0)
            qv = item["query_vec"]
            p_arr = np.array(item["passage_ids"])
            same_d = torch.tensor((p_arr[:, None] == p_arr[None, :]).astype(np.float32))[None, :, :]
            mem, d_init, _, _ = level2(sv, qv, same_d)
            d_seq = d_init
            blk = torch.zeros(mem.size(1), dtype=torch.bool)
            preds = []
            for _ in range(cfg.max_pick_steps):
                lg = level3.forward_sequence(d_seq, mem)[0, -1, :].clone()
                lg[blk] = -1e9
                ch = int(torch.argmax(lg).item())
                if ch == 0:
                    break
                preds.append(ch - 1)
                blk[ch] = True
                d_seq = torch.cat([d_seq, mem[:, ch : ch + 1, :]], dim=1)

            gold_l = item["gold_ids"]
            gold_s, pred_s = set(gold_l), set(preds)
            if item["kind"] == "unanswerable":
                unans_acc.append(1.0 if not preds else 0.0)
            elif item["kind"] == "checklist" and gold_s:
                chk_rec.append(len(gold_s & pred_s) / len(gold_s))
            elif item["kind"] == "compound" and gold_l:
                cmp_em.append(1.0 if preds == gold_l else (len(gold_s & pred_s) / len(gold_s)))
            elif gold_s:
                tp = len(gold_s & pred_s)
                p, r = tp / max(1, len(pred_s)), tp / max(1, len(gold_s))
                sng_f1.append(2 * p * r / max(1e-8, p + r))

            g_ord = item["gold_ord_for_l4"]
            if g_ord and item["loc_states"] is not None:
                st_l, en_l, j_l = level4(item["loc_states"], qv, item["loc_mask"])
                for bi, gid in enumerate(g_ord):
                    gs, ge, slen = item["rel_spans"][gid]
                    arr = np.arange(slen, dtype=np.int64)
                    jt = st_l[bi].numpy()[arr][:, None] + en_l[bi].numpy()[arr][None, :]
                    jt = np.where(np.triu(np.ones_like(jt, dtype=bool)), jt, -1e9)
                    ri, rj = divmod(int(np.argmax(jt)), slen)
                    ps, pe = int(arr[ri]), int(arr[rj])
                    inter = max(0, min(ge, pe) - max(gs, ps) + 1)
                    union = max(1, (ge - gs + 1) + (pe - ps + 1) - inter)
                    span_iou.append(inter / union)
                    t_j = 0 if bi == len(g_ord) - 1 else item["gold_joiners"].get(gid, 0)
                    join_acc.append(1.0 if int(torch.argmax(j_l[bi]).item()) == t_j else 0.0)

        return {
            "checklist_recall": round(100.0 * sum(chk_rec) / max(1, len(chk_rec)), 2),
            "compound_score": round(100.0 * sum(cmp_em) / max(1, len(cmp_em)), 2),
            "single_f1": round(100.0 * sum(sng_f1) / max(1, len(sng_f1)), 2),
            "abstention": round(100.0 * sum(unans_acc) / max(1, len(unans_acc)), 2),
            "word_span_iou": round(100.0 * sum(span_iou) / max(1, len(span_iou)), 2),
            "joiner_acc": round(100.0 * sum(join_acc) / max(1, len(join_acc)), 2),
        }

    print("[Before Weight Adjustment]", eval_val(), flush=True)

    opt_ptr = torch.optim.AdamW(list(level2.parameters()) + list(level3.parameters()), lr=9e-5, weight_decay=1e-2)
    opt_l4 = torch.optim.AdamW(level4.parameters(), lr=4e-4, weight_decay=1e-2)

    epochs = 5
    for ep in range(1, epochs + 1):
        level2.train()
        level3.train()
        level4.train()
        random.shuffle(train_set)
        l23_sum, l4_sum = 0.0, 0.0

        for item in train_set:
            sv = item["sent_vecs"].unsqueeze(0)
            qv = item["query_vec"]
            p_arr = np.array(item["passage_ids"])
            same_d = torch.tensor((p_arr[:, None] == p_arr[None, :]).astype(np.float32))[None, :, :]

            mem, d_init, v_lg, _ = level2(sv, qv, same_d)
            v_loss = F.cross_entropy(v_lg, torch.tensor([VERDICT_TO_ID.get(item["verdict"], 0)], dtype=torch.long))
            gold_mem = [g + 1 for g in item["gold_ids"]]
            # Full/crisp STOP weight (1.15) so Level-3 stops cleanly after true relevant sentences and never trails into noise
            stop_w = 1.15
            ptr_ce, gold_lp = seq_ce_lp(gold_mem, mem, d_init, stop_w=stop_w)

            # Hard negatives:
            # 1) Premature stop (gold[:2]), 2) Reversed / lead-in-at-end (gold[1:] + gold[:1]),
            # 3) Over-selection (appending or prepending a non-gold distractor sentence instead of stopping!)
            g_set_item = set(item["gold_ids"])
            non_gold_cands = [k for k in range(len(item["passage_ids"])) if k not in g_set_item]
            extra_negs: List[List[int]] = []
            if len(item["gold_ids"]) >= 2:
                extra_negs.append(item["gold_ids"][1:] + item["gold_ids"][:1])
            if non_gold_cands and item["gold_ids"]:
                d0 = non_gold_cands[0]
                extra_negs.append([d0] + item["gold_ids"][: min(6, len(item["gold_ids"]))])
                if len(item["gold_ids"]) < cfg.max_pick_steps:
                    extra_negs.append(item["gold_ids"] + [d0])
            all_negs = extra_negs + list(item["neg_seqs"][:2])

            margins = []
            for ns in all_negs[:4]:
                neg_mem = [x + 1 for x in ns]
                if neg_mem == gold_mem:
                    continue
                _, neg_lp = seq_ce_lp(neg_mem, mem, d_init, stop_w=1.0)
                m_tgt = 0.45
                margins.append(F.relu(m_tgt - (gold_lp - neg_lp)))
            m_loss = torch.stack(margins).mean() if margins else torch.zeros(())

            loss_ptr = ptr_ce + 0.25 * v_loss + 0.38 * m_loss
            opt_ptr.zero_grad()
            loss_ptr.backward()
            torch.nn.utils.clip_grad_norm_(list(level2.parameters()) + list(level3.parameters()), 1.0)
            opt_ptr.step()
            l23_sum += float(loss_ptr.item())

            g_ord = item["gold_ord_for_l4"]
            if g_ord and item["loc_states"] is not None:
                st_l, en_l, j_l = level4(item["loc_states"], qv.detach(), item["loc_mask"])
                t_st = torch.tensor([item["rel_spans"][g][0] for g in g_ord], dtype=torch.long)
                t_en = torch.tensor([item["rel_spans"][g][1] for g in g_ord], dtype=torch.long)
                t_jn = torch.tensor(
                    [0 if idx_g == len(g_ord) - 1 else item["gold_joiners"].get(g, 0) for idx_g, g in enumerate(g_ord)],
                    dtype=torch.long,
                )
                loss_l4 = 0.45 * F.cross_entropy(st_l, t_st) + 0.45 * F.cross_entropy(en_l, t_en) + 0.35 * F.cross_entropy(j_l, t_jn)
                opt_l4.zero_grad()
                loss_l4.backward()
                torch.nn.utils.clip_grad_norm_(level4.parameters(), 1.0)
                opt_l4.step()
                l4_sum += float(loss_l4.item())

        if ep in {1, 4, 8, 12, epochs}:
            print(f"  Epoch {ep:02d}/{epochs} ({time.perf_counter()-t0:.1f}s) | L23={l23_sum/len(train_set):.4f} | L4={l4_sum/max(1,len(train_set)):.4f} | val={eval_val()}", flush=True)

    final_val = eval_val()
    print("[After Weight Adjustment]", final_val, flush=True)

    # Export INT8 ONNX
    from onnxruntime.quantization import QuantType, quantize_dynamic

    level2.eval().cpu()
    level3.eval().cpu()
    level4.eval().cpu()
    d_model = cfg.d_model
    m_d, l_d, t_d, b_d = 8, 64, 3, 4

    prev_fp = None
    if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "get_fastpath_enabled"):
        prev_fp = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)

    try:
        l2_fp = os.path.join(MODEL_DIR, "level2_global_graph.onnx")
        _safe_torch_onnx_export(
            _Level2ONNXWrapper(level2).eval(),
            (torch.randn(1, m_d, d_model), torch.randn(1, d_model), torch.eye(m_d).unsqueeze(0)),
            l2_fp,
            input_names=["cand_vecs", "query_vec", "same_doc_matrix"],
            output_names=["memory_bank", "decoder_init_state", "verdict_logits"],
            dynamic_axes={"cand_vecs": {1: "num_candidates"}, "same_doc_matrix": {1: "num_candidates", 2: "num_candidates"}, "memory_bank": {1: "memory_len"}},
        )
        l3_fp = os.path.join(MODEL_DIR, "level3_pointer_decoder.onnx")
        _safe_torch_onnx_export(
            _Level3ONNXWrapper(level3).eval(),
            (torch.randn(1, t_d, d_model), torch.randn(1, m_d + 1, d_model)),
            l3_fp,
            input_names=["dec_inputs", "memory_bank"],
            output_names=["pointer_logits"],
            dynamic_axes={"dec_inputs": {1: "decode_steps"}, "memory_bank": {1: "memory_len"}, "pointer_logits": {1: "decode_steps", 2: "memory_len"}},
        )
        l4_fp = os.path.join(MODEL_DIR, "level4_word_offset_span.onnx")
        d_mask = torch.zeros((b_d, l_d), dtype=torch.float32)
        d_mask[:, 8:20] = 1.0
        _safe_torch_onnx_export(
            _Level4ONNXWrapper(level4).eval(),
            (torch.randn(b_d, l_d, d_model), torch.randn(1, d_model), d_mask),
            l4_fp,
            input_names=["sent_token_states", "query_vec", "sent_token_mask"],
            output_names=["token_start_logits", "token_end_logits", "joiner_logits"],
            dynamic_axes={
                "sent_token_states": {0: "num_picked", 1: "seq_len"},
                "sent_token_mask": {0: "num_picked", 1: "seq_len"},
                "token_start_logits": {0: "num_picked", 1: "seq_len"},
                "token_end_logits": {0: "num_picked", 1: "seq_len"},
                "joiner_logits": {0: "num_picked"},
            },
        )
        for fp in (l2_fp, l3_fp, l4_fp):
            int8_p = fp.replace(".onnx", "_int8.onnx")
            quantize_dynamic(model_input=fp, model_output=int8_p, weight_type=QuantType.QUInt8)
            if os.path.exists(fp):
                os.remove(fp)
            print(f"  Exported {os.path.basename(int8_p)} ({os.path.getsize(int8_p)/(1024*1024):.2f} MB)", flush=True)
    finally:
        if prev_fp is not None:
            torch.backends.mha.set_fastpath_enabled(prev_fp)

    print(f"[Done] Pure-model weights exported in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "cache", "train"], default="all")
    args = parser.parse_args()
    if args.stage == "cache":
        run_cache_stage()
    elif args.stage == "train":
        run_train_and_export_stage()
    else:
        if not os.path.exists(CACHE_PATH):
            subprocess.run([sys.executable, os.path.abspath(__file__), "--stage", "cache"], check=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), "--stage", "train"], check=True)
