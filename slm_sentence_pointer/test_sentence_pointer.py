#!/usr/bin/env python3
"""
End-to-End Verification Suite for `slm_sentence_pointer` (`HSPNet` / `HierarchicalSentencePointer`):
1. Discourse sentence segmentation (`Rs.`, `p.a.`, `w.e.f.`, HTML tables, header-bullet & exception coupling)
2. Tier-aware domain de-branding & ZeroLeakValidator (`Axis`, `HDFC`, `ICICI`, `Infinia` vs `Regalia`, `iMobile`, IFSCs)
3. Localized numbering & numeric slab/threshold matching (`₹3,400`, `2 lakh`, `19 years`, `₹85,000`)
4. Multi-doc long-context dataset generation (35-50+ chunks, duplicate chunk traps, 0% brand leaks, Stage-0 600-sentence prefilter)
5. PyTorch `HSPNet` training convergence + INT8 ONNX export + Pure-CPU `SLMSentencePointer` parity & RAG/Reranker APIs
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if CURR_DIR not in sys.path:
    sys.path.insert(0, CURR_DIR)

import torch
from transformers import AutoTokenizer

from slm_sentence_pointer.crawler import PoliteDomainCrawler
from slm_sentence_pointer.dataset_builder import (
    PointerExample,
    generate_hsp_dataset,
)
from slm_sentence_pointer.debrander import DomainDebrander
from slm_sentence_pointer.domain_features import (
    NUMERIC_STATE_BELOW_MIN,
    NUMERIC_STATE_IN_RANGE,
    compute_sentence_numeric_match_id,
    extract_typed_values,
    parse_localized_number,
    prefilter_massive_corpus_sentences,
)
from slm_sentence_pointer.engine import SLMSentencePointer
from slm_sentence_pointer.evaluator import evaluate_pointer_predictions
from slm_sentence_pointer.model import (
    HSPConfig,
    HSPNet,
    HierarchicalSentencePointer,
    pack_query_and_sentences_into_windows,
)
from slm_sentence_pointer.onnx_exporter import export_hsp_to_onnx
from slm_sentence_pointer.segmenter import DiscourseSentenceSegmenter, html_to_structured_blocks
from slm_sentence_pointer.span_extractor import (
    SentenceSpanPortion,
    char_span_to_word_offsets,
    extract_answer_span_offsets,
    weave_grammatical_answer,
)


class TestSLMSentencePointerSuite(unittest.TestCase):
    def test_01_discourse_sentence_segmenter_and_tables(self):
        seg = DiscourseSentenceSegmenter()
        tricky = (
            "Min. balance is Rs. 10,000 w.e.f. 01.04.2025 earning 3.5% p.a. interest. "
            "However, senior citizens are exempted from non-maintenance charges."
        )
        parts = seg.split_text(tricky)
        self.assertEqual(len(parts), 2, f"Expected 2 sentences, got: {parts}")
        self.assertIn("Rs. 10,000 w.e.f. 01.04.2025", parts[0])

        html = """
        <html><body>
          <div class="breadcrumb"><span>Home</span><span>Cards</span><span>Late Fees</span></div>
          <h2>Credit Card Late Fees</h2>
          <table>
            <tr><th>Statement Due Slab</th><th>Fee</th></tr>
            <tr><td>Up to ₹500</td><td>Nil</td></tr>
            <tr><td>₹501 to ₹5,000</td><td>₹500</td></tr>
          </table>
        </body></html>
        """
        blocks = html_to_structured_blocks(html)
        self.assertTrue(len(blocks) >= 1)
        self.assertIn("Cards > Late Fees", blocks[0][0])
        self.assertIn("₹501 to ₹5,000", blocks[0][1])

        passage = (
            "Late payment fees apply as follows:\n"
            "• Up to ₹500: Nil.\n"
            "• ₹501 to ₹5,000: ₹500.\n"
            "However, a 3-day grace period applies before fees are levied."
        )
        sents = seg.segment_passages([passage], section_contexts=["Credit Cards"])
        self.assertEqual(len(sents), 4)
        self.assertTrue(sents[0].is_list_header)
        self.assertTrue(sents[2].is_bullet_item)
        self.assertEqual(sents[2].parent_header_id, 0)
        self.assertTrue(sents[3].is_exception_clause)
        coupled = seg.enforce_discourse_couplings([2], sents)
        self.assertEqual(coupled, [0, 2, 3])
        # Downward completeness: selecting list header [0] alone must bring its child items [1, 2] (+ exception [3])
        downward = seg.enforce_discourse_couplings([0], sents)
        self.assertEqual(downward, [0, 1, 2, 3])

        # Backward 2-sentence 'as mentioned above' anchor coupling + pre-split dict annotation
        raw_pre_split = [
            {"id": 258, "text": "Higher tax deduction at a penal rate of 20% is applicable in the following scenarios for interest paid or credited:", "passage_idx": 9},
            {"id": 259, "text": "When the Bank does not receive PAN information from the individual.", "passage_idx": 9},
            {"id": 260, "text": "The provided PAN is inoperative (i.e. When PAN is not linked with Aadhaar).", "passage_idx": 9},
        ]
        annotated = seg.annotate_sentence_dicts(raw_pre_split)
        self.assertTrue(annotated[0]["is_list_header"])
        self.assertEqual(annotated[1]["parent_header_id"], 258)
        self.assertEqual(annotated[2]["parent_header_id"], 258)

    def test_02_tier_aware_debranding_and_zero_leak_validator(self):
        deb = DomainDebrander()
        branded = (
            "Log in to iMobile Pay or HDFC Bank NetBanking or open by Axis Bank. "
            "With Regalia, you get 8 lounge visits, whereas Infinia and Magnus give unlimited access. "
            "Quote IFSC HDFC0000123 or UTIB0000456, call 1800-258-6161, SMS 5676712, or visit https://www.icicibank.com/help."
        )
        res = deb.debrand_text(branded)
        self.assertTrue(res.is_clean, f"Residual leaks found: {res.leaks_detected} in '{res.text}'")
        self.assertIn("premium travel rewards credit card", res.text)
        self.assertIn("super-premium credit card", res.text)
        self.assertIn("the mobile banking app", res.text)
        self.assertIn("the branch IFSC code", res.text)

        ok, leaks = deb.validate_zero_leaks("Use PayZapp on HDFC Bank.")
        self.assertFalse(ok)
        self.assertTrue(len(leaks) >= 2)

        self.assertTrue(PoliteDomainCrawler.is_allowed_banking_url("https://www.axisbank.com/retail/cards/credit-card/faqs", "axis"))
        self.assertFalse(PoliteDomainCrawler.is_allowed_banking_url("https://www.axisbank.com/grab-deals/offers", "axis"))
        self.assertFalse(PoliteDomainCrawler.is_allowed_banking_url("https://www.hdfcbank.com/branch-locator/mumbai", "hdfc"))

    def test_03_numeric_slab_and_massive_corpus_prefilter(self):
        self.assertEqual(parse_localized_number("2,00,000"), 200_000.0)
        self.assertEqual(parse_localized_number("2.5", "lakh"), 250_000.0)
        self.assertEqual(parse_localized_number("1.2", "crore"), 12_000_000.0)

        q_fee = extract_typed_values("My credit card statement due is ₹3,400")
        self.assertEqual(
            compute_sentence_numeric_match_id(q_fee, "Statement Total Amount Due from ₹501 to ₹5,000: ₹500."),
            NUMERIC_STATE_IN_RANGE,
        )
        q_age = extract_typed_values("I am 19 years old, can I apply?")
        self.assertEqual(
            compute_sentence_numeric_match_id(q_age, "Applicants must be between 21 and 60 years of age."),
            NUMERIC_STATE_BELOW_MIN,
        )
        q_rtgs = extract_typed_values("Can I transfer ₹85,000 via RTGS?")
        self.assertEqual(
            compute_sentence_numeric_match_id(q_rtgs, "The minimum amount required to initiate an RTGS transaction is ₹2,00,000."),
            NUMERIC_STATE_BELOW_MIN,
        )

        huge_sents = [
            {"id": i, "text": f"Generic filler locker maintenance note number {i}.", "passage_idx": i // 4}
            for i in range(600)
        ]
        huge_sents[488] = {
            "id": 488,
            "text": "Auto-reversal for a failed UPI debit must be completed within T+1 calendar day.",
            "passage_idx": 122,
        }
        huge_sents[489] = {
            "id": 489,
            "text": "However, if delayed beyond T+1 day, the bank pays ₹100 per day compensation.",
            "passage_idx": 122,
        }
        filtered = prefilter_massive_corpus_sentences(
            question="money got cut on UPI yesterday for failed payment",
            conversation=None,
            sentences=huge_sents,
            max_neural_sentences=64,
        )
        kept_ids = {s["id"] for s in filtered}
        self.assertIn(488, kept_ids)
        self.assertIn(489, kept_ids)

    def test_04_long_context_multidoc_dataset_and_zero_leaks(self):
        deb = DomainDebrander()
        ds = generate_hsp_dataset(num_examples=40, seed=7)
        self.assertEqual(len(ds), 40)
        max_k = max(len(ex.sentences) for ex in ds)
        self.assertGreaterEqual(max_k, 90, f"Expected large multi-chunk examples with >=90 sentences, got {max_k}")

        for ex in ds:
            ok_q, lq = deb.validate_zero_leaks(ex.question)
            self.assertTrue(ok_q, f"Leak in question: {lq}")
            for s in ex.sentences:
                ok_s, ls = deb.validate_zero_leaks(s["text"])
                self.assertTrue(ok_s, f"Leak in sentence: {ls}")
            if ex.verdict == "UNANSWERABLE":
                self.assertEqual(ex.sentence_ids, [])
            else:
                self.assertTrue(len(ex.sentence_ids) >= 1)
                self.assertTrue(len(ex.assemble_answer()) >= 15)

    def test_05_end_to_end_hspnet_training_int8_onnx_export_and_cpu_rag_replacement(self):
        repo_root = os.path.abspath(os.path.join(CURR_DIR, ".."))
        local_tok_dir = os.path.join(repo_root, "models", "bge-small-en-v1.5")
        if not os.path.exists(local_tok_dir):
            local_tok_dir = os.path.join(repo_root, "models", "all-minilm-l6-v2-onnx")
        tokenizer = AutoTokenizer.from_pretrained(local_tok_dir)

        cfg = HSPConfig(
            backbone_name_or_path=local_tok_dir,
            from_scratch=True,
            vocab_size=len(tokenizer),
            d_model=128,
            scratch_encoder_layers=2,
            scratch_encoder_heads=4,
            max_window_tokens=192,
            max_candidates_m=32,
            global_sentence_layers=2,
            global_sentence_heads=4,
            pointer_decoder_layers=2,
            pointer_decoder_heads=4,
            max_pick_steps=8,
            dropout=0.0,
        )
        torch.manual_seed(123)
        model = HSPNet(cfg)
        self.assertIsInstance(model, HierarchicalSentencePointer)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

        seg = DiscourseSentenceSegmenter()
        chunks = [
            "[Credit Cards] Credit card international activation uses the credit card web portal.",
            "[Debit Cards] Second, tap Debit Cards and toggle on International POS and Online usage. Third, confirm the limit with your 6-digit mobile OTP.",
            "[Debit Cards] First, open the mobile banking app and select the Cards & Forex menu. However, overseas ATM cash withdrawals attract a ₹125 fee.",
        ]
        sents = [s.to_dict() for s in seg.segment_passages(chunks)]
        ex_order = PointerExample(
            example_id="t_order",
            domain="banking",
            scenario="scattered_procedure_order",
            conversation=[],
            question="How do I enable international transactions on my debit card in order?",
            sentences=sents,
            verdict="DIRECT",
            sentence_ids=[3, 1, 2, 4],
            negative_sequences=[[1, 2, 3, 4], [0, 1, 2], [3, 1, 2]],
        )
        ex_noans = PointerExample(
            example_id="t_noans",
            domain="banking",
            scenario="unanswerable",
            conversation=[],
            question="What is the annual locker break-open deposit charge?",
            sentences=sents,
            verdict="UNANSWERABLE",
            sentence_ids=[],
            negative_sequences=[[0], [3]],
        )
        train_pair = [ex_order, ex_noans]

        model.train()
        initial_loss = None
        final_loss = None
        for _ in range(45):
            opt.zero_grad()
            batch_loss = 0.0
            for ex in train_pair:
                pk = pack_query_and_sentences_into_windows(
                    tokenizer, ex.question, ex.sentences, ex.conversation, max_window_tokens=cfg.max_window_tokens
                )
                losses = model.compute_loss(pk, ex.sentences, ex.sentence_ids, ex.verdict, ex.negative_sequences)
                losses["loss"].backward()
                batch_loss += float(losses["loss"].item())
            if initial_loss is None:
                initial_loss = batch_loss
            final_loss = batch_loss
            opt.step()

        self.assertLess(final_loss, initial_loss * 0.25, f"Loss failed to converge: {initial_loss} -> {final_loss}")

        model.eval()
        pk_ord = pack_query_and_sentences_into_windows(
            tokenizer, ex_order.question, ex_order.sentences, max_window_tokens=cfg.max_window_tokens
        )
        pt_pred_ord = model.predict(pk_ord, ex_order.sentences)
        self.assertEqual(pt_pred_ord["sentence_ids"], [3, 1, 2, 4])

        pk_no = pack_query_and_sentences_into_windows(
            tokenizer, ex_noans.question, ex_noans.sentences, max_window_tokens=cfg.max_window_tokens
        )
        pt_pred_no = model.predict(pk_no, ex_noans.sentences)
        self.assertEqual(pt_pred_no["sentence_ids"], [])
        self.assertEqual(pt_pred_no["verdict"], "UNANSWERABLE")

        metrics = evaluate_pointer_predictions(train_pair, [pt_pred_ord, pt_pred_no])
        self.assertEqual(metrics["EM_Order"], 100.0)
        self.assertEqual(metrics["Exception_Safety_Recall"], 100.0)
        self.assertEqual(metrics["Abstention_F1"], 100.0)

        tmp_dir = tempfile.mkdtemp(prefix="slm_hsp_onnx_")
        try:
            export_hsp_to_onnx(model, tokenizer, tmp_dir, quantize_int8=True)
            cpu_engine = SLMSentencePointer(model_path=tmp_dir)
            self.assertTrue(cpu_engine.is_ready)

            onnx_res = cpu_engine.predict(question=ex_order.question, chunks=chunks)
            self.assertEqual(onnx_res["sentence_ids"], [3, 1, 2, 4])
            self.assertEqual(len(onnx_res["answer_spans"]), 4)
            for sp in onnx_res["answer_spans"]:
                self.assertEqual(
                    sp["full_sentence"][sp["start_offset"] : sp["end_offset"]],
                    sp["extracted_span"],
                )
            self.assertTrue(onnx_res["answer"].startswith("First, open the mobile banking app"))
            self.assertIn("Second, tap Debit Cards", onnx_res["answer"])
            self.assertIn("However, overseas ATM cash withdrawals", onnx_res["answer"])

            self.assertEqual(cpu_engine.predict_ids(question=ex_noans.question, chunks=chunks), [])

            rag_ans = cpu_engine.answer(chunks=chunks, question=ex_order.question)
            self.assertIn("First, open the mobile banking app", rag_ans)
            ranked = cpu_engine.rank(question=ex_order.question, items=[s["text"] for s in sents], top_k=3)
            self.assertEqual(len(ranked), 3)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_06_subsentence_span_offsets_and_grammatical_weaving(self):
        # 1. Echoed FAQ question + section prefix + trailing CTA trimming
        noisy_faq = (
            "[Forex Cards > Reload] How can I reload my Forex Card online? "
            "You can reload your Forex Card 24x7 via NetBanking or the Mobile Banking App. "
            "Click here to reload now!"
        )
        st, en = extract_answer_span_offsets(noisy_faq, question="How can I reload my Forex Card?")
        self.assertEqual(
            noisy_faq[st:en],
            "You can reload your Forex Card 24x7 via NetBanking or the Mobile Banking App.",
        )

        # 2. Multi-clause webpage run-on: trim off-topic promo lead-in while preserving mandatory 'However' exception
        multi_clause = (
            "Enjoy festive dining discounts across partner restaurants; "
            "Forex Card reload via NetBanking is credited within 5 minutes; "
            "However, single reloads above USD 5,000 require PAN verification."
        )
        st2, en2 = extract_answer_span_offsets(
            multi_clause,
            question="How fast is a Forex Card reload via NetBanking credited?",
        )
        sliced2 = multi_clause[st2:en2]
        self.assertTrue(sliced2.startswith("Forex Card reload via NetBanking"))
        self.assertIn("However, single reloads above USD 5,000", sliced2)

        # 3. Passage-level offset mapping through DiscourseSentenceSegmenter
        raw_passage = (
            "Documents required for Home Loan are as follows:\n"
            "• Identity and Address Proof (PAN or Passport).\n"
            "• Latest 3 months salary slips and 6 months bank statements.\n"
            "However, self-employed applicants must also furnish 2 years ITR."
        )
        seg = DiscourseSentenceSegmenter()
        segs = seg.segment_passages([raw_passage], section_contexts=["Home Loan"])
        portions = []
        for rank_i, s in enumerate(segs, start=1):
            s_dict = s.to_dict()
            s_st, s_en = extract_answer_span_offsets(s_dict["text"], question="What documents are required for Home Loan?")
            ext = s_dict["text"][s_st:s_en]
            adj_st = max(0, s_st - s_dict["prefix_len"])
            adj_en = max(adj_st, s_en - s_dict["prefix_len"])
            p_st = s_dict["passage_char_start"] + adj_st
            p_en = min(s_dict["passage_char_end"], s_dict["passage_char_start"] + adj_en)
            self.assertEqual(raw_passage[p_st:p_en], ext)
            portions.append(
                SentenceSpanPortion(
                    order=rank_i,
                    sentence_id=s_dict["id"],
                    doc_index=0,
                    section="Home Loan",
                    start_offset=s_st,
                    end_offset=s_en,
                    passage_start_offset=p_st,
                    passage_end_offset=p_en,
                    extracted_span=ext,
                    full_sentence=s_dict["text"],
                )
            )

        woven = weave_grammatical_answer(
            portions,
            verdict="DIRECT",
            fmt_mode="paragraph",
            question="What documents are required for Home Loan?",
            mode="offset",
        )
        self.assertIn("Documents required for Home Loan are as follows:", woven)
        self.assertIn("Identity and Address Proof (PAN or Passport)", woven)
        self.assertIn("Latest 3 months salary slips and 6 months bank statements", woven)
        self.assertIn("However, self-employed applicants must also furnish 2 years ITR.", woven)

        # 4. Table-row word offsets + Offset Mode vs Sentence Mode switching
        table_sents = [
            "Under Documents for Home Loan, for sr.no. '1', the mandatory documents is PAN Card or Form 60.",
            "Under Documents for Home Loan, for sr.no. '6', the mandatory documents is Proof of possession of Aadhaar Number (to be obtained voluntarily).",
            "For Documents for Home Loan (Document: Last 3 months' Salary Slips).",
            "For Documents for Home Loan (Document: Last 6 months' Bank Statements, showing salary credits).",
        ]
        t_portions = []
        for idx, ts in enumerate(table_sents, start=1):
            c_st, c_en = extract_answer_span_offsets(ts, question="What documents are required to apply for a Home Loan?")
            w_st, w_en, tot_w, sel_w = char_span_to_word_offsets(ts, c_st, c_en)
            self.assertGreater(w_st, 4, f"Expected table boilerplate words skipped in {ts}, got w_st={w_st}")
            t_portions.append(
                SentenceSpanPortion(
                    order=idx,
                    sentence_id=40 + idx,
                    doc_index=4,
                    section="Documents for Home Loan",
                    start_offset=c_st,
                    end_offset=c_en,
                    passage_start_offset=c_st,
                    passage_end_offset=c_en,
                    extracted_span=ts[c_st:c_en],
                    full_sentence=ts,
                    word_start=w_st,
                    word_end=w_en,
                    total_words=tot_w,
                    selected_words=sel_w,
                )
            )
        offset_mode_ans = weave_grammatical_answer(
            t_portions,
            verdict="DIRECT",
            question="What documents are required to apply for a Home Loan?",
            mode="offset",
        )
        sentence_mode_ans = weave_grammatical_answer(
            t_portions,
            verdict="DIRECT",
            question="What documents are required to apply for a Home Loan?",
            mode="sentence",
        )
        self.assertNotIn("for sr.no.", offset_mode_ans)
        self.assertNotIn("(Document:", offset_mode_ans)
        self.assertIn("The documents required to apply for a Home Loan include:", offset_mode_ans)
        self.assertIn("PAN Card or Form 60", offset_mode_ans)
        self.assertIn("Last 3 months' Salary Slips", offset_mode_ans)
        self.assertIn("for sr.no. '1'", sentence_mode_ans)


if __name__ == "__main__":
    unittest.main(verbosity=2)
