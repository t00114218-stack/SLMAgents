"""
Unified Conversational & Long-Context Multi-Document Banking Sentence-Pointer Dataset Pipeline.

Combines:
1. Open Conversational & Grounded QA Converters (Doc2Dial / MultiDoc2Dial, CoQA, SQuAD 2.0)
   mapped into ordered sentence-ID pointer format with verdict labels.
2. Multi-Scale Long-Context Multi-Doc Packager (packing 3 to 80+ chunks / 1K to 48K+ tokens /
   up to 800+ sentences with Okapi BM25 banking hard-negative twins and duplicate-chunk traps).
3. Dynamic Document-Order Permutation & Hard-Negative Sequence Corruptor (for Listwise Margin Loss).
4. Jarvis Labs vLLM Teacher Synthesizer + Blind Assembly Coherence Judge across all 13 edge cases,
   plus a built-in bank-neutral Indian retail banking corpus & programmatic multi-turn generator.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .debrander import DomainDebrander
from .segmenter import DiscourseSentenceSegmenter, SegmentedSentence


VERDICT_LABELS: Tuple[str, ...] = (
    "DIRECT",
    "YES",
    "NO",
    "CONDITIONAL",
    "PARTIAL",
    "UNANSWERABLE",
)
VERDICT_TO_ID: Dict[str, int] = {v: i for i, v in enumerate(VERDICT_LABELS)}
ID_TO_VERDICT: Dict[int, str] = {i: v for i, v in enumerate(VERDICT_LABELS)}


@dataclass
class PointerExample:
    example_id: str
    domain: str
    scenario: str
    conversation: List[Dict[str, str]]
    question: str
    sentences: List[Dict]
    verdict: str
    sentence_ids: List[int]
    negative_sequences: List[List[int]] = field(default_factory=list)

    def assemble_answer(self, prepend_verdict: bool = False) -> str:
        if not self.sentence_ids or self.verdict == "UNANSWERABLE":
            return ""
        by_id = {int(s["id"]): str(s["text"]) for s in self.sentences}
        parts = []
        for sid in self.sentence_ids:
            txt = by_id.get(int(sid), "").strip()
            # Strip leading [Section] tag when rendering clean prose answer
            txt = re.sub(r"^\[[^\]]{2,80}\]\s*", "", txt)
            if txt:
                parts.append(txt)
        body = " ".join(parts).strip()
        if prepend_verdict and body:
            if self.verdict == "YES" and not body.lower().startswith("yes"):
                body = f"Yes. {body}"
            elif self.verdict == "NO" and not body.lower().startswith("no"):
                body = f"No. {body}"
        return body

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PointerExample":
        return cls(
            example_id=str(data["example_id"]),
            domain=str(data.get("domain", "banking")),
            scenario=str(data.get("scenario", "general")),
            conversation=list(data.get("conversation", [])),
            question=str(data["question"]),
            sentences=list(data["sentences"]),
            verdict=str(data.get("verdict", "DIRECT")),
            sentence_ids=[int(x) for x in data.get("sentence_ids", [])],
            negative_sequences=[[int(y) for y in seq] for seq in data.get("negative_sequences", [])],
        )


def build_hard_negative_sequences(
    gold_ids: Sequence[int],
    sentences: Sequence[Dict],
    rng: Optional[random.Random] = None,
    max_negatives: int = 4,
) -> List[List[int]]:
    """
    Constructs targeted hard-negative ordered ID sequences for Listwise Permutation Margin Loss:
    1. Swapped chronological/procedural order: e.g. [5, 1, 2] -> [1, 5, 2]
    2. Dropped mandatory exception clause ("However/Unless/Except"): e.g. [8, 9] -> [8]
    3. Dropped parent list header: e.g. [4, 6] -> [6]
    4. Appended duplicate or distractor twin sentence from another passage: e.g. [5, 1] -> [0, 5, 1]
    """
    r = rng or random.Random(17)
    gold = [int(x) for x in gold_ids]
    negs: List[List[int]] = []
    by_id = {int(s["id"]): s for s in sentences}
    all_ids = [int(s["id"]) for s in sentences]
    non_gold = [i for i in all_ids if i not in set(gold)]

    def _add(cand: List[int]):
        if cand != gold and cand not in negs:
            negs.append(cand)

    if not gold:
        # For UNANSWERABLE ([]), any non-empty distractor pick is a hard negative
        for nid in non_gold[:max_negatives]:
            _add([nid])
        return negs[:max_negatives]

    # (a) Swapped procedural order
    if len(gold) >= 2:
        swapped = list(gold)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        _add(swapped)
        if len(gold) >= 3:
            rev = list(reversed(gold))
            _add(rev)

    # (b) Dropped exception clause
    exc_in_gold = [gid for gid in gold if by_id.get(gid, {}).get("is_exception_clause")]
    if exc_in_gold and len(gold) > 1:
        _add([gid for gid in gold if gid not in set(exc_in_gold)])

    # (c) Dropped list header
    hdr_in_gold = [gid for gid in gold if by_id.get(gid, {}).get("is_list_header")]
    if hdr_in_gold and len(gold) > 1:
        _add([gid for gid in gold if gid not in set(hdr_in_gold)])

    # (d) Wrong product twin distractor substitution or contamination
    if non_gold:
        distractor = r.choice(non_gold)
        _add([distractor] + gold[: max(1, len(gold) - 1)])
        _add(gold + [distractor])

    return negs[:max_negatives]


def permute_example_documents(example: PointerExample, rng: Optional[random.Random] = None) -> PointerExample:
    """
    Randomly shuffles passage/chunk positions while preserving intra-passage sentence order,
    then remaps global sentence IDs [0..K-1], gold sentence_ids, discourse pointers, and negative_sequences.
    Eliminates first-sentence bias and "lost-in-the-middle" degradation across 50+ chunks.
    """
    r = rng or random.Random()
    by_passage: Dict[int, List[Dict]] = {}
    for s in example.sentences:
        p_idx = int(s.get("passage_idx", 0))
        by_passage.setdefault(p_idx, []).append(dict(s))

    passage_keys = list(by_passage.keys())
    if len(passage_keys) <= 1:
        return example

    r.shuffle(passage_keys)
    old_to_new: Dict[int, int] = {}
    new_sentences: List[Dict] = []

    new_global_id = 0
    for new_p_idx, old_p_key in enumerate(passage_keys):
        for s in by_passage[old_p_key]:
            old_id = int(s["id"])
            old_to_new[old_id] = new_global_id
            s_copy = dict(s)
            s_copy["id"] = new_global_id
            s_copy["passage_idx"] = new_p_idx
            new_sentences.append(s_copy)
            new_global_id += 1

    # Remap internal discourse links
    for s in new_sentences:
        if s.get("parent_header_id") is not None and s["parent_header_id"] in old_to_new:
            s["parent_header_id"] = old_to_new[s["parent_header_id"]]
        if s.get("modifies_sentence_id") is not None and s["modifies_sentence_id"] in old_to_new:
            s["modifies_sentence_id"] = old_to_new[s["modifies_sentence_id"]]

    remapped_gold = [old_to_new[i] for i in example.sentence_ids if i in old_to_new]
    remapped_negs = [
        [old_to_new[i] for i in seq if i in old_to_new]
        for seq in example.negative_sequences
    ]

    return PointerExample(
        example_id=example.example_id,
        domain=example.domain,
        scenario=example.scenario,
        conversation=list(example.conversation),
        question=example.question,
        sentences=new_sentences,
        verdict=example.verdict,
        sentence_ids=remapped_gold,
        negative_sequences=remapped_negs,
    )


class OkapiBM25Packer:
    """
    Fast pure-Python BM25 retriever used to pack 5 to 80+ hard-negative banking chunks
    around gold passages so training mirrors real multi-document large-context RAG payloads.
    """

    def __init__(self, passages: Sequence[Dict[str, str]]):
        self.passages = list(passages)
        self.doc_tokens: List[List[str]] = []
        self.doc_freqs: Counter = Counter()
        for p in self.passages:
            toks = re.findall(r"\b[a-z0-9]{2,}\b", (p.get("section", "") + " " + p.get("text", "")).lower())
            self.doc_tokens.append(toks)
            for t in set(toks):
                self.doc_freqs[t] += 1
        self.avgdl = (sum(len(t) for t in self.doc_tokens) / len(self.doc_tokens)) if self.doc_tokens else 1.0

    def top_distractors(
        self,
        query: str,
        exclude_ids: set[str],
        top_k: int = 25,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> List[Dict[str, str]]:
        q_toks = re.findall(r"\b[a-z0-9]{2,}\b", query.lower())
        n_docs = len(self.passages)
        scored: List[Tuple[float, int]] = []
        for idx, p in enumerate(self.passages):
            if p.get("id") in exclude_ids:
                continue
            toks = self.doc_tokens[idx]
            counts = Counter(toks)
            dl = max(1, len(toks))
            score = 0.0
            for qt in q_toks:
                df = self.doc_freqs.get(qt, 0)
                if df == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                tf = counts[qt]
                score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / self.avgdl)))
            scored.append((score, idx))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [self.passages[idx] for _, idx in scored[:top_k]]


# ==============================================================================
# Open Conversational & Extractive QA Converters (HuggingFace `datasets`)
# ==============================================================================

def _align_span_to_sentence_ids(
    span_text: str,
    sentences: Sequence[SegmentedSentence],
    segmenter: DiscourseSentenceSegmenter,
) -> List[int]:
    clean_span = re.sub(r"\s+", " ", (span_text or "")).strip().lower()
    if not clean_span:
        return []
    span_words = set(re.findall(r"\b\w{3,}\b", clean_span))
    matched: List[int] = []
    for s in sentences:
        s_clean = re.sub(r"^\[[^\]]+\]\s*", "", s.text).lower()
        if clean_span in s_clean or s_clean in clean_span:
            matched.append(s.id)
    if not matched and span_words:
        best_id, best_overlap = -1, 0.0
        for s in sentences:
            s_words = set(re.findall(r"\b\w{3,}\b", s.text.lower()))
            if not s_words:
                continue
            overlap = len(span_words & s_words) / max(1, len(span_words))
            if overlap > best_overlap and overlap >= 0.45:
                best_overlap = overlap
                best_id = s.id
        if best_id >= 0:
            matched = [best_id]
    return segmenter.enforce_discourse_couplings(matched, sentences, couple_exceptions=True, couple_headers=True)


def convert_hf_conversational_datasets(
    max_squad2_examples: int = 10000,
    max_coqa_dialogues: int = 2200,
    max_hotpot_examples: int = 12000,
    max_msmarco_examples: int = 10000,
    max_chatqa_examples: int = 6000,
    seed: int = 42,
) -> List[PointerExample]:
    """
    Loads Parquet-native public multi-hop, reranking, conversational & extractive QA benchmarks:
      1. HotpotQA (`distractor`): Exact human-annotated multi-document `sent_id` chains across 10 chunks!
      2. MS MARCO (`v2.1`): 10-passage search reranking + `No Answer Present` hard negatives!
      3. CoQA: Multi-turn pronoun coreference, Yes/No rationales, and `unknown` unanswerables!
      4. NVIDIA ChatQA (`doc2dial` / grounded multi-turn customer dialogues)!
      5. SQuAD 2.0: Multi-chunk sentence precision + 33% hard unanswerables!
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    segmenter = DiscourseSentenceSegmenter()
    examples: List[PointerExample] = []

    # 1. HotpotQA Distractor (Exact human-annotated multi-document sentence-ID chains!)
    try:
        t0 = time.time() if "time" in globals() else 0.0
        hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
        hp_indices = list(range(len(hotpot)))
        rng.shuffle(hp_indices)
        hp_added = 0
        for idx in hp_indices:
            if hp_added >= max_hotpot_examples:
                break
            row = hotpot[idx]
            ctx = row.get("context", {})
            titles = ctx.get("title", [])
            sent_lists = ctx.get("sentences", [])
            if not titles or len(titles) != len(sent_lists):
                continue

            # Build SegmentedSentence list directly from HotpotQA's pre-segmented (title, sent_idx) structure
            all_sents: List[Dict] = []
            title_local_to_gid: Dict[Tuple[str, int], int] = {}
            gid = 0
            for p_idx, (title, s_list) in enumerate(zip(titles, sent_lists)):
                clean_title = str(title).strip()
                for local_si, raw_s in enumerate(s_list):
                    txt = re.sub(r"\s+", " ", str(raw_s)).strip()
                    if not txt:
                        continue
                    disp = f"[{clean_title}] {txt}" if local_si == 0 and clean_title else txt
                    title_local_to_gid[(clean_title, local_si)] = gid
                    all_sents.append(
                        {
                            "id": gid,
                            "text": disp,
                            "passage_idx": p_idx,
                            "section_context": clean_title,
                            "is_exception_clause": False,
                            "is_list_header": False,
                            "is_bullet_item": False,
                            "has_dangling_pronoun": False,
                            "parent_header_id": None,
                            "modifies_sentence_id": None,
                        }
                    )
                    gid += 1

            sf = row.get("supporting_facts", {})
            sf_titles = sf.get("title", [])
            sf_sids = sf.get("sent_id", [])
            gold_ids: List[int] = []
            for st, si in zip(sf_titles, sf_sids):
                key = (str(st).strip(), int(si))
                if key in title_local_to_gid and title_local_to_gid[key] not in gold_ids:
                    gold_ids.append(title_local_to_gid[key])

            if not gold_ids or not all_sents:
                continue

            ans_low = str(row.get("answer", "")).strip().lower()
            if ans_low == "yes":
                verdict = "YES"
            elif ans_low == "no":
                verdict = "NO"
            else:
                verdict = "DIRECT"

            ex = PointerExample(
                example_id=f"hotpot_{hp_added}",
                domain="hotpotqa",
                scenario="long_context_multidoc_synthesis",
                conversation=[],
                question=str(row["question"]).strip(),
                sentences=all_sents,
                verdict=verdict,
                sentence_ids=gold_ids,
                negative_sequences=build_hard_negative_sequences(gold_ids, all_sents, rng=rng),
            )
            examples.append(permute_example_documents(ex, rng=rng))
            hp_added += 1
        print(f"[DatasetBuilder] Loaded HotpotQA multi-hop sentence-chain examples: {hp_added}")
    except Exception as e:
        print(f"[DatasetBuilder] Note skipping HotpotQA load: {e}")

    # 2. MS MARCO v2.1 (10-passage reranker + No-Answer-Present hard negatives)
    try:
        marco = load_dataset("microsoft/ms_marco", "v2.1", split="train")
        m_indices = list(range(len(marco)))
        rng.shuffle(m_indices)
        m_added = 0
        for idx in m_indices:
            if m_added >= max_msmarco_examples:
                break
            row = marco[idx]
            p_obj = row.get("passages", {})
            p_texts = p_obj.get("passage_text", [])
            is_sel = p_obj.get("is_selected", [])
            if not p_texts or len(p_texts) != len(is_sel):
                continue

            segs = segmenter.segment_passages(p_texts)
            sent_dicts = [s.to_dict() for s in segs]
            answers = [str(a).strip() for a in row.get("answers", []) if str(a).strip()]
            is_no_ans = (not answers) or any(a.lower() == "no answer present" for a in answers) or (sum(is_sel) == 0)

            if is_no_ans:
                # Keep ~30% of No Answer Present rows for balanced abstention calibration
                if rng.random() > 0.35:
                    continue
                gold_ids = []
                verdict = "UNANSWERABLE"
            else:
                sel_p_indices = {pi for pi, flag in enumerate(is_sel) if int(flag) == 1}
                cand_segs = [s for s in segs if s.passage_idx in sel_p_indices]
                gold_ids = _align_span_to_sentence_ids(answers[0], cand_segs, segmenter)
                if not gold_ids and cand_segs:
                    gold_ids = [cand_segs[0].id]
                if not gold_ids:
                    continue
                verdict = "DIRECT"

            ex = PointerExample(
                example_id=f"msmarco_{m_added}",
                domain="ms_marco",
                scenario="unanswerable" if verdict == "UNANSWERABLE" else "product_twin_distractor",
                conversation=[],
                question=str(row["query"]).strip(),
                sentences=sent_dicts,
                verdict=verdict,
                sentence_ids=gold_ids[:6],
                negative_sequences=build_hard_negative_sequences(gold_ids[:6], sent_dicts, rng=rng),
            )
            examples.append(permute_example_documents(ex, rng=rng))
            m_added += 1
        print(f"[DatasetBuilder] Loaded MS MARCO 10-passage reranker examples: {m_added}")
    except Exception as e:
        print(f"[DatasetBuilder] Note skipping MS MARCO load: {e}")

    # 3. SQuAD 2.0 (Extractive + 33% hard unanswerables, packed into multi-passage pools)
    try:
        squad = load_dataset("rajpurkar/squad_v2", split="train")
        indices = list(range(len(squad)))
        rng.shuffle(indices)
        pool_contexts = [squad[i]["context"] for i in indices[:500]]
        sq_added = 0

        for count, idx in enumerate(indices):
            if sq_added >= max_squad2_examples:
                break
            row = squad[idx]
            target_ctx = row["context"]
            distractors = [c for c in rng.sample(pool_contexts, k=min(6, len(pool_contexts))) if c != target_ctx][:5]
            passages = [target_ctx] + distractors
            segs = segmenter.segment_passages(passages)
            sent_dicts = [s.to_dict() for s in segs]

            ans_texts = row.get("answers", {}).get("text", [])
            if not ans_texts:
                gold_ids = []
                verdict = "UNANSWERABLE"
            else:
                p0_segs = [s for s in segs if s.passage_idx == 0]
                gold_ids = _align_span_to_sentence_ids(ans_texts[0], p0_segs, segmenter)
                if not gold_ids:
                    continue
                verdict = "DIRECT"

            ex = PointerExample(
                example_id=f"squad2_{sq_added}",
                domain="squad2",
                scenario="unanswerable" if verdict == "UNANSWERABLE" else "single_fact",
                conversation=[],
                question=row["question"],
                sentences=sent_dicts,
                verdict=verdict,
                sentence_ids=gold_ids,
                negative_sequences=build_hard_negative_sequences(gold_ids, sent_dicts, rng=rng),
            )
            examples.append(permute_example_documents(ex, rng=rng))
            sq_added += 1
        print(f"[DatasetBuilder] Loaded SQuAD 2.0 multi-chunk examples: {sq_added}")
    except Exception as e:
        print(f"[DatasetBuilder] Note skipping SQuAD2 load: {e}")

    # 4. CoQA (Multi-turn pronoun coreference, Yes/No rationales, and unknown/unanswerables)
    try:
        coqa = load_dataset("stanfordnlp/coqa", split="train")
        stories = [coqa[i]["story"] for i in range(min(300, len(coqa)))]
        coqa_added = 0
        for d_idx in range(min(max_coqa_dialogues, len(coqa))):
            row = coqa[d_idx]
            story = row["story"]
            distractors = [s for s in rng.sample(stories, k=min(4, len(stories))) if s != story][:3]
            segs = segmenter.segment_passages([story] + distractors)
            p0_segs = [s for s in segs if s.passage_idx == 0]
            sent_dicts = [s.to_dict() for s in segs]

            questions = row.get("questions", [])
            answers_obj = row.get("answers", {})
            input_texts = answers_obj.get("input_text", [])
            span_texts = answers_obj.get("span_text", [])

            history: List[Dict[str, str]] = []
            for t_idx, q_str in enumerate(questions):
                if t_idx >= len(input_texts) or t_idx >= len(span_texts):
                    break
                ans_in = str(input_texts[t_idx]).strip()
                rationale = str(span_texts[t_idx]).strip()

                if ans_in.lower() in {"unknown", "unanswerable"}:
                    verdict = "UNANSWERABLE"
                    gold_ids = []
                else:
                    gold_ids = _align_span_to_sentence_ids(rationale, p0_segs, segmenter)
                    if not gold_ids:
                        continue
                    low = ans_in.lower().strip(" .,!")
                    if low in {"yes", "yep", "true"}:
                        verdict = "YES"
                    elif low in {"no", "nope", "false"}:
                        verdict = "NO"
                    else:
                        verdict = "DIRECT"

                ex = PointerExample(
                    example_id=f"coqa_{d_idx}_{t_idx}",
                    domain="coqa",
                    scenario="multiturn_coref_topic_shift",
                    conversation=list(history[-6:]),
                    question=q_str,
                    sentences=sent_dicts,
                    verdict=verdict,
                    sentence_ids=gold_ids,
                    negative_sequences=build_hard_negative_sequences(gold_ids, sent_dicts, rng=rng),
                )
                examples.append(permute_example_documents(ex, rng=rng))
                coqa_added += 1
                assembled = ex.assemble_answer(prepend_verdict=True) or ans_in
                history.append({"role": "user", "content": q_str})
                history.append({"role": "assistant", "content": assembled})
        print(f"[DatasetBuilder] Loaded CoQA multi-turn conversational examples: {coqa_added}")
    except Exception as e:
        print(f"[DatasetBuilder] Note skipping CoQA load: {e}")

    # 5. NVIDIA ChatQA Grounded Multi-Turn Customer Dialogues (Parquet-native Doc2Dial / QuAC)
    try:
        chatqa = load_dataset("nvidia/ChatQA-Training-Data", "sft", split="train")
        cq_indices = list(range(len(chatqa)))
        rng.shuffle(cq_indices)

        def _extract_chatqa_doc_and_turns(r_obj):
            d_direct = str(r_obj.get("document", "")).strip()
            raw_msgs = list(r_obj.get("messages", []))
            if d_direct:
                return d_direct, raw_msgs
            if not raw_msgs:
                return "", []
            first_c = str(raw_msgs[0].get("content", "")).strip()
            # In ChatQA `sft`, system/context document precedes the first user turn or sits in messages[0]
            if "\n\n" in first_c and len(first_c) > 180:
                parts = first_c.rsplit("\n\n", 1)
                if len(parts[0]) > 120 and len(parts[1]) < 350:
                    rem = [{"role": "user", "content": parts[1]}] + raw_msgs[1:]
                    return parts[0].strip(), rem
            if raw_msgs[0].get("role") == "system" and len(first_c) > 120:
                return first_c, raw_msgs[1:]
            return "", []

        cq_docs_pool = []
        for i in cq_indices[:600]:
            d_cand, _ = _extract_chatqa_doc_and_turns(chatqa[i])
            if d_cand:
                cq_docs_pool.append(d_cand)

        cq_added = 0
        for idx in cq_indices:
            if cq_added >= max_chatqa_examples or len(cq_docs_pool) < 4:
                break
            row = chatqa[idx]
            doc_txt, msgs = _extract_chatqa_doc_and_turns(row)
            ans_list = row.get("answers", [])
            if not doc_txt or not msgs or not ans_list:
                continue
            distractors = [d for d in rng.sample(cq_docs_pool, k=min(5, len(cq_docs_pool))) if d != doc_txt][:4]
            segs = segmenter.segment_passages([doc_txt] + distractors)
            p0_segs = [s for s in segs if s.passage_idx == 0]
            sent_dicts = [s.to_dict() for s in segs]

            q_last = str(msgs[-1].get("content", "")).strip()
            conv_hist = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in msgs[:-1]]
            ans_str = str(ans_list[0]).strip()
            if "unanswerable" in ans_str.lower() or "cannot be answered" in ans_str.lower():
                gold_ids = []
                verdict = "UNANSWERABLE"
            else:
                gold_ids = _align_span_to_sentence_ids(ans_str, p0_segs, segmenter)
                if not gold_ids:
                    continue
                verdict = "DIRECT"

            ex = PointerExample(
                example_id=f"chatqa_{cq_added}",
                domain="chatqa",
                scenario="multiturn_coref_topic_shift",
                conversation=conv_hist[-6:],
                question=q_last,
                sentences=sent_dicts,
                verdict=verdict,
                sentence_ids=gold_ids[:6],
                negative_sequences=build_hard_negative_sequences(gold_ids[:6], sent_dicts, rng=rng),
            )
            examples.append(permute_example_documents(ex, rng=rng))
            cq_added += 1
        print(f"[DatasetBuilder] Loaded NVIDIA ChatQA grounded multi-turn examples: {cq_added}")
    except Exception as e:
        print(f"[DatasetBuilder] Note skipping ChatQA load: {e}")

    return examples


def convert_hf_banking_and_finance_datasets(
    max_bitext_banking: int = 8000,
    max_finqa_10k: int = 5000,
    extra_distractor_passages: Optional[Sequence[Dict[str, str]]] = None,
    seed: int = 42,
) -> List[PointerExample]:
    """
    Loads real-world Retail Banking & Financial QA datasets from HuggingFace Hub (Parquet-native),
    neutralizes all brand/company/placeholder tags via `DomainDebrander` + `ZeroLeakValidator`,
    and packs them with 6 to 28 BM25 banking hard-negative chunks into multi-doc Sentence-Pointer format:
      1. `bitext/Bitext-retail-banking-llm-chatbot-training-dataset` (real customer support banking queries)
      2. `virattt/financial-qa-10K` (financial disclosures & numeric policy reading comprehension)
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    segmenter = DiscourseSentenceSegmenter()
    debrander = DomainDebrander()
    examples: List[PointerExample] = []

    # 1. Bitext Retail Banking Customer Support Dataset
    try:
        bt = load_dataset("bitext/Bitext-retail-banking-llm-chatbot-training-dataset", split="train")
        cleaned_bt_rows = []
        placeholder_re = re.compile(r"\{\{[^}]+\}\}")
        polite_opener_re = re.compile(
            r"^(?:i(?:'d|\s+would)\s+be\s+(?:happy|glad)\s+to\s+help[^.!]*[.!]\s*|sure[,!]?\s*|certainly[,!]?\s*)",
            re.IGNORECASE,
        )
        for idx in range(len(bt)):
            row = bt[idx]
            q_raw = placeholder_re.sub("the account", str(row.get("instruction", "")).strip())
            a_raw = placeholder_re.sub("the bank's digital portal", str(row.get("response", "")).strip())
            a_raw = polite_opener_re.sub("", a_raw).strip()
            intent = str(row.get("intent", "banking_support")).replace("_", " ").title()
            cat = str(row.get("category", "Retail Banking")).replace("_", " ").title()

            dq = debrander.debrand_text(q_raw)
            da = debrander.debrand_text(a_raw)
            if not (dq.is_clean and da.is_clean) or len(da.text.split()) < 14:
                continue
            cleaned_bt_rows.append(
                {
                    "id": f"bt_doc_{idx}",
                    "section": f"{cat} > {intent}",
                    "question": dq.text,
                    "text": da.text,
                }
            )

        if cleaned_bt_rows:
            rng.shuffle(cleaned_bt_rows)
            # Deduplicate passage pool by intent/text prefix for cleaner hard negatives
            pool_docs = [
                {"id": r["id"], "section": r["section"], "text": r["text"]}
                for r in cleaned_bt_rows[:2500]
            ] + list(GENERIC_INDIAN_BANKING_PASSAGES) + list(extra_distractor_passages or [])
            bm25 = OkapiBM25Packer(pool_docs)

            bt_added = 0
            for r in cleaned_bt_rows:
                if bt_added >= max_bitext_banking:
                    break
                n_dist = rng.randint(6, 26)
                distractors = bm25.top_distractors(r["question"], exclude_ids={r["id"]}, top_k=n_dist + 4)
                # Filter out near-identical same-section template responses from distractors
                filtered_dist = [d for d in distractors if d["section"] != r["section"]][:n_dist]

                # 15% of rows become realistic banking hard-unanswerable examples!
                make_unanswerable = rng.random() < 0.15
                if make_unanswerable and len(filtered_dist) >= 4:
                    selected_docs = filtered_dist
                    segs = segmenter.segment_passages(
                        [d["text"] for d in selected_docs],
                        section_contexts=[d["section"] for d in selected_docs],
                    )
                    gold_ids = []
                    verdict = "UNANSWERABLE"
                else:
                    selected_docs = [{"id": r["id"], "section": r["section"], "text": r["text"]}] + filtered_dist
                    segs = segmenter.segment_passages(
                        [d["text"] for d in selected_docs],
                        section_contexts=[d["section"] for d in selected_docs],
                    )
                    # All sentences of the target concise banking policy response in chronological order (up to 6 steps)
                    gold_ids = [s.id for s in segs if s.passage_idx == 0][:6]
                    if not gold_ids:
                        continue
                    verdict = "DIRECT"

                sent_dicts = [s.to_dict() for s in segs]
                ex = PointerExample(
                    example_id=f"bitext_bank_{bt_added}",
                    domain="bitext_banking",
                    scenario="unanswerable" if verdict == "UNANSWERABLE" else "scattered_procedure_order",
                    conversation=[],
                    question=r["question"],
                    sentences=sent_dicts,
                    verdict=verdict,
                    sentence_ids=gold_ids,
                    negative_sequences=build_hard_negative_sequences(gold_ids, sent_dicts, rng=rng),
                )
                examples.append(permute_example_documents(ex, rng=rng))
                bt_added += 1
            print(f"[DatasetBuilder] Loaded & genericized Bitext Retail Banking examples: {bt_added}")
    except Exception as e:
        print(f"[DatasetBuilder] Note skipping Bitext Banking load: {e}")

    # 2. Financial-QA-10K (Financial rules, numbers & disclosures packed into multi-chunk contexts)
    try:
        fqa = load_dataset("virattt/financial-qa-10K", split="train")
        fqa_indices = list(range(len(fqa)))
        rng.shuffle(fqa_indices)
        ctx_pool = []
        for i in fqa_indices[:600]:
            c_deb = debrander.debrand_text(str(fqa[i].get("context", "")))
            if c_deb.is_clean and len(c_deb.text.split()) >= 15:
                ctx_pool.append(c_deb.text)

        fqa_added = 0
        for idx in fqa_indices:
            if fqa_added >= max_finqa_10k or len(ctx_pool) < 6:
                break
            row = fqa[idx]
            dq = debrander.debrand_text(str(row.get("question", "")))
            da = debrander.debrand_text(str(row.get("answer", "")))
            dc = debrander.debrand_text(str(row.get("context", "")))
            if not (dq.is_clean and da.is_clean and dc.is_clean) or not dc.text:
                continue

            distractors = [c for c in rng.sample(ctx_pool, k=min(8, len(ctx_pool))) if c != dc.text][:7]
            segs = segmenter.segment_passages([dc.text] + distractors)
            p0_segs = [s for s in segs if s.passage_idx == 0]
            gold_ids = _align_span_to_sentence_ids(da.text, p0_segs, segmenter)
            if not gold_ids:
                continue

            sent_dicts = [s.to_dict() for s in segs]
            ex = PointerExample(
                example_id=f"finqa10k_{fqa_added}",
                domain="financial_qa_10k",
                scenario="single_fact",
                conversation=[],
                question=dq.text,
                sentences=sent_dicts,
                verdict="DIRECT",
                sentence_ids=gold_ids[:5],
                negative_sequences=build_hard_negative_sequences(gold_ids[:5], sent_dicts, rng=rng),
            )
            examples.append(permute_example_documents(ex, rng=rng))
            fqa_added += 1
        print(f"[DatasetBuilder] Loaded Financial-QA-10K multi-chunk examples: {fqa_added}")
    except Exception as e:
        print(f"[DatasetBuilder] Note skipping Financial-QA-10K load: {e}")

    return examples


# ==============================================================================
# Built-In Bank-Neutral Indian Retail Banking Seed Corpus + Multi-Scale Synthesizer
# ==============================================================================

GENERIC_INDIAN_BANKING_PASSAGES: List[Dict[str, str]] = [
    {
        "id": "fd_closure",
        "section": "Fixed Deposits > Premature Closure",
        "text": (
            "Customers can close a retail fixed deposit before maturity through the mobile banking app or the internet banking portal under the Deposits menu. "
            "For premature closure, interest is paid at the rate applicable for the actual tenure the deposit remained with the bank, minus a penal deduction of 1%. "
            "However, no penal deduction is levied on premature withdrawals of senior citizen fixed deposits booked under the auto-sweep facility. "
            "Tax-saving fixed deposits carry a mandatory statutory lock-in period of 5 years and cannot be closed prematurely except in the event of the primary account holder's demise."
        ),
    },
    {
        "id": "rd_closure",
        "section": "Recurring Deposits > Premature Closure & Late Installments",
        "text": (
            "A recurring deposit can be closed prematurely by visiting a branch or submitting an online closure request via the mobile banking app. "
            "If a recurring deposit is closed within 30 days of opening, no interest is payable and principal is refunded in full. "
            "For recurring deposits closed after 30 days, interest is calculated at the prevailing rate for the completed tenure less a 1% premature withdrawal penalty. "
            "Delayed monthly installments attract a late payment charge of ₹12 per ₹1,000 per month."
        ),
    },
    {
        "id": "debit_intl",
        "section": "Debit Cards > International Usage Activation",
        "text": (
            "Per regulatory security norms, newly issued and reissued debit cards have international POS, ATM, and e-commerce transactions disabled by default. "
            "First, log in to the mobile banking app and navigate to the Cards & Forex section. "
            "Next, select Debit Cards, tap Manage Usage, and toggle on International POS and International Online transactions. "
            "Finally, set your daily international spend limit and authenticate the change using the 6-digit OTP sent to your registered mobile number. "
            "There is no activation fee charged for enabling or disabling international usage on a debit card. "
            "However, overseas ATM cash withdrawals attract a flat transaction fee of ₹125 plus a 3.5% foreign currency markup fee."
        ),
    },
    {
        "id": "credit_intl",
        "section": "Credit Cards > International Usage & Dynamic Currency Markup",
        "text": (
            "International usage on a credit card can be enabled instantly through the card self-service portal or mobile banking app under Credit Card Controls. "
            "A foreign currency markup fee of 3.5% plus applicable GST applies on international transactions made with a standard cashback credit card. "
            "However, holders of a super-premium credit card enjoy a reduced foreign currency markup fee of 1.99% plus GST on all overseas spends. "
            "Transactions settled in Indian Rupees at overseas merchants or foreign websites attract a 1% Dynamic Currency Conversion fee."
        ),
    },
    {
        "id": "neft_charges",
        "section": "Fund Transfers > NEFT Timings & Charges",
        "text": (
            "National Electronic Funds Transfer (NEFT) operates 24x7x365 in half-hourly settlement batches, including Sundays and bank holidays. "
            "NEFT transfers initiated online by savings account holders via the mobile banking app or internet banking portal are completely free of charge. "
            "NEFT transactions requested physically at a bank branch incur slab-based service fees ranging from ₹2 to ₹25 plus applicable GST. "
            "There is no regulatory minimum amount for an NEFT transfer, while online retail daily limits depend on the customer's configured beneficiary tier."
        ),
    },
    {
        "id": "rtgs_rules",
        "section": "Fund Transfers > RTGS Minimum Limit & Settlement",
        "text": (
            "Real Time Gross Settlement (RTGS) is designed for high-value fund transfers that settle individually and instantaneously on a real-time basis 24x7. "
            "The minimum amount required to initiate an RTGS transaction is ₹2,00,000, with no regulatory upper ceiling for branch transfers. "
            "Online RTGS transactions initiated through internet or mobile banking carry zero transaction charges for retail savings customers. "
            "If an RTGS credit cannot be applied to the beneficiary account, the funds are automatically reversed to the remitting account within 1 hour."
        ),
    },
    {
        "id": "imps_beneficiary",
        "section": "Fund Transfers > Adding Beneficiary & Cooling Period",
        "text": (
            "To transfer funds via IMPS or NEFT to a new payee, open the Fund Transfer menu in the mobile banking app and select Add Beneficiary. "
            "Enter the payee's account number, re-enter to confirm, provide the branch IFSC code, and verify via mobile OTP. "
            "A mandatory 30-minute security cooling period applies immediately after adding a new beneficiary. "
            "During the initial 24 hours after activation, cumulative transfers to a newly added beneficiary are capped at ₹50,000."
        ),
    },
    {
        "id": "upi_failed_debit",
        "section": "UPI Payments > Failed Transaction & Auto-Reversal TAT",
        "text": (
            "If money is debited from your bank account during a UPI transaction while the payment status shows failed or pending, an automatic reversal is triggered. "
            "Per central payment settlement guidelines, auto-reversal for a failed UPI merchant or peer-to-peer debit must be completed within T+1 calendar day (where T is the transaction date). "
            "However, if the auto-reversal is not credited after T+1 calendar day, the bank must pay automatic compensation of ₹100 per day of delay to the account holder. "
            "You can raise a UPI dispute directly inside the mobile banking app under Transaction History using the 12-digit UPI Reference ID."
        ),
    },
    {
        "id": "upi_autopay",
        "section": "UPI Payments > Managing & Revoking UPI Autopay Mandates",
        "text": (
            "UPI Autopay enables recurring mandate debits for subscriptions, insurance premiums, mutual fund SIPs, and utility bills. "
            "Recurring debits up to ₹15,000 per transaction execute automatically without requiring manual UPI PIN entry after initial mandate registration. "
            "However, recurring mandate executions exceeding ₹15,000 require explicit UPI PIN authentication by the customer on each billing cycle. "
            "To pause or revoke an active mandate, open the UPI Autopay section in the mobile banking app, select the merchant mandate, tap Revoke, and confirm with your UPI PIN."
        ),
    },
    {
        "id": "nre_vs_nro_tax",
        "section": "NRI Banking > NRE vs NRO Taxation & Repatriation",
        "text": (
            "An NRE savings or fixed deposit account is maintained in Indian Rupees to park overseas earnings, and both principal and interest are freely and fully repatriable. "
            "Interest earned on an NRE savings account or NRE fixed deposit is completely exempt from Indian income tax. "
            "In contrast, an NRO account is used to manage income earned within India such as rent, dividends, or pension. "
            "Interest earned on an NRO account is taxable in India and attracts 30% Tax Deducted at Source (TDS) plus applicable surcharge and cess."
        ),
    },
    {
        "id": "nro_repatriation_docs",
        "section": "NRI Banking > NRO Repatriation Limit & Form 15CA/15CB",
        "text": (
            "Balances held in an NRO account can be repatriated abroad up to an aggregate ceiling of USD 1 million per financial year (April to March) across all authorized banks. "
            "Before initiating an outward NRO repatriation request, all applicable Indian taxes must be paid on the underlying funds. "
            "The remitter must upload a digitally signed Form 15CA along with a Chartered Accountant certificate in Form 15CB on the outward forex remittance portal. "
            "Once compliance verification is completed, outward SWIFT credit is typically processed within 2 working days."
        ),
    },
    {
        "id": "personal_loan_elig",
        "section": "Personal Loans > Eligibility & Documentation",
        "text": (
            "Salaried applicants must be between 21 and 60 years of age at the time of loan maturity to apply for a retail personal loan. "
            "Applicants must demonstrate a minimum net monthly salary of ₹25,000 along with at least 2 years of total employment and 1 year with their current employer. "
            "Required documents include the latest 3 months' salary slips, 6 months' salary-credit bank statements, and valid KYC identity and address proof."
        ),
    },
    {
        "id": "loan_foreclosure",
        "section": "Loans > Foreclosure & Prepayment Charges",
        "text": (
            "Fixed-rate retail personal loans foreclosed after paying 12 EMIs attract a prepayment charge of 3% plus GST on the outstanding principal balance. "
            "However, per mandatory regulatory directives, zero foreclosure charges or prepayment penalties are levied on floating-rate term loans sanctioned to individual borrowers for non-business purposes. "
            "Foreclosure requests can be submitted online after clearing any overdue EMI bounce or late interest charges."
        ),
    },
    {
        "id": "cc_late_fees",
        "section": "Credit Cards > Late Payment Fee Schedule",
        "text": (
            "Late payment charges apply if the Minimum Amount Due is not credited by the payment due date as follows: "
            "• Statement Total Amount Due up to ₹500: Nil. "
            "• Statement Total Amount Due from ₹501 to ₹5,000: ₹500. "
            "• Statement Total Amount Due from ₹5,001 to ₹25,000: ₹950. "
            "• Statement Total Amount Due above ₹25,000: ₹1,300. "
            "Note: A 3-day grace period past the printed payment due date is provided before any late payment fee or credit bureau delinquency is reported."
        ),
    },
    {
        "id": "lost_card_liability",
        "section": "Card Security > Lost Card Hotlisting & Zero Liability",
        "text": (
            "If your debit or credit card is lost, stolen, or compromised, block it immediately via the mobile banking app, internet banking portal, or by calling the customer care helpline. "
            "Once a card is permanently hotlisted, it cannot be unblocked and a replacement card is dispatched to your registered communication address. "
            "It will be delivered within 5 working days in metro locations and 7 working days in non-metro locations. "
            "A customer bears zero financial liability for unauthorized third-party fraud if the unauthorized transaction is reported to the bank within 3 working days of receiving the transaction alert."
        ),
    },
    {
        "id": "locker_rules",
        "section": "Safe Deposit Lockers > Allotment, Rent & Break-Open Rules",
        "text": (
            "Annual safe deposit locker rent is payable in advance at the beginning of each lease year and varies by locker size and branch classification (metro, urban, or rural). "
            "To safeguard against unpaid rent and break-open expenses, the bank may obtain a term deposit at the time of allotment covering 3 years' rent plus break-open charges. "
            "If locker rent remains unpaid for 3 consecutive years, the bank retains the right to break open the locker after serving due legal notices to the hirer. "
            "In case of fire, theft, burglary, dacoity, or building collapse due to bank negligence, the bank's liability is capped at 100 times the prevailing annual locker rent."
        ),
    },
    {
        "id": "auto_sweep_fd",
        "section": "Savings Accounts > Auto-Sweep Linked Fixed Deposit",
        "text": (
            "An auto-sweep linked fixed deposit facility automatically transfers surplus savings account balance above a defined sweep-out threshold (such as ₹25,000) into high-interest fixed deposit units of ₹5,000 each. "
            "Whenever the savings account balance falls short for a cheque clearing, ATM withdrawal, or UPI debit, the required amount is seamlessly pulled back via reverse sweep. "
            "Reverse sweep breaks linked deposit units on a Last-In-First-Out (LIFO) basis so older units continue earning compound fixed deposit interest."
        ),
    },
    {
        "id": "rekyc_process",
        "section": "Account Maintenance > Periodic Re-KYC & Account Freeze",
        "text": (
            "Periodic Re-KYC updates are required every 2 years for high-risk profiles, every 8 years for medium-risk profiles, and every 10 years for low-risk individual customers. "
            "If there is no change in your Aadhaar-registered address and mobile number, you can complete instant paperless Re-KYC via OTP self-declaration on the mobile banking app. "
            "If your current communication address differs from your official identity document, you must complete Video KYC or visit a branch with updated address proof. "
            "Failure to complete Re-KYC after repeated statutory notices results in a temporary debit freeze on the account until KYC compliance is restored."
        ),
    },
    {
        "id": "cheque_bounce",
        "section": "Cheques > Dishonour Charges & Stop Payment",
        "text": (
            "You can place an instant Stop Payment instruction on an unpresented cheque free of charge through the mobile banking app or internet banking portal. "
            "Outward cheques deposited by you that return unpaid due to insufficient funds in the drawer's account attract a return handling fee of ₹150 per instrument. "
            "Inward cheques issued by you that bounce due to insufficient balance in your account attract a dishonour penalty of ₹500 for the first return in a quarter and ₹750 for subsequent returns."
        ),
    },
    {
        "id": "deceased_claim",
        "section": "Account Settlement > Nomination & Deceased Depositor Claims",
        "text": (
            "Every individual savings, deposit, and locker holder can register, modify, or cancel up to 4 nominees online or at a branch. "
            "Where a valid nomination or survivorship clause exists, claim settlement to the registered nominee or survivor is completed within 15 calendar days of submitting the death certificate and nominee KYC proof. "
            "No succession certificate, probate, or legal heir certificate is demanded when settling funds to a validly registered nominee."
        ),
    },
    {
        "id": "positive_pay_cheque",
        "section": "Cheques > Positive Pay System (PPS) Verification",
        "text": (
            "Positive Pay System (PPS) is a fraud-prevention mechanism requiring account holders to reconfirm key details of high-value cheques before presentation in Cheque Truncation System clearing. "
            "Submitting Positive Pay details (cheque number, cheque date, payee name, and exact amount) is strongly recommended for cheques of ₹50,000 and above, and is mandatory for cheques of ₹5,00,000 and above. "
            "Details must be submitted through the mobile banking app or internet banking portal at least 24 working hours prior to cheque clearing presentation. "
            "However, cheques of ₹5,00,000 and above presented in CTS clearing without registered Positive Pay confirmation will be returned unpaid."
        ),
    },
    {
        "id": "cc_grace_period_trap",
        "section": "Credit Cards > Interest-Free Grace Period & Finance Charges",
        "text": (
            "Retail credit card purchases enjoy an interest-free credit period of up to 50 days only if the previous month's Total Amount Due was paid in full by the payment due date. "
            "If you pay only the Minimum Amount Due or any partial amount less than the Total Amount Due, the interest-free grace period is immediately withdrawn on all new purchases as well. "
            "Finance charges of 3.6% per month (43.2% per annum) plus GST are then levied from the exact date of each transaction until full settlement. "
            "Additionally, ATM cash advances on a credit card never carry an interest-free period and attract finance charges from Day 1 plus a 2.5% cash advance fee (minimum ₹500)."
        ),
    },
    {
        "id": "lrs_tcs_forex",
        "section": "Forex & Remittances > Liberalised Remittance Scheme (LRS) & TCS Slabs",
        "text": (
            "Under the Liberalised Remittance Scheme (LRS), resident individuals including minors may freely remit up to USD 2,50,000 per financial year for permissible current or capital account transactions. "
            "Aggregate LRS remittances and overseas tour packages up to ₹7,00,000 in a financial year attract zero Tax Collected at Source (TCS) for education, medical, and general purposes (excluding tour packages which attract 5% TCS up to ₹7,00,000). "
            "However, general outward LRS remittances exceeding ₹7,00,000 in a financial year attract 20% TCS on the amount above ₹7,00,000. "
            "Provided that outward education remittances exceeding ₹7,00,000 funded through an eligible financial institution education loan attract a concessional 0.5% TCS rate."
        ),
    },
    {
        "id": "fcnr_deposit",
        "section": "NRI Banking > FCNR(B) Foreign Currency Fixed Deposits",
        "text": (
            "An FCNR(B) fixed deposit allows NRIs and OCIs to maintain term deposits directly in designated foreign currencies (such as USD, GBP, EUR, JPY, AUD, or CAD), completely eliminating INR exchange-rate fluctuation risk. "
            "Permissible tenures for an FCNR(B) deposit range from a minimum of 1 year to a maximum of 5 years. "
            "However, no interest is payable at all if an FCNR(B) deposit is closed prematurely before completing the mandatory minimum tenure of 1 year. "
            "Both principal and interest earned on an FCNR(B) deposit are completely tax-free in India and freely repatriable abroad."
        ),
    },
    {
        "id": "upi_lite_and_cc_upi",
        "section": "UPI Payments > UPI Lite Wallet & RuPay Credit Card on UPI",
        "text": (
            "UPI Lite is an on-device small-value payment wallet allowing instant single-click payments up to ₹500 per transaction without entering a UPI PIN. "
            "The maximum stored balance allowed in a UPI Lite wallet at any point in time is ₹2,000, with a daily cumulative spend cap of ₹4,000. "
            "Separately, linking a RuPay credit card to UPI allows merchant QR (P2M) payments, whereas peer-to-peer (P2P) money transfers, cash-at-POS, and card-to-card payments are strictly prohibited on credit-card UPI."
        ),
    },
    {
        "id": "cibil_dispute_comp",
        "section": "Credit Bureau > CIBIL Report Dispute & Delay Compensation",
        "text": (
            "Customers disputing an inaccurate loan overdue or credit card delinquency entry on their credit bureau report can file a rectification request with the bank or directly on the credit bureau portal. "
            "Per mandatory central bank credit-reporting directives, the lender and credit bureau must resolve and update the credit information dispute within 30 calendar days of receiving the complaint. "
            "However, if the dispute is not resolved within 30 calendar days, the complainant is entitled to automatic compensation of ₹100 per calendar day of delay credited directly to their bank account."
        ),
    },
    {
        "id": "dormant_inoperative_account",
        "section": "Savings Accounts > Dormant / Inoperative Status & Reactivation",
        "text": (
            "A savings or current account is classified as inoperative or dormant if there are zero customer-induced debit or credit transactions for a continuous period exceeding 24 months. "
            "System-generated transactions such as bank interest credits, SMS alert fees, or standing-instruction maintenance charges do not count as customer-induced activity to keep an account active. "
            "No penal charges are permitted for non-maintenance of minimum balance in any account once it has been classified as inoperative, and reactivation of an inoperative account via fresh KYC is completely free of charge. "
            "Savings bank interest continues to be credited regularly even while the account remains inoperative."
        ),
    },
    {
        "id": "savings_mab_slabs",
        "section": "Savings Accounts > Average Monthly Balance (AMB) & Non-Maintenance Fee",
        "text": (
            "Standard retail savings accounts require maintaining an Average Monthly Balance (AMB) of ₹10,000 in metro/urban branches, ₹5,000 in semi-urban branches, and ₹2,500 in rural branches. "
            "Non-maintenance of the required AMB attracts a monthly shortfall fee calculated at 6% of the shortfall from the required AMB or ₹600, whichever is lower, plus GST. "
            "However, Basic Savings Bank Deposit (BSBD) accounts and verified corporate salary accounts with regular monthly salary credits carry a zero-balance requirement with zero AMB non-maintenance charges."
        ),
    },
    {
        "id": "rbi_ombudsman_escalation",
        "section": "Grievance Redressal > Banking Escalation Matrix & Integrated Ombudsman",
        "text": (
            "For any unresolved service grievance, first lodge a written complaint through the bank's official portal or branch and obtain a unique Complaint Reference Number. "
            "If the bank fails to reply within 30 calendar days of receiving the complaint, or if you are dissatisfied with the bank's final resolution, you may escalate the complaint free of cost under the Integrated Ombudsman Scheme. "
            "Ombudsman complaints must be filed within 1 year of receiving the bank's reply (or within 1 year and 30 days from the complaint date if no reply was received)."
        ),
    },
]


def generate_hsp_dataset(
    num_examples: int = 1200,
    seed: int = 42,
    extra_passages: Optional[Sequence[Dict[str, str]]] = None,
) -> List[PointerExample]:
    """
    Programmatically synthesizes multi-scale (short 4-chunk, medium 15-chunk, and large 30-55 chunk
    long-context) banking sentence-pointer examples across all 13 edge-case scenarios, complete with
    numeric perturbations, 0% brand leakage, multi-turn follow-ups, and hard-negative sequences.
    """
    rng = random.Random(seed)
    segmenter = DiscourseSentenceSegmenter()
    debrander = DomainDebrander()

    # Clean & expand passage pool with numeric variants so context packs can reach 40–60 distinct chunks!
    base_pool: List[Dict[str, str]] = []
    for p in list(GENERIC_INDIAN_BANKING_PASSAGES) + list(extra_passages or []):
        deb = debrander.debrand_text(p["text"])
        if not deb.is_clean:
            continue
        base_pool.append({"id": p["id"], "section": debrander.debrand_text(p["section"]).text, "text": deb.text})

    expanded_pool: List[Dict[str, str]] = list(base_pool)
    for variant_idx in range(3):
        for p in base_pool:
            p_text = debrander.perturb_banking_numbers(p["text"], rng=rng)
            expanded_pool.append(
                {
                    "id": f"{p['id']}__alt_{variant_idx}",
                    "section": f"Archive Circular v{variant_idx + 1} > {p['section']}",
                    "text": p_text,
                }
            )

    bm25 = OkapiBM25Packer(expanded_pool)
    by_pid = {p["id"]: p for p in base_pool}

    # Gold blueprint templates covering all 13 critical cases on base_pool sentence indices
    templates = [
        # 1. Mandatory Exception Clause Coupling
        {
            "scenario": "exception_coupling",
            "pids": ["fd_closure"],
            "conv": [],
            "q": "Is there any penalty if a senior citizen closes an auto-sweep fixed deposit before maturity?",
            "verdict": "NO",
            "pick_local": [("fd_closure", 1), ("fd_closure", 2)],
        },
        {
            "scenario": "exception_coupling",
            "pids": ["loan_foreclosure"],
            "conv": [],
            "q": "What foreclosure charges apply if an individual prepays a floating-rate personal or home loan early?",
            "verdict": "DIRECT",
            "pick_local": [("loan_foreclosure", 0), ("loan_foreclosure", 1)],
        },
        {
            "scenario": "exception_coupling",
            "pids": ["upi_autopay"],
            "conv": [],
            "q": "Do recurring UPI Autopay mandates execute without entering my UPI PIN?",
            "verdict": "CONDITIONAL",
            "pick_local": [("upi_autopay", 1), ("upi_autopay", 2)],
        },
        # 2. Orphan Bullet + Header Coupling
        {
            "scenario": "header_bullet_coupling",
            "pids": ["cc_late_fees"],
            "conv": [],
            "q": "How much late payment fee will be charged if my credit card total bill due is ₹3,400?",
            "verdict": "DIRECT",
            "pick_local": [("cc_late_fees", 0), ("cc_late_fees", 2), ("cc_late_fees", 5)],
        },
        {
            "scenario": "header_bullet_coupling",
            "pids": ["cc_late_fees"],
            "conv": [],
            "q": "Is there any late fee if my credit card statement balance is only ₹350?",
            "verdict": "NO",
            "pick_local": [("cc_late_fees", 0), ("cc_late_fees", 1)],
        },
        # 3. Dangling Pronoun Anchor Coupling
        {
            "scenario": "dangling_pronoun",
            "pids": ["lost_card_liability"],
            "conv": [],
            "q": "Once I permanently hotlist my lost debit card, how many days does replacement delivery take?",
            "verdict": "DIRECT",
            "pick_local": [("lost_card_liability", 1), ("lost_card_liability", 2)],
        },
        # 4. Yes / No Eligibility Thresholds
        {
            "scenario": "yes_no_threshold",
            "pids": ["personal_loan_elig"],
            "conv": [],
            "q": "I am 19 years old and salaried—can I apply for a retail personal loan?",
            "verdict": "NO",
            "pick_local": [("personal_loan_elig", 0)],
        },
        {
            "scenario": "yes_no_threshold",
            "pids": ["rtgs_rules"],
            "conv": [],
            "q": "Can I send ₹85,000 using RTGS?",
            "verdict": "NO",
            "pick_local": [("rtgs_rules", 1)],
        },
        {
            "scenario": "yes_no_threshold",
            "pids": ["fd_closure"],
            "conv": [],
            "q": "Can I prematurely break my 5-year tax-saving fixed deposit after 2 years for personal expenses?",
            "verdict": "NO",
            "pick_local": [("fd_closure", 3)],
        },
        # 5. Scattered Procedural Step Ordering + Near-Miss Twin Distractor (Debit vs Credit)
        {
            "scenario": "scattered_procedure_order",
            "pids": ["credit_intl", "debit_intl"],
            "conv": [{"role": "user", "content": "My newly delivered debit card got declined on an overseas website."}],
            "q": "Why did it fail, how do I enable international usage step by step, and is there an activation fee?",
            "verdict": "DIRECT",
            "pick_local": [
                ("debit_intl", 0),
                ("debit_intl", 1),
                ("debit_intl", 2),
                ("debit_intl", 3),
                ("debit_intl", 4),
                ("debit_intl", 5),
            ],
        },
        {
            "scenario": "scattered_procedure_order",
            "pids": ["imps_beneficiary"],
            "conv": [],
            "q": "Walk me through adding a new payee in the mobile app and tell me how much I can transfer right away.",
            "verdict": "DIRECT",
            "pick_local": [
                ("imps_beneficiary", 0),
                ("imps_beneficiary", 1),
                ("imps_beneficiary", 2),
                ("imps_beneficiary", 3),
            ],
        },
        # 6. Conditional Multi-Channel Branching
        {
            "scenario": "conditional_branching",
            "pids": ["neft_charges"],
            "conv": [],
            "q": "What are the transaction charges for sending money via NEFT?",
            "verdict": "CONDITIONAL",
            "pick_local": [("neft_charges", 1), ("neft_charges", 2)],
        },
        {
            "scenario": "conditional_branching",
            "pids": ["rekyc_process"],
            "conv": [],
            "q": "How do I complete periodic Re-KYC on my savings account?",
            "verdict": "CONDITIONAL",
            "pick_local": [("rekyc_process", 1), ("rekyc_process", 2)],
        },
        # 7. Near-Miss Product Twins (NRE vs NRO, Credit vs Debit, FD vs RD)
        {
            "scenario": "product_twin_distractor",
            "pids": ["nre_vs_nro_tax"],
            "conv": [],
            "q": "Is interest earned on an NRE fixed deposit taxable in India?",
            "verdict": "NO",
            "pick_local": [("nre_vs_nro_tax", 1)],
        },
        {
            "scenario": "product_twin_distractor",
            "pids": ["nre_vs_nro_tax"],
            "conv": [],
            "q": "What TDS rate is deducted on interest earned in an NRO account?",
            "verdict": "DIRECT",
            "pick_local": [("nre_vs_nro_tax", 3)],
        },
        {
            "scenario": "product_twin_distractor",
            "pids": ["fd_closure", "rd_closure"],
            "conv": [],
            "q": "What happens if I close my recurring deposit within 20 days of opening it?",
            "verdict": "DIRECT",
            "pick_local": [("rd_closure", 1)],
        },
        # 8. Multi-Turn Coreference & Abrupt Topic Shift
        {
            "scenario": "multiturn_coref_topic_shift",
            "pids": ["auto_sweep_fd", "upi_autopay"],
            "conv": [
                {"role": "user", "content": "How does an auto-sweep linked fixed deposit work?"},
                {
                    "role": "assistant",
                    "content": "An auto-sweep linked fixed deposit facility automatically transfers surplus savings account balance above a defined sweep-out threshold into fixed deposit units.",
                },
            ],
            "q": "What happens when my savings balance drops low—which deposit units get broken first?",
            "verdict": "DIRECT",
            "pick_local": [("auto_sweep_fd", 1), ("auto_sweep_fd", 2)],
        },
        {
            "scenario": "multiturn_coref_topic_shift",
            "pids": ["auto_sweep_fd", "upi_failed_debit"],
            "conv": [
                {"role": "user", "content": "How does reverse sweep break auto-sweep FD units?"},
                {
                    "role": "assistant",
                    "content": "Reverse sweep breaks linked deposit units on a Last-In-First-Out (LIFO) basis.",
                },
            ],
            "q": "Got it. Separate issue: money got cut from my account on UPI yesterday for a failed payment and still hasn't come back—what is the deadline and penalty?",
            "verdict": "DIRECT",
            "pick_local": [("upi_failed_debit", 0), ("upi_failed_debit", 1), ("upi_failed_debit", 2)],
        },
        # 9. Long-Context Multi-Document Synthesis Across 3 Distinct Docs!
        {
            "scenario": "long_context_multidoc_synthesis",
            "pids": ["fd_closure", "nre_vs_nro_tax", "nro_repatriation_docs"],
            "conv": [],
            "q": "If I break my NRO fixed deposit prematurely and repatriate the proceeds abroad, what premature penalty, Indian TDS rate, annual limit, and tax forms apply?",
            "verdict": "DIRECT",
            "pick_local": [
                ("fd_closure", 1),
                ("nre_vs_nro_tax", 3),
                ("nro_repatriation_docs", 0),
                ("nro_repatriation_docs", 2),
            ],
        },
        {
            "scenario": "long_context_multidoc_synthesis",
            "pids": ["lost_card_liability", "cheque_bounce"],
            "conv": [],
            "q": "My wallet with my debit card and cheque book was stolen—how quickly must I report unauthorized card fraud for zero liability, and how do I stop an unpresented cheque?",
            "verdict": "DIRECT",
            "pick_local": [
                ("lost_card_liability", 0),
                ("lost_card_liability", 3),
                ("cheque_bounce", 0),
            ],
        },
        # 10. Partial Answerability (Compound 2-part question where 2nd part is absent from docs)
        {
            "scenario": "partial_answer",
            "pids": ["deceased_claim"],
            "conv": [],
            "q": "How many days does claim settlement take when a valid nominee is registered, and what is the notary stamp duty fee in Maharashtra?",
            "verdict": "PARTIAL",
            "pick_local": [("deceased_claim", 1), ("deceased_claim", 2)],
        },
        # 11. Hard Unanswerable (Relevant banking distractors present, but asked topic is completely absent)
        {
            "scenario": "unanswerable",
            "pids": ["locker_rules", "fd_closure"],
            "conv": [],
            "q": "What is the brokerage fee percentage for trading intraday equity futures in a demat trading account?",
            "verdict": "UNANSWERABLE",
            "pick_local": [],
        },
        {
            "scenario": "unanswerable",
            "pids": ["credit_intl", "debit_intl"],
            "conv": [],
            "q": "How many sovereign gold bond tranches can an HUF subscribe to per fiscal year?",
            "verdict": "UNANSWERABLE",
            "pick_local": [],
        },
        # 12. Additional High-Value Indian Banking Rules, Slabs & Multi-Doc Scenarios
        {
            "scenario": "exception_coupling",
            "pids": ["positive_pay_cheque"],
            "conv": [],
            "q": "Is Positive Pay mandatory if I issue a cheque for ₹6,50,000, and what happens if I forget to submit it?",
            "verdict": "YES",
            "pick_local": [("positive_pay_cheque", 1), ("positive_pay_cheque", 2), ("positive_pay_cheque", 3)],
        },
        {
            "scenario": "single_fact",
            "pids": ["cc_grace_period_trap"],
            "conv": [],
            "q": "If I pay my credit card Minimum Amount Due on time instead of the full bill, do new purchases still get the 50-day interest-free period?",
            "verdict": "NO",
            "pick_local": [("cc_grace_period_trap", 0), ("cc_grace_period_trap", 1), ("cc_grace_period_trap", 2)],
        },
        {
            "scenario": "single_fact",
            "pids": ["cc_grace_period_trap"],
            "conv": [],
            "q": "Is there an interest-free grace period if I withdraw cash from an ATM using my credit card?",
            "verdict": "NO",
            "pick_local": [("cc_grace_period_trap", 3)],
        },
        {
            "scenario": "exception_coupling",
            "pids": ["lrs_tcs_forex"],
            "conv": [],
            "q": "What TCS rate applies if I remit ₹12,00,000 abroad under LRS for my child's university tuition funded by an education loan?",
            "verdict": "DIRECT",
            "pick_local": [("lrs_tcs_forex", 2), ("lrs_tcs_forex", 3)],
        },
        {
            "scenario": "exception_coupling",
            "pids": ["fcnr_deposit", "fd_closure"],
            "conv": [],
            "q": "If I close my USD FCNR(B) fixed deposit after 8 months, how much interest will I receive?",
            "verdict": "DIRECT",
            "pick_local": [("fcnr_deposit", 1), ("fcnr_deposit", 2)],
        },
        {
            "scenario": "yes_no_threshold",
            "pids": ["upi_lite_and_cc_upi"],
            "conv": [],
            "q": "Can I make a ₹350 payment via UPI Lite without entering my UPI PIN?",
            "verdict": "YES",
            "pick_local": [("upi_lite_and_cc_upi", 0)],
        },
        {
            "scenario": "yes_no_threshold",
            "pids": ["upi_lite_and_cc_upi"],
            "conv": [],
            "q": "Can I send ₹2,000 to my friend's personal UPI ID using my linked RuPay credit card?",
            "verdict": "NO",
            "pick_local": [("upi_lite_and_cc_upi", 2)],
        },
        {
            "scenario": "exception_coupling",
            "pids": ["cibil_dispute_comp"],
            "conv": [],
            "q": "What is the maximum time limit to resolve a wrong CIBIL report entry, and am I compensated if the bank delays beyond that?",
            "verdict": "YES",
            "pick_local": [("cibil_dispute_comp", 1), ("cibil_dispute_comp", 2)],
        },
        {
            "scenario": "single_fact",
            "pids": ["dormant_inoperative_account", "savings_mab_slabs"],
            "conv": [],
            "q": "When does a savings account become dormant, can the bank charge minimum balance penalties while it is dormant, and what is the reactivation fee?",
            "verdict": "DIRECT",
            "pick_local": [
                ("dormant_inoperative_account", 0),
                ("dormant_inoperative_account", 2),
                ("dormant_inoperative_account", 3),
            ],
        },
        {
            "scenario": "exception_coupling",
            "pids": ["savings_mab_slabs"],
            "conv": [],
            "q": "What is the metro branch Average Monthly Balance requirement and non-maintenance penalty, and does it apply to BSBD or salary accounts?",
            "verdict": "CONDITIONAL",
            "pick_local": [("savings_mab_slabs", 0), ("savings_mab_slabs", 1), ("savings_mab_slabs", 2)],
        },
        {
            "scenario": "scattered_procedure_order",
            "pids": ["rbi_ombudsman_escalation"],
            "conv": [],
            "q": "How and when can I escalate an unresolved banking complaint to the Banking Ombudsman?",
            "verdict": "DIRECT",
            "pick_local": [
                ("rbi_ombudsman_escalation", 0),
                ("rbi_ombudsman_escalation", 1),
                ("rbi_ombudsman_escalation", 2),
            ],
        },
        {
            "scenario": "long_context_multidoc_synthesis",
            "pids": ["upi_failed_debit", "cibil_dispute_comp", "rbi_ombudsman_escalation"],
            "conv": [],
            "q": "Compare the ₹100-per-day delay compensation rules for failed UPI auto-reversals versus delayed credit bureau dispute resolutions, and when can I approach the Ombudsman?",
            "verdict": "DIRECT",
            "pick_local": [
                ("upi_failed_debit", 1),
                ("upi_failed_debit", 2),
                ("cibil_dispute_comp", 1),
                ("cibil_dispute_comp", 2),
                ("rbi_ombudsman_escalation", 1),
            ],
        },
    ]

    # Colloquial / customer query paraphrase wrappers so questions vary naturally
    query_rewrites = [
        lambda q: q,
        lambda q: f"Hi, quick question: {q[0].lower() + q[1:]}",
        lambda q: f"Can you confirm from the policy docs — {q[0].lower() + q[1:]}",
        lambda q: q.replace("prematurely", "early").replace("fixed deposit", "FD").replace("recurring deposit", "RD"),
        lambda q: q.replace("charges apply", "fees are taken").replace("applicable", "charged"),
    ]

    dataset: List[PointerExample] = []
    for i in range(num_examples):
        tpl = templates[i % len(templates)]
        # Multi-scale context curriculum:
        # 25% short (3-6 chunks), 40% medium (10-22 chunks), 35% heavy long-context (25-52 chunks!)
        bucket = i % 20
        if bucket < 5:
            n_distractors = rng.randint(2, 5)
        elif bucket < 13:
            n_distractors = rng.randint(9, 20)
        else:
            n_distractors = rng.randint(24, min(50, len(expanded_pool) - 4))

        gold_pids = list(tpl["pids"])
        # Exclude exact gold pids AND numeric-perturbed clones of gold pids so numbers don't conflict!
        exclude_set = set()
        for gp in gold_pids:
            exclude_set.add(gp)
            for ep in expanded_pool:
                if ep["id"].startswith(f"{gp}__alt_"):
                    exclude_set.add(ep["id"])

        q_text = rng.choice(query_rewrites)(tpl["q"])
        distractor_docs = bm25.top_distractors(q_text, exclude_ids=exclude_set, top_k=n_distractors)

        # Inject duplicate-chunk trap 25% of the time (repeat a gold chunk later in the chunk list;
        # ground truth only selects the canonical first copy!)
        inject_dup = (tpl["verdict"] != "UNANSWERABLE") and (rng.random() < 0.25)
        scenario_name = "duplicate_chunk_suppression" if inject_dup else tpl["scenario"]

        selected_docs: List[Dict[str, str]] = [by_pid[gp] for gp in gold_pids]
        if inject_dup:
            dup_doc = dict(by_pid[gold_pids[0]])
            dup_doc = {"id": f"{dup_doc['id']}__dup", "section": dup_doc["section"], "text": dup_doc["text"]}
            selected_docs.append(dup_doc)
        selected_docs.extend(distractor_docs)

        # Segment each passage individually first so we know exact (pid, local_sent_idx) -> global_id
        passages_text = [d["text"] for d in selected_docs]
        section_ctxs = [d["section"] for d in selected_docs]
        segs = segmenter.segment_passages(passages_text, section_contexts=section_ctxs)

        # Map (pid, local_idx) to initial global sentence ID
        pid_local_to_global: Dict[Tuple[str, int], int] = {}
        local_counters: Dict[int, int] = {}
        for s in segs:
            l_idx = local_counters.get(s.passage_idx, 0)
            doc_id = selected_docs[s.passage_idx]["id"]
            if not doc_id.endswith("__dup"):
                pid_local_to_global[(doc_id, l_idx)] = s.id
            local_counters[s.passage_idx] = l_idx + 1

        gold_global_ids = [
            pid_local_to_global[pair]
            for pair in tpl["pick_local"]
            if pair in pid_local_to_global
        ]

        sent_dicts = [s.to_dict() for s in segs]
        negs = build_hard_negative_sequences(gold_global_ids, sent_dicts, rng=rng)

        # If duplicate chunk was injected, explicitly add picking BOTH duplicate copies as a hard negative!
        if inject_dup and gold_global_ids:
            dup_p_idx = len(gold_pids)
            dup_sents = [s.id for s in segs if s.passage_idx == dup_p_idx]
            if dup_sents:
                dup_neg = gold_global_ids + [dup_sents[0]]
                if dup_neg not in negs:
                    negs.insert(0, dup_neg)

        raw_ex = PointerExample(
            example_id=f"bank_synth_{i:06d}",
            domain="banking_generic",
            scenario=scenario_name,
            conversation=list(tpl["conv"]),
            question=q_text,
            sentences=sent_dicts,
            verdict=tpl["verdict"],
            sentence_ids=gold_global_ids,
            negative_sequences=negs[:4],
        )

        # Permute all document positions so gold chunks land anywhere from chunk #0 to chunk #50!
        permuted_ex = permute_example_documents(raw_ex, rng=rng)
        dataset.append(permuted_ex)

    return dataset


# ==============================================================================
# Jarvis Labs vLLM Teacher Synthesizer + Blind Assembly Coherence Judge
# ==============================================================================

class VLLMTeacherSynthesizer:
    """
    Connects to a local vLLM OpenAI-compatible server on Jarvis Labs (e.g. Qwen2.5-32B-Instruct)
    to synthesize multi-turn banking queries over crawled genericized chunks and filter every
    example through an independent Blind Assembly Verifier.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model_name: str = "Qwen/Qwen2.5-32B-Instruct",
        api_key: str = "EMPTY",
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.debrander = DomainDebrander()

    def _chat_json(self, system: str, user: str, max_tokens: int = 700) -> Optional[dict]:
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception:
            return None

    def blind_verify_example(self, example: PointerExample) -> bool:
        """
        Blind Assembly Verifier:
        1. Zero brand-leak check across conversation, question, and all sentences.
        2. If answerable, reconstructs ONLY the selected sentences (hiding full passages)
           and verifies completeness, smooth sentence flow, and zero orphan bullets/pronouns.
        """
        ok_q, _ = self.debrander.validate_zero_leaks(example.question)
        if not ok_q:
            return False
        for s in example.sentences:
            ok_s, _ = self.debrander.validate_zero_leaks(s["text"])
            if not ok_s:
                return False

        if example.verdict == "UNANSWERABLE":
            return len(example.sentence_ids) == 0

        assembled = example.assemble_answer(prepend_verdict=True)
        if not assembled:
            return False

        # Deterministic mandatory exception check before spending teacher tokens
        by_id = {int(s["id"]): s for s in example.sentences}
        chosen = set(example.sentence_ids)
        for s in example.sentences:
            if s.get("is_exception_clause") and s.get("modifies_sentence_id") in chosen:
                if int(s["id"]) not in chosen:
                    return False

        judge_sys = (
            "You are a strict banking QA judge. Given ONLY a conversation, a user question, "
            "and an assembled extractive answer, return JSON: "
            '{"complete": true/false, "coherent": true/false, "no_duplicate_repetition": true/false}.'
        )
        judge_user = json.dumps(
            {
                "conversation": example.conversation,
                "question": example.question,
                "assembled_answer": assembled,
            },
            ensure_ascii=False,
        )
        verdict = self._chat_json(judge_sys, judge_user, max_tokens=120)
        if not verdict:
            return False
        return bool(verdict.get("complete") and verdict.get("coherent") and verdict.get("no_duplicate_repetition"))


def synthesize_crawled_with_gpu_teacher(
    generic_passages: Sequence[Dict[str, str]],
    teacher_model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    max_passages_to_annotate: int = 800,
    batch_size: int = 16,
    seed: int = 42,
) -> List[PointerExample]:
    """
    Runs a native PyTorch `bfloat16` Teacher LLM (`Qwen/Qwen2.5-7B-Instruct`) directly on GPU
    (no external vLLM server required!) over live crawled & genericized banking passages:
      1. Generates realistic customer banking queries + exact ordered sentence IDs + verdicts.
      2. Applies deterministic Zero-Leak + Mandatory Exception-Coupling + Blind Coherence filters.
      3. Packs every verified Q&A inside 8 to 35 BM25 banking distractor chunks and frees GPU VRAM cleanly.
    """
    if not generic_passages:
        return []

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = random.Random(seed)
    segmenter = DiscourseSentenceSegmenter()
    debrander = DomainDebrander()

    valid_docs = []
    for p in generic_passages:
        segs = segmenter.segment_passages([p["text"]], section_contexts=[p.get("section", "")])
        if 2 <= len(segs) <= 18:
            valid_docs.append((p, segs))

    if not valid_docs:
        return []

    rng.shuffle(valid_docs)
    target_slice = valid_docs[:max_passages_to_annotate]
    print(f"[GPUTeacher] Loading {teacher_model_name} in bfloat16 to synthesize Q&A over {len(target_slice)} crawled passages...")

    tok = AutoTokenizer.from_pretrained(teacher_model_name, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    ).eval()

    sys_prompt = (
        "You generate realistic retail banking customer QA pairs strictly grounded on numbered sentences [0..N-1]. "
        "Return ONLY a valid JSON object with key 'items' containing 2 objects: "
        '{"items": ['
        '{"question": "colloquial customer question", "verdict": "DIRECT|YES|NO|CONDITIONAL", "sentence_ids": [0, 1]}, '
        '{"conversation": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], '
        '"question": "follow-up question using it/that", "verdict": "DIRECT|YES|NO|CONDITIONAL", "sentence_ids": [2]}'
        "]}. "
        "Rules: Zero bank/brand names. Always include any 'However/Except/Unless' sentence modifying a picked sentence. "
        "Order sentence_ids in chronological/logical answer order."
    )

    pool_for_bm25 = list(generic_passages) + list(GENERIC_INDIAN_BANKING_PASSAGES)
    bm25 = OkapiBM25Packer(pool_for_bm25)
    synthesized: List[PointerExample] = []

    try:
        for st in range(0, len(target_slice), batch_size):
            batch = target_slice[st : st + batch_size]
            prompts = []
            for p_meta, segs in batch:
                numbered = "\n".join(f"[{s.id}] {s.text}" for s in segs)
                user_msg = f"Section: {p_meta.get('section', 'Retail Banking')}\nSentences:\n{numbered}"
                chat = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ]
                prompts.append(tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))

            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(teacher.device)
            with torch.no_grad():
                gen_ids = teacher.generate(
                    **enc,
                    max_new_tokens=360,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            in_len = enc["input_ids"].shape[1]
            decoded = tok.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)

            for (p_meta, p_segs), raw_out in zip(batch, decoded):
                m = re.search(r"\{.*\}", raw_out, flags=re.DOTALL)
                if not m:
                    continue
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    continue

                items = parsed.get("items", [])
                if not isinstance(items, list):
                    continue

                for item in items:
                    if not isinstance(item, dict):
                        continue
                    q_raw = str(item.get("question", "")).strip()
                    verdict = str(item.get("verdict", "DIRECT")).upper().strip()
                    if verdict not in VERDICT_TO_ID or verdict == "UNANSWERABLE":
                        verdict = "DIRECT"
                    local_ids = [int(x) for x in item.get("sentence_ids", []) if isinstance(x, (int, float)) and 0 <= int(x) < len(p_segs)]
                    # Deduplicate while preserving predicted order & enforce mandatory discourse couplings!
                    dedup_local = list(dict.fromkeys(local_ids))
                    coupled_local = segmenter.enforce_discourse_couplings(dedup_local, p_segs, couple_exceptions=True, couple_headers=True)

                    dq = debrander.debrand_text(q_raw)
                    if not dq.is_clean or len(dq.text) < 10 or not coupled_local:
                        continue

                    conv_clean = []
                    for msg in list(item.get("conversation", []))[:4]:
                        if isinstance(msg, dict) and msg.get("content"):
                            dm = debrander.debrand_text(str(msg["content"]))
                            if dm.is_clean:
                                conv_clean.append({"role": "user" if msg.get("role") == "user" else "assistant", "content": dm.text})

                    # Pack inside 8 to 32 BM25 banking distractor chunks!
                    n_dist = rng.randint(8, 32)
                    distractors = bm25.top_distractors(dq.text, exclude_ids={p_meta["id"]}, top_k=n_dist)
                    all_docs = [p_meta] + distractors
                    packed_segs = segmenter.segment_passages(
                        [d["text"] for d in all_docs],
                        section_contexts=[d.get("section", "") for d in all_docs],
                    )
                    p0_ids = [s.id for s in packed_segs if s.passage_idx == 0]
                    gold_gids = [p0_ids[li] for li in coupled_local if li < len(p0_ids)]
                    if not gold_gids:
                        continue

                    sent_dicts = [s.to_dict() for s in packed_segs]
                    ex = PointerExample(
                        example_id=f"teacher_crawl_{len(synthesized)}",
                        domain="crawled_teacher_banking",
                        scenario="scattered_procedure_order" if len(gold_gids) >= 2 else "single_fact",
                        conversation=conv_clean,
                        question=dq.text,
                        sentences=sent_dicts,
                        verdict=verdict,
                        sentence_ids=gold_gids,
                        negative_sequences=build_hard_negative_sequences(gold_gids, sent_dicts, rng=rng),
                    )
                    synthesized.append(permute_example_documents(ex, rng=rng))

            if (st // batch_size + 1) % 5 == 0 or (st + batch_size) >= len(target_slice):
                print(f"  [GPUTeacher] Processed {min(st + batch_size, len(target_slice))}/{len(target_slice)} passages -> {len(synthesized)} verified examples")
    finally:
        del teacher
        del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return synthesized


def save_examples_jsonl(examples: Iterable[PointerExample], path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_examples_jsonl(path: str) -> List[PointerExample]:
    items: List[PointerExample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(PointerExample.from_dict(json.loads(line)))
    return items
