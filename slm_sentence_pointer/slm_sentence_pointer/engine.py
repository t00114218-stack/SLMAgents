"""
Pure-CPU RAG & Reranker Replacement Runtime (`SLMSentencePointer`) powered by `HSPNet`.

Replaces the traditional 4-part RAG stack (Embedding Model + Vector DB + Cross-Encoder Reranker + Generative LLM)
with a single ~40-65 MB INT8 ONNX Hierarchical Sentence-Pointer Network (`HSPNet`) running on standard CPUs via
`onnxruntime` (`CPUExecutionProvider`) + Rust `tokenizers` + `numpy` (zero PyTorch dependency at inference!).
"""

from __future__ import annotations

import json
import os
import re
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import yaml

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

from .domain_features import (
    compute_sentence_numeric_match_id,
    extract_typed_values,
    prefilter_massive_corpus_sentences,
)
from .dataset_builder import ID_TO_VERDICT
from .model import JOINER_TOKENS, sentence_discourse_role_id
from .segmenter import DiscourseSentenceSegmenter, html_to_structured_blocks
from .span_extractor import (
    SentenceSpanPortion,
    char_span_to_word_offsets,
    decode_best_token_span,
    extract_answer_span_offsets,
    weave_grammatical_answer,
)


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=axis, keepdims=True), 1e-12)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def load_config() -> tuple[dict, str]:
    config_paths = [
        os.environ.get("SLM_SENTENCE_POINTER_CONFIG"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"),
        "./config.yaml",
    ]
    for path in config_paths:
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}, os.path.abspath(path)
    return {}, ""


class SLMSentencePointer:
    """
    Single-model Pure-CPU replacement for Traditional RAG, Embeddings & Cross-Encoder Rerankers (`HSPNet`).

    Pass raw banking documents, HTML/Markdown chunks, or pre-segmented sentences of arbitrary context length
    (32K-250K+ tokens, 50-200+ chunks) plus a user question / multi-turn conversation:
      - `predict(...)`     -> `{"verdict", "sentence_ids", "selected_sentences", "answer", "confidence"}`
      - `predict_ids(...)` -> `List[int]` (ordered sentence IDs in exact logical answer order)
      - `answer(...)`      -> Drop-in `SLMRag.answer(...)` replacement returning 100% grounded prose
      - `rank(...)`        -> Drop-in Cross-Encoder Reranker replacement returning scored chunks/sentences
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_threads: Optional[int] = None,
        max_neural_sentences: int = 18,
        dedup_cosine_threshold: float = 0.94,
        enforce_safety_couplings: bool = True,
        default_mode: str = "offset",
    ):
        self.cfg_yaml, _ = load_config()
        self.n_threads = n_threads or int(os.environ.get("SLM_N_THREADS", min(4, max(2, os.cpu_count() or 4))))
        self.max_neural_sentences = max_neural_sentences
        self.dedup_cosine_threshold = dedup_cosine_threshold
        self.enforce_safety_couplings = enforce_safety_couplings
        self.default_mode = "sentence" if str(default_mode).lower().startswith("sent") else "offset"

        self.segmenter = DiscourseSentenceSegmenter()
        self.model_dir = self._resolve_model_dir(model_path)
        self.pointer_cfg: Dict[str, object] = {
            "max_window_tokens": 512,
            "max_intra_doc_positions": 64,
            "max_candidates_m": 96,
            "max_pick_steps": 16,
        }

        self.tokenizer: Optional[Tokenizer] = None
        self.sess_l1 = None
        self.sess_l2 = None
        self.sess_l3 = None
        self.sess_l4 = None
        self.cls_id = 101
        self.sep_id = 102
        self.pad_id = 0

        self._load_onnx_bundle()

    def _resolve_model_dir(self, explicit_path: Optional[str]) -> Optional[str]:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        yaml_rel = self.cfg_yaml.get("models", {}).get("sentence_pointer", {}).get("path")
        candidates = [
            explicit_path,
            os.environ.get("SLM_SENTENCE_POINTER_MODEL_DIR"),
            os.path.join(repo_root, "models", "slm-hsp-nano-onnx"),
            "./models/slm-hsp-nano-onnx",
            "../models/slm-hsp-nano-onnx",
            yaml_rel,
        ]
        for p in candidates:
            if p and os.path.exists(p):
                return os.path.abspath(p)
        return os.path.abspath(explicit_path) if explicit_path else None

    def _load_onnx_bundle(self) -> None:
        if ort is None or Tokenizer is None or not self.model_dir or not os.path.exists(self.model_dir):
            return

        cfg_file = os.path.join(self.model_dir, "pointer_config.json")
        if os.path.exists(cfg_file):
            with open(cfg_file, "r", encoding="utf-8") as f:
                self.pointer_cfg.update(json.load(f))

        tok_file = os.path.join(self.model_dir, "tokenizer.json")
        if os.path.exists(tok_file):
            self.tokenizer = Tokenizer.from_file(tok_file)
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()
            # Resolve special token IDs from tokenizer.json
            for tok_str, attr, default in [("[CLS]", "cls_id", 101), ("[SEP]", "sep_id", 102), ("[PAD]", "pad_id", 0)]:
                tid = self.tokenizer.token_to_id(tok_str)
                setattr(self, attr, int(tid) if tid is not None else default)

        def _pick_graph(stem: str) -> Optional[str]:
            for suffix in ("_int8.onnx", ".onnx"):
                fp = os.path.join(self.model_dir, f"{stem}{suffix}")
                if os.path.exists(fp):
                    return fp
            return None

        l1_p = _pick_graph("level1_window_encoder")
        l2_p = _pick_graph("level2_global_graph")
        l3_p = _pick_graph("level3_pointer_decoder")
        l4_p = _pick_graph("level4_word_offset_span")
        if not (l1_p and l2_p and l3_p and self.tokenizer is not None):
            return

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = self.n_threads
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]

        self.sess_l1 = ort.InferenceSession(l1_p, opts, providers=providers)
        self.sess_l2 = ort.InferenceSession(l2_p, opts, providers=providers)
        self.sess_l3 = ort.InferenceSession(l3_p, opts, providers=providers)
        if l4_p and os.path.exists(l4_p):
            self.sess_l4 = ort.InferenceSession(l4_p, opts, providers=providers)

    @property
    def is_ready(self) -> bool:
        return all(x is not None for x in (self.tokenizer, self.sess_l1, self.sess_l2, self.sess_l3))

    def prepare_sentences(
        self,
        chunks: Optional[Sequence[str]] = None,
        documents: Optional[Sequence[str]] = None,
        full_document: Optional[str] = None,
        sentences: Optional[Sequence[Union[str, Dict]]] = None,
        section_contexts: Optional[Sequence[str]] = None,
    ) -> List[Dict]:
        """
        Normalizes any input format (raw documents, HTML/tables, RAG chunks, or pre-split sentences)
        into globally indexed sentence dicts `[0..K-1]` with discourse & provenance metadata.
        """
        if sentences is not None:
            normalized: List[Dict] = []
            for idx, item in enumerate(sentences):
                if isinstance(item, dict):
                    d = dict(item)
                    d.setdefault("id", idx)
                    d.setdefault("passage_idx", 0)
                    normalized.append(d)
                else:
                    normalized.append({"id": idx, "text": str(item), "passage_idx": 0})
            return DiscourseSentenceSegmenter.annotate_sentence_dicts(normalized)

        raw_blocks: List[str] = []
        raw_secs: List[str] = list(section_contexts or [])

        if full_document:
            if "<table" in full_document.lower() or "<html" in full_document.lower():
                for sec, blk in html_to_structured_blocks(full_document):
                    raw_blocks.append(blk)
                    raw_secs.append(sec)
            else:
                # Split large raw document on blank lines into logical chunks
                paras = [p.strip() for p in re.split(r"\n\s*\n", full_document) if p.strip()]
                raw_blocks.extend(paras)

        for src_list in (documents, chunks):
            if src_list:
                for item in src_list:
                    if "<table" in item.lower() or "<div" in item.lower():
                        for sec, blk in html_to_structured_blocks(item):
                            raw_blocks.append(blk)
                            raw_secs.append(sec)
                    else:
                        raw_blocks.append(item)

        segs = self.segmenter.segment_passages(raw_blocks, section_contexts=raw_secs if raw_secs else None)
        return [s.to_dict() for s in segs]

    @staticmethod
    def _parse_system_directives(sys_text: str, default_max_steps: int, default_safety: bool) -> Dict[str, object]:
        low = (sys_text or "").lower()
        max_steps = default_max_steps
        m_num = re.search(r"(?:max(?:imum)?|at\s+most|top|limit\s+to)\s+(\d{1,2})\s+sentences?", low)
        if m_num:
            max_steps = max(1, min(default_max_steps, int(m_num.group(1))))
        elif re.search(r"\b(?:one|1|single)\s+sentence\b", low):
            max_steps = 1
        elif re.search(r"\b(?:brief|concise|short\s+summary|tldr)\b", low):
            max_steps = min(max_steps, 2)

        fmt = "paragraph"
        if re.search(r"\b(?:bullet|bullets|bulleted)\b", low):
            fmt = "bullets"
        elif re.search(r"\b(?:numbered\s+list|numbered\s+steps)\b", low):
            fmt = "numbered"

        safety = default_safety or bool(
            re.search(r"\b(?:include\s+all\s+exceptions|strict\s+compliance|mandatory\s+exceptions|include\s+notes)\b", low)
        )
        return {"max_steps": max_steps, "format": fmt, "safety": safety}

    def _pack_numpy_windows(
        self,
        question: str,
        sentences: Sequence[Dict],
        conversation: Optional[Sequence[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        max_win = int(self.pointer_cfg["max_window_tokens"])
        max_pos = int(self.pointer_cfg["max_intra_doc_positions"])

        sys_parts: List[str] = []
        if system_prompt and system_prompt.strip():
            sys_parts.append(system_prompt.strip())

        conv_parts: List[str] = []
        for msg in list(conversation or [])[-6:]:
            raw_role = str(msg.get("role", "user")).lower()
            txt = str(msg.get("content", "")).strip()
            if not txt:
                continue
            if raw_role == "system":
                sys_parts.append(txt)
            else:
                role = "User" if raw_role == "user" else "Assistant"
                conv_parts.append(f"{role}: {txt}")

        prefix_segments: List[str] = []
        if sys_parts:
            prefix_segments.append("System: " + " ".join(sys_parts))
        if conv_parts:
            prefix_segments.extend(conv_parts)
        prefix_segments.append(f"Question: {question.strip()}")
        query_str = " | ".join(prefix_segments)

        max_q_budget = max(64, min(192, max_win // 3))
        q_ids = self.tokenizer.encode(query_str, add_special_tokens=False).ids[:max_q_budget]
        prefix_ids = [self.cls_id] + list(q_ids) + [self.sep_id]
        sent_budget = max(64, max_win - len(prefix_ids) - 1)

        windows_ids: List[List[int]] = []
        sent_win_idx: List[int] = []
        sent_spans: List[tuple[int, int]] = []
        sent_tok_char_offsets: List[List[tuple[int, int]]] = []
        role_ids: List[int] = []
        intra_pos_ids: List[int] = []
        num_match_ids: List[int] = []
        passage_ids: List[int] = []

        combined_num_context = (" ".join(sys_parts) + " " + question).strip()
        query_num_vals = extract_typed_values(combined_num_context)
        cur_win = list(prefix_ids)
        cur_p_idx: Optional[int] = None
        local_pos = 0

        max_sent_tok_cap = min(84, sent_budget)
        base_win_cap = int(self.pointer_cfg.get("max_inference_windows", 1))
        max_windows_cap = max(base_win_cap, 2) if len(sentences) >= 22 else base_win_cap

        for s in sentences:
            p_idx = int(s.get("passage_idx", 0))
            local_pos = 0 if (cur_p_idx is None or p_idx != cur_p_idx) else (local_pos + 1)

            s_str = str(s.get("text", ""))
            enc = self.tokenizer.encode(s_str, add_special_tokens=False)
            s_toks = list(enc.ids)
            s_offs = list(enc.offsets)
            if not s_toks:
                s_toks = [self.sep_id]
                s_offs = [(0, len(s_str))]
            if len(s_toks) > max_sent_tok_cap:
                s_toks = s_toks[:max_sent_tok_cap]
                s_offs = s_offs[:max_sent_tok_cap]

            # Pack windows tightly up to 100% capacity at inference to minimize transformer window count & padding
            if len(cur_win) + len(s_toks) + 1 > max_win:
                if len(windows_ids) + 1 >= max_windows_cap:
                    break
                cur_win.append(self.sep_id)
                windows_ids.append(cur_win)
                cur_win = list(prefix_ids)

            st = len(cur_win)
            cur_win.extend(s_toks)
            en = len(cur_win)

            sent_win_idx.append(len(windows_ids))
            sent_spans.append((st, en))
            sent_tok_char_offsets.append(s_offs)
            role_ids.append(sentence_discourse_role_id(s))
            intra_pos_ids.append(min(local_pos, max_pos - 1))
            num_match_ids.append(compute_sentence_numeric_match_id(query_num_vals, str(s.get("text", ""))))
            passage_ids.append(p_idx)
            cur_p_idx = p_idx

        if len(cur_win) > len(prefix_ids) or not windows_ids:
            cur_win.append(self.sep_id)
            windows_ids.append(cur_win)

        num_w = len(windows_ids)
        max_len = min(max_win, max(len(w) for w in windows_ids))
        packed_k = len(sent_spans)

        input_ids = np.full((num_w, max_len), self.pad_id, dtype=np.int64)
        attn_mask = np.zeros((num_w, max_len), dtype=np.int64)
        for wi, w_toks in enumerate(windows_ids):
            l = min(len(w_toks), max_len)
            input_ids[wi, :l] = w_toks[:l]
            attn_mask[wi, :l] = 1

        sent_token_mask = np.zeros((max(1, packed_k), max_len), dtype=np.float32)
        for ki, (st, en) in enumerate(sent_spans):
            st_c = min(st, max_len - 1)
            en_c = max(st_c + 1, min(en, max_len))
            sent_token_mask[ki, st_c:en_c] = 1.0

        return {
            "packed_count": packed_k,
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "sent_window_idx": np.array(sent_win_idx, dtype=np.int64),
            "sent_token_mask": sent_token_mask,
            "discourse_role_ids": np.array(role_ids, dtype=np.int64),
            "intra_doc_pos_ids": np.array(intra_pos_ids, dtype=np.int64),
            "numeric_match_ids": np.array(num_match_ids, dtype=np.int64),
            "passage_ids": np.array(passage_ids, dtype=np.int64),
            "sent_spans": sent_spans,
            "sent_tok_char_offsets": sent_tok_char_offsets,
        }

    def _select_top_m_numpy(
        self,
        gate_logits: np.ndarray,
        active_sentences: Sequence[Dict],
        question: str = "",
    ) -> List[int]:
        k_cnt = len(active_sentences)
        if k_cnt == 0:
            return []
        m_cap = int(self.pointer_cfg["max_candidates_m"])
        if k_cnt <= 8:
            return list(range(k_cnt))

        gate_probs = _sigmoid_np(gate_logits)
        max_gp = float(np.max(gate_probs))
        if max_gp < 0.09:
            return []

        min_gp = max(0.09, 0.28 * max_gp)
        ranked = np.argsort(-gate_logits).tolist()
        orig_id_to_local = {int(s["id"]): idx for idx, s in enumerate(active_sentences)}
        exc_for_local: Dict[int, List[int]] = {}
        children_for_local: Dict[int, List[int]] = {}
        by_passage_local: Dict[int, List[int]] = {}
        for idx, s in enumerate(active_sentences):
            by_passage_local.setdefault(int(s.get("passage_idx", 0)), []).append(idx)
            if s.get("is_exception_clause") and s.get("modifies_sentence_id") is not None:
                mod_orig = int(s["modifies_sentence_id"])
                if mod_orig in orig_id_to_local:
                    exc_for_local.setdefault(orig_id_to_local[mod_orig], []).append(idx)
            if s.get("parent_header_id") is not None:
                hdr_orig = int(s["parent_header_id"])
                if hdr_orig in orig_id_to_local:
                    children_for_local.setdefault(orig_id_to_local[hdr_orig], []).append(idx)

        chosen: List[int] = []
        seen: set[int] = set()

        def _lock(local_i: int):
            if 0 <= local_i < k_cnt and local_i not in seen and len(chosen) < m_cap:
                seen.add(local_i)
                chosen.append(local_i)

        q_adj_stems = {
            w[:5]
            for w in re.findall(r"\b[a-z0-9]{4,}\b", (question or "").lower())
            if w not in {"what", "when", "where", "which", "does", "have", "from", "with", "that", "this", "apply", "required", "bank", "commercial"}
        }

        for local_i in ranked:
            if len(chosen) >= m_cap:
                break
            gp = float(gate_probs[local_i])
            s_cur = active_sentences[local_i]
            keep_for_graph = (
                gp >= min_gp
                or not chosen
                or (
                    max_gp >= 0.14
                    and (
                        bool(s_cur.get("_is_subq_top"))
                        or float(s_cur.get("_bm25_rel", 0.0)) >= 0.42
                    )
                )
            )
            if not keep_for_graph:
                continue
            p_cur_id = int(s_cur.get("passage_idx", 0))
            p_hdr = s_cur.get("parent_header_id")
            if p_hdr is not None and int(p_hdr) in orig_id_to_local:
                _lock(orig_id_to_local[int(p_hdr)])
            _lock(local_i)
            # Retain immediate same-passage checklist/rule siblings that cover >=3 query content stems
            if len(q_adj_stems) >= 3:
                for adj_i in (local_i - 1, local_i + 1):
                    if 0 <= adj_i < k_cnt and int(active_sentences[adj_i].get("passage_idx", -1)) == p_cur_id:
                        adj_stems = {w[:5] for w in re.findall(r"\b[a-z0-9]{4,}\b", str(active_sentences[adj_i].get("text", "")).lower())}
                        if len(adj_stems & q_adj_stems) >= 3:
                            _lock(adj_i)
            # Bring coupled child items whenever a list-header sentence is locked into the neural graph
            for cid in children_for_local.get(local_i, []):
                _lock(cid)
            # If a high-confidence checklist intro is selected, keep its same-passage checklist rows together
            txt_low = str(s_cur.get("text", "")).lower()
            if gp >= 0.52 and (
                "following documents" in txt_low
                or "list of documents" in txt_low
                or ("documents required" in txt_low and txt_low.rstrip().endswith(":"))
            ):
                for sib_i in by_passage_local.get(int(s_cur.get("passage_idx", 0)), []):
                    if sib_i >= local_i:
                        _lock(sib_i)
            for eid in exc_for_local.get(local_i, []):
                _lock(eid)

        chosen.sort()
        return chosen

    def predict(
        self,
        question: str,
        chunks: Optional[Sequence[str]] = None,
        documents: Optional[Sequence[str]] = None,
        full_document: Optional[str] = None,
        sentences: Optional[Sequence[Union[str, Dict]]] = None,
        conversation: Optional[Sequence[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        instruction: Optional[str] = None,
        section_contexts: Optional[Sequence[str]] = None,
        prepend_verdict: bool = True,
        mode: Optional[str] = None,
    ) -> Dict[str, object]:
        """
        End-to-end Pure-CPU retrieval, cross-document ranking, sentence selection, logical ordering,
        and switchable dual-mode answer assembly:
          - `mode="offset"` (default): Predicts exact sub-sentence word offsets `[word_start, word_end]`
            (and character offsets `[start_offset, end_offset]`) inside each selected sentence via Level-4
            `WordOffsetSpanPointer` + discourse boundary guards, and forms readable grammatical sentences
            from those word-offset portions.
          - `mode="sentence"`: Orders and outputs the full selected sentences directly.
        """
        if not self.is_ready:
            raise RuntimeError(
                f"SLMSentencePointer (HSPNet) ONNX bundle is not loaded (looked in {self.model_dir}). "
                "Run `train_hsp_jarvislabs.py` or pass explicit `model_path`."
            )

        effective_sys = " ".join(p.strip() for p in (system_prompt or "", instruction or "") if p and p.strip())
        raw_mode = str(mode or "").strip().lower()
        if not raw_mode:
            if "sentence mode" in effective_sys.lower():
                raw_mode = "sentence"
            elif "offset mode" in effective_sys.lower():
                raw_mode = "offset"
            else:
                raw_mode = self.default_mode
        active_mode = "sentence" if raw_mode.startswith("sent") else "offset"
        directives = self._parse_system_directives(
            effective_sys,
            default_max_steps=int(self.pointer_cfg["max_pick_steps"]),
            default_safety=self.enforce_safety_couplings,
        )

        all_sentences = self.prepare_sentences(
            chunks=chunks,
            documents=documents,
            full_document=full_document,
            sentences=sentences,
            section_contexts=section_contexts,
        )
        total_k = len(all_sentences)
        if total_k == 0 or not (question or "").strip():
            return {
                "mode": active_mode,
                "verdict": "UNANSWERABLE",
                "sentence_ids": [],
                "answer_spans": [],
                "selected_sentences": [],
                "answer": "",
                "confidence": 1.0,
                "total_candidate_sentences": 0,
            }

        # Grounded Extractive Entity & Statutory Form/Section Presence Guard:
        # If the user query explicitly conditions on a quoted tier/product/fee identifier or a numbered
        # statutory Form / Section that does not appear anywhere in the candidate pool, abstain rather than
        # substituting values from a neighboring tier or form.
        quoted_entities = [
            m.group(1).strip()
            for m in re.finditer(
                r"(?:^|[\s(\[{])['\"\u2018\u201c]([^\s'\"\u2018\u2019\u201c\u201d][^'\"\u2018\u2019\u201c\u201d]{2,70}?[^\s'\"\u2018\u2019\u201c\u201d])['\"\u2019\u201d](?=$|[\s.,;:?!)\]}])",
                question,
            )
        ]
        form_ids = [
            m.group(1).lower()
            for m in re.finditer(r"\bform\s+(?:no\.?\s*)?(\d+[a-z]*)\b", question, flags=re.IGNORECASE)
        ]
        section_ids = [
            m.group(1).lower()
            for m in re.finditer(r"\bsection\s+(\d+[a-z]*(?:\(\d+\))?)\b", question, flags=re.IGNORECASE)
        ]
        if quoted_entities or form_ids or section_ids:
            pool_norm = re.sub(r"\s+", " ", " ".join(str(s.get("text", "")) for s in all_sentences).lower())
            missing_grounded_id = False
            for q_ent in quoted_entities:
                q_ent_norm = re.sub(r"\s+", " ", q_ent.lower()).strip()
                if len(q_ent_norm) >= 4 and q_ent_norm not in pool_norm:
                    missing_grounded_id = True
                    break
            if not missing_grounded_id:
                for fid in form_ids:
                    if not re.search(rf"\bform\b[^.?!]{{0,55}}\b{re.escape(fid)}\b", pool_norm):
                        missing_grounded_id = True
                        break
            if not missing_grounded_id:
                for sid in section_ids:
                    base_sid = sid.split("(")[0]
                    if not re.search(rf"\b(?:section|sec\.?|u/s)\s*{re.escape(base_sid)}\b", pool_norm):
                        missing_grounded_id = True
                        break
            if missing_grounded_id:
                return {
                    "mode": active_mode,
                    "verdict": "UNANSWERABLE",
                    "sentence_ids": [],
                    "answer_spans": [],
                    "selected_sentences": [],
                    "answer": "",
                    "confidence": 0.99,
                    "total_candidate_sentences": total_k,
                }

        # Stage 0: Fast domain-synonym & numeric-slab pre-selector (conditioned on system_prompt + question)
        stage0_query = f"{effective_sys} {question}".strip() if effective_sys else question
        effective_neural_cap = max(self.max_neural_sentences, 24) if total_k >= 1000 else self.max_neural_sentences
        active_sentences = prefilter_massive_corpus_sentences(
            question=stage0_query,
            conversation=conversation,
            sentences=all_sentences,
            max_neural_sentences=effective_neural_cap,
        )

        # Stage 1: Query-Conditioned Local Window Cross-Encoder + Span Pooler + Recall Gate
        packed = self._pack_numpy_windows(
            question=question,
            sentences=active_sentences,
            conversation=conversation,
            system_prompt=effective_sys,
        )
        active_sentences = active_sentences[: int(packed["packed_count"])]
        l1_inputs = {
            "input_ids": packed["input_ids"],
            "attention_mask": packed["attention_mask"],
            "sent_window_idx": packed["sent_window_idx"],
            "sent_token_mask": packed["sent_token_mask"],
            "discourse_role_ids": packed["discourse_role_ids"],
            "intra_doc_pos_ids": packed["intra_doc_pos_ids"],
        }
        l1_input_names = {inp.name for inp in self.sess_l1.get_inputs()}
        if "numeric_match_ids" in l1_input_names:
            l1_inputs["numeric_match_ids"] = packed["numeric_match_ids"]

        l1_outs = self.sess_l1.run(None, l1_inputs)
        sent_vecs, query_vec, gate_logits = l1_outs[0], l1_outs[1], l1_outs[2]
        host_tok_states = l1_outs[3] if len(l1_outs) >= 4 else None

        # Stage 2: Top-M Recall Gate -> 4-Layer Order-Invariant Cross-Doc Sentence Graph
        cand_local_indices = self._select_top_m_numpy(gate_logits, active_sentences, question=question)
        if cand_local_indices:
            _generic_q = {
                "what", "when", "where", "which", "who", "whom", "whose", "does", "have", "from", "with", "that",
                "this", "into", "under", "over", "upon", "apply", "applicable", "applied", "rate", "rates",
                "charge", "charges", "fee", "fees", "annual", "amount", "limit", "percentage", "bank", "banks",
                "commercial", "account", "accounts", "customer", "customers", "minimum", "maximum", "total",
                "table", "across", "branch", "branches", "categories", "category", "included", "final", "cost",
                "exact", "three", "four", "seven", "types", "list", "rules", "compared", "versus",
            }
            q_spec_stems = {
                w[:5] for w in re.findall(r"\b[a-z0-9]{3,}\b", question.lower()) if len(w) >= 4 or w in {"gst", "pan", "nro", "nre", "emi", "kyc", "amb", "itr", "ovd"}
            } - {w[:5] for w in _generic_q}
            if len(q_spec_stems) >= 3 and float(np.max(_sigmoid_np(gate_logits))) < 0.38:
                cand_blob = " ".join(str(active_sentences[i].get("text", "")).lower() for i in cand_local_indices)
                cand_stems = {w[:5] for w in re.findall(r"\b[a-z0-9]{3,}\b", cand_blob)}
                if (len(q_spec_stems & cand_stems) / len(q_spec_stems)) < 0.34:
                    cand_local_indices = []
        if not cand_local_indices:
            return {
                "mode": active_mode,
                "verdict": "UNANSWERABLE",
                "sentence_ids": [],
                "answer_spans": [],
                "selected_sentences": [],
                "answer": "",
                "confidence": round(float(1.0 - np.max(_sigmoid_np(gate_logits))), 4) if len(gate_logits) else 1.0,
                "total_candidate_sentences": total_k,
            }
        cand_vecs = sent_vecs[cand_local_indices][None, :, :]  # [1, M, D]
        cand_p_ids = packed["passage_ids"][cand_local_indices]
        same_doc = (cand_p_ids[:, None] == cand_p_ids[None, :]).astype(np.float32)[None, :, :]  # [1, M, M]
        pooled_query_vec = np.mean(query_vec, axis=0, keepdims=True) if query_vec.shape[0] > 1 else query_vec

        memory_bank, dec_init, verdict_logits = self.sess_l2.run(
            None,
            {
                "cand_vecs": cand_vecs,
                "query_vec": pooled_query_vec,
                "same_doc_matrix": same_doc,
            },
        )

        verdict_probs = _softmax_np(verdict_logits[0])
        verdict = ID_TO_VERDICT[int(np.argmax(verdict_probs))]

        # Precompute lexical & numeric signatures per candidate for true cross-chunk duplicate suppression
        # and Level-1 + Level-3 query-subpart recall completeness
        raw_cand_2d = sent_vecs[cand_local_indices]
        norms = np.maximum(np.linalg.norm(raw_cand_2d, axis=-1, keepdims=True), 1e-12)
        norm_cands = raw_cand_2d / norms  # [M, D]

        gate_probs = _sigmoid_np(gate_logits)
        cand_gate_probs = np.array([float(gate_probs[i]) for i in cand_local_indices], dtype=np.float32)
        cand_gate_logits = np.maximum(
            np.array([float(gate_logits[i]) for i in cand_local_indices], dtype=np.float32),
            -2.2,
        )
        cand_bm25_rel = np.array([float(active_sentences[i].get("_bm25_rel", 0.0)) for i in cand_local_indices], dtype=np.float32)
        cand_is_subq_top = [bool(active_sentences[i].get("_is_subq_top", False)) for i in cand_local_indices]
        max_cand_gp = float(np.max(cand_gate_probs)) if len(cand_gate_probs) else 0.0

        _q_stop = {
            "what", "when", "where", "which", "who", "whom", "whose", "how", "does", "do", "did", "is", "are",
            "was", "were", "can", "could", "will", "would", "should", "may", "have", "has", "had", "for", "from",
            "with", "that", "this", "into", "under", "over", "upon", "the", "and", "or", "any", "all", "apply",
            "applicable", "applied", "required", "bank", "commercial",
        }
        def _canon_stem(tok: str) -> str:
            if tok in {"min", "minimum", "amb", "mab"}:
                return "minim"
            if tok in {"max", "maximum"}:
                return "maxim"
            return tok[:5]

        def _extract_q_features(txt_in: str) -> set[str]:
            seq = [_canon_stem(w) for w in re.findall(r"\b[a-z0-9]{3,}\b", txt_in.lower()) if w not in _q_stop]
            feats = set(seq)
            for bi in range(len(seq) - 1):
                feats.add(f"{seq[bi]}_{seq[bi + 1]}")
            return feats

        q_content_stems = _extract_q_features(question)

        cand_word_sets: List[set[str]] = []
        cand_q_overlap_sets: List[set[str]] = []
        cand_digit_sets: List[set[str]] = []
        cand_is_tiny_colon_stub: List[bool] = []
        for loc_i in cand_local_indices:
            raw_t = str(active_sentences[loc_i].get("text", "")).strip()
            body_t = re.sub(r"^\s*\[[^\]]+\]\s*", "", raw_t).strip()
            unwrapped_t = re.sub(
                r"^(?:under\s+[^,]{2,110},\s*)?for\s+[^']{1,60}'[^']{1,80}'\s*,\s*the\s+[^']{1,60}?\s+is\s+",
                "",
                body_t,
                flags=re.IGNORECASE,
            ).strip()
            w_stems = {_canon_stem(w) for w in re.findall(r"\b[a-z0-9]{3,}\b", unwrapped_t.lower()) if w not in _q_stop}
            full_stems = _extract_q_features(raw_t)
            d_nums = set(re.findall(r"\d+(?:[.,]\d+)*", body_t))
            cand_word_sets.append(w_stems)
            cand_q_overlap_sets.append(full_stems & q_content_stems)
            cand_digit_sets.append(d_nums)
            b_words = body_t.split()
            cand_is_tiny_colon_stub.append(
                len(b_words) <= 3 and (body_t.endswith(":") or body_t.lower() in {"this.", "note.", "note:"}) and not d_nums
            )

        # Stage 3: Autoregressive Pointer-Ordering Loop (Product-of-Experts with Level-1 24-layer Cross-Encoder)
        max_steps = int(directives["max_steps"])
        dec_seq = dec_init  # [1, 1, D]
        blocked_mem = np.zeros(memory_bank.shape[1], dtype=bool)
        for m_zero, is_stub_c in enumerate(cand_is_tiny_colon_stub):
            if is_stub_c:
                blocked_mem[m_zero + 1] = True

        picked_mem_indices: List[int] = []
        covered_q_stems: set[str] = set()
        covered_body_stems: set[str] = set()
        step_confs: List[float] = []
        use_l1_fusion = len(all_sentences) > 12

        for step_idx in range(max_steps):
            ptr_logits = self.sess_l3.run(
                None,
                {"dec_inputs": dec_seq, "memory_bank": memory_bank},
            )[0]  # [1, t+1, M+1]
            next_logits = ptr_logits[0, -1, :].copy()
            if use_l1_fusion:
                # Step 0 anchors purely on Level-1 24-layer token cross-encoder + Level-3 pointer logits;
                # Steps >= 1 fuse Stage-0 sub-query BM25F + unigram/bigram uncovered query-feature priority.
                next_logits[1:] = 0.45 * next_logits[1:] + 4.5 * cand_gate_logits
                if step_idx >= 1:
                    picked_p_set = {int(cand_p_ids[pm - 1]) for pm in picked_mem_indices}
                    for m_zero in range(len(cand_local_indices)):
                        if not blocked_mem[m_zero + 1]:
                            uncovered_hits = len(cand_q_overlap_sets[m_zero] - covered_q_stems)
                            if uncovered_hits > 0:
                                same_p_bonus = int(cand_p_ids[m_zero]) in picked_p_set and uncovered_hits >= 2
                                strong_subq = cand_is_subq_top[m_zero] or cand_bm25_rel[m_zero] >= 0.44 or uncovered_hits >= 3
                                if cand_gate_probs[m_zero] >= 0.18 or same_p_bonus or strong_subq:
                                    bonus_w = 4.5 if same_p_bonus else (3.8 if strong_subq else 1.35)
                                    next_logits[m_zero + 1] += 3.2 * cand_bm25_rel[m_zero] + bonus_w * min(8, uncovered_hits)

            next_logits[blocked_mem] = -1e9

            # Prevent premature [STOP]:
            # 1) Step 0 when Level-1 confirms answerability (>=0.11)
            # 2) Subsequent steps (up to 6 picks) while a high-confidence Level-1 candidate covers unanswered query terms
            if len(active_sentences) > 8:
                if step_idx == 0 and max_cand_gp >= 0.11 and not np.all(blocked_mem[1:]):
                    next_logits[0] = -1e9
                elif 0 < step_idx < min(max_steps, 10 if total_k >= 1000 else 7):
                    min_continue_gp = max(0.20, 0.30 * max_cand_gp)
                    picked_p_set = {int(cand_p_ids[pm - 1]) for pm in picked_mem_indices}
                    has_unanswered_high_gp = False
                    for m_zero in range(len(cand_local_indices)):
                        if blocked_mem[m_zero + 1]:
                            continue
                        new_q_terms = cand_q_overlap_sets[m_zero] - covered_q_stems
                        same_p_multi_hit = int(cand_p_ids[m_zero]) in picked_p_set and len(new_q_terms) >= 2
                        strong_subq_hit = (
                            (cand_is_subq_top[m_zero] or cand_bm25_rel[m_zero] >= 0.44) and len(new_q_terms) >= 2
                        ) or (cand_is_subq_top[m_zero] and len(new_q_terms) >= 1) or len(new_q_terms) >= 3
                        if cand_gate_probs[m_zero] < min_continue_gp and not same_p_multi_hit and not strong_subq_hit:
                            continue
                        body_s = cand_word_sets[m_zero]
                        novel_ratio = len(body_s - covered_body_stems) / max(1, len(body_s))
                        if ((new_q_terms or same_p_multi_hit or strong_subq_hit) and novel_ratio >= 0.30) or (cand_gate_probs[m_zero] >= max(0.62, 0.78 * max_cand_gp) and novel_ratio >= 0.45):
                            has_unanswered_high_gp = True
                            break
                    if has_unanswered_high_gp:
                        next_logits[0] = -1e9

            probs = _softmax_np(next_logits)
            chosen_mem = int(np.argmax(probs))
            if next_logits[chosen_mem] <= -1e8:
                break
            step_confs.append(float(probs[chosen_mem]))

            if chosen_mem == 0:  # [STOP]
                break

            picked_mem_indices.append(chosen_mem)
            blocked_mem[chosen_mem] = True
            cand_j = chosen_mem - 1
            covered_q_stems |= cand_q_overlap_sets[cand_j]
            covered_body_stems |= cand_word_sets[cand_j]

            # Suppress true lexical+numeric near-duplicate sentences (including unwrapped table duplicates of prose facts)
            sims = norm_cands @ norm_cands[cand_j]
            for dc_idx in range(len(cand_local_indices)):
                if dc_idx == cand_j or blocked_mem[dc_idx + 1]:
                    continue
                w_dc = cand_word_sets[dc_idx]
                lex_subsumed = len(w_dc) >= 3 and (len(w_dc & cand_word_sets[cand_j]) / max(1, len(w_dc))) >= 0.78
                nums_subsumed = cand_digit_sets[dc_idx].issubset(cand_digit_sets[cand_j])
                if lex_subsumed and nums_subsumed and (sims[dc_idx] >= 0.80 or cand_digit_sets[dc_idx] == cand_digit_sets[cand_j]):
                    blocked_mem[dc_idx + 1] = True

            next_vec = memory_bank[:, chosen_mem : chosen_mem + 1, :]
            dec_seq = np.concatenate([dec_seq, next_vec], axis=1)

        # Map chosen candidate memory indices back to original global sentence IDs [0..total_k-1]
        local_chosen = [cand_local_indices[m_idx - 1] for m_idx in picked_mem_indices]
        ordered_global_ids = [int(active_sentences[loc_i]["id"]) for loc_i in local_chosen]

        if bool(directives["safety"]) and ordered_global_ids:
            from .segmenter import SegmentedSentence

            seg_objs = [
                SegmentedSentence(
                    id=int(s["id"]),
                    text=str(s["text"]),
                    passage_idx=int(s.get("passage_idx", 0)),
                    section_context=str(s.get("section_context", "")),
                    is_exception_clause=bool(s.get("is_exception_clause", False)),
                    is_list_header=bool(s.get("is_list_header", False)),
                    is_bullet_item=bool(s.get("is_bullet_item", False)),
                    has_dangling_pronoun=bool(s.get("has_dangling_pronoun", False)),
                    parent_header_id=s.get("parent_header_id"),
                    modifies_sentence_id=s.get("modifies_sentence_id"),
                )
                for s in all_sentences
            ]
            # 2-pass fixed-point discourse coupling so rule -> exception ('as mentioned above') also resolves backward anchors
            ordered_global_ids = self.segmenter.enforce_discourse_couplings(ordered_global_ids, seg_objs)
            ordered_global_ids = self.segmenter.enforce_discourse_couplings(ordered_global_ids, seg_objs)

        if not ordered_global_ids:
            verdict = "UNANSWERABLE"
        elif verdict == "UNANSWERABLE" and ordered_global_ids:
            verdict = "DIRECT"

        by_global_id = {int(s["id"]): s for s in all_sentences}
        global_to_local = {int(active_sentences[i]["id"]): i for i in range(len(active_sentences))}
        global_to_gate_score = {
            int(active_sentences[i]["id"]): round(float(gate_probs[i]), 4) for i in range(len(active_sentences))
        }

        # Stage 4 (Offset Mode): Pure Neural Word-Offset & Joiner Pointer (`sess_l4`) over model-selected sentences
        neural_char_spans_by_gid: Dict[int, Tuple[int, int]] = {}
        neural_joiners_by_gid: Dict[int, str] = {}
        if (
            active_mode == "offset"
            and self.sess_l4 is not None
            and host_tok_states is not None
            and ordered_global_ids
        ):
            l4_gids = [gid for gid in ordered_global_ids if gid in global_to_local]
            if l4_gids:
                max_seq_l = host_tok_states.shape[1]
                d_dim = host_tok_states.shape[2]
                slices_np = []
                lens_np = []
                offs_per_b = []
                for gid in l4_gids:
                    loc_i = global_to_local[gid]
                    win_st, win_en = packed["sent_spans"][loc_i]
                    tok_offs = packed["sent_tok_char_offsets"][loc_i]
                    w_st_c = min(win_st, max_seq_l - 1)
                    w_en_c = max(w_st_c + 1, min(win_en, max_seq_l, w_st_c + len(tok_offs)))
                    host_idx = (
                        loc_i
                        if host_tok_states.shape[0] == len(active_sentences)
                        else int(packed["sent_window_idx"][loc_i])
                    )
                    sl = host_tok_states[host_idx, w_st_c:w_en_c, :]
                    slices_np.append(sl)
                    lens_np.append(sl.shape[0])
                    offs_per_b.append(tok_offs[: sl.shape[0]])

                max_sl = max(lens_np)
                loc_states = np.zeros((len(l4_gids), max_sl, d_dim), dtype=np.float32)
                loc_mask = np.zeros((len(l4_gids), max_sl), dtype=np.float32)
                for b_i, sl in enumerate(slices_np):
                    li = lens_np[b_i]
                    loc_states[b_i, :li, :] = sl
                    loc_mask[b_i, :li] = 1.0

                l4_outs = self.sess_l4.run(
                    None,
                    {
                        "sent_token_states": loc_states,
                        "query_vec": pooled_query_vec,
                        "sent_token_mask": loc_mask,
                    },
                )
                tok_st_logits, tok_en_logits = l4_outs[0], l4_outs[1]
                joiner_logits = l4_outs[2] if len(l4_outs) >= 3 else None

                for b_i, gid in enumerate(l4_gids):
                    tok_offs = offs_per_b[b_i]
                    valid_rel_pos = list(range(len(tok_offs)))
                    best_tok_pair = decode_best_token_span(
                        tok_st_logits[b_i], tok_en_logits[b_i], valid_rel_pos, min_confidence=0.25
                    )
                    if best_tok_pair is not None:
                        rel_s, rel_e = best_tok_pair
                        ch_s = int(tok_offs[rel_s][0])
                        ch_e = int(tok_offs[rel_e][1])
                        if ch_e > ch_s:
                            neural_char_spans_by_gid[gid] = (ch_s, ch_e)
                    if joiner_logits is not None:
                        j_id = int(np.argmax(joiner_logits[b_i]))
                        neural_joiners_by_gid[gid] = JOINER_TOKENS[min(max(0, j_id), len(JOINER_TOKENS) - 1)]

        selected_records = []
        span_portions: List[SentenceSpanPortion] = []
        trim_fn = active_mode == "offset" and len(ordered_global_ids) >= 4
        for rank_idx, gid in enumerate(ordered_global_ids, start=1):
            s_obj = by_global_id[gid]
            full_sent = str(s_obj["text"])
            if active_mode == "sentence":
                st_off, en_off = 0, len(full_sent)
            else:
                st_off, en_off = extract_answer_span_offsets(
                    sentence_text=full_sent,
                    question=question,
                    system_prompt=effective_sys,
                    neural_char_span=neural_char_spans_by_gid.get(gid),
                    trim_checklist_footnotes=trim_fn,
                )

            extracted_span = full_sent[st_off:en_off]
            w_start, w_end, total_w, sel_words = char_span_to_word_offsets(full_sent, st_off, en_off)

            prefix_len = int(s_obj.get("prefix_len", 0) or 0)
            p_base_start = int(s_obj.get("passage_char_start", 0) or 0)
            default_p_end = p_base_start + max(0, len(full_sent) - prefix_len)
            p_base_end = int(s_obj.get("passage_char_end", default_p_end) or default_p_end)
            adj_st = max(0, st_off - prefix_len)
            adj_en = max(adj_st, en_off - prefix_len)
            p_start_off = p_base_start + adj_st
            p_end_off = (
                min(max(p_start_off, p_base_end), p_base_start + adj_en)
                if p_base_end > p_base_start
                else (p_base_start + adj_en)
            )

            rel_score = global_to_gate_score.get(gid, 1.0)
            doc_idx = int(s_obj.get("passage_idx", 0))
            sec_str = str(s_obj.get("section_context", ""))

            portion = SentenceSpanPortion(
                order=rank_idx,
                sentence_id=gid,
                doc_index=doc_idx,
                section=sec_str,
                start_offset=st_off,
                end_offset=en_off,
                passage_start_offset=p_start_off,
                passage_end_offset=p_end_off,
                extracted_span=extracted_span,
                full_sentence=full_sent,
                word_start=w_start,
                word_end=w_end,
                total_words=total_w,
                selected_words=sel_words,
                relevance_score=rel_score,
                mode=active_mode,
            )
            span_portions.append(portion)
            selected_records.append(
                {
                    "order": rank_idx,
                    "id": gid,
                    "doc_index": doc_idx,
                    "section": sec_str,
                    "relevance_score": rel_score,
                    "mode": active_mode,
                    "word_start": w_start,
                    "word_end": w_end,
                    "total_words": total_w,
                    "selected_words": sel_words,
                    "joiner": "." if rank_idx == len(ordered_global_ids) else neural_joiners_by_gid.get(gid, ". "),
                    "start_offset": st_off,
                    "end_offset": en_off,
                    "passage_start_offset": p_start_off,
                    "passage_end_offset": p_end_off,
                    "extracted_span": extracted_span,
                    "text": extracted_span,
                    "full_sentence": full_sent,
                }
            )

        fmt_mode = str(directives["format"])
        assembled = weave_grammatical_answer(
            portions=span_portions,
            verdict=verdict,
            fmt_mode=fmt_mode,
            prepend_verdict=prepend_verdict,
            question=question,
            mode=active_mode,
        )

        return {
            "mode": active_mode,
            "verdict": verdict,
            "sentence_ids": ordered_global_ids,
            "answer_spans": [p.to_dict() for p in span_portions],
            "selected_sentences": selected_records,
            "answer": assembled,
            "confidence": round(sum(step_confs) / max(1, len(step_confs)), 4),
            "total_candidate_sentences": total_k,
        }

    def predict_ids(
        self,
        question: str,
        chunks: Optional[Sequence[str]] = None,
        documents: Optional[Sequence[str]] = None,
        full_document: Optional[str] = None,
        sentences: Optional[Sequence[Union[str, Dict]]] = None,
        conversation: Optional[Sequence[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None,
        instruction: Optional[str] = None,
    ) -> List[int]:
        """Returns pure ordered sentence IDs `[id_1, id_2, ...]` (or `[]` when unanswerable)."""
        res = self.predict(
            question=question,
            chunks=chunks,
            documents=documents,
            full_document=full_document,
            sentences=sentences,
            conversation=conversation,
            system_prompt=system_prompt,
            instruction=instruction,
        )
        return list(res["sentence_ids"])

    def answer(
        self,
        chunks: Optional[Sequence[str]] = None,
        question: str = "",
        instruction: Optional[str] = None,
        system_prompt: Optional[str] = None,
        conversation: Optional[Sequence[Dict[str, str]]] = None,
        full_document: Optional[str] = None,
        stream: bool = False,
        fallback_unanswerable_msg: str = "The provided documents do not contain enough information to answer this question.",
        **kwargs,
    ):
        """
        1-line drop-in replacement for `SLMRag.answer(...)` with 0% generative hallucination.
        """
        res = self.predict(
            question=question,
            chunks=chunks,
            full_document=full_document,
            conversation=conversation,
            system_prompt=system_prompt,
            instruction=instruction,
            prepend_verdict=True,
        )
        final_text = str(res["answer"]).strip() or fallback_unanswerable_msg
        if stream:
            def _gen():
                for word in final_text.split(" "):
                    yield word + " "
            return _gen()
        return final_text

    def query(self, question: str, chunks: Optional[Sequence[str]] = None, full_document: Optional[str] = None, **kwargs) -> str:
        """Drop-in alias matching `SLMRag.query(...)`."""
        return self.answer(chunks=chunks, question=question, full_document=full_document, **kwargs)

    def rank(
        self,
        question: str,
        items: Sequence[str],
        conversation: Optional[Sequence[Dict[str, str]]] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, object]]:
        """
        Drop-in replacement for Cross-Encoder Rerankers (`bge-reranker`):
        Scores and ranks arbitrary sentences or passages jointly using Level-1 query-conditioned neural gate scores.
        """
        if not self.is_ready or not items:
            return []
        as_sents = [{"id": i, "text": txt, "passage_idx": i} for i, txt in enumerate(items)]
        active = prefilter_massive_corpus_sentences(question, conversation, as_sents, self.max_neural_sentences)
        packed = self._pack_numpy_windows(question=question, sentences=active, conversation=conversation)
        active = active[: int(packed["packed_count"])]
        l1_inputs = {
            "input_ids": packed["input_ids"],
            "attention_mask": packed["attention_mask"],
            "sent_window_idx": packed["sent_window_idx"],
            "sent_token_mask": packed["sent_token_mask"],
            "discourse_role_ids": packed["discourse_role_ids"],
            "intra_doc_pos_ids": packed["intra_doc_pos_ids"],
        }
        if "numeric_match_ids" in {inp.name for inp in self.sess_l1.get_inputs()}:
            l1_inputs["numeric_match_ids"] = packed["numeric_match_ids"]
        _, _, gate_logits = self.sess_l1.run(None, l1_inputs)[:3]
        probs = _sigmoid_np(gate_logits)
        scored = [
            {
                "id": int(active[i]["id"]),
                "score": round(float(probs[i]), 4),
                "text": str(active[i]["text"]),
            }
            for i in range(len(active))
        ]
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:top_k] if top_k is not None else scored
