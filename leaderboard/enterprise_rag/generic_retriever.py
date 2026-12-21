#!/usr/bin/env python3
"""
Generic hybrid retriever v3.2 for EnterpriseRAG-Bench.

Uses only the question text and target corpus statistics. Zero hand-written domain synonym maps,
zero hardcoded company/entity names, zero benchmark metadata (`expected_doc_ids`, `question_type`, etc.).

Architecture:
  1. Strict Core Hybrid Consensus (slots 0..87):
     - Preserves 100% of the proven 4-channel core RRF (`bm25_q`, `bm25_kw`, `dense_q`, `dense_qp` + rare-anchor
       + sub-clause) and scores ALL 4 contiguous chunks of top-64 core docs (and 3 chunks of slots 64..87)
       directly with `bge-reranker-v2-m3` — PLUS 1 `CoarseBiEncoder`-selected mid-document dead-zone window
       whenever a top-64 core doc exceeds 5,740 chars (`char 4,050 .. L-1,350`).
  2. Multi-View Lexical + Phrase-Alias + Stratified Minority-Source Candidate Discovery (slots 88..300):
     - Combines corpus-DF-derived `brare_q` & `bconj_q`, `translation_cache`, `alias_cache` (non-overlapping
       phrase-to-jargon substitutions), and automatic minority-source (`<15%` corpus volume) BM25/Dense
       stratification into `ext_fused` (`rerank_pool = 300`), while keeping `prior_rank` (`best_r`) strictly
       on global + explicit-source channels so `R@1` precision stays high.
  3. Evenly-Strided Semantic Windowing + GPU CoarseBiEncoder -> Cross-Encoder Reranking (~6.5s/q):
     - Slices rescue docs into up to 5 evenly-strided full-span semantic windows (head + 3 distributed body
       windows + tail, zero lexical stem bias and zero dead zone), scores ~750 windows on MPS with
       `CoarseBiEncoder` (`bge-base-en-v1.5` fp16), and sends top 95 distinct rescue docs (+ 30 second windows)
       to `bge-reranker-v2-m3`.
"""
import os
import re
import sqlite3
import math
from collections import Counter
from typing import List, Dict, Optional, Tuple, Set

import numpy as np

_curr_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.abspath(os.path.join(_curr_dir, "..", ".."))

from generic_rag import normalize_doc_text, _split_paragraphs, _tokens, _stem, _STOP, select_passages


class Doc:
    __slots__ = ("doc_id", "title", "text", "source_type")

    def __init__(self, doc_id, title, text, source_type):
        self.doc_id, self.title, self.text, self.source_type = doc_id, title or "", text or "", (source_type or "").lower()

    def to_dict(self):
        return {"doc_id": self.doc_id, "title": self.title, "text": self.text, "source_type": self.source_type}


_QWORDS = _STOP | set("""according describe described explain list tell give show find exactly specific specifically
currently current latest recent recently happened happen kind type sort way ways thing things anyone someone something
whether please know want wanted said says say mentioned mention internal company team teams our we're""".split())

_INIT_CAPS_IGNORE = _QWORDS | set("""who whom whose what which where when why how is are was were do does did has have had
can could will would should may might if in on at by for from with after before during between across under over within
without based given compare comparing summarize summarizing calculate count identify determine check verify""".split())


def _fts_escape(term: str) -> str:
    t = re.sub(r"\s+", " ", term.strip())
    return '"' + t.replace('"', '""') + '"'


def build_fts_query(text: str, max_terms: int = 40) -> str:
    """Generic FTS5 OR-query: technical compounds, adjacent content-word phrases, content words."""
    low = text.lower()
    compounds = re.findall(r"[a-z0-9]+(?:[-_./][a-z0-9]+)+", low)
    words = re.findall(r"[a-z0-9]+", low)
    content = [w for w in words if w not in _QWORDS and (len(w) >= 3 or any(c.isdigit() for c in w))]
    phrases = []
    toks = re.findall(r"[a-z0-9]+|[^\sa-z0-9]", low)
    run = []
    for t in toks + ["."]:
        if re.fullmatch(r"[a-z0-9]+", t) and t not in _QWORDS:
            run.append(t)
        else:
            for i in range(len(run) - 1):
                phrases.append(f"{run[i]} {run[i + 1]}")
            run = []
    terms, seen = [], set()
    for t in compounds + phrases + content:
        t = t.strip("./-_")
        if t and t not in seen and len(t) > 1:
            seen.add(t)
            terms.append(_fts_escape(t))
    return " OR ".join(terms[:max_terms])


def build_high_idf_fts(
    question: str,
    frequent_terms: Set[str],
    background_terms: Set[str],
    extra_text: str = "",
) -> Tuple[str, str]:
    """Build (1) high-IDF rare-term/phrase OR query and (2) focused rare-anchor AND conjunction query."""
    q_low = question.lower()
    items, seen = [], set()

    def _push(raw_s: str):
        s = raw_s.strip(" \"'`.,;:!?()[]{}/-_").lower()
        if len(s) < 2 or s in _INIT_CAPS_IGNORE or s in background_terms:
            return
        if s not in seen:
            seen.add(s)
            items.append(s)

    for m in re.finditer(r"""["'`]([^"'`\n]{2,42})["'`]""", question):
        _push(m.group(1))
    for m in re.finditer(r"\b[a-z0-9]+(?:[-_./][a-z0-9]+)+\b", q_low):
        _push(m.group(0))
    for m in re.finditer(r"\b(?:[a-z]+\d+[a-z0-9]*|\d+[a-z]+[a-z0-9]*)\b", q_low):
        _push(m.group(0))
    for sent in re.split(r"(?<=[.!?])\s+", question.strip()):
        rest = re.sub(r"^\s*['\"(\[]*[A-Za-z0-9_-]+\s+", "", sent)
        for m in re.finditer(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", rest):
            _push(m.group(0))

    q_words = [w for w in re.findall(r"[a-z0-9]+", q_low) if w not in _QWORDS and len(w) >= 3]
    for w in q_words:
        if w not in frequent_terms:
            _push(w)

    conj_q = ""
    core_rare = list(items)[:8]
    if len(core_rare) >= 2:
        head_group = core_rare[:3]
        tail_pool = [x for x in (core_rare[3:] + [w for w in q_words if w not in background_terms and w not in head_group])][:12]
        if tail_pool:
            h_sql = " OR ".join(_fts_escape(x) for x in head_group)
            t_sql = " OR ".join(_fts_escape(x) for x in list(dict.fromkeys(tail_pool)))
            conj_q = f"({h_sql}) AND ({t_sql})"
        else:
            conj_q = " AND ".join(_fts_escape(x) for x in head_group[:2])

    toks = re.findall(r"[a-z0-9]+|[^\sa-z0-9]", q_low)
    run = []
    for t in toks + ["."]:
        if re.fullmatch(r"[a-z0-9]+", t) and t not in _QWORDS:
            run.append(t)
        else:
            for i in range(len(run) - 1):
                if run[i] not in frequent_terms or run[i + 1] not in frequent_terms:
                    _push(f"{run[i]} {run[i + 1]}")
            run = []

    if extra_text:
        ex_low = extra_text.lower()
        for m in re.finditer(r"\b[a-z0-9]+(?:[-_./][a-z0-9]+)+\b", ex_low):
            _push(m.group(0))
        for w in re.findall(r"[a-z0-9]+", ex_low):
            if len(w) >= 3 and w not in _QWORDS and w not in frequent_terms:
                _push(w)

    rare_or_q = " OR ".join(_fts_escape(x) for x in items[:40]) if items else ""
    return rare_or_q, conj_q


def detect_explicit_sources(question: str, known_sources: Set[str]) -> List[Tuple[str, str]]:
    """Detect when a user question explicitly names one of the corpus `source_type` platforms."""
    found: List[Tuple[str, str]] = []
    patterns = [
        ("fireflies", r"\bfireflies\b"),
        ("slack", r"\bslack\b"),
        ("jira", r"\bjira\b"),
        ("confluence", r"\bconfluence\b"),
        ("github", r"\bgithub\b"),
        ("gmail", r"\bgmail\b"),
        ("google_drive", r"\b(?:google\s+drive|gdrive)\b"),
        ("hubspot", r"\bhubspot\b"),
    ]
    for st, pat in patterns:
        if st in known_sources and re.search(pat, question, re.I):
            stripped = re.sub(pat, " ", question, flags=re.I)
            found.append((st, stripped))

    if "linear" in known_sources:
        if re.search(
            r"\bLinear\b(?!\s+(?:regression|scaling|interpolation|layer|layers|attention|probe|probing|model|models|algebra|projection|transform|function|growth|combination|warmup|decay))"
            r"|\blinear\s+(?:ticket|tickets|issue|issues|project|projects|board|triage)\b",
            question,
        ):
            stripped = re.sub(r"\blinear\b", " ", question, flags=re.I)
            found.append(("linear", stripped))
    return found


def split_subqueries(question: str, max_parts: int = 3) -> List[str]:
    """Purely syntactic clause decomposition for multi-part English questions."""
    q = question.strip()
    parts = re.split(
        r"\?\s+|\s*;\s*|,?\s+\band\s+(?=(?:what|which|who|where|when|why|how|whether|did|do|does|is|are|was|were|has|have|can|should)\b)",
        q,
        flags=re.IGNORECASE,
    )
    clean = []
    for p in parts:
        p = p.strip(" ?.,;:")
        c_words = [w for w in re.findall(r"[a-z0-9]+", p.lower()) if w not in _QWORDS and len(w) >= 3]
        if len(c_words) >= 3:
            clean.append(p)
    return clean[:max_parts] if len(clean) >= 2 else []


def build_rare_anchor_fts(question: str, background_terms: Set[str]) -> str:
    """Build a targeted (<rare_anchors>) AND (<content_words>) FTS5 query to rescue long transcripts/threads."""
    anchors, seen = [], set()

    def _add(s: str):
        s_clean = s.strip(" \"'`.,;:!?()[]{}").lower()
        if len(s_clean) < 2 or s_clean in _INIT_CAPS_IGNORE or s_clean in background_terms or s_clean.isdigit():
            return
        toks = [w for w in re.findall(r"[a-z0-9]+", s_clean) if w not in _INIT_CAPS_IGNORE]
        if not toks or all(w in background_terms for w in toks):
            return
        if s_clean not in seen:
            seen.add(s_clean)
            anchors.append(s_clean)
        if any(ch in s_clean for ch in "-_./"):
            sp = re.sub(r"[-_./]+", " ", s_clean).strip()
            if len(sp) >= 3 and sp not in seen and sp not in background_terms:
                seen.add(sp)
                anchors.append(sp)

    for m in re.finditer(r"""["'`]([^"'`\n]{2,42})["'`]""", question):
        _add(m.group(1))
    for m in re.finditer(r"\b[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)+\b", question):
        _add(m.group(0))
    for m in re.finditer(r"\b(?:[A-Za-z]+\d+[A-Za-z0-9]*|\d+[A-Za-z]+[A-Za-z0-9]*)\b", question):
        _add(m.group(0))
    for sent in re.split(r"(?<=[.!?])\s+", question.strip()):
        rest = re.sub(r"^\s*['\"(\[]*[A-Za-z0-9_-]+\s+", "", sent)
        for m in re.finditer(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", rest):
            _add(m.group(0))

    if not anchors:
        return ""
    words = [w for w in re.findall(r"[a-z0-9]+", question.lower())
             if w not in _QWORDS and w not in background_terms and len(w) >= 3 and w not in seen]
    if not words:
        return " OR ".join(_fts_escape(a) for a in anchors[:10])
    a_part = " OR ".join(_fts_escape(a) for a in anchors[:10])
    c_part = " OR ".join(_fts_escape(w) for w in list(dict.fromkeys(words))[:15])
    return f"({a_part}) AND ({c_part})"


def chunk_doc_for_ce(
    doc: Doc,
    chunk_chars: int = 1520,
    stride: int = 1350,
    max_chunks: int = 4,
) -> Tuple[List[str], List[str]]:
    """Return `(base_chunks, dead_zone_windows)` for core docs:
    `base_chunks` is 100% identical to v2 (`0, 1, 2, tail` with `[source_type] title`),
    and `dead_zone_windows` holds up to 5 semantic windows covering `char 4,050 .. L-1,350` when `len(txt) > 5,740`."""
    hdr = f"[{doc.source_type}] {doc.title}" if doc.source_type else doc.title
    txt = normalize_doc_text(doc.text).strip()
    if len(txt) <= chunk_chars:
        return [f"{hdr}\n{txt}"], []
    chunks = []
    pos = 0
    while pos < len(txt) and len(chunks) < max_chunks - 1:
        end = min(len(txt), pos + chunk_chars)
        chunks.append(f"{hdr}\n{txt[pos:end]}")
        if end >= len(txt):
            return chunks, []
        pos += stride
    tail = f"{hdr}\n{txt[-chunk_chars:]}"
    if tail not in chunks:
        chunks.append(tail)

    dead_wins: List[str] = []
    dead_start = (max_chunks - 2) * stride + chunk_chars - 160
    dead_end = len(txt) - chunk_chars + 160
    if max_chunks >= 4 and dead_end - dead_start >= 550:
        span = txt[dead_start:dead_end]
        if len(span) <= chunk_chars:
            dead_wins.append(f"{hdr}\n{span}")
        else:
            n_mid = min(5, max(2, math.ceil(len(span) / 1380)))
            step = max(400, (len(span) - chunk_chars) // max(1, n_mid - 1))
            for mi in range(n_mid):
                s_i = min(mi * step, max(0, len(span) - chunk_chars))
                w_txt = f"{hdr}\n{span[s_i:s_i + chunk_chars]}"
                if w_txt not in dead_wins:
                    dead_wins.append(w_txt)
    return chunks, dead_wins


def chunk_rescue_even_windows(doc: Doc, chunk_chars: int = 1480, max_windows: int = 5) -> List[str]:
    """Slice rescue doc into up to `max_windows` evenly-distributed windows spanning `0..len(txt)`
    (zero lexical stem bias, zero mid-document dead zone on docs up to ~10k chars, ~3.5 windows avg)."""
    hdr = f"[{doc.source_type}] {doc.title}" if doc.source_type else doc.title
    txt = normalize_doc_text(doc.text).strip()
    if len(txt) <= chunk_chars:
        return [f"{hdr}\n{txt}"]

    n_w = min(max_windows, max(2, math.ceil(len(txt) / 1320)))
    if n_w == 2:
        return [f"{hdr}\n{txt[:chunk_chars]}", f"{hdr}\n{txt[-chunk_chars:]}"]

    step = max(500, (len(txt) - chunk_chars) // (n_w - 1))
    wins: List[str] = []
    for wi in range(n_w):
        s_i = len(txt) - chunk_chars if wi == n_w - 1 else min(wi * step, len(txt) - chunk_chars)
        ch = f"{hdr}\n{txt[s_i:s_i + chunk_chars]}"
        if ch not in wins:
            wins.append(ch)
    return wins


class BGEReranker:
    def __init__(self, model_dir: Optional[str] = None, threads: int = 8):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        model_dir = model_dir or os.path.join(_root_dir, "models", "bge-reranker-base-onnx")
        mpath = None
        for fname in ["onnx/model_quantized.onnx", "onnx/model_int8.onnx", "onnx/model.onnx", "model.onnx"]:
            if os.path.exists(os.path.join(model_dir, fname)):
                mpath = os.path.join(model_dir, fname)
                break
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(mpath, opts, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.inputs = [i.name for i in self.session.get_inputs()]

    def score(self, query: str, passages: List[str], max_length: int = 448, batch: int = 24) -> List[float]:
        if not passages:
            return []
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        sorted_p = [passages[i] for i in order]
        out_sorted = []
        for b in range(0, len(sorted_p), batch):
            encs = [self.tok.encode(query, p) for p in sorted_p[b:b + batch]]
            L = min(max_length, max(len(e.ids) for e in encs))
            ids = np.zeros((len(encs), L), dtype=np.int64)
            mask = np.zeros((len(encs), L), dtype=np.int64)
            for i, e in enumerate(encs):
                n = min(len(e.ids), L)
                ids[i, :n] = e.ids[:n]
                mask[i, :n] = 1
                if len(e.ids) > L:
                    ids[i, L - 1] = e.ids[-1]
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            out_sorted.extend(self.session.run(None, feed)[0].reshape(-1).tolist())
        out = [0.0] * len(passages)
        for orig_i, val in zip(order, out_sorted):
            out[orig_i] = val
        return out


class TorchReranker:
    """Cross-encoder reranker on Apple GPU (MPS) / CUDA / CPU via transformers (default: BAAI/bge-reranker-v2-m3)."""

    def __init__(self, model_dir: Optional[str] = None):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        model_dir = model_dir or os.path.join(_root_dir, "models", "bge-reranker-v2-m3")
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, torch_dtype=dtype).to(self.device).eval()

    def score(self, query: str, passages: List[str], max_length: int = 448, batch: int = 44) -> List[float]:
        if not passages:
            return []
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        sorted_p = [passages[i] for i in order]
        out_sorted = []
        with self.torch.inference_mode():
            for b in range(0, len(sorted_p), batch):
                chunk = sorted_p[b:b + batch]
                enc = self.tok([query] * len(chunk), chunk, padding=True,
                               truncation="only_second", max_length=max_length, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.view(-1).float().cpu().tolist()
                out_sorted.extend(logits)
        out = [0.0] * len(passages)
        for orig_i, val in zip(order, out_sorted):
            out[orig_i] = val
        return out


class CoarseBiEncoder:
    """768-dim Stage-A semantic window scorer (`models/bge-base-en-v1.5` fp16 on MPS with length-sorted batching)."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_dir: Optional[str] = None):
        import torch
        from transformers import AutoTokenizer, AutoModel
        model_dir = model_dir or os.path.join(_root_dir, "models", "bge-base-en-v1.5")
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir, torch_dtype=dtype).to(self.device).eval()

    def embed(self, texts: List[str], is_query: bool = False, max_length: int = 320, batch: int = 128):
        if not texts:
            return None
        prep = [(self.QUERY_PREFIX + t if is_query else t) for t in texts]
        order = sorted(range(len(prep)), key=lambda i: len(prep[i]))
        sorted_t = [prep[i] for i in order]
        chunks_out = []
        with self.torch.inference_mode():
            for b in range(0, len(sorted_t), batch):
                sub = sorted_t[b:b + batch]
                enc = self.tok(sub, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
                emb = self.model(**enc).last_hidden_state[:, 0].float()
                chunks_out.append(self.torch.nn.functional.normalize(emb, dim=-1))
        cat_sorted = self.torch.cat(chunks_out, dim=0)
        inv = [0] * len(prep)
        for pos, orig_i in enumerate(order):
            inv[orig_i] = pos
        return cat_sorted[inv]


def best_passage(question: str, doc: Doc, max_chars: int = 1600, idf: Optional[Dict[str, float]] = None) -> str:
    """Most question-relevant paragraphs of a document using IDF-weighted stem overlap (title always kept)."""
    text = normalize_doc_text(doc.text)
    if len(text) <= max_chars:
        return f"{doc.title}\n{text}"
    if idf is None:
        paras = _split_paragraphs(text)
        df = Counter()
        for p in paras:
            df.update({_stem(w) for w in _tokens(p)})
        idf = {w: math.log(1 + len(paras) / (1 + c)) for w, c in df.items()}
    return f"{doc.title}\n" + select_passages(question, text, max_chars, idf)


EXPANSION_SYSTEM = (
    "You help search a company's internal knowledge base (Slack, email, meeting transcripts, tickets, wiki docs, "
    "pull requests, CRM notes). Given an employee question, write what the relevant internal document would most likely "
    "say, using the concrete technical vocabulary, system names, metric names, and phrasing such a document would use. "
    "Questions are often paraphrased with generic words; translate them into the specific terms engineers, sales or ops "
    "staff would actually write.\n"
    "Output format:\nPASSAGE: <2-4 sentences>\nKEYWORDS: <12-20 comma-separated search keywords and short phrases>"
)


class DenseIndex:
    """Full-corpus bi-encoder index built by build_dense_index.py (chunk vectors, max-sim per document)."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, index_dir: Optional[str] = None, model_dir: Optional[str] = None, doc_sources: Optional[Dict[str, str]] = None):
        import json as _json
        import torch
        from transformers import AutoTokenizer, AutoModel
        index_dir = index_dir or os.path.join(_curr_dir, "data", "dense_index")
        meta = _json.load(open(os.path.join(index_dir, "meta.json")))
        model_dir = model_dir or os.path.join(_root_dir, "models", meta["model"])
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        n, dim = meta["n_chunks"], meta["dim"]
        vec = np.fromfile(os.path.join(index_dir, "vectors.f16"), dtype=np.float16, count=n * dim).reshape(n, dim)
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.vectors_dev = torch.from_numpy(vec).to(self.device, dtype=dtype) if self.device != "cpu" else torch.from_numpy(vec).float()
        del vec
        with open(os.path.join(index_dir, "chunk_doc_ids.txt")) as f:
            self.chunk_ids = f.read().splitlines()[:n]
        self.src_tensors = {}
        if doc_sources:
            by_src: Dict[str, List[int]] = {}
            for ci, did in enumerate(self.chunk_ids):
                st = doc_sources.get(did)
                if st:
                    by_src.setdefault(st, []).append(ci)
            for st, cidxs in by_src.items():
                self.src_tensors[st] = torch.tensor(cidxs, dtype=torch.long, device=self.vectors_dev.device)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir, torch_dtype=dtype).to(self.device).eval()

    def embed(self, texts: List[str]):
        with self.torch.inference_mode():
            enc = self.tok([self.QUERY_PREFIX + t for t in texts], padding=True, truncation=True, max_length=256,
                           return_tensors="pt").to(self.device)
            e = self.model(**enc).last_hidden_state[:, 0]
            return self.torch.nn.functional.normalize(e.float(), dim=-1)

    def search_many(self, texts: List[str], k: int = 100) -> List[List[Tuple[str, float]]]:
        if not texts:
            return []
        Q_dev = self.embed(texts).to(self.vectors_dev.device, dtype=self.vectors_dev.dtype)
        n = self.vectors_dev.shape[0]
        block = 500000
        top_vals, top_idx = [], []
        m = min(k * 4, block)
        with self.torch.inference_mode():
            for s in range(0, n, block):
                v = self.vectors_dev[s:s + block]
                sims = (v @ Q_dev.T).float()
                tv, ti = self.torch.topk(sims, min(m, sims.shape[0]), dim=0)
                top_vals.append(tv.cpu())
                top_idx.append(ti.cpu() + s)
        vals = self.torch.cat(top_vals, dim=0)
        idxs = self.torch.cat(top_idx, dim=0)
        tv, ti = self.torch.topk(vals, min(k * 4, vals.shape[0]), dim=0)
        ti = idxs.gather(0, ti)
        results = []
        for q_i in range(len(texts)):
            out, seen = [], set()
            for s, idx in zip(tv[:, q_i].tolist(), ti[:, q_i].tolist()):
                did = self.chunk_ids[idx]
                if did not in seen:
                    seen.add(did)
                    out.append((did, s))
                    if len(out) >= k:
                        break
            results.append(out)
        return results

    def search_source(self, texts: List[str], source_type: str, k: int = 80) -> List[List[Tuple[str, float]]]:
        """Dense search restricted to a single corpus `source_type`."""
        if not texts or source_type not in self.src_tensors:
            return [[] for _ in texts]
        idx_t = self.src_tensors[source_type]
        Q_dev = self.embed(texts).to(self.vectors_dev.device, dtype=self.vectors_dev.dtype)
        with self.torch.inference_mode():
            sub_v = self.vectors_dev.index_select(0, idx_t)
            sims = (sub_v @ Q_dev.T).float()
            tv, ti = self.torch.topk(sims, min(k * 4, sims.shape[0]), dim=0)
            orig_i = idx_t[ti].cpu()
            tv = tv.cpu()
        results = []
        for q_i in range(len(texts)):
            out, seen = [], set()
            for s, idx in zip(tv[:, q_i].tolist(), orig_i[:, q_i].tolist()):
                did = self.chunk_ids[idx]
                if did not in seen:
                    seen.add(did)
                    out.append((did, s))
                    if len(out) >= k:
                        break
            results.append(out)
        return results

    def search(self, text: str, k: int = 100) -> List[Tuple[str, float]]:
        return self.search_many([text], k=k)[0]


class GenericRetriever:
    def __init__(
        self,
        db_path: Optional[str] = None,
        llm=None,
        use_reranker: bool = True,
        use_dense: bool = True,
        use_coarse: bool = True,
    ):
        self.db_path = db_path or os.path.join(_curr_dir, "data", "enterprise_corpus.db")
        self.conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        self.conn.execute("PRAGMA mmap_size = 3000000000;")
        self.conn.execute("PRAGMA cache_size = -256000;")
        self.doc_sources = self._load_doc_sources()
        self.known_sources = set(self.doc_sources.values()) if self.doc_sources else self._discover_source_types()
        src_counts = Counter(self.doc_sources.values())
        tot_src_docs = max(1, sum(src_counts.values()))
        self.minority_sources = sorted([st for st, cnt in src_counts.items() if cnt < tot_src_docs * 0.15])
        self.background_terms, self.frequent_terms = self._estimate_corpus_df_tiers()
        self.dense = None
        if use_dense and os.path.exists(os.path.join(_curr_dir, "data", "dense_index", "meta.json")):
            self.dense = DenseIndex(doc_sources=self.doc_sources)
        self.llm = llm
        self.coarse = None
        bge_base_dir = os.path.join(_root_dir, "models", "bge-base-en-v1.5")
        if use_reranker and use_coarse and os.path.exists(os.path.join(bge_base_dir, "config.json")):
            self.coarse = CoarseBiEncoder(bge_base_dir)
        self.reranker = None
        if use_reranker:
            v2 = os.path.join(_root_dir, "models", "bge-reranker-v2-m3")
            if os.environ.get("ERAG_RERANKER", "v2m3") == "v2m3" and os.path.exists(os.path.join(v2, "config.json")):
                self.reranker = TorchReranker(v2)
            else:
                self.reranker = BGEReranker()

    def _load_doc_sources(self) -> Dict[str, str]:
        try:
            rows = self.conn.execute("SELECT doc_id, lower(source_type) FROM docs_meta WHERE source_type IS NOT NULL").fetchall()
            return {r[0]: r[1] for r in rows if r[0] and r[1]}
        except Exception:
            return {}

    def _discover_source_types(self) -> Set[str]:
        try:
            rows = self.conn.execute("SELECT DISTINCT lower(source_type) FROM docs_meta WHERE source_type IS NOT NULL").fetchall()
            return {r[0] for r in rows if r[0]}
        except Exception:
            return set()

    def _estimate_corpus_df_tiers(self, n_sample: int = 2800) -> Tuple[Set[str], Set[str]]:
        try:
            max_row = self.conn.execute("SELECT max(rowid) FROM docs_meta").fetchone()[0] or 0
            if max_row <= 0:
                return set(), set()
            step = max(1, max_row // n_sample)
            rids = list(range(1, max_row + 1, step))[:n_sample]
            rows = []
            for s in range(0, len(rids), 450):
                sub = rids[s:s + 450]
                ph = ",".join("?" for _ in sub)
                rows.extend(self.conn.execute(
                    f"SELECT title, substr(text, 1, 850) FROM docs_meta WHERE rowid IN ({ph})", sub
                ).fetchall())
            df = Counter()
            for title, snippet in rows:
                df.update(set(re.findall(r"[a-z0-9]{2,}", ((title or "") + " " + (snippet or "")).lower())))
            n_r = max(1, len(rows))
            bg = {w for w, c in df.items() if c >= n_r * 0.10}
            freq = {w for w, c in df.items() if c >= n_r * 0.022}
            return bg, freq
        except Exception:
            return set(), set()

    def _stratify_by_minority_source(self, id_list: List[str], per_source: int = 16) -> List[str]:
        if not id_list or not self.minority_sources:
            return []
        min_set = set(self.minority_sources)
        buckets: Dict[str, List[str]] = {st: [] for st in self.minority_sources}
        for did in id_list:
            st = self.doc_sources.get(did)
            if st in min_set and len(buckets[st]) < per_source:
                buckets[st].append(did)
        out: List[str] = []
        seen: Set[str] = set()
        for depth in range(per_source):
            for st in self.minority_sources:
                if depth < len(buckets[st]):
                    d = buckets[st][depth]
                    if d not in seen:
                        seen.add(d)
                        out.append(d)
        return out

    def bm25_ids(self, fts_q: str, k: int) -> List[str]:
        if not fts_q:
            return []
        try:
            rows = self.conn.execute(
                "SELECT doc_id FROM docs_fts WHERE docs_fts MATCH ? "
                "ORDER BY bm25(docs_fts, 0.0, 5.0, 10.0, 0.0) LIMIT ?", (fts_q, k)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [r[0] for r in rows]

    def bm25(self, fts_q: str, k: int) -> List[Doc]:
        return self.fetch(self.bm25_ids(fts_q, k))

    def expand(self, question: str) -> Tuple[str, str]:
        if not self.llm:
            return "", ""
        out = self.llm.chat(EXPANSION_SYSTEM, f"Question: {question}", max_tokens=220, temperature=0.0)
        passage, keywords = "", ""
        m = re.search(r"PASSAGE:\s*(.*?)(?:\n\s*KEYWORDS:|$)", out, re.S | re.I)
        if m:
            passage = m.group(1).strip()
        m = re.search(r"KEYWORDS:\s*(.*)$", out, re.S | re.I)
        if m:
            keywords = m.group(1).strip()
        if not passage and not keywords:
            passage = out.strip()
        return passage, keywords

    def fetch(self, doc_ids: List[str]) -> List[Doc]:
        if not doc_ids:
            return []
        out_map = {}
        for s in range(0, len(doc_ids), 450):
            sub = doc_ids[s:s + 450]
            ph = ",".join("?" for _ in sub)
            rows = self.conn.execute(
                f"SELECT doc_id, title, text, source_type FROM docs_meta WHERE doc_id IN ({ph})",
                list(sub),
            ).fetchall()
            for r in rows:
                out_map[r[0]] = Doc(*r)
        return [out_map[d] for d in doc_ids if d in out_map]

    @staticmethod
    def rrf_ids(id_lists: List[List[str]], k: int = 60, weights: Optional[List[float]] = None) -> List[Tuple[float, str]]:
        scores: Dict[str, float] = {}
        for li, lst in enumerate(id_lists):
            w = weights[li] if weights else 1.0
            for r, did in enumerate(lst):
                scores[did] = scores.get(did, 0.0) + w / (k + r + 1)
        return sorted(((s, did) for did, s in scores.items()), key=lambda x: -x[0])

    @staticmethod
    def rrf(lists: List[List[Doc]], k: int = 60, weights: Optional[List[float]] = None) -> List[Tuple[float, Doc]]:
        scores, docs = {}, {}
        for li, lst in enumerate(lists):
            w = weights[li] if weights else 1.0
            for r, d in enumerate(lst):
                scores[d.doc_id] = scores.get(d.doc_id, 0.0) + w / (k + r + 1)
                docs[d.doc_id] = d
        return sorted(((s, docs[i]) for i, s in scores.items()), key=lambda x: -x[0])

    @staticmethod
    def diversify_tail(
        ranked: List[Doc],
        ce_map: Dict[str, float],
        sub_qs: List[str],
        explicit_sources: Optional[List[Tuple[str, str]]] = None,
        top_k: int = 10,
    ) -> List[Doc]:
        if len(ranked) <= top_k or top_k <= 8 or explicit_sources:
            return ranked[:top_k]

        keep_head = 8
        target_head10 = min(top_k, 10)
        selected = list(ranked[:keep_head])
        sel_ids = {d.doc_id for d in selected}
        src_counts = Counter(d.source_type for d in selected if d.source_type)
        if max(src_counts.values(), default=0) >= 4 or len(sub_qs) >= 2:
            ce_anchor = ce_map.get(selected[-1].doc_id, 0.0)
            window = ranked[keep_head:min(len(ranked), 22)]
            while len(selected) < target_head10:
                best_cand = None
                best_val = -1e9
                for rank_offset, d in enumerate(window):
                    if d.doc_id in sel_ids:
                        continue
                    ce_s = ce_map.get(d.doc_id, -10.0)
                    if rank_offset <= 1 and ce_s > 0.35:
                        best_cand = d
                        break
                    base = -0.42 * rank_offset + 0.30 * (ce_s - ce_anchor)
                    bonus = 0.85 if (ce_s >= max(-1.8, ce_anchor - 1.5) and d.source_type and src_counts[d.source_type] == 0) else 0.0
                    if base + bonus > best_val:
                        best_val = base + bonus
                        best_cand = d
                if best_cand is None:
                    break
                selected.append(best_cand)
                sel_ids.add(best_cand.doc_id)
                if best_cand.source_type:
                    src_counts[best_cand.source_type] += 1

        for d in ranked:
            if len(selected) >= top_k:
                break
            if d.doc_id not in sel_ids:
                selected.append(d)
                sel_ids.add(d.doc_id)

        return selected[:top_k]

    def retrieve(
        self,
        question: str,
        top_k: int = 14,
        rerank_pool: int = 300,
        expansion: Optional[Tuple[str, str]] = None,
        translation: Optional[Tuple[str, str]] = None,
        aliases: Optional[Tuple[str, str]] = None,
    ):
        exp = expansion if expansion is not None else self.expand(question)
        passage, keywords = exp
        tech_rewrite, syn_terms = translation if translation is not None else ("", "")
        _, alias_terms = aliases if aliases is not None else ("", "")

        # 1. Strict Proven Core Consensus (slots 0..87 preserved verbatim!)
        bq_wide = self.bm25_ids(build_fts_query(question, max_terms=40), 950)
        bq = bq_wide[:400]
        kw_terms = [t.strip().lower() for t in re.split(r"[,;\n]", keywords) if len(t.strip()) > 1] if keywords else []
        bkw = self.bm25_ids(" OR ".join(_fts_escape(t) for t in kw_terms[:25]), 360) if kw_terms else []

        dq, dqp, dqr, dtech, dalias = [], [], [], [], []
        d_queries = [question, f"{question} {passage}".strip()]
        has_tr = bool(tech_rewrite or syn_terms)
        if has_tr:
            d_queries.append(f"{question} {tech_rewrite} {syn_terms}".strip())
            d_queries.append(f"{tech_rewrite} {syn_terms}".strip())
        if alias_terms:
            d_queries.append(f"{question} {alias_terms[:450]}".strip())

        if self.dense is not None:
            d_res = self.dense.search_many(d_queries, 520)
            dq = [d for d, _ in d_res[0]]
            dqp = [d for d, _ in d_res[1]]
            idx_d = 2
            if has_tr:
                dqr = [d for d, _ in d_res[idx_d]]
                dtech = [d for d, _ in d_res[idx_d + 1]]
                idx_d += 2
            if alias_terms:
                dalias = [d for d, _ in d_res[idx_d]]

        anc_q = build_rare_anchor_fts(question, self.background_terms)
        anc_ids = self.bm25_ids(anc_q, 200) if anc_q else []

        sub_qs = split_subqueries(question)
        merged_sub: List[str] = []
        if sub_qs:
            seen_s = set()
            sub_lists = [self.bm25_ids(build_fts_query(sq, max_terms=22), 100) for sq in sub_qs]
            for depth in range(100):
                for sl in sub_lists:
                    if depth < len(sl) and sl[depth] not in seen_s:
                        seen_s.add(sl[depth])
                        merged_sub.append(sl[depth])

        core_lists = [bq] + ([bkw[:280]] if bkw else []) + ([dq[:400], dqp[:400]] if self.dense is not None else [])
        core_weights = [3.5] + ([1.0] if bkw else []) + ([1.5, 1.0] if self.dense is not None else [])
        if anc_ids:
            core_lists.append(anc_ids[:180])
            core_weights.append(0.75)
        if merged_sub:
            core_lists.append(merged_sub)
            core_weights.append(0.65)

        core_fused = self.rrf_ids(core_lists, weights=core_weights)
        core_cap = min(88, rerank_pool)
        pool_ids = [did for _, did in core_fused[:core_cap]]
        seen = set(pool_ids)

        # 2. Explicit source-platform rescue
        explicit_sources = detect_explicit_sources(question, self.known_sources)
        src_rescue: List[str] = []
        for st, sq in explicit_sources:
            if self.dense is not None:
                sq_views = [sq]
                if has_tr:
                    sq_views.append(f"{sq} {tech_rewrite} {syn_terms}".strip())
                    sq_views.append(f"{tech_rewrite} {syn_terms}".strip())
                for sh in self.dense.search_source(sq_views, st, k=80):
                    src_rescue.extend([d for d, _ in sh])
            filt_words = " ".join(w for w in sq.lower().split() if w.strip("?.,()-") not in self.background_terms)
            cq = build_fts_query(filt_words, max_terms=32)
            if cq:
                src_rescue.extend(self.bm25_ids(f'source_type:"{st}" AND {{title text}} : ({cq})', 95))
        for d in src_rescue:
            if d not in seen and len(pool_ids) < min(rerank_pool, core_cap + 45):
                seen.add(d)
                pool_ids.append(d)

        # 3. High-IDF rare/conjunction + Phrase-Alias + Minority-Source Stratified Discovery + Extended RRF
        rare_q_fts, conj_q_fts = build_high_idf_fts(question, self.frequent_terms, self.background_terms)
        brare_q = self.bm25_ids(rare_q_fts, 340) if rare_q_fts else []
        bconj_q = self.bm25_ids(conj_q_fts, 320) if conj_q_fts else []

        syn_list = [t.strip().lower() for t in re.split(r"[,;\n]", syn_terms) if len(t.strip()) > 1] if syn_terms else []
        bsyn_p = self.bm25_ids(" OR ".join(_fts_escape(t) for t in syn_list[:25]), 300) if syn_list else []
        bsyn_w = self.bm25_ids(build_fts_query(f"{syn_terms} {tech_rewrite}".strip(), max_terms=34), 420) if has_tr else []

        alias_list = [t.strip().lower() for t in re.split(r"[,;\n]", alias_terms) if 1 < len(t.strip()) <= 40] if alias_terms else []
        balias_p = self.bm25_ids(" OR ".join(_fts_escape(t) for t in list(dict.fromkeys(alias_list))[:26]), 300) if alias_list else []

        strat_bm25 = self._stratify_by_minority_source(bq_wide, per_source=16)
        strat_dense: List[str] = []
        if self.dense is not None and self.minority_sources:
            per_st_hits: Dict[str, List[str]] = {}
            for st in self.minority_sources:
                st_res = self.dense.search_source(d_queries[:3], st, k=22)
                merged_st, seen_st = [], set()
                for depth in range(22):
                    for lst in st_res:
                        if depth < len(lst) and lst[depth][0] not in seen_st:
                            seen_st.add(lst[depth][0])
                            merged_st.append(lst[depth][0])
                per_st_hits[st] = merged_st[:20]
            for depth in range(20):
                for st in self.minority_sources:
                    if depth < len(per_st_hits[st]):
                        strat_dense.append(per_st_hits[st][depth])

        # Sniper slots strictly over global lexical/semantic/alias channels
        sniper_lists = [lst for lst in (bconj_q, brare_q, bsyn_p, bsyn_w[:350], balias_p, dqr, dalias, bkw) if lst]
        for depth in range(38):
            if len(pool_ids) >= min(rerank_pool, core_cap + 115):
                break
            for lst in sniper_lists:
                if depth < len(lst) and lst[depth] not in seen:
                    seen.add(lst[depth])
                    pool_ids.append(lst[depth])
                    if len(pool_ids) >= min(rerank_pool, core_cap + 115):
                        break

        ext_lists: List[List[str]] = []
        ext_weights: List[float] = []
        for lst, w in [
            (bq_wide[:750], 3.0), (brare_q, 1.25), (bconj_q, 1.15), (bkw, 1.05),
            (dq, 1.5), (dqp, 1.1), (dqr, 1.35), (dtech, 0.90), (dalias, 1.15),
            (bsyn_p, 1.05), (bsyn_w[:450], 1.05), (balias_p, 1.05),
            (strat_bm25, 0.95), (strat_dense, 1.00),
            (anc_ids, 0.80), (merged_sub, 0.65), (src_rescue, 1.25),
        ]:
            if lst:
                ext_lists.append(lst)
                ext_weights.append(w)

        ext_fused = self.rrf_ids(ext_lists, weights=ext_weights)
        ext_score_map = {did: sc for sc, did in ext_fused}
        for _, did in ext_fused:
            if len(pool_ids) >= rerank_pool:
                break
            if did not in seen:
                seen.add(did)
                pool_ids.append(did)

        pool = self.fetch(pool_ids)
        if not pool:
            return [], exp, {}

        if self.reranker:
            fine_chunks: List[str] = []
            fine_owners: List[int] = []
            coarse_chunks: List[str] = []
            coarse_meta: List[Tuple[int, str]] = []  # (di, role in {'dz','mid_core','resc'})

            for di, d in enumerate(pool):
                if di < 36:
                    base_chs, dead_wins = chunk_doc_for_ce(d, chunk_chars=1520, stride=1350, max_chunks=4)
                    fine_chunks.extend(base_chs)
                    fine_owners.extend([di] * len(base_chs))
                    for dw in dead_wins:
                        coarse_chunks.append(dw)
                        coarse_meta.append((di, "dz"))
                elif di < 72:
                    base_chs, dead_wins = chunk_doc_for_ce(d, chunk_chars=1520, stride=1350, max_chunks=2)
                    fine_chunks.extend(base_chs)
                    fine_owners.extend([di] * len(base_chs))
                    for dw in dead_wins:
                        coarse_chunks.append(dw)
                        coarse_meta.append((di, "dz"))
                else:
                    r_wins = chunk_rescue_even_windows(d, chunk_chars=1480, max_windows=5)
                    for rw in r_wins:
                        coarse_chunks.append(rw)
                        coarse_meta.append((di, "resc"))

            coarse_max_by_di: Dict[int, float] = {}
            if coarse_chunks and self.coarse is not None:
                q_views = [
                    question,
                    f"{question}\n{tech_rewrite} {syn_terms}".strip() if has_tr else question,
                    f"{question}\n{alias_terms[:350]} {passage}".strip() if (alias_terms or passage) else question,
                ]
                q_emb = self.coarse.embed(q_views, is_query=True, max_length=240, batch=8)
                c_emb = self.coarse.embed(coarse_chunks, is_query=False, max_length=304, batch=144)
                sims = (c_emb @ q_emb.T)
                c_scores = (0.48 * sims[:, 0] + 0.30 * sims[:, 1] + 0.22 * sims[:, 2]).cpu().tolist()

                core_dz_by_di: Dict[int, List[Tuple[float, str]]] = {}
                resc_by_di: Dict[int, List[Tuple[float, str]]] = {}
                for idx_c, sc in enumerate(c_scores):
                    di, role = coarse_meta[idx_c]
                    if sc > coarse_max_by_di.get(di, -1e9):
                        coarse_max_by_di[di] = sc
                    if role == "dz":
                        core_dz_by_di.setdefault(di, []).append((sc, coarse_chunks[idx_c]))
                    else:
                        resc_by_di.setdefault(di, []).append((sc, coarse_chunks[idx_c]))

                for di, items in core_dz_by_di.items():
                    fine_chunks.append(max(items, key=lambda x: x[0])[1])
                    fine_owners.append(di)

                resc_docs_sorted = sorted(resc_by_di.items(), key=lambda kv: -max(x[0] for x in kv[1]))
                for di, items in resc_docs_sorted[:195]:
                    fine_chunks.append(max(items, key=lambda x: x[0])[1])
                    fine_owners.append(di)
                added_second = 0
                for di, items in resc_docs_sorted:
                    if len(items) >= 2:
                        s_items = sorted(items, key=lambda x: -x[0])
                        fine_chunks.append(s_items[1][1])
                        fine_owners.append(di)
                        added_second += 1
                        if added_second >= 26:
                            break
            elif coarse_chunks:
                fine_chunks.extend(coarse_chunks[:150])
                fine_owners.extend([m[0] for m in coarse_meta[:150]])

            logits = self.reranker.score(question, fine_chunks, max_length=432, batch=48)
            raw_ce_by_di: Dict[int, float] = {}
            best_chunk_by_di: Dict[int, str] = {}
            for ch_txt, di, lg in zip(fine_chunks, fine_owners, logits):
                if lg > raw_ce_by_di.get(di, -1e9):
                    raw_ce_by_di[di] = lg
                    best_chunk_by_di[di] = ch_txt

            ce_by_di = dict(raw_ce_by_di)
            max_raw_ce = max(raw_ce_by_di.values(), default=-15.0)
            bridge_rank: List[Doc] = []
            if (has_tr or alias_terms) and max_raw_ce < 4.20 and best_chunk_by_di:
                cand_dis = sorted(
                    best_chunk_by_di.keys(),
                    key=lambda i: -max(raw_ce_by_di[i], 6.8 * (coarse_max_by_di.get(i, 0.0) - 0.52)),
                )[:48]
                b_chunks = [best_chunk_by_di[i] for i in cand_dis]
                q_bridge = f"{question}\n{tech_rewrite} {alias_terms[:200]}".strip()
                b_logits = self.reranker.score(q_bridge, b_chunks, max_length=432, batch=48)
                bridge_pairs = sorted(zip(b_logits, cand_dis), key=lambda x: -x[0])
                bridge_rank = [pool[di] for _, di in bridge_pairs]
                for blg, di in bridge_pairs:
                    bridged_adj = blg - 0.90
                    if raw_ce_by_di[di] < 1.15 and blg >= 0.35 and bridged_adj > raw_ce_by_di[di] + 0.70:
                        ce_by_di[di] = 0.35 * raw_ce_by_di[di] + 0.65 * bridged_adj if raw_ce_by_di[di] > -2.0 else bridged_adj - 0.30

            raw_ce = [raw_ce_by_di.get(di, -15.0) for di in range(len(pool))]
            ce = [ce_by_di.get(di, -15.0) for di in range(len(pool))]
            ce_rank = [
                pool[di]
                for di in sorted(
                    range(len(pool)),
                    key=lambda i: (-raw_ce[i], -coarse_max_by_di.get(i, -10.0), -ext_score_map.get(pool[i].doc_id, 0.0)),
                )
            ]

            consensus_rank = sorted(pool, key=lambda d: -ext_score_map.get(d.doc_id, 0.0))

            # Keep `best_r` strictly on global + explicit-source channels (never per-source stratified lists!) so R@1 stays crisp
            all_chans = [lst for lst in (bq, brare_q, bconj_q, bkw, dq, dqp, bsyn_p, bsyn_w[:300], balias_p, dqr, dalias, src_rescue) if lst]
            best_r = {d.doc_id: 999 for d in pool}
            for lst in all_chans:
                for r_i, did in enumerate(lst[:200]):
                    if did in best_r and r_i < best_r[did]:
                        best_r[did] = r_i
            prior_rank = sorted(pool, key=lambda d: (best_r[d.doc_id], -ext_score_map.get(d.doc_id, 0.0)))

            rrf_lists = [ce_rank, consensus_rank, prior_rank]
            rrf_weights = [5.4, 1.15, 0.85]
            if bridge_rank and max_raw_ce < 3.40:
                rrf_lists.append(bridge_rank)
                rrf_weights.append(1.85 if max_raw_ce < 1.25 else 1.15)
            if coarse_max_by_di and max_raw_ce < 2.60:
                coarse_rank = [pool[i] for i in sorted(coarse_max_by_di.keys(), key=lambda i: -coarse_max_by_di[i])[:60]]
                rrf_lists.append(coarse_rank)
                rrf_weights.append(0.95 if max_raw_ce < 1.00 else 0.55)

            final = self.rrf(rrf_lists, k=11, weights=rrf_weights)
            ranked = [d for _, d in final]
            ce_map = {d.doc_id: s for s, d in zip(ce, pool)}

            # When a cross-document counting question explicitly specifies a single platform (e.g. "How many Fireflies transcripts..."),
            # prioritize matching-platform documents across top_k so non-countable platforms do not displace countable items.
            if len(explicit_sources) == 1 and re.match(r"^\s*how\s+many\b", question, re.I):
                target_st = explicit_sources[0][0]
                st_docs = [d for d in ranked if (d.source_type or "").lower() == target_st]
                other_docs = [d for d in ranked if (d.source_type or "").lower() != target_st]
                ranked = (st_docs + other_docs)[:top_k]
            else:
                ranked = self.diversify_tail(ranked, ce_map, sub_qs, explicit_sources=explicit_sources, top_k=top_k)
        else:
            ranked, ce_map = pool[:top_k], {}
        return ranked[:top_k], exp, ce_map
