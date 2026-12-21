"""
Numeric Slab / Threshold Matcher & Massive-Corpus Sparse Pre-Selector for `HSPNet`:
1. Indian & International Numbering Parser (`₹2,00,000`, `Rs. 3,400`, `2.5 lakh`, `1.2 crore`, `19 years`, `20 days`, `3.5%`).
2. Sentence Numeric Slab / Threshold Matcher (`IN_RANGE`, `BELOW_MIN`, `ABOVE_MAX`)
   giving `HSPNet` deterministic precision on fee slabs, limits, age eligibility,
   and TAT thresholds where standard embeddings and cross-encoder rerankers fail.
3. Pluggable Domain Synonym & Acronym Expander (with full retail banking preset) for zero-VectorDB
   pre-windowing on massive 100K+ token corpora.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple


NUMERIC_STATE_NONE = 0
NUMERIC_STATE_IN_RANGE = 1
NUMERIC_STATE_BELOW_MIN = 2
NUMERIC_STATE_ABOVE_MAX = 3
NUM_NUMERIC_STATES = 4

# Banking colloquialism & acronym expansion map (replaces external dense embedding recall on huge doc dumps)
BANKING_SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("fd", "fixed deposit", "term deposit", "time deposit"),
    ("rd", "recurring deposit", "monthly installment deposit"),
    ("premature", "prematurely", "early", "withdraw", "withdrawal", "liquidate", "liquidation", "close", "break", "foreclose", "foreclosure", "prepayment", "close before maturity"),
    ("penalty", "penal", "charge", "charges", "fee", "fees", "deduction"),
    ("cut", "debited", "deducted", "auto reversal", "failed", "pending", "refund"),
    ("bounce", "bounced", "dishonour", "dishonoured", "returned unpaid", "insufficient funds"),
    ("hotlist", "block", "lost", "stolen", "compromised", "unauthorized", "zero liability"),
    ("autopay", "auto debit", "mandate", "standing instruction", "nach", "ecs", "recurring"),
    ("mab", "amb", "min balance", "minimum balance", "average monthly balance", "non maintenance"),
    ("minimum", "min", "lowest"),
    ("maximum", "max", "highest"),
    ("repatriate", "repatriation", "outward remittance", "15ca", "15cb", "swift", "abroad"),
    ("tds", "tax", "taxable", "income tax", "tax exempt"),
    ("rekyc", "kyc", "freeze", "debit freeze", "dormant", "inoperative"),
    ("nominee", "nomination", "deceased", "death claim", "survivorship", "legal heir"),
    ("neft", "rtgs", "imps", "fund transfer", "beneficiary", "payee", "cooling period"),
    ("rent", "rental", "rentals", "levied", "collected", "annual"),
    ("reload", "reloaded", "load", "topup", "netbanking", "prepaid"),
    ("eligible", "eligibility", "criteria", "apply", "applicant", "years"),
    ("documents", "documentation", "proof", "identity", "address", "passport", "aadhaar", "pan"),
)

_PREFILTER_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in", "on",
    "for", "with", "at", "by", "from", "about", "as", "into", "what", "which", "who", "whom",
    "how", "when", "where", "why", "can", "could", "will", "would", "should", "may", "might",
    "do", "does", "did", "i", "my", "me", "you", "your", "it", "its", "this", "that", "and",
    "or", "if", "any", "there", "add", "get", "offer", "offers", "does",
}

_TERM_TO_EXPANSIONS: Dict[str, List[str]] = {}
for grp in BANKING_SYNONYM_GROUPS:
    for term in grp:
        _TERM_TO_EXPANSIONS[term] = [t for t in grp if t != term]


def parse_localized_number(num_str: str, multiplier_word: str = "") -> Optional[float]:
    """Parses Indian (`2,00,000`) and international (`200,000`) numeric strings + `lakh`/`crore`/`k`."""
    cleaned = (num_str or "").replace(",", "").strip()
    if not cleaned:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    mult = (multiplier_word or "").strip().lower()
    if mult in {"lakh", "lakhs", "lac", "lacs"}:
        val *= 100_000.0
    elif mult in {"crore", "crores", "cr"}:
        val *= 10_000_000.0
    elif mult in {"thousand", "k"}:
        val *= 1_000.0
    elif mult in {"million", "mn"}:
        val *= 1_000_000.0
    return val


# Typed value extractors: currency ("currency"), age_years ("years"), duration_days ("days"), percent ("pct")
_CURRENCY_VAL_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(lakh|lakhs|lac|lacs|crore|crores|thousand|k|million))?\b"
    r"|\b(\d+(?:\.\d+)?)\s*(lakh|lakhs|lac|lacs|crore|crores)\b",
    re.IGNORECASE,
)
_YEARS_VAL_RE = re.compile(r"\b(\d{1,3}(?:\.\d+)?)\s*(?:years?|yrs?|yr\s+old|years?\s+old)\b", re.IGNORECASE)
_DAYS_VAL_RE = re.compile(r"\b(\d{1,3})\s*(?:working\s+|business\s+|calendar\s+)?days?\b", re.IGNORECASE)


def extract_typed_values(text: str) -> Dict[str, List[float]]:
    """Extracts typed quantities `{unit_type: [values...]}` from a user query or banking sentence."""
    out: Dict[str, List[float]] = {}
    for m in _CURRENCY_VAL_RE.finditer(text or ""):
        num_part = m.group(1) or m.group(3)
        mult_part = m.group(2) or m.group(4) or ""
        v = parse_localized_number(num_part, mult_part)
        if v is not None:
            out.setdefault("currency", []).append(v)

    for m in _YEARS_VAL_RE.finditer(text or ""):
        v = parse_localized_number(m.group(1))
        if v is not None:
            out.setdefault("years", []).append(v)

    for m in _DAYS_VAL_RE.finditer(text or ""):
        v = parse_localized_number(m.group(1))
        if v is not None:
            out.setdefault("days", []).append(v)

    return out


# Interval / threshold patterns inside policy sentences
_RANGE_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    # Currency intervals: "from ₹501 to ₹5,000" / "₹5,001 - ₹25,000" / "between ₹10,000 and ₹1,00,000"
    (
        "currency",
        re.compile(
            r"(?:from|between)?\s*(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)\s*(lakh|lakhs|crore|crores)?\s*(?:to|and|\-|–)\s*(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(lakh|lakhs|crore|crores)?",
            re.IGNORECASE,
        ),
        "between",
    ),
    (
        "currency",
        re.compile(
            r"(?:up\s+to|upto|below|under|less\s+than|not\s+exceeding|maximum(?:\s+of)?|capped\s+at)\s*(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)\s*(lakh|lakhs|crore|crores)?",
            re.IGNORECASE,
        ),
        "upper",
    ),
    (
        "currency",
        re.compile(
            r"(?:(?:above|over|exceeding|more\s+than|at\s+least)\s*|minimum(?:\s+[^.₹]{0,85}?(?:is|of|:))?\s*)(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)\s*(lakh|lakhs|crore|crores)?",
            re.IGNORECASE,
        ),
        "lower",
    ),
    # Age / Year intervals: "between 21 and 60 years" / "lock-in period of 5 years"
    (
        "years",
        re.compile(r"(?:between|aged?)\s+(\d{1,3})\s+(?:and|to|\-)\s+(\d{1,3})\s*(?:years?|yrs?)", re.IGNORECASE),
        "between_simple",
    ),
    (
        "years",
        re.compile(r"(?:lock[\-\s]?in\s+period\s+of|minimum(?:\s+age|\s+tenure)?(?:\s+is|\s+of)?|at\s+least)\s+(\d{1,3})\s*(?:years?|yrs?)", re.IGNORECASE),
        "lower_simple",
    ),
    # Day thresholds: "within 30 days" / "after 30 days"
    (
        "days",
        re.compile(r"(?:within|up\s+to|upto|under)\s+(\d{1,3})\s*(?:working\s+|calendar\s+)?days?", re.IGNORECASE),
        "upper_simple",
    ),
    (
        "days",
        re.compile(r"(?:after|exceeding|beyond|more\s+than)\s+(\d{1,3})\s*(?:working\s+|calendar\s+)?days?", re.IGNORECASE),
        "lower_simple",
    ),
]


def compute_sentence_numeric_match_id(query_values: Dict[str, List[float]], sentence_text: str) -> int:
    """
    Compares any numeric quantity in the user's question (e.g. '₹3,400', '19 years', '20 days', '₹85,000')
    against explicit numeric slabs/thresholds in `sentence_text`:
      0 = no active slab comparison
      1 = query value falls INSIDE the sentence's slab/threshold
      2 = query value is BELOW the sentence's minimum requirement
      3 = query value is ABOVE the sentence's maximum ceiling
    """
    if not query_values or not sentence_text:
        return NUMERIC_STATE_NONE

    for unit, rx, kind in _RANGE_PATTERNS:
        if unit not in query_values:
            continue
        q_val = query_values[unit][0]
        m = rx.search(sentence_text)
        if not m:
            continue

        if kind == "between":
            lo = parse_localized_number(m.group(1), m.group(2) or "")
            hi = parse_localized_number(m.group(3), m.group(4) or "")
            if lo is not None and hi is not None:
                if q_val < lo:
                    return NUMERIC_STATE_BELOW_MIN
                if q_val > hi:
                    return NUMERIC_STATE_ABOVE_MAX
                return NUMERIC_STATE_IN_RANGE
        elif kind == "upper":
            hi = parse_localized_number(m.group(1), m.group(2) or "")
            if hi is not None:
                return NUMERIC_STATE_IN_RANGE if q_val <= hi else NUMERIC_STATE_ABOVE_MAX
        elif kind == "lower":
            lo = parse_localized_number(m.group(1), m.group(2) or "")
            if lo is not None:
                return NUMERIC_STATE_IN_RANGE if q_val >= lo else NUMERIC_STATE_BELOW_MIN
        elif kind == "between_simple":
            lo = parse_localized_number(m.group(1))
            hi = parse_localized_number(m.group(2))
            if lo is not None and hi is not None:
                if q_val < lo:
                    return NUMERIC_STATE_BELOW_MIN
                if q_val > hi:
                    return NUMERIC_STATE_ABOVE_MAX
                return NUMERIC_STATE_IN_RANGE
        elif kind == "lower_simple":
            lo = parse_localized_number(m.group(1))
            if lo is not None:
                return NUMERIC_STATE_IN_RANGE if q_val >= lo else NUMERIC_STATE_BELOW_MIN
        elif kind == "upper_simple":
            hi = parse_localized_number(m.group(1))
            if hi is not None:
                return NUMERIC_STATE_IN_RANGE if q_val <= hi else NUMERIC_STATE_ABOVE_MAX

    return NUMERIC_STATE_NONE


_COMPOUND_QUERY_SPLIT_RE = re.compile(
    r"\?\s+|(?:\s*,?\s+\b(?:and|or|also)\s+(?=(?:(?:up\s+to|across|under|in|for|on|at|from|by)\s+)?(?:what|how|who|whom|when|where|why|which|whether|can|could|is|are|do|does|will|would|should|may)\b))|(?:\s*,\s+and\s+(?=the\s+[a-z]{3,}))",
    re.IGNORECASE,
)

_STUB_FINITE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|can|could|will|would|shall|should|may|might|must|need|needs|submit|offers?|provides?|applies|apply|charged|levied|collected|determined|requires?|required|allows?|enables?|operates?|attracts?|earns?|open|select|tap|confirm|visit|log|liquidate|avail)\b",
    re.IGNORECASE,
)
_SYNTHETIC_TABLE_PREFIX_FOR_BM25_RE = re.compile(
    r"^(?:\[[^\]]+\]\s*)?(?:under\s+[^,]{2,90},\s*)?for\s+[^']{1,60}'([^']{1,120})'\s*,\s*the\s+[^']{1,60}?\s+is\s+",
    re.IGNORECASE,
)


def split_compound_subqueries(question: str) -> List[str]:
    """Splits a multi-part user question ('How do I X and what Y?') into balanced sub-queries."""
    q = (question or "").strip()
    if not q:
        return []
    parts = [p.strip() for p in _COMPOUND_QUERY_SPLIT_RE.split(q) if p and len(p.strip()) >= 8]
    return parts if len(parts) >= 2 else [q]


def _unwrap_for_bm25_scoring(raw_txt: str) -> str:
    """Removes synthetic repeated table-caption/header boilerplate so BM25 TF isn't inflated by wrapper words."""
    m = _SYNTHETIC_TABLE_PREFIX_FOR_BM25_RE.match(raw_txt)
    if m:
        return f"{m.group(1)} {raw_txt[m.end():]}"
    return raw_txt


def prefilter_massive_corpus_sentences(
    question: str,
    conversation: Optional[Sequence[Dict[str, str]]],
    sentences: Sequence[Dict],
    max_neural_sentences: int = 28,
) -> List[Dict]:
    """
    Fast (<3 ms) Sentence-Granular + Discourse-Coupled Candidate Selector for 500-5,000+ sentence pools.
    Scores every sentence using domain-synonym BM25F + numeric-slab matching, selects the highest-signal
    sentences across ALL retrieved chunks (rather than wasting neural window capacity on irrelevant filler
    sentences inside long chunks), and automatically locks in coupled parent list headers, procedural step
    neighbors, and mandatory 'However/Except/Unless' exception clauses while preserving original global `id`s.
    """
    if len(sentences) <= max_neural_sentences:
        return list(sentences)

    recent_conv = " ".join(str(m.get("content", "")) for m in list(conversation or [])[-4:])
    full_q = f"{recent_conv} {question}".lower()
    raw_q_terms = [t for t in re.findall(r"\b[a-z0-9]{2,}\b", full_q) if t not in _PREFILTER_STOPWORDS]
    if not raw_q_terms:
        raw_q_terms = re.findall(r"\b[a-z0-9]{2,}\b", full_q)

    expanded_q_weights: Dict[str, float] = {}
    q_stem_prefixes: set[str] = set()
    for t in raw_q_terms:
        expanded_q_weights[t] = max(expanded_q_weights.get(t, 0.0), 1.0)
        if len(t) >= 5 and t.isalpha():
            q_stem_prefixes.add(t[:5])
        for syn in _TERM_TO_EXPANSIONS.get(t, []):
            for st in re.findall(r"\b[a-z0-9]{2,}\b", syn):
                if st not in _PREFILTER_STOPWORDS:
                    expanded_q_weights[st] = max(expanded_q_weights.get(st, 0.0), 0.72)

    for phrase, syns in _TERM_TO_EXPANSIONS.items():
        if " " in phrase and phrase in full_q:
            for syn in syns:
                for st in re.findall(r"\b[a-z0-9]{2,}\b", syn):
                    if st not in _PREFILTER_STOPWORDS:
                        expanded_q_weights[st] = max(expanded_q_weights.get(st, 0.0), 0.82)

    n_sents = len(sentences)
    doc_freqs: Counter = Counter()
    sent_tok_lists: List[List[str]] = []
    is_pure_question_or_stub: List[bool] = []
    for s in sentences:
        raw_txt = str(s.get("text", "")).strip()
        sec_ctx = str(s.get("section_context", "")).strip()
        body_no_sec = re.sub(r"^\[[^\]]+\]\s*", "", raw_txt).strip()
        # Include section_context in BM25F scoring text so sentences inside titled FAQ blocks (even after question line) inherit topic match!
        scoring_txt = _unwrap_for_bm25_scoring(f"{sec_ctx} {raw_txt}".strip() if sec_ctx and not raw_txt.startswith("[") else raw_txt)
        toks = re.findall(r"\b[a-z0-9]{2,}\b", scoring_txt.lower())
        sent_tok_lists.append(toks)
        for ut in set(toks):
            doc_freqs[ut] += 1
        # Expand morphological variants present in corpus that share a 5-char stem with query terms
        for ut in set(toks):
            if len(ut) >= 5 and ut[:5] in q_stem_prefixes and ut not in expanded_q_weights:
                expanded_q_weights[ut] = 0.78

        q_pos = body_no_sec.find("?")
        pure_q = body_no_sec.endswith("?") and (q_pos == len(body_no_sec) - 1)
        body_words = body_no_sec.split()
        low_body = body_no_sec.lower()
        degenerate_table_hdr = (
            ("sr.no. is sr.no." in low_body)
            or ("for size 'size'" in low_body)
            or bool(re.search(r"'\s*[a-d]\s*\.?$", low_body))
        )
        orphan_fragment = (
            bool(body_no_sec and body_no_sec[0].islower())
            or low_body.startswith(("click here", "know more", "read more", "explore now"))
            or bool(re.search(r"\b(?:of|for|to|with|by|at|from|bank's)\s*[.!]?$", low_body))
            or bool(re.search(r"\btncs?\b\.?\s*\d*\.?$", low_body))
            or (body_no_sec.endswith("!") and len(body_words) <= 8)
        )
        nav_stub = (
            len(body_words) <= 6
            and not body_no_sec.endswith(":")
            and ":" not in body_no_sec
            and not any(ch.isdigit() for ch in body_no_sec)
            and not s.get("is_exception_clause")
            and s.get("parent_header_id") is None
            and (not s.get("is_bullet_item") or len(body_words) <= 3)
            and not bool(_STUB_FINITE_VERB_RE.search(body_no_sec))
        )
        is_pure_question_or_stub.append(bool(pure_q or nav_stub or degenerate_table_hdr or orphan_fragment))

    avgdl = sum(len(t) for t in sent_tok_lists) / max(1, n_sents)
    sent_counters = [Counter(toks) for toks in sent_tok_lists]

    def _score_term_weights(term_weights: Dict[str, float], q_text_for_nums: str) -> List[float]:
        q_nums_local = extract_typed_values(q_text_for_nums)
        scores_out: List[float] = []
        for idx, counts in enumerate(sent_counters):
            dl = max(1, len(sent_tok_lists[idx]))
            sc = 0.0
            for qt, w in term_weights.items():
                df = doc_freqs.get(qt, 0)
                if df == 0:
                    continue
                idf = math.log(1.0 + (n_sents - df + 0.5) / (df + 0.5))
                tf = counts[qt]
                if tf > 0:
                    sc += w * idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * (dl / avgdl)))
            if q_nums_local and compute_sentence_numeric_match_id(q_nums_local, str(sentences[idx].get("text", ""))) != NUMERIC_STATE_NONE:
                sc += 3.0
            scores_out.append(sc)
        return scores_out

    raw_scores = _score_term_weights(expanded_q_weights, full_q)

    # Transfer standalone FAQ question heading score to its immediate answer sentence(s), and smooth neighbors
    def _smooth_and_mask(base_scores: Sequence[float]) -> List[float]:
        sm = list(base_scores)
        for idx in range(n_sents):
            p_cur = sentences[idx].get("passage_idx", 0)
            if is_pure_question_or_stub[idx]:
                if idx + 1 < n_sents and sentences[idx + 1].get("passage_idx", 0) == p_cur:
                    sm[idx + 1] += 0.85 * base_scores[idx]
                sm[idx] = -1.0
                continue
            adj_best = 0.0
            if idx > 0 and sentences[idx - 1].get("passage_idx", 0) == p_cur:
                adj_best = max(adj_best, base_scores[idx - 1])
            if idx + 1 < n_sents and sentences[idx + 1].get("passage_idx", 0) == p_cur:
                adj_best = max(adj_best, base_scores[idx + 1])
            sm[idx] += 0.22 * adj_best
        return sm

    smoothed_scores = _smooth_and_mask(raw_scores)

    # If the user asked a multi-part question (e.g. "How do I reload my Forex Card AND what protection..."),
    # compute per-subquery rankings and interleave top hits so neither half of the question is starved.
    subqueries = split_compound_subqueries(question)
    subquery_rankings: List[List[int]] = []
    subq_norm_rel = [0.0] * n_sents
    subq_top_set: set[int] = set()
    global_max_sm = max(1e-6, max(smoothed_scores) if smoothed_scores else 1.0)
    for idx_g, sc_g in enumerate(smoothed_scores):
        if sc_g > 0:
            subq_norm_rel[idx_g] = max(subq_norm_rel[idx_g], sc_g / global_max_sm)

    if len(subqueries) >= 2:
        anchor_terms = [
            t for t in re.findall(r"\b[a-z0-9]{3,}\b", subqueries[0].lower())
            if t not in _PREFILTER_STOPWORDS and t not in {"eligible", "eligibility", "apply", "charged", "reload", "online"}
        ]
        for sq_idx, sq in enumerate(subqueries[:4]):
            sq_terms = [t for t in re.findall(r"\b[a-z0-9]{2,}\b", sq.lower()) if t not in _PREFILTER_STOPWORDS]
            sq_weights: Dict[str, float] = {}
            sq_stems: set[str] = set()
            for t in sq_terms:
                sq_weights[t] = 1.0
                if len(t) >= 5 and t.isalpha():
                    sq_stems.add(t[:5])
                for syn in _TERM_TO_EXPANSIONS.get(t, []):
                    for st in re.findall(r"\b[a-z0-9]{2,}\b", syn):
                        if st not in _PREFILTER_STOPWORDS:
                            sq_weights[st] = max(sq_weights.get(st, 0.0), 0.72)
            for ut in doc_freqs:
                if len(ut) >= 5 and ut[:5] in sq_stems and ut not in sq_weights:
                    sq_weights[ut] = 0.78
            if sq_idx > 0:
                for at in anchor_terms:
                    sq_weights.setdefault(at, 0.38)
            sq_smoothed = _smooth_and_mask(_score_term_weights(sq_weights, sq.lower()))
            sq_rank = sorted(range(n_sents), key=lambda i, s_arr=sq_smoothed: s_arr[i], reverse=True)
            subquery_rankings.append(sq_rank)
            sq_max = max(1e-6, sq_smoothed[sq_rank[0]]) if sq_rank else 1.0
            if sq_max >= 4.5:
                for r_pos, r_idx in enumerate(sq_rank[:12]):
                    if sq_smoothed[r_idx] > 0:
                        rel_v = sq_smoothed[r_idx] / sq_max
                        subq_norm_rel[r_idx] = max(subq_norm_rel[r_idx], rel_v)
                        if r_pos < 2 and rel_v >= 0.62:
                            subq_top_set.add(r_idx)

    orig_id_to_idx = {int(s["id"]): idx for idx, s in enumerate(sentences)}
    exc_children: Dict[int, List[int]] = {}
    bullet_children: Dict[int, List[int]] = {}
    passage_members: Dict[int, List[int]] = {}
    for idx, s in enumerate(sentences):
        p_idx_val = int(s.get("passage_idx", 0))
        passage_members.setdefault(p_idx_val, []).append(idx)
        if s.get("is_exception_clause") and s.get("modifies_sentence_id") is not None:
            mod_id = int(s["modifies_sentence_id"])
            if mod_id in orig_id_to_idx:
                exc_children.setdefault(orig_id_to_idx[mod_id], []).append(idx)
        if s.get("parent_header_id") is not None:
            hdr_id = int(s["parent_header_id"])
            if hdr_id in orig_id_to_idx:
                bullet_children.setdefault(orig_id_to_idx[hdr_id], []).append(idx)

    ranked_overall = sorted(range(n_sents), key=lambda i: smoothed_scores[i], reverse=True)
    if subquery_rankings:
        # Round-robin interleave top hits from each sub-query + overall ranking so multi-part questions have full recall
        ranked_indices = []
        seen_r: set[int] = set()
        streams = subquery_rankings + [ranked_overall]
        max_len_s = max(len(st) for st in streams)
        for pos in range(max_len_s):
            for st in streams:
                if pos < len(st) and st[pos] not in seen_r:
                    seen_r.add(st[pos])
                    ranked_indices.append(st[pos])
    else:
        ranked_indices = ranked_overall
    kept_set: set[int] = set()
    kept_list: List[int] = []
    seen_norm_texts: set[str] = set()

    # Map normalized body signature -> best index that carries explicit `[Section]` context if duplicate copies exist
    sig_to_pref_idx: Dict[str, int] = {}
    for idx_s, s_item in enumerate(sentences):
        t_s = str(s_item.get("text", "")).strip()
        sig_s = re.sub(r"\W+", "", re.sub(r"^\[[^\]]+\]\s*", "", t_s).lower())
        if not sig_s:
            continue
        if sig_s not in sig_to_pref_idx or (t_s.startswith("[") and not str(sentences[sig_to_pref_idx[sig_s]].get("text", "")).startswith("[")):
            sig_to_pref_idx[sig_s] = idx_s

    def _norm_sig(i: int) -> str:
        raw_t = re.sub(r"^\[[^\]]+\]\s*", "", str(sentences[i].get("text", ""))).lower()
        raw_t = re.sub(r"^under\s+[^,]{2,90},\s*", "", raw_t)
        return re.sub(r"\W+", "", raw_t)

    def _add(i: int):
        if 0 <= i < n_sents and len(kept_list) < max_neural_sentences:
            sig = _norm_sig(i)
            if sig and sig in seen_norm_texts:
                return
            # Prefer the `[Section]`-prefixed duplicate copy when both JSON-LD FAQ and raw DOM copy exist on page
            target_i = sig_to_pref_idx.get(sig, i) if (sig and not is_pure_question_or_stub[sig_to_pref_idx.get(sig, i)]) else i
            if target_i in kept_set:
                return
            if sig:
                seen_norm_texts.add(sig)
            kept_set.add(target_i)
            kept_list.append(target_i)

    for idx in ranked_indices:
        if len(kept_list) >= max_neural_sentences or smoothed_scores[idx] < 0:
            break
        s_obj = sentences[idx]
        p_hdr = s_obj.get("parent_header_id")
        if p_hdr is not None and int(p_hdr) in orig_id_to_idx:
            _add(orig_id_to_idx[int(p_hdr)])
        if s_obj.get("has_dangling_pronoun") and idx > 0 and sentences[idx - 1].get("passage_idx") == s_obj.get("passage_idx"):
            if not is_pure_question_or_stub[idx - 1]:
                _add(idx - 1)
        _add(idx)
        # Keep short 2–4 sentence FAQ answer blocks intact when sentence 0 carried the `[FAQ Heading]` prefix
        p_mems = passage_members.get(int(s_obj.get("passage_idx", 0)), [])
        if 2 <= len(p_mems) <= 4 and idx == p_mems[0] and len(kept_list) <= 12:
            for sib_i in p_mems[1:]:
                if not is_pure_question_or_stub[sib_i] and len(kept_list) < max_neural_sentences - 2:
                    _add(sib_i)
        # If this top-ranked sentence is a checklist/document-list intro ("following documents", "list of documents", "as follows"),
        # bring its non-stub sibling checklist items from the same passage so multi-row tables stay complete
        s_txt_low = str(s_obj.get("text", "")).lower()
        if len(kept_list) <= 10 and (
            "following documents" in s_txt_low
            or "list of documents" in s_txt_low
            or "documents required" in s_txt_low and s_txt_low.rstrip().endswith(":")
        ):
            for sib_i in passage_members.get(int(s_obj.get("passage_idx", 0)), []):
                sib_obj = sentences[sib_i]
                sib_is_real_item = bool(sib_obj.get("is_bullet_item")) or len(str(sib_obj.get("text", "")).split()) >= 5
                if sib_i > idx and sib_is_real_item and not is_pure_question_or_stub[sib_i] and len(kept_list) < max_neural_sentences - 4:
                    _add(sib_i)
        for b_i in bullet_children.get(idx, [])[:8]:
            if not is_pure_question_or_stub[b_i]:
                _add(b_i)
        for exc_i in exc_children.get(idx, []):
            _add(exc_i)

    # Group kept sentences by passage_idx:
    # - Within each passage, sort by index ascending so header -> bullet -> exception flow stays intact.
    # - Order passage groups by best BM25F score descending so highest-signal passages pack into Window 0 first
    #   and are never truncated out by low-ID distractor passages.
    by_passage: Dict[int, List[int]] = {}
    for i in kept_list:
        p_id = int(sentences[i].get("passage_idx", i))
        by_passage.setdefault(p_id, []).append(i)
    for p_id in by_passage:
        by_passage[p_id].sort()

    ordered_passages = sorted(
        by_passage.keys(),
        key=lambda p_id: max(smoothed_scores[i] for i in by_passage[p_id]),
        reverse=True,
    )
    ordered_indices = [i for p_id in ordered_passages for i in by_passage[p_id]]
    out_sents: List[Dict] = []
    for i in ordered_indices:
        d_copy = dict(sentences[i])
        d_copy["_bm25_rel"] = round(float(subq_norm_rel[i]), 4)
        d_copy["_is_subq_top"] = bool(i in subq_top_set)
        out_sents.append(d_copy)
    return out_sents
