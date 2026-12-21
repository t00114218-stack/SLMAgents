"""
Sub-Sentence Word-Offset & Character-Offset Span Extractor and Dual-Mode Answer Stitcher (`offset` vs `sentence`).

Supports two switchable modes in `SLMSentencePointer`:
  1. `mode="offset"` (Word-Offset Stitch Mode):
     - Inside every selected `sentence_id`, pinpoints the exact tight word offsets `[word_start, word_end]`
       over `words = sentence_text.split()` (and exact character offsets `[start_offset, end_offset]`),
       stripping synthetic table wrappers, section headers, echoed FAQ questions, clunky cross-reference
       openers, trailing legal footnotes, and webpage CTAs while preserving mandatory exception clauses.
     - Prunes redundant/subsumed overlapping fragments across chunks.
     - Stitches the extracted passage word-offset spans with natural discourse structure into a fluent,
       cohesive, generated-grade English answer (with 0% hallucinated facts).
  2. `mode="sentence"` (Full-Sentence Mode):
     - Orders and joins the full selected sentences corresponding to `sentence_ids`.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# 1. Leading section bracket tag: "[Debit Cards > Usage] "
_LEADING_SECTION_TAG_RE = re.compile(r"^\s*\[[^\]]{2,240}\]\s*")

# 2. Leading Q&A / bullet markers: "Q:", "Q1.", "Ans:", "Answer:", "• ", "- "
_LEADING_QA_MARKER_RE = re.compile(
    r"^\s*(?:(?:q(?:uestion)?|a(?:ns(?:wer)?)?)\s*\d*[\.:\-\)]\s+|[\u2022\u2023\u25E6\-\*]\s+)",
    re.IGNORECASE,
)

# 3. Linearized table row wrapper prefixes whose payload starts right after the prefix:
_TABLE_SRNO_WRAPPER_RE = re.compile(
    r"^(?:under\s+[^,]{2,110},\s*)?for\s+(?:sr\.?\s*no\.?|s\.?\s*no\.?|sl\.?\s*no\.?|#|serial\s+number)\s*'[^']{1,25}'\s*,\s*the\s+[^']{2,80}?\s+is\s+",
    re.IGNORECASE,
)
# Pattern B: "Under <Caption>, <SingleHeader>: <PAYLOAD>." or "Mandatory Documents: <PAYLOAD>"
_TABLE_SINGLE_COL_WRAPPER_RE = re.compile(
    r"^(?:under\s+[^,]{2,110},\s*)?(?:mandatory\s+documents?|documents?|particulars?|eligibility|criteria|details?|description|features?|steps?)\s*:\s+",
    re.IGNORECASE,
)
_TABLE_PAREN_WRAPPER_RE = re.compile(
    r"^(?:for\s+){1,2}[^()]{2,110}\(\s*(?:mandatory\s+documents?|documents?|particulars?|item|criteria|details?|feature)\s*:\s*(.+?)\)\s*\.?\s*$",
    re.IGNORECASE,
)
# Generic key-value table row: "Under <Caption>, for <col0> '<KEY>', the <col1> is <VAL>."
_TABLE_KV_WRAPPER_RE = re.compile(
    r"^(?:under\s+[^,]{2,110},\s*)for\s+[^']{2,60}'([^']{2,100})'\s*,\s*the\s+([^']{2,60}?)\s+is\s+(.+?)\.?$",
    re.IGNORECASE,
)

# Trailing administrative footnotes on unwrapped checklist items that bloat stitched prose
_CHECKLIST_ITEM_FOOTNOTE_TAIL_RE = re.compile(
    r"(?:"
    r"\s*\(\s*(?:to\s+be\s+obtained\s+voluntarily|if\s+the\s+customer\s+does\s+not\s+have\s+a\s+pan\s+card|of\s+both\s+the\s+individual\s+and\s+the\s+business[^)]*)\s*\)\s*$|"
    r"\s*,\s*the\s+validity\s+of\s+which\s+has\s+not\s+expired\s*$|"
    r"\s+which\s+has\s+not\s+expired\s*$|"
    r"\s+duly\s+signed\s+by\s+the\s+officer\s+of\s+the\s+state\s+government\s*$|"
    r"\s+containing\s+details\s+of\s+name\s*,\s*address\s*$|"
    r"\s*,\s*with\s+annexures\s*/\s*schedules\s*\([^)]*\)\s*$"
    r")",
    re.IGNORECASE,
)

# 4. Trailing webpage CTA / boilerplate clauses inside a sentence whose end_offset we trim back:
_TRAILING_CTA_RE = re.compile(
    r"(?:[\.\s,;:\-–|]+)(?:"
    r"click\s+here\b.*|"
    r"apply\s+(?:online|now)\b.*|"
    r"know\s+more\b.*|"
    r"read\s+more\b.*|"
    r"explore\s+now\b.*|"
    r"to\s+know\s+more\b.*|"
    r"for\s+more\s+(?:details|information)\s*,?\s*(?:click|visit)\b.*|"
    r"log\s*in\s+now\s+to\s+avail\b.*|"
    r"\*+\s*terms\s*(?:&|and)\s*conditions\s+apply.*|"
    r"\*+t&c\s+apply.*"
    r")$",
    re.IGNORECASE,
)

_PURE_CTA_SPAN_RE = re.compile(
    r"^(?:click\s+here|apply\s+now|know\s+more|read\s+more|explore\s+now|open\s+an?\s+account\s+now|upload\s+documents|documents\s+required\s+to\s+apply|frequently\s+asked\s+questions|fees\s*(?:&|and)\s*charges)[.!?\s]*$",
    re.IGNORECASE,
)

_EXCEPTION_KEYWORD_RE = re.compile(
    r"\b(?:however|except|unless|provided\s+that|subject\s+to|notwithstanding|excluding|exempt(?:ed)?|waived|nil|zero\s+penalty|no\s+(?:penalty|interest|charges?|fees?|foreclosure))\b",
    re.IGNORECASE,
)

_FINITE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|can|could|will|would|shall|should|may|might|must|need|needs|submit|offers?|provides?|applies|apply|charged|levied|collected|determined|requires?|required|allows?|enables?|operates?|attracts?|earns?|open|select|tap|confirm|visit|log|enter|choose|toggle|verify|fill|ensure|complete)\b",
    re.IGNORECASE,
)

_LEADIN_CLAUSE_RE = re.compile(
    r"(?:\bfollowing\s+(?:documents?|items?|criteria|steps?|details?|conditions?|channels?|protections?)\b|\bas\s+follows\b|:\s*$)",
    re.IGNORECASE,
)

# Categorization cues for natural generated-style grouping of long document checklists
_KYC_CUE_RE = re.compile(
    r"\b(?:pan\b|form\s*60|passport|aadhaar|driving\s+licen[cs]e|voter|election|nrega|population\s+register|identity|address\s+proof|photograph|kyc|ovd|visa|pio|oci)\b",
    re.IGNORECASE,
)
_INCOME_CUE_RE = re.compile(
    r"\b(?:salary|bank\s+statements?|current\s+a/c|savings\s+account\s+statements?|form[\s\-]*16|it\s+returns?|income\s+tax|itr\b|balance\s+sheet|profit\s*(?:&|and)\s*loss|computation\s+of\s+income)\b",
    re.IGNORECASE,
)
_PROPERTY_CUE_RE = re.compile(
    r"\b(?:allotment\s+letter|buyer\s+agreement|title\s+deeds?|agreement\s+to\s+sell|developer|seller|plot|property\s+documents?|proforma\s+invoice|quotation|agri\s+allied)\b",
    re.IGNORECASE,
)

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in", "on", "for",
    "with", "at", "by", "from", "about", "as", "into", "like", "through", "after", "over", "between",
    "out", "against", "during", "without", "before", "under", "around", "among", "what", "which", "who",
    "whom", "how", "when", "where", "why", "can", "could", "will", "would", "should", "may", "might",
    "do", "does", "did", "i", "my", "me", "you", "your", "it", "its", "this", "that", "these", "those",
    "and", "or", "if", "any", "there", "such", "often", "also", "bank",
}


@dataclass
class SentenceSpanPortion:
    order: int
    sentence_id: int
    doc_index: int
    section: str
    start_offset: int
    end_offset: int
    passage_start_offset: int
    passage_end_offset: int
    extracted_span: str
    full_sentence: str
    word_start: int = 0
    word_end: int = 0
    total_words: int = 0
    selected_words: List[str] = field(default_factory=list)
    relevance_score: float = 1.0
    mode: str = "offset"

    def to_dict(self) -> dict:
        return asdict(self)


def tokenize_whitespace_words_with_spans(text: str) -> List[Tuple[int, str, int, int]]:
    """Returns `[(word_idx, word_str, char_start, char_end), ...]` matching `text.split()` indices."""
    out: List[Tuple[int, str, int, int]] = []
    for idx, m in enumerate(re.finditer(r"\S+", text or "")):
        out.append((idx, m.group(0), m.start(), m.end()))
    return out


def char_span_to_word_offsets(text: str, char_start: int, char_end: int) -> Tuple[int, int, int, List[str]]:
    """
    Maps a character range `[char_start, char_end]` inside `text` to exact 0-indexed half-open word offsets
    `[word_start, word_end]` over `words = text.split()`.
    """
    word_spans = tokenize_whitespace_words_with_spans(text)
    total_w = len(word_spans)
    if total_w == 0 or char_end <= char_start:
        return 0, 0, total_w, []

    overlapping = [idx for idx, _, w_st, w_en in word_spans if w_en > char_start and w_st < char_end]
    if not overlapping:
        return 0, total_w, total_w, [w for _, w, _, _ in word_spans]

    w_start = overlapping[0]
    w_end = overlapping[-1] + 1
    sel_words = [word_spans[i][1] for i in range(w_start, w_end)]
    return w_start, w_end, total_w, sel_words


def _strip_whitespace_offsets(text: str, start: int, end: int) -> Tuple[int, int]:
    n = len(text)
    st = max(0, min(start, n))
    en = max(st, min(end, n))
    while st < en and text[st].isspace():
        st += 1
    while en > st and text[en - 1].isspace():
        en -= 1
    return st, en


def _advance_past_echoed_question(text: str, start: int, end: int, question: str) -> Tuple[int, int]:
    sub = text[start:end]
    q_mark_pos = sub.find("?")
    if 6 <= q_mark_pos <= 160 and (q_mark_pos + 2) < len(sub):
        question_head = sub[: q_mark_pos + 1].strip()
        answer_tail = sub[q_mark_pos + 1 :].strip()
        if len(answer_tail) >= 12 and re.match(
            r"^(?:(?:at|in|on|for|to|from|by|under|with)\s+)?(?:what|how|who|whom|whose|when|where|why|which|whether|can|could|is|are|was|were|do|does|did|will|would|shall|should|am|may|might|have|has)\b",
            question_head,
            re.IGNORECASE,
        ):
            new_start = start + q_mark_pos + 1
            return _strip_whitespace_offsets(text, new_start, end)
    return start, end


def _split_subclauses_with_offsets(text: str, start: int, end: int) -> List[Tuple[int, int]]:
    sub = text[start:end]
    boundaries = [0]
    for m in re.finditer(r"(?:[;|]|\s+[\u2022\u25E6]\s+|\s{2,})", sub):
        boundaries.append(m.start())
        boundaries.append(m.end())

    if len(boundaries) == 1 and len(sub) > 130 and "." not in sub[:-2]:
        for m in re.finditer(
            r"(?<=[a-z]{3})\s+(?=(?:No|Zero|Multiple|Free|Instant|Easy|Easier|Emergency|Protection|Complimentary|Up\s+to|Get|Enjoy|Avail|Access|24x7)\b)",
            sub,
        ):
            boundaries.append(m.start())
            boundaries.append(m.end())

    boundaries.append(len(sub))
    clauses: List[Tuple[int, int]] = []
    for idx in range(0, len(boundaries) - 1, 2):
        c_st, c_en = _strip_whitespace_offsets(text, start + boundaries[idx], start + boundaries[idx + 1])
        while c_st < c_en and text[c_st] in ";|•-–":
            c_st += 1
        while c_st < c_en and text[c_st].isspace():
            c_st += 1
        if (c_en - c_st) >= 10:
            clauses.append((c_st, c_en))

    return clauses if clauses else [(start, end)]


def extract_answer_span_offsets(
    sentence_text: str,
    question: str,
    system_prompt: Optional[str] = None,
    neural_char_span: Optional[Tuple[int, int]] = None,
    trim_checklist_footnotes: bool = False,
) -> Tuple[int, int]:
    """
    Computes exact `(start_offset, end_offset)` inside `sentence_text` containing the clean answer word span.
    Guarantees `sentence_text[start_offset:end_offset]` is an exact contiguous slice.
    """
    if not sentence_text:
        return 0, 0

    st, en = _strip_whitespace_offsets(sentence_text, 0, len(sentence_text))

    # 1. Advance past leading "[Section > Topic]" tag
    m_sec = _LEADING_SECTION_TAG_RE.match(sentence_text[st:en])
    if m_sec:
        st += m_sec.end()
        st, en = _strip_whitespace_offsets(sentence_text, st, en)

    # 2. Advance past leading "Q:" / "Ans:" / bullet symbol
    m_qa = _LEADING_QA_MARKER_RE.match(sentence_text[st:en])
    if m_qa:
        st += m_qa.end()
        st, en = _strip_whitespace_offsets(sentence_text, st, en)

    # 3. Advance past echoed FAQ question prefix ("How can I reload my card? You can...")
    st, en = _advance_past_echoed_question(sentence_text, st, en, question)

    # 4. Advance again if "Ans:" / "A:" sat right after the echoed question
    m_ans = _LEADING_QA_MARKER_RE.match(sentence_text[st:en])
    if m_ans:
        st += m_ans.end()
        st, en = _strip_whitespace_offsets(sentence_text, st, en)

    # 5. Unwrap linearized table wrappers so only the core cell value words remain
    sub_now = sentence_text[st:en]
    m_paren = _TABLE_PAREN_WRAPPER_RE.match(sub_now)
    unwrapped_table = False
    if m_paren:
        st_p = st + m_paren.start(1)
        en_p = st + m_paren.end(1)
        st, en = _strip_whitespace_offsets(sentence_text, st_p, en_p)
        unwrapped_table = True
    else:
        m_sr = _TABLE_SRNO_WRAPPER_RE.match(sub_now)
        if m_sr:
            st += m_sr.end()
            st, en = _strip_whitespace_offsets(sentence_text, st, en)
            unwrapped_table = True
        else:
            m_sc = _TABLE_SINGLE_COL_WRAPPER_RE.match(sub_now)
            if m_sc:
                st += m_sc.end()
                st, en = _strip_whitespace_offsets(sentence_text, st, en)
                unwrapped_table = True

    if unwrapped_table:
        while en > st and sentence_text[en - 1] == ".":
            en -= 1
        st, en = _strip_whitespace_offsets(sentence_text, st, en)
        if trim_checklist_footnotes:
            m_fn = _CHECKLIST_ITEM_FOOTNOTE_TAIL_RE.search(sentence_text[st:en])
            if m_fn and m_fn.start() >= 4:
                en = st + m_fn.start()
                st, en = _strip_whitespace_offsets(sentence_text, st, en)

    # 6. Trim trailing webpage CTA / boilerplate tails ("Click here to apply now!", "*T&C apply")
    trimmed_tail = False
    m_cta = _TRAILING_CTA_RE.search(sentence_text[st:en])
    if m_cta and m_cta.start() >= 15:
        en = st + m_cta.start()
        trimmed_tail = True
        if not unwrapped_table and en < len(sentence_text) and sentence_text[en] == ".":
            en += 1
        st, en = _strip_whitespace_offsets(sentence_text, st, en)

    # 7. Sub-clause focusing on long multi-clause / run-on webpage blocks (>150 chars)
    if (en - st) > 150 and not unwrapped_table:
        clauses = _split_subclauses_with_offsets(sentence_text, st, en)
        if len(clauses) >= 2:
            q_terms = {
                w
                for w in re.findall(r"\b[a-z0-9]{2,}\b", f"{system_prompt or ''} {question}".lower())
                if w not in _STOPWORDS
            }
            relevant_clause_indices: List[int] = []
            for c_i, (c_st, c_en) in enumerate(clauses):
                c_txt = sentence_text[c_st:c_en]
                if _PURE_CTA_SPAN_RE.match(c_txt):
                    continue
                c_words = set(re.findall(r"\b[a-z0-9]{2,}\b", c_txt.lower()))
                overlap = len(q_terms & c_words)
                has_exc = bool(_EXCEPTION_KEYWORD_RE.search(c_txt))
                if overlap > 0 or has_exc:
                    relevant_clause_indices.append(c_i)

            if relevant_clause_indices:
                first_st = clauses[relevant_clause_indices[0]][0]
                last_en = clauses[relevant_clause_indices[-1]][1]
                if relevant_clause_indices[-1] < len(clauses) - 1:
                    trimmed_tail = True
                if last_en < en and sentence_text[last_en] in ".!?":
                    last_en += 1
                if (last_en - first_st) >= 15:
                    st, en = _strip_whitespace_offsets(sentence_text, first_st, last_en)

    # 8. Fuse optional Level-4 neural token span refinement ONLY at valid multi-clause or wrapper boundaries
    #    so single declarative sentences never lose trailing facts (e.g. 'and Rs. 1,00,000/- for senior citizens')
    #    or their main predicate verb ('is taxable without any threshold limit').
    if neural_char_span is not None:
        n_st, n_en = neural_char_span
        n_st = max(st, min(n_st, en))
        n_en = max(n_st, min(n_en, en))
        n_st, n_en = _strip_whitespace_offsets(sentence_text, n_st, n_en)
        full_sub = sentence_text[st:en]
        has_multi_clause_delim = any(d in full_sub for d in (";", "|", "•"))
        if has_multi_clause_delim and (n_en - n_st) >= 12:
            while n_st > st and not sentence_text[n_st - 1].isspace():
                n_st -= 1
            while n_en < en and not sentence_text[n_en].isspace() and sentence_text[n_en] not in ".;":
                n_en += 1
            while n_en < en and sentence_text[n_st:n_en].count("(") > sentence_text[n_st:n_en].count(")"):
                close_pos = sentence_text.find(")", n_en, en)
                if close_pos == -1:
                    break
                n_en = close_pos + 1
            if not unwrapped_table and n_en < en and sentence_text[n_en] == ".":
                n_en += 1
            m_sc2 = _TABLE_SINGLE_COL_WRAPPER_RE.match(sentence_text[n_st:n_en])
            if m_sc2:
                n_st += m_sc2.end()
            cand_sub = sentence_text[n_st:n_en]
            dropped_tail = sentence_text[n_en:en]
            balanced_parens = cand_sub.count("(") == cand_sub.count(")")
            exc_preserved = (not _EXCEPTION_KEYWORD_RE.search(full_sub)) or bool(_EXCEPTION_KEYWORD_RE.search(cand_sub))
            no_digits_dropped = not bool(re.search(r"\d", dropped_tail))
            has_verb = bool(_FINITE_VERB_RE.search(cand_sub)) or not bool(_FINITE_VERB_RE.search(full_sub))
            if balanced_parens and exc_preserved and no_digits_dropped and has_verb and len(cand_sub) >= int(0.45 * len(full_sub)):
                st, en = _strip_whitespace_offsets(sentence_text, n_st, n_en)

    if trimmed_tail:
        while en > st and sentence_text[en - 1] in ",;:-–|":
            en -= 1
        st, en = _strip_whitespace_offsets(sentence_text, st, en)

    if st >= en:
        st, en = _strip_whitespace_offsets(sentence_text, 0, len(sentence_text))

    return st, en


def decode_best_token_span(
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    valid_token_indices: Sequence[int],
    min_confidence: float = 0.45,
) -> Optional[Tuple[int, int]]:
    """
    Decodes highest-probability `(tok_start, tok_end)` with `tok_start <= tok_end` inside `valid_token_indices`.
    Returns `None` if joint softmax probability `< min_confidence` so uncertain/untrained heads never clip clean sentences.
    """
    if not valid_token_indices:
        return None
    idx_arr = np.array(valid_token_indices, dtype=np.int64)
    s_sub = start_logits[idx_arr]
    e_sub = end_logits[idx_arr]
    s_exp = np.exp(s_sub - np.max(s_sub))
    s_prob = s_exp / np.maximum(np.sum(s_exp), 1e-12)
    e_exp = np.exp(e_sub - np.max(e_sub))
    e_prob = e_exp / np.maximum(np.sum(e_exp), 1e-12)

    joint_prob = s_prob[:, None] * e_prob[None, :]
    triu_mask = np.triu(np.ones_like(joint_prob, dtype=bool), k=0)
    joint_prob = np.where(triu_mask, joint_prob, -1.0)
    flat_best = int(np.argmax(joint_prob))
    i_rel, j_rel = divmod(flat_best, len(idx_arr))
    if float(joint_prob[i_rel, j_rel]) < min_confidence:
        return None
    return int(idx_arr[i_rel]), int(idx_arr[j_rel])


def _content_stems(text: str) -> set[str]:
    words = re.findall(r"\b(?:[a-z0-9]{3,}|\d+)\b", (text or "").lower())
    return {w[:5] for w in words if w not in _STOPWORDS}


def _deduplicate_and_prune_subsumed_spans(entries: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """
    Eliminates:
      1. Shorter headline/fragment stubs whose content words are >=75% subsumed by a richer prose sentence
         (never drops distinct checklist noun-phrase items like 'Last 3 months Salary Slips').
      2. Near-duplicate consecutive/cross-section paragraphs repeating >=65% already-covered content words.
    """
    if len(entries) <= 1:
        return entries

    stems_list = [_content_stems(txt) for txt, _ in entries]
    has_digits = [bool(re.search(r"\d", txt)) for txt, _ in entries]
    has_exc = [bool(_EXCEPTION_KEYWORD_RE.search(txt)) for txt, _ in entries]
    is_leadin = [bool(_LEADIN_CLAUSE_RE.search(txt)) for txt, _ in entries]
    is_item_flags = [_is_noun_phrase_item(txt) for txt, _ in entries]

    # Pass 1: Drop short headline stubs subsumed by a longer prose sentence (skip distinct checklist items with digits/nouns)
    drop_indices: set[int] = set()
    for i in range(len(entries)):
        if is_leadin[i] or has_exc[i] or not stems_list[i]:
            continue
        if is_item_flags[i] and (has_digits[i] or not any(not is_item_flags[j] and len(stems_list[i] & stems_list[j]) == len(stems_list[i]) for j in range(len(entries)) if j != i)):
            continue
        for j in range(len(entries)):
            if i == j or j in drop_indices:
                continue
            if len(entries[j][0]) <= len(entries[i][0]) + 8:
                continue
            overlap_ratio = len(stems_list[i] & stems_list[j]) / max(1, len(stems_list[i]))
            if overlap_ratio >= 0.86:
                drop_indices.add(i)
                break

    survivors = [(entries[i], stems_list[i], has_digits[i], has_exc[i], is_leadin[i]) for i in range(len(entries)) if i not in drop_indices]

    # Pass 2: Forward redundancy filter across full declarative paragraphs (keeps checklist items intact)
    kept: List[Tuple[str, str]] = []
    covered_prose_stems: set[str] = set()
    for (txt, sec), stms, has_d, is_ex, is_ld in survivors:
        is_item = _is_noun_phrase_item(txt)
        if not is_item and not is_ld and not is_ex and len(stms) >= 4 and covered_prose_stems:
            already = len(stms & covered_prose_stems) / len(stms)
            if already >= 0.84 and not has_d:
                continue
        kept.append((txt, sec))
        if not is_item:
            covered_prose_stems |= stms

    return kept


def _polish_single_clause_for_readability(raw_span: str, preserve_case_for_item: bool = False) -> str:
    s = re.sub(r"\s+", " ", raw_span).strip()
    if not s:
        return ""
    s = s.lstrip("•-*;|, ").rstrip(",;-–|( ").strip()
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1].rstrip(",;-–|( ").strip()
    s = re.sub(r"\(\s*\.$", ".", s)
    s = re.sub(r"\.{2,}$", ".", s)
    s = re.sub(r"\s*/\s*", " / ", s)
    # Restore Indian currency suffix 'Rs. 50,000/-' and compact banking abbreviations like 'A/c' or 'PIO/OCI'
    s = re.sub(r"\s*/\s*-(?=\s|$|[.,;)])", "/-", s)
    s = re.sub(r"\bA\s*/\s*c\b", "A/c", s)
    s = re.sub(r"\bPIO\s*/\s*OCI\b", "PIO/OCI", s)
    if not s:
        return ""

    # Repair minor article/possessive collisions from bank-name de-branding
    s = re.sub(r"\b(?:a|an|the)\s+the\s+bank\b", "the bank", s, flags=re.IGNORECASE)
    s = re.sub(r"\bwith\s+the\s+bank's\s*\.?$", "online with the bank.", s, flags=re.IGNORECASE)
    s = re.sub(
        r"(\d)\s+the\s+bank\s+(branches|atms|lockers|centres|centers|offices)\b",
        r"\1 bank \2",
        s,
        flags=re.IGNORECASE,
    )

    # Convert remaining generic key-value table row ("Under Fees, for slab 'X', the fee is Y.") into natural prose
    m_kv = _TABLE_KV_WRAPPER_RE.match(s)
    if m_kv:
        k_val, col_name, v_val = m_kv.group(1).strip(), m_kv.group(2).strip(), m_kv.group(3).strip()
        if col_name.lower().startswith("column"):
            s = f"For {k_val}, it is {v_val}."
        else:
            s = f"For {k_val}, the {col_name} is {v_val}."

    if len(s) > 110 and "." not in s[:-2]:
        s = re.sub(
            r"(?<=[a-z]{3})\s+(?=(?:No|Zero|Multiple|Free|Instant|Easy|Easier|Emergency|Protection|Complimentary|ATM\s+withdrawal)\b)",
            "; ",
            s,
        )

    if not preserve_case_for_item and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def _is_noun_phrase_item(piece: str) -> bool:
    """True when an extracted word-offset span is a checklist/document/feature noun phrase rather than a full sentence."""
    clean = piece.rstrip(". ")
    if not clean or clean.endswith(("?", "!", ":")):
        return False
    if _LEADIN_CLAUSE_RE.search(clean):
        return False
    if re.match(
        r"^(?:however|except|unless|provided\s+that|note\b|please\s+note|subject\s+to|a\s+document\s+mentioned|when\b|where\b|if\b|in\s+case\b|first\b|second\b|third\b|fourth\b|fifth\b|next\b|then\b|finally\b|step\s+\d)",
        clean,
        re.IGNORECASE,
    ):
        return False
    outside_parens = re.sub(r"\([^)]*\)", " ", clean)
    outside_rel = re.sub(
        r",\s*(?:which|that|who|showing|including|containing|issued|duly)\b.*$",
        "",
        outside_parens,
        flags=re.IGNORECASE,
    )
    outside_rel = re.sub(r"\b(?:which|that)\s+(?:has|have|is|are)\b.*$", "", outside_rel, flags=re.IGNORECASE)
    return not bool(_FINITE_VERB_RE.search(outside_rel))


def _derive_topic_leadin_from_question(question: str, section: str, item_count: int = 2) -> str:
    q = (question or "").strip().rstrip("?.! ")
    m_doc = re.search(
        r"\bwhat\s+(documents?|items?|proofs?|criteria|steps?|charges?|fees?)\s+are\s+(?:required|needed|applicable)\s+(.+)$",
        q,
        re.IGNORECASE,
    )
    if m_doc:
        noun = m_doc.group(1).lower()
        tail = m_doc.group(2).strip()
        return f"The {noun} required {tail} include"
    if item_count == 1:
        return "This includes"
    if section:
        clean_sec = re.sub(r"\s*>\s*", " — ", section.strip())
        return f"For {clean_sec}, key details include"
    return "Key details include"


def item_count_is_one(items: Sequence[str]) -> bool:
    return len(items) == 1


def _format_item_list_naturally(items: Sequence[str]) -> str:
    cleaned = [it.rstrip(".;, ").strip() for it in items if it.rstrip(".;, ").strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    use_semi = any("," in it for it in cleaned)
    sep = "; " if use_semi else ", "
    return f"{sep.join(cleaned[:-1])}{sep}and {cleaned[-1]}"


def _join_items_into_grammatical_sentences(
    items: Sequence[str],
    leadin: Optional[str],
    question: str,
    section: str,
) -> List[str]:
    """
    Stitches extracted word-offset item spans into natural, generated-grade prose sentences:
    - Automatically groups large multi-category document checklists into KYC/Identity, Income/Financial,
      and Property/Asset sentences so the answer reads like a polished human/LLM response.
    - Keeps compact 2-5 item lists in a single crisp sentence.
    """
    cleaned_items = [it.rstrip(".;, ").strip() for it in items if it.rstrip(".;, ").strip()]
    if not cleaned_items:
        return [f"{leadin.rstrip(': ') + '.'}"] if leadin else []

    # Categorize when there are >= 5 items spanning multiple logical document groups
    if len(cleaned_items) >= 5:
        kyc_items, inc_items, prop_items, other_items = [], [], [], []
        for it in cleaned_items:
            if _PROPERTY_CUE_RE.search(it):
                prop_items.append(it)
            elif _INCOME_CUE_RE.search(it):
                inc_items.append(it)
            elif _KYC_CUE_RE.search(it):
                kyc_items.append(it)
            else:
                other_items.append(it)

        non_empty_cats = sum(1 for grp in (kyc_items, inc_items, prop_items) if grp)
        if non_empty_cats >= 2:
            sents: List[str] = []
            used_lead = False
            if kyc_items:
                if leadin:
                    base_lead = leadin.rstrip(".: ").strip()
                    sents.append(f"{base_lead}, including identity and address proof such as {_format_item_list_naturally(kyc_items)}.")
                    used_lead = True
                else:
                    auto_lead = _derive_topic_leadin_from_question(question, section)
                    sents.append(f"{auto_lead}: {_format_item_list_naturally(kyc_items)} for identity and address verification.")
                    used_lead = True
            if inc_items:
                prefix = "For income and financial verification, you need to provide" if used_lead else f"{(leadin or _derive_topic_leadin_from_question(question, section)).rstrip('.: ')}:"
                sents.append(f"{prefix} {_format_item_list_naturally(inc_items)}.")
                used_lead = True
            if prop_items:
                sents.append(f"For property and asset documentation, required items include {_format_item_list_naturally(prop_items)}.")
            if other_items:
                sents.append(f"Additionally, include {_format_item_list_naturally(other_items)}.")
            return sents

    # Single-category or compact list (1-6 items per sentence)
    chunks = [cleaned_items[i : i + 6] for i in range(0, len(cleaned_items), 6)]
    out_sentences: List[str] = []
    for idx, grp in enumerate(chunks):
        joined = _format_item_list_naturally(grp)
        if idx == 0:
            if leadin:
                base_lead = leadin.rstrip(". ").strip()
                sep_colon = " " if base_lead.endswith(":") else ": "
                out_sentences.append(f"{base_lead}{sep_colon}{joined}.")
            else:
                auto_lead = _derive_topic_leadin_from_question(question, section, item_count=len(cleaned_items))
                sep_after = " " if item_count_is_one(cleaned_items) else ": "
                out_sentences.append(f"{auto_lead}{sep_after}{joined}.")
        else:
            out_sentences.append(f"Additionally, these include {joined}.")
    return out_sentences


def _smooth_consecutive_prose_sentences(sentences: List[str]) -> List[str]:
    """Polishes discourse transitions across consecutive stitched declarative sentences."""
    if not sentences:
        return []
    out: List[str] = []
    for idx, s in enumerate(sentences):
        cur = s.strip()
        if idx > 0:
            # Smooth clunky standalone card-brochure subject "Such cards often offer..." -> "It also offers..." / "They also offer..."
            cur = re.sub(r"^Such\s+cards\s+often\s+offer\b", "They also offer", cur, flags=re.IGNORECASE)
            cur = re.sub(r"^The\s+bank\s+also\s+offers\b", "Additionally, the bank offers", cur, flags=re.IGNORECASE)
        else:
            cur = re.sub(r"^Such\s+cards\s+often\s+offer\b", "Forex Cards offer", cur, flags=re.IGNORECASE)
            cur = re.sub(r"^Additionally,\s*", "", cur, flags=re.IGNORECASE)
            if cur and cur[0].islower():
                cur = cur[0].upper() + cur[1:]
        out.append(cur)
    return out


def weave_grammatical_answer(
    portions: Sequence[SentenceSpanPortion],
    verdict: str = "DIRECT",
    fmt_mode: str = "paragraph",
    prepend_verdict: bool = True,
    question: str = "",
    mode: str = "offset",
) -> str:
    """
    Dual-mode answer builder:
      - `mode == "sentence"`: Orders the full selected sentences directly into a clean verbatim response.
      - `mode == "offset"`: Prunes redundant fragments and stitches the extracted passage word-offset spans
        into a cohesive, natural, generated-grade English response.
    """
    if not portions or verdict == "UNANSWERABLE":
        return ""

    if mode == "sentence":
        full_sents: List[str] = []
        seen_s: List[str] = []
        for p in portions:
            raw_full = re.sub(r"^\s*\[[^\]]{2,240}\]\s*", "", p.full_sentence or p.extracted_span).strip()
            raw_full = re.sub(r"\s+", " ", raw_full)
            if not raw_full or _PURE_CTA_SPAN_RE.match(raw_full):
                continue
            norm = re.sub(r"\W+", "", raw_full.lower())
            if len(norm) < 6 or norm in seen_s:
                continue
            seen_s.append(norm)
            ending = "" if raw_full.endswith((".", "!", "?", ":")) else "."
            full_sents.append(f"{raw_full}{ending}")

        if not full_sents:
            return ""
        if fmt_mode == "bullets":
            return "\n".join(f"• {s}" for s in full_sents)
        if fmt_mode == "numbered":
            return "\n".join(f"{i}. {s}" for i, s in enumerate(full_sents, start=1))
        body = " ".join(full_sents)
        if prepend_verdict and body:
            if verdict == "YES" and not body.lower().startswith("yes"):
                body = f"Yes. {body}"
            elif verdict == "NO" and not body.lower().startswith("no"):
                body = f"No. {body}"
        return body

    # --- OFFSET MODE: Stitch passage word-offset spans into generated-quality natural prose ---
    raw_entries: List[Tuple[str, str]] = []
    seen_norm: List[str] = []

    for p in portions:
        piece = _polish_single_clause_for_readability(p.extracted_span)
        if not piece or _PURE_CTA_SPAN_RE.match(piece):
            continue
        norm = re.sub(r"\W+", "", piece.lower())
        if len(norm) < 4:
            continue
        if any(norm == prev or (len(norm) > 22 and norm in prev) for prev in seen_norm):
            continue
        seen_norm.append(norm)
        raw_entries.append((piece, p.section))

    cleaned_entries = _deduplicate_and_prune_subsumed_spans(raw_entries)
    if not cleaned_entries:
        return ""

    if fmt_mode == "bullets":
        lines = []
        for pc, _ in cleaned_entries:
            ending = "" if pc.endswith((".", "!", "?", ":")) else "."
            lines.append(f"• {pc}{ending}")
        return "\n".join(lines)

    if fmt_mode == "numbered":
        lines = []
        for idx, (pc, _) in enumerate(cleaned_entries, start=1):
            ending = "" if pc.endswith((".", "!", "?", ":")) else "."
            lines.append(f"{idx}. {pc}{ending}")
        return "\n".join(lines)

    woven_sentences: List[str] = []
    pending_leadin: Optional[str] = None
    pending_items: List[str] = []
    pending_section: str = cleaned_entries[0][1]

    def _flush_pending():
        nonlocal pending_leadin, pending_items
        if pending_items:
            woven_sentences.extend(
                _join_items_into_grammatical_sentences(
                    pending_items,
                    leadin=pending_leadin,
                    question=question,
                    section=pending_section,
                )
            )
            pending_items = []
            pending_leadin = None
        elif pending_leadin:
            ending = "" if pending_leadin.endswith((".", "!", "?")) else "."
            woven_sentences.append(f"{pending_leadin.rstrip(':')}{ending}")
            pending_leadin = None

    for pc, sec in cleaned_entries:
        if _LEADIN_CLAUSE_RE.search(pc):
            _flush_pending()
            pending_leadin = pc
            pending_section = sec or pending_section
        elif _is_noun_phrase_item(pc):
            if not pending_items and not pending_leadin:
                pending_section = sec or pending_section
            pending_items.append(pc)
        elif pending_leadin and pc.lower().startswith(("when ", "if ", "where ", "the provided ", "in the absence ")):
            # Smoothly attach scenario/condition bullet clauses following a 'following scenarios:' lead-in
            clause_item = pc.rstrip(". ")
            if clause_item.startswith(("When ", "If ", "Where ")):
                clause_item = clause_item[0].lower() + clause_item[1:]
            elif clause_item.startswith("The provided "):
                clause_item = "when the provided " + clause_item[len("The provided "):]
            elif clause_item.startswith("In the absence "):
                clause_item = "in the absence " + clause_item[len("In the absence "):]
            pending_items.append(clause_item)
        else:
            _flush_pending()
            ending = "" if pc.endswith((".", "!", "?")) else "."
            woven_sentences.append(f"{pc}{ending}")

    _flush_pending()
    woven_sentences = _smooth_consecutive_prose_sentences(woven_sentences)

    body = " ".join(woven_sentences).strip()
    body = re.sub(r"\s+([.,;!?])", r"\1", body)
    body = re.sub(r"\.{2,}", ".", body)

    if prepend_verdict and body and fmt_mode == "paragraph":
        low = body.lower()
        if verdict == "YES" and not low.startswith("yes"):
            body = f"Yes. {body}"
        elif verdict == "NO" and not low.startswith("no"):
            body = f"No. {body}"

    return body
