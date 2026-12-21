"""
Structure-Preserving Discourse Document Parser, Table Linearizer & Sentence Segmenter.

Handles real-world regulatory, financial, and enterprise text challenges that break generic NLP splitters:
- Abbreviations: Rs., INR, Dr., Cr., p.a., p.m., w.e.f., Min., Max., No., Sec., A/c, Ltd., Pvt., Govt., Approx., Fig., Ref.
- Breadcrumb context injection so short FAQ answers never lose their product/topic subject.
- HTML / Markdown table linearization into self-contained factual sentences.
- Detection of mandatory Exception Clauses ("However", "Provided that", "Except", "Unless", "Subject to")
  and Header-Bullet / Anaphoric Pronoun coupling rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

try:
    from bs4 import BeautifulSoup, Tag
except ImportError:
    BeautifulSoup = None
    Tag = None


# Banking abbreviations whose trailing period must NOT trigger a sentence break
BANKING_ABBREVIATIONS = (
    "rs", "re", "inr", "dr", "cr", "mr", "mrs", "ms", "prof", "sr", "jr",
    "no", "nos", "sec", "art", "cl", "ch", "fig", "ref", "approx", "est",
    "min", "max", "avg", "std", "dept", "govt", "ltd", "pvt", "inc", "corp",
    "co", "assn", "bros", "st", "rd", "ave", "blvd", "dist", "jan", "feb",
    "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "vs", "etc", "eg", "ie", "viz", "al", "ext", "tel", "mob", "ph",
)

# Dotted multi-letter abbreviations common in Indian banking circulars & MITCs
DOTTED_ABBREV_PATTERNS = [
    r"\bp\.a\.",
    r"\bp\.m\.",
    r"\bw\.e\.f\.",
    r"\be\.g\.",
    r"\bi\.e\.",
    r"\ba\.m\.",
    r"\bv\.i\.z\.",
    r"\ba/c\.",
    r"\bs\.b\.",
    r"\bf\.d\.",
    r"\br\.d\.",
    r"\bk\.y\.c\.",
    r"\bn\.e\.f\.t\.",
    r"\br\.t\.g\.s\.",
    r"\bi\.m\.p\.s\.",
    r"\bu\.p\.i\.",
    r"\be\.m\.i\.",
    r"\br\.b\.i\.",
    r"\bn\.p\.c\.i\.",
]

_DOT_PLACEHOLDER = "\u2024"  # One-dot leader used temporarily during splitting

# Exception / qualifier lead-ins that legally modify the preceding rule sentence
EXCEPTION_START_RE = re.compile(
    r"^\s*(?:\[[^\]]+\]\s*)?(?:"
    r"however\b|provided\s+that\b|except\b|unless\b|subject\s+to\b|"
    r"note\s*:|please\s+note\b|important\s*:|disclaimer\s*:|"
    r"notwithstanding\b|save\s+as\b|excluding\b|with\s+the\s+exception\s+of\b|"
    r"in\s+case\s+of\s+senior\s+citizens\b|waived\s+if\b|exempt(?:ed)?\s+(?:if|for|when)\b|"
    r"(?:no|nil|zero)\s+(?:penalty|interest|charges?|fees?|foreclosure)\b|"
    r"there\s+are\s+(?:no|nil|zero)\s+(?:charges?|fees?|penalt\w*|foreclosure)\b"
    r")",
    re.IGNORECASE,
)

# Unresolved leading pronouns / demonstratives or explicit backward references ("as mentioned above") requiring anchor coupling
DANGLING_PRONOUN_START_RE = re.compile(
    r"^\s*(?:it|this|these|those|they|such\s+\w+|the\s+(?:same|benefits?|above)|doing\s+so)\b|\b(?:as\s+mentioned\s+above|mentioned\s+above|specified\s+above)\b",
    re.IGNORECASE,
)

# Parent header sentence ending with a colon or introducing "the following ..." / "as follows" / "below"
LIST_HEADER_END_RE = re.compile(
    r"(?:as\s+follows|explained\s+below|listed\s+below|given\s+below)\s*[:.]?\s*$|"
    r"\b(?:in\s+the\s+following\s+\w+|submit\s+the\s+following\s+\w+|following\s+(?:scenarios|documents|cases|conditions|criteria|steps|items|details))\b[^?]*[:.]\s*$|"
    r":\s*$",
    re.IGNORECASE,
)

# Bullet / numbered list item start
BULLET_ITEM_RE = re.compile(
    r"^\s*(?:[\u2022\u2023\u25E6\u2043\u2219\-\*\+]|\(?[0-9]{1,2}[\.\)]|\(?[a-zA-Z][\.\)])\s+"
)


@dataclass
class SegmentedSentence:
    """Represents a single indexed sentence candidate with discourse metadata."""
    id: int
    text: str
    passage_idx: int = 0
    section_context: str = ""
    is_exception_clause: bool = False
    is_list_header: bool = False
    is_bullet_item: bool = False
    has_dangling_pronoun: bool = False
    parent_header_id: Optional[int] = None
    modifies_sentence_id: Optional[int] = None
    passage_char_start: int = 0
    passage_char_end: int = 0
    prefix_len: int = 0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "passage_idx": self.passage_idx,
            "section_context": self.section_context,
            "is_exception_clause": self.is_exception_clause,
            "is_list_header": self.is_list_header,
            "is_bullet_item": self.is_bullet_item,
            "has_dangling_pronoun": self.has_dangling_pronoun,
            "parent_header_id": self.parent_header_id,
            "modifies_sentence_id": self.modifies_sentence_id,
            "passage_char_start": self.passage_char_start,
            "passage_char_end": self.passage_char_end,
            "prefix_len": self.prefix_len,
        }


def linearize_table_rows(headers: Sequence[str], rows: Sequence[Sequence[str]], caption: str = "") -> List[str]:
    """
    Converts HTML/Markdown fee or eligibility tables into self-contained sentences
    so selecting a single row sentence produces a complete, unambiguous answer.
    """
    clean_headers = [re.sub(r"\s+", " ", h or "").strip(" :") for h in headers]
    clean_caption = re.sub(r"\s+", " ", caption or "").strip(" .:")
    sentences: List[str] = []

    for row in rows:
        cells = [re.sub(r"\s+", " ", c or "").strip() for c in row]
        if not any(cells):
            continue
        # Skip duplicate header rows inside tbody
        if clean_headers and [c.lower() for c in cells[: len(clean_headers)]] == [h.lower() for h in clean_headers]:
            continue

        pairs = []
        for idx, val in enumerate(cells):
            if not val or val in {"-", "--", "N/A", "NA"}:
                continue
            hdr = clean_headers[idx] if idx < len(clean_headers) and clean_headers[idx] else f"Column {idx + 1}"
            pairs.append((hdr, val))

        if not pairs:
            continue

        # Skip degenerate table sub-header rows embedded inside tbody (e.g. "A | B | Sr.No. | Mandatory Documents")
        if any(v.lower() in {"sr.no.", "sr. no.", "s.no.", "sl.no."} for _, v in pairs[:2]):
            continue

        cap_no_for = re.sub(r"^for\s+", "", clean_caption, flags=re.IGNORECASE).strip()

        if len(pairs) == 1:
            only_hdr, only_val = pairs[0]
            prefix = f"Under {clean_caption}, " if clean_caption else ""
            sent = f"{prefix}{only_hdr}: {only_val}."
        elif len(pairs) == 2 and pairs[0][0].lower() in {"sr.no.", "sr. no.", "s.no.", "sl.no.", "sr no", "#"}:
            _, v = pairs[0][1], pairs[1][1]
            h1 = pairs[1][0]
            prefix = f"Under {clean_caption}, " if clean_caption else ""
            sent = f"{prefix}{h1}: {v}."
        elif len(pairs) == 2:
            k, v = pairs[0][1], pairs[1][1]
            h0, h1 = pairs[0][0], pairs[1][0]
            prefix = f"Under {clean_caption}, " if clean_caption else ""
            sent = f"{prefix}for {h0.lower()} '{k}', the {h1.lower()} is {v}."
        else:
            lead_hdr, lead_val = pairs[0]
            rest = ", ".join(f"{h} is {v}" for h, v in pairs[1:])
            prefix = f"For {cap_no_for} ({lead_hdr}: {lead_val}), " if cap_no_for else f"For {lead_hdr} '{lead_val}', "
            sent = f"{prefix}{rest}." if rest else f"{prefix.rstrip(', ')}."

        sent = re.sub(r"\s+", " ", sent).strip()
        if not sent.endswith((".", "?", "!")):
            sent += "."
        sentences.append(sent)

    return sentences


def html_to_structured_blocks(html: str, default_breadcrumb: str = "") -> List[Tuple[str, str]]:
    """
    Parses raw bank FAQ / MITC HTML into (section_breadcrumb, clean_text) blocks,
    linearizing tables into full sentences and preserving heading hierarchy.
    """
    if BeautifulSoup is None:
        text = re.sub(r"<[^>]+>", " ", html)
        return [(default_breadcrumb, re.sub(r"\s+", " ", text).strip())]

    soup = BeautifulSoup(html, "lxml")

    # Strip noisy navigation, scripts, cookie banners, promotional footers, and login modals
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "iframe"]):
        tag.decompose()

    noise_patterns = re.compile(
        r"(cookie|banner|breadcrumb|sidebar|social|share|promo|offer-carousel|login|locate-us|calculator-widget)",
        re.IGNORECASE,
    )
    # Extract breadcrumb trail BEFORE decomposing nav/breadcrumb elements if present
    breadcrumbs: List[str] = []
    for bc in soup.find_all(attrs={"class": re.compile(r"breadcrumb", re.I)}):
        items = [re.sub(r"\s+", " ", li.get_text(" ", strip=True)) for li in bc.find_all(["li", "a", "span"])]
        for item in items:
            if item and item.lower() not in {"home", "personal", "retail", ">", "/"} and item not in breadcrumbs:
                breadcrumbs.append(item)
        bc.decompose()

    for el in list(soup.find_all(True)):
        if not isinstance(el, Tag) or el.attrs is None:
            continue
        cls_id = " ".join(el.get("class", []) if isinstance(el.get("class"), list) else []) + " " + str(el.get("id", ""))
        if noise_patterns.search(cls_id) and el.name in {"div", "section", "ul"} and len(el.get_text(strip=True)) < 400:
            el.decompose()

    base_crumb = " > ".join(breadcrumbs[:4]) if breadcrumbs else default_breadcrumb

    # Linearize all HTML tables in-place into paragraph sentences
    for table in list(soup.find_all("table")):
        caption_tag = table.find("caption")
        caption = caption_tag.get_text(" ", strip=True) if caption_tag else ""
        if not caption:
            prev_h = table.find_previous(["h1", "h2", "h3", "h4"])
            if prev_h:
                caption = prev_h.get_text(" ", strip=True)

        headers: List[str] = []
        thead = table.find("thead")
        if thead:
            headers = [th.get_text(" ", strip=True) for th in thead.find_all(["th", "td"])]
        all_tr = table.find_all("tr")
        start_idx = 0
        if not headers and all_tr:
            first_cells = all_tr[0].find_all(["th", "td"])
            if all_tr[0].find("th") or len(all_tr) > 1:
                headers = [c.get_text(" ", strip=True) for c in first_cells]
                start_idx = 1

        rows = []
        for tr in all_tr[start_idx:]:
            row_cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if any(row_cells):
                rows.append(row_cells)

        row_sents = linearize_table_rows(headers, rows, caption=caption)
        replacement_p = soup.new_tag("p")
        replacement_p.string = " ".join(row_sents)
        table.replace_with(replacement_p)

    blocks: List[Tuple[str, str]] = []
    current_heading = base_crumb
    buffer: List[str] = []

    def flush():
        if buffer:
            joined = "\n".join(buffer).strip()
            if len(joined) >= 25:
                blocks.append((current_heading, joined))
            buffer.clear()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    for br in list(root.find_all("br")):
        br.replace_with("\n")

    for node in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "dd", "dt"]):
        if node.name in {"li", "dd", "p"} and node.find(["p", "li", "dd", "ul", "ol"]) is not None:
            continue
        raw_node_txt = node.get_text("\n", strip=True)
        if not raw_node_txt:
            continue
        if node.name in {"h1", "h2", "h3", "h4", "dt"}:
            txt = re.sub(r"\s+", " ", raw_node_txt).strip()
            if txt and len(txt) < 160:
                flush()
                current_heading = f"{base_crumb} > {txt}".strip(" >") if base_crumb and txt not in base_crumb else txt
                continue
        for sub_line in raw_node_txt.split("\n"):
            txt = re.sub(r"\s+", " ", sub_line).strip()
            if not txt:
                continue
            if node.name == "li":
                if not txt.endswith((".", "?", "!", ":", ";")):
                    txt = f"{txt}."
                if not txt.startswith("•"):
                    txt = f"• {txt}"
            elif len(txt.split()) >= 3 and not txt.endswith((".", "?", "!", ":", ";")):
                txt = f"{txt}."
            buffer.append(txt)

    flush()
    return blocks


class DiscourseSentenceSegmenter:
    """
    Deterministic, abbreviation-safe sentence splitter & discourse dependency analyzer.
    """

    def __init__(self, attach_section_prefix_to_first: bool = True):
        self.attach_section_prefix_to_first = attach_section_prefix_to_first
        abbrev_union = "|".join(re.escape(a) for a in BANKING_ABBREVIATIONS)
        self._word_abbrev_re = re.compile(rf"\b({abbrev_union})\.", re.IGNORECASE)
        self._dotted_abbrev_res = [re.compile(pat, re.IGNORECASE) for pat in DOTTED_ABBREV_PATTERNS]
        # Decimal amounts / percentages / dates / section numbers: 1.5%, Rs. 1,000.50, 01.04.2025, Step 1.
        self._decimal_re = re.compile(r"(\d)\.(\d)")
        self._numbered_step_re = re.compile(r"(?:^|(?<=\s))(\d{1,2})\.\s+(?=[A-Z])")
        self._initials_re = re.compile(r"\b([A-Z])\.(\s*[A-Z]\.)?")

    def _protect_periods(self, text: str) -> str:
        protected = text
        for rx in self._dotted_abbrev_res:
            protected = rx.sub(lambda m: m.group(0).replace(".", _DOT_PLACEHOLDER), protected)
        protected = self._word_abbrev_re.sub(rf"\1{_DOT_PLACEHOLDER}", protected)
        # Protect multi-part dates like 01.04.2025 (apply twice for overlapping digits)
        protected = self._decimal_re.sub(rf"\1{_DOT_PLACEHOLDER}\2", protected)
        protected = self._decimal_re.sub(rf"\1{_DOT_PLACEHOLDER}\2", protected)
        # Protect single uppercase initials (e.g., N.R.E. or R.B.I.)
        protected = re.sub(r"\b([A-Z])\.(?=\s*[A-Z]\b)", rf"\1{_DOT_PLACEHOLDER}", protected)
        return protected

    @staticmethod
    def _restore_periods(text: str) -> str:
        return text.replace(_DOT_PLACEHOLDER, ".")

    def split_text(self, text: str) -> List[str]:
        """Splits a single banking passage into clean, self-contained sentence strings."""
        if not text or not text.strip():
            return []

        # Normalize line breaks: treat newline bullets and numbered lines as explicit boundaries
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        raw_lines = [ln.strip() for ln in normalized.split("\n") if ln.strip()]

        candidate_sentences: List[str] = []
        for line in raw_lines:
            # Split inline numbered procedures like "1. Log in to the app. 2. Tap Cards."
            # while keeping "1." attached to its own step sentence.
            step_split = re.split(r"(?<=[.!?])\s+(?=(?:\(?\d{1,2}[\.\)]|[\u2022\-\*])\s+[A-Z])", line)
            for chunk in step_split:
                # Protect leading "1. " step marker before sentence boundary regex
                chunk_p = re.sub(r"^(\s*\(?\d{1,2})\.\s+", rf"\1{_DOT_PLACEHOLDER} ", chunk)
                chunk_p = self._protect_periods(chunk_p)

                # Split at sentence-ending punctuation followed by whitespace + capital/digit/bracket/bullet/quote
                parts = re.split(
                    r"(?<=[.!?])\s+(?=[\[\(\"'\u201c\u2018\u2022A-Z0-9₹])",
                    chunk_p,
                )
                for part in parts:
                    restored = self._restore_periods(part).strip()
                    restored = re.sub(r"\s+", " ", restored)
                    if not restored:
                        continue
                    # Merge degenerate tiny fragments (e.g. standalone "Step 1.") into next or previous if needed
                    if len(restored) <= 4 and candidate_sentences:
                        candidate_sentences[-1] = f"{candidate_sentences[-1]} {restored}"
                    else:
                        candidate_sentences.append(restored)

        return candidate_sentences

    @staticmethod
    def _locate_in_passage(raw_passage: str, clean_text: str, search_from: int) -> Tuple[int, int, int]:
        """Finds exact character [start, end) of `clean_text` inside `raw_passage` starting at `search_from`."""
        if not raw_passage or not clean_text:
            return search_from, search_from, search_from
        idx = raw_passage.find(clean_text, search_from)
        if idx != -1:
            end_i = idx + len(clean_text)
            return idx, end_i, end_i
        tokens = [re.escape(tok) for tok in clean_text.split() if tok]
        if tokens:
            rx = re.compile(r"\s+".join(tokens))
            m = rx.search(raw_passage, pos=search_from)
            if m:
                return m.start(), m.end(), m.end()
        fallback_end = min(len(raw_passage), search_from + len(clean_text))
        return search_from, fallback_end, fallback_end

    def segment_passages(
        self,
        passages: Sequence[str],
        section_contexts: Optional[Sequence[str]] = None,
    ) -> List[SegmentedSentence]:
        """
        Segments a list of retrieved passages into globally indexed SegmentedSentence objects [0..K-1],
        annotating discourse links (header->bullet, rule->exception, anchor->pronoun) and passage char offsets.
        """
        results: List[SegmentedSentence] = []
        global_id = 0

        for p_idx, passage in enumerate(passages):
            raw_passage_str = passage or ""
            sec = ""
            if section_contexts and p_idx < len(section_contexts):
                sec = (section_contexts[p_idx] or "").strip()

            body = raw_passage_str.strip()
            passage_cursor = 0
            # Extract inline leading "[Section > Topic]" tag if already embedded in passage
            inline_sec_match = re.match(r"^(\s*\[([^\]]{3,80})\]\s*)(.+)$", raw_passage_str, flags=re.DOTALL)
            if inline_sec_match and not sec:
                sec = inline_sec_match.group(2).strip()
                body = inline_sec_match.group(3).strip()
                passage_cursor = inline_sec_match.end(1)

            raw_sents = self.split_text(body)
            active_header_id: Optional[int] = None
            passage_start_id = global_id

            for s_local_idx, s_text in enumerate(raw_sents):
                is_bullet = bool(BULLET_ITEM_RE.match(s_text))
                clean_text = BULLET_ITEM_RE.sub("", s_text).strip() if is_bullet else s_text

                p_char_start, p_char_end, passage_cursor = self._locate_in_passage(
                    raw_passage_str, clean_text, passage_cursor
                )

                prefix_len = 0
                if s_local_idx == 0 and sec and self.attach_section_prefix_to_first:
                    if not clean_text.startswith(f"[{sec}]"):
                        prefix_str = f"[{sec}] "
                        display_text = f"{prefix_str}{clean_text}"
                        prefix_len = len(prefix_str)
                    else:
                        display_text = clean_text
                else:
                    display_text = clean_text

                is_header = bool(LIST_HEADER_END_RE.search(clean_text))
                is_exc = bool(EXCEPTION_START_RE.match(clean_text))
                has_pronoun = bool(DANGLING_PRONOUN_START_RE.search(clean_text)) and s_local_idx > 0

                # Link child items to active list header: either explicit bullets OR immediate non-header sentences
                # following a colon/following-scenarios header within the same passage
                is_child_of_header = (
                    active_header_id is not None
                    and not is_header
                    and not is_exc
                    and not clean_text.endswith("?")
                    and (is_bullet or ((global_id - active_header_id) <= 6 and len(clean_text.split()) >= 5))
                )
                parent_hdr = active_header_id if is_child_of_header else None
                modifies_id = (global_id - 1) if (is_exc and global_id > passage_start_id) else None

                seg = SegmentedSentence(
                    id=global_id,
                    text=display_text,
                    passage_idx=p_idx,
                    section_context=sec,
                    is_exception_clause=is_exc,
                    is_list_header=is_header,
                    is_bullet_item=is_bullet,
                    has_dangling_pronoun=has_pronoun,
                    parent_header_id=parent_hdr,
                    modifies_sentence_id=modifies_id,
                    passage_char_start=p_char_start,
                    passage_char_end=p_char_end,
                    prefix_len=prefix_len,
                )
                results.append(seg)

                if is_header:
                    active_header_id = global_id
                elif not is_bullet and not is_exc and active_header_id is not None and (global_id - active_header_id) >= 6:
                    # Reset list header scope after non-bullet prose window
                    active_header_id = None

                global_id += 1

        return results

    @staticmethod
    def annotate_sentence_dicts(sentence_dicts: List[dict]) -> List[dict]:
        """
        Ensures pre-split sentence dicts carry complete discourse links (`is_list_header`,
        `is_exception_clause`, `has_dangling_pronoun`, `parent_header_id`, `modifies_sentence_id`)
        even when passed directly as strings/dicts without `segment_passages`.
        """
        last_p_idx = None
        active_header_id: Optional[int] = None
        p_local_idx = 0
        prev_sid: Optional[int] = None

        for d in sentence_dicts:
            sid = int(d["id"])
            p_idx = int(d.get("passage_idx", 0))
            if p_idx != last_p_idx:
                last_p_idx = p_idx
                active_header_id = None
                p_local_idx = 0
                prev_sid = None

            raw_txt = str(d.get("text", "")).strip()
            clean_txt = re.sub(r"^\s*\[[^\]]{2,90}\]\s*", "", raw_txt).strip()

            is_bullet = bool(d.get("is_bullet_item")) or bool(BULLET_ITEM_RE.match(clean_txt))
            if is_bullet:
                clean_txt = BULLET_ITEM_RE.sub("", clean_txt).strip()

            is_doc_subhdr = bool(
                len(clean_txt.split()) <= 7
                and re.match(r"^(?:income\s+proof\s+for\b|property\s+documents\b|identity\s+and\s+address\s+proof\b)", clean_txt, re.IGNORECASE)
            )
            is_header = bool(d.get("is_list_header")) or is_doc_subhdr or (
                bool(LIST_HEADER_END_RE.search(clean_txt)) and not clean_txt.endswith("?")
            )
            is_tiny_sublabel = is_header and len(clean_txt.split()) <= 2 and active_header_id is not None and (sid - active_header_id) <= 7
            is_exc = bool(d.get("is_exception_clause")) or bool(EXCEPTION_START_RE.match(raw_txt))
            has_pronoun = bool(d.get("has_dangling_pronoun")) or (
                bool(DANGLING_PRONOUN_START_RE.search(clean_txt)) and p_local_idx > 0
            )

            is_cta_line = clean_txt.lower().startswith(("click here", "read more", "know more", "apply now", "explore now", "view all"))
            parent_hdr = d.get("parent_header_id")
            if parent_hdr is None and (
                active_header_id is not None
                and (not is_header or is_tiny_sublabel)
                and not is_exc
                and not is_cta_line
                and not raw_txt.startswith("[")
                and not clean_txt.endswith("?")
                and (is_bullet or ((sid - active_header_id) <= 9 and (len(clean_txt.split()) >= 2 or is_tiny_sublabel)))
            ):
                parent_hdr = active_header_id

            modifies_id = d.get("modifies_sentence_id")
            if modifies_id is None and is_exc and prev_sid is not None:
                modifies_id = prev_sid

            d["is_bullet_item"] = is_bullet
            d["is_list_header"] = is_header
            d["is_exception_clause"] = is_exc
            d["has_dangling_pronoun"] = has_pronoun
            d["parent_header_id"] = parent_hdr
            d["modifies_sentence_id"] = modifies_id

            if is_header and not is_tiny_sublabel:
                active_header_id = sid
            elif (raw_txt.startswith("[") or is_cta_line) and active_header_id is not None:
                active_header_id = None
            elif not is_bullet and not is_exc and active_header_id is not None and (sid - active_header_id) >= 9:
                active_header_id = None

            prev_sid = sid
            p_local_idx += 1

        return sentence_dicts

    @staticmethod
    def enforce_discourse_couplings(
        selected_ids: Sequence[int],
        sentences: Sequence[SegmentedSentence],
        couple_exceptions: bool = True,
        couple_headers: bool = True,
        couple_header_children: bool = True,
        couple_pronoun_anchors: bool = True,
    ) -> List[int]:
        """
        Deterministic discourse completeness helper:
        - Upward: Ensures any selected bullet/child sentence brings its parent list header right before it.
        - Downward: Ensures any selected list header ('in the following scenarios:', 'as follows:') whose
          children were NOT yet selected brings its child items right after it so headers never dangle!
        - Exceptions: Ensures any selected rule sentence brings an immediately following mandatory exception clause ('However/Unless').
        - Pronouns: Ensures sentences starting with unresolved anaphora ('It', 'These', 'However') bring their immediate same-passage anchor.
        """
        if not selected_ids:
            return []

        by_id = {s.id: s for s in sentences}
        selected_set = {int(x) for x in selected_ids if int(x) in by_id}

        exceptions_for: dict[int, List[int]] = {}
        children_for: dict[int, List[int]] = {}
        for s in sentences:
            if s.is_exception_clause and s.modifies_sentence_id is not None:
                exceptions_for.setdefault(s.modifies_sentence_id, []).append(s.id)
            if s.parent_header_id is not None:
                children_for.setdefault(s.parent_header_id, []).append(s.id)

        ordered: List[int] = []
        seen: set[int] = set()

        def add_id(sid: int):
            if sid in by_id and sid not in seen:
                seen.add(sid)
                ordered.append(sid)

        for sid in selected_ids:
            if sid not in by_id:
                continue
            sent = by_id[sid]

            if couple_headers and sent.parent_header_id is not None and sent.parent_header_id not in selected_set:
                add_id(sent.parent_header_id)

            if (
                couple_pronoun_anchors
                and (sent.has_dangling_pronoun or sent.is_exception_clause)
                and (sid - 1) in by_id
            ):
                # Walk back 1 sentence (and a 2nd sentence when `prev1` itself is anaphoric or `sent` references 'above')
                prev1 = sid - 1
                if by_id[prev1].passage_idx == sent.passage_idx and not by_id[prev1].text.strip().endswith("?"):
                    needs_prev2 = (
                        by_id[prev1].has_dangling_pronoun
                        or by_id[prev1].is_exception_clause
                        or "above" in sent.text.lower()
                    )
                    if (
                        needs_prev2
                        and (sid - 2) in by_id
                        and by_id[sid - 2].passage_idx == sent.passage_idx
                        and not by_id[sid - 2].text.strip().endswith("?")
                    ):
                        prev2 = sid - 2
                        if prev2 not in selected_set and prev2 not in seen:
                            if prev1 in seen:
                                seen.add(prev2)
                                ordered.insert(ordered.index(prev1), prev2)
                            else:
                                add_id(prev2)
                    if prev1 not in selected_set:
                        add_id(prev1)

            add_id(sid)

            # Downward completeness: if `sid` is a list-introducing header directly chosen by the pointer,
            # include its enumerated scenario/checklist/implication children (<=8 items) or all children when none were picked yet!
            if couple_header_children and sid in children_for:
                kids = children_for[sid]
                is_enumerated_list_hdr = bool(
                    re.search(
                        r"(?:\bfollowing\s+(?:scenarios|cases|conditions|situations|circumstances|implications|documents|items|requirements|features|steps)\b|\blist\s+of\s+(?:documents|items|requirements)\b.*:\s*$|^example\s*:\s*$|^income\s+proof\s+for\b|^property\s+documents\b)",
                        sent.text,
                        re.IGNORECASE,
                    )
                )
                if (is_enumerated_list_hdr and len(kids) <= 8) or not any(kid in selected_set for kid in kids):
                    for kid in kids[:9]:
                        add_id(kid)
                        if couple_exceptions and kid in exceptions_for:
                            for exc_id in exceptions_for[kid]:
                                if exc_id not in selected_set:
                                    add_id(exc_id)

            if couple_exceptions and sid in exceptions_for:
                for exc_id in exceptions_for[sid]:
                    if exc_id not in selected_set:
                        add_id(exc_id)

        return ordered
