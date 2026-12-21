"""
Universal Local-CPU File, Table, Bank-Statement & OCR Ingestion Engine (`universal_file_ingestor.py`).

Enables any SLMAgents-built application (and standalone `engine.py` / `server.py`) to accept,
parse, and extract structured domain records from real-world binary & text files 100% locally on CPU:
  - PDF documents (`.pdf`):
      1. `pdfplumber` structured table extraction
      2. `pymupdf` (`fitz`) coordinate-grouped horizontal row reconstruction (handles borderless
         multi-column bank statements such as HDFC / ICICI / SBI / Chase / BofA `Acct_State*.pdf`)
      3. `pypdf` & pure-stdlib `zlib` `FlateDecode` `BT...ET` stream fallback
      4. Automatic `RapidOCR` ONNX fallback on rasterized pages for scanned image PDFs
  - Spreadsheets (`.xlsx`, `.xls`, `.csv`, `.tsv`)
  - Structured & office files (`.json`, `.docx`, `.txt`, `.md`, `.log`)
  - Receipt / statement images (`.png`, `.jpg`, `.jpeg`, `.webp`) via `RapidOCR`
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import zlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Date & Currency Parsing Utilities (Multi-Region Bank Statement Ready)
# ---------------------------------------------------------------------------

_MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_LEADING_DATE_RE = re.compile(
    r"^\s*("
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}[\s\-/]+[A-Za-z]{3,9}[\s\-/,]*\d{2,4}"
    r"|[A-Za-z]{3,9}[\s\-]+\d{1,2},?[\s\-]+\d{2,4}"
    r")\b",
    re.IGNORECASE,
)

_ANY_DATE_RE = re.compile(
    r"\b("
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}[\s\-/]+[A-Za-z]{3,9}[\s\-/,]*\d{2,4}"
    r"|[A-Za-z]{3,9}[\s\-]+\d{1,2},?[\s\-]+\d{2,4}"
    r")\b",
    re.IGNORECASE,
)

_AMOUNT_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9/.\-])"
    r"(\(?\s*[-+]?\s*(?:[$€£₹]|Rs\.?|INR|USD|EUR|GBP)?\s*"
    r"(?:\d{1,3}(?:,\d{2,3})+|\d+)\.\d{1,2}\s*\)?"
    r"(?:\s*(?:CR|DR|Cr|Dr|cr|dr))?)"
    r"(?![A-Za-z0-9/.\-])"
)

_NON_TX_NOISE_RE = re.compile(
    r"\b(?:opening\s+balance|closing\s+balance|brought\s+forward|carried\s+forward|"
    r"statement\s+of\s+account|account\s+summary|total\s+debits?|total\s+credits?|"
    r"generated\s+on|page\s+\d+\s+of\s+\d+|ifsc\s*code|micr\s*code|customer\s*id|"
    r"account\s+number|branch\s+code|minimum\s+amount\s+due|credit\s+limit)\b",
    re.IGNORECASE,
)


def _expand_two_digit_year(y: int) -> int:
    if y < 100:
        return (2000 + y) if y < 70 else (1900 + y)
    return y


def normalize_date_string(raw: Any, prefer_day_first: bool = True) -> str:
    """Normalizes diverse regional date formats into ISO `YYYY-MM-DD`, returning `''` when not a date."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    # Strip trailing timestamp if present
    s_clean = re.sub(r"\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?.*$", "", s).strip()

    # 1. YYYY-MM-DD / YYYY/MM/DD
    m_iso = re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$", s_clean)
    if m_iso:
        y, m, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        if 1900 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31:
            try:
                return datetime(y, m, d).strftime("%Y-%m-%d")
            except ValueError:
                return ""

    # 2. DD/MM/YYYY or MM/DD/YYYY
    m_num = re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$", s_clean)
    if m_num:
        a, b, y = int(m_num.group(1)), int(m_num.group(2)), _expand_two_digit_year(int(m_num.group(3)))
        if 1900 <= y <= 2100:
            if a > 12 and 1 <= b <= 12:
                d, m = a, b
            elif b > 12 and 1 <= a <= 12:
                m, d = a, b
            elif prefer_day_first:
                d, m = a, b
            else:
                m, d = a, b
            try:
                return datetime(y, m, d).strftime("%Y-%m-%d")
            except ValueError:
                return ""

    # 3. DD Mon YYYY / DD-MMM-YY
    m_dmy_alpha = re.match(r"^(\d{1,2})[\s\-/]+([A-Za-z]{3,9})[\s\-/,]*(\d{2,4})$", s_clean)
    if m_dmy_alpha:
        d = int(m_dmy_alpha.group(1))
        mon = _MONTH_MAP.get(m_dmy_alpha.group(2).lower()[:3], 0)
        y = _expand_two_digit_year(int(m_dmy_alpha.group(3)))
        if mon and 1900 <= y <= 2100:
            try:
                return datetime(y, mon, d).strftime("%Y-%m-%d")
            except ValueError:
                return ""

    # 4. Mon DD, YYYY
    m_mdy_alpha = re.match(r"^([A-Za-z]{3,9})[\s\-]+(\d{1,2}),?[\s\-]+(\d{2,4})$", s_clean)
    if m_mdy_alpha:
        mon = _MONTH_MAP.get(m_mdy_alpha.group(1).lower()[:3], 0)
        d = int(m_mdy_alpha.group(2))
        y = _expand_two_digit_year(int(m_mdy_alpha.group(3)))
        if mon and 1900 <= y <= 2100:
            try:
                return datetime(y, mon, d).strftime("%Y-%m-%d")
            except ValueError:
                return ""

    return ""


def parse_currency_amount(raw: Any) -> Optional[Tuple[float, str]]:
    """
    Parses currency strings such as `'$1,245.50'`, `'₹ 3,400.00 Dr'`, `'(89.99)'`, `'-42.10'`, `'5000.00 CR'`.
    Returns `(positive_magnitude, direction)` where `direction` is `'debit'`, `'credit'`, or `'neutral'`,
    or `None` when `raw` is not a valid numeric amount.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if val == 0.0:
            return 0.0, "neutral"
        return round(abs(val), 2), ("debit" if val < 0 else "neutral")

    s = str(raw).strip()
    if not s or s in ("-", "--", "N/A", "NA", "nil", "null", "None"):
        return None

    direction = "neutral"
    if re.search(r"\b(?:dr|debit|withdrawal)\b", s, re.IGNORECASE) or (s.startswith("(") and s.endswith(")")):
        direction = "debit"
    elif re.search(r"\b(?:cr|credit|deposit)\b", s, re.IGNORECASE):
        direction = "credit"

    cleaned = re.sub(r"(?:[$€£₹]|Rs\.?|INR|USD|EUR|GBP|CR|DR|Cr|Dr|\s|,|\(|\))", "", s)
    if not cleaned:
        return None
    if cleaned.startswith("-"):
        direction = "debit"
    elif cleaned.startswith("+") and direction == "neutral":
        direction = "credit"

    try:
        num = float(cleaned)
    except ValueError:
        return None
    if abs(num) > 1e11:
        # Guard against 12+ digit account/reference numbers being misread as amounts
        return None
    return round(abs(num), 2), direction


def _detect_day_first_preference(text: str) -> bool:
    """Infers DD/MM vs MM/DD across a document by inspecting unambiguous day > 12 tokens."""
    dmy_hits = 0
    mdy_hits = 0
    for m in re.finditer(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b", text or ""):
        a, b = int(m.group(1)), int(m.group(2))
        if a > 12 and 1 <= b <= 12:
            dmy_hits += 1
        elif b > 12 and 1 <= a <= 12:
            mdy_hits += 1
    if mdy_hits > dmy_hits:
        return False
    return True


# ---------------------------------------------------------------------------
# Multi-Layer Local CPU PDF Extractor (Digital Tables + Coordinates + OCR)
# ---------------------------------------------------------------------------

def _extract_pdf_stdlib_fallback(raw_bytes: bytes) -> str:
    """Pure-stdlib `zlib` PDF `FlateDecode` `BT...ET` text extractor fallback."""
    texts: List[str] = []

    def _collect_tj(blob: str) -> None:
        for bt in re.findall(r"BT\b([\s\S]*?)\bET", blob):
            line_parts: List[str] = []
            for m_lit in re.finditer(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj|\[([\s\S]*?)\]\s*TJ", bt):
                if m_lit.group(1) is not None:
                    txt = m_lit.group(1)
                    txt = txt.replace(r"\(", "(").replace(r"\)", ")").replace(r"\n", "\n").replace(r"\t", " ")
                    line_parts.append(txt)
                elif m_lit.group(2) is not None:
                    arr = m_lit.group(2)
                    pieces = [
                        p.replace(r"\(", "(").replace(r"\)", ")")
                        for p in re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", arr)
                    ]
                    if pieces:
                        line_parts.append("".join(pieces))
            if line_parts:
                texts.append(" ".join(line_parts))

    # 1. Inspect uncompressed streams first
    _collect_tj(raw_bytes.decode("latin-1", errors="ignore"))

    # 2. Decompress FlateDecode streams
    for m_st in re.finditer(rb"stream\r?\n([\s\S]*?)\r?\nendstream", raw_bytes):
        comp = m_st.group(1)
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
            try:
                dec = zlib.decompress(comp, wbits).decode("latin-1", errors="ignore")
                _collect_tj(dec)
                break
            except Exception:
                continue

    return "\n".join(t.strip() for t in texts if t.strip())


def _extract_pdf_bytes(raw_bytes: bytes) -> Tuple[str, List[Dict[str, Any]], int]:
    """
    Extracts `(full_text, structured_tables, page_count)` from PDF bytes using:
      1. `pdfplumber` tables + text
      2. `pymupdf` (`fitz`) horizontal coordinate-aligned rows (essential for borderless bank statements)
      3. `pypdf` / stdlib `zlib` fallback
      4. `RapidOCR` on rasterized pages when scanned PDF has near-zero text
    """
    tables: List[Dict[str, Any]] = []
    page_texts: List[str] = []
    coord_lines_all: List[str] = []
    page_count = 0

    # Layer 1: pdfplumber for bordered/semi-bordered tables
    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            page_count = len(pdf.pages)
            for p_idx, page in enumerate(pdf.pages):
                try:
                    p_tables = page.extract_tables() or []
                except Exception:
                    p_tables = []
                for raw_tbl in p_tables:
                    cleaned_rows = [
                        [str(cell or "").replace("\n", " ").strip() for cell in row]
                        for row in (raw_tbl or [])
                        if row and any(str(c or "").strip() for c in row)
                    ]
                    if len(cleaned_rows) >= 2:
                        headers = [h or f"col_{i+1}" for i, h in enumerate(cleaned_rows[0])]
                        row_dicts = []
                        for r in cleaned_rows[1:]:
                            padded = r + [""] * max(0, len(headers) - len(r))
                            row_dicts.append({headers[i]: padded[i] for i in range(len(headers))})
                        tables.append({"page": p_idx + 1, "headers": headers, "rows": row_dicts})
                try:
                    ptxt = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
                except Exception:
                    ptxt = ""
                if ptxt.strip():
                    page_texts.append(ptxt.strip())
    except Exception:
        pass

    # Layer 2: PyMuPDF (`pymupdf` / `fitz`) horizontal Y-coordinate row reconstruction + OCR rasterizer
    fitz_mod = None
    try:
        import pymupdf as fitz_mod  # type: ignore
    except ImportError:
        try:
            import fitz as fitz_mod  # type: ignore
        except ImportError:
            fitz_mod = None

    if fitz_mod is not None:
        try:
            doc = fitz_mod.open(stream=raw_bytes, filetype="pdf")
            page_count = max(page_count, len(doc))
            for page in doc:
                words = page.get_text("words") or []
                # Each word tuple: (x0, y0, x1, y1, "word", block_no, line_no, word_no)
                if words:
                    words_sorted = sorted(words, key=lambda w: (round(float(w[1]) / 3.5), float(w[0])))
                    buckets: List[Tuple[float, List[Tuple[float, str]]]] = []
                    for w in words_sorted:
                        x0, y0, txt_w = float(w[0]), float(w[1]), str(w[4]).strip()
                        if not txt_w:
                            continue
                        if buckets and abs(y0 - buckets[-1][0]) <= 3.8:
                            buckets[-1][1].append((x0, txt_w))
                        else:
                            buckets.append((y0, [(x0, txt_w)]))
                    page_lines = []
                    for _, row_words in buckets:
                        row_words.sort(key=lambda item: item[0])
                        page_lines.append("  ".join(w_txt for _, w_txt in row_words))
                    if page_lines:
                        coord_lines_all.append("\n".join(page_lines))

            # Layer 4: Scanned PDF RapidOCR fallback if text is empty/minimal
            combined_so_far = "\n".join(coord_lines_all or page_texts).strip()
            if len(combined_so_far) < 25 and len(doc) > 0:
                try:
                    from rapidocr_onnxruntime import RapidOCR  # type: ignore

                    ocr = RapidOCR()
                    ocr_pages: List[str] = []
                    for p_i in range(min(len(doc), 8)):
                        pix = doc[p_i].get_pixmap(dpi=180, alpha=False)
                        img_bytes = pix.tobytes("png")
                        ocr_res, _ = ocr(img_bytes)
                        if ocr_res:
                            # Group OCR boxes by vertical Y midpoint so tabular rows stay on single lines
                            items = []
                            for box, txt_o, _conf in ocr_res:
                                y_mid = sum(pt[1] for pt in box) / 4.0
                                x_left = min(pt[0] for pt in box)
                                items.append((y_mid, x_left, str(txt_o).strip()))
                            items.sort(key=lambda t: (round(t[0] / 12.0), t[1]))
                            row_groups: List[Tuple[float, List[Tuple[float, str]]]] = []
                            for ym, xl, tx_s in items:
                                if not tx_s:
                                    continue
                                if row_groups and abs(ym - row_groups[-1][0]) <= 12.0:
                                    row_groups[-1][1].append((xl, tx_s))
                                else:
                                    row_groups.append((ym, [(xl, tx_s)]))
                            ocr_pages.append(
                                "\n".join(
                                    "  ".join(t for _, t in sorted(grp, key=lambda x: x[0]))
                                    for _, grp in row_groups
                                )
                            )
                    if ocr_pages:
                        coord_lines_all.extend(ocr_pages)
                except Exception:
                    pass
            doc.close()
        except Exception:
            pass

    # Layer 3: pypdf + stdlib zlib fallback if still empty
    if not coord_lines_all and not page_texts:
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(io.BytesIO(raw_bytes))
            page_count = max(page_count, len(reader.pages))
            for pg in reader.pages:
                t = (pg.extract_text() or "").strip()
                if t:
                    page_texts.append(t)
        except Exception:
            pass

    if not coord_lines_all and not page_texts:
        stdlib_txt = _extract_pdf_stdlib_fallback(raw_bytes)
        if stdlib_txt:
            page_texts.append(stdlib_txt)
            page_count = max(page_count, 1)

    best_text = "\n\n".join(coord_lines_all if coord_lines_all else page_texts).strip()
    return best_text, tables, max(page_count, 1 if best_text else 0)


# ---------------------------------------------------------------------------
# Structured Row & Bank Statement Transaction Normalization
# ---------------------------------------------------------------------------

def _normalize_table_rows_to_transactions(
    tables: Sequence[Dict[str, Any]],
    prefer_day_first: bool = True,
) -> List[Dict[str, Any]]:
    """Extracts normalized `{date, description, amount, type, ...}` transactions from structured tables."""
    tx_list: List[Dict[str, Any]] = []
    for tbl in tables:
        rows = tbl.get("rows") or []
        if not rows or not isinstance(rows, list):
            continue
        sample_keys = list(rows[0].keys())
        date_col = next(
            (k for k in sample_keys if re.search(r"\b(?:txn|tran|value|post(?:ing)?|trans)?\s*date\b", k, re.I)),
            next((k for k in sample_keys if "date" in k.lower()), ""),
        )
        desc_col = next(
            (
                k for k in sample_keys
                if re.search(r"\b(?:description|narration|particulars|details|merchant|memo|remarks|payee|title|item)\b", k, re.I)
            ),
            "",
        )
        debit_col = next(
            (k for k in sample_keys if re.search(r"\b(?:withdrawal|debit|dr\b|spent|outflow|expense|charge)", k, re.I)),
            "",
        )
        credit_col = next(
            (k for k in sample_keys if re.search(r"\b(?:deposit|credit|cr\b|inflow|income)", k, re.I)),
            "",
        )
        amt_col = next(
            (k for k in sample_keys if re.search(r"\b(?:amount|amt|value|total|price|cost)\b", k, re.I) and "balance" not in k.lower()),
            "",
        )
        bal_col = next((k for k in sample_keys if "balance" in k.lower()), "")
        cat_col = next((k for k in sample_keys if "category" in k.lower() or "type" in k.lower()), "")

        for r in rows:
            if not isinstance(r, dict):
                continue
            raw_joined = " ".join(str(v) for v in r.values() if v)
            if _NON_TX_NOISE_RE.search(raw_joined):
                continue

            dt_iso = normalize_date_string(r.get(date_col, ""), prefer_day_first=prefer_day_first) if date_col else ""
            if not dt_iso:
                for v in r.values():
                    m_d = _LEADING_DATE_RE.match(str(v or ""))
                    if m_d:
                        dt_iso = normalize_date_string(m_d.group(1), prefer_day_first=prefer_day_first)
                        if dt_iso:
                            break

            amt_val: Optional[float] = None
            tx_type = "debit"
            if debit_col and parse_currency_amount(r.get(debit_col)):
                parsed_d = parse_currency_amount(r.get(debit_col))
                if parsed_d and parsed_d[0] > 0:
                    amt_val, tx_type = parsed_d[0], "debit"
            if amt_val is None and credit_col and parse_currency_amount(r.get(credit_col)):
                parsed_c = parse_currency_amount(r.get(credit_col))
                if parsed_c and parsed_c[0] > 0:
                    amt_val, tx_type = parsed_c[0], "credit"
            if amt_val is None and amt_col:
                parsed_a = parse_currency_amount(r.get(amt_col))
                if parsed_a and parsed_a[0] > 0:
                    amt_val = parsed_a[0]
                    tx_type = parsed_a[1] if parsed_a[1] != "neutral" else "debit"

            if amt_val is None:
                # Scan remaining non-balance columns for a currency value
                for k, v in r.items():
                    if k in (date_col, desc_col, bal_col) or "balance" in k.lower():
                        continue
                    parsed_v = parse_currency_amount(v)
                    if parsed_v and parsed_v[0] > 0:
                        amt_val = parsed_v[0]
                        tx_type = parsed_v[1] if parsed_v[1] != "neutral" else "debit"
                        break

            desc_val = str(r.get(desc_col, "")).strip() if desc_col else ""
            if not desc_val:
                non_num_parts = [
                    str(v).strip()
                    for k, v in r.items()
                    if k not in (date_col, debit_col, credit_col, amt_col, bal_col)
                    and str(v or "").strip()
                    and parse_currency_amount(v) is None
                ]
                desc_val = " - ".join(non_num_parts).strip()

            if dt_iso and amt_val is not None and amt_val > 0:
                entry: Dict[str, Any] = {
                    "date": dt_iso,
                    "amount": round(float(amt_val), 2),
                    "description": desc_val or "Statement Transaction",
                    "type": tx_type,
                }
                if cat_col and str(r.get(cat_col, "")).strip():
                    entry["category"] = str(r[cat_col]).strip().lower()
                if bal_col:
                    parsed_b = parse_currency_amount(r.get(bal_col))
                    if parsed_b:
                        entry["balance"] = parsed_b[0]
                tx_list.append(entry)

    return tx_list


def extract_transactions_from_text_lines(text: str) -> List[Dict[str, Any]]:
    """
    Parses borderless PDF bank statements, OCR text, or plain-text ledgers into clean
    `{date, amount, description, type, ...}` records — handling multi-line narrations and
    disambiguating `[Transaction Amount, Closing Balance]` trailing columns.
    """
    if not text or not text.strip():
        return []
    prefer_dmy = _detect_day_first_preference(text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tx_records: List[Dict[str, Any]] = []
    pending_date = ""
    pending_desc_parts: List[str] = []

    for ln in lines:
        if _NON_TX_NOISE_RE.search(ln):
            pending_date = ""
            pending_desc_parts = []
            continue

        m_dt = _LEADING_DATE_RE.match(ln)
        row_date = ""
        remainder = ln
        if m_dt:
            cand_iso = normalize_date_string(m_dt.group(1), prefer_day_first=prefer_dmy)
            if cand_iso:
                row_date = cand_iso
                remainder = ln[m_dt.end() :].strip()
                # Strip secondary Value Date right after Txn Date (common in bank statements: `15/01/2026 15/01/2026 UPI/...`)
                m_dt2 = _LEADING_DATE_RE.match(remainder)
                if m_dt2 and normalize_date_string(m_dt2.group(1), prefer_day_first=prefer_dmy):
                    remainder = remainder[m_dt2.end() :].strip()

        amt_matches = list(_AMOUNT_TOKEN_RE.finditer(remainder))
        # Also allow plain integer amounts ONLY when line explicitly starts with a valid date and has 2+ tokens
        if not amt_matches and (row_date or pending_date):
            amt_matches = list(
                re.finditer(r"(?<=\s)([-+]?(?:[$€£₹]\s*)?\d{1,7}(?:\.\d{1,2})?)\s*$", remainder)
            )

        if row_date and amt_matches:
            # Extract transaction amount vs optional trailing running balance
            parsed_amts: List[Tuple[float, str, int, int]] = []
            for am in amt_matches:
                pa = parse_currency_amount(am.group(1))
                if pa is not None:
                    parsed_amts.append((pa[0], pa[1], am.start(), am.end()))

            if parsed_amts:
                # When 2+ decimal numbers sit at the end of a bank statement line, the last is almost always Closing Balance
                chosen = parsed_amts[-2] if len(parsed_amts) >= 2 and parsed_amts[-2][0] > 0 else parsed_amts[-1]
                bal_val = parsed_amts[-1][0] if len(parsed_amts) >= 2 else None
                first_amt_pos = parsed_amts[0][2]
                desc_raw = remainder[:first_amt_pos].strip(" \t-–|:,")
                desc_clean = re.sub(r"\s{2,}", " ", desc_raw).strip() or "Statement Entry"
                if chosen[0] > 0:
                    rec: Dict[str, Any] = {
                        "date": row_date,
                        "amount": chosen[0],
                        "description": desc_clean[:180],
                        "type": chosen[1] if chosen[1] != "neutral" else "debit",
                    }
                    if bal_val is not None:
                        rec["balance"] = bal_val
                    tx_records.append(rec)
                pending_date = ""
                pending_desc_parts = []
                continue

        if row_date and not amt_matches:
            # Multi-line statement entry where narration starts on date line and amount lands on next line
            pending_date = row_date
            pending_desc_parts = [remainder] if remainder else []
            continue

        if pending_date:
            if amt_matches:
                parsed_amts2 = []
                for am in amt_matches:
                    pa = parse_currency_amount(am.group(1))
                    if pa is not None:
                        parsed_amts2.append((pa[0], pa[1], am.start(), am.end()))
                if parsed_amts2:
                    chosen2 = parsed_amts2[-2] if len(parsed_amts2) >= 2 and parsed_amts2[-2][0] > 0 else parsed_amts2[-1]
                    prefix_desc = remainder[: parsed_amts2[0][2]].strip(" \t-–|:,")
                    if prefix_desc:
                        pending_desc_parts.append(prefix_desc)
                    full_desc = re.sub(r"\s{2,}", " ", " ".join(pending_desc_parts)).strip() or "Statement Entry"
                    if chosen2[0] > 0:
                        tx_records.append({
                            "date": pending_date,
                            "amount": chosen2[0],
                            "description": full_desc[:180],
                            "type": chosen2[1] if chosen2[1] != "neutral" else "debit",
                        })
                    pending_date = ""
                    pending_desc_parts = []
                    continue
            elif len(pending_desc_parts) < 3:
                pending_desc_parts.append(ln)
            else:
                pending_date = ""
                pending_desc_parts = []

    return tx_records


# ---------------------------------------------------------------------------
# CSV / JSON / XLSX / DOCX / Image Parsers
# ---------------------------------------------------------------------------

def _parse_csv_or_tsv_bytes(raw_bytes: bytes, default_delim: str = ",") -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        return "", [], []
    sample = text[:4096]
    delim = default_delim
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delim = dialect.delimiter
    except Exception:
        if "\t" in sample and sample.count("\t") > sample.count(","):
            delim = "\t"
        elif ";" in sample and sample.count(";") > sample.count(","):
            delim = ";"

    reader = list(csv.reader(io.StringIO(text), delimiter=delim))
    non_empty = [[c.strip() for c in r] for r in reader if r and any(c.strip() for c in r)]
    if len(non_empty) < 2:
        return text, [], extract_transactions_from_text_lines(text)

    headers = [h or f"col_{i+1}" for i, h in enumerate(non_empty[0])]
    rows: List[Dict[str, Any]] = []
    for r in non_empty[1:]:
        padded = r + [""] * max(0, len(headers) - len(r))
        rows.append({headers[i]: padded[i] for i in range(len(headers))})
    tables = [{"page": 1, "headers": headers, "rows": rows}]
    prefer_dmy = _detect_day_first_preference(text)
    txs = _normalize_table_rows_to_transactions(tables, prefer_day_first=prefer_dmy)
    return text, tables, txs


def _parse_json_bytes(raw_bytes: bytes) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    data = json.loads(text)
    items: List[Dict[str, Any]] = []
    if isinstance(data, list):
        items = [x for x in data if isinstance(x, dict)]
    elif isinstance(data, dict):
        for key in ("transactions", "records", "items", "rows", "data", "entries", "statement"):
            cand = data.get(key)
            if isinstance(cand, list) and cand and isinstance(cand[0], dict):
                items = cand
                break
        if not items:
            items = [data]

    headers = list(items[0].keys()) if items else []
    tables = [{"page": 1, "headers": headers, "rows": items}] if items else []
    txs = _normalize_table_rows_to_transactions(tables, prefer_day_first=True)
    # Preserve direct `{date, amount, description}` items even if date format is simple
    if not txs and items:
        for it in items:
            pa = parse_currency_amount(it.get("amount"))
            if pa is not None and (it.get("date") or it.get("description") or it.get("title")):
                txs.append({
                    "date": normalize_date_string(it.get("date")) or str(it.get("date") or datetime.now().strftime("%Y-%m-%d")),
                    "amount": pa[0],
                    "description": str(it.get("description") or it.get("title") or "Entry").strip(),
                    "type": str(it.get("type") or (pa[1] if pa[1] != "neutral" else "debit")),
                    **({"category": str(it["category"])} if it.get("category") else {}),
                })
    return text, tables, txs


def _parse_xlsx_bytes(raw_bytes: bytes) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    import openpyxl  # type: ignore

    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
    tables: List[Dict[str, Any]] = []
    text_chunks: List[str] = []
    for s_idx, sheet in enumerate(wb.worksheets):
        raw_rows = []
        for row in sheet.iter_rows(values_only=True):
            if row and any(cell is not None and str(cell).strip() for cell in row):
                vals = [
                    cell.strftime("%Y-%m-%d") if hasattr(cell, "strftime") else str(cell if cell is not None else "").strip()
                    for cell in row
                ]
                raw_rows.append(vals)
                text_chunks.append("  ".join(v for v in vals if v))
        if len(raw_rows) >= 2:
            headers = [h or f"col_{i+1}" for i, h in enumerate(raw_rows[0])]
            dict_rows = []
            for r in raw_rows[1:]:
                padded = r + [""] * max(0, len(headers) - len(r))
                dict_rows.append({headers[i]: padded[i] for i in range(len(headers))})
            tables.append({"page": s_idx + 1, "sheet": sheet.title, "headers": headers, "rows": dict_rows})
    wb.close()
    full_text = "\n".join(text_chunks)
    txs = _normalize_table_rows_to_transactions(tables, prefer_day_first=_detect_day_first_preference(full_text))
    return full_text, tables, txs


def _parse_docx_bytes(raw_bytes: bytes) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    import docx  # type: ignore

    doc = docx.Document(io.BytesIO(raw_bytes))
    paras = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    tables: List[Dict[str, Any]] = []
    for t_idx, tbl in enumerate(doc.tables):
        t_rows = []
        for row in tbl.rows:
            cells = [c.text.replace("\n", " ").strip() for c in row.cells]
            if any(cells):
                t_rows.append(cells)
        if len(t_rows) >= 2:
            headers = [h or f"col_{i+1}" for i, h in enumerate(t_rows[0])]
            dict_rows = [{headers[i]: (r + [""] * len(headers))[i] for i in range(len(headers))} for r in t_rows[1:]]
            tables.append({"page": t_idx + 1, "headers": headers, "rows": dict_rows})
    full_text = "\n".join(paras)
    prefer_dmy = _detect_day_first_preference(full_text)
    txs = _normalize_table_rows_to_transactions(tables, prefer_day_first=prefer_dmy) or extract_transactions_from_text_lines(full_text)
    return full_text, tables, txs


def _parse_image_ocr_bytes(raw_bytes: bytes) -> Tuple[str, List[Dict[str, Any]]]:
    from rapidocr_onnxruntime import RapidOCR  # type: ignore

    ocr = RapidOCR()
    ocr_res, _ = ocr(raw_bytes)
    if not ocr_res:
        return "", []
    items = []
    for box, txt_o, _conf in ocr_res:
        y_mid = sum(pt[1] for pt in box) / 4.0
        x_left = min(pt[0] for pt in box)
        items.append((y_mid, x_left, str(txt_o).strip()))
    items.sort(key=lambda t: (round(t[0] / 12.0), t[1]))
    groups: List[Tuple[float, List[Tuple[float, str]]]] = []
    for ym, xl, tx_s in items:
        if not tx_s:
            continue
        if groups and abs(ym - groups[-1][0]) <= 12.0:
            groups[-1][1].append((xl, tx_s))
        else:
            groups.append((ym, [(xl, tx_s)]))
    full_text = "\n".join("  ".join(t for _, t in sorted(grp, key=lambda x: x[0])) for _, grp in groups)
    return full_text, extract_transactions_from_text_lines(full_text)


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------

def decode_base64_or_data_url(content_b64: str) -> bytes:
    """Decodes either raw Base64 or a `data:<mime>;base64,...` Data URL into raw `bytes`."""
    if not content_b64:
        return b""
    s = content_b64.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    return base64.b64decode(s)


def parse_uploaded_file_bytes(
    filename: str,
    raw_bytes: bytes,
    mime_type: str = "",
) -> Dict[str, Any]:
    """
    Universal local-CPU file parser for built applications.
    Returns structured `{status, filename, file_type, page_count, text, tables, records, transactions, summary}`.
    """
    fname = os.path.basename(filename or "uploaded_file").strip() or "uploaded_file"
    ext = os.path.splitext(fname)[1].lower()
    mtype = (mime_type or "").lower()

    if not raw_bytes:
        return {
            "status": "error",
            "filename": fname,
            "message": f"Uploaded file '{fname}' is empty (0 bytes).",
            "records": [],
            "transactions": [],
        }

    # Sniff magic bytes when extension is missing or ambiguous
    if raw_bytes.startswith(b"%PDF") or ext == ".pdf" or "pdf" in mtype:
        file_kind = "pdf"
    elif ext in (".xlsx", ".xlsm") or "spreadsheetml" in mtype:
        file_kind = "xlsx"
    elif ext == ".docx" or "wordprocessingml" in mtype:
        file_kind = "docx"
    elif ext == ".json" or "json" in mtype:
        file_kind = "json"
    elif ext == ".tsv" or "tab-separated" in mtype:
        file_kind = "tsv"
    elif ext == ".csv" or "csv" in mtype:
        file_kind = "csv"
    elif ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp") or mtype.startswith("image/"):
        file_kind = "image"
    else:
        file_kind = "text"

    try:
        page_count = 1
        tables: List[Dict[str, Any]] = []
        transactions: List[Dict[str, Any]] = []
        text = ""

        if file_kind == "pdf":
            text, tables, page_count = _extract_pdf_bytes(raw_bytes)
            prefer_dmy = _detect_day_first_preference(text)
            tbl_txs = _normalize_table_rows_to_transactions(tables, prefer_day_first=prefer_dmy)
            line_txs = extract_transactions_from_text_lines(text)
            # Choose whichever layer captured richer valid transactions, deduplicating if complementary
            transactions = tbl_txs if len(tbl_txs) >= len(line_txs) else line_txs
        elif file_kind == "csv":
            text, tables, transactions = _parse_csv_or_tsv_bytes(raw_bytes, default_delim=",")
        elif file_kind == "tsv":
            text, tables, transactions = _parse_csv_or_tsv_bytes(raw_bytes, default_delim="\t")
        elif file_kind == "json":
            text, tables, transactions = _parse_json_bytes(raw_bytes)
        elif file_kind == "xlsx":
            text, tables, transactions = _parse_xlsx_bytes(raw_bytes)
        elif file_kind == "docx":
            text, tables, transactions = _parse_docx_bytes(raw_bytes)
        elif file_kind == "image":
            text, transactions = _parse_image_ocr_bytes(raw_bytes)
        else:
            text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
            # Try JSON or CSV heuristics if plain text looks structured
            if text.startswith(("[", "{")):
                try:
                    text, tables, transactions = _parse_json_bytes(raw_bytes)
                except Exception:
                    transactions = extract_transactions_from_text_lines(text)
            elif "," in text.splitlines()[0]:
                text, tables, transactions = _parse_csv_or_tsv_bytes(raw_bytes, default_delim=",")
            else:
                transactions = extract_transactions_from_text_lines(text)

        # Generic `records`: table row dicts if available, else `transactions`, else paragraph records
        records: List[Dict[str, Any]] = []
        if transactions:
            records = list(transactions)
        elif tables:
            for tbl in tables:
                records.extend(tbl.get("rows") or [])
        elif text:
            for idx, ln in enumerate([l.strip() for l in text.splitlines() if l.strip()][:200]):
                records.append({"line": idx + 1, "text": ln, "description": ln})

        total_amount = round(sum(float(t.get("amount") or 0.0) for t in transactions), 2)
        return {
            "status": "ok",
            "filename": fname,
            "file_type": file_kind,
            "size_bytes": len(raw_bytes),
            "page_count": page_count,
            "text": text[:50000],
            "tables": tables[:20],
            "records": records,
            "transactions": transactions,
            "summary": {
                "records_count": len(records),
                "transactions_count": len(transactions),
                "tables_count": len(tables),
                "total_amount": total_amount,
                "char_count": len(text),
            },
        }
    except Exception as exc:
        return {
            "status": "error",
            "filename": fname,
            "file_type": file_kind,
            "message": f"Failed to parse '{fname}': {exc}",
            "records": [],
            "transactions": [],
        }


def handle_builtin_file_parse_payload(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Checks if an action JSON payload is requesting universal file parsing (`action == 'parse_file'`,
    `'ingest_file'`, `'extract_file'`, or a `{file: {name, data/content_base64}}` upload payload),
    returning the parsed result dict or `None` if `payload` is a normal domain action.
    """
    if not isinstance(payload, dict):
        return None
    act = str(payload.get("action") or "").strip().lower()
    file_obj = payload.get("file") if isinstance(payload.get("file"), dict) else {}
    has_b64 = bool(
        payload.get("content_base64")
        or payload.get("data_url")
        or payload.get("file_base64")
        or file_obj.get("content_base64")
        or file_obj.get("data")
        or file_obj.get("base64")
    )
    if act not in ("parse_file", "ingest_file", "extract_file") and not (
        act in ("upload_file", "upload", "") and has_b64
    ):
        return None

    fname = str(
        payload.get("filename")
        or payload.get("name")
        or file_obj.get("name")
        or file_obj.get("filename")
        or "uploaded_file"
    )
    mtype = str(payload.get("mime_type") or payload.get("type") or file_obj.get("type") or "")
    b64_str = str(
        payload.get("content_base64")
        or payload.get("data_url")
        or payload.get("file_base64")
        or file_obj.get("content_base64")
        or file_obj.get("data")
        or file_obj.get("base64")
        or ""
    )
    raw_bytes = b""
    if b64_str:
        try:
            raw_bytes = decode_base64_or_data_url(b64_str)
        except Exception as exc:
            return {"status": "error", "filename": fname, "message": f"Invalid base64 file content: {exc}"}
    elif isinstance(payload.get("raw_text") or file_obj.get("text"), str):
        raw_bytes = str(payload.get("raw_text") or file_obj.get("text") or "").encode("utf-8")

    return parse_uploaded_file_bytes(fname, raw_bytes, mime_type=mtype)


def build_sample_pdf_bytes(rows: Optional[Sequence[Dict[str, Any]]] = None) -> bytes:
    """
    Builds a standards-compliant `%PDF-1.4` binary document containing realistic bank statement
    rows for automated Playwright & unit-test end-to-end PDF upload verification.
    """
    sample_rows = list(
        rows
        or [
            {"date": "2026-01-14", "description": "Dining at Bistro Restaurant", "amount": 85.50, "balance": 2414.50},
            {"date": "2026-01-18", "description": "Electricity Utility Bill", "amount": 124.00, "balance": 2290.50},
            {"date": "2026-01-22", "description": "Supermarket Grocery Shop", "amount": 96.25, "balance": 2194.25},
        ]
    )

    def _pdf_esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content_lines = [
        "BT",
        "/F1 12 Tf",
        "48 750 Td",
        "(Account Statement - FinanceAnalyzer Verification) Tj",
        "0 -24 Td",
        "/F1 10 Tf",
        "(Date          Description                         Debit       Balance) Tj",
    ]
    for r in sample_rows:
        dt = str(r.get("date") or "2026-01-15")
        desc = str(r.get("description") or "Transaction")[:32].ljust(34)
        amt = f"{float(r.get('amount') or 25.0):.2f}".rjust(9)
        bal = f"{float(r.get('balance') or 1000.0):.2f}".rjust(11)
        line_str = f"{dt}    {desc}  {amt}   {bal}"
        content_lines.extend(["0 -18 Td", f"({_pdf_esc(line_str)}) Tj"])
    content_lines.append("ET")
    stream_bytes = "\n".join(content_lines).encode("latin-1")

    objs: List[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1") + stream_bytes + b"\nendstream\nendobj\n",
    ]

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: List[int] = []
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return buf.getvalue()
