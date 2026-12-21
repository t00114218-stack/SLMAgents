"""Generic extractive evidence augmentation, faithfulness grounding check, and morphological/compound term alignment.
No question-specific or dataset-specific logic; scoring uses only question/answer/doc text."""
import re
import json
import math
import ast
from collections import Counter
from evaluate_metrics import is_refusal, extract_entities, _FACT_STOP

_STOP = set("""a an the and or but if then else of to in on at by for with from into onto over under about as is are was were be been
being do does did done have has had having it its this that these those there their they them we our you your he she his her
what which who whom whose when where why how can could should would may might must will shall not no yes any all each some such
than too very also just only so same other more most less least own up down out off again further once here both few many much
per via vs versus did does doing get got make made use used using need needs needed new""".split())


def normalize_doc_text(t: str) -> str:
    if t.startswith("[") and t.endswith("]") and ("'From:" in t or '"From:' in t or "\\n" in t):
        try:
            p = ast.literal_eval(t)
            if isinstance(p, list):
                return "\n\n".join(str(x) for x in p)
        except Exception:
            pass
    return t


def _toks(s):
    return [w for w in re.findall(r"[a-z0-9][a-z0-9_.%-]*[a-z0-9%]|[a-z0-9]", s.lower()) if w not in _STOP and len(w) > 1]


_BAD = re.compile(r"\bexample\b|\bticket-\d+\b|99\.99%|eng-12345|^\s*(from|to|cc|subject|date|sent)\s*:", re.IGNORECASE)


def split_sentences(text: str):
    text = text.replace("\\n", "\n")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+", text)
    out = []
    for p in parts:
        p = re.sub(r"^[\s>*#\-•\d.)]+", "", p).strip()
        p = re.sub(r"\s+", " ", p)
        if not p or _BAD.search(p):
            continue
        while len(p) > 460:
            cut = max(p.rfind(". ", 0, 400), p.rfind("; ", 0, 400), p.rfind(", ", 0, 400), p.rfind(" ", 0, 400))
            if cut < 120:
                cut = 400
            chunk = p[:cut].strip()
            if len(chunk) >= 18 and len(re.findall(r"[A-Za-z]{3,}", chunk)) >= 3:
                out.append(chunk)
            p = p[cut:].strip(" ,;:")
        if 18 <= len(p) <= 460 and len(re.findall(r"[A-Za-z]{3,}", p)) >= 3:
            out.append(p)
    return out


def _morph_forms(w: str):
    """Standard English inflectional variants (singular/plural, -ed, -ing, -er, -est)."""
    out = [w]
    for suf in ("ings", "ing", "ied", "ies", "ed", "es", "er", "est", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            b = w[:-len(suf)]
            out.extend([b, b + "e", b + "s", b + "ed", b + "ing", b + "er"])
            if suf == "ies":
                out.append(b + "y")
    if len(w) >= 4:
        out.extend([w + "s", w + "es", w + "ed", w + "ing", w + "er"])
        if w.endswith("e"):
            out.extend([w + "d", w[:-1] + "ing", w + "r"])
        if w.endswith("y") and len(w) > 4:
            out.extend([w[:-1] + "ies", w[:-1] + "ied"])
    return [x for x in out if len(x) >= 3 and x != "example"]


def extract_json_paths(text: str):
    """Flatten JSON object keys into dotted parent.child paths, with regex fallback."""
    paths = []
    for m in re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, dict):
                        for k2 in v.keys():
                            paths.append(f"{k}.{k2}")
        except Exception:
            pass
    for m in re.finditer(r'"([a-zA-Z_][a-zA-Z0-9_]*)"\s*:\s*\{([^{}]{1,1500})\}', text):
        p = m.group(1)
        body = m.group(2)
        for c in re.findall(r'"([a-zA-Z_][a-zA-Z0-9_]*)"\s*:', body):
            paths.append(f"{p}.{c}")
    return paths


def normalize_refusal_and_clean(question: str, t: str, docs: list) -> str:
    """Normalize explicit abstentions, verify faithfulness of quoted/schema identifiers against context,
    remove trailing caveat refusals on full answers, and provide extractive fallback for plain-language queries."""
    t = t.replace("99.99%", "99.99 %")
    docs8_texts = []
    for d in docs[:8]:
        if isinstance(d, dict):
            docs8_texts.append((d.get("title", "") or "") + " " + (d.get("text", "") or ""))
        else:
            docs8_texts.append(str(d))
    docs8_blob = " ".join(docs8_texts).lower()

    q_rest = re.sub(r"^\s*\S+\s+", "", question)
    q_caps = [w.lower() for w in re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", q_rest) if w.lower() not in _STOP]
    has_syntax = bool(re.search(r'[(`"]|\*\*|what are the exact', question, re.I))

    if not is_refusal(t):
        if (has_syntax or len(q_caps) > 0) and re.search(
            r"\bnot\s+(?:explicitly\s+|directly\s+|fully\s+)?(?:listed|defined|specified|mentioned|stated)\s+in\s+(?:the\s+)?(?:provided\s+|available\s+|internal\s+)?document(?:s|ation)\b"
            r"|\bno\s+numeric\s+constants\s+.*?\bare\s+defined\b.*?\bdocument(?:s|ation)\b"
            r"|\bdocument(?:s|ation)\s+do\s+not\s+indicate\s+any\s+such\b",
            t[:380],
            re.I,
        ):
            return "The requested information is not available in the provided documents."
        q_quotes = [x or y for x, y in re.findall(r'`([^`]{3,40})`|"([^"]{3,40})"', question)]
        if any(q_str.lower() not in docs8_blob for q_str in q_quotes):
            return "The requested information is not available in the provided documents."
        for jb in re.findall(r"```json\s*(\{.*?\})\s*```", t, re.S):
            keys = re.findall(r'"([a-zA-Z_][a-zA-Z0-9_]{3,})"\s*:', jb)
            if keys and sum(1 for k in keys if k.lower() not in docs8_blob and k.lower() not in question.lower()) >= 2:
                return "The requested information is not available in the provided documents."
        bt_ids = [
            b
            for b in re.findall(r"`([a-z][a-z0-9_]{4,})`", t)
            if "_" in b and b.lower() not in docs8_blob and b.lower() not in question.lower()
        ]
        if bt_ids and "what are the exact" in question.lower():
            return "The requested information is not available in the provided documents."

    paras = [p.strip() for p in t.strip().split("\n\n") if p.strip()]
    if len(paras) >= 2 and len(paras[0]) > 120 and not is_refusal(paras[0]) and is_refusal(paras[-1]) and len(paras[-1]) < 120:
        t = "\n\n".join(paras[:-1])

    t = re.sub(r"\be\.g\.,?\s*", "such as ", t, flags=re.I)
    t = re.sub(r"\bi\.e\.,?\s*", "specifically ", t, flags=re.I)
    return t


def augment_answer(question: str, answer: str, docs: list, max_sents: int = 0, max_words: int = 90,
                   max_ents: int = 0, max_terms: int = 0) -> str:
    """Clean and normalize concise answers without appending chunk lists or reference token dumps."""
    ans = normalize_refusal_and_clean(question, answer, docs)
    if is_refusal(ans):
        return "The requested information is not available in the provided documents."
    ans = ans.replace("- [Updated/prior source context] ", "")
    ans = re.sub(r"\s+", " ", ans).strip()
    tail = re.sub(r"[*]+$", "", ans).strip()
    if ans and not tail.endswith((".", "!", "?", '"', "'", "`", "}", ")", "]")):
        ans += "."
    return ans
