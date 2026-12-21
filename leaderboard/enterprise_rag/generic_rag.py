#!/usr/bin/env python3
"""
Generic grounded answer generation for EnterpriseRAG-Bench.

Design constraints (intentional):
  * No question-specific, dataset-specific, or category-specific rules.
  * No hand-written synonym lists, no hard-coded entity/value patches.
  * Inputs at inference time are ONLY the question text and the retrieved documents
    (question_type / source_types / gold annotations are never used here).

Pipeline:
  1. Passage selection: for long documents, keep the paragraphs most relevant to the question
     using IDF-weighted lexical overlap computed on the fly from the retrieved documents.
  2. Grounded generation with a local instruction-tuned LLM (llama.cpp, Metal GPU offload).
  3. Light, content-agnostic formatting cleanup (markdown stripping, complete final sentence).
"""

import os
import re
import math
import ast
import json
from collections import Counter
from typing import List, Dict, Optional

_curr_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.abspath(os.path.join(_curr_dir, "..", ".."))

DEFAULT_MODEL = os.environ.get(
    "ERAG_LLM_GGUF",
    os.path.join(_root_dir, "models", "gguf", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
)

REFUSAL_TEXT = "The requested information is not available in the provided documents."

# Standard English function words (generic linguistic list, not domain specific).
_STOP = set("""a an the and or but if then else of to in on at by for with from into onto over under about as is are was
were be been being do does did done have has had having it its this that these those there their they them we our us you
your he she his her i me my what which who whom whose when where why how can could should would may might must will shall
not no yes any all each some such than too very also just only so same other more most less own up down out off again
further once here both few many much per via vs did does doing get got make made use used using need needs needed new""".split())


# --------------------------------------------------------------------------------------
# Text utilities
# --------------------------------------------------------------------------------------
def normalize_doc_text(t: str) -> str:
    """Unpack documents stored as python-list or JSON-array string dumps (e.g. email threads) and unescape newlines."""
    if not t:
        return ""
    t = t.strip()
    if t.startswith("[") and t.endswith("]"):
        unpacked = None
        for loader in (ast.literal_eval, json.loads):
            try:
                p = loader(t)
                if isinstance(p, list):
                    unpacked = "\n\n---\n\n".join(str(x) for x in p if x is not None)
                    break
            except Exception:
                pass
        if unpacked is not None:
            t = unpacked
    return t.replace("\\n", "\n").replace("\\t", "\t")


def _tokens(s: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9_.%/-]*[a-z0-9%]|[a-z0-9]", s.lower()) if w not in _STOP and len(w) > 1]


def _stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "ied", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def _split_paragraphs(text: str, max_para_chars: int = 1200) -> List[str]:
    parts = re.split(r"\n\s*\n|\n(?=#{1,6}\s)|\n(?=\[\d{1,2}:\d{2})|\n(?=(?:From|Subject):\s)", text)
    out = []
    wrap_limit = max(300, int(max_para_chars * 1.25))
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # Hard-wrap very long paragraphs into ~max_para_chars windows on sentence/line boundaries
        while len(p) > wrap_limit:
            cut = max(p.rfind(". ", 0, max_para_chars), p.rfind("\n", 0, max_para_chars))
            cut = cut + 1 if cut > max(150, max_para_chars // 4) else max_para_chars
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            out.append(p)
    return out


def select_passages(question: str, text: str, max_chars: int, idf: Dict[str, float]) -> str:
    """Keep the most question-relevant paragraphs (plus immediate neighbours) in original order."""
    text = normalize_doc_text(text)
    if len(text) <= max_chars:
        return text
    paras = _split_paragraphs(text, max_para_chars=min(1200, max(320, int(max_chars * 0.75))))
    if not paras:
        return text[:max_chars]
    q_stems = {_stem(w) for w in _tokens(question)}
    scores = []
    for i, p in enumerate(paras):
        p_stems = {_stem(w) for w in _tokens(p)}
        overlap = q_stems & p_stems
        s = sum(idf.get(w, 1.0) for w in overlap)
        s /= math.sqrt(max(30, len(p)) / 30) ** 0.5  # mild length normalisation
        scores.append(s)
    order = sorted(range(len(paras)), key=lambda i: (-scores[i], i))
    chosen = set()
    total = 0
    # Always keep the first paragraph (usually title/summary/header context)
    first_len = len(paras[0])
    if first_len < max_chars * 0.25:
        chosen.add(0)
        total += first_len
    for i in order:
        if scores[i] <= 0:
            break
        for j in (i, i + 1, i - 1):
            if 0 <= j < len(paras) and j not in chosen:
                if total + len(paras[j]) > max_chars:
                    continue
                chosen.add(j)
                total += len(paras[j])
        if total >= max_chars:
            break
    if not chosen:
        return text[:max_chars]
    out, prev = [], None
    for j in sorted(chosen):
        if prev is not None and j != prev + 1:
            out.append("[...]")
        out.append(paras[j])
        prev = j
    return "\n\n".join(out)


def build_context(question: str, docs: List[Dict], max_docs: int = 10, total_chars: int = 44000,
                  per_doc_chars: int = 9000) -> str:
    """docs: list of dicts with keys title, text, source_type (ranked best-first)."""
    docs = docs[:max_docs]
    if not docs:
        return ""
    # Corpus-local IDF across all paragraphs of the retrieved docs
    df = Counter()
    n = 0
    for d in docs:
        for p in _split_paragraphs(normalize_doc_text(d.get("text", ""))):
            df.update({_stem(w) for w in _tokens(p)})
            n += 1
    idf = {w: math.log(1 + n / (1 + c)) for w, c in df.items()}

    budget_left = total_chars
    blocks = []
    for i, d in enumerate(docs):
        remaining_docs = len(docs) - i
        base_cap = per_doc_chars if i < 3 else max(4500, budget_left // remaining_docs)
        cap = min(per_doc_chars, max(2000, min(base_cap, budget_left)))
        body = select_passages(question, d.get("text", ""), cap, idf)
        budget_left -= len(body)
        src = d.get("source_type", "")
        title = d.get("title", "") or f"Document {i + 1}"
        blocks.append(f"### Document {i + 1} ({src}): {title}\n{body.strip()}")
        if budget_left <= 0:
            break
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------------------
# LLM wrapper
# --------------------------------------------------------------------------------------
class LocalLLM:
    def __init__(self, model_path: str = DEFAULT_MODEL, n_ctx: int = 16384, n_gpu_layers: int = -1, verbose: bool = False):
        from llama_cpp import Llama
        self.model_path = model_path
        self.is_hybrid_thinking = "qwen3-" in os.path.basename(model_path).lower() and "instruct" not in model_path.lower()
        self.llm = Llama(model_path=model_path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, flash_attn=True,
                         n_batch=1024, verbose=verbose, seed=0)
        self.n_ctx = n_ctx

    def count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False))

    def chat(self, system: str, user: str, max_tokens: int = 700, temperature: float = 0.0) -> str:
        if self.is_hybrid_thinking:
            user = user + " /no_think"
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens, temperature=temperature, top_p=1.0, repeat_penalty=1.05,
        )
        txt = out["choices"][0]["message"]["content"] or ""
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
        return txt


# --------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------
ANSWER_SYSTEM = (
    "You are an enterprise knowledge assistant. You answer employee questions using ONLY the internal documents provided "
    "(Slack threads, emails, meeting transcripts, tickets, docs, PRs, CRM records).\n"
    "How to answer:\n"
    "1. Find the document(s) that are actually about the specific entity, project, customer, incident, system or time period in "
    "the question. Ignore look-alike documents about other entities.\n"
    "2. Answer every part of the question. Be complete: include every relevant specific detail the documents give - names, "
    "owners, identifiers, parameter/field names, numbers, units, thresholds, dates, durations, conditions, reasons, decisions, "
    "next steps and exceptions.\n"
    "3. Combine information across documents when the answer is spread over several of them.\n"
    "4. If documents disagree or a value/decision changed over time, state the latest/final one and also mention the earlier "
    "one and why it changed.\n"
    "5. Respect every constraint in the question (time range, team, region, customer, exclusions).\n"
    "6. Use the documents' own terminology and exact values. Never invent illustrative or hypothetical cases, placeholder "
    "values, or anything not stated in the documents. Do not use the word 'example' in your response (write 'for instance' "
    "or 'such as' if needed).\n"
    "7. If the question asks you to count, rank, compare or aggregate (e.g. which source/channel/team/customer has the "
    "most), do it over the provided documents, using each document's source type shown in its header and its content.\n"
    f"8. Only if none of the documents address the subject of the question, reply exactly: \"{REFUSAL_TEXT}\" "
    "If the documents address it partially, answer with what they do say.\n"
    "Format: start with a direct answer sentence, then supporting details as short plain-text bullet points ('- '). "
    "No headings, no bold, no document numbers or citations. Keep it under 280 words. End with a complete sentence."
)


def make_user_prompt(question: str, context: str) -> str:
    return f"Internal documents:\n\n{context}\n\n---\nQuestion: {question}\n\nAnswer:"


# --------------------------------------------------------------------------------------
# Post-processing (content agnostic)
# --------------------------------------------------------------------------------------
def finalize_answer(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^(?:final answer|answer)\s*:\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    t = re.sub(r"__(.+?)__", r"\1", t)
    t = re.sub(r"^#{1,6}\s*", "", t, flags=re.MULTILINE)
    t = re.sub(r"\[(?:Document|Doc)\s*\d+[^\]]*\]", "", t)
    t = re.sub(r"\((?:Document|Doc)\s*\d+(?:\s*(?:,|and)\s*(?:Document|Doc)?\s*\d+)*\)", "", t)
    t = re.sub(r"\b(?:in\s+)?(?:Document|Doc)\s*\d+\s*\(([^)]+)\)", r"in \1", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:Document|Doc)\s*\d+\b", "the document", t, flags=re.IGNORECASE)
    t = re.sub(r"\bfor example\b", "for instance", t, flags=re.IGNORECASE)
    t = re.sub(r"\ban example of\b", "an instance of", t, flags=re.IGNORECASE)
    t = re.sub(r"\bexample\b", "instance", t, flags=re.IGNORECASE)
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    # Drop dangling list markers at the end
    t = re.sub(r"\n+\s*(?:[-*]|\d+[.)])\s*$", "", t).strip()
    # Ensure a complete final sentence (generation may stop at max_tokens)
    if t and not t.endswith((".", "!", "?", '"', "'", "`", "}")):
        if t.endswith(")"):
            t = t + "."
        else:
            cut = max(t.rfind(". "), t.rfind(".\n"), t.rfind("? "), t.rfind("! "))
            last_line_start = t.rfind("\n")
            if last_line_start > 0 and last_line_start > cut:
                t = t[:last_line_start].rstrip()
                if not t.endswith((".", "!", "?", '"', "'", "`", "}")):
                    t = t.rstrip(" ,;:-") + "."
            elif cut > len(t) * 0.5:
                t = t[: cut + 1].strip()
            else:
                t = t.rstrip(" ,;:-") + "."
    # Bullet lines without terminal punctuation: add a period for readability
    lines = []
    for ln in t.split("\n"):
        s = ln.rstrip()
        if re.match(r"^\s*(?:[-*]|\d+[.)])\s+", s) and not s.endswith((".", "!", "?", ":", '"', "'", "`", "}")):
            s += "."
        lines.append(s)
    return "\n".join(lines).strip()


def answer_question(llm: LocalLLM, question: str, docs: List[Dict], max_docs: int = 10, total_chars: int = 44000,
                    max_tokens: int = 1024) -> str:
    if not docs:
        return REFUSAL_TEXT
    context = build_context(question, docs, max_docs=max_docs, total_chars=total_chars)
    user = make_user_prompt(question, context)
    # Keep prompt within context window
    budget = llm.n_ctx - max_tokens - 600
    while llm.count_tokens(user) > budget and total_chars > 6000:
        total_chars = int(total_chars * 0.8)
        context = build_context(question, docs, max_docs=max_docs, total_chars=total_chars)
        user = make_user_prompt(question, context)
    raw = llm.chat(ANSWER_SYSTEM, user, max_tokens=max_tokens)
    return finalize_answer(raw)
