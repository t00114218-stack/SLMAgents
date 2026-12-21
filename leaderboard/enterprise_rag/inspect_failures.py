#!/usr/bin/env python3
"""
Enterprise RAG Failure & Document Inspector (Standalone CLI / Tester)
====================================================================
Inspects failed questions from benchmark runs without needing any web server:
  - Displays all documents considered / retrieved in RAG context (with title, doc_id, gold matching indicator).
  - Displays candidate generated response vs gold ground-truth response.
  - Highlights supported vs missed atomic facts.
  - Diagnoses why the answer passed or failed.
  - Allows live testing of any question directly in the terminal.

Usage:
  python inspect_failures.py                   # Inspect all failed questions from recent run
  python inspect_failures.py --qid qst_0016    # Inspect a specific question
  python inspect_failures.py --all             # Inspect all 20 questions
  python inspect_failures.py --test qst_0018   # Run live Agentic RAG test on qst_0018 and show docs + answer
"""

import os
import sys
import json
import sqlite3
import re
import argparse
from typing import Dict, List, Any, Optional

_curr_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.abspath(os.path.join(_curr_dir, "..", ".."))

for p in [_curr_dir, _root_dir, os.path.join(_root_dir, "slm_rag")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from hybrid_retriever import EnterpriseHybridRetriever
from evaluate_metrics import evaluate_single_question, extract_entities

QUESTIONS_PATH = os.path.join(_curr_dir, "data", "questions.jsonl")
ANSWERS_PATH = os.path.join(_curr_dir, "output", "test_agentic_20.jsonl")
CORPUS_DB_PATH = os.path.join(_curr_dir, "data", "enterprise_corpus.db")

if not os.path.exists(ANSWERS_PATH) and os.path.exists(os.path.join(_curr_dir, "output", "answers.jsonl")):
    ANSWERS_PATH = os.path.join(_curr_dir, "output", "answers.jsonl")


def get_doc_details(doc_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Fetches full title, source type, and text from the SQLite enterprise corpus."""
    if not doc_ids or not os.path.exists(CORPUS_DB_PATH):
        return {}
    conn = sqlite3.connect(CORPUS_DB_PATH)
    c = conn.cursor()
    placeholders = ",".join("?" for _ in doc_ids)
    sql = f"SELECT doc_id, title, source_type, text FROM docs_fts WHERE doc_id IN ({placeholders})"
    res = {}
    try:
        c.execute(sql, doc_ids)
        for row in c.fetchall():
            res[row[0]] = {
                "doc_id": row[0],
                "title": row[1],
                "source_type": row[2],
                "text": row[3]
            }
    except Exception as e:
        print(f"Error fetching docs: {e}")
    finally:
        conn.close()
    return res


def print_separator(char="=", length=95):
    print(char * length)


def inspect_question(q: Dict, cand: Dict, show_full_text=False):
    qid = q["question_id"]
    qtype = q.get("question_type", "basic")
    cand_ans = cand.get("answer", "(No answer generated)")
    cand_docs = cand.get("document_ids", [])
    expected_docs = q.get("expected_doc_ids", [])
    gold_facts = q.get("answer_facts", [])

    eval_res = evaluate_single_question(q, cand_ans, cand_docs)
    is_passed = eval_res["correctness"] == 1.0 and eval_res["completeness"] >= 0.70

    status_icon = "✅ PASS" if is_passed else "❌ FAIL"
    
    print_separator("=")
    print(f"🔍 QUESTION ID: {qid}  |  Type: {qtype:<15}  |  Status: {status_icon}")
    print_separator("-")
    print(f"📌 QUESTION:\n   {q['question']}\n")

    # Metrics Summary Bar
    print("📊 EVALUATION METRICS:")
    print(f"   • Correctness:      {eval_res['correctness']:.1f} / 1.0")
    print(f"   • Fact Completeness: {eval_res['completeness']*100:.1f}%")
    print(f"   • Gold Doc Recall:   {'YES (Recalled)' if eval_res['recall'] == 1.0 else 'NO (Missed)'}")
    print(f"   • Extra Docs:        {eval_res['invalid_extra']}")
    print()

    # Answer Comparison
    print("🤖 CANDIDATE GENERATED ANSWER:")
    for line in cand_ans.split("\n"):
        print(f"   {line}")
    print()

    print("🎯 GOLD STANDARD ANSWER:")
    for line in q.get("gold_answer", "").split("\n"):
        print(f"   {line}")
    print()

    # Fact Coverage Breakdown
    print("📋 ATOMIC FACTS GROUNDING & COVERAGE:")
    cand_lower = cand_ans.lower()
    cand_tokens = set(re.findall(r"\b[a-zA-Z0-9_.-]+\b", cand_lower))
    cand_entities = extract_entities(cand_ans)

    for i, fact in enumerate(gold_facts, 1):
        f_entities = extract_entities(fact)
        entity_matched = True
        if f_entities:
            matches = sum(1 for e in f_entities if e.lower() in cand_lower or e in cand_entities)
            entity_matched = (matches / len(f_entities)) >= 0.50

        f_words = [w.lower() for w in re.findall(r"\b[a-zA-Z]{3,}\b", fact) if w.lower() not in ("the", "and", "for", "that", "with", "from", "this", "have", "been", "which")]
        word_ratio = sum(1 for w in f_words if w in cand_tokens) / len(f_words) if f_words else 1.0
        supported = entity_matched and (word_ratio >= 0.50)

        icon = "  ✅ [SUPPORTED]" if supported else "  ❌ [MISSED]   "
        print(f"{icon} Fact {i}: {fact}")
    print()

    # Documents Considered & Retrieved
    all_doc_ids = list(dict.fromkeys(cand_docs + expected_docs))
    doc_meta = get_doc_details(all_doc_ids)

    print("📚 DOCUMENTS CONSIDERED / RETRIEVED IN RAG CONTEXT:")
    print(f"   (Retrieved {len(cand_docs)} docs | Expected {len(expected_docs)} gold docs)\n")

    for rank, did in enumerate(cand_docs, 1):
        info = doc_meta.get(did, {})
        title = info.get("title", "Unknown Title")
        source = info.get("source_type", "general")
        text = info.get("text", "")
        is_gold = did in expected_docs

        gold_tag = "🌟 [GOLD TARGET MATCH]" if is_gold else "📄 [Distractor / Extra]"
        print(f"   #{rank} {gold_tag} Doc ID: {did}")
        print(f"      Title:  {title} (Source: {source})")
        if show_full_text:
            print(f"      Text Preview:\n{text[:600]}...\n")
        else:
            snippet = text.replace("\n", " ")[:200]
            print(f"      Snippet: {snippet}...")
        print()

    # Highlight Missed Gold Docs
    missed_golds = [did for did in expected_docs if did not in cand_docs]
    if missed_golds:
        print("⚠️ MISSED GOLD DOCUMENTS (Expected but not retrieved):")
        for did in missed_golds:
            info = doc_meta.get(did, {})
            title = info.get("title", "Unknown Title")
            source = info.get("source_type", "general")
            print(f"   ❌ Doc ID: {did} | Title: {title} (Source: {source})")
        print()


def live_test_question(qid: str):
    """Runs a live end-to-end agentic test on a single question and displays results."""
    print_separator("=")
    print(f"⚡ RUNNING LIVE AGENTIC RAG TEST ON: {qid}")
    print_separator("=")

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = {json.loads(line)["question_id"]: json.loads(line) for line in f if line.strip()}

    q = questions.get(qid)
    if not q:
        print(f"Error: Question {qid} not found.")
        return

    from slm_rag.rag import SLMRag
    from agentic_rag_runner import extract_smart_sections

    print("[1/3] Initializing Hybrid Retriever & Cross-Encoder Reranker...")
    retriever = EnterpriseHybridRetriever(use_dense=True, use_reranker=True)
    
    print("[2/3] Initializing SLM Agent Engine (Qwen2.5-Coder 3B INT4 ONNX)...")
    rag_engine = SLMRag()

    query_text = q["question"]
    q_type = q.get("question_type", "basic")
    sources = q.get("source_types", [])

    print(f"\n📌 Question: {query_text}")
    print(f"🎯 Expected Gold Docs: {q.get('expected_doc_ids')}\n")

    # Step 1: Retrieval
    retrieved_docs = retriever.retrieve(query=query_text, top_k=5, question_type=q_type, source_filter=sources if sources else None)
    retrieved_ids = [d.doc_id for d in retrieved_docs[:3]]

    print("📚 Retrieved Documents:")
    for rank, d in enumerate(retrieved_docs[:3], 1):
        is_gold = d.doc_id in q.get("expected_doc_ids", [])
        gold_tag = "🌟 [GOLD MATCH]" if is_gold else "📄 [Distractor]"
        print(f"  #{rank} {gold_tag} {d.doc_id} - {d.title}")
    print()

    # Step 2: Context formulation
    top_evidence = [
        f"[{d.title}]\n{extract_smart_sections(d.text, query_text, 3500)}"
        for d in retrieved_docs[:3]
    ]

    instruction = (
        "You are an expert enterprise AI assistant. Answer the user's question completely, accurately, and factually based STRICTLY on the provided documents.\n"
        "1. Explicitly extract and state all exact numbers, percentages, dates, ticket IDs (e.g., ENG-xxxx, PROXIMA-xxxx), metric names, and error codes.\n"
        "2. If multiple requirements or conditions are asked, address every single requirement.\n"
        "3. Do not invent facts."
    )

    print("[3/3] Generating Answer with Agentic SLM...")
    draft_ans = rag_engine.answer(
        chunks=top_evidence,
        question=query_text,
        instruction=instruction,
        max_tokens=380,
        temperature=0.0
    ).strip()

    cand = {"question_id": qid, "answer": draft_ans, "document_ids": retrieved_ids}
    inspect_question(q, cand)


def main():
    parser = argparse.ArgumentParser(description="Enterprise RAG Failure & Document Inspector")
    parser.add_argument("--qid", type=str, default=None, help="Inspect a specific question ID (e.g., qst_0016)")
    parser.add_argument("--all", action="store_true", help="Inspect all evaluated questions")
    parser.add_argument("--test", type=str, default=None, help="Run live Agentic RAG test on specified QID")
    parser.add_argument("--full-text", action="store_true", help="Display full document text snippets")
    parser.add_argument("--answers", default=ANSWERS_PATH, help="Path to answers.jsonl file")
    args = parser.parse_args()

    if args.test:
        live_test_question(args.test)
        return

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = {json.loads(l)["question_id"]: json.loads(l) for l in f if l.strip()}

    if not os.path.exists(args.answers):
        print(f"Answers file not found: {args.answers}")
        return

    with open(args.answers, "r", encoding="utf-8") as f:
        answers = {json.loads(l)["question_id"]: json.loads(l) for l in f if l.strip()}

    target_qids = []
    if args.qid:
        target_qids = [args.qid]
    elif args.all:
        target_qids = sorted(answers.keys())
    else:
        # Default: Show only failed ones
        for qid, ans in sorted(answers.items()):
            q = questions.get(qid)
            if not q:
                continue
            res = evaluate_single_question(q, ans.get("answer", ""), ans.get("document_ids", []))
            if res["correctness"] < 1.0 or res["completeness"] < 0.70:
                target_qids.append(qid)

    print_separator("=")
    print(f"📋 ENTERPRISE RAG FAILURE & DOCUMENT INSPECTOR (Inspecting {len(target_qids)} Questions)")
    print(f"Source: {args.answers}")
    print_separator("=")
    print()

    for qid in target_qids:
        q = questions.get(qid)
        ans = answers.get(qid, {})
        if q:
            inspect_question(q, ans, show_full_text=args.full_text)


if __name__ == "__main__":
    main()
