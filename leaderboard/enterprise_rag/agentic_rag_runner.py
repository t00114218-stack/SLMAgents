#!/usr/bin/env python3
"""
Generic Enterprise RAG Runner (compatibility entrypoint).
Delegates to `run_benchmark.py` / `generic_rag.py` with zero hardcoded rules or metadata leakage.
"""

import sys
from generic_rag import select_passages, normalize_doc_text, _split_paragraphs, _tokens, _stem
from generic_retriever import Doc as EnterpriseDocument
from run_benchmark import main

if __name__ == "__main__":
    sys.exit(main())
