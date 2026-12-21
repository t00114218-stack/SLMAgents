#!/usr/bin/env python3
"""
Enterprise RAG - Stage 1: Generic Document Recall Evaluator & Context Cacher
============================================================================
Delegates to `run_generic_retrieval.py` (strictly generic: only `question` text is used).
"""

import sys
from run_generic_retrieval import main

if __name__ == "__main__":
    sys.exit(main())
