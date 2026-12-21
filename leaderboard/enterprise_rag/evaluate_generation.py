#!/usr/bin/env python3
"""
Enterprise RAG - Stage 2: Generic Grounded Generation & Completeness Evaluator
==============================================================================
Delegates to `run_generic_generation.py` (strictly generic: only `question` and `retrieved_docs` are used).
"""

import sys
from run_generic_generation import main

if __name__ == "__main__":
    sys.exit(main())
