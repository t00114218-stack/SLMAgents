#!/usr/bin/env python3
"""
Enterprise Hybrid Retriever for EnterpriseRAG-Bench (500,000 Documents)
=======================================================================
Thin compatibility wrapper over `GenericRetriever` (generic_retriever.py).
Uses ONLY the question text: no hardcoded synonym maps, no question_type or source_types leakage.
"""

import os
from typing import List, Optional
from generic_retriever import GenericRetriever, Doc as EnterpriseDocument


class EnterpriseHybridRetriever:
    """Generic hybrid retriever combining SQLite FTS5 BM25, full-corpus dense vectors, LLM HyDE expansion, and cross-encoder reranking."""

    def __init__(self, db_path: Optional[str] = None, use_dense: bool = True, use_reranker: bool = True, llm=None):
        self.engine = GenericRetriever(db_path=db_path, llm=llm, use_reranker=use_reranker, use_dense=use_dense)

    def retrieve(self, query: str, top_k: int = 8, **kwargs) -> List[EnterpriseDocument]:
        docs, _, _ = self.engine.retrieve(query, top_k=top_k)
        return docs

    def agentic_retrieve(self, query: str, top_k: int = 8, **kwargs) -> List[EnterpriseDocument]:
        docs, _, _ = self.engine.retrieve(query, top_k=top_k)
        return docs
