"""
SLM Sentence Pointer (`HSPNet` / `HierarchicalSentencePointer`):
Single-Model Pure-CPU Replacement for Traditional RAG, Vector Embeddings & Cross-Encoder Rerankers.
"""

from .crawler import CrawledDocumentChunk, PoliteDomainCrawler
from .dataset_builder import (
    PointerExample,
    VERDICT_LABELS,
    generate_hsp_dataset,
    permute_example_documents,
)
from .debrander import DebrandResult, DomainDebrander
from .domain_features import (
    compute_sentence_numeric_match_id,
    extract_typed_values,
    parse_localized_number,
    prefilter_massive_corpus_sentences,
)
from .engine import SLMSentencePointer
from .evaluator import evaluate_pointer_predictions
from .segmenter import DiscourseSentenceSegmenter, SegmentedSentence, linearize_table_rows
from .span_extractor import (
    SentenceSpanPortion,
    char_span_to_word_offsets,
    extract_answer_span_offsets,
    tokenize_whitespace_words_with_spans,
    weave_grammatical_answer,
)
from .vector_pipeline import SLMVectorSentenceRAG

__all__ = [
    "SLMSentencePointer",
    "SLMVectorSentenceRAG",
    "DiscourseSentenceSegmenter",
    "SegmentedSentence",
    "linearize_table_rows",
    "SentenceSpanPortion",
    "char_span_to_word_offsets",
    "tokenize_whitespace_words_with_spans",
    "extract_answer_span_offsets",
    "weave_grammatical_answer",
    "DomainDebrander",
    "DebrandResult",
    "PoliteDomainCrawler",
    "CrawledDocumentChunk",
    "PointerExample",
    "VERDICT_LABELS",
    "generate_hsp_dataset",
    "permute_example_documents",
    "evaluate_pointer_predictions",
    "parse_localized_number",
    "extract_typed_values",
    "compute_sentence_numeric_match_id",
    "prefilter_massive_corpus_sentences",
]
