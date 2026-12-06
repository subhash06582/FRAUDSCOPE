"""Phase 3: Dense Semantic Precedent Retrieval (ChromaDB + MiniLM) and BM25 Baseline."""

from fraudscope.retrieval.bm25_baseline import BM25PrecedentRetriever
from fraudscope.retrieval.dense_retriever import (
    DensePrecedentRetriever,
    format_alert_query_text,
)
from fraudscope.retrieval.eval_retrieval import evaluate_retrieval_benchmarks

__all__ = [
    "BM25PrecedentRetriever",
    "DensePrecedentRetriever",
    "evaluate_retrieval_benchmarks",
    "format_alert_query_text",
]
