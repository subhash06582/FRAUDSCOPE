"""Integration tests for Phase 3 ChromaDB + all-MiniLM-L6-v2 vs BM25 retrieval."""

from __future__ import annotations

import json

from fraudscope.config import METRICS_DIR, TARGET_MRR, TARGET_PRECISION_AT_5
from fraudscope.retrieval.dense_retriever import DensePrecedentRetriever


def test_retrieval_benchmarks_meet_diss_targets() -> None:
    path = METRICS_DIR / "retrieval_benchmark.json"
    assert path.exists(), "Run scripts/run_retrieval_pipeline.py first"
    data = json.loads(path.read_text(encoding="utf-8"))

    b1 = data["benchmarks"]["B1_BM25_Lexical"]
    b3 = data["benchmarks"]["B3_MiniLM_MetadataFiltered"]

    assert b3["precision_at_5"] > TARGET_PRECISION_AT_5
    assert b3["mrr"] > TARGET_MRR
    assert b3["precision_at_5"] > b1["precision_at_5"]
    assert b3["mrr"] > b1["mrr"]
    assert b3["latency_p95_ms"] < 180.0


def test_chromadb_live_query_returns_top5() -> None:
    retriever = DensePrecedentRetriever()
    assert retriever.collection.count() == 3_600
    res = retriever.retrieve(
        "TEST-QUERY-001",
        "Suspicious WIRE_TRANSFER alert for $24,500.00. Telemetry indicators: recent payee modification with suspected social engineering phone contact.",
        top_k=5,
        typology_filter="APP",
    )
    assert len(res.precedents) == 5
    assert all(m.typology == "APP" for m in res.precedents)
    assert 0.0 <= res.max_sim_score <= 1.0


def test_gate_g3_triggers_on_low_similarity_ood_query() -> None:
    retriever = DensePrecedentRetriever()
    res = retriever.retrieve(
        "TEST-OOD-G3",
        "Cryptographic hardware security module firmware checksum mismatch during offline maintenance reboot.",
        top_k=5,
        typology_filter=None,
    )
    assert res.max_sim_score < 0.50
    assert res.gate_g3_triggered is True
    assert res.disclaimer_flag == "Low-Precedent Support"
