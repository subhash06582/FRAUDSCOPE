"""RQ2 Retrieval Evaluation: Precision@5, Recall@5, MRR, and Latency (MiniLM vs BM25)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from fraudscope.config import (
    METRICS_DIR,
    RANDOM_SEED,
    RETRIEVAL_TOP_K,
    SYNTHETIC_DATA_DIR,
    TARGET_MRR,
    TARGET_PRECISION_AT_5,
)
from fraudscope.models.predictor import TypologyClassifierAgent
from fraudscope.persistence.audit_ledger import AuditLedger
from fraudscope.profiling.behaviour_profiler import BehaviourProfiler
from fraudscope.data.synthetic_generator import row_to_alert_payload_dict
from fraudscope.retrieval.bm25_baseline import BM25PrecedentRetriever
from fraudscope.retrieval.dense_retriever import DensePrecedentRetriever, format_alert_query_text
from fraudscope.schemas.transaction import validate_alert_payload


def _evaluate_rankings(
    retrieved_typologies: list[list[str]],
    retrieved_subpatterns: list[list[str]],
    true_typologies: list[str],
    true_subpatterns: list[str],
    archive_typology_counts: dict[str, int],
    latencies_ms: list[float],
) -> dict[str, Any]:
    """Compute Precision@5, Recall@5, and MRR under both Typology and Exact Sub-Pattern relevance."""
    p5_typ: list[float] = []
    r5_typ: list[float] = []
    mrr_typ: list[float] = []

    p5_strict: list[float] = []
    mrr_strict: list[float] = []

    for q_idx in range(len(true_typologies)):
        t_true = true_typologies[q_idx]
        sp_true = true_subpatterns[q_idx]
        ret_t = retrieved_typologies[q_idx]
        ret_sp = retrieved_subpatterns[q_idx]

        rel_typ = [1 if t == t_true else 0 for t in ret_t]
        p5_typ.append(sum(rel_typ) / max(len(ret_t), 1))
        total_rel_in_archive = max(archive_typology_counts.get(t_true, 1), 1)
        r5_typ.append(sum(rel_typ) / min(5, total_rel_in_archive))
        rr_t = 0.0
        for rank, is_rel in enumerate(rel_typ, start=1):
            if is_rel:
                rr_t = 1.0 / rank
                break
        mrr_typ.append(rr_t)

        rel_strict = [
            1 if (t == t_true and sp == sp_true) else 0
            for t, sp in zip(ret_t, ret_sp)
        ]
        p5_strict.append(sum(rel_strict) / max(len(ret_t), 1))
        rr_s = 0.0
        for rank, is_rel in enumerate(rel_strict, start=1):
            if is_rel:
                rr_s = 1.0 / rank
                break
        mrr_strict.append(rr_s)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "precision_at_5": round(float(np.mean(p5_typ)), 4),
        "recall_at_5_capped": round(float(np.mean(r5_typ)), 4),
        "mrr": round(float(np.mean(mrr_typ)), 4),
        "strict_subpattern_precision_at_5": round(float(np.mean(p5_strict)), 4),
        "strict_subpattern_mrr": round(float(np.mean(mrr_strict)), 4),
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "meets_precision_target_gt_0_80": bool(float(np.mean(p5_typ)) > TARGET_PRECISION_AT_5),
        "meets_mrr_target_gt_0_75": bool(float(np.mean(mrr_typ)) > TARGET_MRR),
    }


def evaluate_retrieval_benchmarks(
    n_queries: int = 200,
    ledger: AuditLedger | None = None,
) -> dict[str, Any]:
    """Index archive in ChromaDB, evaluate BM25 vs Unfiltered MiniLM vs Filtered MiniLM."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    archive_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "precedent_archive.parquet")
    test_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_test.parquet")

    # Stratified sample of 200 test queries across all 5 classes (40 per class)
    per_cls = max(1, n_queries // 5)
    query_parts = []
    for cls in ("LEGIT", "ATO", "APP", "MONEY_MULE", "CNP"):
        sub = test_df[test_df["ground_truth_typology"] == cls]
        query_parts.append(sub.sample(n=min(per_cls, len(sub)), random_state=RANDOM_SEED))
    queries_df = pd.concat(query_parts, ignore_index=True)

    # Build lookup from case_id -> sub_pattern in archive
    archive_subpattern_map = dict(
        zip(archive_df["case_id"].astype(str), archive_df["sub_pattern"].astype(str))
    )
    archive_typology_counts = archive_df["typology"].value_counts().to_dict()

    # Initialize Dense ChromaDB + MiniLM & BM25
    dense = DensePrecedentRetriever()
    index_stats = dense.build_index(archive_df, reset=True)
    bm25 = BM25PrecedentRetriever(archive_df)

    # Use Agent 1 + Agent 2 predictions for leakage-free metadata filtering (Ablation B3)
    profiler = BehaviourProfiler()
    classifier = TypologyClassifierAgent()

    true_typologies: list[str] = []
    true_subpatterns: list[str] = []
    query_texts_unfiltered: list[str] = []
    predicted_typologies: list[str] = []

    for _, row in queries_df.iterrows():
        row_dict = row.to_dict()
        true_typologies.append(str(row_dict["ground_truth_typology"]))
        true_subpatterns.append(str(row_dict["sub_pattern"]))

        g1 = validate_alert_payload(row_to_alert_payload_dict(row_dict))
        assert g1.payload is not None
        dev_vec = profiler.profile(g1.payload)
        pred = classifier.predict(dev_vec)
        pred_typ = pred.predicted_typology.value
        predicted_typologies.append(pred_typ)
        query_texts_unfiltered.append(format_alert_query_text(row_dict, predicted_typology=None))

    configs: dict[str, dict[str, Any]] = {}

    # B1: BM25 Lexical Baseline (same unfiltered alert context query as B2)
    b1_typs, b1_sps, b1_lats = [], [], []
    for idx, q_text in enumerate(query_texts_unfiltered):
        res = bm25.retrieve(queries_df.iloc[idx]["case_id"], q_text, top_k=RETRIEVAL_TOP_K)
        b1_typs.append([m.typology for m in res.precedents])
        b1_sps.append([archive_subpattern_map.get(m.case_id, "") for m in res.precedents])
        b1_lats.append(res.latency_ms)
    configs["B1_BM25_Lexical"] = _evaluate_rankings(
        b1_typs, b1_sps, true_typologies, true_subpatterns, archive_typology_counts, b1_lats
    )

    # B2: Unfiltered MiniLM-L6-v2 Dense Cosine Search
    b2_typs, b2_sps, b2_lats = [], [], []
    for idx, q_text in enumerate(query_texts_unfiltered):
        res = dense.retrieve(
            queries_df.iloc[idx]["case_id"],
            q_text,
            top_k=RETRIEVAL_TOP_K,
            typology_filter=None,
        )
        b2_typs.append([m.typology for m in res.precedents])
        b2_sps.append([archive_subpattern_map.get(m.case_id, "") for m in res.precedents])
        b2_lats.append(res.latency_ms)
    configs["B2_MiniLM_Unfiltered"] = _evaluate_rankings(
        b2_typs, b2_sps, true_typologies, true_subpatterns, archive_typology_counts, b2_lats
    )

    # B3: Full Agent 3 — MiniLM-L6-v2 + Predicted Typology Metadata Filter
    b3_typs, b3_sps, b3_lats, b3_g3_flags = [], [], [], []
    for idx, row in queries_df.iterrows():
        q_text_filtered = format_alert_query_text(row.to_dict(), predicted_typology=predicted_typologies[idx])
        res = dense.retrieve(
            row["case_id"],
            q_text_filtered,
            top_k=RETRIEVAL_TOP_K,
            typology_filter=predicted_typologies[idx],
        )
        b3_typs.append([m.typology for m in res.precedents])
        b3_sps.append([archive_subpattern_map.get(m.case_id, "") for m in res.precedents])
        b3_lats.append(res.latency_ms)
        b3_g3_flags.append(res.gate_g3_triggered)
    configs["B3_MiniLM_MetadataFiltered"] = _evaluate_rankings(
        b3_typs, b3_sps, true_typologies, true_subpatterns, archive_typology_counts, b3_lats
    )
    configs["B3_MiniLM_MetadataFiltered"]["gate_g3_trigger_rate"] = round(
        float(np.mean(b3_g3_flags)), 4
    )

    report = {
        "n_queries": len(queries_df),
        "index_stats": index_stats,
        "benchmarks": configs,
    }
    (METRICS_DIR / "retrieval_benchmark.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    if ledger is not None:
        ledger.append(
            stage="PHASE3_RETRIEVAL",
            actor="RetrievalBenchmark",
            action="BUILD_CHROMA_AND_EVAL_RQ2",
            payload_summary={
                "indexed_cases": index_stats["indexed_cases"],
                "B1_BM25_P5": configs["B1_BM25_Lexical"]["precision_at_5"],
                "B3_MiniLM_P5": configs["B3_MiniLM_MetadataFiltered"]["precision_at_5"],
                "B3_MiniLM_MRR": configs["B3_MiniLM_MetadataFiltered"]["mrr"],
            },
        )
    return report
