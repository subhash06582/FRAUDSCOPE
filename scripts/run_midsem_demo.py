"""Phase 4 Entrypoint: End-to-End Mid-Semester Pipeline Demonstration & Latency Profile."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd

from fraudscope.config import METRICS_DIR, SYNTHETIC_DATA_DIR, ensure_directories
from fraudscope.data.synthetic_generator import row_to_alert_payload_dict
from fraudscope.models.predictor import TypologyClassifierAgent
from fraudscope.persistence.audit_ledger import AuditLedger
from fraudscope.profiling.behaviour_profiler import BehaviourProfiler
from fraudscope.retrieval.dense_retriever import DensePrecedentRetriever, format_alert_query_text
from fraudscope.schemas.transaction import validate_alert_payload
from fraudscope.xai.treeshap_explainer import TreeShapExplainerAgent


def main() -> None:
    ensure_directories()
    ledger = AuditLedger()

    test_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_test.parquet")
    profiler = BehaviourProfiler()
    classifier = TypologyClassifierAgent(model_name="typology_lightgbm")
    shap_agent = TreeShapExplainerAgent(model_name="typology_lightgbm")
    retriever = DensePrecedentRetriever()

    # Demonstrate one test case per typology + 1 LEGIT case
    demo_cases = []
    for typ in ("ATO", "APP", "MONEY_MULE", "CNP", "LEGIT"):
        row = test_df[test_df["ground_truth_typology"] == typ].iloc[0]
        raw_payload = row_to_alert_payload_dict(row)

        # Gate G1: Pydantic v2 Validation
        t_g1 = time.perf_counter()
        g1 = validate_alert_payload(raw_payload)
        g1_ms = (time.perf_counter() - t_g1) * 1000.0
        assert g1.passed and g1.payload is not None

        # Agent 1: Behaviour Profiler (24-d vector)
        dev_vec = profiler.profile(g1.payload)

        # Agent 2: Cost-Sensitive LightGBM + Gate G2
        pred = classifier.predict(dev_vec)

        # Agent 5 (XAI): Exact TreeSHAP
        x_vec = dev_vec.to_numpy()
        exp = shap_agent.explain_vector(g1.payload.case_id, x_vec)

        # Agent 3: ChromaDB + MiniLM Dense Precedent Retrieval + Gate G3
        q_text = format_alert_query_text(row.to_dict(), predicted_typology=pred.predicted_typology.value)
        ret = retriever.retrieve(
            g1.payload.case_id,
            q_text,
            top_k=5,
            typology_filter=pred.predicted_typology.value,
        )

        total_ms = g1_ms + dev_vec.latency_ms + pred.latency_ms + exp.latency_ms + ret.latency_ms
        case_summary = {
            "case_id": g1.payload.case_id,
            "ground_truth": typ,
            "amount_usd": g1.payload.amount_usd,
            "channel": g1.payload.channel.value,
            "gate_g1_passed": g1.passed,
            "predicted_typology": pred.predicted_typology.value,
            "calibrated_p_fraud": round(pred.calibrated_p_fraud, 4),
            "top_class_confidence": round(pred.top_class_confidence, 4),
            "gate_g2_triggered": pred.gate_g2_triggered,
            "top_3_shap_drivers": [
                {
                    "feature": c.feature_name,
                    "value": round(c.feature_value, 3),
                    "shap": round(c.shap_value, 4),
                }
                for c in exp.top_drivers[:3]
            ],
            "shap_additivity_error": exp.additivity_error,
            "top_precedent_id": ret.precedents[0].case_id if ret.precedents else None,
            "top_precedent_typology": ret.precedents[0].typology if ret.precedents else None,
            "max_precedent_similarity": ret.max_sim_score,
            "gate_g3_triggered": ret.gate_g3_triggered,
            "stage_latencies_ms": {
                "gate_g1": round(g1_ms, 3),
                "agent1_profiler": round(dev_vec.latency_ms, 3),
                "agent2_lightgbm": round(pred.latency_ms, 3),
                "treeshap_xai": round(exp.latency_ms, 3),
                "agent3_retrieval": round(ret.latency_ms, 3),
                "total_midsem_pipeline": round(total_ms, 3),
            },
        }
        demo_cases.append(case_summary)

    # Run 50-case end-to-end latency profiling
    sample_rows = test_df.sample(n=50, random_state=42)
    lats = {"agent1": [], "agent2": [], "treeshap": [], "agent3": [], "total": []}
    for _, r in sample_rows.iterrows():
        g1 = validate_alert_payload(row_to_alert_payload_dict(r))
        assert g1.payload is not None
        dv = profiler.profile(g1.payload)
        pr = classifier.predict(dv)
        ex = shap_agent.explain_vector(g1.payload.case_id, dv.to_numpy())
        qt = format_alert_query_text(r.to_dict(), predicted_typology=pr.predicted_typology.value)
        rt = retriever.retrieve(g1.payload.case_id, qt, top_k=5, typology_filter=pr.predicted_typology.value)
        lats["agent1"].append(dv.latency_ms)
        lats["agent2"].append(pr.latency_ms)
        lats["treeshap"].append(ex.latency_ms)
        lats["agent3"].append(rt.latency_ms)
        lats["total"].append(dv.latency_ms + pr.latency_ms + ex.latency_ms + rt.latency_ms)

    latency_summary = {
        stage: {
            "p50_ms": round(float(np.percentile(vals, 50)), 3),
            "p95_ms": round(float(np.percentile(vals, 95)), 3),
        }
        for stage, vals in lats.items()
    }

    output = {
        "midsem_demo_cases": demo_cases,
        "end_to_end_latency_profile_50_cases": latency_summary,
    }
    (METRICS_DIR / "midsem_demo_summary.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    ledger.append(
        stage="PHASE4_MIDSEM_DEMO",
        actor="MidSemDemo",
        action="EXECUTE_END_TO_END_DEMO",
        payload_summary=latency_summary,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
