"""Integration tests for Phase 3 cost-sensitive ML models and TreeSHAP module."""

from __future__ import annotations

import json

import pandas as pd

from fraudscope.config import METRICS_DIR, SHAP_DIR, SYNTHETIC_DATA_DIR
from fraudscope.data.synthetic_generator import row_to_alert_payload_dict
from fraudscope.models.predictor import TypologyClassifierAgent
from fraudscope.profiling.behaviour_profiler import BehaviourProfiler
from fraudscope.schemas.transaction import validate_alert_payload
from fraudscope.xai.treeshap_explainer import TreeShapExplainerAgent


def test_paysim_lightgbm_outperforms_baselines_and_calibrated() -> None:
    path = METRICS_DIR / "paysim_model_comparison.json"
    assert path.exists(), "Run scripts/run_training_pipeline.py first"
    data = json.loads(path.read_text(encoding="utf-8"))

    lgb_cal = data["paysim_lightgbm"]["calibrated_test_metrics"]
    lr_cal = data["paysim_logistic_regression"]["calibrated_test_metrics"]

    assert lgb_cal["pr_auc"] > lr_cal["pr_auc"]
    assert lgb_cal["pr_auc"] > 0.85
    assert lgb_cal["latency_p95_ms"] < 50.0


def test_synthetic_typology_agent2_and_treeshap_additivity() -> None:
    test_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_test.parquet")
    row = test_df[test_df["is_fraud"] == 1].iloc[0]

    g1 = validate_alert_payload(row_to_alert_payload_dict(row))
    assert g1.payload is not None
    dev_vec = BehaviourProfiler().profile(g1.payload)

    agent2 = TypologyClassifierAgent(model_name="typology_lightgbm")
    pred = agent2.predict(dev_vec)
    assert 0.0 <= pred.calibrated_p_fraud <= 1.0
    assert abs(sum(pred.typology_probs.values()) - 1.0) < 1e-4

    shap_agent = TreeShapExplainerAgent(model_name="typology_lightgbm")
    exp = shap_agent.explain_vector(g1.payload.case_id, dev_vec.to_numpy())
    assert len(exp.contributions) == 24
    assert exp.additivity_error < 1e-3
    assert exp.latency_ms < 150.0
    assert (SHAP_DIR / "sample_waterfall.html").exists()
