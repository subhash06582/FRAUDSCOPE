"""Phase 3 Entrypoint: Train & Calibrate ML Classifiers + Benchmark TreeSHAP."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd

from fraudscope.config import METRICS_DIR, SHAP_DIR, SYNTHETIC_DATA_DIR, ensure_directories
from fraudscope.models.trainer import train_paysim_models, train_synthetic_typology_models
from fraudscope.persistence.audit_ledger import AuditLedger
from fraudscope.persistence.registry import ModelRegistry
from fraudscope.schemas.features import BEHAVIORAL_FEATURE_NAMES
from fraudscope.xai.treeshap_explainer import (
    TreeShapExplainerAgent,
    benchmark_treeshap_latency,
    create_waterfall_figure,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FRAUDSCOPE Phase 3 Training & TreeSHAP")
    parser.add_argument("--skip-paysim", action="store_true", help="Skip PaySim training if already saved")
    args = parser.parse_args()

    ensure_directories()
    ledger = AuditLedger()
    registry = ModelRegistry()

    if not args.skip_paysim:
        print("[Phase 3.1] Training & calibrating PaySim 6.36M classifiers (LightGBM, RF, LR)...")
        t0 = time.perf_counter()
        paysim_res = train_paysim_models(registry=registry, ledger=ledger)
        print(f"  -> PaySim training complete in {time.perf_counter() - t0:.2f}s")
        print(json.dumps(paysim_res, indent=2))

    print("\n[Phase 3.2] Training & calibrating 15k Multi-Typology classifiers...")
    t1 = time.perf_counter()
    synth_res = train_synthetic_typology_models(registry=registry, ledger=ledger)
    print(f"  -> Multi-Typology training complete in {time.perf_counter() - t1:.2f}s")
    print(json.dumps(synth_res, indent=2))

    print("\n[Phase 3.3] Benchmarking TreeSHAP local attribution module...")
    test_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_test.parquet")
    X_test = test_df[list(BEHAVIORAL_FEATURE_NAMES)].to_numpy(dtype=np.float32)

    shap_agent = TreeShapExplainerAgent(model_name="typology_lightgbm")
    shap_bench = benchmark_treeshap_latency(shap_agent, X_test, n_runs=100)
    print("  -> TreeSHAP Typology Benchmark:", json.dumps(shap_bench, indent=2))
    (METRICS_DIR / "treeshap_benchmark.json").write_text(
        json.dumps(shap_bench, indent=2), encoding="utf-8"
    )

    # Save sample waterfall HTML artifact for one confirmed fraud case
    fraud_sample = test_df[test_df["is_fraud"] == 1].iloc[0]
    sample_x = fraud_sample[list(BEHAVIORAL_FEATURE_NAMES)].to_numpy(dtype=np.float32)
    sample_exp = shap_agent.explain_vector(str(fraud_sample["case_id"]), sample_x)
    fig = create_waterfall_figure(sample_exp)
    fig.write_html(str(SHAP_DIR / "sample_waterfall.html"))
    (SHAP_DIR / "sample_explanation.json").write_text(
        sample_exp.model_dump_json(indent=2), encoding="utf-8"
    )

    ledger.append(
        stage="PHASE3_TREESHAP",
        actor="TreeShapModule",
        action="BENCHMARK_LOCAL_ATTRIBUTIONS",
        payload_summary=shap_bench,
    )


if __name__ == "__main__":
    main()
