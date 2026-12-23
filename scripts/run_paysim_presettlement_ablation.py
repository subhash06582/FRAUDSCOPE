"""Run strictly pre-settlement (15-feature) PaySim diagnostic ablation.

Removes all 8 post-transaction balance columns (`newbalanceOrig`, `newbalanceDest`,
`orig_balance_diff`, `dest_balance_diff`, `orig_balance_error`, `dest_balance_error`,
`orig_zero_after`, `orig_drained_ratio`) on the frozen 70/15/15 chronological PaySim
splits to quantify the exact effect of PaySim's simulator balance-zeroing rule.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.config import METRICS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED  # noqa: E402
from fraudscope.models.evaluator import compute_binary_metrics, find_optimal_f1_threshold  # noqa: E402

PRESETTLEMENT_FEATURES: list[str] = [
    "step",
    "hour_of_day",
    "log_amount",
    "type_transfer",
    "type_cash_out",
    "type_payment",
    "type_cash_in",
    "type_debit",
    "oldbalanceOrg",
    "oldbalanceDest",
    "dest_was_zero",
    "amount_to_orig_bal_ratio",
    "is_merchant_dest",
    "orig_prior_txn_count",
    "orig_prior_amount_ratio",
]


def run_ablation() -> dict:
    ps_dir = PROCESSED_DATA_DIR / "paysim"
    cols = PRESETTLEMENT_FEATURES + ["isFraud", "amount"]
    train_df = pd.read_parquet(ps_dir / "paysim_train.parquet", columns=cols)
    val_df = pd.read_parquet(ps_dir / "paysim_val.parquet", columns=cols)
    test_df = pd.read_parquet(ps_dir / "paysim_test.parquet", columns=cols)

    x_tr = train_df[PRESETTLEMENT_FEATURES].to_numpy(dtype=np.float32)
    y_tr = train_df["isFraud"].to_numpy(dtype=np.int32)
    x_va = val_df[PRESETTLEMENT_FEATURES].to_numpy(dtype=np.float32)
    y_va = val_df["isFraud"].to_numpy(dtype=np.int32)
    x_te = test_df[PRESETTLEMENT_FEATURES].to_numpy(dtype=np.float32)
    y_te = test_df["isFraud"].to_numpy(dtype=np.int32)

    t0 = time.perf_counter()
    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=200000,
        class_weight={0: 1.0, 1: 50.0},
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(x_tr, y_tr)
    train_sec = round(time.perf_counter() - t0, 2)

    va_raw = model.predict_proba(x_va)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(va_raw, y_va)
    va_cal = iso.predict(va_raw)

    raw_thresh = find_optimal_f1_threshold(y_va, va_raw)
    cal_thresh = find_optimal_f1_threshold(y_va, va_cal)

    te_raw = model.predict_proba(x_te)[:, 1]
    te_cal = iso.predict(te_raw)

    # Measure per-alert inference latency on 100 test alerts
    lat_ms = []
    for idx in range(100):
        s = time.perf_counter()
        _ = model.predict_proba(x_te[idx:idx + 1])[:, 1]
        lat_ms.append((time.perf_counter() - s) * 1000.0)
    p50_ms = round(float(np.percentile(lat_ms, 50)), 4)
    p95_ms = round(float(np.percentile(lat_ms, 95)), 4)

    raw_m = compute_binary_metrics(y_te, te_raw, threshold=raw_thresh, latency_p50_ms=p50_ms, latency_p95_ms=p95_ms)
    cal_m = compute_binary_metrics(y_te, te_cal, threshold=cal_thresh, latency_p50_ms=p50_ms, latency_p95_ms=p95_ms)

    result = {
        "feature_count": len(PRESETTLEMENT_FEATURES),
        "features": PRESETTLEMENT_FEATURES,
        "dropped_post_settlement_features": [
            "newbalanceOrig",
            "newbalanceDest",
            "orig_balance_diff",
            "dest_balance_diff",
            "orig_balance_error",
            "dest_balance_error",
            "orig_zero_after",
            "orig_drained_ratio",
        ],
        "train_seconds": train_sec,
        "raw_test_metrics": raw_m,
        "calibrated_test_metrics": cal_m,
    }
    out_path = METRICS_DIR / "paysim_presettlement_ablation.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved pre-settlement ablation to {out_path}")
    print(
        f"Pre-Settlement (15-feat) LightGBM -> Raw PR-AUC={raw_m['pr_auc']:.5f}, "
        f"Cal PR-AUC={cal_m['pr_auc']:.5f}, Cal F1={cal_m['f1_score']:.5f}, "
        f"Recall@5%={cal_m['recall_at_5pct']:.5f}, ECE={raw_m['ece']:.6f}->{cal_m['ece']:.6f}"
    )
    return result


if __name__ == "__main__":
    run_ablation()
