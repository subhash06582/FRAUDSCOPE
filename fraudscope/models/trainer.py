"""Cost-sensitive ML training & calibration for PaySim (6.36M) and 15k Multi-Typology Corpus."""

from __future__ import annotations

import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraudscope.config import (
    ALL_CLASSES,
    COST_FN_WEIGHT,
    COST_FP_WEIGHT,
    METRICS_DIR,
    RANDOM_SEED,
    SYNTHETIC_DATA_DIR,
)
from fraudscope.data.paysim_pipeline import PAYSIM_FEATURE_NAMES, load_paysim_splits
from fraudscope.models.evaluator import (
    benchmark_single_row_latency,
    compute_binary_metrics,
    compute_multiclass_metrics,
    find_optimal_f1_threshold,
)
from fraudscope.persistence.audit_ledger import AuditLedger
from fraudscope.persistence.registry import ModelRegistry
from fraudscope.schemas.features import BEHAVIORAL_FEATURE_NAMES

import pandas as pd


def _fit_isotonic_calibrator(y_val: np.ndarray, raw_probs: np.ndarray) -> IsotonicRegression:
    """Fit monotonic isotonic calibration on validation probabilities."""
    cal = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1.0 - 1e-6)
    cal.fit(raw_probs, y_val)
    return cal


def train_paysim_models(
    registry: ModelRegistry | None = None,
    ledger: AuditLedger | None = None,
) -> dict[str, Any]:
    """Train & calibrate LightGBM, Random Forest, and Logistic Regression on PaySim 6.36M."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    reg = registry or ModelRegistry()

    train_df, val_df, test_df = load_paysim_splits()
    feature_cols = list(PAYSIM_FEATURE_NAMES)

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_df["isFraud"].to_numpy(dtype=np.int32)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    y_val = val_df["isFraud"].to_numpy(dtype=np.int32)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int32)

    class_weights = {0: COST_FP_WEIGHT, 1: COST_FN_WEIGHT}

    models_spec: dict[str, Any] = {
        "paysim_lightgbm": lgb.LGBMClassifier(
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=50,
            class_weight=class_weights,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        ),
        "paysim_random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=20,
            max_samples=400_000,
            class_weight=class_weights,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "paysim_logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=250,
                        class_weight=class_weights,
                        solver="lbfgs",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }

    results: dict[str, Any] = {}
    for name, model in models_spec.items():
        t_start = time.perf_counter()
        if name == "paysim_lightgbm":
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
        else:
            model.fit(X_train, y_train)
        train_sec = time.perf_counter() - t_start

        val_raw_probs = model.predict_proba(X_val)[:, 1]
        test_raw_probs = model.predict_proba(X_test)[:, 1]

        calibrator = _fit_isotonic_calibrator(y_val, val_raw_probs)
        val_cal_probs = calibrator.predict(val_raw_probs)
        test_cal_probs = calibrator.predict(test_raw_probs)

        opt_thresh = find_optimal_f1_threshold(y_val, val_cal_probs)
        p50_ms, p95_ms = benchmark_single_row_latency(model.predict_proba, X_test[:500], n_runs=200)

        raw_metrics = compute_binary_metrics(
            y_test,
            test_raw_probs,
            threshold=0.5,
            cost_fn=COST_FN_WEIGHT,
            cost_fp=COST_FP_WEIGHT,
            latency_p50_ms=p50_ms,
            latency_p95_ms=p95_ms,
        )
        cal_metrics = compute_binary_metrics(
            y_test,
            test_cal_probs,
            threshold=opt_thresh,
            cost_fn=COST_FN_WEIGHT,
            cost_fp=COST_FP_WEIGHT,
            latency_p50_ms=p50_ms,
            latency_p95_ms=p95_ms,
        )

        reg.save_bundle(
            name,
            {
                "model": model,
                "calibrator": calibrator,
                "feature_names": feature_cols,
                "optimal_threshold": opt_thresh,
            },
            metadata={
                "dataset": "PaySim_6.36M",
                "train_rows": int(len(X_train)),
                "val_rows": int(len(X_val)),
                "test_rows": int(len(X_test)),
                "train_seconds": round(train_sec, 2),
                "raw_test_metrics": raw_metrics,
                "calibrated_test_metrics": cal_metrics,
            },
        )
        results[name] = {
            "train_seconds": round(train_sec, 2),
            "raw_test_metrics": raw_metrics,
            "calibrated_test_metrics": cal_metrics,
        }

    out_path = METRICS_DIR / "paysim_model_comparison.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if ledger is not None:
        ledger.append(
            stage="PHASE3_MODEL_TRAINING",
            actor="PaySimTrainer",
            action="TRAIN_AND_CALIBRATE_PAYSIM_MODELS",
            payload_summary={
                name: res["calibrated_test_metrics"] for name, res in results.items()
            },
        )
    return results


def train_synthetic_typology_models(
    registry: ModelRegistry | None = None,
    ledger: AuditLedger | None = None,
) -> dict[str, Any]:
    """Train & calibrate multi-typology classifiers (LEGIT, ATO, APP, MONEY_MULE, CNP)."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    reg = registry or ModelRegistry()

    train_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_train.parquet")
    val_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_val.parquet")
    test_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_test.parquet")

    feature_cols = list(BEHAVIORAL_FEATURE_NAMES)
    class_names = list(ALL_CLASSES)
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_df["ground_truth_typology"].map(class_to_idx).to_numpy(dtype=np.int32)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    y_val = val_df["ground_truth_typology"].map(class_to_idx).to_numpy(dtype=np.int32)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["ground_truth_typology"].map(class_to_idx).to_numpy(dtype=np.int32)

    # Cost-sensitive multi-class weights: c_FN >> c_FP (LEGIT=1.0, Fraud typologies=12.0)
    class_weights = {0: 1.0, 1: 12.0, 2: 12.0, 3: 12.0, 4: 12.0}

    models_spec: dict[str, Any] = {
        "typology_lightgbm": lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(class_names),
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=20,
            class_weight=class_weights,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        ),
        "typology_random_forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=16,
            min_samples_leaf=5,
            class_weight=class_weights,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "typology_logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        class_weight=class_weights,
                        solver="lbfgs",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }

    results: dict[str, Any] = {}
    for name, model in models_spec.items():
        t_start = time.perf_counter()
        if name == "typology_lightgbm":
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
            )
        else:
            model.fit(X_train, y_train)
        train_sec = time.perf_counter() - t_start

        val_probs = model.predict_proba(X_val)
        test_probs = model.predict_proba(X_test)

        # Calibrate overall fraud probability p_fraud = 1 - P(LEGIT) on validation set
        y_val_bin = (y_val != 0).astype(np.int32)
        y_test_bin = (y_test != 0).astype(np.int32)
        val_raw_fraud_p = 1.0 - val_probs[:, 0]
        test_raw_fraud_p = 1.0 - test_probs[:, 0]
        fraud_calibrator = _fit_isotonic_calibrator(y_val_bin, val_raw_fraud_p)
        val_cal_fraud_p = fraud_calibrator.predict(val_raw_fraud_p)
        test_cal_fraud_p = fraud_calibrator.predict(test_raw_fraud_p)
        opt_thresh = find_optimal_f1_threshold(y_val_bin, val_cal_fraud_p)

        p50_ms, p95_ms = benchmark_single_row_latency(model.predict_proba, X_test[:500], n_runs=200)

        mc_metrics = compute_multiclass_metrics(
            y_test,
            test_probs,
            class_names=class_names,
            legit_index=0,
            latency_p50_ms=p50_ms,
            latency_p95_ms=p95_ms,
        )
        bin_raw_metrics = compute_binary_metrics(
            y_test_bin,
            test_raw_fraud_p,
            threshold=0.5,
            cost_fn=COST_FN_WEIGHT,
            cost_fp=COST_FP_WEIGHT,
            latency_p50_ms=p50_ms,
            latency_p95_ms=p95_ms,
        )
        bin_cal_metrics = compute_binary_metrics(
            y_test_bin,
            test_cal_fraud_p,
            threshold=opt_thresh,
            cost_fn=COST_FN_WEIGHT,
            cost_fp=COST_FP_WEIGHT,
            latency_p50_ms=p50_ms,
            latency_p95_ms=p95_ms,
        )

        reg.save_bundle(
            name,
            {
                "model": model,
                "fraud_calibrator": fraud_calibrator,
                "class_names": class_names,
                "feature_names": feature_cols,
                "optimal_threshold": opt_thresh,
            },
            metadata={
                "dataset": "Synthetic_15K_MultiTypology",
                "train_rows": int(len(X_train)),
                "val_rows": int(len(X_val)),
                "test_rows": int(len(X_test)),
                "train_seconds": round(train_sec, 2),
                "multiclass_metrics": mc_metrics,
                "binary_raw_metrics": bin_raw_metrics,
                "binary_calibrated_metrics": bin_cal_metrics,
            },
        )
        results[name] = {
            "train_seconds": round(train_sec, 2),
            "multiclass_metrics": mc_metrics,
            "binary_raw_metrics": bin_raw_metrics,
            "binary_calibrated_metrics": bin_cal_metrics,
        }

    out_path = METRICS_DIR / "synthetic_model_comparison.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if ledger is not None:
        ledger.append(
            stage="PHASE3_MODEL_TRAINING",
            actor="TypologyTrainer",
            action="TRAIN_AND_CALIBRATE_TYPOLOGY_MODELS",
            payload_summary={
                name: {
                    "macro_f1": res["multiclass_metrics"]["macro_f1"],
                    "binary_pr_auc": res["binary_calibrated_metrics"]["pr_auc"],
                    "ece": res["binary_calibrated_metrics"]["ece"],
                }
                for name, res in results.items()
            },
        )
    return results
