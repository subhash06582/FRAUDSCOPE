"""Evaluation metrics: PR-AUC, F1, Recall@1%/5%, Calibration ECE, Cost Savings, Latency p50/p95."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_k_fraction(y_true: np.ndarray, y_score: np.ndarray, fraction: float) -> float:
    """Fraction of total positives captured within top-k% highest-scored alerts."""
    n = len(y_true)
    k = max(1, int(round(n * fraction)))
    total_pos = int(np.sum(y_true))
    if total_pos == 0:
        return 0.0
    top_idx = np.argsort(y_score)[::-1][:k]
    return float(np.sum(y_true[top_idx]) / total_pos)


def precision_at_k_fraction(y_true: np.ndarray, y_score: np.ndarray, fraction: float) -> float:
    """Precision within top-k% highest-scored alerts."""
    n = len(y_true)
    k = max(1, int(round(n * fraction)))
    top_idx = np.argsort(y_score)[::-1][:k]
    return float(np.mean(y_true[top_idx]))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find threshold maximizing F1 on validation probabilities."""
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.05, 0.95, 37):
        preds = (y_prob >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return best_thresh


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
    cost_fn: float = 50.0,
    cost_fp: float = 1.0,
    latency_p50_ms: float = 0.0,
    latency_p95_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute binary fraud detection, calibration, capacity-tier recall, and cost metrics."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(np.int32)

    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    total_fraud = int(np.sum(y_true == 1))
    baseline_fn_cost = total_fraud * cost_fn
    model_cost = fn * cost_fn + fp * cost_fp
    cost_reduction_pct = (
        100.0 * (baseline_fn_cost - model_cost) / max(baseline_fn_cost, 1.0)
    )

    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "recall_at_1pct": round(recall_at_k_fraction(y_true, y_prob, 0.01), 5),
        "recall_at_5pct": round(recall_at_k_fraction(y_true, y_prob, 0.05), 5),
        "precision_at_1pct": round(precision_at_k_fraction(y_true, y_prob, 0.01), 5),
        "precision_at_5pct": round(precision_at_k_fraction(y_true, y_prob, 0.05), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
        "ece": round(expected_calibration_error(y_true, y_prob), 6),
        "threshold": round(float(threshold), 4),
        "asymmetric_cost": round(float(model_cost), 2),
        "cost_reduction_pct": round(float(cost_reduction_pct), 2),
        "latency_p50_ms": round(float(latency_p50_ms), 3),
        "latency_p95_ms": round(float(latency_p95_ms), 3),
    }


def compute_multiclass_metrics(
    y_true_idx: np.ndarray,
    y_prob_matrix: np.ndarray,
    class_names: list[str],
    *,
    legit_index: int = 0,
    gate_g2_threshold: float = 0.60,
    latency_p50_ms: float = 0.0,
    latency_p95_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute multi-typology classification metrics plus binary fraud triage ceiling."""
    y_pred_idx = np.argmax(y_prob_matrix, axis=1)
    top_conf = np.max(y_prob_matrix, axis=1)
    g2_rate = float(np.mean(top_conf < gate_g2_threshold))

    report = classification_report(
        y_true_idx,
        y_pred_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    y_binary = (y_true_idx != legit_index).astype(np.int32)
    p_fraud = np.clip(1.0 - y_prob_matrix[:, legit_index], 1e-7, 1.0 - 1e-7)

    return {
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 5),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 5),
        "accuracy": round(float(report["accuracy"]), 5),
        "multiclass_log_loss": round(float(log_loss(y_true_idx, y_prob_matrix)), 5),
        "binary_pr_auc": round(float(average_precision_score(y_binary, p_fraud)), 5),
        "binary_roc_auc": round(float(roc_auc_score(y_binary, p_fraud)), 5),
        "recall_at_1pct": round(recall_at_k_fraction(y_binary, p_fraud, 0.01), 5),
        "recall_at_5pct": round(recall_at_k_fraction(y_binary, p_fraud, 0.05), 5),
        "gate_g2_escalation_rate": round(g2_rate, 4),
        "per_class_f1": {
            cls: round(float(report[cls]["f1-score"]), 5) for cls in class_names
        },
        "latency_p50_ms": round(float(latency_p50_ms), 3),
        "latency_p95_ms": round(float(latency_p95_ms), 3),
    }


def benchmark_single_row_latency(
    predict_fn: Callable[[np.ndarray], Any],
    X_sample: np.ndarray,
    n_runs: int = 200,
) -> tuple[float, float]:
    """Measure p50 and p95 single-alert inference latency in milliseconds."""
    n_avail = len(X_sample)
    # Warmup
    for i in range(min(10, n_avail)):
        predict_fn(X_sample[i:i + 1])

    latencies_ms: list[float] = []
    for i in range(n_runs):
        row = X_sample[i % n_avail:(i % n_avail) + 1]
        t0 = time.perf_counter()
        predict_fn(row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))
