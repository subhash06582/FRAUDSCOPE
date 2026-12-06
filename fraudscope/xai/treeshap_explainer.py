"""Exact local TreeSHAP attribution engine (<150 ms SLA) and Plotly waterfall plots."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import plotly.graph_objects as go
import shap

from fraudscope.persistence.registry import ModelRegistry
from fraudscope.schemas.explanation import ShapFeatureContribution, TreeShapExplanation
from fraudscope.schemas.features import BEHAVIORAL_FEATURE_NAMES


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class TreeShapExplainerAgent:
    """Exact local Shapley attribution using shap.TreeExplainer over LightGBM."""

    def __init__(
        self,
        bundle: dict[str, Any] | None = None,
        model_name: str = "typology_lightgbm",
    ) -> None:
        if bundle is None:
            bundle, _ = ModelRegistry().load_bundle(model_name)
        self.model = bundle["model"]
        self.feature_names: list[str] = bundle.get("feature_names", list(BEHAVIORAL_FEATURE_NAMES))
        self.class_names: list[str] = bundle.get("class_names", ["LEGIT", "FRAUD"])
        self.is_multiclass = len(self.class_names) > 2
        self.explainer = shap.TreeExplainer(self.model)

    def _extract_class_shap(
        self, shap_values: Any, expected_value: Any, class_idx: int
    ) -> tuple[np.ndarray, float]:
        """Handle both shap 0.46 list-of-arrays and 3D ndarray conventions."""
        if isinstance(shap_values, list):
            vec = np.asarray(shap_values[class_idx][0], dtype=np.float64)
            base = float(np.asarray(expected_value)[class_idx])
            return vec, base

        arr = np.asarray(shap_values, dtype=np.float64)
        if arr.ndim == 3:
            # Shape (n_samples, n_features, n_classes)
            vec = arr[0, :, class_idx]
            base = float(np.asarray(expected_value)[class_idx])
            return vec, base
        if arr.ndim == 2:
            vec = arr[0, :]
            base_arr = np.asarray(expected_value, dtype=np.float64).ravel()
            base = float(base_arr[-1])
            return vec, base
        raise ValueError(f"Unexpected TreeSHAP output shape: {arr.shape}")

    def explain_vector(
        self,
        case_id: str,
        x_vec: np.ndarray,
        target_class_idx: int | None = None,
        top_k: int = 8,
    ) -> TreeShapExplanation:
        """Compute exact local TreeSHAP contributions for one feature vector."""
        x_2d = np.asarray(x_vec, dtype=np.float32).reshape(1, -1)
        t0 = time.perf_counter()

        probs = self.model.predict_proba(x_2d)[0]
        if target_class_idx is None:
            # Default to highest-probability fraud class if fraud predicted, else top class
            target_class_idx = int(np.argmax(probs))

        raw_margins = self.model.predict(x_2d, raw_score=True)
        shap_vals = self.explainer.shap_values(x_2d)
        expected_val = self.explainer.expected_value

        if self.is_multiclass:
            vec, base_val = self._extract_class_shap(shap_vals, expected_val, target_class_idx)
            raw_margin = float(np.asarray(raw_margins, dtype=np.float64)[0, target_class_idx])
            pred_prob = float(probs[target_class_idx])
        else:
            # Binary LightGBM: TreeExplainer may return 2D (1, n_features) for positive class
            vec, base_val = self._extract_class_shap(shap_vals, expected_val, 1 if isinstance(shap_vals, list) or np.asarray(shap_vals).ndim == 3 else 0)
            raw_margin = float(np.asarray(raw_margins, dtype=np.float64).ravel()[0])
            pred_prob = float(probs[1])

        reconstructed = base_val + float(np.sum(vec))
        additivity_err = float(abs(reconstructed - raw_margin))

        contributions: list[ShapFeatureContribution] = []
        for idx, fname in enumerate(self.feature_names):
            sv = float(vec[idx])
            direction = (
                "risk_increasing"
                if sv > 1e-6
                else ("risk_decreasing" if sv < -1e-6 else "neutral")
            )
            contributions.append(
                ShapFeatureContribution(
                    feature_name=fname,
                    feature_value=float(x_2d[0, idx]),
                    shap_value=sv,
                    abs_shap_value=abs(sv),
                    direction=direction,
                )
            )

        sorted_contribs = sorted(contributions, key=lambda c: c.abs_shap_value, reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return TreeShapExplanation(
            case_id=case_id,
            target_class=self.class_names[target_class_idx],
            base_value=base_val,
            predicted_raw_margin=raw_margin,
            predicted_probability=pred_prob,
            additivity_error=additivity_err,
            contributions=sorted_contribs,
            top_drivers=sorted_contribs[:top_k],
            latency_ms=elapsed_ms,
        )


def create_waterfall_figure(explanation: TreeShapExplanation, max_display: int = 10) -> go.Figure:
    """Build an interactive Plotly waterfall chart for a TreeSHAP explanation."""
    drivers = explanation.top_drivers[:max_display]
    other_sum = sum(c.shap_value for c in explanation.contributions[max_display:])

    labels = ["Base Value"] + [
        f"{c.feature_name} = {c.feature_value:.2f}" for c in drivers
    ]
    measures = ["absolute"] + ["relative"] * len(drivers)
    values = [explanation.base_value] + [c.shap_value for c in drivers]

    if abs(other_sum) > 1e-5 and len(explanation.contributions) > max_display:
        labels.append(f"Other ({len(explanation.contributions) - max_display} features)")
        measures.append("relative")
        values.append(other_sum)

    labels.append("Final Margin f(x)")
    measures.append("total")
    values.append(0.0)

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            increasing={"marker": {"color": "#D62728"}},
            decreasing={"marker": {"color": "#1F77B4"}},
            totals={"marker": {"color": "#2CA02C"}},
            connector={"line": {"color": "rgba(120,120,120,0.4)"}},
        )
    )
    fig.update_layout(
        title=(
            f"TreeSHAP Attribution — {explanation.case_id} "
            f"(Class: {explanation.target_class}, P={explanation.predicted_probability:.3f})"
        ),
        yaxis_title="Log-Odds Margin Contribution",
        xaxis_tickangle=-35,
        height=460,
        margin={"l": 40, "r": 20, "t": 60, "b": 110},
    )
    return fig


def benchmark_treeshap_latency(
    explainer_agent: TreeShapExplainerAgent,
    X_sample: np.ndarray,
    n_runs: int = 100,
) -> dict[str, float]:
    """Benchmark single-case TreeSHAP p50/p95 latency and max additivity error."""
    latencies: list[float] = []
    errors: list[float] = []
    n_avail = len(X_sample)
    # Warmup
    for i in range(min(5, n_avail)):
        explainer_agent.explain_vector(f"WARM-{i}", X_sample[i])

    for i in range(n_runs):
        exp = explainer_agent.explain_vector(f"BENCH-{i}", X_sample[i % n_avail])
        latencies.append(exp.latency_ms)
        errors.append(exp.additivity_error)

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "max_additivity_error": float(np.max(errors)),
    }
