"""Agent 2: Cost-Sensitive LightGBM Typology Classifier with Gate G2 Confidence Check (<50 ms)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from fraudscope.config import GATE_G2_CONFIDENCE_THRESHOLD
from fraudscope.persistence.registry import ModelRegistry
from fraudscope.schemas.features import BehavioralDeviationVector
from fraudscope.schemas.prediction import TypologyPrediction
from fraudscope.schemas.transaction import FraudTypology


class TypologyClassifierAgent:
    """Agent 2 inference engine wrapping calibrated cost-sensitive LightGBM."""

    def __init__(self, bundle: dict[str, Any] | None = None, model_name: str = "typology_lightgbm") -> None:
        if bundle is None:
            bundle, _ = ModelRegistry().load_bundle(model_name)
        self.model = bundle["model"]
        self.fraud_calibrator = bundle["fraud_calibrator"]
        self.class_names: list[str] = bundle["class_names"]
        self.feature_names: list[str] = bundle["feature_names"]

    def predict(self, deviation_vector: BehavioralDeviationVector) -> TypologyPrediction:
        """Predict multi-typology probabilities and evaluate Gate G2 threshold (<0.60)."""
        t0 = time.perf_counter()
        x = deviation_vector.to_numpy().reshape(1, -1)
        probs = self.model.predict_proba(x)[0]

        prob_map = {cls: float(probs[i]) for i, cls in enumerate(self.class_names)}
        sorted_probs = np.sort(probs)[::-1]
        top_idx = int(np.argmax(probs))
        top_class_str = self.class_names[top_idx]
        top_conf = float(sorted_probs[0])
        second_conf = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
        conf_margin = float(top_conf - second_conf)

        raw_p_fraud = float(1.0 - prob_map.get(FraudTypology.LEGIT.value, 0.0))
        cal_p_fraud = float(self.fraud_calibrator.predict([raw_p_fraud])[0])

        gate_g2_triggered = top_conf < GATE_G2_CONFIDENCE_THRESHOLD
        predicted_typology = (
            FraudTypology.UNCLASSIFIED if gate_g2_triggered else FraudTypology(top_class_str)
        )
        queue_tag = (
            "Unclassified - Multi-Type Alert"
            if gate_g2_triggered
            else f"Typed:{top_class_str}"
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return TypologyPrediction(
            case_id=deviation_vector.case_id,
            p_fraud=raw_p_fraud,
            calibrated_p_fraud=cal_p_fraud,
            predicted_typology=predicted_typology,
            typology_probs=prob_map,
            top_class_confidence=top_conf,
            confidence_margin=conf_margin,
            gate_g2_triggered=gate_g2_triggered,
            assigned_queue_tag=queue_tag,
            latency_ms=elapsed_ms,
        )
