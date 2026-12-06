"""Typology classification & Gate G2 uncertainty schemas (Agent 2 output contract)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from fraudscope.schemas.transaction import FraudTypology


class TypologyPrediction(BaseModel):
    """Calibrated fraud probability & multi-typology prediction with Gate G2 check."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    p_fraud: float = Field(..., ge=0.0, le=1.0)
    calibrated_p_fraud: float = Field(..., ge=0.0, le=1.0)
    predicted_typology: FraudTypology
    typology_probs: dict[str, float]
    top_class_confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_margin: float = Field(..., ge=0.0, le=1.0)
    gate_g2_triggered: bool = Field(
        ..., description="True when top_class_confidence < 0.60"
    )
    assigned_queue_tag: str
    latency_ms: float = Field(..., ge=0.0)
