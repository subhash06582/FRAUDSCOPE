"""TreeSHAP local explainability payload schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ShapFeatureContribution(BaseModel):
    """Single feature attribution from exact TreeSHAP."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str
    feature_value: float
    shap_value: float
    abs_shap_value: float = Field(..., ge=0.0)
    direction: Literal["risk_increasing", "risk_decreasing", "neutral"]


class TreeShapExplanation(BaseModel):
    """Exact local TreeSHAP attribution & waterfall/force plot payload."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    target_class: str
    base_value: float
    predicted_raw_margin: float
    predicted_probability: float = Field(..., ge=0.0, le=1.0)
    additivity_error: float = Field(..., ge=0.0)
    contributions: list[ShapFeatureContribution]
    top_drivers: list[ShapFeatureContribution]
    latency_ms: float = Field(..., ge=0.0)
