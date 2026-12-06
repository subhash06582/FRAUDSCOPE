"""Evidence correlation & Gate G4 conflict schemas."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class EvidenceConflictFlag(BaseModel):
    """Structured cross-channel telemetry contradiction."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    severity: str
    channels_involved: list[str]
    description: str


class EvidenceBundle(BaseModel):
    """Normalized documentary completeness and contradiction bundle."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    evidence_index: float = Field(..., ge=0.0, le=1.0)
    missing_documents: list[str] = Field(default_factory=list)
    conflict_flags: list[EvidenceConflictFlag] = Field(default_factory=list)
    gate_g4_triggered: bool = Field(
        ..., description="True when any cross-channel conflict flag is raised"
    )
    latency_ms: float = Field(default=0.0, ge=0.0)
