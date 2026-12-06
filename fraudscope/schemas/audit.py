"""SHA-256 hash-chained cryptographic audit ledger event schema."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AuditEvent(BaseModel):
    """Append-only tamper-evident audit record."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    timestamp_utc: str
    stage: str
    actor: str
    case_id: str | None = None
    action: str
    payload_summary: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str = Field(..., min_length=64, max_length=64)
    event_hash: str = Field(..., min_length=64, max_length=64)
