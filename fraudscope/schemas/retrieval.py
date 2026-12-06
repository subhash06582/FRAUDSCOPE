"""Precedent retrieval schemas & Gate G3 sufficiency contract (Agent 3)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from fraudscope.schemas.transaction import ChannelType, FraudTypology


class HistoricalCaseDocument(BaseModel):
    """Closed historical investigation precedent stored in ChromaDB."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    typology: FraudTypology
    channel: ChannelType
    amount_usd: float = Field(..., ge=0.0)
    confirmed_fraud: bool
    resolution: str
    narrative_summary: str = Field(..., min_length=20)
    step: int = Field(..., ge=1)


class PrecedentMatch(BaseModel):
    """Ranked historical precedent match returned by dense or lexical retrieval."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(..., ge=1)
    case_id: str
    typology: str
    channel: str
    amount_usd: float
    confirmed_fraud: bool
    resolution: str
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    narrative_summary: str


class RetrievalResult(BaseModel):
    """Top-K precedent retrieval response with Gate G3 check."""

    model_config = ConfigDict(extra="forbid")

    query_case_id: str
    retriever_backend: str
    top_k: int = Field(..., ge=1)
    precedents: list[PrecedentMatch]
    max_sim_score: float = Field(..., ge=0.0, le=1.0)
    mean_sim_score: float = Field(..., ge=0.0, le=1.0)
    gate_g3_triggered: bool = Field(
        ..., description="True when max_sim_score < 0.50 or docs missing"
    )
    disclaimer_flag: str | None = None
    latency_ms: float = Field(..., ge=0.0)
