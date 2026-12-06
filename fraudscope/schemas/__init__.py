"""Pydantic v2 contracts and Gate G1 validation schemas for FRAUDSCOPE."""

from fraudscope.schemas.audit import AuditEvent
from fraudscope.schemas.evidence import EvidenceBundle, EvidenceConflictFlag
from fraudscope.schemas.explanation import ShapFeatureContribution, TreeShapExplanation
from fraudscope.schemas.features import BEHAVIORAL_FEATURE_NAMES, BehavioralDeviationVector
from fraudscope.schemas.prediction import TypologyPrediction
from fraudscope.schemas.retrieval import (
    HistoricalCaseDocument,
    PrecedentMatch,
    RetrievalResult,
)
from fraudscope.schemas.transaction import (
    BeneficiaryLink,
    ChannelType,
    DeviceTelemetry,
    FraudTypology,
    GateG1ValidationResult,
    IPTelemetry,
    KYCProfile,
    MultiTypologyAlertPayload,
    PaySimTransaction,
    validate_alert_payload,
)

__all__ = [
    "AuditEvent",
    "BEHAVIORAL_FEATURE_NAMES",
    "BehavioralDeviationVector",
    "BeneficiaryLink",
    "ChannelType",
    "DeviceTelemetry",
    "EvidenceBundle",
    "EvidenceConflictFlag",
    "FraudTypology",
    "GateG1ValidationResult",
    "HistoricalCaseDocument",
    "IPTelemetry",
    "KYCProfile",
    "MultiTypologyAlertPayload",
    "PaySimTransaction",
    "PrecedentMatch",
    "RetrievalResult",
    "ShapFeatureContribution",
    "TreeShapExplanation",
    "TypologyPrediction",
    "validate_alert_payload",
]
