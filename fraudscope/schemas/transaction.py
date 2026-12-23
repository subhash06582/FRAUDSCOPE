"""Transaction, multi-source telemetry, and Gate G1 Pydantic v2 validation schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ChannelType(str, Enum):
    """Supported digital banking channels."""

    MOBILE_APP = "MOBILE_APP"
    WEB_BANKING = "WEB_BANKING"
    WIRE_TRANSFER = "WIRE_TRANSFER"
    CARD_ECOMMERCE = "CARD_ECOMMERCE"
    P2P_WALLET = "P2P_WALLET"


class FraudTypology(str, Enum):
    """Approved FRAUDSCOPE multi-typology classification taxonomy."""

    LEGIT = "LEGIT"
    ATO = "ATO"
    APP = "APP"
    MONEY_MULE = "MONEY_MULE"
    CNP = "CNP"
    UNCLASSIFIED = "UNCLASSIFIED"


class PaySimTransaction(BaseModel):
    """Strict schema for PaySim mobile money benchmark records."""

    model_config = ConfigDict(extra="forbid")

    step: int = Field(..., ge=1, description="Simulation hour step")
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
    amount: float = Field(..., ge=0.0)
    nameOrig: str = Field(..., min_length=2)
    oldbalanceOrg: float = Field(..., ge=0.0)
    newbalanceOrig: float = Field(..., ge=0.0)
    nameDest: str = Field(..., min_length=2)
    oldbalanceDest: float = Field(..., ge=0.0)
    newbalanceDest: float = Field(..., ge=0.0)
    isFraud: Literal[0, 1]
    isFlaggedFraud: Literal[0, 1]


class KYCProfile(BaseModel):
    """Synthetic customer KYC profile metadata (zero PII)."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(..., min_length=3)
    kyc_verified: bool
    account_tenure_days: int = Field(..., ge=0)
    declared_country: str = Field(..., min_length=2, max_length=3)
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    income_bracket_usd: float = Field(..., gt=0.0)
    address_doc_present: bool
    id_doc_present: bool


class DeviceTelemetry(BaseModel):
    """Device footprint telemetry attached to an alert."""

    model_config = ConfigDict(extra="forbid")

    device_id: str = Field(..., min_length=4)
    is_new_device: bool
    os_family: Literal["Android", "iOS", "Windows", "macOS", "Linux"]
    device_country: str = Field(..., min_length=2, max_length=3)
    emulator_or_rooted: bool
    biometric_stepup_passed: bool


class IPTelemetry(BaseModel):
    """Network and IP geolocation telemetry."""

    model_config = ConfigDict(extra="forbid")

    ip_asn: str = Field(..., min_length=3)
    ip_country: str = Field(..., min_length=2, max_length=3)
    is_vpn_or_proxy: bool
    geo_velocity_kmh: float = Field(..., ge=0.0)


class BeneficiaryLink(BaseModel):
    """Counterparty / beneficiary relationship metadata."""

    model_config = ConfigDict(extra="forbid")

    beneficiary_id: str = Field(..., min_length=3)
    is_new_beneficiary: bool
    beneficiary_account_age_days: int = Field(..., ge=0)
    shared_device_count: int = Field(..., ge=0)
    inbound_fan_in_24h: int = Field(..., ge=0)
    outbound_fan_out_24h: int = Field(..., ge=0)


class MultiTypologyAlertPayload(BaseModel):
    """Complete multi-source alert ingestion contract (Gate G1)."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., min_length=4)
    step: int = Field(..., ge=1)
    channel: ChannelType
    amount_usd: float = Field(..., gt=0.0)
    txn_count_1h: int = Field(..., ge=0)
    txn_count_24h: int = Field(..., ge=0)
    txn_count_30d: int = Field(..., ge=0)
    avg_amount_30d: float = Field(..., ge=0.0)
    std_amount_30d: float = Field(..., ge=0.0)
    avg_amount_90d: float = Field(..., ge=0.0)
    hour_of_day: int = Field(..., ge=0, le=23)
    failed_login_attempts_24h: int = Field(..., ge=0)
    password_reset_within_24h: bool
    payee_changed_within_1h: bool
    scam_call_indicator: bool
    card_present_flag: bool
    cvv_mismatch_count_24h: int = Field(..., ge=0)
    mcc_risk_score: float = Field(..., ge=0.0, le=1.0)
    merchant_country: str = Field(..., min_length=2, max_length=3)
    kyc: KYCProfile
    device: DeviceTelemetry
    ip: IPTelemetry
    beneficiary: BeneficiaryLink
    ground_truth_typology: FraudTypology = FraudTypology.UNCLASSIFIED
    is_fraud: int = Field(0, ge=0, le=1)
    seeded_conflict: bool = False

    @field_validator("case_id")
    @classmethod
    def _strip_case_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("case_id cannot be blank")
        return stripped


class GateG1ValidationResult(BaseModel):
    """Result of Gate G1 deterministic payload validation."""

    passed: bool
    case_id: str | None = None
    payload: MultiTypologyAlertPayload | None = None
    action: Literal["PASS_TO_PROFILER", "REJECT_TO_REPAIR_QUEUE"]
    errors: list[str] = Field(default_factory=list)


def validate_alert_payload(
    raw_payload: dict[str, Any],
    *,
    audit_ledger: Any | None = None,
) -> GateG1ValidationResult:
    """Execute Gate G1 strict Pydantic v2 validation on an incoming alert payload.

    When validation fails and an ``audit_ledger`` is provided, appends a
    tamper-evident ``REJECT_TO_REPAIR_QUEUE`` event before halting ML inference.
    """
    case_id = raw_payload.get("case_id") if isinstance(raw_payload, dict) else None
    try:
        validated = MultiTypologyAlertPayload.model_validate(raw_payload)
        return GateG1ValidationResult(
            passed=True,
            case_id=validated.case_id,
            payload=validated,
            action="PASS_TO_PROFILER",
            errors=[],
        )
    except ValidationError as exc:
        err_msgs = [
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        ]
        safe_case_id = str(case_id) if case_id is not None else None
        if audit_ledger is not None:
            audit_ledger.append(
                stage="GATE_G1_INTAKE",
                actor="schema_gatekeeper_g1",
                action="REJECT_TO_REPAIR_QUEUE",
                case_id=safe_case_id,
                payload_summary={"error_count": len(err_msgs), "errors": err_msgs[:5]},
            )
        return GateG1ValidationResult(
            passed=False,
            case_id=safe_case_id,
            payload=None,
            action="REJECT_TO_REPAIR_QUEUE",
            errors=err_msgs,
        )
