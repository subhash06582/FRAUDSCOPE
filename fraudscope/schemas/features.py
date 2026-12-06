"""24-feature standardized behavioral deviation vector schema (Agent 1 output contract)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

BEHAVIORAL_FEATURE_NAMES: tuple[str, ...] = (
    "log_amount_usd",
    "amount_to_30d_avg_ratio",
    "amount_zscore_30d",
    "amount_to_90d_avg_ratio",
    "amount_to_income_ratio",
    "velocity_1h_to_daily_avg",
    "velocity_24h_to_30d_avg",
    "txn_count_1h",
    "txn_count_24h",
    "is_night_hour",
    "account_tenure_log_days",
    "kyc_verified_flag",
    "kyc_risk_tier_num",
    "is_new_device_flag",
    "emulator_or_rooted_flag",
    "biometric_failed_or_skipped",
    "is_vpn_or_proxy_flag",
    "geo_velocity_log_kmh",
    "ip_device_country_mismatch",
    "ip_kyc_country_mismatch",
    "failed_login_attempts_24h",
    "password_reset_24h_flag",
    "new_beneficiary_risk_score",
    "cnp_card_anomaly_score",
)


class BehavioralDeviationVector(BaseModel):
    """Exact 24-feature behavioral deviation representation emitted by Agent 1."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    log_amount_usd: float
    amount_to_30d_avg_ratio: float
    amount_zscore_30d: float
    amount_to_90d_avg_ratio: float
    amount_to_income_ratio: float
    velocity_1h_to_daily_avg: float
    velocity_24h_to_30d_avg: float
    txn_count_1h: float
    txn_count_24h: float
    is_night_hour: float
    account_tenure_log_days: float
    kyc_verified_flag: float
    kyc_risk_tier_num: float
    is_new_device_flag: float
    emulator_or_rooted_flag: float
    biometric_failed_or_skipped: float
    is_vpn_or_proxy_flag: float
    geo_velocity_log_kmh: float
    ip_device_country_mismatch: float
    ip_kyc_country_mismatch: float
    failed_login_attempts_24h: float
    password_reset_24h_flag: float
    new_beneficiary_risk_score: float
    cnp_card_anomaly_score: float
    latency_ms: float = Field(default=0.0, ge=0.0)

    def to_numpy(self) -> np.ndarray:
        """Return ordered 24-element float32 feature vector."""
        return np.array(
            [getattr(self, name) for name in BEHAVIORAL_FEATURE_NAMES],
            dtype=np.float32,
        )
