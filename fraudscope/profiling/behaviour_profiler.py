"""Agent 1: Deterministic Behaviour Profiler emitting the 24-d deviation vector (<10 ms)."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from fraudscope.schemas.features import BEHAVIORAL_FEATURE_NAMES, BehavioralDeviationVector
from fraudscope.schemas.transaction import ChannelType, MultiTypologyAlertPayload

_RISK_TIER_MAP = {"LOW": 0.0, "MEDIUM": 1.0, "HIGH": 2.0}


def _safe_div(num: float, den: float, eps: float = 1.0) -> float:
    return float(num / max(den, eps))


def _compute_single_vector_dict(payload: MultiTypologyAlertPayload) -> dict[str, float]:
    """Compute the exact 24 behavioral deviation features for one validated alert."""
    avg_30 = max(payload.avg_amount_30d, 1.0)
    std_30 = max(payload.std_amount_30d, 1.0)
    avg_90 = max(payload.avg_amount_90d, 1.0)
    daily_avg_cnt = max(payload.txn_count_30d / 30.0, 0.1)
    hourly_avg_cnt = max(daily_avg_cnt / 24.0, 0.05)

    is_night = 1.0 if (payload.hour_of_day < 6 or payload.hour_of_day >= 23) else 0.0
    ip_dev_mismatch = 1.0 if payload.ip.ip_country != payload.device.device_country else 0.0
    ip_kyc_mismatch = 1.0 if payload.ip.ip_country != payload.kyc.declared_country else 0.0
    bio_skip_or_fail = 0.0 if payload.device.biometric_stepup_passed else 1.0

    new_ben_score = (
        (1.0 if payload.beneficiary.is_new_beneficiary else 0.0)
        * (1.0 + math.log1p(payload.beneficiary.inbound_fan_in_24h))
        / max(math.log1p(payload.beneficiary.beneficiary_account_age_days + 1), 0.5)
    )
    if payload.payee_changed_within_1h:
        new_ben_score += 0.75
    if payload.scam_call_indicator:
        new_ben_score += 1.0

    cnp_score = (
        (1.0 if (not payload.card_present_flag or payload.channel == ChannelType.CARD_ECOMMERCE) else 0.0)
        * (0.5 + 0.5 * payload.mcc_risk_score + 0.4 * payload.cvv_mismatch_count_24h)
    )
    if payload.merchant_country != payload.kyc.declared_country:
        cnp_score += 0.5

    return {
        "log_amount_usd": math.log1p(payload.amount_usd),
        "amount_to_30d_avg_ratio": _safe_div(payload.amount_usd, avg_30, 1.0),
        "amount_zscore_30d": (payload.amount_usd - avg_30) / std_30,
        "amount_to_90d_avg_ratio": _safe_div(payload.amount_usd, avg_90, 1.0),
        "amount_to_income_ratio": _safe_div(payload.amount_usd, payload.kyc.income_bracket_usd / 12.0, 100.0),
        "velocity_1h_to_daily_avg": _safe_div(float(payload.txn_count_1h), hourly_avg_cnt, 0.05),
        "velocity_24h_to_30d_avg": _safe_div(float(payload.txn_count_24h), daily_avg_cnt, 0.1),
        "txn_count_1h": float(payload.txn_count_1h),
        "txn_count_24h": float(payload.txn_count_24h),
        "is_night_hour": is_night,
        "account_tenure_log_days": math.log1p(payload.kyc.account_tenure_days),
        "kyc_verified_flag": 1.0 if payload.kyc.kyc_verified else 0.0,
        "kyc_risk_tier_num": _RISK_TIER_MAP[payload.kyc.risk_tier],
        "is_new_device_flag": 1.0 if payload.device.is_new_device else 0.0,
        "emulator_or_rooted_flag": 1.0 if payload.device.emulator_or_rooted else 0.0,
        "biometric_failed_or_skipped": bio_skip_or_fail,
        "is_vpn_or_proxy_flag": 1.0 if payload.ip.is_vpn_or_proxy else 0.0,
        "geo_velocity_log_kmh": math.log1p(payload.ip.geo_velocity_kmh),
        "ip_device_country_mismatch": ip_dev_mismatch,
        "ip_kyc_country_mismatch": ip_kyc_mismatch,
        "failed_login_attempts_24h": float(payload.failed_login_attempts_24h),
        "password_reset_24h_flag": 1.0 if payload.password_reset_within_24h else 0.0,
        "new_beneficiary_risk_score": float(new_ben_score),
        "cnp_card_anomaly_score": float(cnp_score),
    }


def compute_behavioral_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized 24-feature behavioral deviation computation matching Agent 1 contract."""
    avg_30 = np.maximum(df["avg_amount_30d"].to_numpy(dtype=np.float64), 1.0)
    std_30 = np.maximum(df["std_amount_30d"].to_numpy(dtype=np.float64), 1.0)
    avg_90 = np.maximum(df["avg_amount_90d"].to_numpy(dtype=np.float64), 1.0)
    amount = df["amount_usd"].to_numpy(dtype=np.float64)
    income_monthly = np.maximum(df["income_bracket_usd"].to_numpy(dtype=np.float64) / 12.0, 100.0)
    daily_avg_cnt = np.maximum(df["txn_count_30d"].to_numpy(dtype=np.float64) / 30.0, 0.1)
    hourly_avg_cnt = np.maximum(daily_avg_cnt / 24.0, 0.05)

    hours = df["hour_of_day"].to_numpy(dtype=np.int32)
    is_night = ((hours < 6) | (hours >= 23)).astype(np.float32)

    ben_age = np.maximum(
        np.log1p(df["beneficiary_account_age_days"].to_numpy(dtype=np.float64) + 1.0),
        0.5,
    )
    new_ben_score = (
        df["is_new_beneficiary"].to_numpy(dtype=np.float64)
        * (1.0 + np.log1p(df["inbound_fan_in_24h"].to_numpy(dtype=np.float64)))
        / ben_age
        + 0.75 * df["payee_changed_within_1h"].to_numpy(dtype=np.float64)
        + 1.0 * df["scam_call_indicator"].to_numpy(dtype=np.float64)
    )

    is_cnp_channel = (
        (~df["card_present_flag"].to_numpy(dtype=bool))
        | (df["channel"].astype(str).to_numpy() == ChannelType.CARD_ECOMMERCE.value)
    ).astype(np.float64)
    cnp_score = (
        is_cnp_channel
        * (
            0.5
            + 0.5 * df["mcc_risk_score"].to_numpy(dtype=np.float64)
            + 0.4 * df["cvv_mismatch_count_24h"].to_numpy(dtype=np.float64)
        )
        + (df["merchant_country"].astype(str).to_numpy() != df["declared_country"].astype(str).to_numpy()).astype(
            np.float64
        )
        * 0.5
    )

    risk_tier_num = df["risk_tier"].map(_RISK_TIER_MAP).to_numpy(dtype=np.float32)
    ip_dev_mismatch = (
        df["ip_country"].astype(str).to_numpy() != df["device_country"].astype(str).to_numpy()
    ).astype(np.float32)
    ip_kyc_mismatch = (
        df["ip_country"].astype(str).to_numpy() != df["declared_country"].astype(str).to_numpy()
    ).astype(np.float32)

    feat_dict = {
        "log_amount_usd": np.log1p(amount).astype(np.float32),
        "amount_to_30d_avg_ratio": (amount / avg_30).astype(np.float32),
        "amount_zscore_30d": ((amount - avg_30) / std_30).astype(np.float32),
        "amount_to_90d_avg_ratio": (amount / avg_90).astype(np.float32),
        "amount_to_income_ratio": (amount / income_monthly).astype(np.float32),
        "velocity_1h_to_daily_avg": (df["txn_count_1h"].to_numpy(dtype=np.float64) / hourly_avg_cnt).astype(np.float32),
        "velocity_24h_to_30d_avg": (df["txn_count_24h"].to_numpy(dtype=np.float64) / daily_avg_cnt).astype(np.float32),
        "txn_count_1h": df["txn_count_1h"].to_numpy(dtype=np.float32),
        "txn_count_24h": df["txn_count_24h"].to_numpy(dtype=np.float32),
        "is_night_hour": is_night,
        "account_tenure_log_days": np.log1p(df["account_tenure_days"].to_numpy(dtype=np.float64)).astype(np.float32),
        "kyc_verified_flag": df["kyc_verified"].to_numpy(dtype=np.float32),
        "kyc_risk_tier_num": risk_tier_num,
        "is_new_device_flag": df["is_new_device"].to_numpy(dtype=np.float32),
        "emulator_or_rooted_flag": df["emulator_or_rooted"].to_numpy(dtype=np.float32),
        "biometric_failed_or_skipped": (1.0 - df["biometric_stepup_passed"].to_numpy(dtype=np.float32)),
        "is_vpn_or_proxy_flag": df["is_vpn_or_proxy"].to_numpy(dtype=np.float32),
        "geo_velocity_log_kmh": np.log1p(df["geo_velocity_kmh"].to_numpy(dtype=np.float64)).astype(np.float32),
        "ip_device_country_mismatch": ip_dev_mismatch,
        "ip_kyc_country_mismatch": ip_kyc_mismatch,
        "failed_login_attempts_24h": df["failed_login_attempts_24h"].to_numpy(dtype=np.float32),
        "password_reset_24h_flag": df["password_reset_within_24h"].to_numpy(dtype=np.float32),
        "new_beneficiary_risk_score": new_ben_score.astype(np.float32),
        "cnp_card_anomaly_score": cnp_score.astype(np.float32),
    }
    return pd.DataFrame(feat_dict, columns=list(BEHAVIORAL_FEATURE_NAMES))


class BehaviourProfiler:
    """Agent 1: Stateless deterministic behavioral telemetry profiler (<10 ms SLA)."""

    def profile(self, payload: MultiTypologyAlertPayload) -> BehavioralDeviationVector:
        """Compute the 24-feature behavioral deviation vector with timing."""
        t0 = time.perf_counter()
        feats = _compute_single_vector_dict(payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return BehavioralDeviationVector(
            case_id=payload.case_id,
            latency_ms=elapsed_ms,
            **feats,
        )
