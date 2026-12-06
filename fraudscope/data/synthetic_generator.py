"""15,000-case Multi-Typology Synthetic Corpus & Closed Precedent Archive (Zero PII)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker

from fraudscope.config import (
    PRECEDENT_ARCHIVE_COUNT,
    RANDOM_SEED,
    SYNTHETIC_CASE_COUNT,
    SYNTHETIC_DATA_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
)
from fraudscope.persistence.audit_ledger import AuditLedger
from fraudscope.persistence.case_store import CaseStore
from fraudscope.profiling.behaviour_profiler import compute_behavioral_features_df
from fraudscope.schemas.transaction import ChannelType, FraudTypology, validate_alert_payload

_COUNTRIES = ("GBR", "USA", "IND", "SGP", "ARE", "DEU", "AUS", "CAN")
_HIGH_RISK_COUNTRIES = ("NGA", "ROU", "BRA", "RUS", "UKR")
_OS_FAMILIES = ("Android", "iOS", "Windows", "macOS", "Linux")

_TYPOLOGY_CHANNELS: dict[str, tuple[str, ...]] = {
    FraudTypology.LEGIT.value: (
        ChannelType.CARD_ECOMMERCE.value,
        ChannelType.MOBILE_APP.value,
        ChannelType.WEB_BANKING.value,
        ChannelType.P2P_WALLET.value,
        ChannelType.WIRE_TRANSFER.value,
    ),
    FraudTypology.ATO.value: (ChannelType.WEB_BANKING.value, ChannelType.MOBILE_APP.value),
    FraudTypology.APP.value: (ChannelType.WIRE_TRANSFER.value, ChannelType.P2P_WALLET.value),
    FraudTypology.MONEY_MULE.value: (ChannelType.P2P_WALLET.value, ChannelType.WIRE_TRANSFER.value),
    FraudTypology.CNP.value: (ChannelType.CARD_ECOMMERCE.value,),
}


def _build_narrative(row: dict[str, Any], sub_pattern: str, rng: np.random.Generator) -> str:
    """Create rich, varied investigation narratives so dense semantic retrieval beats literal keyword matching."""
    typ = row["ground_truth_typology"]
    amt = row["amount_usd"]
    chan = row["channel"]

    if typ == FraudTypology.ATO.value:
        lead = rng.choice(
            [
                "Unauthorized session takeover suspected following credential stuffing sequence",
                "Account compromise detected after rapid authentication reset and unfamiliar endpoint",
                "Post-login hijack pattern identified with anomalous remote access footprint",
            ]
        )
        return (
            f"{lead} on {chan} channel for ${amt:,.2f}. "
            f"Customer recorded {row['failed_login_attempts_24h']} failed sign-in attempts prior to "
            f"device switch ({row['device_country']} endpoint vs {row['ip_country']} IP exit). "
            f"Sub-pattern: {sub_pattern}. Resolution: confirmed account takeover; credentials rotated and funds held."
        )
    if typ == FraudTypology.APP.value:
        lead = rng.choice(
            [
                "Social engineering coercion indicator flagged prior to high-value push payment",
                "Authorized transfer initiated under suspected impersonation scam pressure",
                "Victim-authorized outbound remittance to newly onboarded counterparty following phone contact",
            ]
        )
        return (
            f"{lead} via {chan} totaling ${amt:,.2f}. "
            f"Beneficiary added within the past hour with verified biometric sign-off from customer's primary device. "
            f"Sub-pattern: {sub_pattern}. Resolution: confirmed APP scam; L2 intervention and recipient bank recall issued."
        )
    if typ == FraudTypology.MONEY_MULE.value:
        lead = rng.choice(
            [
                "Rapid pass-through layering and multi-sender fan-in network behavior observed",
                "Structuring and mule-ring disbursement velocity across newly created accounts",
                "High-frequency inbound aggregation followed by immediate outbound dispersal",
            ]
        )
        return (
            f"{lead} on {chan} for ${amt:,.2f}. "
            f"Counterparty received {row['inbound_fan_in_24h']} inbound transfers and shares device graph "
            f"links ({row['shared_device_count']} shared endpoints). Sub-pattern: {sub_pattern}. "
            f"Resolution: confirmed money mule conduit; SAR filed and counterparty cluster escalated."
        )
    if typ == FraudTypology.CNP.value:
        lead = rng.choice(
            [
                "Remote card-not-present checkout anomaly with elevated merchant category risk",
                "Cross-border e-commerce authorization burst after repeated CVV verification failures",
                "High-risk digital merchant billing mismatch without physical card presence",
            ]
        )
        return (
            f"{lead} via {chan} for ${amt:,.2f}. "
            f"Detected {row['cvv_mismatch_count_24h']} CVV mismatches and merchant domicile {row['merchant_country']} "
            f"diverging from cardholder residence {row['declared_country']}. Sub-pattern: {sub_pattern}. "
            f"Resolution: confirmed CNP compromise; virtual PAN reissued and chargeback initiated."
        )

    lead = rng.choice(
        [
            "False-positive alert triggered by temporary travel or seasonal expenditure spike",
            "Legitimate customer activity verified after routine high-ticket checkout check",
            "Benign behavioral deviation cleared via biometric step-up and historical baseline match",
        ]
    )
    return (
        f"{lead} on {chan} for ${amt:,.2f}. "
        f"Tenure {row['account_tenure_days']} days with consistent KYC standing in {row['declared_country']}. "
        f"Sub-pattern: {sub_pattern}. Resolution: false positive cleared; no financial crime indicator."
    )


def generate_synthetic_corpus(
    n_cases: int = SYNTHETIC_CASE_COUNT,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate the 15,000-case multi-typology banking fraud corpus with seeded edge cases."""
    rng = np.random.default_rng(seed)
    fake = Faker()
    Faker.seed(seed)

    # 80% LEGIT false-positive alerts, 20% Fraud split evenly across ATO, APP, MONEY_MULE, CNP
    n_legit = int(round(n_cases * 0.80))
    n_each_fraud = (n_cases - n_legit) // 4
    n_remainder = n_cases - (n_legit + 4 * n_each_fraud)
    labels = (
        [FraudTypology.LEGIT.value] * (n_legit + n_remainder)
        + [FraudTypology.ATO.value] * n_each_fraud
        + [FraudTypology.APP.value] * n_each_fraud
        + [FraudTypology.MONEY_MULE.value] * n_each_fraud
        + [FraudTypology.CNP.value] * n_each_fraud
    )
    rng.shuffle(labels)

    records: list[dict[str, Any]] = []
    # Assign chronological simulation steps 1..720 (30 days)
    steps = np.sort(rng.integers(1, 721, size=n_cases))

    for idx in range(n_cases):
        typ = labels[idx]
        step = int(steps[idx])
        hour_of_day = step % 24
        is_fraud = 0 if typ == FraudTypology.LEGIT.value else 1

        declared_country = str(rng.choice(_COUNTRIES))
        account_tenure = int(rng.integers(180, 3650))
        income_bracket = float(rng.choice([36000, 55000, 85000, 125000, 190000]))
        avg_30d = float(np.clip(rng.lognormal(mean=5.3, sigma=0.75), 40.0, 4500.0))
        std_30d = float(max(avg_30d * rng.uniform(0.25, 0.55), 15.0))
        avg_90d = float(avg_30d * rng.uniform(0.85, 1.15))
        txn_30d = int(rng.integers(10, 90))
        risk_tier = str(rng.choice(["LOW", "MEDIUM", "HIGH"], p=[0.65, 0.25, 0.10]))
        kyc_verified = bool(rng.random() > 0.04)

        channel = str(rng.choice(_TYPOLOGY_CHANNELS[typ]))
        os_family = str(rng.choice(_OS_FAMILIES))
        device_country = declared_country
        ip_country = declared_country
        merchant_country = declared_country

        # Defaults (benign baseline with realistic noise)
        amount_usd = float(np.clip(avg_30d * rng.lognormal(0.2, 0.7), 15.0, 12000.0))
        txn_1h = int(rng.poisson(1.1))
        txn_24h = int(max(txn_1h, rng.poisson(3.2)))
        failed_logins = int(rng.binomial(2, 0.10))
        pw_reset = bool(rng.random() < 0.03)
        payee_changed_1h = bool(rng.random() < 0.05)
        scam_call = bool(rng.random() < 0.01)
        card_present = bool(channel != ChannelType.CARD_ECOMMERCE.value and rng.random() > 0.25)
        cvv_mismatch = int(rng.binomial(1, 0.05))
        mcc_risk = float(np.clip(rng.beta(1.5, 6.0), 0.02, 0.98))

        is_new_device = bool(rng.random() < 0.08)
        emulator = bool(rng.random() < 0.01)
        biometric_ok = bool(rng.random() > 0.08)
        is_vpn = bool(rng.random() < 0.07)
        geo_vel = float(np.clip(rng.exponential(25.0), 0.0, 250.0))

        is_new_ben = bool(rng.random() < 0.12)
        ben_age = int(rng.integers(90, 1800))
        shared_dev = 0
        fan_in = int(rng.poisson(1.0))
        fan_out = int(rng.poisson(1.0))
        sub_pattern = "benign_baseline"

        if typ == FraudTypology.LEGIT.value:
            # Inject realistic false-positive alert triggers (why these legit txns generated alerts)
            fp_mode = rng.random()
            if fp_mode < 0.16:
                sub_pattern = "legitimate_travel_spend"
                ip_country = str(rng.choice(_COUNTRIES))
                device_country = ip_country if rng.random() < 0.7 else declared_country
                merchant_country = ip_country
                geo_vel = float(rng.uniform(350.0, 2200.0))
                is_vpn = bool(rng.random() < 0.35)
                biometric_ok = bool(rng.random() > 0.15)
            elif fp_mode < 0.30:
                sub_pattern = "new_phone_upgrade_login"
                is_new_device = True
                pw_reset = bool(rng.random() < 0.45)
                failed_logins = int(rng.integers(1, 5))
                biometric_ok = bool(rng.random() > 0.25)
                amount_usd = float(np.clip(avg_30d * rng.uniform(1.5, 5.5), 250.0, 18000.0))
            elif fp_mode < 0.42:
                sub_pattern = "high_value_legit_purchase"
                amount_usd = float(rng.uniform(2500.0, 25000.0))
                is_new_ben = bool(rng.random() < 0.55)
                payee_changed_1h = bool(rng.random() < 0.30)
                biometric_ok = True
            elif fp_mode < 0.52:
                sub_pattern = "cross_border_ecommerce_fp"
                channel = ChannelType.CARD_ECOMMERCE.value
                card_present = False
                cvv_mismatch = int(rng.binomial(2, 0.35))
                mcc_risk = float(rng.uniform(0.40, 0.85))
                merchant_country = str(rng.choice(_COUNTRIES))
            elif fp_mode < 0.60:
                sub_pattern = "shared_household_p2p"
                shared_dev = int(rng.binomial(1, 0.45))
                fan_in = int(rng.integers(2, 8))
                fan_out = int(rng.integers(2, 7))
            else:
                sub_pattern = "routine_velocity_alert"

        elif typ == FraudTypology.ATO.value:
            sub_pattern = str(rng.choice(["credential_stuffing", "sim_swap_takeover", "session_hijack"]))
            amount_usd = float(np.clip(avg_30d * rng.uniform(1.8, 12.0), 400.0, 48000.0))
            failed_logins = int(rng.integers(1, 12))
            pw_reset = bool(rng.random() < 0.58)
            is_new_device = bool(rng.random() < 0.72)
            emulator = bool(rng.random() < 0.22)
            biometric_ok = bool(rng.random() < 0.30)
            is_vpn = bool(rng.random() < 0.55)
            geo_vel = float(rng.uniform(120.0, 4200.0))
            ip_country = str(rng.choice(_HIGH_RISK_COUNTRIES + _COUNTRIES))
            if rng.random() < 0.65:
                device_country = declared_country
            txn_1h = int(rng.integers(1, 8))
            txn_24h = int(max(txn_1h, rng.integers(3, 14)))

        elif typ == FraudTypology.APP.value:
            sub_pattern = str(rng.choice(["impersonation_scam", "romance_investment_scam", "invoice_redirection"]))
            amount_usd = float(rng.uniform(1800.0, 85000.0))
            scam_call = bool(rng.random() < 0.58)
            payee_changed_1h = bool(rng.random() < 0.65)
            is_new_ben = bool(rng.random() < 0.85)
            ben_age = int(rng.integers(0, 90))
            is_new_device = bool(rng.random() < 0.20)
            biometric_ok = bool(rng.random() < 0.85)
            is_vpn = bool(rng.random() < 0.15)

        elif typ == FraudTypology.MONEY_MULE.value:
            sub_pattern = str(rng.choice(["fan_in_layering", "shared_device_ring", "rapid_pass_through"]))
            amount_usd = float(rng.uniform(600.0, 28000.0))
            account_tenure = int(rng.integers(5, 360))
            is_new_ben = bool(rng.random() < 0.72)
            ben_age = int(rng.integers(0, 60))
            shared_dev = int(rng.choice([0, 1, 2, 3, 4], p=[0.25, 0.30, 0.25, 0.12, 0.08]))
            fan_in = int(rng.integers(3, 20))
            fan_out = int(rng.integers(2, 18))
            txn_1h = int(rng.integers(2, 10))
            txn_24h = int(max(txn_1h, rng.integers(5, 28)))
            risk_tier = str(rng.choice(["LOW", "MEDIUM", "HIGH"], p=[0.2, 0.4, 0.4]))

        elif typ == FraudTypology.CNP.value:
            sub_pattern = str(rng.choice(["cvv_brute_force", "cross_border_digital_goods", "card_testing_burst"]))
            amount_usd = float(rng.uniform(120.0, 9500.0))
            card_present = False
            cvv_mismatch = int(rng.choice([0, 1, 2, 3, 4, 5], p=[0.22, 0.25, 0.20, 0.15, 0.10, 0.08]))
            mcc_risk = float(rng.uniform(0.42, 0.99))
            merchant_country = str(rng.choice(_HIGH_RISK_COUNTRIES + _COUNTRIES))
            is_vpn = bool(rng.random() < 0.45)
            txn_1h = int(rng.integers(1, 9))
            txn_24h = int(max(txn_1h, rng.integers(3, 16)))

        # Seeded missing KYC docs (~5%) and seeded cross-channel conflicts (~8%)
        addr_doc = bool(rng.random() > 0.05)
        id_doc = bool(rng.random() > 0.04)
        seeded_conflict = False
        if rng.random() < 0.08:
            seeded_conflict = True
            if ip_country == device_country:
                ip_country = "NGA" if device_country != "NGA" else "ROU"
            geo_vel = float(max(geo_vel, rng.uniform(1100.0, 5200.0)))

        # Seeded ambiguous boundary / hybrid cases (~12% of fraud) to exercise Gate G2 (<0.60)
        if is_fraud and rng.random() < 0.12:
            amount_usd = float(avg_30d * rng.uniform(1.0, 2.0))
            failed_logins = min(failed_logins, 2)
            pw_reset = False
            cvv_mismatch = min(cvv_mismatch, 1)
            scam_call = False
            payee_changed_1h = bool(rng.random() < 0.35)
            shared_dev = min(shared_dev, 1)
            fan_in = min(fan_in, 4)

        record = {
            "case_id": f"FS-{step:03d}-{idx:05d}",
            "step": step,
            "channel": channel,
            "amount_usd": round(amount_usd, 2),
            "txn_count_1h": txn_1h,
            "txn_count_24h": txn_24h,
            "txn_count_30d": txn_30d,
            "avg_amount_30d": round(avg_30d, 2),
            "std_amount_30d": round(std_30d, 2),
            "avg_amount_90d": round(avg_90d, 2),
            "hour_of_day": hour_of_day,
            "failed_login_attempts_24h": failed_logins,
            "password_reset_within_24h": pw_reset,
            "payee_changed_within_1h": payee_changed_1h,
            "scam_call_indicator": scam_call,
            "card_present_flag": card_present,
            "cvv_mismatch_count_24h": cvv_mismatch,
            "mcc_risk_score": round(mcc_risk, 4),
            "merchant_country": merchant_country,
            "customer_id": f"CUST-{rng.integers(100000, 999999)}",
            "kyc_verified": kyc_verified,
            "account_tenure_days": account_tenure,
            "declared_country": declared_country,
            "risk_tier": risk_tier,
            "income_bracket_usd": income_bracket,
            "address_doc_present": addr_doc,
            "id_doc_present": id_doc,
            "device_id": f"DEV-{fake.bothify(text='????-####')}",
            "is_new_device": is_new_device,
            "os_family": os_family,
            "device_country": device_country,
            "emulator_or_rooted": emulator,
            "biometric_stepup_passed": biometric_ok,
            "ip_asn": f"AS{int(rng.integers(1000, 64500))}",
            "ip_country": ip_country,
            "is_vpn_or_proxy": is_vpn,
            "geo_velocity_kmh": round(geo_vel, 2),
            "beneficiary_id": f"BEN-{rng.integers(100000, 999999)}",
            "is_new_beneficiary": is_new_ben,
            "beneficiary_account_age_days": ben_age,
            "shared_device_count": shared_dev,
            "inbound_fan_in_24h": fan_in,
            "outbound_fan_out_24h": fan_out,
            "ground_truth_typology": typ,
            "is_fraud": is_fraud,
            "seeded_conflict": seeded_conflict,
            "sub_pattern": sub_pattern,
        }
        record["narrative_summary"] = _build_narrative(record, sub_pattern, rng)
        records.append(record)

    df = pd.DataFrame(records)
    # Attach exact 24-d behavioral deviation features from Agent 1 vectorized engine
    feat_df = compute_behavioral_features_df(df)
    new_cols = [col for col in feat_df.columns if col not in df.columns]
    return pd.concat([df, feat_df[new_cols]], axis=1)


def row_to_alert_payload_dict(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Convert a flat synthetic corpus row into a nested MultiTypologyAlertPayload dict."""
    r = row.to_dict() if isinstance(row, pd.Series) else row
    return {
        "case_id": r["case_id"],
        "step": int(r["step"]),
        "channel": r["channel"],
        "amount_usd": float(r["amount_usd"]),
        "txn_count_1h": int(r["txn_count_1h"]),
        "txn_count_24h": int(r["txn_count_24h"]),
        "txn_count_30d": int(r["txn_count_30d"]),
        "avg_amount_30d": float(r["avg_amount_30d"]),
        "std_amount_30d": float(r["std_amount_30d"]),
        "avg_amount_90d": float(r["avg_amount_90d"]),
        "hour_of_day": int(r["hour_of_day"]),
        "failed_login_attempts_24h": int(r["failed_login_attempts_24h"]),
        "password_reset_within_24h": bool(r["password_reset_within_24h"]),
        "payee_changed_within_1h": bool(r["payee_changed_within_1h"]),
        "scam_call_indicator": bool(r["scam_call_indicator"]),
        "card_present_flag": bool(r["card_present_flag"]),
        "cvv_mismatch_count_24h": int(r["cvv_mismatch_count_24h"]),
        "mcc_risk_score": float(r["mcc_risk_score"]),
        "merchant_country": str(r["merchant_country"]),
        "kyc": {
            "customer_id": str(r["customer_id"]),
            "kyc_verified": bool(r["kyc_verified"]),
            "account_tenure_days": int(r["account_tenure_days"]),
            "declared_country": str(r["declared_country"]),
            "risk_tier": str(r["risk_tier"]),
            "income_bracket_usd": float(r["income_bracket_usd"]),
            "address_doc_present": bool(r["address_doc_present"]),
            "id_doc_present": bool(r["id_doc_present"]),
        },
        "device": {
            "device_id": str(r["device_id"]),
            "is_new_device": bool(r["is_new_device"]),
            "os_family": str(r["os_family"]),
            "device_country": str(r["device_country"]),
            "emulator_or_rooted": bool(r["emulator_or_rooted"]),
            "biometric_stepup_passed": bool(r["biometric_stepup_passed"]),
        },
        "ip": {
            "ip_asn": str(r["ip_asn"]),
            "ip_country": str(r["ip_country"]),
            "is_vpn_or_proxy": bool(r["is_vpn_or_proxy"]),
            "geo_velocity_kmh": float(r["geo_velocity_kmh"]),
        },
        "beneficiary": {
            "beneficiary_id": str(r["beneficiary_id"]),
            "is_new_beneficiary": bool(r["is_new_beneficiary"]),
            "beneficiary_account_age_days": int(r["beneficiary_account_age_days"]),
            "shared_device_count": int(r["shared_device_count"]),
            "inbound_fan_in_24h": int(r["inbound_fan_in_24h"]),
            "outbound_fan_out_24h": int(r["outbound_fan_out_24h"]),
        },
        "ground_truth_typology": str(r["ground_truth_typology"]),
        "is_fraud": int(r["is_fraud"]),
        "seeded_conflict": bool(r["seeded_conflict"]),
    }


def generate_precedent_archive(
    train_df: pd.DataFrame,
    archive_size: int = PRECEDENT_ARCHIVE_COUNT,
    seed: int = RANDOM_SEED + 1,
) -> pd.DataFrame:
    """Create the closed historical investigation case archive strictly from the train split (zero leakage)."""
    rng = np.random.default_rng(seed)
    # Sample stratified across typologies so closed precedent archive covers all 5 classes richly
    parts: list[pd.DataFrame] = []
    per_fraud = min(500, archive_size // 6)
    for typ in (
        FraudTypology.ATO.value,
        FraudTypology.APP.value,
        FraudTypology.MONEY_MULE.value,
        FraudTypology.CNP.value,
    ):
        sub = train_df[train_df["ground_truth_typology"] == typ]
        n_take = min(per_fraud, len(sub))
        parts.append(sub.sample(n=n_take, random_state=int(rng.integers(0, 10000))))

    taken_fraud = sum(len(p) for p in parts)
    legit_sub = train_df[train_df["ground_truth_typology"] == FraudTypology.LEGIT.value]
    n_legit = min(archive_size - taken_fraud, len(legit_sub))
    parts.append(legit_sub.sample(n=n_legit, random_state=seed))

    archive = pd.concat(parts, ignore_index=True)
    archive["resolution"] = np.where(
        archive["is_fraud"] == 1,
        "CONFIRMED_FRAUD_SAR_FILED",
        "FALSE_POSITIVE_CLEARED",
    )
    return archive[
        [
            "case_id",
            "step",
            "ground_truth_typology",
            "channel",
            "amount_usd",
            "is_fraud",
            "resolution",
            "sub_pattern",
            "narrative_summary",
        ]
    ].rename(columns={"ground_truth_typology": "typology"})


def run_synthetic_pipeline(
    n_cases: int = SYNTHETIC_CASE_COUNT,
    out_dir: Path | None = None,
    case_store: CaseStore | None = None,
    ledger: AuditLedger | None = None,
) -> dict[str, Any]:
    """Generate 15,000 multi-typology cases, validate via Gate G1, split temporally, and persist."""
    target_dir = out_dir or SYNTHETIC_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_corpus(n_cases=n_cases, seed=RANDOM_SEED)

    # Validate representative Gate G1 sample (and verify 100% pass on clean generated records)
    sample_check = [
        validate_alert_payload(row_to_alert_payload_dict(df.iloc[i])).passed
        for i in range(min(250, len(df)))
    ]
    assert all(sample_check), "Gate G1 validation failed on generated synthetic rows!"

    # Strict temporal split (70% train / 15% val / 15% test) by step
    step_counts = df["step"].value_counts().sort_index()
    cum_frac = step_counts.cumsum() / float(len(df))
    train_max_step = int(cum_frac[cum_frac <= TRAIN_RATIO].index.max())
    val_max_step = int(cum_frac[cum_frac <= (TRAIN_RATIO + VAL_RATIO)].index.max())

    train_df = df[df["step"] <= train_max_step].reset_index(drop=True)
    val_df = df[(df["step"] > train_max_step) & (df["step"] <= val_max_step)].reset_index(drop=True)
    test_df = df[df["step"] > val_max_step].reset_index(drop=True)

    assert int(train_df["step"].max()) < int(val_df["step"].min()), "Synthetic Train/Val overlap!"
    assert int(val_df["step"].max()) < int(test_df["step"].min()), "Synthetic Val/Test overlap!"

    train_df.to_parquet(target_dir / "synthetic_train.parquet", index=False)
    val_df.to_parquet(target_dir / "synthetic_val.parquet", index=False)
    test_df.to_parquet(target_dir / "synthetic_test.parquet", index=False)

    archive_df = generate_precedent_archive(train_df)
    archive_df.to_parquet(target_dir / "precedent_archive.parquet", index=False)

    # Persist into DuckDB relational case store
    store = case_store or CaseStore()
    store.save_dataframe("synthetic_cases", df)
    store.save_dataframe("precedent_archive", archive_df)

    typology_dist = df["ground_truth_typology"].value_counts().to_dict()
    summary = {
        "total_cases": int(len(df)),
        "fraud_cases": int(df["is_fraud"].sum()),
        "fraud_rate": round(float(df["is_fraud"].mean()), 4),
        "seeded_conflicts": int(df["seeded_conflict"].sum()),
        "missing_kyc_docs": int((~df["address_doc_present"] | ~df["id_doc_present"]).sum()),
        "typology_distribution": {str(k): int(v) for k, v in typology_dist.items()},
        "temporal_cutoffs": {
            "train_max_step": train_max_step,
            "val_max_step": val_max_step,
            "test_max_step": int(test_df["step"].max()),
        },
        "splits": {
            "train": {"rows": int(len(train_df)), "fraud": int(train_df["is_fraud"].sum())},
            "val": {"rows": int(len(val_df)), "fraud": int(val_df["is_fraud"].sum())},
            "test": {"rows": int(len(test_df)), "fraud": int(test_df["is_fraud"].sum())},
        },
        "precedent_archive_rows": int(len(archive_df)),
        "duckdb_path": str(store.db_path),
    }
    (target_dir / "synthetic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if ledger is not None:
        ledger.append(
            stage="PHASE2_SYNTHETIC_CORPUS",
            actor="SyntheticGenerator",
            action="GENERATE_15K_AND_PERSIST",
            payload_summary={
                "total_cases": len(df),
                "precedent_archive_rows": len(archive_df),
                "typology_distribution": summary["typology_distribution"],
            },
        )
    return summary
