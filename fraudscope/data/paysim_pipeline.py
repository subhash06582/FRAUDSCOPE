"""PaySim (6.36M records) ingestion, causal feature engineering, and 70/15/15 temporal split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudscope.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
)
from fraudscope.persistence.audit_ledger import AuditLedger

PAYSIM_FEATURE_NAMES: tuple[str, ...] = (
    "step",
    "hour_of_day",
    "log_amount",
    "type_transfer",
    "type_cash_out",
    "type_payment",
    "type_cash_in",
    "type_debit",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_diff",
    "dest_balance_diff",
    "orig_balance_error",
    "dest_balance_error",
    "orig_zero_after",
    "orig_drained_ratio",
    "dest_was_zero",
    "amount_to_orig_bal_ratio",
    "is_merchant_dest",
    "orig_prior_txn_count",
    "orig_prior_amount_ratio",
)


def _find_paysim_csv(raw_dir: Path | None = None) -> Path:
    """Locate the PaySim CSV in data/raw or kagglehub cache."""
    base = raw_dir or RAW_DATA_DIR
    local_csv = base / "paysim.csv"
    if local_csv.exists():
        return local_csv
    candidates = list(base.glob("*.csv"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"PaySim CSV not found in {base}. Expected paysim.csv (6.36M rows)."
    )


def engineer_paysim_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leakage-free deterministic and strictly causal PaySim features."""
    # Sort chronologically by step for strictly causal (past-only) per-account history
    df = df.sort_values("step", kind="mergesort").reset_index(drop=True)

    amount = df["amount"].to_numpy(dtype=np.float64)
    old_orig = df["oldbalanceOrg"].to_numpy(dtype=np.float64)
    new_orig = df["newbalanceOrig"].to_numpy(dtype=np.float64)
    old_dest = df["oldbalanceDest"].to_numpy(dtype=np.float64)
    new_dest = df["newbalanceDest"].to_numpy(dtype=np.float64)
    tx_type = df["type"].astype(str)

    # Strictly causal (past-only) per-origin account cumulative stats via shifted cumcount/cumsum
    orig_grp = df.groupby("nameOrig", sort=False)
    prior_cnt = orig_grp.cumcount().to_numpy(dtype=np.float32)
    cum_amt = orig_grp["amount"].cumsum().to_numpy(dtype=np.float64) - amount
    prior_mean_amt = np.where(prior_cnt > 0, cum_amt / np.maximum(prior_cnt, 1.0), amount)
    prior_amt_ratio = np.where(prior_cnt > 0, amount / np.maximum(prior_mean_amt, 1.0), 1.0)

    out = pd.DataFrame(
        {
            "step": df["step"].to_numpy(dtype=np.int32),
            "hour_of_day": (df["step"].to_numpy(dtype=np.int32) % 24).astype(np.int8),
            "log_amount": np.log1p(amount).astype(np.float32),
            "type_transfer": (tx_type == "TRANSFER").to_numpy(dtype=np.float32),
            "type_cash_out": (tx_type == "CASH_OUT").to_numpy(dtype=np.float32),
            "type_payment": (tx_type == "PAYMENT").to_numpy(dtype=np.float32),
            "type_cash_in": (tx_type == "CASH_IN").to_numpy(dtype=np.float32),
            "type_debit": (tx_type == "DEBIT").to_numpy(dtype=np.float32),
            "oldbalanceOrg": old_orig.astype(np.float32),
            "newbalanceOrig": new_orig.astype(np.float32),
            "oldbalanceDest": old_dest.astype(np.float32),
            "newbalanceDest": new_dest.astype(np.float32),
            "orig_balance_diff": (old_orig - new_orig).astype(np.float32),
            "dest_balance_diff": (new_dest - old_dest).astype(np.float32),
            "orig_balance_error": (old_orig - amount - new_orig).astype(np.float32),
            "dest_balance_error": (old_dest + amount - new_dest).astype(np.float32),
            "orig_zero_after": ((new_orig == 0.0) & (old_orig > 0.0)).astype(np.float32),
            "orig_drained_ratio": ((old_orig - new_orig) / (old_orig + 1.0)).astype(np.float32),
            "dest_was_zero": (old_dest == 0.0).astype(np.float32),
            "amount_to_orig_bal_ratio": (amount / (old_orig + 1.0)).astype(np.float32),
            "is_merchant_dest": df["nameDest"].astype(str).str.startswith("M").to_numpy(dtype=np.float32),
            "orig_prior_txn_count": prior_cnt,
            "orig_prior_amount_ratio": prior_amt_ratio.astype(np.float32),
            "amount": amount.astype(np.float32),
            "isFraud": df["isFraud"].to_numpy(dtype=np.int8),
            "isFlaggedFraud": df["isFlaggedFraud"].to_numpy(dtype=np.int8),
        }
    )
    return out


def compute_temporal_cutoffs(steps: pd.Series) -> tuple[int, int]:
    """Find strict chronological step cutoffs approximating 70% / 15% / 15% splits."""
    step_counts = steps.value_counts().sort_index()
    cum_frac = step_counts.cumsum() / float(len(steps))
    train_max_step = int(cum_frac[cum_frac <= TRAIN_RATIO].index.max())
    val_max_step = int(cum_frac[cum_frac <= (TRAIN_RATIO + VAL_RATIO)].index.max())
    return train_max_step, val_max_step


def run_paysim_pipeline(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    ledger: AuditLedger | None = None,
) -> dict[str, Any]:
    """Ingest full 6.36M PaySim CSV, engineer features, apply strict temporal splits, and persist."""
    csv_path = _find_paysim_csv(raw_dir)
    out_dir = processed_dir or (PROCESSED_DATA_DIR / "paysim")
    out_dir.mkdir(parents=True, exist_ok=True)

    dtypes = {
        "step": np.int32,
        "type": "category",
        "amount": np.float64,
        "nameOrig": "string",
        "oldbalanceOrg": np.float64,
        "newbalanceOrig": np.float64,
        "nameDest": "string",
        "oldbalanceDest": np.float64,
        "newbalanceDest": np.float64,
        "isFraud": np.int8,
        "isFlaggedFraud": np.int8,
    }
    raw_df = pd.read_csv(csv_path, dtype=dtypes)
    total_rows = int(len(raw_df))
    total_fraud = int(raw_df["isFraud"].sum())

    feat_df = engineer_paysim_features(raw_df)
    del raw_df

    train_max_step, val_max_step = compute_temporal_cutoffs(feat_df["step"])
    train_df = feat_df[feat_df["step"] <= train_max_step].reset_index(drop=True)
    val_df = feat_df[(feat_df["step"] > train_max_step) & (feat_df["step"] <= val_max_step)].reset_index(drop=True)
    test_df = feat_df[feat_df["step"] > val_max_step].reset_index(drop=True)

    # Verify zero temporal leakage across splits
    assert int(train_df["step"].max()) < int(val_df["step"].min()), "Train/Val temporal overlap!"
    assert int(val_df["step"].max()) < int(test_df["step"].min()), "Val/Test temporal overlap!"

    train_path = out_dir / "paysim_train.parquet"
    val_path = out_dir / "paysim_val.parquet"
    test_path = out_dir / "paysim_test.parquet"

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)

    summary = {
        "source_csv": str(csv_path),
        "total_rows": total_rows,
        "total_fraud": total_fraud,
        "overall_fraud_rate": round(total_fraud / max(total_rows, 1), 6),
        "temporal_cutoffs": {
            "train_max_step": train_max_step,
            "val_min_step": int(val_df["step"].min()),
            "val_max_step": val_max_step,
            "test_min_step": int(test_df["step"].min()),
            "test_max_step": int(test_df["step"].max()),
        },
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "share": round(len(train_df) / total_rows, 4),
                "fraud_count": int(train_df["isFraud"].sum()),
                "fraud_rate": round(float(train_df["isFraud"].mean()), 6),
            },
            "val": {
                "rows": int(len(val_df)),
                "share": round(len(val_df) / total_rows, 4),
                "fraud_count": int(val_df["isFraud"].sum()),
                "fraud_rate": round(float(val_df["isFraud"].mean()), 6),
            },
            "test": {
                "rows": int(len(test_df)),
                "share": round(len(test_df) / total_rows, 4),
                "fraud_count": int(test_df["isFraud"].sum()),
                "fraud_rate": round(float(test_df["isFraud"].mean()), 6),
            },
        },
        "feature_count": len(PAYSIM_FEATURE_NAMES),
        "feature_names": list(PAYSIM_FEATURE_NAMES),
    }

    summary_path = out_dir / "paysim_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if ledger is not None:
        ledger.append(
            stage="PHASE2_DATA_INGESTION",
            actor="PaySimPipeline",
            action="INGEST_AND_TEMPORAL_SPLIT",
            payload_summary={
                "total_rows": total_rows,
                "total_fraud": total_fraud,
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "test_rows": len(test_df),
            },
        )
    return summary


def load_paysim_splits(
    processed_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load preprocessed PaySim train/val/test temporal splits."""
    base = processed_dir or (PROCESSED_DATA_DIR / "paysim")
    return (
        pd.read_parquet(base / "paysim_train.parquet"),
        pd.read_parquet(base / "paysim_val.parquet"),
        pd.read_parquet(base / "paysim_test.parquet"),
    )
