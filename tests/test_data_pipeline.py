"""Integration tests verifying Phase 2 PaySim (6.36M) and 15k Synthetic Corpus artifacts."""

from __future__ import annotations

import json

import pandas as pd

from fraudscope.config import PROCESSED_DATA_DIR, SYNTHETIC_DATA_DIR
from fraudscope.persistence.case_store import CaseStore


def test_paysim_temporal_splits_and_no_leakage() -> None:
    summary_path = PROCESSED_DATA_DIR / "paysim" / "paysim_summary.json"
    assert summary_path.exists(), "Run scripts/run_data_pipeline.py first"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["total_rows"] == 6_362_620
    assert summary["total_fraud"] == 8_213
    cutoffs = summary["temporal_cutoffs"]
    assert cutoffs["train_max_step"] < cutoffs["val_min_step"]
    assert cutoffs["val_max_step"] < cutoffs["test_min_step"]


def test_synthetic_15k_corpus_and_duckdb_store() -> None:
    summary_path = SYNTHETIC_DATA_DIR / "synthetic_summary.json"
    assert summary_path.exists(), "Run scripts/run_data_pipeline.py first"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["total_cases"] == 15_000
    assert set(summary["typology_distribution"].keys()) == {
        "LEGIT",
        "ATO",
        "APP",
        "MONEY_MULE",
        "CNP",
    }
    assert summary["seeded_conflicts"] > 0
    assert summary["precedent_archive_rows"] == 3_600

    train_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_train.parquet")
    val_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_val.parquet")
    test_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_test.parquet")
    assert int(train_df["step"].max()) < int(val_df["step"].min())
    assert int(val_df["step"].max()) < int(test_df["step"].min())

    store = CaseStore()
    tables = store.list_tables()
    assert "synthetic_cases" in tables
    assert "precedent_archive" in tables
