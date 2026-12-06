"""Unit tests for Phase 1 Pydantic v2 schemas and Gate G1 payload validation."""

from __future__ import annotations

from fraudscope.data.synthetic_generator import generate_synthetic_corpus, row_to_alert_payload_dict
from fraudscope.profiling.behaviour_profiler import BehaviourProfiler
from fraudscope.schemas.features import BEHAVIORAL_FEATURE_NAMES
from fraudscope.schemas.transaction import validate_alert_payload


def test_gate_g1_valid_payload_passes() -> None:
    df = generate_synthetic_corpus(n_cases=20, seed=7)
    raw = row_to_alert_payload_dict(df.iloc[0])
    res = validate_alert_payload(raw)
    assert res.passed is True
    assert res.action == "PASS_TO_PROFILER"
    assert res.payload is not None
    assert res.errors == []


def test_gate_g1_rejects_malformed_or_missing_fields() -> None:
    df = generate_synthetic_corpus(n_cases=10, seed=7)
    raw = row_to_alert_payload_dict(df.iloc[0])
    raw["amount_usd"] = -50.0  # invalid negative amount
    del raw["kyc"]  # missing mandatory KYC object
    raw["unexpected_extra"] = 123  # extra="forbid"

    res = validate_alert_payload(raw)
    assert res.passed is False
    assert res.action == "REJECT_TO_REPAIR_QUEUE"
    assert res.payload is None
    assert len(res.errors) >= 2


def test_agent1_24_feature_vector_consistency() -> None:
    df = generate_synthetic_corpus(n_cases=15, seed=11)
    profiler = BehaviourProfiler()
    for i in range(5):
        row = df.iloc[i]
        g1 = validate_alert_payload(row_to_alert_payload_dict(row))
        assert g1.payload is not None
        vec = profiler.profile(g1.payload)
        arr = vec.to_numpy()
        assert arr.shape == (24,)
        for idx, fname in enumerate(BEHAVIORAL_FEATURE_NAMES):
            assert abs(float(arr[idx]) - float(row[fname])) < 1e-4
