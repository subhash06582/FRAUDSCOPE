"""Unit tests for Phase 1 Pydantic v2 schemas and Gate G1 payload validation."""

from __future__ import annotations

from pathlib import Path

from fraudscope.data.synthetic_generator import generate_synthetic_corpus, row_to_alert_payload_dict
from fraudscope.persistence.audit_ledger import AuditLedger
from fraudscope.profiling.behaviour_profiler import BehaviourProfiler
from fraudscope.schemas.evidence import EvidenceBundle, EvidenceConflictFlag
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


def test_gate_g1_rejection_logs_to_audit_ledger(tmp_path: Path) -> None:
    df = generate_synthetic_corpus(n_cases=5, seed=13)
    raw = row_to_alert_payload_dict(df.iloc[0])
    raw["amount_usd"] = -10.0  # trigger Gate G1 failure
    ledger = AuditLedger(ledger_path=tmp_path / "g1_reject_audit.jsonl")

    res = validate_alert_payload(raw, audit_ledger=ledger)
    assert res.passed is False
    assert res.action == "REJECT_TO_REPAIR_QUEUE"

    events = ledger.read_events()
    assert len(events) == 1
    assert events[0].stage == "GATE_G1_INTAKE"
    assert events[0].action == "REJECT_TO_REPAIR_QUEUE"
    assert events[0].case_id == res.case_id
    valid, count, errs = ledger.verify_chain()
    assert valid is True and count == 1 and errs == []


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


def test_evidence_bundle_g4_dual_path_conflict_contract() -> None:
    bundle = EvidenceBundle(
        case_id="FS-G4-TEST",
        evidence_index=0.65,
        missing_documents=["address_doc_present"],
        conflict_flags=[
            EvidenceConflictFlag(
                rule_id="R_IP_DEV_GEO_MISMATCH",
                severity="HIGH",
                channels_involved=["IP", "DEVICE"],
                description="IP country NGA conflicts with Device country GBR at geo_velocity=2400 km/h",
            )
        ],
        gate_g4_triggered=True,
        routing_state="G4_CONFLICT_HOLD",
        autonomous_routing_allowed=False,
        diagnostic_xai_only=True,
        assigned_escalation_queue="Fraud Operations Lead Conflict Resolution Queue",
    )
    assert bundle.gate_g4_triggered is True
    assert bundle.autonomous_routing_allowed is False
    assert bundle.diagnostic_xai_only is True
    assert bundle.routing_state == "G4_CONFLICT_HOLD"
