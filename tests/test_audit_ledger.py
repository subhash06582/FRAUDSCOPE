"""Unit tests for SHA-256 hash-chained tamper-evident JSONL audit ledger."""

from __future__ import annotations

import json
from pathlib import Path

from fraudscope.persistence.audit_ledger import AuditLedger


def test_audit_ledger_chain_verification_and_tamper_detection(tmp_path: Path) -> None:
    ledger_file = tmp_path / "test_ledger.jsonl"
    ledger = AuditLedger(ledger_path=ledger_file)

    e1 = ledger.append(
        stage="PHASE2",
        actor="TestRunner",
        action="INGEST",
        case_id="FS-001",
        payload_summary={"rows": 100},
    )
    e2 = ledger.append(
        stage="PHASE3",
        actor="TestRunner",
        action="SCORE",
        case_id="FS-001",
        payload_summary={"p_fraud": 0.91},
    )
    assert e2.prev_hash == e1.event_hash

    valid, count, errors = ledger.verify_chain()
    assert valid is True
    assert count == 2
    assert errors == []

    # Tamper with line 1 payload_summary
    lines = ledger_file.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["payload_summary"]["rows"] = 999999
    lines[0] = json.dumps(tampered)
    ledger_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    valid_after, count_after, errors_after = ledger.verify_chain()
    assert valid_after is False
    assert count_after == 2
    assert len(errors_after) >= 1
