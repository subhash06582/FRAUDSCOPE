"""Verify integrity of the tamper-evident SHA-256 JSONL audit ledger."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.persistence.audit_ledger import AuditLedger


def main() -> None:
    ledger = AuditLedger()
    valid, count, errors = ledger.verify_chain()
    print(f"Audit Ledger Path : {ledger.ledger_path}")
    print(f"Total Events      : {count}")
    print(f"Chain Valid       : {valid}")
    if errors:
        for err in errors:
            print(f"  ERROR: {err}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
