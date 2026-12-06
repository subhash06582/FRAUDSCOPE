"""Cryptographically hash-chained append-only SHA-256 JSONL audit ledger."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fraudscope.config import AUDIT_LEDGER_PATH
from fraudscope.schemas.audit import AuditEvent

GENESIS_HASH = "0" * 64


def _compute_event_hash(event_body: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hex digest over canonical JSON event body."""
    canonical = json.dumps(event_body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AuditLedger:
    """Append-only SHA-256 hash-chained event ledger for FRAUDSCOPE."""

    def __init__(self, ledger_path: Path | None = None) -> None:
        self.ledger_path = ledger_path or AUDIT_LEDGER_PATH
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def _get_last_hash(self) -> str:
        """Read the hash of the most recent event in the ledger, or GENESIS_HASH."""
        if not self.ledger_path.exists() or self.ledger_path.stat().st_size == 0:
            return GENESIS_HASH
        last_line = ""
        with self.ledger_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    last_line = stripped
        if not last_line:
            return GENESIS_HASH
        record = json.loads(last_line)
        return str(record["event_hash"])

    def append(
        self,
        *,
        stage: str,
        actor: str,
        action: str,
        case_id: str | None = None,
        payload_summary: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Append a cryptographically chained event to the JSONL audit ledger."""
        prev_hash = self._get_last_hash()
        event_body = {
            "event_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "actor": actor,
            "case_id": case_id,
            "action": action,
            "payload_summary": payload_summary or {},
            "prev_hash": prev_hash,
        }
        event_hash = _compute_event_hash(event_body)
        event = AuditEvent(**event_body, event_hash=event_hash)
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")
        return event

    def read_events(self) -> list[AuditEvent]:
        """Load all recorded events from the ledger."""
        if not self.ledger_path.exists():
            return []
        events: list[AuditEvent] = []
        with self.ledger_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    events.append(AuditEvent.model_validate_json(stripped))
        return events

    def verify_chain(self) -> tuple[bool, int, list[str]]:
        """Verify integrity of the entire SHA-256 hash chain."""
        if not self.ledger_path.exists():
            return True, 0, []

        errors: list[str] = []
        expected_prev = GENESIS_HASH
        count = 0

        with self.ledger_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                count += 1
                try:
                    raw = json.loads(stripped)
                    event = AuditEvent.model_validate(raw)
                except Exception as exc:
                    errors.append(f"Line {idx}: invalid schema ({exc})")
                    continue

                if event.prev_hash != expected_prev:
                    errors.append(
                        f"Line {idx} ({event.event_id}): prev_hash mismatch "
                        f"(expected {expected_prev[:12]}..., got {event.prev_hash[:12]}...)"
                    )

                body = {
                    "event_id": event.event_id,
                    "timestamp_utc": event.timestamp_utc,
                    "stage": event.stage,
                    "actor": event.actor,
                    "case_id": event.case_id,
                    "action": event.action,
                    "payload_summary": event.payload_summary,
                    "prev_hash": event.prev_hash,
                }
                recomputed = _compute_event_hash(body)
                if event.event_hash != recomputed:
                    errors.append(
                        f"Line {idx} ({event.event_id}): event_hash tampered "
                        f"(expected {recomputed[:12]}..., got {event.event_hash[:12]}...)"
                    )
                expected_prev = event.event_hash

        return len(errors) == 0, count, errors
