"""Phase 2 Entrypoint: Ingest PaySim (6.36M) and generate 15,000-case synthetic corpus."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.config import ensure_directories
from fraudscope.data.paysim_pipeline import run_paysim_pipeline
from fraudscope.data.synthetic_generator import run_synthetic_pipeline
from fraudscope.persistence.audit_ledger import AuditLedger
from fraudscope.persistence.case_store import CaseStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FRAUDSCOPE Phase 2 Data Ingestion")
    parser.add_argument("--skip-paysim", action="store_true", help="Skip PaySim if already processed")
    args = parser.parse_args()

    ensure_directories()
    ledger = AuditLedger()
    case_store = CaseStore()

    if not args.skip_paysim:
        t0 = time.perf_counter()
        print("[Phase 2] Running PaySim 6.36M ingestion & temporal splitting...")
        paysim_summary = run_paysim_pipeline(ledger=ledger)
        print(f"  -> PaySim complete in {time.perf_counter() - t0:.2f}s")
        print(json.dumps(paysim_summary, indent=2))

    t1 = time.perf_counter()
    print("\n[Phase 2] Generating 15,000-case multi-typology corpus & closed precedent archive...")
    synth_summary = run_synthetic_pipeline(case_store=case_store, ledger=ledger)
    print(f"  -> Synthetic corpus complete in {time.perf_counter() - t1:.2f}s")
    print(json.dumps(synth_summary, indent=2))


if __name__ == "__main__":
    main()
