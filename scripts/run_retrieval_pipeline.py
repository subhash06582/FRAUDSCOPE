"""Phase 3 Entrypoint: Build ChromaDB Vector Index & Evaluate MiniLM vs BM25 (RQ2)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.config import ensure_directories
from fraudscope.persistence.audit_ledger import AuditLedger
from fraudscope.retrieval.eval_retrieval import evaluate_retrieval_benchmarks


def main() -> None:
    ensure_directories()
    ledger = AuditLedger()
    t0 = time.perf_counter()
    print("[Phase 3.4] Building ChromaDB (all-MiniLM-L6-v2) index & running RQ2 benchmarks...")
    report = evaluate_retrieval_benchmarks(n_queries=200, ledger=ledger)
    print(f"  -> Retrieval pipeline complete in {time.perf_counter() - t0:.2f}s")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
