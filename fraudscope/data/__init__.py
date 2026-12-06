"""Phase 2: Benchmark PaySim (6.36M) and 15,000-case Multi-Typology Synthetic Corpus."""

from fraudscope.data.paysim_pipeline import (
    PAYSIM_FEATURE_NAMES,
    load_paysim_splits,
    run_paysim_pipeline,
)
from fraudscope.data.synthetic_generator import (
    generate_precedent_archive,
    generate_synthetic_corpus,
    run_synthetic_pipeline,
)

__all__ = [
    "PAYSIM_FEATURE_NAMES",
    "generate_precedent_archive",
    "generate_synthetic_corpus",
    "load_paysim_splits",
    "run_paysim_pipeline",
    "run_synthetic_pipeline",
]
