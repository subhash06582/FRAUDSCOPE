"""Central configuration for FRAUDSCOPE (Mid-Semester Milestone)."""

from pathlib import Path

# Project Root & Directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
SHAP_DIR = ARTIFACTS_DIR / "shap"
CHROMA_DIR = ARTIFACTS_DIR / "chromadb"
AUDIT_DIR = ARTIFACTS_DIR / "audit"
DOCS_DIR = PROJECT_ROOT / "docs"

# Reproducibility & Partitioning
RANDOM_SEED: int = 42
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# Dataset Scales (Approved Dissertation Scope)
SYNTHETIC_CASE_COUNT: int = 15_000
PRECEDENT_ARCHIVE_COUNT: int = 3_600
TYPOLOGIES: tuple[str, ...] = ("ATO", "APP", "MONEY_MULE", "CNP")
ALL_CLASSES: tuple[str, ...] = ("LEGIT", "ATO", "APP", "MONEY_MULE", "CNP")

# Cost-Sensitive Learning & Calibration
# c_FN >> c_FP as defined in Dissertation Outline & Viva Dossier
COST_FN_WEIGHT: float = 50.0
COST_FP_WEIGHT: float = 1.0
INVESTIGATION_COST_USD: float = 45.0

# Six HITL Safety Gate Thresholds (Figure 3 / Section 4.3)
GATE_G2_CONFIDENCE_THRESHOLD: float = 0.60
GATE_G3_SIMILARITY_THRESHOLD: float = 0.50
GATE_G5_EXPOSURE_THRESHOLD_USD: float = 10_000.0

# Retrieval & Embeddings (Section 4.4)
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384
CHROMA_COLLECTION_NAME: str = "fraudscope_closed_cases"
RETRIEVAL_TOP_K: int = 5
TARGET_PRECISION_AT_5: float = 0.80
TARGET_MRR: float = 0.75

# Latency SLAs (ms)
SLA_AGENT1_PROFILER_MS: float = 10.0
SLA_AGENT2_CLASSIFIER_MS: float = 50.0
SLA_AGENT3_RETRIEVAL_MS: float = 180.0
SLA_TREESHAP_MS: float = 150.0

# Relational & Audit Paths
CASE_DB_PATH = PROCESSED_DATA_DIR / "fraudscope_cases.duckdb"
AUDIT_LEDGER_PATH = AUDIT_DIR / "fraudscope_audit_ledger.jsonl"


def ensure_directories() -> None:
    """Create all required project data and artifact directories."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SYNTHETIC_DATA_DIR,
        MODELS_DIR,
        METRICS_DIR,
        SHAP_DIR,
        CHROMA_DIR,
        AUDIT_DIR,
        DOCS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
