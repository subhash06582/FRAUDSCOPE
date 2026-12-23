# FRAUDSCOPE

**An Explainable Multi-Agent Framework for Multi-Type Banking Fraud Investigation and Risk-Based Alert Prioritization**

- **Student:** Subhash Kumar Mishra (BITS ID: `2024AD05177`)
- **Course:** `S1-26_AIMLCZG628T` — M.Tech. in AIML Dissertation (BITS Pilani WILP)
- **Supervisor:** Manogna Inaganti | **Additional Examiner:** Ashok Kumar Reddy Chintam
- **Milestone Status:** **Mid-Semester Milestone Complete (Phases 1–4)**

---

## Scope Delivered Up to Mid-Semester (Phases 1–4)

1. **Phase 1 — Pydantic v2 Contracts & Gate G1 Validation** (`fraudscope/schemas/`):
   - Strict Pydantic v2 schemas (`extra="forbid"`) for PaySim records, multi-source alert payloads (KYC, Device, IP, Beneficiary), 24-feature behavioral deviation vectors, typology predictions (Gate G2), precedent matches (Gate G3), TreeSHAP explanations, and SHA-256 hash-chained audit events.
2. **Phase 2 — Benchmark & Synthetic Data Pipelines** (`fraudscope/data/`):
   - **PaySim (6,362,620 transactions)**: Ingested, engineered 23 causal/deterministic features, partitioned strictly chronologically (`70% Train / 15% Val / 15% Test`).
   - **15,000-Case Multi-Typology Corpus**: Covers `LEGIT` (12,000), `ATO` (750), `APP` (750), `MONEY_MULE` (750), and `CNP` (750) with seeded cross-channel telemetry conflicts, missing KYC docs, boundary cases, and a 3,600-case closed historical precedent archive persisted in **DuckDB** (`data/processed/fraudscope_cases.duckdb`).
3. **Phase 3 — Cost-Sensitive ML, TreeSHAP XAI, & ChromaDB Retrieval** (`fraudscope/models/`, `fraudscope/xai/`, `fraudscope/retrieval/`):
   - Trained and validation-calibrated (`IsotonicRegression`) **LightGBM**, **Random Forest**, and **Logistic Regression** baselines under asymmetric loss (`c_FN = 50, c_FP = 1`) across both PaySim 6.36M (including a strictly 15-feature pre-settlement diagnostic ablation) and the 15k multi-typology corpus.
   - Built **TreeSHAP** (`shap.TreeExplainer`) local attribution engine with exact additivity verification and interactive Plotly waterfall visualizations.
   - Built **ChromaDB + `all-MiniLM-L6-v2` (384-d)** persistent vector index with metadata filtering and benchmarked against **BM25 (`BM25Okapi`)** for RQ2.
4. **Phase 4 — Mid-Semester Review, Audit Ledger & Demo** (`scripts/`, `fraudscope/demo/`):
   - Cryptographically hash-chained append-only SHA-256 JSONL audit ledger (`artifacts/audit/fraudscope_audit_ledger.jsonl`) with Gate G1 rejection logging.
   - End-to-end Mid-Semester CLI demonstration, Streamlit demo workbench, automated `pytest` suite (`15/15` passing, `0` flake8 issues), canonical BITS Pilani Mid-Semester Progress Report ([docs/2024AD05177_Mid_Semester_Progress_Report.pdf](docs/2024AD05177_Mid_Semester_Progress_Report.pdf)), and companion Technical / Data / Code Flow Documentation ([docs/TECHNICAL_ARCHITECTURE_AND_FLOWS.md](docs/TECHNICAL_ARCHITECTURE_AND_FLOWS.md) & [docs/FRAUDSCOPE_Technical_Architecture_and_Flows.pdf](docs/FRAUDSCOPE_Technical_Architecture_and_Flows.pdf)).

> **Upcoming Post-Mid-Semester Scope (Phases 5–7):** LangGraph stateful 6-agent DAG orchestration, runtime HITL gates G1–G6, local Ollama (`Llama-3.2-3B`) asynchronous narrative drafting, full 6-panel investigator UI, 4-way ablations (A–D), `CWU@K` optimization benchmarks, and final thesis compilation.

---

## Quickstart & Reproducibility

```powershell
# 0. Install package in editable mode (dependencies via requirements.txt)
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .

# 1. Phase 2: Ingest PaySim (6.36M) + Generate 15,000 Multi-Typology Cases & DuckDB
python scripts/run_data_pipeline.py

# 2. Phase 3a: Train & Calibrate ML Models + Benchmark TreeSHAP
python scripts/run_training_pipeline.py

# 3. Phase 3b: Build ChromaDB Vector Index & Run RQ2 MiniLM vs BM25 Benchmarks
python scripts/run_retrieval_pipeline.py

# 4. Phase 4: Run Mid-Semester End-to-End Pipeline Demo & Verify Audit Ledger
python scripts/run_midsem_demo.py
python scripts/verify_audit_chain.py

# 5. Launch Interactive Mid-Semester Streamlit Workbench
streamlit run fraudscope/demo/midsem_app.py

# 6. Run Test Suite
pytest
```
