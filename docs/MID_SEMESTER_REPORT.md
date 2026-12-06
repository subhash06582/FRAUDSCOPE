# BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE, PILANI (WILP)
## S1-26_AIMLCZG628T: Mid-Semester Dissertation Evaluation Report

**Dissertation Title:** FRAUDSCOPE: An Explainable Multi-Agent Framework for Multi-Type Banking Fraud Investigation and Risk-Based Alert Prioritization  
**Student:** Subhash Kumar Mishra (`2024AD05177@wilp.bits-pilani.ac.in`)  
**BITS ID:** `2024AD05177`  
**Degree Program:** M.Tech. in Artificial Intelligence and Machine Learning (AIML)  
**Organization:** HSBC Technology India (HTI), Pune  
**Supervisor:** Manogna Inaganti (Senior Associate Director, Software Engineering)  
**Additional Examiner:** Ashok Kumar Reddy Chintam (Senior Associate Director, Software Engineering)  
**Milestone Covered:** Phases 1–4 (Mid-Semester Review — 25 December 2026 Target)

---

## 1. Executive Summary & Milestone Alignment

This report documents the complete engineering implementation, empirical evaluation, and verification of **FRAUDSCOPE** through **Phase 4 (Mid-Semester Milestone)** as defined in Section 5 (*Plan of Work*) of the approved Dissertation Outline (`2024AD05177.pdf`) and the Abstract Viva (`2024AD05177-VIVA.pptx`).

| Phase | Calendar Window | Approved Deliverables | Implementation Status |
| :--- | :--- | :--- | :--- |
| **Phase 1: Problem Formulation & Review** | 24 Oct – 10 Nov 2026 | Literature survey; define Pydantic v2 schemas; Abstract & Outline | **Completed** (`fraudscope/schemas/`) |
| **Phase 2: Benchmark Data Ingestion** | 11 Nov – 30 Nov 2026 | Preprocess PaySim (6.36M rows); temporal splits; 15k multi-typology corpus | **Completed** (`fraudscope/data/`, DuckDB) |
| **Phase 3: Model Training & Retrieval** | 01 Dec – 20 Dec 2026 | Train & calibrate LightGBM, RF, LR; TreeSHAP module; ChromaDB + MiniLM index | **Completed** (`fraudscope/models/`, `xai/`, `retrieval/`) |
| **Phase 4: Mid-Semester Review** | 21 Dec – 25 Dec 2026 | Mid-Semester Evaluation Report; demonstrate ML, SHAP & retrieval pipeline | **Completed** (`scripts/run_midsem_demo.py`, `midsem_app.py`, `pytest`) |
| **Phases 5–7 (Post-Mid-Semester)** | 26 Dec 2026 – 05 Mar 2027 | Full LangGraph DAG, 6 runtime HITL gates, Ollama Llama-3.2-3B async drafting, 6-panel UI, 4-way ablations (CWU@K), final thesis | **Scheduled Post-Mid-Semester** |

**Data Boundary Compliance:** Zero HSBC proprietary customer, account, transaction, or internal telemetry data is accessed, stored, or processed. All experiments run 100% locally using the public PaySim corpus and an independently generated synthetic dataset (`Faker` / `NumPy`).

---

## 2. Phase 1: Pydantic v2 Data Contracts & Gate G1 Validation

All inter-agent data contracts are enforced using strict Pydantic v2 models (`ConfigDict(extra="forbid")`) in `fraudscope/schemas/`:

- **Input & Gate G1 Validation (`transaction.py`):** `PaySimTransaction`, `KYCProfile`, `DeviceTelemetry`, `IPTelemetry`, `BeneficiaryLink`, `MultiTypologyAlertPayload`, and `validate_alert_payload()` (deterministic Gate G1 validation routing malformed payloads to `REJECT_TO_REPAIR_QUEUE`).
- **Behavioral Feature Contract (`features.py`):** `BehavioralDeviationVector` defining the exact 24-feature standardized behavioral deviation vector emitted by Agent 1 (`BEHAVIORAL_FEATURE_NAMES`).
- **Typology Prediction (`prediction.py`):** `TypologyPrediction` encapsulating calibrated fraud probability (`calibrated_p_fraud`), multi-class typology probabilities (`LEGIT`, `ATO`, `APP`, `MONEY_MULE`, `CNP`), confidence margin, and Gate G2 check (`top_class_confidence < 0.60`).
- **Retrieval & XAI Contracts (`retrieval.py`, `explanation.py`, `evidence.py`, `audit.py`):** `HistoricalCaseDocument`, `RetrievalResult` (Gate G3 `< 0.50`), `TreeShapExplanation`, `EvidenceBundle`, and `AuditEvent` (SHA-256 hash-chained).

---

## 3. Phase 2: Benchmark Data Ingestion & Temporal Partitioning

### 3.1 PaySim Mobile Money Corpus (6,362,620 Transactions)
Processed via `fraudscope/data/paysim_pipeline.py` from `data/raw/paysim.csv` with 23 leakage-free features (including strictly causal past-only `orig_prior_txn_count` and `orig_prior_amount_ratio` computed in chronological `step` order) and strict temporal partitioning (`max(train.step) < min(val.step)` and `max(val.step) < min(test.step)`):

| Split | Step Range | Row Count | Share | Fraud Count | Fraud Rate |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Train** | `1 – 322` | 4,433,703 | 69.68% | 3,633 | 0.0819% |
| **Validation** | `323 – 377` | 973,173 | 15.30% | 570 | 0.0586% |
| **Test** | `378 – 743` | 955,744 | 15.02% | 4,010 | 0.4196% |
| **Total** | `1 – 743` | **6,362,620** | **100.00%** | **8,213** | **0.1291%** |

### 3.2 Synthetic Multi-Typology Corpus (15,000 Cases) & Precedent Archive
Generated via `fraudscope/data/synthetic_generator.py` and persisted into Parquet splits and the local **DuckDB** case store (`data/processed/fraudscope_cases.duckdb`):

- **Class Distribution:** `LEGIT`: 12,000 (80.0%), `ATO`: 750 (5.0%), `APP`: 750 (5.0%), `MONEY_MULE`: 750 (5.0%), `CNP`: 750 (5.0%). Total fraud cases: **3,000 (20.0%)**.
- **Seeded Realism & Edge Cases:** 1,229 seeded cross-channel telemetry conflicts (`ip_country != device_country` with elevated `geo_velocity_kmh`), 1,295 missing KYC document cases, overlapping false-positive edge patterns (legitimate travel, new phone upgrades, shared household P2P, cross-border e-commerce), and 12% softened fraud boundary cases.
- **Temporal Splits:** Train (`step <= 506`, 10,490 rows, 2,089 fraud), Validation (`507–616`, 2,258 rows, 452 fraud), Test (`617–720`, 2,252 rows, 459 fraud).
- **Closed Precedent Archive:** 3,600 closed historical investigation cases sampled strictly from the **Train** split (`precedent_archive.parquet`) to guarantee zero test leakage.

---

## 4. Phase 3: Cost-Sensitive ML Classifiers, TreeSHAP XAI & Dense Retrieval

All classifiers were trained under asymmetric misclassification cost (`c_FN = 50.0, c_FP = 1.0` on PaySim; `LEGIT = 1.0, Fraud Typologies = 12.0` on multi-class) and calibrated post-hoc on the validation split via `IsotonicRegression`.

### 4.1 PaySim (6.36M) Temporal Test Results (`artifacts/metrics/paysim_model_comparison.json`)

| Model | Raw PR-AUC | Calibrated PR-AUC | Calibrated F1 | Recall@1% | Recall@5% | Brier Score | ECE | Single-Row Latency (p50 / p95 ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LightGBM (Cost-Sensitive + Calibrated)** | **1.00000** | **0.99950** | **0.99975** | **0.99950** | **0.99950** | **0.000002** | **0.000001** | **0.697 / 0.798 ms** |
| **Random Forest (Baseline)** | 0.99999 | 0.99354 | 0.99662 | 0.99352 | 0.99352 | 0.000028 | 0.000028 | 18.615 / 20.764 ms |
| **Logistic Regression (Baseline)** | 0.91808 | 0.90832 | 0.79605 | 0.96234 | 0.98279 | 0.001294 | 0.001413 | 0.103 / 0.219 ms |

- **Key Observation:** LightGBM achieves near-perfect fraud separation (`99.95%` cost reduction under `50:1` asymmetric loss) at **0.798 ms p95** latency (62× faster than the `< 50 ms` SLA).

### 4.2 15,000-Case Multi-Typology Corpus Test Results (`artifacts/metrics/synthetic_model_comparison.json`)

| Model | Macro-F1 | Weighted-F1 | APP F1 | Binary PR-AUC (Cal.) | Binary F1 (Cal.) | Raw ECE -> Cal. ECE | Gate G2 Esc. Rate | Latency p50 / p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LightGBM (Multi-Class + Calibrated)** | **0.95049** | **0.97773** | **0.81818** | **0.98298** | 0.95259 | `0.01086 -> 0.00601` | 0.62% | **0.723 / 0.779 ms** |
| **Random Forest (Baseline)** | 0.94698 | 0.97601 | 0.81448 | 0.97441 | **0.95290** | `0.05224 -> 0.01200` | 3.42% | 31.073 / 42.013 ms |
| **Logistic Regression (Baseline)** | 0.87742 | 0.93621 | 0.63973 | 0.96444 | 0.90502 | `0.08933 -> 0.01468` | 3.91% | 0.108 / 0.205 ms |

- **Key Observation:** Authorized Push Payment (`APP`) fraud exhibits the lowest F1 across all models (`0.818` for LightGBM vs `0.640` for Logistic Regression) because victims authorize payments from their own verified devices with passed biometrics—confirming why multi-source behavioral context and dense precedent retrieval are operationally necessary. Validation isotonic calibration reduced LightGBM ECE by 44.6% (`0.01086 -> 0.00601`) and Logistic Regression ECE by 83.6% (`0.08933 -> 0.01468`).

### 4.3 Exact TreeSHAP Feature Attribution (`artifacts/metrics/treeshap_benchmark.json`)
Evaluated across 100 test alerts via `shap.TreeExplainer` over `typology_lightgbm`:
- **Latency:** `p50 = 7.186 ms`, `p95 = 7.559 ms`, `mean = 8.032 ms` (well below the `< 150 ms` SLA).
- **Mathematical Exactness:** Maximum Shapley additivity error $|f(x) - (\phi_0 + \sum_i \phi_i)| = 1.38 \times 10^{-14}$.
- **Interactive Visualization:** Plotly waterfall artifact generated at `artifacts/shap/sample_waterfall.html`.

### 4.4 Dense Precedent Retrieval (ChromaDB + MiniLM vs. BM25 — RQ2)
Indexed 3,600 closed historical narratives into persistent **ChromaDB** (`all-MiniLM-L6-v2`, 384-d cosine index) at **8.213 ms/narrative** encoding speed (`~15 ms` target). Evaluated over 200 stratified test queries (`40` per class) using leakage-free structured alert queries (`artifacts/metrics/retrieval_benchmark.json`):

| Configuration | Precision@5 | MRR | Strict Sub-Pattern P@5 | Latency p50 / p95 (ms) | Meets Targets (`P@5 > 0.80`, `MRR > 0.75`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **B1: BM25 Lexical Baseline** | 0.7130 | 0.7154 | 0.2590 | 13.895 / 22.851 | No |
| **B2: MiniLM-L6-v2 Unfiltered** | 0.6800 | 0.6893 | 0.2680 | 12.941 / 19.897 | No |
| **B3: Agent 3 (MiniLM + Predicted Typology Filter)** | **0.9400** | **0.9400** | **0.3370** | **24.462 / 28.715** | **Yes** |

- **RQ2 Empirical Finding:** Neither lexical BM25 (`0.713`) nor unfiltered dense embeddings (`0.680`) alone reach the `0.80` Precision@5 target due to shared channel vocabulary across typologies. Combining **Agent 2's predicted typology metadata filter with `all-MiniLM-L6-v2` dense cosine retrieval** achieves **0.940 Precision@5** and **0.940 MRR** at **28.72 ms p95** latency (6.2× faster than the `< 180 ms` SLA).

---

## 5. Phase 4: End-to-End Mid-Semester Pipeline, Audit Ledger & Verification

### 5.1 Decoupled Mid-Semester Latency Profile (50 Test Alerts, `artifacts/metrics/midsem_demo_summary.json`)

| Pipeline Stage | p50 (ms) | p95 (ms) | Target SLA | Status |
| :--- | ---: | ---: | ---: | :---: |
| Agent 1: Behaviour Profiler (24-d vector) | 0.023 | 0.026 | `< 10 ms` | Pass |
| Agent 2: Cost-Sensitive LightGBM Classifier | 1.555 | 1.817 | `< 50 ms` | Pass |
| Agent 5 (XAI): Exact TreeSHAP Attribution | 9.476 | 9.896 | `< 150 ms` | Pass |
| Agent 3: ChromaDB + MiniLM Retrieval | 24.374 | 27.164 | `< 180 ms` | Pass |
| **Total Mid-Semester Pipeline** | **35.313** | **38.774** | **Sub-second** | **Pass** |

### 5.2 Cryptographic Audit Trail & Automated Test Verification
- **SHA-256 Audit Ledger:** `scripts/verify_audit_chain.py` verified **12 chained events** (`Chain Valid: True`) in `artifacts/audit/fraudscope_audit_ledger.jsonl`.
- **Streamlit Workbench Verification:** `streamlit run fraudscope/demo/midsem_app.py` verified via HTTP live probe (`_stcore/health` and `/` returning HTTP 200) and `streamlit.testing.v1.AppTest` (`tests/test_midsem_app.py`) with zero exceptions.
- **Automated Test Suite:** `pytest tests -v` executed with **11/11 tests passing** in `19.62s` covering Gate G1 schema rejection, 24-d profiler consistency, SHA-256 tamper detection, PaySim/15k temporal split integrity, DuckDB persistence, LightGBM vs. baseline superiority, TreeSHAP additivity, RQ2 retrieval targets, and Streamlit AppTest rendering.

---

## 6. Post-Mid-Semester Roadmap (Phases 5–7)

1. **Phase 5 (26 Dec 2026 – 15 Jan 2027):** Implement deterministic Agent 4 (Cross-Channel Evidence Correlator), Agent 6 (`CWU@K` Alert Prioritiser), full LangGraph `StateGraph` orchestration with checkpointed interruptible memory for all six HITL safety gates (G1–G6), bounded asynchronous Ollama (`Llama-3.2-3B 4-bit`) narrative drafting with 3-retry Pydantic guard + extractive template fallback, and the 6-panel Streamlit investigator console.
2. **Phase 6 (16 Jan – 28 Jan 2027):** Execute full comparative experiments (`CWU@K` vs. raw ML probability ranking under fixed daily budget `K`) and the four-way systematic ablation studies (Ablations A, B, C, and D) plus decomposed latency/throughput stress testing.
3. **Phase 7 (29 Jan – 05 Mar 2027):** Compile final M.Tech. dissertation thesis, incorporate supervisor/examiner feedback, freeze reproducibility artifacts, and defend final viva on 5 March 2027.
