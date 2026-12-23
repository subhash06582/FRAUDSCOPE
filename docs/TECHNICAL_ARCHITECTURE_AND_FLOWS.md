# FRAUDSCOPE — Technical Architecture, Data Flow & Code Flow Documentation

**Project:** FRAUDSCOPE: An Explainable Multi-Agent Framework for Multi-Type Banking Fraud Investigation and Risk-Based Alert Prioritization  
**Author:** Subhash Kumar Mishra (`2024AD05177`) | **Course:** `S1-26_AIMLCZG628T` (M.Tech. AIML, BITS Pilani WILP)  
**Scope Documented:** Mid-Semester Implementation (Phases 1–4 Complete & Verified) + Phase 5–6 Extension Interfaces  
**Data Boundary:** 100% offline/on-premises using public PaySim (6.36M rows) and independently generated synthetic data (15,000 cases). Zero HSBC customer or internal telemetry data.

---

## 1. High-Level System Architecture (Four-Tier Decoupled Design)

FRAUDSCOPE separates user presentation, stateful multi-agent orchestration, statistical/XAI/retrieval intelligence, and tamper-evident persistence into four decoupled tiers so that sub-second analytical scoring (`~43 ms` p50) is never blocked by generative text drafting.

```mermaid
flowchart TB
    subgraph T1["Tier 1: Presentation & Intake Boundary"]
        UI["Streamlit Workbench<br/>fraudscope/demo/midsem_app.py"]
        IN["Incoming Alert / Benchmark Telemetry<br/>PaySim 6.36M + 15k Multi-Typology"]
        G1["Schema Gatekeeper — Gate G1<br/>Pydantic v2 extra='forbid'<br/>(Pre-Graph Boundary, Not an Agent)"]
        IN --> G1
    end

    subgraph T2["Tier 2: Six-Agent Investigation Pipeline (LangGraph StateGraph in Phase 5)"]
        A1["Agent 1: Behaviour Profiler<br/>24-d Deviation Vector (~0.02 ms)"]
        A2["Agent 2: Typology Analyst<br/>Calibrated LightGBM (~1.5 ms)<br/>Gate G2: conf < 0.60"]
        A3["Agent 3: Historical Case Retriever<br/>ChromaDB + MiniLM-L6-v2 (~25 ms)<br/>Gate G3: sim < 0.50"]
        A4["Agent 4: Evidence Correlator (Phase 5)<br/>Cross-Channel Rules + Completeness [0,1]<br/>Gate G4: G4_CONFLICT_HOLD"]
        A5["Agent 5: Risk & Explanation<br/>Sync TreeSHAP (~9 ms) +<br/>Async Ollama Llama-3.2-3B (Phase 5)"]
        A6["Agent 6: Alert Prioritiser (Phase 5)<br/>CWU@K Utility Ranker<br/>Gates G5 (>$10k) & G6 (SAR/Closure)"]
        A1 --> A2 --> A3 --> A4 --> A5 --> A6
    end

    subgraph T4["Tier 4: On-Premises Persistence & Cryptographic Audit"]
        DB[("DuckDB Case Store<br/>fraudscope_cases.duckdb<br/>15k Cases + 3.6k Archive")]
        VDB[("ChromaDB Vector Index<br/>artifacts/chromadb/<br/>3,600 x 384-d Cosine")]
        REG[("Model & Artifact Registry<br/>artifacts/models/*.joblib")]
        AUD[("SHA-256 Audit Ledger<br/>artifacts/audit/*.jsonl")]
    end

    G1 -->|"Valid Payload"| A1
    G1 -.->|"Invalid Payload"| REPAIR["Ingestion Repair Queue"]
    A2 -.-> REG
    A3 -.-> VDB
    A5 -.-> REG
    UI <--> DB
    UI <--> VDB
    UI <--> AUD
    G1 -.-> AUD
    A6 -.-> AUD
```

### Canonical Component Boundary (5 vs. 6 Agents Reconciliation)
- **Tier 1 Intake (`Gate G1`):** Deterministic Pydantic v2 validator (`validate_alert_payload`) acting as a pre-graph boundary guard, **not** an agent node.
- **Tier 2 Agents (`Agents 1–6`):** Exactly **6 specialized agent nodes** composed of **5 deterministic/tabular-ML engines** (`Agent 1`, `Agent 2`, `Agent 3`, `Agent 4`, `Agent 6`, plus `Agent 5`'s synchronous TreeSHAP) and **1 single shared bounded local LLM** (`Ollama Llama-3.2-3B 4-bit`) invoked exclusively inside `Agent 5` asynchronously for strictly non-decisional narrative drafting.

---

## 2. Technical Flow (End-to-End Inference & Six-Gate HITL Control)

The diagram below traces the exact technical control path of a single banking alert, including all six Human-in-the-Loop (HITL) safety gates (`G1`–`G6`) and Gate G4's dual-path conflict routing.

```mermaid
flowchart TD
    START(["Incoming Raw Alert JSON / Row"]) --> G1{"Gate G1: Pydantic v2<br/>validate_alert_payload()"}
    G1 -->|"ValidationError"| REJ["REJECT_TO_REPAIR_QUEUE<br/>Log schema error to AuditLedger"]
    G1 -->|"PASS_TO_PROFILER"| A1["Agent 1: BehaviourProfiler.profile()<br/>Computes 24-d BehavioralDeviationVector"]

    A1 --> A2["Agent 2: TypologyClassifierAgent.predict()<br/>LightGBM softmax + Isotonic calibrated_p_fraud"]
    A2 --> G2{"Gate G2:<br/>top_class_confidence < 0.60?"}
    G2 -->|"Yes"| G2FLAG["predicted_typology = UNCLASSIFIED<br/>Tag: 'Unclassified - Multi-Type Alert'<br/>(Senior Analyst Escalation)"]
    G2 -->|"No"| G2OK["Typed: LEGIT | ATO | APP | MONEY_MULE | CNP"]

    G2FLAG --> A3["Agent 3: DensePrecedentRetriever.retrieve()<br/>all-MiniLM-L6-v2 (384-d) + ChromaDB Cosine Search"]
    G2OK --> A3

    A3 --> G3{"Gate G3:<br/>max_sim_score < 0.50?"}
    G3 -->|"Yes"| G3FLAG["Attach disclaimer: 'Low-Precedent Support'"]
    G3 -->|"No"| G3OK["Verified Top-5 Historical Precedents"]

    G3FLAG --> A4["Agent 4: Evidence Correlator (Phase 5)<br/>Schema: fraudscope/schemas/evidence.py"]
    G3OK --> A4

    A4 --> G4{"Gate G4:<br/>len(conflict_flags) > 0?"}
    G4 -->|"Yes (Conflict)"| G4HOLD["routing_state = 'G4_CONFLICT_HOLD'<br/>autonomous_routing_allowed = False<br/>diagnostic_xai_only = True"]
    G4HOLD --> A5DIAG["Agent 5 (Read-Only Diagnostic Mode)<br/>TreeSHAP + '[G4 CONFLICT HOLD]' Note"]
    A5DIAG --> A6ESC["Agent 6 Bypasses Auto-Triage<br/>Pins to 'Fraud Operations Lead Conflict Resolution Queue'"]

    G4 -->|"No (Consistent)"| A5["Agent 5: TreeShapExplainerAgent.explain_vector()<br/>Sync TreeSHAP (~9 ms) + Async Ollama Draft (Phase 5)"]
    A5 --> A6["Agent 6: CWU@K Prioritiser (Phase 5)<br/>Score = f(P_fraud * Exposure * Evidence + Precedent)"]

    A6 --> G5{"Gate G5 (Phase 5):<br/>Freeze Recommended > $10,000?"}
    G5 -->|"Yes"| L2["Hard-Stop: Queue in L2 Manager Backlog<br/>ZERO AUTONOMOUS FREEZE"]
    G5 -->|"No"| G6{"Gate G6 (Phase 5):<br/>SAR Filing / Case Closure?"}
    L2 --> G6
    G6 -->|"Mandatory"| SIGN["Accredited Investigator Sign-Off<br/>Append to SHA-256 AuditLedger"]
```

### Six-Gate HITL Threshold & Implementation Matrix

| Gate | Source Module | Trigger Condition | Action / Safe Default | Status |
| :---: | :--- | :--- | :--- | :--- |
| **G1** | `fraudscope/schemas/transaction.py` | Missing/invalid fields or extra keys | `REJECT_TO_REPAIR_QUEUE`; halt inference | **Implemented & Tested** |
| **G2** | `fraudscope/models/predictor.py` | `top_class_confidence < 0.60` | Tag `Unclassified - Multi-Type Alert` | **Implemented & Tested** |
| **G3** | `fraudscope/retrieval/dense_retriever.py` | `max_sim_score < 0.50` | Attach `Low-Precedent Support` disclaimer | **Implemented & Tested** |
| **G4** | `fraudscope/schemas/evidence.py` | `len(conflict_flags) > 0` | `G4_CONFLICT_HOLD`; read-only XAI; pin to Fraud Ops Lead Queue | **Contract Tested** (Heuristics Phase 5) |
| **G5** | `fraudscope/config.py` (`$10,000`) | Freeze proposed with exposure `> $10,000` | Mandatory L2 Manager sign-off (**No Auto-Freeze**) | **Scheduled Phase 5** |
| **G6** | `fraudscope/persistence/audit_ledger.py` | SAR filing or formal closure | Accredited Investigator sign-off + SHA-256 hash chain | **Ledger Ready** (UI Flow Phase 5) |

---

## 3. Data Flow (Ingestion, Leakage-Free Splits, Training & Persistence Lineage)

Every dataset follows a strict chronological partitioning invariant (`max(train.step) < min(val.step)` and `max(val.step) < min(test.step)`), ensuring zero temporal leakage across feature engineering, calibration, and precedent indexing.

```mermaid
flowchart LR
    subgraph PAYSIM["Track A: PaySim 6.36M Benchmark Pipeline"]
        PRAW["data/raw/paysim.csv<br/>6,362,620 rows | 8,213 frauds (0.1291%)"]
        PFEAT["engineer_paysim_features()<br/>Sort by step; 23 causal/deterministic features"]
        PSPLIT["Temporal Cutoffs (70/15/15)<br/>Train: step 1–322 (4,433,703)<br/>Val: step 323–377 (973,173)<br/>Test: step 378–743 (955,744)"]
        PPARQ["data/processed/paysim/<br/>paysim_train/val/test.parquet<br/>paysim_summary.json"]
        PMOD["train_paysim_models()<br/>50:1 Asymmetric Loss + Val Isotonic<br/>LightGBM, RF, LR"]
        PRAW --> PFEAT --> PSPLIT --> PPARQ --> PMOD
    end

    subgraph SYNTH["Track B: 15,000-Case Multi-Typology Corpus"]
        SGEN["generate_synthetic_corpus()<br/>12,000 LEGIT + 750 each ATO/APP/MULE/CNP<br/>1,229 conflicts | 1,295 missing KYC"]
        SG1["Gate G1 Validation +<br/>24-d Vectorized Profiler"]
        SSPLIT["Temporal Cutoffs (70/15/15)<br/>Train: step <= 506 (10,490)<br/>Val: step 507–616 (2,258)<br/>Test: step 617–720 (2,252)"]
        SPARQ["data/synthetic/<br/>synthetic_train/val/test.parquet<br/>synthetic_summary.json"]
        SARCH["generate_precedent_archive()<br/>3,600 Closed Cases (STRICTLY Train-Only)"]
        SMOD["train_synthetic_typology_models()<br/>12:1 Multi-Class Loss + Val Isotonic<br/>LightGBM, RF, LR"]
        SGEN --> SG1 --> SSPLIT --> SPARQ
        SSPLIT --> SARCH
        SPARQ --> SMOD
    end

    subgraph STORES["Persisted Artifacts & Databases"]
        DUCK[("DuckDB: fraudscope_cases.duckdb<br/>synthetic_cases (15,000)<br/>precedent_archive (3,600)")]
        CHROMA[("ChromaDB: artifacts/chromadb/<br/>fraudscope_closed_cases (3,600 x 384-d)")]
        MODELS[("Model Registry: artifacts/models/<br/>6 .joblib bundles + _meta.json")]
        METRICS[("Metrics & XAI: artifacts/metrics/ & shap/<br/>JSON benchmarks + sample_waterfall.html")]
        AUDIT[("Audit Ledger: artifacts/audit/<br/>fraudscope_audit_ledger.jsonl (SHA-256)")]
    end

    SPARQ --> DUCK
    SARCH --> DUCK
    SARCH -->|"all-MiniLM-L6-v2"| CHROMA
    PMOD --> MODELS
    SMOD --> MODELS
    PMOD --> METRICS
    SMOD --> METRICS
    PMOD -.-> AUDIT
    SMOD -.-> AUDIT
```

### Data Artifact Inventory

| Artifact Path | Contents | Verified Scale |
| :--- | :--- | :--- |
| `data/raw/paysim.csv` | Raw PaySim mobile money simulation CSV | `6,362,620` rows (`493.5 MB`) |
| `data/processed/paysim/paysim_{train,val,test}.parquet` | 23 engineered causal features + `amount`, `isFraud`, `isFlaggedFraud` | `4,433,703` / `973,173` / `955,744` |
| `data/synthetic/synthetic_{train,val,test}.parquet` | Raw multi-channel telemetry + narratives + 24 behavioral features | `10,490` / `2,258` / `2,252` |
| `data/synthetic/precedent_archive.parquet` | Closed historical case summaries (strictly Train-only, zero leakage) | `3,600` rows |
| `data/processed/fraudscope_cases.duckdb` | Relational tables `synthetic_cases` & `precedent_archive` | `15,000` + `3,600` rows |
| `artifacts/chromadb/` | Persistent HNSW cosine index `fraudscope_closed_cases` (384-d) | `3,600` vectors |
| `artifacts/models/*.joblib` | 6 calibrated model bundles (`paysim_*`, `typology_*`) + `_meta.json` | 6 models + calibrators |
| `artifacts/metrics/*.json` | Empirical benchmarks (PaySim, 15k, TreeSHAP, RQ2 Retrieval, 50-case Demo) | 5 JSON reports |
| `artifacts/shap/sample_waterfall.html` | Interactive Plotly TreeSHAP waterfall plot | Verified fraud alert |
| `artifacts/audit/fraudscope_audit_ledger.jsonl` | Cryptographically hash-chained append-only event log | `14` verified events (`Chain Valid: True`) |

---

## 4. Code Flow (Entrypoints, Call Graph & Module Execution Trace)

### 4.1 End-to-End Pipeline & CLI Orchestration

```mermaid
flowchart TD
    S1["1. scripts/run_data_pipeline.py"] --> P1["paysim_pipeline.run_paysim_pipeline()"]
    S1 --> P2["synthetic_generator.run_synthetic_pipeline()"]
    P2 --> CS["CaseStore.save_dataframe() -> DuckDB"]

    S2["2. scripts/run_training_pipeline.py"] --> M1["trainer.train_paysim_models()"]
    S2 --> M2["trainer.train_synthetic_typology_models()"]
    S2 --> X1["TreeShapExplainerAgent + benchmark_treeshap_latency()"]
    M1 --> MR["ModelRegistry.save_bundle()"]
    M2 --> MR

    S3["3. scripts/run_retrieval_pipeline.py"] --> R1["eval_retrieval.evaluate_retrieval_benchmarks()"]
    R1 --> DR["DensePrecedentRetriever.build_index() -> ChromaDB"]
    R1 --> BM["BM25PrecedentRetriever -> BM25Okapi"]
    R1 --> A12["BehaviourProfiler + TypologyClassifierAgent (Leakage-Free Filter)"]

    S4["4. scripts/run_midsem_demo.py"] --> D1["validate_alert_payload() -> BehaviourProfiler -> TypologyClassifierAgent -> TreeShapExplainerAgent -> DensePrecedentRetriever"]

    S5["5. fraudscope/demo/midsem_app.py (Streamlit UI)"] --> D1
    S5 --> AL["AuditLedger.verify_chain()"]

    S6["6. scripts/verify_audit_chain.py"] --> AL
```

### 4.2 Per-Alert Call Trace (Live Inference Path in `run_midsem_demo.py` & `midsem_app.py`)

When an alert is selected in `fraudscope/demo/midsem_app.py` (or iterated in `scripts/run_midsem_demo.py`), execution flows synchronously through these exact functions:

1. **Row Conversion:** `fraudscope.data.synthetic_generator.row_to_alert_payload_dict(row)` converts a flat Parquet/DuckDB row into the nested dict expected by Gate G1 (`kyc`, `device`, `ip`, `beneficiary`).
2. **Gate G1 Validation:** `fraudscope.schemas.transaction.validate_alert_payload(raw_payload)` runs `MultiTypologyAlertPayload.model_validate(raw_payload)` (`extra="forbid"`). Returns `GateG1ValidationResult(passed=True, action="PASS_TO_PROFILER")` or rejects to `"REJECT_TO_REPAIR_QUEUE"`.
3. **Agent 1 Profiling:** `BehaviourProfiler.profile(payload)` in `fraudscope/profiling/behaviour_profiler.py` calls `_compute_single_vector_dict(payload)` and returns `BehavioralDeviationVector` (`to_numpy()` emits a `(24,)` `float32` vector; `~0.02 ms`).
4. **Agent 2 Classification & Gate G2:** `TypologyClassifierAgent.predict(dev_vec)` in `fraudscope/models/predictor.py`:
   - Loads `typology_lightgbm.joblib` via `ModelRegistry.load_bundle()`.
   - Computes 5-class softmax probabilities (`LEGIT`, `ATO`, `APP`, `MONEY_MULE`, `CNP`), confidence margin, raw `p_fraud = 1 - P(LEGIT)`, and isotonic `calibrated_p_fraud`.
   - Evaluates `gate_g2_triggered = top_class_confidence < 0.60`; if `True`, overrides `predicted_typology = FraudTypology.UNCLASSIFIED`.
5. **Agent 5 Synchronous TreeSHAP:** `TreeShapExplainerAgent.explain_vector(case_id, x_vec)` in `fraudscope/xai/treeshap_explainer.py`:
   - Computes exact local Shapley values via `shap.TreeExplainer(self.model).shap_values(x_2d)`.
   - Verifies exact additivity `abs((base_val + sum(vec)) - raw_margin)`.
   - Returns `TreeShapExplanation` passed to `create_waterfall_figure(exp)` for Plotly rendering.
6. **Agent 3 Dense Retrieval & Gate G3:**
   - `format_alert_query_text(row_dict, predicted_typology=pred.predicted_typology.value)` builds a leakage-free structured telemetry query.
   - `DensePrecedentRetriever.retrieve(case_id, q_text, top_k=5, typology_filter=...)` encodes the query with `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` and queries ChromaDB (`where={"typology": ...}`, falling back to unfiltered search if `< top_k` or `UNCLASSIFIED`).
   - Converts cosine distance to similarity `1.0 - dist`, evaluates `gate_g3_triggered = max_sim < 0.50`, and returns `RetrievalResult`.
7. **Audit Trail Sealing & Verification:** `AuditLedger.append(...)` in `fraudscope/persistence/audit_ledger.py` chains each event with `SHA-256(canonical_json(event_body))` linking `prev_hash` to the prior event; `AuditLedger.verify_chain()` recomputes every hash from genesis (`"0" * 64`).

---

## 5. Module & Pydantic Schema Reference

### 5.1 Package Structure (`4,719` Total Python LOC)

| Directory / File | LOC | Primary Classes / Functions |
| :--- | ---: | :--- |
| `fraudscope/config.py` | 75 | Paths, `RANDOM_SEED=42`, `70/15/15` ratios, `COST_FN_WEIGHT=50.0`, Gate thresholds (`G2=0.60`, `G3=0.50`, `G5=$10,000`), SLAs |
| `fraudscope/schemas/` (8 files) | 468 | `PaySimTransaction`, `MultiTypologyAlertPayload`, `GateG1ValidationResult`, `BehavioralDeviationVector`, `TypologyPrediction`, `RetrievalResult`, `EvidenceBundle`, `TreeShapExplanation`, `AuditEvent` |
| `fraudscope/data/` (3 files) | 803 | `engineer_paysim_features`, `compute_temporal_cutoffs`, `run_paysim_pipeline`, `generate_synthetic_corpus`, `generate_precedent_archive`, `run_synthetic_pipeline` |
| `fraudscope/profiling/` (2 files) | 178 | `BehaviourProfiler`, `compute_behavioral_features_df` |
| `fraudscope/models/` (4 files) | 618 | `train_paysim_models`, `train_synthetic_typology_models`, `TypologyClassifierAgent`, `compute_binary_metrics`, `compute_multiclass_metrics`, `expected_calibration_error` |
| `fraudscope/xai/` (2 files) | 214 | `TreeShapExplainerAgent`, `create_waterfall_figure`, `benchmark_treeshap_latency` |
| `fraudscope/retrieval/` (4 files) | 523 | `DensePrecedentRetriever`, `BM25PrecedentRetriever`, `format_alert_query_text`, `evaluate_retrieval_benchmarks` |
| `fraudscope/persistence/` (4 files) | 241 | `CaseStore` (DuckDB), `ModelRegistry` (`.joblib` + JSON), `AuditLedger` (SHA-256 JSONL) |
| `fraudscope/demo/` (2 files) | 188 | `midsem_app.py` (3-tab Streamlit workbench) |
| `scripts/` (7 files) | 1,088 | `run_data_pipeline.py`, `run_training_pipeline.py`, `run_retrieval_pipeline.py`, `run_midsem_demo.py`, `verify_audit_chain.py`, `generate_report_charts.py`, `build_midsem_docx.py` |
| `tests/` (6 files) | 305 | 14 unit & integration tests (`test_schemas.py`, `test_audit_ledger.py`, `test_data_pipeline.py`, `test_models_and_xai.py`, `test_retrieval.py`, `test_midsem_app.py`) |

---

## 6. Key Algorithmic & Mathematical Formulations

1. **PaySim Strictly Causal Origin History:** After sorting chronologically by `step`, prior origin transaction count and mean amount are computed via shifted `groupby("nameOrig")` `cumcount()` and `cumsum() - amount`, preventing any future transaction from leaking into earlier rows.
2. **Asymmetric Cost-Sensitive Learning:** Class weights enforce `c_FN >> c_FP` (`{0: 1.0, 1: 50.0}` on PaySim; `{LEGIT: 1.0, ATO/APP/MONEY_MULE/CNP: 12.0}` on the 15k corpus). Post-hoc `IsotonicRegression` calibrates validation probabilities (`10`-bin ECE reduced from `0.010861` to `0.006012` on the 15k corpus).
3. **TreeSHAP Local Additivity:** For any 24-d input vector $x$, $\phi_0 + \sum_{i=1}^{24} \phi_i = f(x)$, verified empirically to max error $1.38 \times 10^{-14}$ across 100 alerts (`7.186 ms` p50).
4. **ChromaDB Cosine Precedent Similarity:** Queries are L2-normalized with `all-MiniLM-L6-v2` (384-d) and scored as $s = 1 - d_{\text{cosine}} \in [0, 1]$ with metadata filter `{"typology": predicted_typology}`, achieving `0.9400 Precision@5` and `0.9400 MRR` (`28.715 ms` p95).
5. **Phase 5–6 `CWU@K` & Grounding Protocol (Planned):**
   - **Cost-Weighted Utility at K:** $\text{CWU@K} = \sum_{i=1}^{K} \left(y_i \cdot \text{LossExposure}_i - C_{\text{inv}}\right)$ under fixed daily analyst capacity $K$.
   - **Agent 5 3-Stage Faithfulness & Grounding Protocol:** Stage A Claim-to-SHAP/Telemetry (`NEGP >= 0.98`, `SRC = 1.00`), Stage B local cross-encoder NLI (`Entailment >= 0.95`, `Contradiction = 0.00`), Stage C stratified human rubric (`n = 100`, Cohen's $\kappa$).

---

## 7. Reproducibility & Verification Commands

Run directly from `D:\M.TECH\SEM-4\DISSERTATION\FRAUDSCOPE`:

```powershell
# 1. Phase 2: Ingest PaySim (6.36M) + Generate 15k Synthetic Corpus & DuckDB
python scripts/run_data_pipeline.py

# 2. Phase 3a: Train & Calibrate ML Classifiers + Benchmark TreeSHAP
python scripts/run_training_pipeline.py

# 3. Phase 3b: Build ChromaDB Vector Index & Run RQ2 MiniLM vs. BM25 Benchmarks
python scripts/run_retrieval_pipeline.py

# 4. Phase 4: Run End-to-End Mid-Sem Demo & Verify SHA-256 Audit Ledger
python scripts/run_midsem_demo.py
python scripts/verify_audit_chain.py

# 5. Launch Interactive Streamlit Workbench (http://localhost:8501)
streamlit run fraudscope/demo/midsem_app.py

# 6. Run Static Lint & Full 14-Test Suite
flake8 fraudscope scripts tests --max-line-length=120 --ignore=E501,W503,E402
pytest tests -v
```

---

## 8. MODULES

FRAUDSCOPE is engineered as nine decoupled, testable Python modules under `fraudscope/`, each with strict Pydantic v2 input/output contracts:

| Module | Package Path | Functional Role | Primary Inputs | Primary Outputs | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M1: Configuration & Policy Registry** | `fraudscope/config.py` | Centralizes paths, random seeds (`42`), temporal split ratios (`70/15/15`), asymmetric loss weights (`50:1`), HITL gate thresholds (`G2=0.60`, `G3=0.50`, `G5=$10,000`), and latency SLAs. | Static constants & directory hooks | Validated workspace paths & global hyperparameters | **Complete** |
| **M2: Schema & Gate G1 Validation** | `fraudscope/schemas/` | Enforces strict `extra="forbid"` Pydantic v2 validation on incoming alert telemetry and all inter-agent payloads; implements Gate G1 (`validate_alert_payload`) and Gate G4 dual-path contract (`EvidenceBundle`). | Raw alert JSON / flat dict | `GateG1ValidationResult`, typed state models | **Complete** |
| **M3: Data Ingestion & Corpus Engine** | `fraudscope/data/` | Ingests 6.36M PaySim transactions with 23 strictly causal features and chronological `70/15/15` splits; synthesizes 15,000 multi-typology cases (`LEGIT`, `ATO`, `APP`, `MONEY_MULE`, `CNP`) with seeded conflicts/missing KYC and a train-only 3,600-case archive. | `data/raw/paysim.csv`, Faker/NumPy seed | Temporal Parquet splits, `precedent_archive.parquet`, JSON summaries | **Complete** |
| **M4: Behaviour Profiler (Agent 1)** | `fraudscope/profiling/` | Computes the standardized 24-feature behavioral deviation vector capturing amount spikes, velocity ratios, night activity, device/IP mismatches, and KYC risk. | `MultiTypologyAlertPayload` or DataFrame | `BehavioralDeviationVector` (`(24,)` `float32`, `~0.02 ms`) | **Complete** |
| **M5: Cost-Sensitive ML & Calibration (Agent 2)** | `fraudscope/models/` | Trains and calibrates (`IsotonicRegression`) LightGBM, Random Forest, and Logistic Regression baselines under asymmetric loss; runs live typology inference and Gate G2 (`conf < 0.60`) escalation. | 23-d PaySim / 24-d Behavioral vectors | Trained `.joblib` bundles, `TypologyPrediction`, benchmark JSONs | **Complete** |
| **M6: Exact TreeSHAP XAI (Agent 5 — Sync)** | `fraudscope/xai/` | Extracts exact local Shapley feature attributions via `shap.TreeExplainer`, verifies additivity error ($\sim 10^{-14}$), and renders interactive Plotly waterfall visualizations. | `case_id`, 24-d feature vector, LightGBM model | `TreeShapExplanation`, Plotly `Figure` / HTML | **Complete** |
| **M7: Precedent Retrieval Engine (Agent 3)** | `fraudscope/retrieval/` | Encodes closed case narratives with `all-MiniLM-L6-v2` (384-d) into ChromaDB HNSW cosine index, executes typology-filtered search with Gate G3 (`sim < 0.50`), and benchmarks against `BM25Okapi`. | Structured alert query + predicted typology | `RetrievalResult` (Top-5 `PrecedentMatch`), RQ2 benchmark JSON | **Complete** |
| **M8: Persistence & SHA-256 Audit Layer** | `fraudscope/persistence/` | Provides embedded DuckDB relational case storage (`CaseStore`), compressed model serialization (`ModelRegistry`), and a tamper-evident SHA-256 hash-chained JSONL ledger (`AuditLedger`). | DataFrames, models, pipeline events | `fraudscope_cases.duckdb`, `.joblib`, verified JSONL audit chain | **Complete** |
| **M9: Investigator Workbench UI** | `fraudscope/demo/` | Interactive 3-tab Streamlit workbench displaying benchmark metrics, live alert inspection (ML + TreeSHAP waterfall + ChromaDB vs. BM25), and live SHA-256 chain verification. | DuckDB, ChromaDB, JSON metrics, AuditLedger | Interactive web UI (`http://localhost:8501`) | **Complete (Mid-Sem); 6-Panel UI in Phase 5** |
| **M10–M12: Post-Mid-Sem Modules** | *(Phase 5)* | **M10:** Agent 4 Cross-Channel Evidence Correlator (`G4`). **M11:** Agent 6 `CWU@K` Alert Prioritiser (`G5/G6`). **M12:** LangGraph `StateGraph` + Async Local Ollama (`Llama-3.2-3B`) Drafter. | `EvidenceBundle`, `TypologyPrediction`, `RetrievalResult`, `TreeShapExplanation` | Prioritized `CWU@K` queue, grounded notes, HITL sign-off state | **Scheduled Phase 5** |

---

## 9. FUNCTIONAL BLOCK DIAGRAM & DESCRIPTION

```mermaid
flowchart LR
    subgraph B1["Block 1: Ingestion & Validation"]
        SRC["PaySim 6.36M /<br/>15k Multi-Typology Stream"] --> G1B["Gate G1 Schema Validator<br/>(Pydantic v2)"]
    end

    subgraph B2["Block 2: Behavioral Feature Engine"]
        PROF["Agent 1: Behaviour Profiler<br/>24-d Deviation Vector"]
    end

    subgraph B3["Block 3: Risk & Typology Scoring"]
        LGB["Agent 2: Cost-Sensitive LightGBM<br/>+ Isotonic Calibrator<br/>(Gate G2 < 0.60)"]
    end

    subgraph B4["Block 4: Precedent & Evidence Intelligence"]
        RET["Agent 3: ChromaDB + MiniLM<br/>Top-5 Precedent Search<br/>(Gate G3 < 0.50)"]
        CORR["Agent 4: Evidence Correlator<br/>Completeness [0,1] & Conflicts<br/>(Gate G4 Hold — Phase 5)"]
    end

    subgraph B5["Block 5: Explainability & Narrative Synthesis"]
        SHAP["Agent 5 (Sync): Exact TreeSHAP<br/>Waterfall Attributions (<10 ms)"]
        LLM["Agent 5 (Async — Phase 5):<br/>Local Ollama Llama-3.2-3B<br/>Non-Decisional Note Drafting"]
    end

    subgraph B6["Block 6: Prioritization & Human Governance"]
        PRIO["Agent 6 (Phase 5): CWU@K Ranker<br/>Capacity-Aware Triage Queue"]
        HITL["Human-in-the-Loop Sign-Off<br/>G5 (>$10k Freeze) & G6 (SAR/Closure)"]
    end

    subgraph B7["Block 7: Persistence & Cryptographic Audit"]
        STORE["DuckDB + ChromaDB + Model Registry"]
        LEDGER["SHA-256 Hash-Chained JSONL Ledger"]
    end

    G1B -->|"Valid"| PROF --> LGB
    LGB --> RET --> CORR
    LGB --> SHAP
    CORR --> SHAP
    CORR --> PRIO
    SHAP --> PRIO
    SHAP -.->|"Grounded Facts Only"| LLM
    RET -.->|"Top-5 Precedents"| LLM
    PRIO --> HITL
    G1B -.-> LEDGER
    HITL -.-> LEDGER
    RET <--> STORE
    LGB <--> STORE
```

### Functional Block Description
- **Block 1 (Ingestion & Validation):** Enforces strict schema compliance (`Gate G1`) at the system boundary so malformed or incomplete payloads are routed to a repair queue and never corrupt downstream ML scoring.
- **Block 2 (Behavioral Feature Engine):** Transforms raw multi-channel telemetry (transaction, KYC, device, IP, beneficiary) into a deterministic, scale-normalized 24-feature vector in sub-millisecond time.
- **Block 3 (Risk & Typology Scoring):** Classifies alerts across `LEGIT`, `ATO`, `APP`, `MONEY_MULE`, and `CNP` under asymmetric cost penalties (`c_FN >> c_FP`), outputs isotonic-calibrated fraud probabilities, and routes uncertain predictions (`< 0.60`) via `Gate G2`.
- **Block 4 (Precedent & Evidence Intelligence):** Retrieves the top-5 semantically closest historical closed investigations from ChromaDB using typology metadata filters (`Gate G3 < 0.50`), and cross-examines multi-channel telemetry for documentary completeness and contradictions (`Gate G4`).
- **Block 5 (Explainability & Narrative Synthesis):** Computes exact, hallucination-free local Shapley values synchronously via TreeSHAP (`< 10 ms`) while decoupling local Ollama LLM drafting into an asynchronous non-decisional background worker (Phase 5).
- **Block 6 (Prioritization & Human Governance):** Ranks alerts by expected financial loss prevented minus review cost (`CWU@K`) under fixed daily analyst capacity `K`, enforcing mandatory human sign-offs for high-impact freezes (`Gate G5 > $10,000`) and SAR/closure (`Gate G6`).
- **Block 7 (Persistence & Cryptographic Audit):** Stores structured cases (DuckDB), dense vectors (ChromaDB), calibrated model bundles (`ModelRegistry`), and an immutable SHA-256 hash-chained JSONL ledger (`AuditLedger`).

---

## 10. MAJOR TECHNICAL SPECIFICATIONS

| Category | Parameter / Component | Verified Specification / Achieved Benchmark |
| :--- | :--- | :--- |
| **Runtime & Deployment** | Execution Mode & OS | 100% air-gapped on-premises; Python `3.12.7` (Windows / Linux compatible); zero external LLM API calls |
| **Benchmark Dataset 1** | PaySim Mobile Money Corpus | `6,362,620` transactions (`8,213` frauds, `0.1291%`); `23` leakage-free causal features; strict chronological splits (`4,433,703` Train / `973,173` Val / `955,744` Test) |
| **Benchmark Dataset 2** | Synthetic Multi-Typology Corpus | `15,000` cases (`12,000 LEGIT`, `750` each `ATO/APP/MONEY_MULE/CNP`); `1,229` seeded conflicts; `1,295` missing KYC; `3,600` train-only precedent archive |
| **Behavioral Feature Space** | Agent 1 Deviation Vector | `24` deterministic `float32` features; `0.028 ms` p50 / `0.034 ms` p95 |
| **Primary ML Classifier** | Agent 2 LightGBM (`4.7.0`) | Asymmetric weights (`50:1` PaySim; `12:1` 15k) + Validation `IsotonicRegression`; PaySim PR-AUC `0.99950` (`0.798 ms` p95); 15k Macro-F1 `0.95049`, ECE `0.006012` |
| **Explainable AI (XAI)** | TreeSHAP (`shap 0.46.0`) | Exact local Shapley values; `7.186 ms` p50 / `7.559 ms` p95 (`< 150 ms` SLA); max additivity error `1.38e-14` |
| **Dense Precedent Retrieval** | ChromaDB (`1.5.9`) + `all-MiniLM-L6-v2` | `384`-d L2-normalized HNSW cosine index (`3,600` cases, `8.213 ms/narrative`); `Precision@5 = 0.9400` (`> 0.80` target), `MRR = 0.9400` (`> 0.75` target), `28.715 ms` p95 (`< 180 ms` SLA) |
| **Lexical Baseline** | `rank-bm25` (`BM25Okapi`) | `Precision@5 = 0.7130`, `MRR = 0.7154` (outperformed by Agent 3 by `+22.7 pp` P@5) |
| **End-to-End Analytical Latency** | Combined Mid-Sem Pipeline (50 Cases) | `43.189 ms` p50 / `60.640 ms` p95 (well within `< 260 ms` analytical SLA) |
| **Relational & Audit Storage** | DuckDB (`2.0.1`) & SHA-256 JSONL | DuckDB (`15,000` cases + `3,600` archive); append-only SHA-256 hash-chained ledger (`14` events, `Chain Valid: True`) |
| **Schema & Code Quality** | Pydantic v2 (`2.13.4`), `pytest`, `flake8` | Strict `extra="forbid"` contracts; `14/14` `pytest` tests passing (`0` warnings); `0` `flake8` lint issues |
| **Bounded Local LLM (Phase 5)** | Ollama (`Llama-3.2-3B 4-bit`) | Asynchronous non-decisional narrative drafting (`1.5–3.0 s` non-blocking) with 3-retry Pydantic guard + deterministic extractive template fallback |

---

## 11. DESIGN CONSIDERATIONS

1. **Decoupled Asynchronous LLM Synthesis vs. Inline Generative Scoring:**
   Placing a 3B–7B local LLM on the synchronous scoring path introduces `1.5–3.0 s` latency per alert and risks ungrounded numeric hallucinations. FRAUDSCOPE executes all scoring, attribution, and retrieval deterministically in `< 65 ms` p95 and isolates the local LLM strictly to asynchronous, non-decisional note drafting grounded in verified Pydantic state.
2. **Strict Chronological Partitioning & Causal Feature Discipline:**
   Random row splits leak future fraud patterns and inflate offline metrics. Both PaySim (`step 1–322 / 323–377 / 378–743`) and the 15k corpus (`step <= 506 / 507–616 / 617–720`) enforce strict temporal boundaries, PaySim origin histories use shifted past-only `cumcount`/`cumsum`, and the 3,600-case ChromaDB precedent archive is sampled **exclusively from the training split**.
3. **Why Both PaySim (6.36M) and a Noisy 15,000-Case Corpus Are Necessary:**
   PaySim validates high-volume throughput (`6.36M` rows) and temporal split discipline, but its simulator deterministically zeroes out fraudulent origin accounts (`orig_balance_error`). The 15,000-case synthetic corpus introduces realistic false-positive distractors (travel, phone upgrades, shared household P2P) and `APP` scam authenticity (victim's own verified device) to rigorously test multi-typology boundaries, probability calibration (`ECE`), and Gate `G2/G3/G4` escalations.
4. **Probability Calibration Before Expected-Loss Prioritization (`CWU@K`):**
   Cost-sensitive class weights (`50:1` / `12:1`) intentionally shift raw tree logits upward to penalize missed frauds. Fitting post-hoc `IsotonicRegression` on the validation split restores calibrated probabilities (`ECE` reduced by `44.6%` on LightGBM and `83.6%` on Logistic Regression), which is mathematically required before multiplying $P(\text{Fraud}) \times \text{LossExposure}$ in Agent 6.
5. **Dual-Path Conflict Safety (`Gate G4`) & Zero Autonomous Freezing (`Gate G5`):**
   Under banking financial crime regulations (FFIEC, FCA, RBI), AI systems must never autonomously freeze customer accounts or silently resolve contradictory evidence. `Gate G4` halts autonomous routing while still allowing read-only TreeSHAP diagnostic context for Senior Investigators, and `Gate G5` hard-stops freezes `> $10,000` for mandatory L2 Manager sign-off.
6. **Air-Gapped On-Premises Privacy & Tamper-Evident Auditability:**
   All components—DuckDB, ChromaDB, `all-MiniLM-L6-v2`, LightGBM, TreeSHAP, and Ollama—run 100% locally with zero cloud APIs and zero HSBC proprietary PII. Every pipeline and gate event is cryptographically hash-chained via SHA-256 (`AuditLedger`) so any retrospective modification is immediately detectable.

---

## 12. FUTURE PLAN (Phases 5–7: Post-Mid-Semester Execution Roadmap)

Aligned with the approved BITS Pilani WILP S1-26 Dissertation Calendar (`26 December 2026 – 5 March 2027`):

| Phase | Target Window | Concrete Work Packages & Deliverables | Verification Criteria |
| :--- | :--- | :--- | :--- |
| **Phase 5: Multi-Agent Orchestration & UI** | `26 Dec 2026 – 15 Jan 2027` | • Implement **Agent 4** deterministic cross-channel evidence correlation rules (`Evidence Completeness Index [0, 1]` + `Gate G4` dual-path conflict routing).<br>• Implement **Agent 6** `CWU@K` capacity-constrained prioritiser.<br>• Assemble full **LangGraph `StateGraph`** with checkpointed interruptible memory for all 6 HITL gates (`G1–G6`).<br>• Integrate local **Ollama (`Llama-3.2-3B 4-bit`)** asynchronous note drafter with 3-retry Pydantic guard + deterministic extractive template fallback.<br>• Upgrade Streamlit workbench to the full **6-panel Investigator Console** with interactive `CWU@K` queue and HITL sign-off forms. | End-to-end LangGraph DAG tests (`G1–G6` interrupt/resume), zero auto-freeze invariant tests, fallback template failover tests |
| **Phase 6: Comparative Evaluation & 4-Way Ablations** | `16 Jan 2027 – 28 Jan 2027` | • **Ablation A (RQ1):** Raw LightGBM probability (`A0`) vs. `P × Exposure` (`A1`) vs. `+ Evidence Index` (`A2`) vs. full `CWU@K` (`A3`) under fixed daily budget `K`.<br>• **Ablation B (RQ2):** No retrieval (`B0`) vs. BM25 (`B1`) vs. Unfiltered MiniLM (`B2`) vs. Metadata-filtered Agent 3 (`B3`).<br>• **Ablation C (RQ3):** Single-channel (`C0`) vs. pairwise KYC+Device (`C1`) vs. full Agent 4 (`C2`) vs. Agent 4 + Gate G4 (`C3`).<br>• **Ablation D (RQ4):** Synchronous LLM (`D0`) vs. Async Ollama (`D1`) vs. Template Fallback (`D2`) vs. 1,000-alert concurrent burst stress test (`D3`).<br>• **Agent 5 Grounding Audit:** Execute 3-stage Faithfulness & Grounding evaluation (`Stage A` Claim-to-SHAP `NEGP >= 0.98`, `SRC = 1.00`; `Stage B` NLI Entailment `>= 0.95`, Contradiction `0.00`; `Stage C` stratified human rubric `n = 100`, Cohen's $\kappa$). | Statistically significant `CWU@K` gains, verified ablation tables/charts, `< 260 ms` analytical SLA under burst load |
| **Phase 7: Thesis Compilation & Final Defense** | `29 Jan 2027 – 05 Mar 2027` | • Compile complete M.Tech. Dissertation Thesis conforming to BITS Pilani WILP formatting.<br>• Incorporate supervisor (`Manogna Inaganti`) and additional examiner (`Ashok Kumar Reddy Chintam`) feedback.<br>• Freeze codebase, reproducible data splits, and audit artifacts.<br>• Defend **Final Viva-Voce on 5 March 2027**. | Plagiarism check passed, mentor/supervisor evaluation uploaded, Final Viva Defense completed |

### Documented Risk & Stretch Scope Policy
- **LLM Runtime Latency / Output Failures:** If local Ollama inference exceeds latency budgets or fails Pydantic validation after 3 retries, the deterministic extractive template summarizer automatically substitutes without delaying scoring or gate evaluation.
- **Stretch Scope Deferral Policy:** Secondary replication on Kaggle Credit Card Fraud (`284k` rows), alternative local LLM (`Phi-3-Mini 3.8B`), and cross-typology drift transfer tests will be executed only after core PaySim + 15k Phase 6 ablations are frozen, and deferred to post-thesis extensions if schedule compresses.

