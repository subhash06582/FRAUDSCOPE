# BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE, PILANI (WILP)
## S1-26_AIMLCZG628T: Mid-Semester Progress Report — Dissertation / Project Work

**Dissertation Title:** FRAUDSCOPE: An Explainable Multi-Agent Framework for Multi-Type Banking Fraud Investigation and Risk-Based Alert Prioritization  
**Student Name:** Subhash Kumar Mishra (`2024ad05177@wilp.bits-pilani.ac.in`)  
**BITS ID:** `2024AD05177`  
**Degree Program:** M.Tech. in Artificial Intelligence and Machine Learning (AIML)  
**Research Area:** Artificial Intelligence, Machine Learning & Financial Technology  
**Reporting Period:** 24 October 2026 – 18 December 2026 (Phases 1–4)  
**Carried Out At:** HSBC Technology India (HTI), Pune *(Zero proprietary HSBC data accessed)*  
**Supervisor:** Manogna Inaganti (Senior Associate Director, Software Engineering, HSBC Technology India, Hyderabad)  
**Additional Examiner:** Ashok Kumar Reddy Chintam (Senior Associate Director, Software Engineering, HSBC Technology India, Hyderabad)

---

## Abstract & Key Findings at Mid-Semester

Modern digital banking processes billions of real-time transactions daily, yet fraud case investigation remains bottlenecked by high false-positive rates (>90%), fragmented evidence telemetry (25–45 minutes of manual reconciliation per alert), and capacity-constrained review queues. Unconstrained generative AI chatbots pose severe regulatory and operational risks due to factual hallucinations and ungrounded reasoning. **FRAUDSCOPE** is an explainable, human-supervised multi-agent decision-support framework covering four banking fraud typologies—**Account Takeover (`ATO`)**, **Authorized Push Payment (`APP`)**, **Money Mule (`MONEY_MULE`)**, and **Card-Not-Present (`CNP`)**—alongside legitimate false-positive alerts (`LEGIT`). Operating 100% on-premises, FRAUDSCOPE separates a **Tier 1 deterministic Schema Gatekeeper (Gate G1)** from a **Tier 2 stateful LangGraph `StateGraph`** orchestrating **six specialized agent nodes**: five deterministic/tabular-ML engines (`Agent 1` Behaviour Profiler, `Agent 2` LightGBM Typology Analyst, `Agent 3` ChromaDB+MiniLM Retriever, `Agent 4` Evidence Correlator, `Agent 6` `CWU@K` Alert Prioritiser, plus `Agent 5`'s synchronous TreeSHAP) and one shared bounded local LLM (`Ollama Llama-3.2-3B`) inside `Agent 5` dedicated strictly to asynchronous, non-decisional narrative drafting.

At the Mid-Semester milestone (Phases 1–4 complete), the end-to-end data ingestion, cost-sensitive ML modeling, isotonic calibration, exact TreeSHAP explainability, dense semantic precedent retrieval, cryptographic SHA-256 audit ledger, and interactive Streamlit workbench are implemented and verified:

1. **Data & Leakage-Free Splits:** Ingested all **6,362,620** PaySim transactions (`8,213` frauds, `0.1291%`) with 23 causal features and strict chronological splits (`70/15/15`), plus a **15,000-case** multi-typology synthetic corpus (`1,229` cross-channel conflicts, `1,295` missing KYC docs) and a train-only **3,600-case** closed precedent archive in DuckDB.
2. **Cost-Sensitive ML & Calibration:** Under `50:1` asymmetric loss on PaySim, calibrated LightGBM achieves **0.99950 PR-AUC** and **0.99975 F1** (`0.000001` ECE, `0.798 ms` p95). On the noisy 15,000-case corpus (`12:1` multi-class loss), LightGBM achieves **0.95049 Macro-F1** and **0.98298 binary PR-AUC** (outperforming Random Forest `0.94698` and Logistic Regression `0.87742`), while validation isotonic calibration cuts LightGBM ECE by **44.6%** (`0.01086 -> 0.00601`).
3. **Exact TreeSHAP XAI:** `shap.TreeExplainer` computes exact 24-feature local attributions in **7.186 ms p50 / 7.559 ms p95** (SLA `< 150 ms`) with maximum additivity error **$1.38 \times 10^{-14}$**.
4. **Dense Precedent Retrieval (RQ2):** Over 200 stratified queries against 3,600 archived cases, `Agent 3` (`all-MiniLM-L6-v2` + predicted typology metadata filter in ChromaDB) achieves **0.9400 Precision@5** and **0.9400 MRR** at **28.715 ms p95** (SLA `< 180 ms`), beating lexical `BM25` (`0.7130 P@5 / 0.7154 MRR`) and unfiltered MiniLM (`0.6800 P@5 / 0.6893 MRR`).
5. **Sub-Second Analytical Pipeline & Governance:** Combined Gate G1 + Agent 1 + Agent 2 + TreeSHAP + Agent 3 executes in **33.959 ms p50 / 37.024 ms p95** across 50 test alerts; **13** audit events are SHA-256 chain-verified (`Chain Valid: True`), and **14/14 `pytest` tests** pass with **0 `flake8` issues**.

---

## 1. Broad Area of Work

This dissertation sits at the intersection of **Applied Artificial Intelligence, Machine Learning, and Financial Technology**, targeting explainable multi-agent decision support for banking fraud triage and investigation.

- **Problem:** Real-time fraud engines generate >90% false positives across fragmented telemetry silos, while probability-only ranking floods analyst queues with high-confidence micro-losses and leaves high-exposure frauds in backlog.
- **Proposed Idea:** Combine a 24-feature behavioral profiler, cost-sensitive calibrated LightGBM typology scoring, exact TreeSHAP attributions, ChromaDB dense precedent retrieval, cross-channel evidence correlation, and a composite Cost-Weighted Utility (`CWU@K`) ranker—governed by six Human-in-the-Loop (HITL) safety gates and a single asynchronous, strictly non-decisional local LLM.
- **Novelty:** Unifying asymmetric cost-sensitive multi-typology ML, axiomatic TreeSHAP, metadata-filtered dense case retrieval, dual-path conflict gating (`G4`), and decoupled async narrative synthesis in a single reproducible, air-gapped prototype evaluated under fixed daily review capacity `K`.

---

## 2. Background, Research Gap & Architectural Reconciliation

### 2.1 Operational Challenge & Limitations of Existing Approaches
Banking fraud investigation spans monitoring, scoring, queueing, triage, evidence correlation, adjudication, and regulatory audit closure. Static rule engines generate excessive false alerts `[2]`; black-box ensemble trees lack regulatory explainability `[3], [9]`; and unconstrained GenAI chatbots introduce factual hallucinations and 1.5–3.0 s inline latency bottlenecks `[9], [13]`.

### 2.2 Research Gap & Positioning Against Prior Work

| Related Literature Stream | Primary Focus | Positioning of FRAUDSCOPE |
| :--- | :--- | :--- |
| **Operational Fraud & Concept Drift** `[1], [4]` | Chronological evaluation, delayed feedback, PaySim 6.36M simulation | Enforces strict temporal splits (`70/15/15`) on PaySim + causal past-only origin history; adds multi-typology 15k stress testing |
| **Cost-Sensitive & Capacity-Aware Triage** `[10], [11], [12]` | Example/instance-dependent loss & fixed daily review budgets `K` | Formulates composite `CWU@K` ranking combining calibrated probability, dollar exposure, evidence completeness, and precedent similarity |
| **Behavioral Profiling & Tabular ML/XAI** `[2], [3], [5], [9]` | Per-account baselines (*BankSealer*), LightGBM, TreeSHAP | Couples deterministic 24-d profiling (`Agent 1`), calibrated LightGBM (`Agent 2`), and synchronous `<10 ms` TreeSHAP (`Agent 5`) |
| **Dense Retrieval & Stateful Agents** `[6], [7], [8]` | RAG, Sentence-BERT (`MiniLM`), LangGraph state machines | Applies metadata-filtered ChromaDB retrieval (`Agent 3`, `0.9400 P@5`) and interruptible LangGraph HITL gates (`G1`–`G6`) |
| **LLM Financial Crime Triage & Grounding** `[13], [14]` | GenAI/LLM surveys in AML & fraud alert triage | Restricts local `Llama-3.2-3B` strictly to non-decisional async note drafting verified via a 3-stage Faithfulness & Grounding protocol |

### 2.3 Architectural Topology & Canonical Reconciliation (Examiner Review Closure #1a)
To reconcile any apparent discrepancy between "five" and "six" components across architecture diagrams and text:
- **Tier 1 Intake Boundary (Pre-Graph Validator):** The **Schema Gatekeeper (Gate G1)** is a deterministic Pydantic v2 ingestion guard (`validate_alert_payload` in `fraudscope/schemas/transaction.py`)—it is a system boundary validator, **not** an agent node.
- **Tier 2 LangGraph `StateGraph` (Exactly 6 Specialized Agent Nodes):**
  - **5 Deterministic / Tabular-ML Components:** **Agent 1** (Behaviour Profiler), **Agent 2** (Typology Analyst — LightGBM), **Agent 3** (Historical Case Retriever — ChromaDB + MiniLM), **Agent 4** (Evidence Correlator — deterministic graph heuristics), **Agent 6** (Alert Prioritiser — `CWU@K`), plus **Agent 5**'s synchronous **TreeSHAP** engine.
  - **1 Single Shared Bounded Local LLM Service:** **Ollama (`Llama-3.2-3B 4-bit`)** invoked exclusively within **Agent 5** asynchronously (`1.5–3.0 s`) for strictly non-decisional narrative drafting.

![Figure 1: Four-Tier Multi-Agent System Architecture of FRAUDSCOPE](figures/figure1_architecture.png)

### 2.4 Industry Relevance & Strict Data Compliance Boundary
Zero proprietary HSBC customer, account, transaction, or internal telemetry data is accessed, stored, or utilized. All models and evaluations operate 100% offline on public PaySim data `[4]` and independently synthesized multi-typology records.

---

## 3. Objectives & Research Questions

### 3.1 Research Questions (RQ1–RQ4)
- **RQ1 (Prioritization):** Does multi-factor `CWU@K` ranking outperform raw ML probability ranking on `Precision@K`, `Recall@1%/5%`, and net utility protected under fixed daily review capacity `K`?
- **RQ2 (Retrieval):** Can dense semantic embeddings (`all-MiniLM-L6-v2` in ChromaDB) with metadata filters beat lexical `BM25` (`Precision@5 > 0.80`, `MRR > 0.75`)?
- **RQ3 (Evidence Correlation):** How accurately do deterministic cross-channel heuristics quantify documentary completeness `[0, 1]` and flag telemetry contradictions?
- **RQ4 (Decoupled Latency):** What are the decoupled latency profiles of tabular/vector scoring (`< 260 ms`) versus asynchronous local LLM drafting (`1.5–3.0 s`)?

### 3.2 Core Objectives & Mid-Semester Status

| Objective (Approved Outline) | Mid-Sem Status | Evidence / Module |
| :--- | :--- | :--- |
| 1. Benchmark Data Modeling (PaySim 6.36M + 15k Multi-Typology Corpus) | **Complete** | `fraudscope/data/`, DuckDB (`§4.1`) |
| 2. Cost-Sensitive ML Classifiers (LightGBM, RF, LR + Calibration) | **Complete** | `fraudscope/models/` (`§4.2`) |
| 3. Dense Precedent Retrieval Engine (ChromaDB + MiniLM vs. BM25) | **Complete (`P@5=0.94`, `MRR=0.94`)** | `fraudscope/retrieval/` (`§4.3`) |
| 4. Exact TreeSHAP Feature Attribution Module | **Complete (`7.19 ms` p50)** | `fraudscope/xai/` (`§4.3`) |
| 5. Gate G1–G4 Schemas, Audit Ledger & Mid-Sem Demo Workbench | **Complete (`14/14` tests pass)** | `schemas/`, `persistence/`, `demo/` (`§4.4–4.6`) |
| 6. Evidence Correlator (`Agent 4`), `CWU@K` (`Agent 6`), LangGraph, Ollama, `G5/G6`, 4-Way Ablations | **Scheduled (Phases 5–6)** | Roadmap (`§5`) |

---

## 4. Scope of Work: Progress, Technical Details & Results

### 4.1 Component 1: Benchmark Data Ingestion & Temporal Splits (`fraudscope/data/`)
1. **PaySim Mobile Money Corpus (6,362,620 rows; 8,213 frauds; 0.1291%):** Sorted chronologically (`step` 1–743). Engineered **23 leakage-free features** including balance errors (`orig_balance_error = oldbalanceOrg - amount - newbalanceOrig`), zero-drain flags, and strictly causal past-only cumulative origin stats (`orig_prior_txn_count`, `orig_prior_amount_ratio`) via shifted `groupby("nameOrig")` `cumcount`/`cumsum`. Partitioned strictly temporally: **Train** (`step <= 322`: 4,433,703 rows, 69.68%, 3,633 frauds), **Validation** (`323–377`: 973,173 rows, 15.30%, 570 frauds), **Test** (`378–743`: 955,744 rows, 15.02%, 4,010 frauds).
2. **15,000-Case Multi-Typology Corpus & DuckDB Store:** Generated `12,000 LEGIT` (with realistic false-positive patterns: travel, phone upgrade, high-value checkout, shared household P2P, cross-border e-commerce) and `3,000` frauds (`750` each of `ATO`, `APP`, `MONEY_MULE`, `CNP`), including `1,229` seeded cross-channel conflicts, `1,295` missing KYC doc cases, and `12%` softened boundary cases. Temporal splits: Train (`10,490`), Val (`2,258`), Test (`2,252`). Sampled **3,600 closed precedent cases strictly from Train** and persisted all tables in DuckDB (`data/processed/fraudscope_cases.duckdb`).

![PaySim 6.36M Strict Chronological Temporal Partitioning](figures/chart_paysim_temporal_split.png)

### 4.2 Component 2: Agent 1 Profiler & Cost-Sensitive ML Classifiers (`profiling/`, `models/`)
- **Agent 1 (`BehaviourProfiler`):** Emits the exact 24-feature `BehavioralDeviationVector` (`< 0.03 ms` single-alert latency).
- **Cost-Sensitive Training & Calibration (`trainer.py`):** Trained LightGBM, Random Forest, and Logistic Regression under asymmetric loss (`50:1` on PaySim; `12:1` on multi-typology) and calibrated probabilities post-hoc on Validation via `IsotonicRegression`.

| Dataset & Model | Raw PR-AUC | Cal. PR-AUC | Macro-F1 / Bin-F1 | APP F1 | Raw $\rightarrow$ Cal. ECE | Latency p50 / p95 (ms) |
| :--- | ---: | ---: | :---: | ---: | :---: | ---: |
| **PaySim: LightGBM** | **1.00000** | **0.99950** | `—` / **0.99975** | `—` | `0.000002 -> 0.000001` | **0.697 / 0.798** |
| **PaySim: Random Forest** | 0.99999 | 0.99354 | `—` / 0.99662 | `—` | `0.000919 -> 0.000028` | 18.615 / 20.764 |
| **PaySim: Logistic Reg.** | 0.91808 | 0.90832 | `—` / 0.79605 | `—` | `0.002247 -> 0.001413` | 0.103 / 0.219 |
| **15k Corpus: LightGBM** | **0.98836** | **0.98298** | **0.95049** / 0.95259 | **0.81818** | `0.010861 -> 0.006012` | **0.723 / 0.779** |
| **15k Corpus: Random Forest** | 0.98339 | 0.97441 | 0.94698 / **0.95290** | 0.81448 | `0.052244 -> 0.012000` | 31.073 / 42.013 |
| **15k Corpus: Logistic Reg.** | 0.97685 | 0.96444 | 0.87742 / 0.90502 | 0.63973 | `0.089325 -> 0.014681` | 0.108 / 0.205 |

> **Diagnostic Qualification:** PaySim's raw `1.00000` PR-AUC reflects deterministic simulator balance-zeroing (`orig_balance_error`/`orig_zero_after`), validating `6.36M`-row scalability and temporal discipline. On the noisy 15k corpus, `APP` fraud (`0.81818` F1) is hardest because victims initiate transfers from their own verified devices—proving why cross-channel evidence and dense precedent retrieval are required.

![15k Multi-Typology Model F1 and Isotonic Calibration ECE](figures/chart_model_comparison.png)

### 4.3 Component 3: Exact TreeSHAP XAI & Dense Precedent Retrieval (`xai/`, `retrieval/`)
- **TreeSHAP (`treeshap_explainer.py`):** 100-alert benchmark yields `p50 = 7.186 ms`, `p95 = 7.559 ms`, max additivity error $= 1.38 \times 10^{-14}$ (`artifacts/shap/sample_waterfall.html`).
- **RQ2 Precedent Retrieval (`eval_retrieval.py`):** Indexed 3,600 train-only narratives in ChromaDB (`all-MiniLM-L6-v2`, 384-d cosine, `8.213 ms/narrative`). On 200 stratified test queries (`40` per class), leakage-free metadata filtering using Agent 2's predicted typology outperforms both BM25 and unfiltered MiniLM:

| Configuration | Precision@5 | MRR | Strict Sub-Pattern P@5 | Latency p50 / p95 (ms) | Targets (`P@5>0.80`, `MRR>0.75`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **B1: BM25 Lexical Baseline** | 0.7130 | 0.7154 | 0.2590 | 13.895 / 22.851 | No |
| **B2: MiniLM-L6-v2 Unfiltered** | 0.6800 | 0.6893 | 0.2680 | 12.941 / 19.897 | No |
| **B3: Agent 3 (MiniLM + Typology Filter)** | **0.9400** | **0.9400** | **0.3370** | **24.462 / 28.715** | **Yes** |

![RQ2 Retrieval Comparison and TreeSHAP Feature Attribution](figures/chart_retrieval_treeshap.png)

### 4.4 End-to-End Flow, Gate G4 Dual-Path Routing & HITL Safety Gates

![Figure 2: Six-Agent Investigation Workflow Pipeline](figures/figure2_pipeline_flow.png)

![Figure 3: Six-Gate Human-in-the-Loop Safety & Governance Architecture](figures/figure3_hitl_gates.png)

**Examiner Review Closure #1b (Gate G4 Interaction with Agents 5 & 6):** Codified in `fraudscope/schemas/evidence.py` (`EvidenceBundle`): when Agent 4 raises cross-channel conflict flags (`len(conflict_flags) > 0`), Gate G4 sets `routing_state = "G4_CONFLICT_HOLD"`, `autonomous_routing_allowed = False`, and `diagnostic_xai_only = True`. Autonomous clearance, standard `CWU@K` triage, and auto-freeze proposals are **hard-halted**. Downstream execution proceeds strictly in **read-only diagnostic mode**: Agent 5 computes TreeSHAP and drafts a `[G4 CONFLICT HOLD — DIAGNOSTIC ONLY]` note, while Agent 6 pins the alert directly to `assigned_escalation_queue = "Fraud Operations Lead Conflict Resolution Queue"`.

### 4.5 Software Stack, Code Organisation, Data Structures & Listings
Total verified Python codebase: **4,719 lines** (`fraudscope/`: 3,326 lines across 31 files; `scripts/`: 1,088 lines across 7 files; `tests/`: 305 lines across 6 test suites), running on **Python 3.12.7**, **Pydantic 2.13.4**, **LightGBM 4.7.0**, **SHAP 0.46.0**, **ChromaDB 1.5.9**, **Sentence-Transformers 6.3.0**, **DuckDB 2.0.1**, **Streamlit 1.37.1**, and **Plotly 5.24.1**.

| Package / Module | LOC | Key Classes / Functions | Responsibility |
| :--- | ---: | :--- | :--- |
| `fraudscope/schemas/` | 468 | `MultiTypologyAlertPayload`, `BehavioralDeviationVector`, `TypologyPrediction`, `RetrievalResult`, `EvidenceBundle`, `TreeShapExplanation`, `AuditEvent` | Strict `extra="forbid"` Pydantic v2 contracts & Gates G1–G4 state schemas |
| `fraudscope/data/` | 803 | `run_paysim_pipeline`, `engineer_paysim_features`, `generate_synthetic_corpus`, `generate_precedent_archive` | 6.36M PaySim causal pipeline & 15k multi-typology generator + 70/15/15 splits |
| `fraudscope/profiling/` | 178 | `BehaviourProfiler`, `compute_behavioral_features_df` | Agent 1 deterministic 24-d behavioral deviation engine (`0.020 ms` p50) |
| `fraudscope/models/` | 618 | `train_paysim_models`, `train_synthetic_typology_models`, `TypologyClassifierAgent`, `compute_binary_metrics` | Asymmetric-loss training, validation isotonic calibration, Agent 2 inference |
| `fraudscope/xai/` | 214 | `TreeShapExplainerAgent`, `create_waterfall_figure`, `benchmark_treeshap_latency` | Exact TreeSHAP local attributions & interactive Plotly waterfall charts |
| `fraudscope/retrieval/` | 523 | `DensePrecedentRetriever`, `BM25PrecedentRetriever`, `evaluate_retrieval_benchmarks` | Persistent ChromaDB HNSW cosine index, BM25 baseline, RQ2 evaluation |
| `fraudscope/persistence/` | 241 | `CaseStore`, `ModelRegistry`, `AuditLedger` | DuckDB store, compressed `.joblib` registry, SHA-256 hash-chained JSONL ledger |
| `fraudscope/demo/` | 188 | `midsem_app.py` | 3-tab interactive Streamlit Mid-Semester Workbench |
| `scripts/` & `tests/` | 1,393 | 6 CLI scripts + 14 `pytest` tests | Reproducible end-to-end execution, DOCX/chart builders, automated verification |

### 4.6 Concrete Faithfulness & Factual Grounding Protocol (Examiner Review Closure #2)
To operationalize **"Faithfulness"** and **"Factual Grounding"** for Agent 5's Phase 5–6 `Ollama Llama-3.2-3B` narratives in the Primary Evaluation Metrics table:
1. **Stage A — Deterministic Claim-to-SHAP & Telemetry Audit:** Automated entity/numeric extraction verifies every cited USD amount, count, feature name, and precedent `case_id` against validated Pydantic state (`MultiTypologyAlertPayload`, `TreeShapExplanation`, `RetrievalResult`), measuring **Numeric & Entity Grounding Precision (`NEGP >= 0.98`)**, **Hallucination Rate (`1 - NEGP`)**, and **SHAP Sign/Rank Consistency (`SRC = 1.00`)**.
2. **Stage B — Automated NLI Entailment Check:** Each atomic sentence $s_i$ in the drafted note is evaluated against serialized state premise $E$ via a local cross-encoder NLI model (**NLI Entailment Rate $\ge 0.95$**, **Contradiction Rate $= 0.00$**).
3. **Stage C — Stratified Human-Expert Rubric (`n = 100`):** Dual-rater `0–2` audit across *Attribution Fidelity*, *Zero Fabricated Facts*, and *Compliance Neutrality* validated via Cohen's $\kappa$.

### 4.7 Demonstration Prototype, Reproducibility & Threats to Validity
- **Latency & Prototype (`midsem_app.py`):** 50-case decoupled latency is **33.959 ms p50 / 37.024 ms p95** (`Agent 1`: `0.020 ms`, `Agent 2`: `1.357 ms`, `TreeSHAP`: `9.012 ms`, `Agent 3`: `23.445 ms`). Live Streamlit server probed HTTP 200; **13** audit events verified (`Chain Valid: True`); **14/14 `pytest` tests** pass; **0 `flake8` issues**.
- **Threats to Validity:** (i) PaySim simulator balance-zeroing inflates raw PaySim PR-AUC (`1.0`), mitigated by noisy 15k multi-typology testing; (ii) synthetic `APP`/`ATO`/`MULE`/`CNP` patterns may not capture all real-world adversarial drift (stretch Kaggle replication planned in Phase 6 if schedule permits); (iii) `Agent 4`, `Agent 6`, and `Ollama` async drafting are scheduled for Phase 5.

![Decoupled Latency Profile and BITS Dissertation Timeline](figures/chart_latency_gantt.png)

---

## 5. Plan of Work & Remaining Phases (Phases 5–7)

![Figure 4: Research Methodology, Experimental Protocol & Four-Way Ablation Framework](figures/figure4_methodology.png)

- **Phase 5 (26 Dec 2026 – 15 Jan 2027):** Implement `Agent 4` deterministic cross-channel heuristics (`G4` dual-path hold), `Agent 6` `CWU@K` prioritiser, full LangGraph `StateGraph` with interruptible HITL gates `G1–G6`, asynchronous `Ollama Llama-3.2-3B` drafting (3-retry Pydantic guard + extractive template fallback), and 6-panel investigator UI.
- **Phase 6 (16 Jan – 28 Jan 2027):** Run 4-way ablations (**A**: `CWU@K` vs. raw ML; **B**: ChromaDB vs. BM25; **C**: Cross-channel `Agent 4 + G4` vs. single-channel; **D**: Sync vs. async LLM under 1,000-alert burst) and execute the 3-stage Faithfulness/Grounding audit.
- **Phase 7 (29 Jan – 05 Mar 2027):** Compile final M.Tech. dissertation thesis, incorporate supervisor/examiner revisions, freeze artifacts, and defend final viva on **5 March 2027**.

---

## 6. Literature References (Examiner Review Closure #3: `[1]`–`[14]`)

1. A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, and G. Bontempi, "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy," *IEEE Trans. Neural Networks and Learning Systems*, vol. 29, no. 8, pp. 3784–3797, 2018. doi: `10.1109/TNNLS.2017.2736643`.
2. M. Carminati, R. Caron, F. Maggi, I. Epifani, and S. Zanero, "BankSealer: A Decision Support System for Online Banking Fraud Analysis and Investigation," *Computers & Security*, vol. 53, pp. 175–186, 2015. doi: `10.1016/j.cose.2015.04.002`.
3. S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 4765–4774, 2017.
4. E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, "PaySim: A Financial Mobile Money Simulator for Fraud Detection," in *Proc. 28th European Modelling and Simulation Symposium (EMSS)*, pp. 249–255, 2016.
5. G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 3146–3154, 2017.
6. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 9459–9474, 2020.
7. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," in *Proc. EMNLP*, pp. 3982–3992, 2019.
8. LangChain, "LangGraph: Building Stateful, Multi-Actor Applications with LLMs," Technical Documentation, 2024.
9. U. Zafar and F. Wu, "Methodological Challenges in Explainable AI for Fraud Detection: A Systematic Literature Review," *Artificial Intelligence Review*, vol. 59, article 115, 2026. doi: `10.1007/s10462-026-11516-7`.
10. A. C. Bahnsen, D. Aouada, and B. Ottersten, "Example-dependent cost-sensitive decision trees," *Expert Systems with Applications*, vol. 42, no. 19, pp. 6609–6619, 2015. doi: `10.1016/j.eswa.2015.04.042`.
11. S. Höppner, B. Baesens, W. Verbeke, and T. Verdonck, "Instance-dependent cost-sensitive learning for detecting transfer fraud," *European Journal of Operational Research*, vol. 297, no. 1, pp. 291–300, 2022. doi: `10.1016/j.ejor.2021.05.028`.
12. F. Carcillo, Y.-A. Le Borgne, O. Caelen, and G. Bontempi, "Streaming Active Learning Strategies for Real-Life Credit Card Fraud Detection: Assessment and Visualization," *Int. J. Data Science and Analytics*, vol. 5, pp. 285–300, 2018. doi: `10.1007/s41060-018-0116-z`.
13. M. Tiwari, Y. Zhou, J. R. Lee, K. N. Naraspuram, M. Bewong, and V. Rathore, "Generative AI and financial crimes: a quantitative systematic literature review," *Crime Science*, vol. 15, no. 1, article 5, 2026. doi: `10.1186/s40163-026-00268-y`.
14. O. D. Iguodala and A. Oyiborhoro, "AI-Powered Anti-Money Laundering (AML) and fraud detection - enhancing financial security through intelligent fraud detection," *World Journal of Advanced Research and Reviews*, vol. 26, no. 2, pp. 3702–3714, 2025. doi: `10.30574/wjarr.2025.26.2.0637`.
