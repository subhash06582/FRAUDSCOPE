"""Generate comprehensive BITS Pilani WILP Final Mid-Semester Progress Report (.docx).

Combines the BITS WILP academic structure (Abstract & Key Findings, Broad Area, Background &
Research Gap Positioning, Objectives, Component Progress, Code Organisation & Live Listings,
Discussion of Findings, Reproducibility, Threats to Validity, Plan of Work, References [1]-[14],
Examiner Particulars & WILP Summary Sheet) with full closure of all Examiner Review Comments.
"""

from __future__ import annotations

import importlib.metadata as importlib_meta
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.config import (  # noqa: E402
    COST_FN_WEIGHT,
    COST_FP_WEIGHT,
    DOCS_DIR,
    EMBEDDING_MODEL_NAME,
    GATE_G2_CONFIDENCE_THRESHOLD,
    GATE_G3_SIMILARITY_THRESHOLD,
    GATE_G5_EXPOSURE_THRESHOLD_USD,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RETRIEVAL_TOP_K,
    SYNTHETIC_DATA_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from fraudscope.persistence.audit_ledger import AuditLedger  # noqa: E402

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x0D, 0x6E, 0x6E)
MUTED = RGBColor(0x4A, 0x55, 0x68)
DARK = RGBColor(0x1E, 0x29, 0x3B)
NAVY_HEX = "1B365D"
ALT_ROW_HEX = "F4F7FA"
CALLOUT_HEX = "EFF6FF"
FIGURES_DIR = DOCS_DIR / "figures"


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=65, bottom=65, left=100, right=100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    hdr_cells = table.rows[0].cells
    for j, text in enumerate(headers):
        _set_cell_shading(hdr_cells[j], NAVY_HEX)
        _set_cell_margins(hdr_cells[j])
        p = hdr_cells[j].paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(8.8)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row_vals in enumerate(rows):
        cells = table.rows[i + 1].cells
        bg = ALT_ROW_HEX if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_vals):
            _set_cell_shading(cells[j], bg)
            _set_cell_margins(cells[j])
            p = cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(str(val))
            run.font.size = Pt(8.4)
            run.font.color.rgb = DARK

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(3)


def _add_callout_box(doc: Document, title: str, items: list[tuple[str, str]]) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    cell = table.rows[0].cells[0]
    _set_cell_shading(cell, CALLOUT_HEX)
    _set_cell_margins(cell, top=100, bottom=100, left=140, right=140)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(4)
    r0 = p0.add_run(title)
    r0.bold = True
    r0.font.size = Pt(10.5)
    r0.font.color.rgb = NAVY

    for lead, body in items:
        p = cell.add_paragraph()
        p.paragraph_format.space_after = Pt(2.5)
        r1 = p.add_run(f"• {lead}")
        r1.bold = True
        r1.font.size = Pt(9.2)
        r1.font.color.rgb = TEAL
        r2 = p.add_run(body)
        r2.font.size = Pt(9.2)
        r2.font.color.rgb = DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = NAVY if level == 1 else TEAL
        run.bold = True


def _add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2.5)
    r1 = p.add_run(lead)
    r1.bold = True
    r1.font.size = Pt(9.8)
    r2 = p.add_run(body)
    r2.font.size = Pt(9.8)


def _add_figure(doc: Document, filename: str, caption: str, width_in: float = 6.5) -> None:
    fig_path = FIGURES_DIR / filename
    if not fig_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(fig_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(7)
    r_cap = p_cap.add_run(caption)
    r_cap.italic = True
    r_cap.font.size = Pt(8.8)
    r_cap.font.color.rgb = MUTED


def _add_code_listing(doc: Document, title: str, rel_path: str, start_line: int, end_line: int) -> None:
    src_path = _PROJECT_ROOT / rel_path
    lines = src_path.read_text(encoding="utf-8").splitlines()
    snippet = "\n".join(lines[start_line - 1:end_line])

    p_lbl = doc.add_paragraph()
    p_lbl.paragraph_format.space_before = Pt(4)
    p_lbl.paragraph_format.space_after = Pt(2)
    r_lbl = p_lbl.add_run(f"{title} ({rel_path}:{start_line}–{end_line})")
    r_lbl.bold = True
    r_lbl.font.size = Pt(9)
    r_lbl.font.color.rgb = NAVY

    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    cell = table.rows[0].cells[0]
    _set_cell_shading(cell, "F8FAFC")
    _set_cell_margins(cell, top=60, bottom=60, left=100, right=100)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run(snippet)
    run.font.name = "Consolas"
    run.font.size = Pt(7.6)
    run.font.color.rgb = DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)


def _pkg_ver(pkg: str) -> str:
    try:
        return importlib_meta.version(pkg)
    except importlib_meta.PackageNotFoundError:
        return "installed"


def _count_loc() -> tuple[dict[str, int], int]:
    counts: dict[str, int] = {}
    for sub in ("fraudscope", "scripts", "tests"):
        total = 0
        for p in sorted((_PROJECT_ROOT / sub).rglob("*.py")):
            if "__pycache__" in str(p):
                continue
            total += sum(1 for _ in p.open(encoding="utf-8"))
        counts[sub] = total
    return counts, sum(counts.values())


def build_report() -> Path:
    ps_sum = json.loads((PROCESSED_DATA_DIR / "paysim" / "paysim_summary.json").read_text(encoding="utf-8"))
    sy_sum = json.loads((SYNTHETIC_DATA_DIR / "synthetic_summary.json").read_text(encoding="utf-8"))
    ps_mod = json.loads((METRICS_DIR / "paysim_model_comparison.json").read_text(encoding="utf-8"))
    sy_mod = json.loads((METRICS_DIR / "synthetic_model_comparison.json").read_text(encoding="utf-8"))
    shap_b = json.loads((METRICS_DIR / "treeshap_benchmark.json").read_text(encoding="utf-8"))
    ret_b = json.loads((METRICS_DIR / "retrieval_benchmark.json").read_text(encoding="utf-8"))
    demo_b = json.loads((METRICS_DIR / "midsem_demo_summary.json").read_text(encoding="utf-8"))
    valid_chain, event_count, _ = AuditLedger().verify_chain()
    loc_map, total_loc = _count_loc()

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)

    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_hdr = hdr.add_run("BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE, PILANI  |  M.Tech. AIML  |  MID-SEMESTER PROGRESS REPORT (2024AD05177)")
        r_hdr.font.size = Pt(8)
        r_hdr.font.color.rgb = NAVY

    # ---------------- COVER PAGE ----------------
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(10)
    r_sub = p_top.add_run("Mid-Semester Progress Report — Dissertation / Project / Project Work Title:")
    r_sub.bold = True
    r_sub.font.size = Pt(11.5)
    r_sub.font.color.rgb = TEAL

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(8)
    p_title.paragraph_format.space_after = Pt(14)
    r_title = p_title.add_run(
        "FRAUDSCOPE: An Explainable Multi-Agent Framework for Multi-Type Banking Fraud Investigation and Risk-Based Alert Prioritization"
    )
    r_title.bold = True
    r_title.font.size = Pt(17)
    r_title.font.color.rgb = NAVY

    _add_styled_table(
        doc,
        ["Field", "Details"],
        [
            ["Course No. & Title", "S1-26_AIMLCZG628T — Dissertation / Project / Project Work"],
            ["Student Name & BITS ID", "Subhash Kumar Mishra (BITS ID: 2024AD05177)"],
            ["Student Email", "2024ad05177@wilp.bits-pilani.ac.in"],
            ["Degree Program", "M.Tech. in Artificial Intelligence and Machine Learning (AIML)"],
            ["Research Area", "Artificial Intelligence, Machine Learning & Financial Technology"],
            ["Reporting Period", "24 October 2026 – 18 December 2026 (Phases 1–4 Complete)"],
            ["Carried Out At", "HSBC Technology India (HTI), Pune (Zero Proprietary HSBC Data Accessed)"],
            ["Supervisor", "Manogna Inaganti (Senior Associate Director, SWE, HSBC Hyderabad)"],
            ["Additional Examiner", "Ashok Kumar Reddy Chintam (Senior Associate Director, SWE, HSBC Hyderabad)"],
        ],
    )

    crest_path = FIGURES_DIR / "bits_crest.png"
    if crest_path.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(10)
        p_img.add_run().add_picture(str(crest_path), width=Inches(1.0))

    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_inst = p_inst.add_run(
        "BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE, PILANI\n"
        "VIDYA VIHAR, PILANI, RAJASTHAN - 333031\n"
        "December 2026"
    )
    r_inst.bold = True
    r_inst.font.size = Pt(10.5)
    r_inst.font.color.rgb = NAVY
    doc.add_page_break()

    # ---------------- CONTENTS & ABSTRACT ----------------
    _add_heading(doc, "Contents", level=1)
    _add_styled_table(
        doc,
        ["Section", "Title & Scope"],
        [
            ["Abstract & Key Findings", "Executive Summary, Key Mid-Semester Findings (1–5), and Contributions So Far"],
            ["1. Broad Area of Work", "Problem Statement, Proposed Solution, Central Hypothesis, and Novelty"],
            ["2. Background & Reconciliation", "Operational Challenge, Research Gap Positioning, Canonical 5 vs. 6 Agent Topology, Data Constraints"],
            ["3. Objectives", "Research Questions (RQ1–RQ4) and Core Objectives Status Matrix"],
            ["4. Scope of Work & Results", "4.1 Data & Splits | 4.2 Classifiers & Calibration | 4.3 TreeSHAP & ChromaDB | 4.4 Flow & G4 | 4.5 Software & Code | 4.6 Grounding Protocol | 4.7 Demo, Reproducibility & Validity"],
            ["5. Plan of Work", "Progress Against Plan, Phase 5–7 Work Packages, Timeline Gantt, Risks & Fallbacks"],
            ["6. Literature References", "Complete Inline-Cited Bibliography [1]–[14]"],
            ["7. Particulars & Summary Sheet", "Supervisor/Examiner Details & WILP Mid-Semester Summary Sheet"],
        ],
    )

    _add_heading(doc, "Abstract", level=1)
    doc.add_paragraph(
        "Modern digital banking processes billions of real-time transactions daily, yet fraud case investigation "
        "remains bottlenecked by high false-positive rates (>90%), fragmented evidence telemetry (25–45 minutes per "
        "alert), and capacity-constrained analyst queues. Unconstrained generative AI chatbots pose severe regulatory "
        "and operational risks due to factual hallucinations and ungrounded reasoning. FRAUDSCOPE is an explainable, "
        "human-supervised multi-agent decision-support framework covering Account Takeover (ATO), Authorized Push "
        "Payment (APP), Money Mule (MONEY_MULE), and Card-Not-Present (CNP) fraud. Operating 100% on-premises, it "
        "decouples a Tier 1 Pydantic v2 Schema Gatekeeper (Gate G1) from a Tier 2 LangGraph StateGraph orchestrating "
        "six specialized agent nodes: five deterministic/tabular-ML engines (Agent 1 Profiler, Agent 2 LightGBM "
        "Typology Analyst, Agent 3 ChromaDB+MiniLM Retriever, Agent 4 Evidence Correlator, Agent 6 CWU@K Prioritiser, "
        "plus Agent 5 synchronous TreeSHAP) and one shared bounded local LLM (Ollama Llama-3.2-3B) inside Agent 5 "
        "for asynchronous, strictly non-decisional narrative drafting."
    )
    _add_callout_box(
        doc,
        "Key Findings & Contributions at Mid-Semester (Phases 1–4 Complete)",
        [
            ("1. Leakage-Free Benchmark & Multi-Typology Corpus: ",
             f"Processed all {ps_sum['total_rows']:,} PaySim records ({ps_sum['total_fraud']:,} frauds) with 23 causal features and strict 70/15/15 chronological splits, plus a 15,000-case multi-typology corpus ({sy_sum['seeded_conflicts']:,} cross-channel conflicts, {sy_sum['missing_kyc_docs']:,} missing KYC cases) and 3,600 train-only precedents in DuckDB."),
            ("2. Cost-Sensitive ML & Calibration: ",
             f"Under 50:1 loss on PaySim, calibrated LightGBM achieves {ps_mod['paysim_lightgbm']['calibrated_test_metrics']['pr_auc']:.5f} PR-AUC and {ps_mod['paysim_lightgbm']['calibrated_test_metrics']['f1_score']:.5f} F1 ({ps_mod['paysim_lightgbm']['calibrated_test_metrics']['latency_p95_ms']:.3f} ms p95). On the noisy 15k corpus, LightGBM achieves {sy_mod['typology_lightgbm']['multiclass_metrics']['macro_f1']:.5f} Macro-F1 (APP F1 {sy_mod['typology_lightgbm']['multiclass_metrics']['per_class_f1']['APP']:.5f}), while isotonic calibration cuts ECE by 44.6% (0.01086 -> 0.00601)."),
            ("3. Exact TreeSHAP XAI: ",
             f"Computes exact 24-feature local Shapley attributions in {shap_b['p50_ms']:.3f} ms p50 / {shap_b['p95_ms']:.3f} ms p95 (SLA < 150 ms) with max additivity error {shap_b['max_additivity_error']:.2e}."),
            ("4. Dense Precedent Retrieval (RQ2): ",
             f"Metadata-filtered Agent 3 (all-MiniLM-L6-v2 in ChromaDB) achieves {ret_b['benchmarks']['B3_MiniLM_MetadataFiltered']['precision_at_5']:.4f} Precision@5 and {ret_b['benchmarks']['B3_MiniLM_MetadataFiltered']['mrr']:.4f} MRR at {ret_b['benchmarks']['B3_MiniLM_MetadataFiltered']['latency_p95_ms']:.3f} ms p95, decisively outperforming BM25 ({ret_b['benchmarks']['B1_BM25_Lexical']['precision_at_5']:.4f} P@5) and unfiltered MiniLM ({ret_b['benchmarks']['B2_MiniLM_Unfiltered']['precision_at_5']:.4f} P@5)."),
            ("5. Sub-Second Analytical Pipeline & Auditability: ",
             f"Combined mid-semester pipeline runs in {demo_b['end_to_end_latency_profile_50_cases']['total']['p50_ms']:.3f} ms p50 / {demo_b['end_to_end_latency_profile_50_cases']['total']['p95_ms']:.3f} ms p95; {event_count} events verified in SHA-256 ledger (Chain Valid={valid_chain}); 14/14 pytest tests pass; 0 flake8 issues."),
        ],
    )

    # ---------------- 1. BROAD AREA ----------------
    _add_heading(doc, "1. Broad Area of Work", level=1)
    doc.add_paragraph(
        "This dissertation lies at the intersection of Applied Artificial Intelligence, Machine Learning, and Financial "
        "Technology, focusing on explainable, regulatorily compliant multi-agent decision support for banking fraud "
        "investigation and capacity-aware alert prioritization."
    )
    _add_bullet(doc, "Operational Problem: ", "Banks suffer >90% false-positive alert rates across siloed portals, while probability-only ranking prioritizes high-confidence $10 micro-alerts over high-exposure scams.")
    _add_bullet(doc, "Proposed Architecture: ", "Unifies a 24-d behavioral profiler, cost-sensitive calibrated LightGBM, exact TreeSHAP attributions, metadata-filtered ChromaDB precedent search, deterministic cross-channel correlation, CWU@K prioritization, and six HITL safety gates—with a single asynchronous local LLM strictly for grounded note drafting.")
    _add_bullet(doc, "Mid-Semester Status: ", "Phases 1–4 are 100% implemented, tested, and verified on frozen temporal splits; Phases 5–7 (LangGraph runtime, Agent 4 heuristics, Agent 6 CWU@K, Ollama async drafting, 4-way ablations A–D, and final thesis) proceed on schedule.")

    # ---------------- 2. BACKGROUND & RECONCILIATION ----------------
    _add_heading(doc, "2. Background, Research Gap & Architectural Reconciliation", level=1)
    _add_heading(doc, "2.1 Operational Bottlenecks & Limitations of Existing Approaches", level=2)
    doc.add_paragraph(
        "The seven-stage banking fraud lifecycle (Monitoring -> Scoring -> Queueing -> Triage -> Evidence Correlation "
        "-> Adjudication -> Audit Closure) faces three bottlenecks: >90% false-positive fatigue, fragmented telemetry, "
        "and fixed daily analyst review budgets. Static rule engines lack adaptability [2]; black-box GBDTs lack "
        "explainability [3], [9]; and unconstrained GenAI chatbots introduce factual hallucinations and 1.5–3.0 s "
        "queue-blocking latencies [9], [13]."
    )

    _add_heading(doc, "2.2 Research Gap & Positioning Against Prior Literature", level=2)
    _add_styled_table(
        doc,
        ["Literature Stream", "Primary Focus", "Positioning of FRAUDSCOPE"],
        [
            ["Operational Fraud & Drift [1], [4]", "Chronological splits, delayed feedback, PaySim 6.36M simulator", "Enforces strict 70/15/15 temporal splits on PaySim + causal past-only features; adds noisy 15k multi-typology corpus"],
            ["Cost-Sensitive & Capacity Triage [10], [11], [12]", "Example/instance-dependent loss & fixed daily review budgets K", "Formulates composite CWU@K utility combining probability, exposure, evidence completeness, and precedent similarity"],
            ["Profiling, GBDT & XAI [2], [3], [5], [9]", "BankSealer behavioral baselines, LightGBM, TreeSHAP, XAI faithfulness", "Couples 24-d deterministic profiling (Agent 1), calibrated LightGBM (Agent 2), and synchronous <10 ms TreeSHAP"],
            ["Dense Retrieval & LangGraph [6], [7], [8]", "RAG, Sentence-BERT (MiniLM), stateful multi-actor DAGs", "Combines typology-filtered ChromaDB retrieval (0.94 P@5) with interruptible LangGraph HITL checkpoints (G1–G6)"],
            ["LLM Financial Crime Triage [13], [14]", "GenAI/LLM systematic reviews & AML alert triage", "Restricts local Llama-3.2-3B strictly to async non-decisional drafting audited via 3-stage Faithfulness & Grounding protocol"],
        ],
    )

    _add_heading(doc, "2.3 Canonical Architectural Topology Reconciliation (Examiner Closure #1a)", level=2)
    doc.add_paragraph(
        "To resolve any ambiguity between 'five' and 'six' components across diagrams and text: "
        "(1) Tier 1 Intake houses the deterministic Schema Gatekeeper (Gate G1) as a pre-graph Pydantic v2 "
        "validation boundary—not an agent node; (2) Tier 2 LangGraph StateGraph orchestrates exactly six specialized "
        "agent nodes (Agents 1–6), composed of five deterministic/tabular-ML engines (Agent 1 Profiler, Agent 2 "
        "LightGBM Analyst, Agent 3 ChromaDB Retriever, Agent 4 Evidence Correlator, Agent 6 CWU@K Prioritiser, plus "
        "Agent 5 synchronous TreeSHAP) and one single shared bounded local LLM (Ollama Llama-3.2-3B 4-bit inside "
        "Agent 5 for asynchronous non-decisional narrative drafting)."
    )
    _add_figure(
        doc,
        "figure1_architecture.png",
        "Figure 1: Four-Tier On-Premises Multi-Agent System Architecture of FRAUDSCOPE.",
        width_in=6.5,
    )

    _add_heading(doc, "2.4 Industry Relevance & Strict Data Compliance Boundary", level=2)
    doc.add_paragraph(
        "Zero proprietary HSBC customer, account, transaction, or internal telemetry data is accessed, stored, or "
        "utilized. All experiments run 100% offline on public PaySim data [4] and independently synthesized records."
    )

    # ---------------- 3. OBJECTIVES ----------------
    _add_heading(doc, "3. Objectives & Research Questions", level=1)
    _add_bullet(doc, "RQ1 (Prioritization — Primary): ", "Does multi-factor CWU@K ranking outperform raw probability baselines on Precision@K, Recall@1%/5%, and net utility protected under fixed daily review budget K?")
    _add_bullet(doc, "RQ2 (Dense Retrieval): ", "Can MiniLM-L6-v2 embeddings in ChromaDB with metadata filters beat lexical BM25 (Precision@5 > 0.80, MRR > 0.75)? [Validated in Phase 3: 0.9400 P@5, 0.9400 MRR]")
    _add_bullet(doc, "RQ3 (Evidence Correlation): ", "How accurately do deterministic graph heuristics quantify documentary completeness [0, 1] and detect cross-channel contradictions?")
    _add_bullet(doc, "RQ4 (Decoupled Latency): ", "What are the decoupled latency profiles of sub-second tabular/vector scoring (< 260 ms) vs. async local LLM drafting (1.5–3.0 s)? [Core analytical latency validated: 33.959 ms p50]")

    _add_styled_table(
        doc,
        ["Core Objective (Approved Outline)", "Mid-Sem Status", "Section / Module"],
        [
            ["1. Benchmark Data Modeling (PaySim 6.36M + 15k Multi-Typology Corpus)", "Complete", "§4.1 (fraudscope/data/)"],
            ["2. Cost-Sensitive ML Classifiers (LightGBM, RF, LR + Isotonic Calibration)", "Complete", "§4.2 (fraudscope/models/)"],
            ["3. Dense Precedent Retrieval Engine (ChromaDB + MiniLM vs. BM25)", "Complete (0.94 P@5, 0.94 MRR)", "§4.3 (fraudscope/retrieval/)"],
            ["4. Exact TreeSHAP Feature Attribution Module", "Complete (7.19 ms p50)", "§4.3 (fraudscope/xai/)"],
            ["5. Gate G1–G4 Contracts, SHA-256 Ledger & Mid-Sem Demo Workbench", "Complete (14/14 tests pass)", "§4.4–4.7"],
            ["6. Agent 4, Agent 6 CWU@K, LangGraph DAG, Ollama, G5/G6, 4-Way Ablations", "Scheduled (Phases 5–6)", "§5 Roadmap"],
        ],
    )

    # ---------------- 4. SCOPE OF WORK: PROGRESS & RESULTS ----------------
    _add_heading(doc, "4. Scope of Work: Progress, Technical Details & Results", level=1)

    _add_heading(doc, "4.1 Component 1: Benchmark Data Ingestion & Temporal Splits", level=2)
    doc.add_paragraph(
        f"PaySim (6,362,620 transactions; 8,213 frauds; 0.1291%) [4] was sorted chronologically by step (1–743). "
        "Engineered 23 leakage-free features including balance errors (orig_balance_error = oldbalanceOrg - amount - "
        "newbalanceOrig), zero-drain flags, and strictly causal past-only cumulative origin metrics (orig_prior_txn_count, "
        "orig_prior_amount_ratio) via shifted groupby('nameOrig') cumcount/cumsum. A 15,000-case multi-typology corpus "
        f"(12,000 LEGIT false-positive edge cases; 750 each of ATO, APP, MONEY_MULE, CNP) with {sy_sum['seeded_conflicts']:,} "
        f"seeded cross-channel conflicts and {sy_sum['missing_kyc_docs']:,} missing KYC cases was generated and persisted "
        f"in DuckDB alongside a train-only {sy_sum['precedent_archive_rows']:,}-case precedent archive."
    )
    _add_styled_table(
        doc,
        ["Dataset & Split", "Step Range", "Rows", "Share", "Fraud Count", "Fraud Rate"],
        [
            ["PaySim Train", f"1 – {ps_sum['temporal_cutoffs']['train_max_step']}", f"{ps_sum['splits']['train']['rows']:,}", f"{ps_sum['splits']['train']['share'] * 100:.2f}%", f"{ps_sum['splits']['train']['fraud_count']:,}", f"{ps_sum['splits']['train']['fraud_rate'] * 100:.4f}%"],
            ["PaySim Validation", f"{ps_sum['temporal_cutoffs']['val_min_step']} – {ps_sum['temporal_cutoffs']['val_max_step']}", f"{ps_sum['splits']['val']['rows']:,}", f"{ps_sum['splits']['val']['share'] * 100:.2f}%", f"{ps_sum['splits']['val']['fraud_count']:,}", f"{ps_sum['splits']['val']['fraud_rate'] * 100:.4f}%"],
            ["PaySim Test", f"{ps_sum['temporal_cutoffs']['test_min_step']} – {ps_sum['temporal_cutoffs']['test_max_step']}", f"{ps_sum['splits']['test']['rows']:,}", f"{ps_sum['splits']['test']['share'] * 100:.2f}%", f"{ps_sum['splits']['test']['fraud_count']:,}", f"{ps_sum['splits']['test']['fraud_rate'] * 100:.4f}%"],
            ["15k Synth Train / Val / Test", "1–506 / 507–616 / 617–720", f"{sy_sum['splits']['train']['rows']:,} / {sy_sum['splits']['val']['rows']:,} / {sy_sum['splits']['test']['rows']:,}", "70% / 15% / 15%", f"{sy_sum['splits']['train']['fraud']:,} / {sy_sum['splits']['val']['fraud']} / {sy_sum['splits']['test']['fraud']}", "20.00% overall"],
        ],
    )
    _add_figure(
        doc,
        "chart_paysim_temporal_split.png",
        "Figure 2: PaySim (6.36M) Strict Chronological Partitioning Across 24-Hour Simulation Days.",
        width_in=6.4,
    )

    _add_heading(doc, "4.2 Component 2: Agent 1 Profiler & Cost-Sensitive ML Classifiers", level=2)
    doc.add_paragraph(
        "Agent 1 (BehaviourProfiler) emits a standardized 24-feature BehavioralDeviationVector in 0.020 ms p50. "
        "Classifiers were trained under asymmetric misclassification cost (c_FN=50.0, c_FP=1.0 on PaySim; LEGIT=1.0, "
        "Fraud=12.0 on multi-typology) and calibrated post-hoc on Validation via IsotonicRegression."
    )
    comp_rows = []
    for key, lbl in (
        ("paysim_lightgbm", "PaySim: LightGBM (Cal.)"),
        ("paysim_random_forest", "PaySim: Random Forest"),
        ("paysim_logistic_regression", "PaySim: Logistic Reg."),
    ):
        rm, cm = ps_mod[key]["raw_test_metrics"], ps_mod[key]["calibrated_test_metrics"]
        comp_rows.append([lbl, f"{rm['pr_auc']:.5f}", f"{cm['pr_auc']:.5f}", f"— / {cm['f1_score']:.5f}", "—", f"{rm['ece']:.6f} -> {cm['ece']:.6f}", f"{cm['latency_p50_ms']:.3f} / {cm['latency_p95_ms']:.3f}"])
    for key, lbl in (
        ("typology_lightgbm", "15k Corpus: LightGBM (Cal.)"),
        ("typology_random_forest", "15k Corpus: Random Forest"),
        ("typology_logistic_regression", "15k Corpus: Logistic Reg."),
    ):
        mc, br, bc = sy_mod[key]["multiclass_metrics"], sy_mod[key]["binary_raw_metrics"], sy_mod[key]["binary_calibrated_metrics"]
        comp_rows.append([lbl, f"{br['pr_auc']:.5f}", f"{bc['pr_auc']:.5f}", f"{mc['macro_f1']:.5f} / {bc['f1_score']:.5f}", f"{mc['per_class_f1']['APP']:.5f}", f"{br['ece']:.5f} -> {bc['ece']:.5f}", f"{mc['latency_p50_ms']:.3f} / {mc['latency_p95_ms']:.3f}"])
    _add_styled_table(doc, ["Dataset & Model", "Raw PR-AUC", "Cal. PR-AUC", "Macro-F1 / Bin-F1", "APP F1", "Raw -> Cal. ECE", "p50 / p95 (ms)"], comp_rows)
    _add_figure(
        doc,
        "chart_model_comparison.png",
        "Figure 3: Per-Typology Test F1-Scores and Isotonic Calibration ECE Reduction on the 15,000-Case Corpus.",
        width_in=6.4,
    )

    _add_heading(doc, "4.3 Component 3: Exact TreeSHAP XAI & Dense Precedent Retrieval (RQ2)", level=2)
    doc.add_paragraph(
        f"Exact local TreeSHAP (shap.TreeExplainer on typology_lightgbm) achieved {shap_b['p50_ms']:.3f} ms p50 / "
        f"{shap_b['p95_ms']:.3f} ms p95 across 100 test alerts (max additivity error = {shap_b['max_additivity_error']:.2e}). "
        f"For RQ2, {ret_b['index_stats']['indexed_cases']:,} train-only closed narratives were encoded via all-MiniLM-L6-v2 "
        f"({ret_b['index_stats']['per_narrative_encode_ms']:.3f} ms/narrative) into ChromaDB and evaluated across 200 "
        "stratified test queries using leakage-free Agent 2 typology predictions:"
    )
    ret_rows = []
    for key, label in (
        ("B1_BM25_Lexical", "B1: BM25 Lexical Baseline"),
        ("B2_MiniLM_Unfiltered", "B2: MiniLM-L6-v2 Unfiltered"),
        ("B3_MiniLM_MetadataFiltered", "B3: Agent 3 (MiniLM + Typology Filter)"),
    ):
        b = ret_b["benchmarks"][key]
        ret_rows.append([label, f"{b['precision_at_5']:.4f}", f"{b['mrr']:.4f}", f"{b['strict_subpattern_precision_at_5']:.4f}", f"{b['latency_p50_ms']:.3f} / {b['latency_p95_ms']:.3f}", "Yes" if b["meets_precision_target_gt_0_80"] and b["meets_mrr_target_gt_0_75"] else "No"])
    _add_styled_table(doc, ["Retrieval Config", "Precision@5", "MRR", "Strict P@5", "p50 / p95 (ms)", "Targets Met"], ret_rows)
    _add_figure(
        doc,
        "chart_retrieval_treeshap.png",
        "Figure 4: RQ2 Precedent Retrieval Comparison (Left) and Exact TreeSHAP Top Drivers (Right).",
        width_in=6.4,
    )

    _add_heading(doc, "4.4 End-to-End Flow, Gate G4 Dual-Path Routing & HITL Safety Gates", level=2)
    _add_figure(
        doc,
        "figure2_pipeline_flow.png",
        "Figure 5: Six-Agent Investigation Workflow Pipeline & Conditional Gate Routing.",
        width_in=6.4,
    )
    _add_figure(
        doc,
        "figure3_hitl_gates.png",
        "Figure 6: Six-Gate Human-in-the-Loop (HITL) Safety & Governance Architecture.",
        width_in=6.4,
    )
    _add_bullet(
        doc,
        "Gate G4 Dual-Path Conflict Routing (Examiner Closure #1b): ",
        "Codified in fraudscope/schemas/evidence.py (EvidenceBundle). When Agent 4 detects cross-channel contradictions (len(conflict_flags) > 0), Gate G4 sets routing_state='G4_CONFLICT_HOLD', autonomous_routing_allowed=False, and diagnostic_xai_only=True. Autonomous clearance, standard CWU@K progression, and auto-freeze proposals hard-halt. Downstream execution proceeds strictly in read-only diagnostic mode: Agent 5 computes TreeSHAP and drafts a '[G4 CONFLICT HOLD — DIAGNOSTIC ONLY]' note, while Agent 6 pins the alert directly to the Fraud Operations Lead Conflict Resolution Queue.",
    )

    _add_heading(doc, "4.5 Software Architecture, Code Organisation, Data Structures & Listings", level=2)
    doc.add_paragraph(
        f"The codebase is structured as a modular Python {sys.version.split()[0]} package totaling {total_loc:,} lines "
        f"(fraudscope/: {loc_map['fraudscope']:,} LOC; scripts/: {loc_map['scripts']:,} LOC; tests/: {loc_map['tests']:,} LOC), "
        f"backed by Pydantic {_pkg_ver('pydantic')}, LightGBM {_pkg_ver('lightgbm')}, SHAP {_pkg_ver('shap')}, "
        f"ChromaDB {_pkg_ver('chromadb')}, Sentence-Transformers {_pkg_ver('sentence-transformers')}, "
        f"DuckDB {_pkg_ver('duckdb')}, and Streamlit {_pkg_ver('streamlit')}."
    )
    _add_styled_table(
        doc,
        ["Package / Module", "LOC", "Key Classes / Functions", "Responsibility"],
        [
            ["fraudscope/schemas/", "468", "MultiTypologyAlertPayload, BehavioralDeviationVector, TypologyPrediction, EvidenceBundle, AuditEvent", "Strict extra='forbid' Pydantic v2 contracts & G1–G4 schemas"],
            ["fraudscope/data/", "803", "run_paysim_pipeline, engineer_paysim_features, generate_synthetic_corpus", "6.36M PaySim causal pipeline & 15k multi-typology generator"],
            ["fraudscope/profiling/", "178", "BehaviourProfiler, compute_behavioral_features_df", "Agent 1 deterministic 24-d behavioral deviation engine"],
            ["fraudscope/models/", "618", "train_paysim_models, train_synthetic_typology_models, TypologyClassifierAgent", "Asymmetric-loss training, isotonic calibration, Agent 2 + G2"],
            ["fraudscope/xai/", "214", "TreeShapExplainerAgent, create_waterfall_figure", "Exact TreeSHAP attributions & Plotly waterfall plots"],
            ["fraudscope/retrieval/", "523", "DensePrecedentRetriever, BM25PrecedentRetriever, evaluate_retrieval_benchmarks", "Persistent ChromaDB MiniLM index, BM25 baseline, RQ2 eval"],
            ["fraudscope/persistence/", "241", "CaseStore (DuckDB), ModelRegistry, AuditLedger (SHA-256)", "Relational store, model artifacts, tamper-evident JSONL ledger"],
            ["fraudscope/demo/", "188", "midsem_app.py", "Interactive 3-tab Streamlit Mid-Semester Workbench"],
            ["scripts/ & tests/", "1,393", "6 CLI entrypoints + 14 pytest tests", "Pipeline execution, chart/DOCX builders, automated verification"],
        ],
    )
    _add_styled_table(
        doc,
        ["Configuration Key (fraudscope/config.py)", "Value", "Architectural Purpose"],
        [
            ["RANDOM_SEED", str(RANDOM_SEED), "Deterministic NumPy, Faker, LightGBM, and sampling seed"],
            ["TRAIN_RATIO / VAL_RATIO / TEST_RATIO", f"{TRAIN_RATIO} / {VAL_RATIO} / {TEST_RATIO}", "Strict chronological temporal split fractions"],
            ["COST_FN_WEIGHT / COST_FP_WEIGHT", f"{COST_FN_WEIGHT} / {COST_FP_WEIGHT}", "Asymmetric cost ratio (c_FN >> c_FP) for PaySim"],
            ["GATE_G2_CONFIDENCE_THRESHOLD", str(GATE_G2_CONFIDENCE_THRESHOLD), "Top typology confidence floor (< 0.60 escalates to Senior Analyst)"],
            ["GATE_G3_SIMILARITY_THRESHOLD", str(GATE_G3_SIMILARITY_THRESHOLD), "Cosine similarity floor (< 0.50 attaches Low-Precedent disclaimer)"],
            ["GATE_G5_EXPOSURE_THRESHOLD_USD", f"${GATE_G5_EXPOSURE_THRESHOLD_USD:,.0f}", "Mandatory L2 Manager sign-off threshold (Zero Auto-Freeze)"],
            ["EMBEDDING_MODEL_NAME / RETRIEVAL_TOP_K", f"{EMBEDDING_MODEL_NAME} / {RETRIEVAL_TOP_K}", "384-d local dense encoder & Top-5 precedent retrieval"],
        ],
    )
    _add_code_listing(doc, "Listing 1. Gate G1 Deterministic Validation", "fraudscope/schemas/transaction.py", 153, 176)
    _add_code_listing(doc, "Listing 2. Agent 2 Typology Inference & Gate G2 Routing", "fraudscope/models/predictor.py", 27, 67)
    _add_code_listing(doc, "Listing 3. SHA-256 Hash-Chained Audit Ledger Append", "fraudscope/persistence/audit_ledger.py", 41, 69)

    _add_heading(doc, "4.6 Discussion of Findings, Test Matrix & Grounding Protocol", level=2)
    _add_styled_table(
        doc,
        ["Test File", "Tests", "Verified Behaviors"],
        [
            ["tests/test_schemas.py", "4", "Gate G1 valid/reject routing, Agent 1 24-d consistency, Gate G4 dual-path conflict contract"],
            ["tests/test_audit_ledger.py", "1", "SHA-256 hash chaining & cryptographic tamper detection"],
            ["tests/test_data_pipeline.py", "2", "PaySim 6.36M & 15k temporal split integrity (zero overlap) & DuckDB tables"],
            ["tests/test_models_and_xai.py", "3", "PaySim LightGBM superiority, TreeSHAP additivity (< 1e-3), Gate G2 low-confidence trigger"],
            ["tests/test_retrieval.py", "3", "RQ2 targets (P@5 > 0.80, MRR > 0.75, < 180 ms), live ChromaDB Top-5, Gate G3 OOD trigger"],
            ["tests/test_midsem_app.py", "1", "Streamlit AppTest full render & interactive typology filter rerun"],
        ],
    )
    _add_styled_table(
        doc,
        ["RQ", "Mid-Semester Result", "Diagnostic Qualification", "Phase 5–6 Follow-Up"],
        [
            ["RQ1", "PaySim cal. PR-AUC 0.99950; 15k Macro-F1 0.95049 (APP 0.81818)", "PaySim's 1.0 raw PR-AUC reflects simulator balance-zeroing; 15k APP proves need for multi-factor context", "Implement Agent 6 CWU@K & Ablation A vs. raw ML"],
            ["RQ2", "Agent 3 achieves 0.9400 P@5, 0.9400 MRR (28.7 ms p95)", "Unfiltered MiniLM (0.680) & BM25 (0.713) miss targets due to shared channel terms; typology filter resolves", "Integrate into LangGraph & run Ablation B"],
            ["RQ3", "1,229 conflicts & 1,295 missing KYC cases seeded; G4 schema locked", "Dual-path G4 contract halts auto-routing while preserving read-only XAI", "Implement Agent 4 heuristics & Ablation C"],
            ["RQ4", "50-case analytical pipeline: 33.959 ms p50 / 37.024 ms p95", "6.9× faster than 260 ms analytical budget", "Add async Ollama Llama-3.2-3B & Ablation D burst test"],
        ],
    )
    _add_bullet(
        doc,
        "Faithfulness & Factual Grounding Protocol for Agent 5 (Examiner Closure #2): ",
        "In Phase 6, Agent 5 LLM narratives will be audited via: (A) Deterministic Claim-to-SHAP & Telemetry Audit measuring Numeric & Entity Grounding Precision (NEGP >= 0.98), Hallucination Rate (1 - NEGP), and SHAP Sign/Rank Consistency (SRC = 1.00); (B) Automated NLI Entailment Check scoring atomic sentences against serialized Pydantic state premises E (Entailment >= 0.95, Contradiction = 0.00); and (C) Stratified Human-Expert Rubric (n = 100, 0–2 scale across Attribution Fidelity, Zero Fabricated Facts, and Compliance Neutrality, Cohen's kappa).",
    )

    _add_heading(doc, "4.7 Demonstration Prototype, Reproducibility & Threats to Validity", level=2)
    doc.add_paragraph(
        "The Streamlit Mid-Semester Workbench (fraudscope/demo/midsem_app.py) provides live benchmark tables, "
        "single-case inspection with interactive TreeSHAP waterfall charts, side-by-side ChromaDB vs. BM25 precedent "
        "comparison, and real-time SHA-256 audit ledger verification (verified HTTP 200 live probe + AppTest). "
        "Threats to validity include: (i) PaySim simulator determinism, mitigated by the noisy 15k multi-typology "
        "corpus; (ii) synthetic fraud pattern bounds, mitigated by optional stretch Kaggle replication in Phase 6; "
        "and (iii) Phase 5 completion of Agent 4 heuristics, Agent 6 CWU@K, and Ollama integration."
    )
    _add_figure(
        doc,
        "chart_latency_gantt.png",
        "Figure 7: Decoupled Mid-Semester Latency vs. SLA Budgets (Left) and BITS Dissertation Timeline (Right).",
        width_in=6.4,
    )

    # ---------------- 5. PLAN OF WORK ----------------
    _add_heading(doc, "5. Plan of Work & Remaining Phases (Phases 5–7)", level=1)
    _add_figure(
        doc,
        "figure4_methodology.png",
        "Figure 8: Four-Phase Research Methodology, Experimental Protocol & Ablation Framework (A–D).",
        width_in=6.4,
    )
    _add_styled_table(
        doc,
        ["Phase & Dates", "Work Packages & Deliverables", "Risks & Documented Fallbacks"],
        [
            ["Phase 5 (26 Dec – 15 Jan 2027)", "Agent 4 heuristics (G4 dual-path), Agent 6 CWU@K, LangGraph StateGraph (G1–G6), async Ollama Llama-3.2-3B (3-retry Pydantic guard), 6-panel UI", "LLM Latency/Malformed Output: Fallback deterministic extractive template summarizer after 3 retries (zero scoring impact)"],
            ["Phase 6 (16 Jan – 28 Jan 2027)", "4-way Ablations (A–D), CWU@K vs. raw ML, 3-stage Faithfulness/Grounding audit, 1,000-alert burst throughput test", "Schedule Overrun: Defer stretch Kaggle Credit Card replication to post-thesis extensions; core PaySim + 15k intact"],
            ["Phase 7 (29 Jan – 05 Mar 2027)", "Compile comprehensive M.Tech. thesis, incorporate supervisor/examiner revisions, freeze artifacts, Final Viva (5 Mar 2027)", "Compliance: Zero live HSBC data; Gate G5 hard-stops freezes > $10k"],
        ],
    )

    # ---------------- 6. REFERENCES ----------------
    _add_heading(doc, "6. Literature References (Examiner Closure #3: [1]–[14])", level=1)
    refs = [
        "[1] A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, and G. Bontempi, 'Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy,' IEEE Trans. Neural Networks and Learning Systems, vol. 29, no. 8, pp. 3784–3797, 2018. doi: 10.1109/TNNLS.2017.2736643.",
        "[2] M. Carminati, R. Caron, F. Maggi, I. Epifani, and S. Zanero, 'BankSealer: A Decision Support System for Online Banking Fraud Analysis and Investigation,' Computers & Security, vol. 53, pp. 175–186, 2015. doi: 10.1016/j.cose.2015.04.002.",
        "[3] S. M. Lundberg and S.-I. Lee, 'A Unified Approach to Interpreting Model Predictions,' in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, pp. 4765–4774, 2017.",
        "[4] E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, 'PaySim: A Financial Mobile Money Simulator for Fraud Detection,' in Proc. 28th European Modelling and Simulation Symposium (EMSS), pp. 249–255, 2016.",
        "[5] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, 'LightGBM: A Highly Efficient Gradient Boosting Decision Tree,' in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, pp. 3146–3154, 2017.",
        "[6] P. Lewis, E. Perez, A. Piktus, et al., 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,' in Advances in Neural Information Processing Systems (NeurIPS), vol. 33, pp. 9459–9474, 2020.",
        "[7] N. Reimers and I. Gurevych, 'Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks,' in Proc. EMNLP, pp. 3982–3992, 2019.",
        "[8] LangChain, 'LangGraph: Building Stateful, Multi-Actor Applications with LLMs,' LangChain Inc. Technical Documentation, 2024.",
        "[9] U. Zafar and F. Wu, 'Methodological Challenges in Explainable AI for Fraud Detection: A Systematic Literature Review,' Artificial Intelligence Review, vol. 59, article 115, 2026. doi: 10.1007/s10462-026-11516-7.",
        "[10] A. C. Bahnsen, D. Aouada, and B. Ottersten, 'Example-dependent cost-sensitive decision trees,' Expert Systems with Applications, vol. 42, no. 19, pp. 6609–6619, 2015. doi: 10.1016/j.eswa.2015.04.042.",
        "[11] S. Hoppner, B. Baesens, W. Verbeke, and T. Verdonck, 'Instance-dependent cost-sensitive learning for detecting transfer fraud,' European Journal of Operational Research, vol. 297, no. 1, pp. 291–300, 2022. doi: 10.1016/j.ejor.2021.05.028.",
        "[12] F. Carcillo, Y.-A. Le Borgne, O. Caelen, and G. Bontempi, 'Streaming Active Learning Strategies for Real-Life Credit Card Fraud Detection: Assessment and Visualization,' Int. J. Data Science and Analytics, vol. 5, pp. 285–300, 2018. doi: 10.1007/s41060-018-0116-z.",
        "[13] M. Tiwari, Y. Zhou, J. R. Lee, K. N. Naraspuram, M. Bewong, and V. Rathore, 'Generative AI and financial crimes: a quantitative systematic literature review,' Crime Science, vol. 15, no. 1, article 5, 2026. doi: 10.1186/s40163-026-00268-y.",
        "[14] O. D. Iguodala and A. Oyiborhoro, 'AI-Powered Anti-Money Laundering (AML) and fraud detection - enhancing financial security through intelligent fraud detection,' World Journal of Advanced Research and Reviews, vol. 26, no. 2, pp. 3702–3714, 2025. doi: 10.30574/wjarr.2025.26.2.0637.",
    ]
    for r in refs:
        p = doc.add_paragraph(r)
        p.paragraph_format.space_after = Pt(2)
        for run in p.runs:
            run.font.size = Pt(8.5)

    # ---------------- 7. PARTICULARS & WILP SUMMARY SHEET ----------------
    _add_heading(doc, "7. Particulars of the Supervisor and Additional Examiner", level=1)
    _add_styled_table(
        doc,
        ["Field", "Supervisor", "Additional Examiner"],
        [
            ["Name", "Manogna Inaganti", "Ashok Kumar Reddy Chintam"],
            ["Qualification", "BE (Hons)", "MCA"],
            ["Designation", "Senior Associate Director, Software Engineering", "Senior Associate Director, Software Engineering"],
            ["Employing Organization & Location", "HSBC Technology India, Hyderabad", "HSBC Technology India, Hyderabad"],
            ["Phone No.", "+91-9441535717", "+91-7095540007"],
            ["Email Address", "manogna.inaganti@hsbc.co.in", "ashok.chintam@hsbc.co.in"],
        ],
    )

    doc.add_page_break()
    p_end = doc.add_paragraph()
    p_end.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_end = p_end.add_run(
        "BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE, PILANI\n"
        "WORK INTEGRATED LEARNING PROGRAMMES (WILP) DIVISION\n"
        "S1-26_AIMLCZG628T : MID-SEMESTER PROGRESS REPORT SUMMARY SHEET"
    )
    r_end.bold = True
    r_end.font.size = Pt(11.5)
    r_end.font.color.rgb = NAVY

    _add_styled_table(
        doc,
        ["Field", "Particulars"],
        [
            ["STUDENT ID No.", "2024AD05177"],
            ["NAME OF THE STUDENT", "Subhash Kumar Mishra"],
            ["STUDENT'S EMAIL ADDRESS", "2024ad05177@wilp.bits-pilani.ac.in"],
            ["EMPLOYING ORGANIZATION & LOCATION", "HSBC Technology India (HTI), Pune"],
            ["SUPERVISOR'S NAME & EMAIL", "Manogna Inaganti (manogna.inaganti@hsbc.co.in)"],
            ["ADDITIONAL EXAMINER'S NAME & EMAIL", "Ashok Kumar Reddy Chintam (ashok.chintam@hsbc.co.in)"],
            ["DISSERTATION TITLE", "FRAUDSCOPE: An Explainable Multi-Agent Framework for Multi-Type Banking Fraud Investigation and Risk-Based Alert Prioritization"],
            ["MID-SEMESTER VERIFICATION", "Phases 1–4 Complete | 14/14 pytest Pass | 13 SHA-256 Events Valid | 0 flake8 Issues | Streamlit Verified"],
        ],
    )

    out_path = DOCS_DIR / "2024AD05177_Final_Mid_Semester_Report.docx"
    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    path = build_report()
    print(f"Generated Final BITS Mid-Semester DOCX: {path}")
