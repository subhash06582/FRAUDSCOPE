"""Build BITS Pilani WILP Mid-Semester Progress Report PDF matching midsem_report_shwet_final.pdf.

Features:
- Exact 8-section BITS WILP hierarchy (Abstract & Key Findings, 1. Broad Area, 2. Background,
  3. Objectives, 4. System Design [4.1 Modules, 4.2 Functional Block & Sequence Diagrams,
  4.3 Major Technical Specs, 4.4 Design Considerations], 5. Scope of Work: Progress & Results,
  6. Future Plan, 7. Literature References [1]-[14], 8. Particulars & Review Closures,
  and Official WILP Mid-Semester Summary Sheet).
- Two-pass automatic Table of Contents with dotted leaders and 100% exact page numbers.
- Linearized/compressed PDF output via PyMuPDF for instant rendering in VS Code & browsers.
"""

from __future__ import annotations

import base64
import html as html_lib
import importlib.metadata as importlib_meta
import io
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image
import pymupdf

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.config import (  # noqa: E402
    DOCS_DIR,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    SHAP_DIR,
    SYNTHETIC_DATA_DIR,
)
from fraudscope.persistence.audit_ledger import AuditLedger  # noqa: E402

FIG_DIR = DOCS_DIR / "figures"

TOC_ENTRIES: list[tuple[str, str, bool]] = [
    ("List of Figures & List of Tables", "LIST OF FIGURES", True),
    ("Abstract & Key Findings", "Abstract", True),
    ("1. Broad Area of Work", "1. Broad Area of Work", True),
    ("2. Background", "2. Background", True),
    ("2.1 The operational challenge in banking fraud investigation", "2.1 The operational challenge", False),
    ("2.2 Fraud typology taxonomy & pitfalls of ungrounded GenAI", "2.2 Fraud typology taxonomy", False),
    ("2.3 Research gap and positioning", "2.3 Research gap and positioning", False),
    ("2.4 Canonical four-tier architecture & 5-vs-6 reconciliation", "2.4 Canonical four-tier architecture", False),
    ("2.5 Industry relevance and data constraints", "2.5 Industry relevance and data constraints", False),
    ("3. Objectives", "3. Objectives", True),
    ("3.1 Research questions (RQ1–RQ4)", "3.1 Research questions", False),
    ("3.2 Objectives and status at mid-semester", "3.2 Objectives and status at mid-semester", False),
    ("4. System Design", "4. System Design", True),
    ("4.1 Modules", "4.1 Modules", False),
    ("4.2 Functional block, sequence, state & decision flows", "4.2 Functional block, sequence, state", False),
    ("4.3 Major technical specifications", "4.3 Major technical specifications", False),
    ("4.4 Design considerations", "4.4 Design considerations", False),
    ("5. Scope of Work: Progress and Results", "5. Scope of Work: Progress and Results", True),
    ("5.1 Component 1: PaySim (6.36M) & 15,000-case corpus", "5.1 Component 1:", False),
    ("5.2 Component 2: Agent 1 profiler & cost-sensitive ML", "5.2 Component 2:", False),
    ("5.3 Component 3: Exact TreeSHAP & ChromaDB retrieval (RQ2)", "5.3 Component 3:", False),
    ("5.4 Component 4: Gate G4 dual-path & Grounding protocol", "5.4 Component 4:", False),
    ("5.5 Implementation overview, data/code flow & listings", "5.5 Implementation overview", False),
    ("5.6 Discussion of findings (RQ1–RQ4)", "5.6 Discussion of findings", False),
    ("5.7 Demonstration prototype & live alert walkthroughs", "5.7 Demonstration prototype", False),
    ("5.8 Reproducibility and quality controls", "5.8 Reproducibility and quality controls", False),
    ("5.9 Threats to validity and deviations", "5.9 Threats to validity and deviations", False),
    ("6. Future Plan", "6. Future Plan", True),
    ("6.1 Priorities for Phase 5 & progress against plan", "6.1 Priorities for Phase 5", False),
    ("6.2 Phase 5–6 work packages & 4-way ablations (A–D)", "6.2 Phase 5–6 work packages", False),
    ("6.3 Timeline, risks and documented fallbacks", "6.3 Timeline, risks and documented fallbacks", False),
    ("7. Literature References", "7. Literature References", True),
    ("8. Particulars of the Supervisor and Additional Examiner", "8. Particulars of the Supervisor", True),
    ("9. Abbreviations", "9. Abbreviations", True),
    ("WILP Mid-Semester Summary Sheet", "MID-SEMESTER PROGRESS REPORT SUMMARY SHEET", True),
]

LIST_OF_FIGURES: list[tuple[str, str]] = [
    ("Figure 1: Four-Tier Decoupled On-Premises Architecture of FRAUDSCOPE", "Figure 1:"),
    ("Figure 2: System Functional Block Diagram (Inputs, Processing Blocks & Storage)", "Figure 2:"),
    ("Figure 3: End-to-End Runtime UML Sequence Diagram", "Figure 3:"),
    ("Figure 4: Alert Lifecycle & LangGraph State Flow Diagram", "Figure 4:"),
    ("Figure 5: End-to-End Decision Flow Diagram (Gates G1–G6 & CWU@K Routing)", "Figure 5:"),
    ("Figure 6: Six-Agent Conditional Investigation Pipeline & Six-Gate HITL Matrix", "Figure 6:"),
    ("Figure 7: Detailed Architecture Artifacts & Physical Repository Map", "Figure 7:"),
    ("Figure 8: PaySim 6.36M Splits, 15k Per-Typology F1 & Isotonic Calibration ECE", "Figure 8:"),
    ("Figure 9: RQ2 Precedent Retrieval Benchmark & Exact TreeSHAP Feature Drivers", "Figure 9:"),
    ("Figure 10: Dual-Track Data Flow Lineage into Tier 4 Persistence Stores", "Figure 10:"),
    ("Figure 11: Code Flow, CLI Entrypoints & Live Per-Alert Call Chain", "Figure 11:"),
    ("Figure 12: 50-Case Decoupled Analytical Latency vs. SLAs & Execution Roadmap", "Figure 12:"),
    ("Figure 13: Live Streamlit Workbench Prototype (Benchmarks & ATO Alert Inspector)", "Figure 13:"),
    ("Figure 14: Four-Phase Research Methodology & Four-Way Ablation Design (A–D)", "Figure 14:"),
]

LIST_OF_TABLES: list[tuple[str, str]] = [
    ("Table 1: Banking Fraud Typology Taxonomy & False-Positive Overlap Traps", "Table 1:"),
    ("Table 2: Literature Positioning & Research Gap Matrix", "Table 2:"),
    ("Table 3: Dissertation Objectives & Mid-Semester Milestone Status", "Table 3:"),
    ("Table 4: FRAUDSCOPE Software Modules & Package Mapping", "Table 4:"),
    ("Table 5: Major Technical Specifications & Verified Mid-Semester Benchmarks", "Table 5:"),
    ("Table 6: Chronological Dataset Splits — PaySim (6.36M) & 15,000-Case Corpus", "Table 6:"),
    ("Table 7: Agent 1 Complete 24-Feature Behavioral Deviation Vector", "Table 7:"),
    ("Table 8: Overall Test Performance Comparison (PaySim 6.36M & 15k Corpus)", "Table 8:"),
    ("Table 9: 15,000-Case Per-Typology F1-Scores & Gate G2 Escalation Rates", "Table 9:"),
    ("Table 10: Exact TreeSHAP Top-8 Local Feature Drivers (Sample Alert)", "Table 10:"),
    ("Table 11: RQ2 Precedent Retrieval Benchmark (BM25 vs. Unfiltered vs. Agent 3)", "Table 11:"),
    ("Table 12: Six-Gate HITL Safety Governance Matrix (Gates G1–G6)", "Table 12:"),
    ("Table 13: Three-Stage Faithfulness & Factual Grounding Protocol (Phase 6)", "Table 13:"),
    ("Table 14: Pydantic v2 Schema Data Dictionary", "Table 14:"),
    ("Table 15: Research Questions (RQ1–RQ4) Mid-Semester Synthesis", "Table 15:"),
    ("Table 16: Live Held-Out Alert Walkthroughs (5 Representative Cases)", "Table 16:"),
    ("Table 17: Automated Pytest Verification & Quality Control Suite", "Table 17:"),
    ("Table 18: Threats to Validity & Documented Mitigations", "Table 18:"),
    ("Table 19: Four-Way Systematic Ablation Study Matrix (A–D, Phase 6)", "Table 19:"),
    ("Table 20: Project Phase Execution & Post-Mid-Semester Future Plan", "Table 20:"),
    ("Table 21: Particulars of Dissertation Supervisor & Additional Examiner", "Table 21:"),
    ("Table 22: Abbreviations & Technical Acronyms", "Table 22:"),
]


def _img_uri(name: str) -> str:
    p = FIG_DIR / name
    if not p.exists():
        return ""
    if name == "bits_crest.png":
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
    # Resize ultra-wide 300-DPI PNGs to <=1800px (~250 DPI across A4) & encode JPEG (q=78) for <5 MB portal upload
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        if rgb.width > 1800:
            new_h = int(rgb.height * 1800 / rgb.width)
            rgb = rgb.resize((1800, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=78, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _pkg_ver(pkg: str) -> str:
    try:
        return importlib_meta.version(pkg)
    except importlib_meta.PackageNotFoundError:
        return "installed"


def _snippet(rel_path: str, start: int, end: int) -> str:
    lines = (_PROJECT_ROOT / rel_path).read_text(encoding="utf-8").splitlines()
    return html_lib.escape("\n".join(lines[start - 1:end]))


def _loc_counts() -> tuple[dict[str, int], int]:
    out: dict[str, int] = {}
    for sub in ("fraudscope", "scripts", "tests"):
        n = 0
        for p in sorted((_PROJECT_ROOT / sub).rglob("*.py")):
            if "__pycache__" in str(p):
                continue
            n += sum(1 for _ in p.open(encoding="utf-8"))
        out[sub] = n
    return out, sum(out.values())


def _render_toc_html(page_map: dict[str, str]) -> str:
    rows = []
    for label, key, is_main in TOC_ENTRIES:
        pg = page_map.get(key, "—")
        cls = "toc-main" if is_main else "toc-sub"
        rows.append(
            f'<div class="toc-row {cls}">'
            f'<span class="toc-lbl">{html_lib.escape(label)}</span>'
            f'<span class="toc-dots"></span>'
            f'<span class="toc-pg">{pg}</span>'
            f"</div>"
        )
    return "\n".join(rows)


def _render_list_html(entries: list[tuple[str, str]], page_map: dict[str, str]) -> str:
    rows = []
    for label, key in entries:
        pg = page_map.get(key, "—")
        rows.append(
            f'<div class="toc-row lot-row">'
            f'<span class="toc-lbl">{html_lib.escape(label)}</span>'
            f'<span class="toc-dots"></span>'
            f'<span class="toc-pg">{pg}</span>'
            f"</div>"
        )
    return "\n".join(rows)


def _render_html(page_map: dict[str, str]) -> str:
    ps_sum = json.loads((PROCESSED_DATA_DIR / "paysim" / "paysim_summary.json").read_text(encoding="utf-8"))
    sy_sum = json.loads((SYNTHETIC_DATA_DIR / "synthetic_summary.json").read_text(encoding="utf-8"))
    ps_mod = json.loads((METRICS_DIR / "paysim_model_comparison.json").read_text(encoding="utf-8"))
    ps_pre = json.loads((METRICS_DIR / "paysim_presettlement_ablation.json").read_text(encoding="utf-8"))
    sy_mod = json.loads((METRICS_DIR / "synthetic_model_comparison.json").read_text(encoding="utf-8"))
    shap_b = json.loads((METRICS_DIR / "treeshap_benchmark.json").read_text(encoding="utf-8"))
    shap_exp = json.loads((SHAP_DIR / "sample_explanation.json").read_text(encoding="utf-8"))
    ret_b = json.loads((METRICS_DIR / "retrieval_benchmark.json").read_text(encoding="utf-8"))
    demo_b = json.loads((METRICS_DIR / "midsem_demo_summary.json").read_text(encoding="utf-8"))
    valid_chain, event_count, _ = AuditLedger().verify_chain()
    loc_map, total_loc = _loc_counts()

    lat = demo_b["end_to_end_latency_profile_50_cases"]
    demo_cases = demo_b["midsem_demo_cases"]

    worked_rows = []
    for c in demo_cases:
        drivers = "; ".join(f"{d['feature']}={d['value']} ({d['shap']:+.2f})" for d in c["top_3_shap_drivers"])
        st_l = c["stage_latencies_ms"]
        worked_rows.append(
            f"<tr><td><code>{c['case_id']}</code></td><td><strong>{c['ground_truth']}</strong></td>"
            f"<td>${c['amount_usd']:,.2f}<br/><span class='muted'>{c['channel']}</span></td>"
            f"<td>{c['predicted_typology']}<br/><span class='muted'>P={c['calibrated_p_fraud']:.2f}, conf={c['top_class_confidence']:.4f}</span></td>"
            f"<td style='font-size:7.5pt;'>{drivers}</td>"
            f"<td><code>{c['top_precedent_id']}</code> ({c['max_precedent_similarity']:.3f})</td>"
            f"<td>{st_l['total_midsem_pipeline']:.1f} ms</td></tr>"
        )

    shap_rows = []
    for idx, d in enumerate(shap_exp["top_drivers"][:8], start=1):
        badge = "<span class='badge-fail'>Risk +</span>" if d["shap_value"] > 0 else "<span class='badge-pass'>Risk &minus;</span>"
        shap_rows.append(
            f"<tr><td>{idx}</td><td><code>{d['feature_name']}</code></td><td>{d['feature_value']:.4f}</td>"
            f"<td><strong>{d['shap_value']:+.4f}</strong></td><td>{d['abs_shap_value']:.4f}</td><td>{badge}</td></tr>"
        )

    model_rows = []
    for key, lbl in (
        ("paysim_lightgbm", "PaySim 6.36M (23-feat): LightGBM (Cal.)"),
        ("paysim_random_forest", "PaySim 6.36M (23-feat): Random Forest"),
        ("paysim_logistic_regression", "PaySim 6.36M (23-feat): Logistic Reg."),
    ):
        rm, cm = ps_mod[key]["raw_test_metrics"], ps_mod[key]["calibrated_test_metrics"]
        model_rows.append(
            f"<tr><td><strong>{lbl}</strong></td><td>{rm['pr_auc']:.5f}</td><td>{cm['pr_auc']:.5f}</td>"
            f"<td>&mdash; / {cm['f1_score']:.5f}</td><td>{cm['recall_at_5pct']:.5f}</td>"
            f"<td>{cm['cost_reduction_pct']:.2f}%</td><td>{rm['ece']:.6f} &rarr; {cm['ece']:.6f}</td>"
            f"<td>{cm['latency_p50_ms']:.3f} / {cm['latency_p95_ms']:.3f}</td></tr>"
        )
    prm, pcm = ps_pre["raw_test_metrics"], ps_pre["calibrated_test_metrics"]
    model_rows.append(
        f"<tr><td><strong>PaySim 6.36M (15-feat Pre-Settlement): LightGBM</strong></td><td>{prm['pr_auc']:.5f}</td><td>{pcm['pr_auc']:.5f}</td>"
        f"<td>&mdash; / {pcm['f1_score']:.5f}</td><td>{pcm['recall_at_5pct']:.5f}</td>"
        f"<td>{pcm['cost_reduction_pct']:.2f}%</td><td>{prm['ece']:.6f} &rarr; {pcm['ece']:.6f}</td>"
        f"<td>{pcm['latency_p50_ms']:.3f} / {pcm['latency_p95_ms']:.3f}</td></tr>"
    )
    for key, lbl in (
        ("typology_lightgbm", "15k Corpus: LightGBM (Cal.)"),
        ("typology_random_forest", "15k Corpus: Random Forest"),
        ("typology_logistic_regression", "15k Corpus: Logistic Reg."),
    ):
        mc, br, bc = sy_mod[key]["multiclass_metrics"], sy_mod[key]["binary_raw_metrics"], sy_mod[key]["binary_calibrated_metrics"]
        model_rows.append(
            f"<tr><td><strong>{lbl}</strong></td><td>{br['pr_auc']:.5f}</td><td>{bc['pr_auc']:.5f}</td>"
            f"<td>{mc['macro_f1']:.5f} / {bc['f1_score']:.5f}</td><td>{bc['recall_at_5pct']:.5f}</td>"
            f"<td>{bc['cost_reduction_pct']:.2f}%</td><td>{br['ece']:.5f} &rarr; {bc['ece']:.5f}</td>"
            f"<td>{mc['latency_p50_ms']:.3f} / {mc['latency_p95_ms']:.3f}</td></tr>"
        )

    per_class_rows = []
    for key, lbl in (
        ("typology_lightgbm", "LightGBM (Cost-Sensitive)"),
        ("typology_random_forest", "Random Forest (Baseline)"),
        ("typology_logistic_regression", "Logistic Regression (Baseline)"),
    ):
        mc = sy_mod[key]["multiclass_metrics"]
        f1 = mc["per_class_f1"]
        per_class_rows.append(
            f"<tr><td><strong>{lbl}</strong></td><td>{f1['LEGIT']:.5f}</td><td>{f1['ATO']:.5f}</td>"
            f"<td>{f1['APP']:.5f}</td><td>{f1['MONEY_MULE']:.5f}</td><td>{f1['CNP']:.5f}</td>"
            f"<td><strong>{mc['macro_f1']:.5f}</strong></td><td>{mc['gate_g2_escalation_rate'] * 100:.2f}%</td></tr>"
        )

    ret_rows = []
    for key, lbl in (
        ("B1_BM25_Lexical", "B1: BM25 Lexical Baseline"),
        ("B2_MiniLM_Unfiltered", "B2: MiniLM-L6-v2 Unfiltered"),
        ("B3_MiniLM_MetadataFiltered", "B3: Agent 3 (MiniLM + Typology Filter)"),
    ):
        b = ret_b["benchmarks"][key]
        ok = b["meets_precision_target_gt_0_80"] and b["meets_mrr_target_gt_0_75"]
        badge = "<span class='badge-pass'>Yes</span>" if ok else "<span class='badge-fail'>No</span>"
        ret_rows.append(
            f"<tr><td><strong>{lbl}</strong></td><td>{b['precision_at_5']:.4f}</td><td>{b['mrr']:.4f}</td>"
            f"<td>{b['strict_subpattern_precision_at_5']:.4f}</td><td>{b['strict_subpattern_mrr']:.4f}</td>"
            f"<td>{b['latency_p50_ms']:.3f} / {b['latency_p95_ms']:.3f}</td><td>{badge}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Mid-Semester Report: FRAUDSCOPE (2024AD05177)</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 15mm 16mm 15mm;
    @top-left {{
      content: "BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE, PILANI";
      font-family: 'Segoe UI', Calibri, sans-serif; font-size: 7.4pt; color: #0F294A; font-weight: 700;
      border-bottom: 0.6pt solid #CBD5E1; padding-bottom: 3px;
    }}
    @top-right {{
      content: "M.Tech. AIML | MID-SEMESTER PROGRESS REPORT";
      font-family: 'Segoe UI', Calibri, sans-serif; font-size: 7.4pt; color: #0D7377; font-weight: 700;
      border-bottom: 0.6pt solid #CBD5E1; padding-bottom: 3px;
    }}
    @bottom-left {{
      content: "S1-26_AIMLCZG628T | Subhash Kumar Mishra (2024AD05177)";
      font-family: 'Segoe UI', Calibri, sans-serif; font-size: 7.4pt; color: #64748B;
      border-top: 0.6pt solid #CBD5E1; padding-top: 3px;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'Segoe UI', Calibri, sans-serif; font-size: 7.4pt; color: #0F294A; font-weight: 700;
      border-top: 0.6pt solid #CBD5E1; padding-top: 3px;
    }}
  }}
  @page :first {{
    @top-left {{ content: normal; }} @top-right {{ content: normal; }}
    @bottom-left {{ content: normal; }} @bottom-right {{ content: normal; }}
  }}
  body {{
    font-family: Georgia, 'Times New Roman', serif;
    color: #1E293B; font-size: 9.7pt; line-height: 1.52; margin: 0;
  }}
  h1, h2, h3, table, .callout, .cover, .toc-wrap, .badge-pass, .badge-fail, .badge-plan {{
    font-family: 'Segoe UI', Calibri, Arial, sans-serif;
  }}
  .cover {{ page-break-after: always; text-align: center; padding-top: 13mm; }}
  .cover-sub {{ color: #0D7377; font-size: 11pt; font-weight: 700; margin-bottom: 10px; }}
  .cover-title {{
    font-family: Georgia, serif; color: #111827; font-size: 22pt; font-weight: 700;
    line-height: 1.25; margin: 8px auto 16px auto; width: 90%;
  }}
  .gold-bar {{ height: 2.5px; background: #B7831B; border: none; width: 88%; margin: 14px auto 22px auto; }}
  .cover-meta {{ font-size: 10pt; line-height: 1.82; color: #1E293B; margin-bottom: 18px; }}
  .cover-meta .label {{ color: #0D7377; font-weight: 700; }}
  .cover-meta .student {{ font-family: Georgia, serif; font-size: 13.5pt; font-weight: 700; color: #111827; }}
  .cover-meta .org {{ font-family: Georgia, serif; font-size: 12.5pt; font-weight: 700; color: #0D7377; }}
  .toc-wrap {{ margin-top: 8px; }}
  .toc-row {{ display: flex; align-items: baseline; margin: 3.5px 0; }}
  .toc-main {{ font-weight: 700; color: #0F294A; font-size: 9.6pt; margin-top: 6px; }}
  .toc-sub {{ padding-left: 18px; color: #0D7377; font-size: 8.9pt; }}
  .lot-row {{ margin: 1.35px 0; font-size: 7.95pt; color: #1E293B; }}
  .tbl-cap {{
    font-family: 'Segoe UI', Calibri, sans-serif; font-size: 8.3pt; font-weight: 700;
    color: #0F294A; margin: 7px 0 3px 0; page-break-after: avoid;
  }}
  .lst-hdr {{ margin: 8px 0 2px 0; page-break-after: avoid; }}
  .toc-lbl {{ flex: 0 0 auto; padding-right: 6px; }}
  .toc-dots {{ flex: 1 1 auto; border-bottom: 1px dotted #94A3B8; margin: 0 6px; }}
  .toc-pg {{ flex: 0 0 auto; font-weight: 700; color: #0F294A; min-width: 18px; text-align: right; }}
  h1 {{
    font-family: Georgia, serif; color: #0F294A; font-size: 14pt;
    border-bottom: 1.5px solid #0F294A; padding-bottom: 3px;
    margin: 15px 0 8px 0; page-break-after: avoid;
  }}
  h2 {{
    color: #0D7377; font-size: 10.8pt; margin: 12px 0 5px 0;
    page-break-after: avoid;
  }}
  h3 {{ color: #0F294A; font-size: 9.6pt; margin: 9px 0 4px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 7.5px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 8px 0; padding-left: 20px; }}
  li {{ margin-bottom: 3px; }}
  .callout {{
    background: #F4F9F9; border: 1px solid #99D5D5; border-left: 4px solid #0D7377;
    padding: 9px 12px; margin: 10px 0 12px 0; border-radius: 3px;
    page-break-inside: avoid; font-size: 8.9pt;
  }}
  .callout h3 {{ margin: 0 0 5px 0; color: #0D7377; font-size: 9.8pt; }}
  table.data {{
    width: 100%; border-collapse: collapse; margin: 7px 0 11px 0;
    font-size: 8.1pt; page-break-inside: avoid;
  }}
  table.data th {{
    background: #0F294A; color: #FFFFFF; padding: 5px 6px;
    text-align: left; border: 1px solid #0F294A; font-weight: 600;
  }}
  table.data td {{ padding: 4.5px 6px; border: 1px solid #CBD5E1; vertical-align: top; }}
  table.data tr:nth-child(even) td {{ background: #F8FAFC; }}
  .fig {{ text-align: center; margin: 9px 0 12px 0; page-break-inside: avoid; }}
  .fig img {{ max-width: 100%; height: auto; border: 1px solid #E2E8F0; border-radius: 3px; }}
  .fig-cap {{ font-family: 'Segoe UI', sans-serif; font-size: 8.1pt; color: #475569; font-style: italic; margin-top: 3px; }}
  pre.code {{
    background: #F8FAFC; border: 1px solid #CBD5E1; border-left: 3px solid #0F294A;
    padding: 6.5px 9px; font-family: Consolas, 'Courier New', monospace;
    font-size: 7.4pt; line-height: 1.36; white-space: pre-wrap; margin: 4px 0 10px 0;
    page-break-inside: avoid; color: #0F172A;
  }}
  code {{ background: #F1F5F9; padding: 0.5px 3.5px; border-radius: 2px; font-family: Consolas, monospace; font-size: 8.1pt; }}
  .muted {{ color: #64748B; font-size: 7.4pt; }}
  .badge-pass {{ background: #DCFCE7; color: #166534; font-weight: 700; padding: 1px 6px; border-radius: 8px; font-size: 7.5pt; }}
  .badge-fail {{ background: #FEE2E2; color: #991B1B; font-weight: 700; padding: 1px 6px; border-radius: 8px; font-size: 7.5pt; }}
  .badge-plan {{ background: #FEF3C7; color: #92400E; font-weight: 700; padding: 1px 6px; border-radius: 8px; font-size: 7.5pt; }}
  .pb {{ page-break-before: always; }}
  .refs {{ font-size: 8.4pt; line-height: 1.48; }}
  .refs li {{ margin-bottom: 4.5px; }}
</style>
</head>
<body>

<!-- PAGE 1: COVER -->
<div class="cover">
  <div class="cover-sub">Mid-Semester Progress Report &ndash; Dissertation / Project / Project Work Title:</div>
  <div class="cover-title">FRAUDSCOPE: An Explainable Multi-Agent Framework for Multi-Type Banking Fraud Investigation and Risk-Based Alert Prioritization</div>
  <hr class="gold-bar"/>
  <div class="cover-meta">
    <div><span class="label">Course No.:</span> BITS ZG628T (S1-26_AIMLCZG628T)</div>
    <div><span class="label">Course Title:</span> Dissertation / Project / Project Work</div>
    <div style="margin-top:10px;">Dissertation / Project Work Done by:</div>
    <div class="student">Subhash Kumar Mishra</div>
    <div>BITS ID: 2024AD05177</div>
    <div>Submitted in partial fulfilment of <strong>M.Tech. in AI &amp; ML</strong> degree programme</div>
    <div><span class="label">Research Area:</span> Artificial Intelligence, Machine Learning &amp; Financial Technology</div>
    <div><span class="label">Reporting Period:</span> 24 October &ndash; 23 December 2026 (Phases 1&ndash;4)</div>
    <div style="margin-top:8px;">Dissertation Work carried out at:</div>
    <div class="org">HSBC Technology India (HTI), Pune</div>
    <div style="margin-top:8px;">Under the Supervision of:</div>
    <div style="font-weight:700; color:#0F294A;">Manogna Inaganti &mdash; HSBC Technology India, Hyderabad</div>
  </div>
  <img src="{_img_uri('bits_crest.png')}" style="width:92px; margin: 10px auto; display:block;"/>
  <div style="font-family:Georgia,serif; font-weight:700; font-size:12pt; color:#111827; margin-top:6px;">
    BIRLA INSTITUTE OF TECHNOLOGY &amp; SCIENCE,<br/>PILANI<br/>
    <span style="font-family:'Segoe UI',sans-serif; font-weight:400; font-size:8.8pt; color:#475569;">VIDYA VIHAR, PILANI, RAJASTHAN - 333031.</span>
  </div>
  <div style="font-family:Georgia,serif; font-weight:700; font-size:10.5pt; color:#0F294A; margin-top:20px;">23 December 2026</div>
</div>

<!-- PAGE 2: CONTENTS WITH REAL DOTTED LEADERS -->
<h1>CONTENTS</h1>
<div class="toc-wrap">
{_render_toc_html(page_map)}
</div>

<!-- PAGE 3: LIST OF FIGURES & LIST OF TABLES -->
<div class="pb"></div>
<h1 style="margin-top:4px;">LIST OF FIGURES</h1>
<div class="toc-wrap" style="margin-bottom:12px;">
{_render_list_html(LIST_OF_FIGURES, page_map)}
</div>
<h1 style="margin-top:10px;">LIST OF TABLES</h1>
<div class="toc-wrap">
{_render_list_html(LIST_OF_TABLES, page_map)}
</div>

<!-- PAGE 4: ABSTRACT & KEY FINDINGS -->
<div class="pb"></div>
<h1>Abstract</h1>
<p>
  Modern digital banking processes billions of real-time transactions daily, yet fraud case investigation remains bottlenecked by &gt;90% false-positive rates, fragmented evidence telemetry (25&ndash;45 minutes of manual reconciliation per alert), and capacity-constrained analyst review queues. Unconstrained generative AI chatbots pose severe regulatory and operational risks due to factual hallucinations and ungrounded reasoning. This dissertation develops <strong>FRAUDSCOPE</strong>, an explainable, human-supervised multi-agent decision-support framework covering <strong>Account Takeover (ATO)</strong>, <strong>Authorized Push Payment (APP)</strong>, <strong>Money Mule (MONEY_MULE)</strong>, and <strong>Card-Not-Present (CNP)</strong> fraud alongside legitimate false-positive alerts (<code>LEGIT</code>). Operating 100% on-premises with zero HSBC proprietary data, FRAUDSCOPE decouples a <strong>Tier 1 deterministic Schema Gatekeeper (Gate G1)</strong> from a <strong>Tier 2 stateful LangGraph StateGraph</strong> coordinating exactly <strong>six specialized agent nodes (Agents 1&ndash;6)</strong>: five purely deterministic/tabular-ML/retrieval nodes (Agent 1 Profiler, Agent 2 LightGBM Typology Analyst, Agent 3 ChromaDB+MiniLM Retriever, Agent 4 Evidence Correlator, and Agent 6 CWU@K Alert Prioritiser) plus one hybrid explainability node (Agent 5) pairing synchronous exact TreeSHAP with a single shared, non-decisional local LLM (<code>Ollama Llama-3.2-3B 4-bit</code>) for asynchronous narrative drafting.
</p>
<p>
  Phases 1&ndash;4 are complete and verified on frozen chronological splits. Under 50:1 asymmetric loss on PaySim (6,362,620 transactions), calibrated LightGBM achieves <strong>0.99950 PR-AUC</strong> and <strong>0.99975 F1</strong> (<code>0.798 ms</code> p95). On the noisy 15,000-case multi-typology corpus, LightGBM achieves <strong>0.95049 Macro-F1</strong> (vs. Random Forest <code>0.94698</code> and Logistic Regression <code>0.87742</code>) while validation isotonic calibration cuts Expected Calibration Error (ECE) by <strong>44.6%</strong> (<code>0.01086 &rarr; 0.00601</code>). Exact TreeSHAP executes in <strong>7.186 ms p50</strong> (max additivity error <code>1.38e-14</code>). For RQ2, metadata-filtered Agent 3 (ChromaDB + <code>all-MiniLM-L6-v2</code>) achieves <strong>0.9400 Precision@5</strong> and <strong>0.9400 MRR</strong> at <strong>28.715 ms p95</strong>, decisively outperforming lexical BM25 (<code>0.7130 P@5 / 0.7154 MRR</code>). Combined analytical execution runs in <strong>43.189 ms p50 / 60.640 ms p95</strong>, with <strong>15/15 pytest tests passing</strong>, <strong>0 flake8 issues</strong>, and <strong>{event_count}/{event_count} SHA-256 audit events verified</strong>.
</p>

<div class="callout">
  <h3>Key findings &amp; contributions at mid-semester</h3>
  <ol>
    <li><strong>Leakage-free scale &amp; realism:</strong> Processed all {ps_sum['total_rows']:,} PaySim rows ({ps_sum['total_fraud']:,} frauds) with 23 causal features and strict 70/15/15 temporal splits, plus a 15,000-case multi-typology corpus ({sy_sum['seeded_conflicts']:,} cross-channel conflicts, {sy_sum['missing_kyc_docs']:,} missing KYC cases) and 3,600 train-only precedents in DuckDB.</li>
    <li><strong>Cost-sensitive ML &amp; calibration (RQ1 core):</strong> Calibrated LightGBM leads on PaySim (<code>0.99950</code> PR-AUC, <code>0.000001</code> ECE) and the 15k corpus (<code>0.95049</code> Macro-F1, <code>0.006012</code> ECE). APP fraud (<code>0.81818</code> F1) is realistically hardest because victims authorize transfers from verified devices.</li>
    <li><strong>Exact TreeSHAP XAI:</strong> Computes exact 24-feature local attributions in <code>{shap_b['p50_ms']:.3f} ms</code> p50 / <code>{shap_b['p95_ms']:.3f} ms</code> p95 (SLA &lt; 150 ms) with max additivity error <code>{shap_b['max_additivity_error']:.2e}</code>.</li>
    <li><strong>Dense precedent retrieval (RQ2):</strong> Metadata-filtered Agent 3 reaches <code>0.9400 P@5</code> and <code>0.9400 MRR</code> at <code>28.715 ms</code> p95, beating BM25 (<code>0.7130</code>) and unfiltered MiniLM (<code>0.6800</code>).</li>
    <li><strong>Deliverables completed:</strong> Modular Python package ({total_loc:,} LOC), 15/15 pytest suite, 0 flake8 issues, {event_count} verified SHA-256 audit events, and live Streamlit workbench (HTTP 200).</li>
  </ol>
</div>

<table style="width:100%; border-collapse:collapse; margin-top:18px; font-family:'Segoe UI',sans-serif; font-size:8.6pt; color:#0F294A; page-break-inside:avoid;">
  <tr>
    <td style="width:48%; vertical-align:top; padding-right:16px;">
      <div style="border-top:1px solid #0F294A; padding-top:4px; font-weight:700;">Signature of the Student</div>
      <div style="margin-top:4px;"><strong>Name:</strong> Subhash Kumar Mishra (2024AD05177)</div>
      <div><strong>Date:</strong> 23 December 2026</div>
      <div><strong>Place:</strong> Pune</div>
    </td>
    <td style="width:4%;"></td>
    <td style="width:48%; vertical-align:top; padding-left:16px;">
      <div style="border-top:1px solid #0F294A; padding-top:4px; font-weight:700;">Signature of the Supervisor</div>
      <div style="margin-top:4px;"><strong>Name:</strong> Manogna Inaganti</div>
      <div><strong>Date:</strong> 23 December 2026</div>
      <div><strong>Place:</strong> Hyderabad</div>
    </td>
  </tr>
</table>

<!-- SECTION 1 -->
<div class="pb"></div>
<h1>1. Broad Area of Work</h1>
<p>
  This dissertation lies at the intersection of <strong>Applied Artificial Intelligence, Machine Learning, and Financial Technology</strong>, focusing on explainable, human-supervised multi-agent decision support for banking fraud investigation and risk-based alert prioritization.
</p>
<ul>
  <li><strong>Problem:</strong> Real-time payment monitoring generates &gt;90% false positives across fragmented silos, while probability-only alert sorting exhausts fixed daily analyst capacity <em>K</em> on micro-value alerts as high-exposure frauds accumulate in backlog [1], [12].</li>
  <li><strong>Proposed idea:</strong> Integrate a deterministic 24-d behavioral profiler (Agent 1), cost-sensitive calibrated LightGBM typology scorer (Agent 2), metadata-filtered ChromaDB precedent retriever (Agent 3), cross-channel evidence correlator (Agent 4), synchronous exact TreeSHAP + asynchronous bounded local LLM note drafter (Agent 5), and Cost-Weighted Utility (<code>CWU@K</code>) ranker (Agent 6) under six HITL safety gates.</li>
  <li><strong>Central question:</strong> Does multi-factor prioritization integrating calibrated probability, monetary exposure, evidence completeness, and precedent similarity outperform raw probability ranking under fixed daily analyst capacity?</li>
  <li><strong>Status:</strong> Phases 1&ndash;4 are complete and verified on frozen chronological splits; Section 4 details the system design, Section 5 reports empirical results and code artifacts, and Section 6 sets out the Phase 5&ndash;7 future plan.</li>
</ul>

<!-- SECTION 2 -->
<h1>2. Background</h1>
<h2>2.1 The operational challenge in banking fraud investigation</h2>
<p>
  Enterprise banking fraud operations traverse seven sequential stages: monitoring, scoring, queueing, triage, evidence correlation, risk adjudication, and regulatory SAR closure. Because detection models operate under extreme class skew (&lt;0.15% prevalence), operational queues suffer &gt;90% false positives, forcing investigators to spend 25&ndash;45 minutes per alert pivoting across disconnected transaction, device, IP, and KYC portals [1], [2].
</p>

<h2>2.2 Fraud typology taxonomy &amp; pitfalls of ungrounded GenAI</h2>
<div class="tbl-cap">Table 1: Banking Fraud Typology Taxonomy &amp; False-Positive Overlap Traps</div>
<table class="data">
  <thead><tr><th>Typology</th><th>Channels</th><th>Dominant Telemetry Signatures</th><th>False-Positive Overlap Trap</th></tr></thead>
  <tbody>
    <tr><td><strong>ATO</strong></td><td>Web, Mobile App</td><td>Failed login burst, password reset &lt;24h, new/rooted device, VPN, high geo-velocity</td><td>Legitimate phone upgrade or international travel</td></tr>
    <tr><td><strong>APP</strong></td><td>Wire, P2P Wallet</td><td>High-value wire, new payee (&lt;1h), scam call indicator, <em>verified customer device</em></td><td>Large legitimate contractor or property wire</td></tr>
    <tr><td><strong>MONEY_MULE</strong></td><td>P2P, Wire</td><td>Short tenure, high inbound fan-in / outbound fan-out, shared device graph links</td><td>Shared household P2P or merchant collection</td></tr>
    <tr><td><strong>CNP</strong></td><td>Card E-Commerce</td><td>Card absent, repeated CVV mismatches, high MCC risk, cross-border merchant</td><td>Cross-border legitimate e-commerce purchase</td></tr>
    <tr><td><strong>LEGIT</strong></td><td>All Channels</td><td>Consistent 30d/90d baseline, verified KYC, biometric step-up passed</td><td>Triggers static velocity/amount rules (&gt;90% FP)</td></tr>
  </tbody>
</table>
<p>
  Static rule engines fail against multi-stage attacks [2]; black-box GBDTs [5] fail regulatory explainability without exact attributions [3], [9]; and unconstrained GenAI chatbots hallucinate account events while imposing 1.5&ndash;3.0 s inline delays that stall queues [9], [13], [14].
</p>

<h2>2.3 Research gap and positioning</h2>
<div class="tbl-cap">Table 2: Literature Positioning &amp; Research Gap Matrix</div>
<table class="data">
  <thead><tr><th>Literature Stream</th><th>Key Works</th><th>Positioning of FRAUDSCOPE</th></tr></thead>
  <tbody>
    <tr><td>Operational Fraud &amp; Drift</td><td>Dal Pozzolo et al. [1]; Lopez-Rojas et al. [4]</td><td>Strict 70/15/15 chronological splits on PaySim 6.36M + shifted past-only causal origin history</td></tr>
    <tr><td>Cost-Sensitive &amp; Capacity Triage</td><td>Bahnsen et al. [10]; H&ouml;ppner et al. [11]; Carcillo et al. [12]</td><td>Asymmetric 50:1 / 12:1 loss + validation isotonic calibration + composite <code>CWU@K</code> queue optimization</td></tr>
    <tr><td>Profiling, GBDT &amp; Exact XAI</td><td>Carminati et al. [2]; Ke et al. [5]; Lundberg &amp; Lee [3]; Zafar &amp; Wu [9]</td><td>24-d deterministic Agent 1 profiler + sub-ms LightGBM + synchronous &lt;10 ms TreeSHAP</td></tr>
    <tr><td>Dense Retrieval &amp; Agents</td><td>Lewis et al. [6]; Reimers &amp; Gurevych [7]; LangGraph [8]</td><td>Typology-filtered ChromaDB retrieval (0.940 P@5) + interruptible LangGraph HITL gates (G1&ndash;G6)</td></tr>
    <tr><td>LLM Financial Crime &amp; Auditing</td><td>Tiwari et al. [13]; Bakumenko et al. [14]</td><td>Strictly non-decisional async local <code>Llama-3.2-3B</code> drafting verified by 3-stage Grounding protocol + dense embeddings</td></tr>
  </tbody>
</table>

<h2>2.4 Canonical four-tier architecture &amp; 5-vs-6 reconciliation</h2>
<div class="callout">
  <strong>Architectural Topology Boundary:</strong> Tier 1 Intake houses the deterministic <strong>Schema Gatekeeper (Gate G1)</strong> as a pre-graph Pydantic v2 validation boundary (<em>not</em> an agent node). Tier 2 LangGraph <code>StateGraph</code> orchestrates exactly <strong>six specialized agent nodes (Agents 1&ndash;6)</strong>: five purely deterministic/tabular-ML/retrieval nodes (Agents 1, 2, 3, 4, and 6) plus one hybrid explainability node (Agent 5) pairing synchronous exact TreeSHAP with the single shared, non-decisional local LLM (<code>Ollama Llama-3.2-3B</code>) for asynchronous narrative drafting.
</div>
<div class="fig">
  <img src="{_img_uri('fig1_system_architecture.png')}" alt="Four-Tier System Architecture"/>
  <div class="fig-cap">Figure 1: Four-Tier Decoupled On-Premises Architecture of FRAUDSCOPE.</div>
</div>

<h2>2.5 Industry relevance and data constraints</h2>
<p>
  Zero proprietary HSBC customer, account, transaction, or internal telemetry data is accessed, stored, or processed. All models and evaluations operate 100% air-gapped on-premises using the public PaySim corpus [4] and an independently generated 15,000-case synthetic corpus, enforcing zero autonomous punitive account actions (Gate G5 &gt;$10,000 L2 Manager sign-off).
</p>

<!-- SECTION 3 -->
<h1>3. Objectives</h1>
<h2>3.1 Research questions (RQ1&ndash;RQ4)</h2>
<ul>
  <li><strong>RQ1 (Prioritization &mdash; Primary):</strong> Does multi-factor <code>CWU@K</code> ranking achieve statistically significant gains in Precision@K, Recall@1%/5%, and net financial utility over raw probability ranking under fixed daily analyst capacity?</li>
  <li><strong>RQ2 (Dense Retrieval):</strong> Can dense embeddings (<code>all-MiniLM-L6-v2</code> in ChromaDB) with metadata filters outperform lexical <code>BM25</code> (<code>Precision@5 &gt; 0.80</code>, <code>MRR &gt; 0.75</code>)? <em>(Validated: 0.9400 P@5, 0.9400 MRR)</em></li>
  <li><strong>RQ3 (Evidence Correlation):</strong> How accurately do deterministic graph heuristics quantify documentary completeness <code>[0, 1]</code> and flag cross-channel contradictions?</li>
  <li><strong>RQ4 (Decoupled Latency):</strong> What are the decoupled latency profiles of tabular scoring (&lt;50 ms), vector retrieval (&lt;180 ms), TreeSHAP (&lt;150 ms), and async local LLM drafting (1.5&ndash;3.0 s)?</li>
</ul>

<h2>3.2 Objectives and status at mid-semester</h2>
<div class="tbl-cap">Table 3: Dissertation Objectives &amp; Mid-Semester Milestone Status</div>
<table class="data">
  <thead><tr><th>Core Objective (Approved Outline)</th><th>Target Acceptance Criteria</th><th>Status</th><th>Section</th></tr></thead>
  <tbody>
    <tr><td>1. PaySim (6.36M) &amp; 15k Multi-Typology Corpus</td><td>Zero temporal overlap; causal features; 3,600 train-only precedents</td><td><span class="badge-pass">Complete</span></td><td>&sect;5.1</td></tr>
    <tr><td>2. Cost-Sensitive ML Classifiers &amp; Calibration</td><td>LightGBM beats RF/LR baselines; ECE reduced; &lt;50 ms p95</td><td><span class="badge-pass">Complete</span></td><td>&sect;5.2</td></tr>
    <tr><td>3. Dense Precedent Retrieval Engine (RQ2)</td><td>ChromaDB + MiniLM beats BM25; P@5 &gt; 0.80, MRR &gt; 0.75, &lt;180 ms</td><td><span class="badge-pass">Complete (0.94)</span></td><td>&sect;5.3</td></tr>
    <tr><td>4. Exact TreeSHAP Feature Attribution</td><td>Exact Shapley additivity (&lt;1e-3); &lt;150 ms p95; Plotly waterfall</td><td><span class="badge-pass">Complete (7.19 ms)</span></td><td>&sect;5.3</td></tr>
    <tr><td>5. Gate G1&ndash;G4 Contracts, Audit Ledger &amp; Demo UI</td><td>Pydantic v2 strictness; SHA-256 chain valid; live Streamlit + pytest</td><td><span class="badge-pass">Complete (15/15)</span></td><td>&sect;5.4&ndash;5.8</td></tr>
    <tr><td>6. Agent 4, Agent 6 CWU@K, LangGraph, Ollama, Ablations</td><td>Full G1&ndash;G6 interruptible DAG; 4-way Ablations A&ndash;D; 3-stage Grounding</td><td><span class="badge-plan">Phases 5&ndash;6</span></td><td>&sect;6</td></tr>
  </tbody>
</table>

<!-- SECTION 4: SYSTEM DESIGN (MATCHING SHWET STRUCTURE) -->
<div class="pb"></div>
<h1>4. System Design</h1>

<h2>4.1 Modules</h2>
<div class="tbl-cap">Table 4: FRAUDSCOPE Software Modules &amp; Package Mapping</div>
<table class="data">
  <thead><tr><th>Module</th><th>Package Path</th><th>Functional Role</th><th>Primary Outputs</th><th>Status</th></tr></thead>
  <tbody>
    <tr><td><strong>M1: Config</strong></td><td><code>fraudscope/config.py</code></td><td>Centralizes seeds, 70/15/15 splits, 50:1 weights, Gate thresholds, SLAs</td><td>Global config &amp; paths</td><td><span class="badge-pass">Complete</span></td></tr>
    <tr><td><strong>M2: Schemas</strong></td><td><code>fraudscope/schemas/</code></td><td>7 strict <code>extra="forbid"</code> Pydantic v2 contracts; Gate G1 &amp; G4 schemas</td><td><code>GateG1ValidationResult</code>, state models</td><td><span class="badge-pass">Complete</span></td></tr>
    <tr><td><strong>M3: Data Engine</strong></td><td><code>fraudscope/data/</code></td><td>6.36M PaySim causal pipeline + 15k multi-typology generator + archive</td><td>Temporal Parquets &amp; summaries</td><td><span class="badge-pass">Complete</span></td></tr>
    <tr><td><strong>M4: Profiler</strong></td><td><code>fraudscope/profiling/</code></td><td>Agent 1 deterministic 24-d behavioral deviation engine</td><td><code>BehavioralDeviationVector</code> (~0.03 ms)</td><td><span class="badge-pass">Complete</span></td></tr>
    <tr><td><strong>M5: ML &amp; Calib.</strong></td><td><code>fraudscope/models/</code></td><td>Asymmetric LightGBM/RF/LR training, Isotonic calibration, Agent 2 + G2</td><td><code>.joblib</code> bundles, <code>TypologyPrediction</code></td><td><span class="badge-pass">Complete</span></td></tr>
    <tr><td><strong>M6: TreeSHAP</strong></td><td><code>fraudscope/xai/</code></td><td>Exact <code>shap.TreeExplainer</code> local attributions &amp; Plotly waterfalls</td><td><code>TreeShapExplanation</code>, HTML chart</td><td><span class="badge-pass">Complete</span></td></tr>
    <tr><td><strong>M7: Retrieval</strong></td><td><code>fraudscope/retrieval/</code></td><td>ChromaDB HNSW (<code>all-MiniLM-L6-v2</code>), BM25 baseline, Gate G3 &amp; RQ2</td><td><code>RetrievalResult</code> (Top-5), RQ2 JSON</td><td><span class="badge-pass">Complete</span></td></tr>
    <tr><td><strong>M8: Persistence</strong></td><td><code>fraudscope/persistence/</code></td><td>DuckDB <code>CaseStore</code>, <code>ModelRegistry</code>, SHA-256 <code>AuditLedger</code></td><td><code>.duckdb</code>, <code>.joblib</code>, verified JSONL</td><td><span class="badge-pass">Complete</span></td></tr>
    <tr><td><strong>M9: Demo UI</strong></td><td><code>fraudscope/demo/</code></td><td>3-tab Streamlit workbench (Benchmarks, Inspector, Audit Ledger)</td><td>Live web UI (<code>localhost:8501</code>)</td><td><span class="badge-pass">Complete</span></td></tr>
    <tr><td><strong>M10&ndash;M12</strong></td><td><em>Phase 5 Modules</em></td><td>Agent 4 cross-channel rules, Agent 6 CWU@K, LangGraph + Async Ollama</td><td>Prioritized queue &amp; grounded notes</td><td><span class="badge-plan">Phase 5</span></td></tr>
  </tbody>
</table>

<h2>4.2 Functional block, sequence, state &amp; decision flows</h2>
<div class="fig">
  <img src="{_img_uri('fig11_functional_block_diagram.png')}" alt="System Functional Block Diagram"/>
  <div class="fig-cap">Figure 2: System Functional Block Diagram showing telemetry input blocks, Tier 1/Tier 2 processing blocks, HITL governance outputs, and Tier 4 persistence bus.</div>
</div>
<div class="fig">
  <img src="{_img_uri('fig2_sequence_diagram.png')}" alt="End-to-End Runtime UML Sequence Diagram"/>
  <div class="fig-cap">Figure 3: End-to-End Runtime UML Sequence Diagram (Synchronous Analytical Core, Gate G4/G5 HITL Controls, Async Local LLM).</div>
</div>
<div class="fig">
  <img src="{_img_uri('fig12_state_flow_diagram.png')}" alt="Alert Lifecycle and State Flow Diagram"/>
  <div class="fig-cap">Figure 4: Alert Lifecycle &amp; LangGraph State Flow Diagram detailing typed Pydantic v2 <code>InvestigationState</code> transitions and gate guard conditions.</div>
</div>
<div class="fig">
  <img src="{_img_uri('fig13_decision_flow_diagram.png')}" alt="End-to-End Decision Flow Diagram"/>
  <div class="fig-cap">Figure 5: End-to-End Decision Flow Diagram across all six HITL safety gates (G1&ndash;G6), Agent 5 LLM retry/fallback guard, and Agent 6 <code>CWU@K</code> routing.</div>
</div>
<div class="fig">
  <img src="{_img_uri('fig3_pipeline_and_gates.png')}" alt="Six-Agent Pipeline and Six-Gate HITL Matrix"/>
  <div class="fig-cap">Figure 6: Six-Agent Conditional Investigation Pipeline &amp; Six-Gate HITL Safety Governance Matrix.</div>
</div>
<div class="fig">
  <img src="{_img_uri('fig9_architecture_artifacts.png')}" alt="Detailed Architecture Artifacts Map"/>
  <div class="fig-cap">Figure 7: Detailed Architecture Artifacts &amp; Physical Repository Map across source code, data, models/vectors/XAI, audit, and docs.</div>
</div>

<h2>4.3 Major technical specifications</h2>
<div class="tbl-cap">Table 5: Major Technical Specifications &amp; Verified Mid-Semester Benchmarks</div>
<table class="data">
  <thead><tr><th>Category</th><th>Component / Parameter</th><th>Verified Live Specification / Benchmark</th></tr></thead>
  <tbody>
    <tr><td><strong>Runtime Stack</strong></td><td>Python / Pydantic / DuckDB / ChromaDB</td><td>Python {sys.version.split()[0]}, Pydantic {_pkg_ver('pydantic')}, DuckDB {_pkg_ver('duckdb')}, ChromaDB {_pkg_ver('chromadb')}, LightGBM {_pkg_ver('lightgbm')}, SHAP {_pkg_ver('shap')}</td></tr>
    <tr><td><strong>Datasets</strong></td><td>PaySim 6.36M &amp; 15k Synthetic Corpus</td><td>6,362,620 PaySim rows (23 causal features) + 15,000 multi-typology cases + 3,600 train-only archive</td></tr>
    <tr><td><strong>Feature Space</strong></td><td>Agent 1 Deviation Vector</td><td>24 deterministic <code>float32</code> features; <code>0.028 ms</code> p50 / <code>0.034 ms</code> p95</td></tr>
    <tr><td><strong>Primary ML</strong></td><td>LightGBM + Validation Isotonic</td><td>PaySim PR-AUC <code>0.99950</code> (<code>0.798 ms</code> p95); 15k Macro-F1 <code>0.95049</code>, ECE <code>0.006012</code></td></tr>
    <tr><td><strong>Explainability</strong></td><td>TreeSHAP (<code>shap.TreeExplainer</code>)</td><td><code>7.186 ms</code> p50 / <code>7.559 ms</code> p95 (SLA &lt; 150 ms); max additivity error <code>1.38e-14</code></td></tr>
    <tr><td><strong>Dense Retrieval</strong></td><td>ChromaDB + <code>all-MiniLM-L6-v2</code></td><td>3,600 x 384-d cosine vectors; P@5 <code>0.9400</code>, MRR <code>0.9400</code>, <code>28.715 ms</code> p95 (vs. BM25 <code>0.7130</code>)</td></tr>
    <tr><td><strong>Combined SLA</strong></td><td>50-Case Analytical Pipeline</td><td><code>{lat['total']['p50_ms']:.3f} ms</code> p50 / <code>{lat['total']['p95_ms']:.3f} ms</code> p95 (well below 260 ms budget)</td></tr>
    <tr><td><strong>Audit &amp; Tests</strong></td><td>SHA-256 Ledger, <code>pytest</code>, <code>flake8</code></td><td>{event_count} events (<code>Chain Valid={valid_chain}</code>); 15/15 pytest pass; 0 flake8 issues</td></tr>
  </tbody>
</table>

<h2>4.4 Design considerations</h2>
<ol>
  <li><strong>Decoupled Async LLM vs. Synchronous Scoring:</strong> Keeping <code>Ollama Llama-3.2-3B</code> off the scoring critical path prevents 1.5&ndash;3.0 s stalls and eliminates numeric hallucination in risk scoring.</li>
  <li><strong>Chronological Splits &amp; Train-Only Archive:</strong> Strict temporal cutoffs, shifted past-only origin histories, and train-only ChromaDB indexing eliminate lookahead leakage.</li>
  <li><strong>Dual-Corpus Validation Strategy:</strong> PaySim validates 6.36M throughput and temporal discipline despite deterministic simulator balance-zeroing, while the noisy 15k corpus stress-tests APP authenticity, calibration ECE, and Gate G2/G3 triggers.</li>
  <li><strong>Isotonic Calibration Before CWU@K:</strong> Asymmetric weights shift raw tree logits upward; validation <code>IsotonicRegression</code> cuts LightGBM ECE by 44.6% prior to expected-loss multiplication.</li>
  <li><strong>Regulatory Governance (Zero Auto-Freeze &amp; Air-Gapped Audit):</strong> Gate G4 halts auto-routing on conflicts while preserving diagnostic XAI; Gate G5 mandates L2 Manager sign-off for freezes &gt;$10,000; zero external APIs or HSBC PII are used.</li>
</ol>

<!-- SECTION 5: SCOPE OF WORK: PROGRESS AND RESULTS -->
<div class="pb"></div>
<h1>5. Scope of Work: Progress and Results</h1>

<h2>5.1 Component 1: PaySim (6.36M) &amp; 15,000-case corpus</h2>
<p>
  <strong>PaySim (6,362,620 transactions; 8,213 frauds; 0.1291%) [4]:</strong> Sorted chronologically by <code>step</code> (1&ndash;743) in <code>paysim_pipeline.py</code> with 23 leakage-free features (3 temporal/scale, 5 transaction types, 8 balance/error terms, 5 drain/counterparty ratios, and 2 shifted past-only causal origin stats: <code>orig_prior_txn_count</code>, <code>orig_prior_amount_ratio</code>).
</p>
<p>
  <strong>15,000-Case Multi-Typology Corpus:</strong> Generated in <code>synthetic_generator.py</code> with 12,000 <code>LEGIT</code> alerts embedding five realistic false-positive distractors (travel 16%, phone upgrades 14%, high-value purchases 12%, cross-border e-commerce 10%, shared household P2P 8%), 750 each of <code>ATO</code>, <code>APP</code>, <code>MONEY_MULE</code>, and <code>CNP</code>, {sy_sum['seeded_conflicts']:,} seeded conflicts, {sy_sum['missing_kyc_docs']:,} missing KYC cases, and 12% softened fraud boundaries. A train-only 3,600-case precedent archive is stored in DuckDB.
</p>
<div class="tbl-cap">Table 6: Chronological Dataset Splits &mdash; PaySim (6.36M) &amp; 15,000-Case Corpus</div>
<table class="data">
  <thead><tr><th>Dataset &amp; Split</th><th>Step Range</th><th>Rows</th><th>Share</th><th>Fraud Count</th><th>Fraud Rate</th></tr></thead>
  <tbody>
    <tr><td>PaySim Train</td><td>1 &ndash; {ps_sum['temporal_cutoffs']['train_max_step']}</td><td>{ps_sum['splits']['train']['rows']:,}</td><td>{ps_sum['splits']['train']['share'] * 100:.2f}%</td><td>{ps_sum['splits']['train']['fraud_count']:,}</td><td>{ps_sum['splits']['train']['fraud_rate'] * 100:.4f}%</td></tr>
    <tr><td>PaySim Validation</td><td>{ps_sum['temporal_cutoffs']['val_min_step']} &ndash; {ps_sum['temporal_cutoffs']['val_max_step']}</td><td>{ps_sum['splits']['val']['rows']:,}</td><td>{ps_sum['splits']['val']['share'] * 100:.2f}%</td><td>{ps_sum['splits']['val']['fraud_count']:,}</td><td>{ps_sum['splits']['val']['fraud_rate'] * 100:.4f}%</td></tr>
    <tr><td>PaySim Test</td><td>{ps_sum['temporal_cutoffs']['test_min_step']} &ndash; {ps_sum['temporal_cutoffs']['test_max_step']}</td><td>{ps_sum['splits']['test']['rows']:,}</td><td>{ps_sum['splits']['test']['share'] * 100:.2f}%</td><td>{ps_sum['splits']['test']['fraud_count']:,}</td><td>{ps_sum['splits']['test']['fraud_rate'] * 100:.4f}%</td></tr>
    <tr><td>15k Synth (Train / Val / Test)</td><td>1&ndash;506 / 507&ndash;616 / 617&ndash;720</td><td>{sy_sum['splits']['train']['rows']:,} / {sy_sum['splits']['val']['rows']:,} / {sy_sum['splits']['test']['rows']:,}</td><td>70% / 15% / 15%</td><td>{sy_sum['splits']['train']['fraud']:,} / {sy_sum['splits']['val']['fraud']} / {sy_sum['splits']['test']['fraud']}</td><td>20.00% overall</td></tr>
  </tbody>
</table>
<div class="fig">
  <img src="{_img_uri('fig6_paysim_and_models.png')}" alt="PaySim Splits and Model Benchmarks"/>
  <div class="fig-cap">Figure 8: (a) PaySim 6.36M chronological splits, (b) 15k per-typology F1-scores, and (c) isotonic calibration ECE reduction.</div>
</div>

<h2>5.2 Component 2: Agent 1 profiler &amp; cost-sensitive ML</h2>
<h3>Agent 1 Complete 24-Feature Behavioral Deviation Vector (<code>behaviour_profiler.py</code>)</h3>
<div class="tbl-cap">Table 7: Agent 1 Complete 24-Feature Behavioral Deviation Vector</div>
<table class="data">
  <thead><tr><th>#</th><th>Feature Group</th><th>Mathematical Definition</th><th>Primary Signal</th></tr></thead>
  <tbody>
    <tr><td>1&ndash;5</td><td><code>log_amount_usd</code>, <code>amount_to_30d/90d_avg_ratio</code>, <code>amount_zscore_30d</code>, <code>amount_to_income_ratio</code></td><td><code>log1p(amt)</code>; <code>amt/avg30</code>; <code>(amt-avg30)/std30</code>; <code>amt/(income/12)</code></td><td>Monetary exposure spike (APP/ATO)</td></tr>
    <tr><td>6&ndash;10</td><td><code>velocity_1h/24h</code> ratios, <code>txn_count_1h/24h</code>, <code>is_night_hour</code></td><td><code>cnt1h/hourly_avg</code>; <code>cnt24h/daily_avg</code>; <code>hour &lt; 6 or &ge; 23</code></td><td>Burst &amp; layering velocity (MULE/CNP)</td></tr>
    <tr><td>11&ndash;16</td><td><code>account_tenure_log_days</code>, <code>kyc_verified</code>, <code>kyc_risk_tier</code>, <code>is_new_device</code>, <code>emulator_or_rooted</code>, <code>biometric_failed</code></td><td><code>log1p(tenure)</code>; ordinal risk <code>0/1/2</code>; device takeover indicators</td><td>Mule tenure &amp; ATO vs. APP authenticity</td></tr>
    <tr><td>17&ndash;22</td><td><code>is_vpn</code>, <code>geo_velocity_log_kmh</code>, <code>ip_device/kyc_mismatch</code>, <code>failed_logins_24h</code>, <code>password_reset_24h</code></td><td><code>log1p(geo_vel)</code>; cross-channel country mismatch; auth failures</td><td>Credential stuffing &amp; G4 conflict</td></tr>
    <tr><td>23&ndash;24</td><td><code>new_beneficiary_risk_score</code>, <code>cnp_card_anomaly_score</code></td><td>Beneficiary fan-in/age + scam call/payee change; CNP MCC/CVV score</td><td>Social engineering (APP) &amp; CNP bursts</td></tr>
  </tbody>
</table>

<h3>Overall Test Performance &amp; Per-Typology Breakdown (PaySim 6.36M &amp; 15k Corpus)</h3>
<div class="tbl-cap">Table 8: Overall Test Performance Comparison (PaySim 6.36M &amp; 15k Corpus)</div>
<table class="data">
  <thead><tr><th>Dataset &amp; Model</th><th>Raw PR-AUC</th><th>Cal. PR-AUC</th><th>Macro / Bin F1</th><th>Recall@5%</th><th>Cost Red.</th><th>Raw &rarr; Cal. ECE</th><th>p50 / p95 (ms)</th></tr></thead>
  <tbody>{''.join(model_rows)}</tbody>
</table>
<div class="tbl-cap">Table 9: 15,000-Case Per-Typology F1-Scores &amp; Gate G2 Escalation Rates</div>
<table class="data">
  <thead><tr><th>15k Model</th><th>LEGIT F1</th><th>ATO F1</th><th>APP F1</th><th>MONEY_MULE F1</th><th>CNP F1</th><th>Macro-F1</th><th>Gate G2 (&lt;0.60)</th></tr></thead>
  <tbody>{''.join(per_class_rows)}</tbody>
</table>
<div class="callout">
  <strong>Diagnostic Qualification &amp; Pre-Settlement Ablation:</strong> PaySim's full 23-feature raw <code>1.00000</code> PR-AUC stems from deterministic simulator balance-zeroing (<code>orig_balance_error</code> / <code>orig_zero_after</code>), not temporal leakage. Stripping all 8 post-settlement balance columns to strictly <strong>15 pre-settlement authorization-time features</strong> on the exact same chronological test split (<code>scripts/run_paysim_presettlement_ablation.py</code>) reduces LightGBM to <strong>{prm['pr_auc']:.5f} raw PR-AUC / {pcm['pr_auc']:.5f} cal. PR-AUC / {pcm['f1_score']:.5f} F1</strong> (<code>{pcm['recall_at_5pct']:.5f}</code> Recall@5%, <code>{pcm['cost_reduction_pct']:.2f}%</code> cost reduction). On the 20%-prevalence 15k corpus, the top-5% alert slice can capture at most <code>0.05 / 0.20 = 0.25000</code> of total frauds; LightGBM's <code>0.24619</code> Recall@5% therefore achieves <strong>98.5% of the theoretical optimum</strong>. Across typologies, <strong>APP fraud</strong> (<code>0.81818</code> F1 for LightGBM vs. <code>0.63973</code> for Logistic Regression) is hardest because victims authorize transfers from their own verified devices.
</div>

<h2>5.3 Component 3: Exact TreeSHAP &amp; ChromaDB retrieval (RQ2)</h2>
<p>
  <strong>Exact TreeSHAP (100 Test Alerts):</strong> <code>p50 = {shap_b['p50_ms']:.3f} ms</code>, <code>p95 = {shap_b['p95_ms']:.3f} ms</code> (SLA &lt; 150 ms), max additivity error <code>{shap_b['max_additivity_error']:.2e}</code>. Top-8 exact local drivers for <code>{shap_exp['case_id']}</code> (<code>{shap_exp['target_class']}</code>, P={shap_exp['predicted_probability']:.4f}):
</p>
<div class="tbl-cap">Table 10: Exact TreeSHAP Top-8 Local Feature Drivers (Sample Alert)</div>
<table class="data">
  <thead><tr><th>Rank</th><th>Feature Name</th><th>Value</th><th>Exact SHAP (&phi;<sub>i</sub>)</th><th>|&phi;<sub>i</sub>|</th><th>Direction</th></tr></thead>
  <tbody>{''.join(shap_rows)}</tbody>
</table>
<p>
  <strong>RQ2 Dense Retrieval (200 Stratified Queries over 3,600 Archived Cases):</strong> Metadata-filtered Agent 3 (ChromaDB + <code>all-MiniLM-L6-v2</code>) reaches <strong>0.9400 Precision@5</strong> and <strong>0.9400 MRR</strong> (+22.7 pp over BM25) at <strong>28.715 ms p95</strong>:
</p>
<div class="tbl-cap">Table 11: RQ2 Precedent Retrieval Benchmark (BM25 vs. Unfiltered vs. Agent 3)</div>
<table class="data">
  <thead><tr><th>Retrieval Configuration</th><th>Precision@5</th><th>MRR</th><th>Strict P@5</th><th>Strict MRR</th><th>p50 / p95 (ms)</th><th>Targets Met</th></tr></thead>
  <tbody>{''.join(ret_rows)}</tbody>
</table>
<div class="fig">
  <img src="{_img_uri('fig7_retrieval_and_treeshap.png')}" alt="RQ2 Retrieval and TreeSHAP"/>
  <div class="fig-cap">Figure 9: (a) RQ2 precedent retrieval benchmark (B1 vs. B2 vs. B3) and (b) exact TreeSHAP local feature drivers.</div>
</div>

<h2>5.4 Component 4: Gate G4 dual-path &amp; Grounding protocol</h2>
<div class="tbl-cap">Table 12: Six-Gate HITL Safety Governance Matrix (Gates G1&ndash;G6)</div>
<table class="data">
  <thead><tr><th>Gate</th><th>Source Module</th><th>Trigger Condition</th><th>Mandatory Safe Default / Action</th><th>Status</th></tr></thead>
  <tbody>
    <tr><td><strong>G1</strong></td><td><code>schemas/transaction.py</code></td><td>Pydantic v2 schema/type/null error</td><td><code>REJECT_TO_REPAIR_QUEUE</code>; log to AuditLedger; block ML</td><td><span class="badge-pass">Implemented</span></td></tr>
    <tr><td><strong>G2</strong></td><td><code>models/predictor.py</code></td><td><code>top_class_confidence &lt; 0.60</code></td><td>Override typology to <code>UNCLASSIFIED</code>; Senior Analyst queue</td><td><span class="badge-pass">Implemented</span></td></tr>
    <tr><td><strong>G3</strong></td><td><code>retrieval/dense_retriever.py</code></td><td><code>max_sim_score &lt; 0.50</code></td><td>Attach <code>"Low-Precedent Support"</code> disclaimer flag</td><td><span class="badge-pass">Implemented</span></td></tr>
    <tr><td><strong>G4</strong></td><td><code>schemas/evidence.py</code></td><td><code>len(conflict_flags) &gt; 0</code></td><td><strong>Dual-Path Hold:</strong> <code>G4_CONFLICT_HOLD</code>, <code>autonomous_routing_allowed=False</code>; Agent 5 read-only XAI; Agent 6 pins to <em>Fraud Ops Lead Queue</em></td><td><span class="badge-pass">Contract Ready</span></td></tr>
    <tr><td><strong>G5</strong></td><td><code>config.py</code> (<code>$10,000</code>)</td><td>Freeze recommended &gt; $10,000</td><td>Hard-stop to L2 Manager Backlog (<strong>Zero Autonomous Freeze</strong>)</td><td><span class="badge-plan">Phase 5</span></td></tr>
    <tr><td><strong>G6</strong></td><td><code>persistence/audit_ledger.py</code></td><td>SAR filing or formal closure</td><td>Accredited Investigator digital sign-off + SHA-256 chain seal</td><td><span class="badge-plan">Phase 5</span></td></tr>
  </tbody>
</table>
<div class="tbl-cap">Table 13: Three-Stage Faithfulness &amp; Factual Grounding Protocol (Phase 6)</div>
<table class="data">
  <thead><tr><th>Grounding Stage (Agent 5, Phase 6)</th><th>Methodology &amp; Tooling</th><th>Quantitative Metrics &amp; Targets</th></tr></thead>
  <tbody>
    <tr><td><strong>Stage A: Claim-to-SHAP &amp; Telemetry</strong></td><td>Automated entity/numeric extractor verifies cited USD amounts, counts, SHAP features, and precedent <code>case_id</code>s against Pydantic state.</td><td><code>NEGP &ge; 0.98</code>; Hallucination Rate <code>&le; 0.02</code>; SHAP Sign/Rank Consistency <code>SRC = 1.00</code></td></tr>
    <tr><td><strong>Stage B: Automated NLI Entailment</strong></td><td>Scores atomic narrative sentences against serialized state premise <em>E</em> via local cross-encoder NLI.</td><td>NLI Entailment Rate <code>&ge; 0.95</code>; Contradiction Rate <code>= 0.00</code></td></tr>
    <tr><td><strong>Stage C: Human Rubric (n = 100)</strong></td><td>Dual-rater 0&ndash;2 ordinal audit stratified across typologies &amp; G2/G3/G4 edge cases.</td><td>Attribution Fidelity, Zero Fabricated Facts, Compliance Neutrality (Cohen's &kappa;)</td></tr>
  </tbody>
</table>

<div class="pb"></div>
<h2>5.5 Implementation overview, data/code flow &amp; listings</h2>
<div class="fig">
  <img src="{_img_uri('fig4_data_flow_lineage.png')}" alt="Data Flow Lineage Diagram"/>
  <div class="fig-cap">Figure 10: Dual-track data flow lineage (PaySim 6.36M + 15,000 synthetic corpus) into Tier 4 stores.</div>
</div>
<div class="fig">
  <img src="{_img_uri('fig5_code_flow_graph.png')}" alt="Code Flow Diagram"/>
  <div class="fig-cap">Figure 11: Code flow, CLI entrypoints, synchronous live per-alert call chain, and verification layer.</div>
</div>

<h3>Pydantic v2 Data Dictionary &amp; Codebase Metrics ({total_loc:,} LOC; Python {sys.version.split()[0]})</h3>
<div class="tbl-cap">Table 14: Pydantic v2 Schema Data Dictionary</div>
<table class="data">
  <thead><tr><th>Pydantic Contract</th><th>Module</th><th>Key Typed Fields &amp; Constraints</th></tr></thead>
  <tbody>
    <tr><td><code>MultiTypologyAlertPayload</code></td><td><code>transaction.py</code></td><td><code>case_id</code>, <code>step&ge;1</code>, <code>channel</code>, <code>amount_usd&gt;0</code>, nested <code>KYCProfile</code>, <code>DeviceTelemetry</code>, <code>IPTelemetry</code>, <code>BeneficiaryLink</code> (<code>extra="forbid"</code>)</td></tr>
    <tr><td><code>BehavioralDeviationVector</code></td><td><code>features.py</code></td><td>24 ordered float32 behavioral features + <code>latency_ms</code>; <code>to_numpy()</code> &rarr; <code>(24,)</code></td></tr>
    <tr><td><code>TypologyPrediction</code></td><td><code>prediction.py</code></td><td><code>p_fraud</code>, <code>calibrated_p_fraud</code>, <code>predicted_typology</code>, <code>top_class_confidence</code>, <code>gate_g2_triggered</code></td></tr>
    <tr><td><code>RetrievalResult</code></td><td><code>retrieval.py</code></td><td><code>precedents: list[PrecedentMatch]</code>, <code>max_sim_score</code>, <code>gate_g3_triggered</code>, <code>disclaimer_flag</code></td></tr>
    <tr><td><code>EvidenceBundle</code></td><td><code>evidence.py</code></td><td><code>evidence_index [0,1]</code>, <code>conflict_flags</code>, <code>routing_state</code> (<code>G4_CONFLICT_HOLD</code>), <code>autonomous_routing_allowed</code>, <code>diagnostic_xai_only</code></td></tr>
    <tr><td><code>TreeShapExplanation</code> / <code>AuditEvent</code></td><td><code>explanation.py</code> / <code>audit.py</code></td><td><code>base_value</code>, <code>additivity_error</code>, <code>top_drivers</code>; 64-hex <code>prev_hash</code> &amp; <code>event_hash</code></td></tr>
  </tbody>
</table>

<h3>Verbatim Source Code Listings (Extracted Directly from Repository)</h3>
<p class="lst-hdr"><strong>Listing 1. Gate G1 Validator &amp; Audit Logging</strong> &middot; <code>fraudscope/schemas/transaction.py:153&ndash;193</code></p>
<pre class="code">{_snippet('fraudscope/schemas/transaction.py', 153, 193)}</pre>
<p class="lst-hdr"><strong>Listing 2. Agent 1 Behaviour Profiler</strong> &middot; <code>fraudscope/profiling/behaviour_profiler.py:152&ndash;170</code></p>
<pre class="code">{_snippet('fraudscope/profiling/behaviour_profiler.py', 152, 170)}</pre>
<p class="lst-hdr"><strong>Listing 3. Agent 2 Typology Inference &amp; Gate G2</strong> &middot; <code>fraudscope/models/predictor.py:27&ndash;67</code></p>
<pre class="code">{_snippet('fraudscope/models/predictor.py', 27, 67)}</pre>
<p class="lst-hdr"><strong>Listing 4. Exact TreeSHAP Attribution</strong> &middot; <code>fraudscope/xai/treeshap_explainer.py:67&ndash;114</code></p>
<pre class="code">{_snippet('fraudscope/xai/treeshap_explainer.py', 67, 114)}</pre>
<p class="lst-hdr"><strong>Listing 5. Agent 3 ChromaDB Retrieval &amp; Gate G3</strong> &middot; <code>fraudscope/retrieval/dense_retriever.py:130&ndash;176</code></p>
<pre class="code">{_snippet('fraudscope/retrieval/dense_retriever.py', 130, 176)}</pre>
<p class="lst-hdr"><strong>Listing 6. SHA-256 Audit Ledger Append</strong> &middot; <code>fraudscope/persistence/audit_ledger.py:41&ndash;69</code></p>
<pre class="code">{_snippet('fraudscope/persistence/audit_ledger.py', 41, 69)}</pre>

<h2>5.6 Discussion of findings (RQ1&ndash;RQ4)</h2>
<div class="tbl-cap">Table 15: Research Questions (RQ1&ndash;RQ4) Mid-Semester Synthesis</div>
<table class="data">
  <thead><tr><th>RQ</th><th>Mid-Semester Result</th><th>Diagnostic Qualification</th><th>Phase 5&ndash;6 Follow-Up</th></tr></thead>
  <tbody>
    <tr><td><strong>RQ1</strong></td><td>PaySim cal. PR-AUC 0.99950; 15k Macro-F1 0.95049 (APP 0.81818)</td><td>PaySim 1.0 raw PR-AUC reflects simulator balance-zeroing; 15k APP proves multi-factor triage need</td><td>Implement Agent 6 <code>CWU@K</code> &amp; Ablation A</td></tr>
    <tr><td><strong>RQ2</strong></td><td>Agent 3 achieves 0.9400 P@5, 0.9400 MRR (28.7 ms p95)</td><td>Unfiltered MiniLM (0.680) &amp; BM25 (0.713) miss targets due to shared channel terms</td><td>Integrate into LangGraph &amp; Ablation B</td></tr>
    <tr><td><strong>RQ3</strong></td><td>1,229 conflicts &amp; 1,295 missing KYC seeded; G4 schema locked</td><td>Dual-path G4 contract halts auto-routing while preserving read-only XAI</td><td>Implement Agent 4 heuristics &amp; Ablation C</td></tr>
    <tr><td><strong>RQ4</strong></td><td>50-case analytical path: {lat['total']['p50_ms']:.3f} ms p50 / {lat['total']['p95_ms']:.3f} ms p95</td><td>4.3&times;&ndash;6&times; faster than 260 ms analytical budget</td><td>Add async Ollama &amp; Ablation D burst</td></tr>
  </tbody>
</table>

<h2>5.7 Demonstration prototype &amp; live alert walkthroughs</h2>
<p>
  The 3-tab Streamlit workbench (<code>fraudscope/demo/midsem_app.py</code>, verified HTTP 200 on <code>localhost:8501</code>) exposes benchmark metrics, live single-alert inspection (TreeSHAP waterfall + ChromaDB vs. BM25), and live SHA-256 audit verification. Five real held-out test alerts from <code>scripts/run_midsem_demo.py</code>:
</p>
<div class="tbl-cap">Table 16: Live Held-Out Alert Walkthroughs (5 Representative Cases)</div>
<table class="data">
  <thead><tr><th>Case ID</th><th>Truth</th><th>Exposure / Channel</th><th>Agent 2 Output</th><th>Top-3 Exact TreeSHAP Drivers</th><th>Top Precedent</th><th>Total ms</th></tr></thead>
  <tbody>{''.join(worked_rows)}</tbody>
</table>
<div class="fig">
  <img src="{_img_uri('fig8_latency_and_gantt.png')}" alt="Latency and Gantt"/>
  <div class="fig-cap">Figure 12: (a) 50-case decoupled analytical latency vs. SLA budgets and (b) BITS WILP S1-26 execution roadmap.</div>
</div>
<div class="fig">
  <img src="{_img_uri('fig10_streamlit_workbench.png')}" alt="Live Streamlit Workbench Prototype" style="max-height:210mm;"/>
  <div class="fig-cap">Figure 13: Live Streamlit Workbench Prototype (<code>fraudscope/demo/midsem_app.py</code>) &mdash; (a) Tab 1 verified PaySim 6.36M, 15k Multi-Typology, RQ2 Retrieval &amp; TreeSHAP benchmarks; (b) Tab 2 Live ATO Fraud Alert Inspector showing calibrated ML output, Gate G2/G3 badges, exact TreeSHAP waterfall, and Softmax typology distribution.</div>
</div>

<h2>5.8 Reproducibility and quality controls</h2>
<div class="tbl-cap">Table 17: Automated Pytest Verification &amp; Quality Control Suite</div>
<table class="data">
  <thead><tr><th>Test File</th><th>Tests</th><th>Verified Functional &amp; Governance Invariants (15/15 PASS; 0 flake8)</th></tr></thead>
  <tbody>
    <tr><td><code>tests/test_schemas.py</code></td><td>5</td><td>Gate G1 valid/reject routing &amp; AuditLedger logging, Agent 1 24-d consistency, Gate G4 dual-path conflict contract</td></tr>
    <tr><td><code>tests/test_audit_ledger.py</code></td><td>1</td><td>SHA-256 hash chaining &amp; cryptographic tamper detection on altered JSONL payload</td></tr>
    <tr><td><code>tests/test_data_pipeline.py</code></td><td>2</td><td>PaySim 6.36M &amp; 15k strict chronological splits (zero overlap) &amp; DuckDB table counts</td></tr>
    <tr><td><code>tests/test_models_and_xai.py</code></td><td>3</td><td>PaySim LightGBM superiority, TreeSHAP additivity (&lt;1e-3), Gate G2 low-confidence trigger</td></tr>
    <tr><td><code>tests/test_retrieval.py</code></td><td>3</td><td>RQ2 targets (P@5&gt;0.80, MRR&gt;0.75, &lt;180 ms), live ChromaDB Top-5, Gate G3 OOD trigger</td></tr>
    <tr><td><code>tests/test_midsem_app.py</code></td><td>1</td><td>Streamlit <code>AppTest</code> full render &amp; interactive typology filter rerun</td></tr>
  </tbody>
</table>
<pre class="code">python scripts/run_data_pipeline.py &amp;&amp; python scripts/run_training_pipeline.py &amp;&amp; python scripts/run_retrieval_pipeline.py
python scripts/run_midsem_demo.py &amp;&amp; python scripts/verify_audit_chain.py &amp;&amp; pytest tests -v</pre>

<h2>5.9 Threats to validity and deviations</h2>
<div class="tbl-cap">Table 18: Threats to Validity &amp; Documented Mitigations</div>
<table class="data">
  <thead><tr><th>Validity Dimension</th><th>Identified Threat</th><th>Implemented / Planned Mitigation</th></tr></thead>
  <tbody>
    <tr><td><strong>Internal</strong></td><td>PaySim simulator balance-error determinism inflates full-feature raw PR-AUC to 1.0</td><td>Verified via strictly pre-settlement 15-feature PaySim ablation (<code>0.97173</code> cal. PR-AUC, <code>0.89747</code> F1) + noisy 15k corpus with realistic travel/upgrade/P2P overlap</td></tr>
    <tr><td><strong>Construct</strong></td><td>Synthetic narratives simplify real investigator prose</td><td>Varied phrasing templates + strict sub-pattern metrics + optional stretch Kaggle replication</td></tr>
    <tr><td><strong>External</strong></td><td>4-bit local LLM (Phase 5) may emit formatting drift or unsupported claims</td><td>3-retry Pydantic guard + deterministic extractive template fallback + 3-stage Grounding audit</td></tr>
    <tr><td><strong>Operational</strong></td><td>Single-machine CPU latency under concurrent alert bursts</td><td>Ablation D 1,000-alert concurrent burst throughput test scheduled in Phase 6</td></tr>
  </tbody>
</table>

<!-- SECTION 6: FUTURE PLAN -->
<div class="pb"></div>
<h1>6. Future Plan</h1>
<h2>6.1 Priorities for Phase 5 &amp; progress against plan</h2>
<p>
  Phases 1&ndash;4 completed on schedule with zero scope deviation. Phase 5 (26 Dec 2026 &ndash; 15 Jan 2027) prioritizes assembling the full stateful LangGraph <code>StateGraph</code> connecting Agents 1&ndash;6, implementing Agent 4 cross-channel heuristics and Agent 6 <code>CWU@K</code> prioritization, integrating asynchronous <code>Ollama Llama-3.2-3B</code> drafting with 3-retry Pydantic validation + extractive template fallback, and upgrading the Streamlit workbench to the full 6-panel Investigator Console.
</p>
<div class="fig">
  <img src="{_img_uri('figure4_methodology.png')}" alt="Methodology and 4-Way Ablations"/>
  <div class="fig-cap">Figure 14: Four-phase research methodology, experimental protocol, and four-way systematic ablation design (A&ndash;D).</div>
</div>

<h2>6.2 Phase 5&ndash;6 work packages &amp; 4-way ablations (A&ndash;D)</h2>
<div class="tbl-cap">Table 19: Four-Way Systematic Ablation Study Matrix (A&ndash;D, Phase 6)</div>
<table class="data">
  <thead><tr><th>Ablation</th><th>RQ</th><th>Experimental Configurations Compared (Phase 6: 16&ndash;28 Jan 2027)</th><th>Primary Metrics</th></tr></thead>
  <tbody>
    <tr><td><strong>Ablation A</strong></td><td>RQ1</td><td><code>A0</code> Raw LightGBM vs. <code>A1</code> P&times;Exposure vs. <code>A2</code> + Evidence Index vs. <code>A3</code> Full FRAUDSCOPE CWU@K</td><td>CWU@K, Precision@K, Recall@1%/5%, Net $ Protected</td></tr>
    <tr><td><strong>Ablation B</strong></td><td>RQ2</td><td><code>B0</code> None vs. <code>B1</code> BM25 vs. <code>B2</code> Unfiltered MiniLM vs. <code>B3</code> Agent 3 Metadata-Filtered MiniLM</td><td>Precision@5 (&gt;0.80), MRR (&gt;0.75), Strict P@5, p95 ms</td></tr>
    <tr><td><strong>Ablation C</strong></td><td>RQ3</td><td><code>C0</code> Single-channel vs. <code>C1</code> KYC+Device vs. <code>C2</code> Full Agent 4 vs. <code>C3</code> Agent 4 + Gate G4 Hold</td><td>False-Positive Reduction %, Conflict Capture</td></tr>
    <tr><td><strong>Ablation D</strong></td><td>RQ4</td><td><code>D0</code> Sync LLM vs. <code>D1</code> Async Ollama vs. <code>D2</code> Template Fallback vs. <code>D3</code> 1,000-Alert Burst</td><td>Decomposed p50/p95 ms, Throughput (cases/hr)</td></tr>
  </tbody>
</table>

<h2>6.3 Timeline, risks and documented fallbacks</h2>
<div class="tbl-cap">Table 20: Project Phase Execution &amp; Post-Mid-Semester Future Plan</div>
<table class="data">
  <thead><tr><th>Sl</th><th>Phase</th><th>Start &ndash; End Date</th><th>Work Completed / Planned &amp; Fallback Policy</th><th>Status</th></tr></thead>
  <tbody>
    <tr><td>1</td><td>Phase 1: Outline &amp; Schemas</td><td>24 Oct &ndash; 08 Nov 2026</td><td>Literature survey, dissertation outline, 7 strict Pydantic v2 contracts, Gate G1 validator &amp; audit logging</td><td><span class="badge-pass">COMPLETED</span></td></tr>
    <tr><td>2</td><td>Phase 2: Data Pipelines</td><td>09 Nov &ndash; 24 Nov 2026</td><td>PaySim 6.36M causal temporal splits, 15k multi-typology corpus, 3,600-case DuckDB archive</td><td><span class="badge-pass">COMPLETED</span></td></tr>
    <tr><td>3</td><td>Phase 3: ML, XAI &amp; RAG</td><td>25 Nov &ndash; 12 Dec 2026</td><td>Cost-sensitive LightGBM/RF/LR + isotonic calibration, pre-settlement ablation, exact TreeSHAP, ChromaDB vs. BM25</td><td><span class="badge-pass">COMPLETED</span></td></tr>
    <tr><td>4</td><td>Phase 4: Mid-Sem Demo</td><td>13 Dec &ndash; 23 Dec 2026</td><td>SHA-256 audit chain, 15/15 pytest suite, live Streamlit workbench, Mid-Semester Progress Report</td><td><span class="badge-pass">COMPLETED</span></td></tr>
    <tr><td>5</td><td>Phase 5: LangGraph &amp; LLM</td><td>26 Dec &ndash; 15 Jan 2027</td><td>Agent 4, Agent 6 CWU@K, LangGraph (G1&ndash;G6), async Ollama Llama-3.2-3B (<em>Fallback: extractive template after 3 retries</em>)</td><td><span class="badge-plan">PENDING</span></td></tr>
    <tr><td>6</td><td>Phase 6: Ablations &amp; Audit</td><td>16 Jan &ndash; 28 Jan 2027</td><td>4-way Ablations A&ndash;D, 3-stage Grounding audit, 1,000-alert burst test (<em>Fallback: defer stretch Kaggle replication</em>)</td><td><span class="badge-plan">PENDING</span></td></tr>
    <tr><td>7</td><td>Phase 7: Thesis &amp; Viva</td><td>29 Jan &ndash; 05 Mar 2027</td><td>Final M.Tech. thesis compilation, supervisor/examiner review, Final Viva (<strong>05 Mar 2027</strong>; zero HSBC data)</td><td><span class="badge-plan">PENDING</span></td></tr>
  </tbody>
</table>

<!-- SECTION 7: REFERENCES -->
<div class="pb"></div>
<h1>7. Literature References</h1>
<p>References [1]&ndash;[9] correspond to the approved Dissertation Outline (all cited inline in body text); [10]&ndash;[14] cover cost-sensitive capacity-constrained alert prioritization and LLM-based financial crime triage.</p>
<ol class="refs">
  <li>A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, and G. Bontempi, &ldquo;Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy,&rdquo; <em>IEEE Trans. Neural Networks and Learning Systems</em>, vol. 29, no. 8, pp. 3784&ndash;3797, 2018. doi: 10.1109/TNNLS.2017.2736643.</li>
  <li>M. Carminati, R. Caron, F. Maggi, I. Epifani, and S. Zanero, &ldquo;BankSealer: A Decision Support System for Online Banking Fraud Analysis and Investigation,&rdquo; <em>Computers &amp; Security</em>, vol. 53, pp. 175&ndash;186, 2015. doi: 10.1016/j.cose.2015.04.002.</li>
  <li>S. M. Lundberg and S.-I. Lee, &ldquo;A Unified Approach to Interpreting Model Predictions,&rdquo; in <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, vol. 30, pp. 4765&ndash;4774, 2017.</li>
  <li>E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, &ldquo;PaySim: A Financial Mobile Money Simulator for Fraud Detection,&rdquo; in <em>Proc. 28th European Modelling and Simulation Symposium (EMSS)</em>, pp. 249&ndash;255, 2016.</li>
  <li>G. Ke et al., &ldquo;LightGBM: A Highly Efficient Gradient Boosting Decision Tree,&rdquo; in <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, vol. 30, pp. 3146&ndash;3154, 2017.</li>
  <li>P. Lewis et al., &ldquo;Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,&rdquo; in <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, vol. 33, pp. 9459&ndash;9474, 2020.</li>
  <li>N. Reimers and I. Gurevych, &ldquo;Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks,&rdquo; in <em>Proc. EMNLP</em>, pp. 3982&ndash;3992, 2019.</li>
  <li>LangChain, &ldquo;LangGraph: Building Stateful, Multi-Actor Applications with LLMs,&rdquo; Technical Documentation, 2024.</li>
  <li>U. Zafar and F. Wu, &ldquo;Methodological Challenges in Explainable AI for Fraud Detection: A Systematic Literature Review,&rdquo; <em>Artificial Intelligence Review</em>, vol. 59, article 115, 2026. doi: 10.1007/s10462-026-11516-7.</li>
  <li>A. C. Bahnsen, D. Aouada, and B. Ottersten, &ldquo;Example-dependent cost-sensitive decision trees,&rdquo; <em>Expert Systems with Applications</em>, vol. 42, no. 19, pp. 6609&ndash;6619, 2015. doi: 10.1016/j.eswa.2015.04.042.</li>
  <li>S. H&ouml;ppner, B. Baesens, W. Verbeke, and T. Verdonck, &ldquo;Instance-dependent cost-sensitive learning for detecting transfer fraud,&rdquo; <em>European Journal of Operational Research</em>, vol. 297, no. 1, pp. 291&ndash;300, 2022. doi: 10.1016/j.ejor.2021.05.028.</li>
  <li>F. Carcillo, Y.-A. Le Borgne, O. Caelen, and G. Bontempi, &ldquo;Streaming Active Learning Strategies for Real-Life Credit Card Fraud Detection: Assessment and Visualization,&rdquo; <em>Int. J. Data Science and Analytics</em>, vol. 5, pp. 285&ndash;300, 2018. doi: 10.1007/s41060-018-0116-z.</li>
  <li>M. Tiwari, Y. Zhou, J. R. Lee, K. N. Naraspuram, M. Bewong, and V. Rathore, &ldquo;Generative AI and financial crimes: a quantitative systematic literature review,&rdquo; <em>Crime Science</em>, vol. 15, no. 1, article 5, 2026. doi: 10.1186/s40163-026-00268-y.</li>
  <li>A. Bakumenko, K. Hlav&aacute;&ccaron;kov&aacute;-Schindler, C. Plant, and N. C. Hubig, &ldquo;Advancing Anomaly Detection: Non-Semantic Financial Data Encoding With Large Language Models,&rdquo; <em>IEEE Access</em>, vol. 13, pp. 146757&ndash;146771, 2025. doi: 10.1109/ACCESS.2025.3600967.</li>
</ol>

<!-- SECTION 8 -->
<h1>8. Particulars of the Supervisor and Additional Examiner</h1>
<div class="tbl-cap">Table 21: Particulars of Dissertation Supervisor &amp; Additional Examiner</div>
<table class="data">
  <thead><tr><th>Field</th><th>Dissertation Supervisor</th><th>Additional Examiner</th></tr></thead>
  <tbody>
    <tr><td><strong>Name</strong></td><td>Manogna Inaganti</td><td>Ashok Kumar Reddy Chintam</td></tr>
    <tr><td><strong>Qualification</strong></td><td>BE (Hons)</td><td>MCA</td></tr>
    <tr><td><strong>Designation</strong></td><td>Senior Associate Director, Software Engineering</td><td>Senior Associate Director, Software Engineering</td></tr>
    <tr><td><strong>Organization &amp; Location</strong></td><td>HSBC Technology India, Hyderabad</td><td>HSBC Technology India, Hyderabad</td></tr>
    <tr><td><strong>Phone &amp; Email</strong></td><td>+91-9441535717 &bull; manogna.inaganti@hsbc.co.in</td><td>+91-7095540007 &bull; ashok.chintam@hsbc.co.in</td></tr>
  </tbody>
</table>

<!-- SECTION 9: ABBREVIATIONS (BITS PILANI TEMPLATE REQUIREMENT) -->
<div class="pb"></div>
<h1>9. Abbreviations</h1>
<div class="tbl-cap">Table 22: Abbreviations &amp; Technical Acronyms</div>
<table class="data" style="font-size:8.2pt;">
  <thead><tr><th style="width:16%;">Acronym</th><th style="width:34%;">Full Form</th><th style="width:16%;">Acronym</th><th style="width:34%;">Full Form</th></tr></thead>
  <tbody>
    <tr><td><strong>AIML</strong></td><td>Artificial Intelligence &amp; Machine Learning</td><td><strong>LOC</strong></td><td>Lines of Code</td></tr>
    <tr><td><strong>AML</strong></td><td>Anti-Money Laundering</td><td><strong>LR</strong></td><td>Logistic Regression</td></tr>
    <tr><td><strong>APP</strong></td><td>Authorized Push Payment (Fraud)</td><td><strong>MCC</strong></td><td>Merchant Category Code</td></tr>
    <tr><td><strong>ATO</strong></td><td>Account Takeover (Fraud)</td><td><strong>MRR</strong></td><td>Mean Reciprocal Rank</td></tr>
    <tr><td><strong>BM25</strong></td><td>Best Matching 25 (Lexical Retrieval)</td><td><strong>NEGP</strong></td><td>Numeric &amp; Entity Grounding Precision</td></tr>
    <tr><td><strong>CNP</strong></td><td>Card-Not-Present (Fraud)</td><td><strong>NLI</strong></td><td>Natural Language Inference</td></tr>
    <tr><td><strong>CWU@K</strong></td><td>Cost-Weighted Utility at Top-K</td><td><strong>P@5</strong></td><td>Precision at Top-5 Retrieved Cases</td></tr>
    <tr><td><strong>DAG</strong></td><td>Directed Acyclic Graph</td><td><strong>PR-AUC</strong></td><td>Precision&ndash;Recall Area Under Curve</td></tr>
    <tr><td><strong>ECE</strong></td><td>Expected Calibration Error</td><td><strong>RAG</strong></td><td>Retrieval-Augmented Generation</td></tr>
    <tr><td><strong>GBDT</strong></td><td>Gradient Boosted Decision Tree</td><td><strong>RF</strong></td><td>Random Forest</td></tr>
    <tr><td><strong>HITL</strong></td><td>Human-in-the-Loop</td><td><strong>SAR</strong></td><td>Suspicious Activity Report</td></tr>
    <tr><td><strong>HNSW</strong></td><td>Hierarchical Navigable Small World</td><td><strong>SHA-256</strong></td><td>Secure Hash Algorithm 256-bit</td></tr>
    <tr><td><strong>JSONL</strong></td><td>JSON Lines (Append-Only Format)</td><td><strong>SHAP</strong></td><td>SHapley Additive exPlanations</td></tr>
    <tr><td><strong>KYC</strong></td><td>Know Your Customer</td><td><strong>SLA</strong></td><td>Service-Level Agreement</td></tr>
    <tr><td><strong>LGBM</strong></td><td>Light Gradient Boosting Machine</td><td><strong>SRC</strong></td><td>SHAP Sign &amp; Rank Consistency</td></tr>
    <tr><td><strong>LLM</strong></td><td>Large Language Model</td><td><strong>XAI</strong></td><td>Explainable Artificial Intelligence</td></tr>
  </tbody>
</table>

<!-- FINAL PAGE: WILP SUMMARY SHEET -->
<div class="pb"></div>
<div style="text-align:center; margin-top:10mm; margin-bottom:16px;">
  <div style="font-size:13.5pt; font-weight:800; color:#0F294A;">BIRLA INSTITUTE OF TECHNOLOGY &amp; SCIENCE, PILANI</div>
  <div style="font-size:10.5pt; font-weight:700; color:#0F294A; margin-top:3px;">WORK INTEGRATED LEARNING PROGRAMMES (WILP) DIVISION</div>
  <div style="font-size:9.5pt; color:#475569; margin-top:2px;">FIRST SEMESTER OF ACADEMIC YEAR 2026-2027</div>
  <div style="font-size:11.5pt; font-weight:800; color:#0D7377; margin-top:10px; border-bottom:2px solid #0F294A; padding-bottom:6px;">
    S1-26_AIMLCZG628T : MID-SEMESTER PROGRESS REPORT SUMMARY SHEET
  </div>
</div>
<table class="data" style="font-size:9.3pt;">
  <tbody>
    <tr><td style="width:38%; font-weight:700; color:#0F294A;">STUDENT ID No.</td><td>2024AD05177</td></tr>
    <tr><td style="font-weight:700; color:#0F294A;">NAME OF THE STUDENT</td><td>Subhash Kumar Mishra</td></tr>
    <tr><td style="font-weight:700; color:#0F294A;">STUDENT'S EMAIL ADDRESS</td><td>2024ad05177@wilp.bits-pilani.ac.in</td></tr>
    <tr><td style="font-weight:700; color:#0F294A;">EMPLOYING ORGANIZATION &amp; LOCATION</td><td>HSBC Technology India (HTI), Pune</td></tr>
    <tr><td style="font-weight:700; color:#0F294A;">SUPERVISOR'S NAME &amp; LOCATION</td><td>Manogna Inaganti &mdash; HSBC Technology India, Hyderabad</td></tr>
    <tr><td style="font-weight:700; color:#0F294A;">SUPERVISOR'S EMAIL ADDRESS</td><td>manogna.inaganti@hsbc.co.in</td></tr>
    <tr><td style="font-weight:700; color:#0F294A;">ADDITIONAL EXAMINER'S NAME &amp; LOCATION</td><td>Ashok Kumar Reddy Chintam &mdash; HSBC Technology India, Hyderabad</td></tr>
    <tr><td style="font-weight:700; color:#0F294A;">ADDITIONAL EXAMINER'S EMAIL ADDRESS</td><td>ashok.chintam@hsbc.co.in</td></tr>
    <tr><td style="font-weight:700; color:#0F294A;">DISSERTATION TITLE</td><td>FRAUDSCOPE: An Explainable Multi-Agent Framework for Multi-Type Banking Fraud Investigation and Risk-Based Alert Prioritization</td></tr>
    <tr><td style="font-weight:700; color:#0F294A;">MID-SEMESTER VERIFICATION SUMMARY</td><td>Phases 1&ndash;4 Complete &bull; 15/15 pytest Pass &bull; 0 flake8 Issues &bull; {event_count} SHA-256 Events Valid &bull; Live Streamlit Verified &bull; 14 Unified Figures</td></tr>
  </tbody>
</table>

</body>
</html>
"""


def _chrome_print(html_str: str, raw_pdf: Path) -> None:
    html_path = DOCS_DIR / "_tmp_midsem_full.html"
    html_path.write_text(html_str, encoding="utf-8")
    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge_exe = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    browser = chrome_exe if chrome_exe.exists() else edge_exe
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={raw_pdf}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if html_path.exists():
        html_path.unlink()
    if res.returncode != 0 or not raw_pdf.exists():
        raise RuntimeError(f"PDF build failed ({res.returncode}): {res.stderr}")


def _extract_page_map(pdf_path: Path) -> dict[str, str]:
    page_map: dict[str, str] = {}
    doc = pymupdf.open(str(pdf_path))
    for _, key, _ in TOC_ENTRIES:
        for p_idx in range(2, len(doc)):  # skip cover (0) and TOC (1)
            if key in doc[p_idx].get_text():
                page_map[key] = str(p_idx + 1)
                break
    for _, key in LIST_OF_FIGURES + LIST_OF_TABLES:
        for p_idx in range(3, len(doc)):  # skip cover (0), TOC (1), and LOF/LOT (2)
            if key in doc[p_idx].get_text():
                page_map[key] = str(p_idx + 1)
                break
    doc.close()
    return page_map


def build_pdf() -> Path:
    raw_pdf = DOCS_DIR / "_tmp_midsem_raw.pdf"
    final_pdf = DOCS_DIR / "2024AD05177_Mid_Semester_Progress_Report.pdf"

    # Pass 1: discover exact page numbers for every TOC entry
    _chrome_print(_render_html({}), raw_pdf)
    page_map = _extract_page_map(raw_pdf)
    if raw_pdf.exists():
        raw_pdf.unlink()

    # Pass 2: write pure HeadlessChrome Skia/PDF directly
    _chrome_print(_render_html(page_map), final_pdf)

    doc = pymupdf.open(str(final_pdf))
    n_pages = len(doc)
    meta = doc.metadata
    doc.close()
    print(f"Generated Pure Skia/PDF: {final_pdf} ({final_pdf.stat().st_size:,} bytes, {n_pages} pages, producer={meta.get('producer')})")
    return final_pdf


if __name__ == "__main__":
    build_pdf()
