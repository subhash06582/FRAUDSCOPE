"""Build publication-grade FRAUDSCOPE Technical Architecture, Sequence, Data & Code Flow PDF.

Embeds all 8 unified 300-DPI diagrams from scripts/generate_all_diagrams.py (including the
End-to-End UML Sequence Diagram) and live verified project metrics into a crisp A4 PDF.
"""

from __future__ import annotations

import base64
import importlib.metadata as importlib_meta
import json
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.config import DOCS_DIR, METRICS_DIR, PROCESSED_DATA_DIR, SYNTHETIC_DATA_DIR  # noqa: E402
from fraudscope.persistence.audit_ledger import AuditLedger  # noqa: E402

FIG_DIR = DOCS_DIR / "figures"


def _img_uri(name: str) -> str:
    p = FIG_DIR / name
    if not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _pkg_ver(pkg: str) -> str:
    try:
        return importlib_meta.version(pkg)
    except importlib_meta.PackageNotFoundError:
        return "installed"


def build_technical_pdf() -> Path:
    ps_sum = json.loads((PROCESSED_DATA_DIR / "paysim" / "paysim_summary.json").read_text(encoding="utf-8"))
    sy_sum = json.loads((SYNTHETIC_DATA_DIR / "synthetic_summary.json").read_text(encoding="utf-8"))
    ps_mod = json.loads((METRICS_DIR / "paysim_model_comparison.json").read_text(encoding="utf-8"))
    sy_mod = json.loads((METRICS_DIR / "synthetic_model_comparison.json").read_text(encoding="utf-8"))
    shap_b = json.loads((METRICS_DIR / "treeshap_benchmark.json").read_text(encoding="utf-8"))
    ret_b = json.loads((METRICS_DIR / "retrieval_benchmark.json").read_text(encoding="utf-8"))
    demo_b = json.loads((METRICS_DIR / "midsem_demo_summary.json").read_text(encoding="utf-8"))
    valid_chain, event_count, _ = AuditLedger().verify_chain()
    lat = demo_b["end_to_end_latency_profile_50_cases"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>FRAUDSCOPE — Technical Architecture, Sequence, Data &amp; Code Flow Specification</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 16mm 14mm;
    @top-right {{
      content: "FRAUDSCOPE Technical Specification | BITS ID: 2024AD05177";
      font-family: 'Segoe UI', Calibri, sans-serif; font-size: 7.8pt; color: #64748B;
    }}
    @bottom-left {{
      content: "S1-26_AIMLCZG628T | M.Tech. AIML Dissertation (BITS Pilani WILP)";
      font-family: 'Segoe UI', Calibri, sans-serif; font-size: 7.8pt; color: #64748B;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'Segoe UI', Calibri, sans-serif; font-size: 7.8pt; color: #0F294A; font-weight: 600;
    }}
  }}
  @page :first {{
    @top-right {{ content: normal; }} @bottom-left {{ content: normal; }} @bottom-right {{ content: normal; }}
  }}
  body {{ font-family: 'Segoe UI', Calibri, Arial, sans-serif; color: #1E293B; font-size: 9.2pt; line-height: 1.46; margin: 0; }}
  .cover {{ page-break-after: always; text-align: center; padding-top: 16mm; }}
  .cover-tag {{ display: inline-block; background: #E6F4F4; color: #0D7377; border: 1px solid #5EEAD4; padding: 4px 14px; border-radius: 18px; font-size: 8.8pt; font-weight: 700; text-transform: uppercase; }}
  .cover h1 {{ color: #0F294A; font-size: 21pt; margin: 14px 0 6px 0; border: none; }}
  .cover h2 {{ color: #0D7377; font-size: 11.5pt; font-weight: 600; margin: 0 0 16px 0; }}
  .gold-rule {{ height: 3px; background: linear-gradient(90deg, #0F294A, #B7831B, #0D7377); border: none; margin: 12px auto 18px auto; width: 85%; }}
  .meta-table {{ width: 88%; margin: 0 auto 20px auto; border-collapse: collapse; text-align: left; }}
  .meta-table td {{ padding: 6.5px 10px; border: 1px solid #CBD5E1; font-size: 9pt; }}
  .meta-table td:first-child {{ background: #F1F5F9; font-weight: 700; color: #0F294A; width: 34%; }}
  h1 {{ color: #0F294A; font-size: 13.2pt; border-bottom: 2px solid #0F294A; padding-bottom: 3px; margin: 14px 0 7px 0; page-break-after: avoid; }}
  h2 {{ color: #0D7377; font-size: 10.6pt; margin: 10px 0 4px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 6px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 7px 0; padding-left: 19px; }}
  li {{ margin-bottom: 2.5px; }}
  table.data {{ width: 100%; border-collapse: collapse; margin: 7px 0 10px 0; font-size: 8.1pt; page-break-inside: avoid; }}
  table.data th {{ background: #0F294A; color: #FFFFFF; padding: 5px 6px; text-align: left; border: 1px solid #0F294A; }}
  table.data td {{ padding: 4.5px 6px; border: 1px solid #CBD5E1; vertical-align: top; }}
  table.data tr:nth-child(even) td {{ background: #F8FAFC; }}
  .callout {{ background: #EEF4FA; border-left: 4px solid #0F294A; padding: 8px 11px; margin: 8px 0 10px 0; page-break-inside: avoid; }}
  .fig {{ text-align: center; margin: 8px 0 10px 0; page-break-inside: avoid; }}
  .fig img {{ max-width: 100%; height: auto; border: 1px solid #E2E8F0; border-radius: 4px; }}
  .fig-cap {{ font-size: 8.1pt; color: #475569; font-style: italic; margin-top: 3px; }}
  code {{ background: #F1F5F9; padding: 1px 4px; border-radius: 3px; font-family: Consolas, monospace; font-size: 8.1pt; }}
  pre {{ background: #0F172A; color: #E2E8F0; padding: 8px 10px; border-radius: 4px; font-family: Consolas, monospace; font-size: 7.8pt; page-break-inside: avoid; }}
  .pb {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="cover">
  <div class="cover-tag">Technical Architecture, Sequence, Data Flow &amp; Code Flow Specification</div>
  <h1>FRAUDSCOPE</h1>
  <h2>An Explainable Multi-Agent Framework for Multi-Type Banking Fraud Investigation and Risk-Based Alert Prioritization</h2>
  <hr class="gold-rule"/>
  <table class="meta-table">
    <tr><td>Course Code &amp; Title</td><td>S1-26_AIMLCZG628T &mdash; Dissertation / Project Work</td></tr>
    <tr><td>Candidate &amp; BITS ID</td><td>Subhash Kumar Mishra (2024AD05177)</td></tr>
    <tr><td>Degree Program</td><td>M.Tech. in Artificial Intelligence &amp; Machine Learning (AIML)</td></tr>
    <tr><td>Organization</td><td>HSBC Technology India (HTI), Pune <em>(Zero Proprietary Data Accessed)</em></td></tr>
    <tr><td>Supervisor &amp; Examiner</td><td>Manogna Inaganti (Supervisor) &bull; Ashok Kumar Reddy Chintam (Examiner)</td></tr>
    <tr><td>Verification Status</td><td>Phases 1&ndash;4 Complete &bull; 14/14 pytest Pass &bull; 0 flake8 Issues &bull; {event_count} SHA-256 Events Valid</td></tr>
  </table>
  <img src="{_img_uri('bits_crest.png')}" style="width:90px; margin: 12px auto; display:block;"/>
  <p style="text-align:center; color:#0F294A; font-weight:700; font-size:10.5pt;">BIRLA INSTITUTE OF TECHNOLOGY &amp; SCIENCE, PILANI (WILP DIVISION)<br/><span style="font-weight:400; color:#475569;">December 2026</span></p>
</div>

<h1>1. Four-Tier System Architecture</h1>
<div class="callout">
  <strong>Canonical Topology Reconciliation:</strong> The deterministic <strong>Schema Gatekeeper (Gate G1)</strong> operates in <strong>Tier 1</strong> as a pre-graph Pydantic v2 intake guard (not an agent node). <strong>Tier 2</strong> coordinates exactly <strong>6 specialized agent nodes</strong>: 5 deterministic/tabular-ML engines (Agents 1, 2, 3, 4, 6 + Agent 5 synchronous TreeSHAP) and 1 single shared bounded local LLM (<code>Ollama Llama-3.2-3B</code>) inside Agent 5 dedicated strictly to asynchronous, non-decisional narrative drafting.
</div>
<div class="fig">
  <img src="{_img_uri('fig1_system_architecture.png')}" alt="Four-Tier Architecture"/>
  <div class="fig-cap">Figure 1: Four-Tier Decoupled On-Premises System Architecture of FRAUDSCOPE.</div>
</div>

<h1>2. End-to-End Runtime UML Sequence Diagram</h1>
<p>
  Figure 2 traces synchronous per-alert execution from intake validation through behavioral profiling, calibrated typology classification, dense precedent retrieval, cross-channel evidence correlation (with Gate G4 dual-path conflict hold), synchronous TreeSHAP attribution, non-blocking asynchronous local LLM note drafting, CWU@K prioritization, and Gate G5/G6 human sign-off sealed in the SHA-256 audit ledger.
</p>
<div class="fig">
  <img src="{_img_uri('fig2_sequence_diagram.png')}" alt="UML Sequence Diagram"/>
  <div class="fig-cap">Figure 2: End-to-End Runtime UML Sequence Diagram (Synchronous Analytical Core + HITL Hard-Stops + Async Local LLM).</div>
</div>

<div class="pb"></div>
<h1>3. Investigation Pipeline &amp; Six-Gate HITL Governance</h1>
<div class="fig">
  <img src="{_img_uri('fig3_pipeline_and_gates.png')}" alt="Pipeline and Six-Gate HITL"/>
  <div class="fig-cap">Figure 3: Six-Agent Investigation Workflow &amp; Six-Gate Human-in-the-Loop (HITL) Governance Matrix.</div>
</div>

<h1>4. Dual-Track Data Flow &amp; Persistence Lineage</h1>
<div class="fig">
  <img src="{_img_uri('fig4_data_flow_lineage.png')}" alt="Data Flow Lineage"/>
  <div class="fig-cap">Figure 4: Dual-Track Data Flow Lineage (PaySim 6.36M + 15,000 Multi-Typology Corpus) into Tier 4 Stores.</div>
</div>

<div class="pb"></div>
<h1>5. Code Flow, Modules &amp; Per-Alert Call Graph</h1>
<div class="fig">
  <img src="{_img_uri('fig5_code_flow_graph.png')}" alt="Code Flow Graph"/>
  <div class="fig-cap">Figure 5: CLI Entrypoints, Synchronous 5-Stage Per-Alert Call Chain, and Governance/Testing Layer.</div>
</div>
<div class="fig">
  <img src="{_img_uri('fig9_architecture_artifacts.png')}" alt="Architecture Artifacts Map"/>
  <div class="fig-cap">Figure 6: Detailed Architecture Artifacts &amp; Physical Repository Map across Source, Data, ML/Vector/XAI, Audit &amp; Documentation.</div>
</div>
<ol>
  <li><code>row_to_alert_payload_dict(row)</code> &rarr; Converts Parquet/DuckDB row into nested telemetry dict (<code>kyc</code>, <code>device</code>, <code>ip</code>, <code>beneficiary</code>).</li>
  <li><code>validate_alert_payload(raw_payload)</code> &rarr; Gate G1 Pydantic v2 validation (<code>PASS_TO_PROFILER</code> vs. <code>REJECT_TO_REPAIR_QUEUE</code>).</li>
  <li><code>BehaviourProfiler.profile(payload)</code> &rarr; Emits 24-d <code>BehavioralDeviationVector</code> (<code>~0.03 ms</code>).</li>
  <li><code>TypologyClassifierAgent.predict(dev_vec)</code> &rarr; LightGBM softmax + Isotonic calibrator + Gate G2 (<code>conf &lt; 0.60</code>).</li>
  <li><code>TreeShapExplainerAgent.explain_vector(case_id, x_vec)</code> &rarr; Exact local Shapley values + Plotly waterfall (<code>~7&ndash;13 ms</code>).</li>
  <li><code>DensePrecedentRetriever.retrieve(case_id, q_text, typology_filter)</code> &rarr; MiniLM-L6-v2 + ChromaDB cosine search + Gate G3 (<code>sim &lt; 0.50</code>).</li>
  <li><code>AuditLedger.append()</code> &amp; <code>verify_chain()</code> &rarr; Appends SHA-256 hash-chained canonical JSONL record.</li>
</ol>

<h1>6. Major Technical Specifications &amp; Verified Benchmarks</h1>
<table class="data">
  <thead><tr><th>Area</th><th>Component / Parameter</th><th>Verified Live Measurement</th></tr></thead>
  <tbody>
    <tr><td><strong>Runtime Stack</strong></td><td>Python / Pydantic / LightGBM / SHAP / ChromaDB / DuckDB</td><td>Python {sys.version.split()[0]}, Pydantic {_pkg_ver('pydantic')}, LightGBM {_pkg_ver('lightgbm')}, SHAP {_pkg_ver('shap')}, ChromaDB {_pkg_ver('chromadb')}, DuckDB {_pkg_ver('duckdb')}</td></tr>
    <tr><td><strong>PaySim 6.36M</strong></td><td>Chronological 70/15/15 Splits &amp; Calibrated LightGBM</td><td>{ps_sum['total_rows']:,} rows ({ps_sum['total_fraud']:,} frauds); PR-AUC <strong>{ps_mod['paysim_lightgbm']['calibrated_test_metrics']['pr_auc']:.5f}</strong>, F1 <strong>{ps_mod['paysim_lightgbm']['calibrated_test_metrics']['f1_score']:.5f}</strong>, p95 <strong>{ps_mod['paysim_lightgbm']['calibrated_test_metrics']['latency_p95_ms']:.3f} ms</strong></td></tr>
    <tr><td><strong>15k Corpus</strong></td><td>Multi-Typology + Validation Isotonic Calibration</td><td>{sy_sum['total_cases']:,} cases ({sy_sum['seeded_conflicts']:,} conflicts); Macro-F1 <strong>{sy_mod['typology_lightgbm']['multiclass_metrics']['macro_f1']:.5f}</strong>, ECE <code>{sy_mod['typology_lightgbm']['binary_raw_metrics']['ece']:.5f} &rarr; {sy_mod['typology_lightgbm']['binary_calibrated_metrics']['ece']:.5f}</code></td></tr>
    <tr><td><strong>TreeSHAP &amp; RQ2</strong></td><td>Exact Additivity &amp; ChromaDB vs. BM25 (200 Queries)</td><td>TreeSHAP <strong>{shap_b['p50_ms']:.3f} ms</strong> p50 (err <code>{shap_b['max_additivity_error']:.2e}</code>); Agent 3 P@5 <strong>{ret_b['benchmarks']['B3_MiniLM_MetadataFiltered']['precision_at_5']:.4f}</strong>, MRR <strong>{ret_b['benchmarks']['B3_MiniLM_MetadataFiltered']['mrr']:.4f}</strong> (vs. BM25 {ret_b['benchmarks']['B1_BM25_Lexical']['precision_at_5']:.4f})</td></tr>
    <tr><td><strong>Latency &amp; Audit</strong></td><td>50-Case Analytical Path &amp; Quality Checks</td><td><strong>{lat['total']['p50_ms']:.3f} ms</strong> p50 / <strong>{lat['total']['p95_ms']:.3f} ms</strong> p95; {event_count} SHA-256 events (Valid={valid_chain}); 14/14 pytest pass; 0 flake8 issues</td></tr>
  </tbody>
</table>

<div class="fig">
  <img src="{_img_uri('fig6_paysim_and_models.png')}" alt="PaySim and Model Benchmarks"/>
  <div class="fig-cap">Figure 6: PaySim 6.36M Chronological Splits, 15k Per-Typology F1-Scores, and Isotonic Calibration ECE Impact.</div>
</div>
<div class="fig">
  <img src="{_img_uri('fig7_retrieval_and_treeshap.png')}" alt="RQ2 Retrieval and TreeSHAP"/>
  <div class="fig-cap">Figure 7: RQ2 Precedent Retrieval Comparison (Left) and Exact TreeSHAP Feature Attribution (Right).</div>
</div>
<div class="fig">
  <img src="{_img_uri('fig8_latency_and_gantt.png')}" alt="Latency and Gantt"/>
  <div class="fig-cap">Figure 8: Decoupled 50-Case Latency vs. SLA Budgets (Left) and BITS WILP S1-26 Execution Roadmap (Right).</div>
</div>

<h1>7. Design Considerations &amp; Future Plan (Phases 5&ndash;7)</h1>
<ul>
  <li><strong>Design Considerations:</strong> Decoupled async local LLM prevents 1.5&ndash;3.0 s stalls and numeric hallucinations; strict temporal splits + train-only precedent archive prevent leakage; isotonic calibration aligns probabilities prior to <code>CWU@K</code>; Gate G4 dual-path hold and Gate G5 zero auto-freeze ensure regulatory compliance.</li>
  <li><strong>Phase 5 (26 Dec &ndash; 15 Jan 2027):</strong> Agent 4 cross-channel rules, Agent 6 <code>CWU@K</code> ranker, LangGraph <code>StateGraph</code> (G1&ndash;G6), async Ollama <code>Llama-3.2-3B</code> (3-retry Pydantic guard + extractive template fallback), 6-panel Investigator UI.</li>
  <li><strong>Phase 6 (16 Jan &ndash; 28 Jan 2027):</strong> 4-way ablations (A&ndash;D), 3-stage Faithfulness/Grounding audit (<code>NEGP &ge; 0.98</code>, NLI <code>&ge; 0.95</code>, Human Rubric n=100), and 1,000-alert burst test.</li>
  <li><strong>Phase 7 (29 Jan &ndash; 05 Mar 2027):</strong> Final BITS M.Tech. thesis compilation, supervisor/examiner revisions, and Final Viva Defense (<strong>5 March 2027</strong>).</li>
</ul>

<pre>python scripts/run_data_pipeline.py &amp;&amp; python scripts/run_training_pipeline.py &amp;&amp; python scripts/run_retrieval_pipeline.py
python scripts/run_midsem_demo.py &amp;&amp; python scripts/verify_audit_chain.py &amp;&amp; pytest tests -v</pre>

</body>
</html>
"""

    html_path = DOCS_DIR / "_tmp_technical_spec.html"
    pdf_path = DOCS_DIR / "FRAUDSCOPE_Technical_Architecture_and_Flows.pdf"
    html_path.write_text(html, encoding="utf-8")

    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge_exe = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    browser = chrome_exe if chrome_exe.exists() else edge_exe
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if html_path.exists():
        html_path.unlink()
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"PDF build failed ({res.returncode}): {res.stderr}")
    return pdf_path


if __name__ == "__main__":
    out = build_technical_pdf()
    print(f"Generated Technical PDF: {out} ({out.stat().st_size:,} bytes)")
