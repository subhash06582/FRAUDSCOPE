"""Mid-Semester Demonstration Workbench (ML + TreeSHAP + ChromaDB Retrieval).

Note: Full 6-agent LangGraph runtime, 6 interactive HITL gates, Ollama Llama-3.2-3B
narrative drafting, and 6-panel production UI belong to Phase 5 (post-Mid-Semester).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from fraudscope.config import METRICS_DIR, SYNTHETIC_DATA_DIR
from fraudscope.data.synthetic_generator import row_to_alert_payload_dict
from fraudscope.models.predictor import TypologyClassifierAgent
from fraudscope.persistence.audit_ledger import AuditLedger
from fraudscope.profiling.behaviour_profiler import BehaviourProfiler
from fraudscope.retrieval.bm25_baseline import BM25PrecedentRetriever
from fraudscope.retrieval.dense_retriever import DensePrecedentRetriever, format_alert_query_text
from fraudscope.schemas.transaction import validate_alert_payload
from fraudscope.xai.treeshap_explainer import TreeShapExplainerAgent, create_waterfall_figure

st.set_page_config(page_title="FRAUDSCOPE Mid-Semester Demo", layout="wide")


@st.cache_resource
def _load_components():
    test_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "synthetic_test.parquet")
    archive_df = pd.read_parquet(SYNTHETIC_DATA_DIR / "precedent_archive.parquet")
    profiler = BehaviourProfiler()
    classifier = TypologyClassifierAgent(model_name="typology_lightgbm")
    shap_agent = TreeShapExplainerAgent(model_name="typology_lightgbm")
    dense_ret = DensePrecedentRetriever()
    bm25_ret = BM25PrecedentRetriever(archive_df)
    return test_df, profiler, classifier, shap_agent, dense_ret, bm25_ret


def main() -> None:
    st.title("FRAUDSCOPE — Mid-Semester Milestone Workbench (Phases 1–4)")
    st.caption(
        "BITS Pilani M.Tech. AIML (S1-26_AIMLCZG628T) | Subhash Kumar Mishra (2024AD05177) | "
        "Scope: PaySim 6.36M, 15k Multi-Typology Corpus, Cost-Sensitive LightGBM, TreeSHAP, ChromaDB"
    )

    test_df, profiler, classifier, shap_agent, dense_ret, bm25_ret = _load_components()

    tab_bench, tab_inspect, tab_audit = st.tabs(
        ["1. Benchmark Metrics (Phases 2-3)", "2. Live Alert Inspector (ML + TreeSHAP + Retrieval)", "3. SHA-256 Audit Ledger"]
    )

    with tab_bench:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("PaySim (6.36M) Temporal Test Comparison")
            ps_path = METRICS_DIR / "paysim_model_comparison.json"
            if ps_path.exists():
                ps_data = json.loads(ps_path.read_text(encoding="utf-8"))
                rows = [
                    {"Model": k, **v["calibrated_test_metrics"]} for k, v in ps_data.items()
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
        with col2:
            st.subheader("15k Multi-Typology Test Comparison")
            sy_path = METRICS_DIR / "synthetic_model_comparison.json"
            if sy_path.exists():
                sy_data = json.loads(sy_path.read_text(encoding="utf-8"))
                rows = [
                    {
                        "Model": k,
                        "Macro-F1": v["multiclass_metrics"]["macro_f1"],
                        "Binary PR-AUC": v["binary_calibrated_metrics"]["pr_auc"],
                        "Recall@5%": v["binary_calibrated_metrics"]["recall_at_5pct"],
                        "ECE": v["binary_calibrated_metrics"]["ece"],
                        "p50 (ms)": v["multiclass_metrics"]["latency_p50_ms"],
                    }
                    for k, v in sy_data.items()
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.subheader("RQ2 Retrieval Benchmark: ChromaDB (all-MiniLM-L6-v2) vs BM25")
        ret_path = METRICS_DIR / "retrieval_benchmark.json"
        if ret_path.exists():
            ret_data = json.loads(ret_path.read_text(encoding="utf-8"))["benchmarks"]
            ret_rows = [{"Configuration": k, **v} for k, v in ret_data.items()]
            st.dataframe(pd.DataFrame(ret_rows), use_container_width=True)

        c_xai, c_lat = st.columns(2)
        with c_xai:
            st.subheader("TreeSHAP Attribution Benchmark")
            shap_path = METRICS_DIR / "treeshap_benchmark.json"
            if shap_path.exists():
                shap_data = json.loads(shap_path.read_text(encoding="utf-8"))
                st.dataframe(pd.DataFrame([shap_data]), use_container_width=True)
        with c_lat:
            st.subheader("Decoupled Latency Profile (50 Cases)")
            demo_path = METRICS_DIR / "midsem_demo_summary.json"
            if demo_path.exists():
                lat_data = json.loads(demo_path.read_text(encoding="utf-8"))["end_to_end_latency_profile_50_cases"]
                lat_rows = [{"Stage": k, **v} for k, v in lat_data.items()]
                st.dataframe(pd.DataFrame(lat_rows), use_container_width=True)

    with tab_inspect:
        typ_options = ["ALL", "ATO", "APP", "MONEY_MULE", "CNP", "LEGIT"]
        qp_typ = str(st.query_params.get("typology", "ALL")).upper()
        default_idx = typ_options.index(qp_typ) if qp_typ in typ_options else 0
        typ_choice = st.selectbox(
            "Filter Test Alerts by Ground-Truth Typology",
            typ_options,
            index=default_idx,
        )
        subset = test_df if typ_choice == "ALL" else test_df[test_df["ground_truth_typology"] == typ_choice]
        case_id = st.selectbox("Select Test Case ID", subset["case_id"].head(50).tolist())
        row = subset[subset["case_id"] == case_id].iloc[0]

        g1 = validate_alert_payload(row_to_alert_payload_dict(row))
        assert g1.payload is not None
        dev_vec = profiler.profile(g1.payload)
        pred = classifier.predict(dev_vec)
        exp = shap_agent.explain_vector(g1.payload.case_id, dev_vec.to_numpy())
        q_text = format_alert_query_text(row.to_dict(), predicted_typology=pred.predicted_typology.value)
        dense_res = dense_ret.retrieve(case_id, q_text, top_k=5, typology_filter=pred.predicted_typology.value)
        bm25_res = bm25_ret.retrieve(case_id, q_text, top_k=5)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Amount (USD)", f"${g1.payload.amount_usd:,.2f}")
        m2.metric("Calibrated P(Fraud)", f"{pred.calibrated_p_fraud:.3f}")
        m3.metric("Predicted Typology", pred.predicted_typology.value)
        m4.metric("Top Confidence", f"{pred.top_class_confidence:.3f}", delta="Gate G2!" if pred.gate_g2_triggered else "G2 Pass")
        m5.metric("Max Precedent Sim", f"{dense_res.max_sim_score:.3f}", delta="Gate G3!" if dense_res.gate_g3_triggered else "G3 Pass")

        c_left, c_right = st.columns([1.2, 1.0])
        with c_left:
            st.plotly_chart(create_waterfall_figure(exp), use_container_width=True)
            st.caption(
                f"TreeSHAP Additivity Error: {exp.additivity_error:.2e} | "
                f"Latency: {exp.latency_ms:.2f} ms"
            )
        with c_right:
            prob_df = pd.DataFrame(
                {"Typology": list(pred.typology_probs.keys()), "Probability": list(pred.typology_probs.values())}
            )
            st.plotly_chart(
                px.bar(prob_df, x="Typology", y="Probability", title="Agent 2 Softmax Typology Distribution"),
                use_container_width=True,
            )

        st.markdown("#### Agent 3 Top-5 Precedents: ChromaDB (MiniLM-L6-v2) vs BM25")
        p1, p2 = st.columns(2)
        with p1:
            st.write(f"**ChromaDB Dense ({dense_res.latency_ms:.2f} ms)**")
            st.dataframe(
                pd.DataFrame([m.model_dump() for m in dense_res.precedents])[
                    ["rank", "case_id", "typology", "similarity_score", "resolution", "narrative_summary"]
                ],
                use_container_width=True,
            )
        with p2:
            st.write(f"**BM25 Lexical Baseline ({bm25_res.latency_ms:.2f} ms)**")
            st.dataframe(
                pd.DataFrame([m.model_dump() for m in bm25_res.precedents])[
                    ["rank", "case_id", "typology", "similarity_score", "resolution", "narrative_summary"]
                ],
                use_container_width=True,
            )

    with tab_audit:
        ledger = AuditLedger()
        valid, count, errors = ledger.verify_chain()
        if valid:
            st.success(f"SHA-256 Chain Verified: {valid} ({count} events)")
        else:
            st.error(f"Tamper Detected: {errors}")
        events = []
        for evt in ledger.read_events():
            row_dict = evt.model_dump()
            row_dict["payload_summary"] = json.dumps(row_dict["payload_summary"])
            events.append(row_dict)
        if events:
            st.dataframe(pd.DataFrame(events), use_container_width=True)


if __name__ == "__main__":
    main()
