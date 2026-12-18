"""Generate high-resolution (300 DPI) empirical charts from verified FRAUDSCOPE artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.config import DOCS_DIR, METRICS_DIR, PROCESSED_DATA_DIR, SHAP_DIR  # noqa: E402

FIG_DIR = DOCS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "figure.dpi": 300,
    }
)

NAVY = "#1B365D"
TEAL = "#0D6E6E"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#64748B"


def chart_paysim_temporal_split() -> None:
    """Plot PaySim 6.36M transactions and fraud rate across temporal train/val/test splits."""
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "paysim" / "paysim_train.parquet", columns=["step", "isFraud"])
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "paysim" / "paysim_val.parquet", columns=["step", "isFraud"])
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "paysim" / "paysim_test.parquet", columns=["step", "isFraud"])

    def agg(df: pd.DataFrame, split: str) -> pd.DataFrame:
        g = df.groupby("step", as_index=False).agg(txns=("isFraud", "size"), frauds=("isFraud", "sum"))
        g["split"] = split
        return g

    full = pd.concat([agg(train_df, "Train"), agg(val_df, "Validation"), agg(test_df, "Test")], ignore_index=True)
    # Bin into 24-hour days (step // 24) for clean visual readability
    full["day"] = (full["step"] - 1) // 24 + 1
    daily = full.groupby(["day", "split"], as_index=False).agg(txns=("txns", "sum"), frauds=("frauds", "sum"))
    daily["fraud_pct"] = 100.0 * daily["frauds"] / np.maximum(daily["txns"], 1)

    fig, ax1 = plt.subplots(figsize=(8.6, 3.4))
    color_map = {"Train": "#93C5FD", "Validation": "#F59E0B", "Test": NAVY}
    for sp in ("Train", "Validation", "Test"):
        sub = daily[daily["split"] == sp]
        ax1.bar(sub["day"], sub["txns"], color=color_map[sp], label=f"{sp} Volume", width=0.82, alpha=0.88)

    ax1.set_xlabel("Simulation Day (24-Hour Bins from PaySim step 1–743)")
    ax1.set_ylabel("Transactions per Day", color=NAVY)
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    daily_all = full.groupby("day", as_index=False).agg(txns=("txns", "sum"), frauds=("frauds", "sum"))
    daily_all["fraud_pct"] = 100.0 * daily_all["frauds"] / np.maximum(daily_all["txns"], 1)
    ax2.plot(daily_all["day"], daily_all["fraud_pct"], color=CRIMSON, linewidth=1.6, label="Daily Fraud Rate (%)")
    ax2.set_ylabel("Fraud Rate (%)", color=CRIMSON)
    ax2.tick_params(axis="y", labelcolor=CRIMSON)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=4, fontsize=8, frameon=True)
    ax1.set_title("PaySim (6.36M) Strict Chronological Partitioning: Train / Validation / Test", fontweight="bold", color=NAVY)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "chart_paysim_temporal_split.png", dpi=300)
    plt.close(fig)


def chart_synthetic_model_comparison() -> None:
    """Plot 15k Multi-Typology per-class F1 and Calibration ECE reduction."""
    sy_mod = json.loads((METRICS_DIR / "synthetic_model_comparison.json").read_text(encoding="utf-8"))
    models = [
        ("typology_lightgbm", "LightGBM\n(Cost-Sensitive)", TEAL),
        ("typology_random_forest", "Random Forest\n(Baseline)", NAVY),
        ("typology_logistic_regression", "Logistic Regression\n(Baseline)", SLATE),
    ]
    classes = ["LEGIT", "ATO", "APP", "MONEY_MULE", "CNP"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1.5, 1.0]})

    x = np.arange(len(classes))
    w = 0.25
    for idx, (key, label, col) in enumerate(models):
        f1s = [sy_mod[key]["multiclass_metrics"]["per_class_f1"][c] for c in classes]
        ax1.bar(x + (idx - 1) * w, f1s, width=w, label=label, color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes, fontsize=8.5)
    ax1.set_ylim(0.50, 1.03)
    ax1.set_ylabel("F1-Score")
    ax1.set_title("Per-Typology Test F1 (15k Corpus)", fontweight="bold", color=NAVY)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.5, loc="lower right")

    raw_ece = [sy_mod[k]["binary_raw_metrics"]["ece"] for k, _, _ in models]
    cal_ece = [sy_mod[k]["binary_calibrated_metrics"]["ece"] for k, _, _ in models]
    x2 = np.arange(len(models))
    w2 = 0.34
    ax2.bar(x2 - w2 / 2, raw_ece, width=w2, label="Raw Model ECE", color=CRIMSON, alpha=0.85)
    ax2.bar(x2 + w2 / 2, cal_ece, width=w2, label="Isotonic Calibrated ECE", color=TEAL)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl, _ in models], fontsize=8)
    ax2.set_ylabel("Expected Calibration Error (Lower = Better)")
    ax2.set_title("Isotonic Calibration Impact (ECE)", fontweight="bold", color=NAVY)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "chart_model_comparison.png", dpi=300)
    plt.close(fig)


def chart_retrieval_and_treeshap() -> None:
    """Plot RQ2 Retrieval (MiniLM vs BM25) and TreeSHAP top drivers for sample fraud case."""
    ret = json.loads((METRICS_DIR / "retrieval_benchmark.json").read_text(encoding="utf-8"))["benchmarks"]
    shap_exp = json.loads((SHAP_DIR / "sample_explanation.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    cfgs = [
        ("B1_BM25_Lexical", "B1: BM25\nLexical"),
        ("B2_MiniLM_Unfiltered", "B2: MiniLM\nUnfiltered"),
        ("B3_MiniLM_MetadataFiltered", "B3: Agent 3\n(MiniLM + Filter)"),
    ]
    p5 = [ret[k]["precision_at_5"] for k, _ in cfgs]
    mrr = [ret[k]["mrr"] for k, _ in cfgs]
    x = np.arange(len(cfgs))
    w = 0.34
    ax1.bar(x - w / 2, p5, width=w, label="Precision@5", color=NAVY)
    ax1.bar(x + w / 2, mrr, width=w, label="MRR", color=TEAL)
    ax1.axhline(0.80, color=CRIMSON, linestyle="--", linewidth=1.0, label="Target P@5 (0.80)")
    ax1.axhline(0.75, color=AMBER, linestyle=":", linewidth=1.2, label="Target MRR (0.75)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cfgs], fontsize=8)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Score")
    ax1.set_title("RQ2 Precedent Retrieval (200 Stratified Queries)", fontweight="bold", color=NAVY)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.2, loc="lower right")

    drivers = shap_exp["top_drivers"][:8][::-1]
    names = [f"{d['feature_name']} ({d['feature_value']:.2f})" for d in drivers]
    vals = [d["shap_value"] for d in drivers]
    cols = [CRIMSON if v > 0 else "#2563EB" for v in vals]
    ax2.barh(names, vals, color=cols, height=0.62)
    ax2.axvline(0.0, color="#334155", linewidth=0.8)
    ax2.set_xlabel("Exact TreeSHAP Log-Odds Contribution")
    ax2.set_title(f"TreeSHAP Top Drivers: {shap_exp['case_id']} ({shap_exp['target_class']})", fontweight="bold", color=NAVY)
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "chart_retrieval_treeshap.png", dpi=300)
    plt.close(fig)


def chart_latency_and_gantt() -> None:
    """Plot 50-case decoupled latency profile vs SLAs and Phase 1-7 Roadmap Gantt."""
    demo = json.loads((METRICS_DIR / "midsem_demo_summary.json").read_text(encoding="utf-8"))
    lat = demo["end_to_end_latency_profile_50_cases"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.5), gridspec_kw={"width_ratios": [1.0, 1.3]})

    stages = [
        ("agent1", "Agent 1\nProfiler", 10.0),
        ("agent2", "Agent 2\nLightGBM", 50.0),
        ("treeshap", "Agent 5\nTreeSHAP", 150.0),
        ("agent3", "Agent 3\nChromaDB", 180.0),
        ("total", "Combined\nMid-Sem", 260.0),
    ]
    x = np.arange(len(stages))
    p50 = [lat[k]["p50_ms"] for k, _, _ in stages]
    p95 = [lat[k]["p95_ms"] for k, _, _ in stages]
    slas = [s for _, _, s in stages]

    w = 0.30
    ax1.bar(x - w / 2, p50, width=w, label="Observed p50 (ms)", color=TEAL)
    ax1.bar(x + w / 2, p95, width=w, label="Observed p95 (ms)", color=NAVY)
    ax1.plot(x, slas, color=CRIMSON, marker="D", markersize=4.5, linestyle="--", linewidth=1.1, label="SLA Budget (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in stages], fontsize=7.5)
    ax1.set_ylabel("Milliseconds (ms)")
    ax1.set_title("Decoupled Latency vs. SLA Targets (50 Cases)", fontweight="bold", color=NAVY)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.2)

    phases = [
        ("Phase 1: Problem & Schemas", 0, 17, TEAL),
        ("Phase 2: PaySim 6.36M & 15k", 18, 19, TEAL),
        ("Phase 3: ML, SHAP & ChromaDB", 38, 19, TEAL),
        ("Phase 4: Mid-Sem Review", 58, 5, AMBER),
        ("Phase 5: LangGraph & Ollama UI", 63, 20, NAVY),
        ("Phase 6: Ablations A-D & Grounding", 84, 12, NAVY),
        ("Phase 7: Thesis & Final Viva", 97, 35, SLATE),
    ]
    y_pos = np.arange(len(phases))[::-1]
    for y, (label, start, dur, col) in zip(y_pos, phases):
        ax2.barh(y, dur, left=start, height=0.55, color=col, alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([p[0] for p in phases], fontsize=7.5)
    ax2.set_xticks([0, 31, 61, 92, 132])
    ax2.set_xticklabels(["24 Oct", "24 Nov", "24 Dec", "24 Jan", "05 Mar"], fontsize=7.5)
    ax2.axvline(56, color=CRIMSON, linestyle="--", linewidth=1.0, label="Mid-Sem Freeze (18 Dec)")
    ax2.set_title("BITS WILP Dissertation Timeline (Oct 2026 – Mar 2027)", fontweight="bold", color=NAVY)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "chart_latency_gantt.png", dpi=300)
    plt.close(fig)


def main() -> None:
    chart_paysim_temporal_split()
    chart_synthetic_model_comparison()
    chart_retrieval_and_treeshap()
    chart_latency_and_gantt()
    print("Generated all 4 empirical charts in:", FIG_DIR)


if __name__ == "__main__":
    main()
