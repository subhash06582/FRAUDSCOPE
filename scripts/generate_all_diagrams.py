"""Generate unified, publication-grade (300 DPI) architecture, sequence, flow, and empirical diagrams.

Unified visual palette: Deep Navy (#0F294A), Academic Teal (#0D7377), Warm Gold (#C59B27),
Crimson (#B91C1C), Slate (#475569), and soft elevated card backgrounds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.config import DOCS_DIR, METRICS_DIR, PROCESSED_DATA_DIR, SHAP_DIR  # noqa: E402

FIG_DIR = DOCS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#0F294A"
NAVY_MID = "#1E3A5F"
TEAL = "#0D7377"
TEAL_LIGHT = "#E6F4F4"
BLUE_LIGHT = "#EEF4FA"
GOLD = "#B7831B"
GOLD_LIGHT = "#FDF8EC"
CRIMSON = "#B91C1C"
CRIMSON_LIGHT = "#FEF2F2"
GREEN = "#15803D"
GREEN_LIGHT = "#ECFDF5"
SLATE = "#475569"
BORDER = "#CBD5E1"
BG_SOFT = "#F8FAFC"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.edgecolor": BORDER,
        "axes.linewidth": 0.8,
        "figure.dpi": 300,
    }
)


def _card(ax, x, y, w, h, title, subtitle="", edge=NAVY, fill="#FFFFFF", title_color=NAVY, fs=7.8, header_bar=False):
    # Subtle drop shadow
    shadow = mpatches.FancyBboxPatch(
        (x + 0.003, y - 0.004),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=0,
        facecolor="#CBD5E1",
        alpha=0.45,
        zorder=1,
    )
    ax.add_patch(shadow)
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=1.25,
        edgecolor=edge,
        facecolor=fill,
        zorder=2,
    )
    ax.add_patch(box)
    if header_bar:
        bar_h = min(h * 0.34, 0.048)
        bar = mpatches.FancyBboxPatch(
            (x, y + h - bar_h),
            w,
            bar_h,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            linewidth=0,
            facecolor=edge,
            zorder=3,
        )
        ax.add_patch(bar)
        ax.text(
            x + w / 2,
            y + h - bar_h / 2,
            title,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold",
            color="#FFFFFF",
            zorder=4,
        )
        if subtitle:
            ax.text(
                x + w / 2,
                y + (h - bar_h) / 2,
                subtitle,
                ha="center",
                va="center",
                fontsize=fs - 0.9,
                color="#1E293B",
                linespacing=1.28,
                zorder=4,
            )
    else:
        if subtitle:
            ax.text(
                x + w / 2,
                y + h * 0.68,
                title,
                ha="center",
                va="center",
                fontsize=fs,
                fontweight="bold",
                color=title_color,
                zorder=4,
            )
            ax.text(
                x + w / 2,
                y + h * 0.30,
                subtitle,
                ha="center",
                va="center",
                fontsize=fs - 0.9,
                color="#334155",
                linespacing=1.25,
                zorder=4,
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=fs,
                fontweight="bold",
                color=title_color,
                zorder=4,
            )


def _band(ax, x, y, w, h, label, fill=BG_SOFT, edge=BORDER, label_color=NAVY):
    rect = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=1.0,
        edgecolor=edge,
        facecolor=fill,
        zorder=0,
    )
    ax.add_patch(rect)
    ax.text(
        x + 0.012,
        y + h - 0.016,
        label,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color=label_color,
        zorder=2,
    )


def _arrow(ax, x1, y1, x2, y2, color=NAVY, ls="-", lw=1.35, style="-|>", rad=0.0):
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": style, "color": color, "lw": lw, "ls": ls, "connectionstyle": conn},
        zorder=5,
    )


def fig1_system_architecture() -> Path:
    """Redesigned Four-Tier Decoupled On-Premises System Architecture."""
    fig, ax = plt.subplots(figsize=(11.0, 6.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.975, "FRAUDSCOPE — Four-Tier Decoupled On-Premises System Architecture", ha="center", va="center", fontsize=12.5, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.946, "100% Air-Gapped Local Deployment  |  Zero HSBC Proprietary Data  |  5 Deterministic/ML Engines + 1 Bounded Async Local LLM", ha="center", va="center", fontsize=8.3, color=SLATE)

    # Tier 1
    _band(ax, 0.02, 0.75, 0.96, 0.17, "TIER 1 — PRESENTATION & DETERMINISTIC INTAKE BOUNDARY", fill=BLUE_LIGHT, edge="#93C5FD", label_color=NAVY)
    _card(ax, 0.04, 0.77, 0.27, 0.11, "Streamlit Investigator Workbench", "Benchmarks | Live Inspector | Audit Tab\n(6-Panel Production Console in Phase 5)", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.6)
    _card(ax, 0.35, 0.77, 0.28, 0.11, "Multi-Source Alert Streams", "PaySim 6.36M Benchmark Corpus\n15,000 Multi-Typology Synthetic Cases", edge=NAVY_MID, fill="#FFFFFF", header_bar=True, fs=7.6)
    _card(ax, 0.67, 0.77, 0.29, 0.11, "Schema Gatekeeper (Gate G1)", "Pre-Graph Pydantic v2 (extra='forbid')\nBoundary Validator (Not an Agent Node)", edge=GOLD, fill=GOLD_LIGHT, title_color=GOLD, header_bar=True, fs=7.6)
    _arrow(ax, 0.63, 0.825, 0.67, 0.825, color=NAVY)

    # Tier 2
    _band(ax, 0.02, 0.48, 0.96, 0.24, "TIER 2 — SIX-AGENT ORCHESTRATION LAYER (LangGraph StateGraph DAG in Phase 5)", fill="#FFFFFF", edge="#94A3B8", label_color=TEAL)
    agents = [
        ("Agent 1", "Behaviour Profiler\n24-d Vector\n(~0.03 ms)", TEAL, TEAL_LIGHT),
        ("Agent 2", "Typology Analyst\nLightGBM + G2\n(~1.5 ms)", TEAL, TEAL_LIGHT),
        ("Agent 3", "Case Retriever\nChromaDB + G3\n(~25 ms)", TEAL, TEAL_LIGHT),
        ("Agent 4", "Evidence Correlator\nCross-Channel + G4\n(Phase 5)", NAVY_MID, BLUE_LIGHT),
        ("Agent 5", "Risk & Explanation\nSync TreeSHAP + Async\nOllama LLM", TEAL, GREEN_LIGHT),
        ("Agent 6", "Alert Prioritiser\nCWU@K Ranker\nG5/G6 (Phase 5)", NAVY_MID, BLUE_LIGHT),
    ]
    x_start = 0.035
    w_box = 0.145
    gap = 0.013
    for i, (t, sub, ed, fl) in enumerate(agents):
        bx = x_start + i * (w_box + gap)
        _card(ax, bx, 0.51, w_box, 0.165, t, sub, edge=ed, fill=fl, header_bar=True, fs=7.4)
        if i < len(agents) - 1:
            _arrow(ax, bx + w_box, 0.59, bx + w_box + gap, 0.59, color=TEAL, lw=1.2)

    # Connect Gate G1 down to Agent 1
    _arrow(ax, 0.815, 0.77, 0.815, 0.732, color=GOLD, lw=1.4)
    ax.plot([0.107, 0.815], [0.732, 0.732], color=GOLD, lw=1.4, zorder=4)
    _arrow(ax, 0.107, 0.732, 0.107, 0.675, color=GOLD, lw=1.4)

    # Tier 3
    _band(ax, 0.02, 0.24, 0.96, 0.21, "TIER 3 — AI SERVICES, EXPLAINABILITY & SIX-GATE HITL GOVERNANCE", fill=TEAL_LIGHT, edge="#5EEAD4", label_color=TEAL)
    _card(ax, 0.04, 0.265, 0.21, 0.14, "Cost-Sensitive ML Engine", "LightGBM 4.7 (50:1 / 12:1)\nValidation Isotonic Calibrator\nRF & LR Baselines", edge=TEAL, fill="#FFFFFF", header_bar=True, fs=7.4)
    _card(ax, 0.275, 0.265, 0.21, 0.14, "Exact TreeSHAP XAI", "shap.TreeExplainer (0.46)\n7.19 ms p50 | err 1.38e-14\nPlotly Waterfall Charts", edge=TEAL, fill="#FFFFFF", header_bar=True, fs=7.4)
    _card(ax, 0.51, 0.265, 0.21, 0.14, "Bounded Local LLM", "Ollama Llama-3.2-3B (4-bit)\nAsync Non-Decisional (Phase 5)\n3-Retry + Template Fallback", edge=GOLD, fill=GOLD_LIGHT, header_bar=True, fs=7.4)
    _card(ax, 0.745, 0.265, 0.215, 0.14, "Six-Gate HITL Safety", "G1 Intake | G2 <0.60 | G3 <0.50\nG4 Hold | G5 >$10k L2 Sign-Off\nG6 SAR Digital Closure", edge=CRIMSON, fill=CRIMSON_LIGHT, header_bar=True, fs=7.4)

    # Tier 4
    _band(ax, 0.02, 0.02, 0.96, 0.19, "TIER 4 — ON-PREMISES PERSISTENCE & CRYPTOGRAPHIC AUDIT LAYER", fill=GOLD_LIGHT, edge="#FCD34D", label_color=GOLD)
    _card(ax, 0.04, 0.04, 0.21, 0.125, "DuckDB Case Store", "fraudscope_cases.duckdb\n15,000 Cases + 3,600 Archive", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.4)
    _card(ax, 0.275, 0.04, 0.21, 0.125, "ChromaDB Vector DB", "all-MiniLM-L6-v2 (384-d)\n3,600 HNSW Cosine Vectors", edge=TEAL, fill="#FFFFFF", header_bar=True, fs=7.4)
    _card(ax, 0.51, 0.04, 0.21, 0.125, "Model & Metrics Registry", "6 Calibrated .joblib Bundles\nJSON Benchmarks & SHAP HTML", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.4)
    _card(ax, 0.745, 0.04, 0.215, 0.125, "SHA-256 Audit Ledger", "Append-Only Hash-Chained JSONL\n14 Events | Chain Valid: True", edge=GOLD, fill="#FFFFFF", header_bar=True, fs=7.4)

    # Clean orthogonal bus between Tier 2 and Tier 3 (zero text crossing)
    bus_23 = 0.465
    ax.plot([0.145, 0.895], [bus_23, bus_23], color=SLATE, lw=1.1, ls="--", zorder=4)
    ax.plot([0.265, 0.265], [0.51, bus_23], color=SLATE, lw=1.1, ls="--", zorder=4)
    ax.plot([0.74, 0.74], [0.51, bus_23], color=SLATE, lw=1.1, ls="--", zorder=4)
    ax.plot([0.895, 0.895], [0.51, bus_23], color=CRIMSON, lw=1.1, ls="--", zorder=4)
    for tx, col in ((0.145, SLATE), (0.38, SLATE), (0.615, GOLD), (0.85, CRIMSON)):
        _arrow(ax, tx, bus_23, tx, 0.45, color=col, ls="--", lw=1.1)

    out = FIG_DIR / "fig1_system_architecture.png"
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig2_sequence_diagram() -> Path:
    """NEW: Publication-grade UML Sequence Diagram (Sync Analytical Core + Async LLM + HITL Gates)."""
    fig, ax = plt.subplots(figsize=(11.2, 7.0), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.975, "FRAUDSCOPE — End-to-End Runtime UML Sequence Diagram", ha="center", va="center", fontsize=12.5, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.948, "Synchronous Sub-Second Analytical Path (~43 ms p50)  +  Gate G4/G5 HITL Controls  +  Non-Blocking Async Local LLM", ha="center", va="center", fontsize=8.3, color=SLATE)

    actors = [
        ("Alert / UI", 0.06, NAVY),
        ("Gate G1\n(Pydantic)", 0.17, GOLD),
        ("Agent 1\nProfiler", 0.28, TEAL),
        ("Agent 2\nLightGBM+G2", 0.39, TEAL),
        ("Agent 3\nChroma+G3", 0.50, TEAL),
        ("Agent 4\nCorrelator+G4", 0.61, NAVY_MID),
        ("Agent 5\nSHAP+Ollama", 0.73, TEAL),
        ("Agent 6\nCWU@K+G5/6", 0.84, NAVY_MID),
        ("SHA-256\nLedger", 0.94, GOLD),
    ]

    top_y = 0.865
    bot_y = 0.055
    for name, cx, col in actors:
        _card(ax, cx - 0.048, top_y, 0.096, 0.055, name, edge=col, fill="#FFFFFF", title_color=col, fs=7.0)
        ax.plot([cx, cx], [top_y, bot_y], color="#94A3B8", lw=1.0, ls="--", zorder=1)
        # Bottom terminator box
        ax.plot([cx - 0.02, cx + 0.02], [bot_y, bot_y], color=col, lw=2.0, zorder=2)

    def _act(cx, y_top, y_bot, col=TEAL):
        rect = mpatches.Rectangle((cx - 0.006, y_bot), 0.012, y_top - y_bot, facecolor=col, edgecolor=NAVY, lw=0.6, alpha=0.85, zorder=3)
        ax.add_patch(rect)

    def _msg(x1, x2, y, label, col=NAVY, ls="-", above=True):
        _arrow(ax, x1, y, x2, y, color=col, ls=ls, lw=1.25)
        tx = (x1 + x2) / 2
        ty = y + 0.012 if above else y - 0.016
        ax.text(tx, ty, label, ha="center", va="center", fontsize=7.0, fontweight="bold" if ls == "-" else "normal", color=col,
                bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.6, "alpha": 0.9}, zorder=6)

    # Activation bars
    _act(0.06, 0.84, 0.08, NAVY)
    _act(0.17, 0.83, 0.77, GOLD)
    _act(0.28, 0.76, 0.70, TEAL)
    _act(0.39, 0.69, 0.62, TEAL)
    _act(0.50, 0.61, 0.54, TEAL)
    _act(0.61, 0.53, 0.42, NAVY_MID)
    _act(0.73, 0.41, 0.24, TEAL)
    _act(0.84, 0.30, 0.11, NAVY_MID)
    _act(0.94, 0.80, 0.08, GOLD)

    # Messages 1-5 (Sync Core)
    _msg(0.066, 0.164, 0.825, "1. Submit Raw Alert Payload", NAVY)
    _msg(0.176, 0.934, 0.795, "1a. [Invalid] REJECT_TO_REPAIR_QUEUE + Audit Log", CRIMSON, ls="--")
    _msg(0.176, 0.274, 0.755, "2. Validated Payload (G1 Pass)", TEAL)
    _msg(0.286, 0.384, 0.705, "3. 24-d Vector (~0.03 ms)", TEAL)
    _msg(0.396, 0.494, 0.635, "4. Cal. P(Fraud) + Typology (~1.5 ms; G2 <0.60)", TEAL)
    _msg(0.506, 0.604, 0.555, "5. Top-5 Precedents (~25 ms; G3 <0.50)", TEAL)

    # Alt Frame for Gate G4 Conflict Hold
    alt_g4 = mpatches.FancyBboxPatch((0.54, 0.355), 0.34, 0.145, boxstyle="round,pad=0.004,rounding_size=0.008", lw=1.1, edgecolor=CRIMSON, facecolor=CRIMSON_LIGHT, alpha=0.55, zorder=1)
    ax.add_patch(alt_g4)
    ax.text(0.55, 0.488, "alt [Gate G4: Cross-Channel Conflict Detected]", fontsize=6.9, fontweight="bold", color=CRIMSON,
            bbox={"facecolor": "#FFFFFF", "edgecolor": CRIMSON, "lw": 0.6, "pad": 1.2}, zorder=7)
    _msg(0.616, 0.724, 0.442, "6a. G4_CONFLICT_HOLD (Read-Only XAI)", CRIMSON)
    _msg(0.616, 0.834, 0.385, "6b. Pin -> Fraud Ops Lead Queue (No Auto-Triage)", CRIMSON, ls="--")

    # Standard Flow to Agent 5 & 6
    _msg(0.616, 0.724, 0.322, "7. Sync TreeSHAP Attribution (~9 ms)", TEAL)
    _msg(0.736, 0.834, 0.275, "8. Composite CWU@K Priority Rank (Phase 5)", NAVY)

    # Async LLM Call Box (clean elevated card above lifelines)
    async_box = mpatches.FancyBboxPatch((0.68, 0.200), 0.21, 0.056, boxstyle="round,pad=0.004,rounding_size=0.008", lw=1.1, ls="--", edgecolor=GOLD, facecolor=GOLD_LIGHT, alpha=0.98, zorder=6)
    ax.add_patch(async_box)
    ax.text(0.785, 0.228, "async (Non-Blocking 1.5–3.0s)\nOllama Llama-3.2-3B Note Draft\n(3-Retry + Template Fallback)", ha="center", va="center", fontsize=6.4, fontweight="bold", color=GOLD, zorder=7)

    # Alt Frame for Gate G5 & G6
    alt_g5 = mpatches.FancyBboxPatch((0.04, 0.072), 0.92, 0.115, boxstyle="round,pad=0.004,rounding_size=0.008", lw=1.1, edgecolor=NAVY, facecolor=BLUE_LIGHT, alpha=0.55, zorder=1)
    ax.add_patch(alt_g5)
    ax.text(0.08, 0.176, "HITL Governance Hard-Stops [Gate G5: Exposure > $10,000 -> L2 Manager Sign-Off (Zero Auto-Freeze) | Gate G6: Investigator SAR Closure]", fontsize=6.8, fontweight="bold", color=NAVY,
            bbox={"facecolor": "#FFFFFF", "edgecolor": NAVY, "lw": 0.6, "pad": 1.2}, zorder=7)
    _msg(0.834, 0.066, 0.136, "9. Display Prioritized Queue, TreeSHAP Waterfall & Precedents -> Request Human Sign-Off", NAVY)
    _msg(0.846, 0.934, 0.095, "10. Seal SHA-256 Event", GOLD)

    out = FIG_DIR / "fig2_sequence_diagram.png"
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig3_pipeline_and_gates() -> Path:
    """Redesigned Six-Agent Conditional Workflow & Six-Gate HITL Matrix."""
    fig, ax = plt.subplots(figsize=(11.0, 5.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "FRAUDSCOPE — Six-Agent Investigation Flow & Six-Gate HITL Governance Matrix", ha="center", va="center", fontsize=12, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.932, "Deterministic Analytical Scoring (< 65 ms p95) Decoupled from Async Narrative Synthesis & Mandatory Human Checkpoints", ha="center", va="center", fontsize=8.2, color=SLATE)

    # Top row: Pipeline flow
    _band(ax, 0.02, 0.56, 0.96, 0.34, "INVESTIGATION PIPELINE & CONDITIONAL ROUTING", fill=BG_SOFT, edge=BORDER, label_color=NAVY)
    nodes = [
        ("Intake\nGate G1", "Pydantic v2\nStrict Check", GOLD, GOLD_LIGHT),
        ("Agent 1\nProfiler", "24-d Vector\n~0.03 ms", TEAL, TEAL_LIGHT),
        ("Agent 2\nLightGBM", "5-Class + Cal\nGate G2 <0.60", TEAL, TEAL_LIGHT),
        ("Agent 3\nChromaDB", "MiniLM Top-5\nGate G3 <0.50", TEAL, TEAL_LIGHT),
        ("Agent 4\nCorrelator", "Cross-Channel\nGate G4 Hold", NAVY_MID, BLUE_LIGHT),
        ("Agent 5\nXAI + LLM", "Sync TreeSHAP\nAsync Ollama", TEAL, GREEN_LIGHT),
        ("Agent 6\nCWU@K", "Priority Queue\nGates G5 & G6", NAVY_MID, BLUE_LIGHT),
    ]
    w_n = 0.12
    gap_n = 0.018
    for i, (t, s, ed, fl) in enumerate(nodes):
        nx = 0.032 + i * (w_n + gap_n)
        _card(ax, nx, 0.62, w_n, 0.21, t, s, edge=ed, fill=fl, header_bar=True, fs=7.1)
        if i < len(nodes) - 1:
            _arrow(ax, nx + w_n, 0.725, nx + w_n + gap_n, 0.725, color=NAVY, lw=1.2)

    # Bottom row: 6 HITL Gates Grid (2 rows x 3 cols)
    _band(ax, 0.02, 0.03, 0.96, 0.50, "SIX CALIBRATED HUMAN-IN-THE-LOOP (HITL) SAFETY GATES", fill="#FFFFFF", edge="#94A3B8", label_color=CRIMSON)
    gates = [
        ("GATE G1 — Data Integrity (Implemented)", "Trigger: Pydantic v2 schema/null failure\nAction: REJECT_TO_REPAIR_QUEUE; halt ML", GOLD, GOLD_LIGHT),
        ("GATE G2 — Uncertainty (Implemented)", "Trigger: top_class_confidence < 0.60\nAction: Tag 'Unclassified' -> Senior Analyst", TEAL, TEAL_LIGHT),
        ("GATE G3 — Precedents (Implemented)", "Trigger: max_sim_score < 0.50\nAction: Attach 'Low-Precedent Support' flag", TEAL, TEAL_LIGHT),
        ("GATE G4 — Conflict Hold (Contract Ready)", "Trigger: Device <> IP <> KYC conflict\nAction: G4_CONFLICT_HOLD; Read-Only XAI + Lead Queue", CRIMSON, CRIMSON_LIGHT),
        ("GATE G5 — High Exposure (Phase 5)", "Trigger: Freeze recommended > $10,000\nAction: Hard-stop to L2 Manager (ZERO Auto-Freeze)", CRIMSON, CRIMSON_LIGHT),
        ("GATE G6 — Case Closure (Phase 5)", "Trigger: SAR filing or formal closure\nAction: Accredited Investigator Sign-Off + SHA-256", NAVY, BLUE_LIGHT),
    ]
    gw, gh = 0.295, 0.185
    for idx, (gt, gb, ed, fl) in enumerate(gates):
        r, c = divmod(idx, 3)
        gx = 0.038 + c * (gw + 0.02)
        gy = 0.275 - r * (gh + 0.035)
        _card(ax, gx, gy, gw, gh, gt, gb, edge=ed, fill=fl, header_bar=True, fs=7.3)

    out = FIG_DIR / "fig3_pipeline_and_gates.png"
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig4_data_flow_lineage() -> Path:
    """Redesigned Dual-Track Data Flow & Persistence Lineage (Zero Crossed Text)."""
    fig, ax = plt.subplots(figsize=(11.0, 5.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "FRAUDSCOPE — Dual-Track Data Flow & Leakage-Free Persistence Lineage", ha="center", va="center", fontsize=12, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.935, "Strict Chronological Splits (max(train.step) < min(val.step) < min(test.step))  |  Train-Only Precedent Indexing", ha="center", va="center", fontsize=8.2, color=SLATE)

    # Track A
    _band(ax, 0.02, 0.67, 0.96, 0.23, "TRACK A — PaySim Benchmark Pipeline (6,362,620 Rows | 8,213 Frauds | 0.1291%)", fill=BLUE_LIGHT, edge="#93C5FD", label_color=NAVY)
    _card(ax, 0.04, 0.695, 0.19, 0.155, "Raw PaySim CSV", "data/raw/paysim.csv\n493.5 MB | steps 1–743", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.3)
    _card(ax, 0.27, 0.695, 0.21, 0.155, "Causal Feature Eng.", "23 Leakage-Free Features\nShifted groupby cumcount/sum", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.3)
    _card(ax, 0.52, 0.695, 0.21, 0.155, "Temporal Split 70/15/15", "Train <=322 (4.43M)\nVal 323–377 | Test 378–743", edge=TEAL, fill=TEAL_LIGHT, header_bar=True, fs=7.3)
    _card(ax, 0.77, 0.695, 0.19, 0.155, "50:1 ML + Isotonic", "LightGBM, RF, LR\nPR-AUC 0.9995 | 0.80ms", edge=GREEN, fill=GREEN_LIGHT, header_bar=True, fs=7.3)
    _arrow(ax, 0.23, 0.77, 0.27, 0.77)
    _arrow(ax, 0.48, 0.77, 0.52, 0.77)
    _arrow(ax, 0.73, 0.77, 0.77, 0.77)

    # Track B
    _band(ax, 0.02, 0.37, 0.96, 0.25, "TRACK B — Multi-Typology Corpus (15,000 Cases: 12k LEGIT + 750x4 ATO/APP/MULE/CNP)", fill=TEAL_LIGHT, edge="#5EEAD4", label_color=TEAL)
    _card(ax, 0.04, 0.395, 0.19, 0.17, "Synthetic Generator", "1,229 Seeded Conflicts\n1,295 Missing KYC Docs\n12% Softened Boundaries", edge=TEAL, fill="#FFFFFF", header_bar=True, fs=7.3)
    _card(ax, 0.27, 0.395, 0.21, 0.17, "Gate G1 + 24-d Profiler", "Pydantic v2 Validation\n24 Behavioral Deviations\n~0.03 ms / alert", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.3)
    _card(ax, 0.52, 0.395, 0.21, 0.17, "Temporal Split + Archive", "Train 10,490 | Val 2,258\nTest 2,252 | 3,600 Train-\nOnly Closed Precedents", edge=NAVY, fill=BLUE_LIGHT, header_bar=True, fs=7.3)
    _card(ax, 0.77, 0.395, 0.19, 0.17, "12:1 ML + TreeSHAP", "Macro-F1 0.95049\nECE 0.0109 -> 0.0060\nSHAP 7.19 ms p50", edge=GREEN, fill=GREEN_LIGHT, header_bar=True, fs=7.3)
    _arrow(ax, 0.23, 0.48, 0.27, 0.48, color=TEAL)
    _arrow(ax, 0.48, 0.48, 0.52, 0.48, color=TEAL)
    _arrow(ax, 0.73, 0.48, 0.77, 0.48, color=TEAL)

    # Tier 4 Persistence Bus
    _band(ax, 0.02, 0.03, 0.96, 0.28, "TIER 4 — ON-PREMISES PERSISTENCE, VECTOR INDEX & AUDIT BUS", fill=GOLD_LIGHT, edge="#FCD34D", label_color=GOLD)
    _card(ax, 0.04, 0.055, 0.21, 0.195, "DuckDB Case Store", "fraudscope_cases.duckdb\nsynthetic_cases (15,000)\nprecedent_archive (3,600)", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.3)
    _card(ax, 0.275, 0.055, 0.21, 0.195, "ChromaDB Vector DB", "all-MiniLM-L6-v2 (384-d)\n3,600 HNSW Cosine Vectors\nP@5 0.940 | MRR 0.940", edge=TEAL, fill="#FFFFFF", header_bar=True, fs=7.3)
    _card(ax, 0.51, 0.055, 0.21, 0.195, "Model & Metrics Registry", "6 Calibrated .joblib Bundles\n5 JSON Benchmark Reports\nsample_waterfall.html", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.3)
    _card(ax, 0.745, 0.055, 0.215, 0.195, "SHA-256 Audit Ledger", "fraudscope_audit_ledger.jsonl\nAppend-Only Hash Chain\n14 Events | Chain Valid", edge=GOLD, fill="#FFFFFF", header_bar=True, fs=7.3)

    # Clean orthogonal bus between Track B and Tier 4 (no text crossing)
    bus_y = 0.34
    ax.plot([0.145, 0.855], [bus_y, bus_y], color=SLATE, lw=1.4, zorder=4)
    ax.plot([0.625, 0.625], [0.395, bus_y], color=SLATE, lw=1.4, zorder=4)
    ax.plot([0.865, 0.865], [0.395, bus_y], color=SLATE, lw=1.4, zorder=4)
    for tx in (0.145, 0.38, 0.615, 0.855):
        _arrow(ax, tx, bus_y, tx, 0.31, color=SLATE, lw=1.3)

    out = FIG_DIR / "fig4_data_flow_lineage.png"
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig5_code_flow_graph() -> Path:
    """Redesigned Code Flow & Runtime Call Graph."""
    fig, ax = plt.subplots(figsize=(11.0, 5.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "FRAUDSCOPE — Code Flow, CLI Entrypoints & Live Per-Alert Call Graph", ha="center", va="center", fontsize=12, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.935, "4,719+ LOC Modular Python 3.12 Package  |  Zero flake8 Issues  |  14/14 Automated pytest Verification", ha="center", va="center", fontsize=8.2, color=SLATE)

    # Row 1: Entrypoints
    _band(ax, 0.02, 0.72, 0.96, 0.19, "CLI & UI ENTRYPOINTS (scripts/ & fraudscope/demo/)", fill=BLUE_LIGHT, edge="#93C5FD", label_color=NAVY)
    _card(ax, 0.04, 0.74, 0.21, 0.125, "run_data_pipeline.py", "run_paysim_pipeline()\nrun_synthetic_pipeline()", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.2)
    _card(ax, 0.275, 0.74, 0.21, 0.125, "run_training_pipeline.py", "train_paysim_models()\ntrain_synthetic_typology()", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.2)
    _card(ax, 0.51, 0.74, 0.21, 0.125, "run_retrieval_pipeline.py", "evaluate_retrieval_benchmarks()\nChromaDB + BM25Okapi", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.2)
    _card(ax, 0.745, 0.74, 0.215, 0.125, "midsem_app.py / demo.py", "Streamlit UI (port 8501)\n50-Case Latency Profiler", edge=TEAL, fill=TEAL_LIGHT, header_bar=True, fs=7.2)

    # Row 2: Live Inference Chain
    _band(ax, 0.02, 0.37, 0.96, 0.30, "SYNCHRONOUS LIVE PER-ALERT CALL CHAIN (43.2 ms p50 / 60.6 ms p95)", fill="#FFFFFF", edge="#5EEAD4", label_color=TEAL)
    chain = [
        ("1. transaction.py", "validate_alert_payload()\nMultiTypologyAlertPayload\n[Gate G1: extra='forbid']", GOLD, GOLD_LIGHT),
        ("2. behaviour_profiler", "BehaviourProfiler.profile()\n24-d float32 Vector\n[Agent 1: ~0.03 ms]", TEAL, TEAL_LIGHT),
        ("3. predictor.py", "TypologyClassifierAgent\n.predict() + Isotonic\n[Agent 2 + G2 <0.60]", TEAL, TEAL_LIGHT),
        ("4. treeshap_explainer", "TreeShapExplainerAgent\n.explain_vector() + Plotly\n[Agent 5 Sync: ~9 ms]", GREEN, GREEN_LIGHT),
        ("5. dense_retriever", "DensePrecedentRetriever\n.retrieve(typology_filter)\n[Agent 3 + G3 <0.50]", TEAL, TEAL_LIGHT),
    ]
    cw = 0.172
    cgap = 0.016
    for i, (ct, cb, ed, fl) in enumerate(chain):
        cx = 0.038 + i * (cw + cgap)
        _card(ax, cx, 0.40, cw, 0.215, ct, cb, edge=ed, fill=fl, header_bar=True, fs=7.1)
        if i < len(chain) - 1:
            _arrow(ax, cx + cw, 0.505, cx + cw + cgap, 0.505, color=TEAL, lw=1.3)

    # Clean orthogonal drop from UI/demo to Chain
    ax.plot([0.85, 0.85], [0.74, 0.695], color=TEAL, lw=1.3, zorder=4)
    ax.plot([0.124, 0.85], [0.695, 0.695], color=TEAL, lw=1.3, zorder=4)
    _arrow(ax, 0.124, 0.695, 0.124, 0.615, color=TEAL, lw=1.3)

    # Row 3: Governance, Persistence & Tests
    _band(ax, 0.02, 0.03, 0.96, 0.29, "GOVERNANCE CONTRACTS, PERSISTENCE & AUTOMATED TEST SUITE", fill=BG_SOFT, edge=BORDER, label_color=NAVY)
    _card(ax, 0.04, 0.055, 0.21, 0.20, "schemas/evidence.py", "EvidenceBundle\nG4_CONFLICT_HOLD\nautonomous_routing=False\ndiagnostic_xai_only=True", edge=CRIMSON, fill=CRIMSON_LIGHT, header_bar=True, fs=7.1)
    _card(ax, 0.275, 0.055, 0.21, 0.20, "audit_ledger.py", "AuditLedger.append()\nAuditLedger.verify_chain()\nSHA-256 JSONL\n14 Events | Valid=True", edge=GOLD, fill=GOLD_LIGHT, header_bar=True, fs=7.1)
    _card(ax, 0.51, 0.055, 0.21, 0.20, "case_store & registry", "CaseStore (DuckDB)\nModelRegistry (.joblib)\nartifacts/models/*.joblib", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.745, 0.055, 0.215, 0.20, "tests/ (14/14 PASS)", "test_schemas | test_audit\ntest_data | test_models\ntest_retrieval | AppTest", edge=GREEN, fill=GREEN_LIGHT, header_bar=True, fs=7.1)

    out = FIG_DIR / "fig5_code_flow_graph.png"
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig6_paysim_and_models() -> Path:
    """Redesigned 3-Panel Empirical Data & ML Benchmark Suite with direct value labels."""
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "paysim" / "paysim_train.parquet", columns=["step", "isFraud"])
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "paysim" / "paysim_val.parquet", columns=["step", "isFraud"])
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "paysim" / "paysim_test.parquet", columns=["step", "isFraud"])
    sy_mod = json.loads((METRICS_DIR / "synthetic_model_comparison.json").read_text(encoding="utf-8"))

    def agg(df: pd.DataFrame, split: str) -> pd.DataFrame:
        g = df.groupby("step", as_index=False).agg(txns=("isFraud", "size"), frauds=("isFraud", "sum"))
        g["split"] = split
        return g

    full = pd.concat([agg(train_df, "Train"), agg(val_df, "Validation"), agg(test_df, "Test")], ignore_index=True)
    full["day"] = (full["step"] - 1) // 24 + 1
    daily = full.groupby(["day", "split"], as_index=False).agg(txns=("txns", "sum"), frauds=("frauds", "sum"))

    fig = plt.figure(figsize=(10.8, 5.8), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.35, 1.0], hspace=0.38, wspace=0.26)

    # Top full-width: PaySim chronological split
    ax_top = fig.add_subplot(gs[0, :])
    color_map = {"Train": "#93C5FD", "Validation": "#F59E0B", "Test": NAVY}
    for sp in ("Train", "Validation", "Test"):
        sub = daily[daily["split"] == sp]
        ax_top.bar(sub["day"], sub["txns"] / 1e3, color=color_map[sp], label=f"{sp} Volume", width=0.8, alpha=0.9)
    ax_top.set_xlabel("Simulation Day (24-Hour Bins, PaySim step 1–743)", fontsize=8.5)
    ax_top.set_ylabel("Transactions (Thousands)", color=NAVY, fontsize=8.5)
    ax_top.grid(axis="y", linestyle="--", alpha=0.35)
    ax_top.spines["top"].set_visible(False)

    ax_top2 = ax_top.twinx()
    daily_all = full.groupby("day", as_index=False).agg(txns=("txns", "sum"), frauds=("frauds", "sum"))
    daily_all["fraud_pct"] = 100.0 * daily_all["frauds"] / np.maximum(daily_all["txns"], 1)
    ax_top2.plot(daily_all["day"], daily_all["fraud_pct"], color=CRIMSON, lw=1.7, label="Daily Fraud Rate (%)")
    ax_top2.set_ylabel("Fraud Rate (%)", color=CRIMSON, fontsize=8.5)
    ax_top2.tick_params(axis="y", labelcolor=CRIMSON)
    ax_top2.spines["top"].set_visible(False)

    l1, lb1 = ax_top.get_legend_handles_labels()
    l2, lb2 = ax_top2.get_legend_handles_labels()
    ax_top.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=4, fontsize=7.8, frameon=True)
    ax_top.set_title("(a) PaySim 6.36M Strict Chronological Split (Train <=322 | Val 323–377 | Test 378–743)", fontweight="bold", color=NAVY, fontsize=9.5)

    # Bottom-left: Per-Typology F1
    ax_bl = fig.add_subplot(gs[1, 0])
    models = [
        ("typology_lightgbm", "LightGBM (Cal.)", TEAL),
        ("typology_random_forest", "Random Forest", NAVY),
        ("typology_logistic_regression", "Logistic Reg.", "#94A3B8"),
    ]
    classes = ["LEGIT", "ATO", "APP", "MONEY_MULE", "CNP"]
    x = np.arange(len(classes))
    w = 0.26
    for idx, (key, label, col) in enumerate(models):
        f1s = [sy_mod[key]["multiclass_metrics"]["per_class_f1"][c] for c in classes]
        bars = ax_bl.bar(x + (idx - 1) * w, f1s, width=w, label=label, color=col)
        if idx == 0:
            for b, v in zip(bars, f1s):
                ax_bl.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=TEAL)
    ax_bl.set_xticks(x)
    ax_bl.set_xticklabels(classes, fontsize=8.2)
    ax_bl.set_ylim(0.55, 1.07)
    ax_bl.set_ylabel("Test F1-Score", fontsize=8.5)
    ax_bl.set_title("(b) 15k Multi-Typology Per-Class F1", fontweight="bold", color=NAVY, fontsize=9.5)
    ax_bl.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bl.spines["top"].set_visible(False)
    ax_bl.spines["right"].set_visible(False)
    ax_bl.legend(fontsize=7.5, loc="lower right")

    # Bottom-right: Calibration ECE
    ax_br = fig.add_subplot(gs[1, 1])
    raw_ece = [sy_mod[k]["binary_raw_metrics"]["ece"] for k, _, _ in models]
    cal_ece = [sy_mod[k]["binary_calibrated_metrics"]["ece"] for k, _, _ in models]
    x2 = np.arange(len(models))
    w2 = 0.34
    b1 = ax_br.bar(x2 - w2 / 2, raw_ece, width=w2, label="Raw Model ECE", color=CRIMSON, alpha=0.85)
    b2 = ax_br.bar(x2 + w2 / 2, cal_ece, width=w2, label="Isotonic Calibrated ECE", color=TEAL)
    for bar, v in zip(b1, raw_ece):
        ax_br.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, color=CRIMSON)
    for bar, v in zip(b2, cal_ece):
        ax_br.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=TEAL)
    ax_br.set_xticks(x2)
    ax_br.set_xticklabels(["LightGBM", "Random\nForest", "Logistic\nReg."], fontsize=8.0)
    ax_br.set_ylim(0, 0.105)
    ax_br.set_ylabel("ECE (Lower = Better)", fontsize=8.5)
    ax_br.set_title("(c) Isotonic Calibration Impact (ECE)", fontweight="bold", color=NAVY, fontsize=9.5)
    ax_br.grid(axis="y", linestyle="--", alpha=0.35)
    ax_br.spines["top"].set_visible(False)
    ax_br.spines["right"].set_visible(False)
    ax_br.legend(fontsize=7.5)

    out = FIG_DIR / "fig6_paysim_and_models.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig7_retrieval_and_treeshap() -> Path:
    """Redesigned RQ2 Retrieval Comparison & Exact TreeSHAP Waterfall Bar Chart."""
    ret = json.loads((METRICS_DIR / "retrieval_benchmark.json").read_text(encoding="utf-8"))["benchmarks"]
    shap_exp = json.loads((SHAP_DIR / "sample_explanation.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.25]})

    cfgs = [
        ("B1_BM25_Lexical", "B1: BM25\nLexical"),
        ("B2_MiniLM_Unfiltered", "B2: MiniLM\nUnfiltered"),
        ("B3_MiniLM_MetadataFiltered", "B3: Agent 3\n(MiniLM + Filter)"),
    ]
    p5 = [ret[k]["precision_at_5"] for k, _ in cfgs]
    mrr = [ret[k]["mrr"] for k, _ in cfgs]
    x = np.arange(len(cfgs))
    w = 0.34
    bars1 = ax1.bar(x - w / 2, p5, width=w, label="Precision@5", color=NAVY)
    bars2 = ax1.bar(x + w / 2, mrr, width=w, label="MRR", color=TEAL)
    for b, v in zip(bars1, p5):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=NAVY)
    for b, v in zip(bars2, mrr):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=TEAL)
    ax1.axhline(0.80, color=CRIMSON, linestyle="--", lw=1.1, label="Target P@5 (0.80)")
    ax1.axhline(0.75, color=GOLD, linestyle=":", lw=1.3, label="Target MRR (0.75)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cfgs], fontsize=8.0)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Retrieval Score", fontsize=8.5)
    ax1.set_title("(a) RQ2 Precedent Retrieval (200 Stratified Queries)", fontweight="bold", color=NAVY, fontsize=9.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=7.2, loc="lower right")

    drivers = shap_exp["top_drivers"][:8][::-1]
    names = [f"{d['feature_name']} = {d['feature_value']:.2f}" for d in drivers]
    vals = [d["shap_value"] for d in drivers]
    cols = [CRIMSON if v > 0 else "#2563EB" for v in vals]
    bars_s = ax2.barh(names, vals, color=cols, height=0.60)
    for b, v in zip(bars_s, vals):
        offset = 0.08 if v >= 0 else -0.08
        ha = "left" if v >= 0 else "right"
        ax2.text(v + offset, b.get_y() + b.get_height() / 2, f"{v:+.2f}", ha=ha, va="center", fontsize=7.2, fontweight="bold", color=CRIMSON if v > 0 else "#1D4ED8")
    ax2.axvline(0.0, color="#334155", lw=0.9)
    ax2.set_xlim(min(vals) - 1.2, max(vals) + 1.2)
    ax2.set_xlabel("Exact TreeSHAP Log-Odds Contribution", fontsize=8.5)
    ax2.set_title(f"(b) TreeSHAP Local Drivers: {shap_exp['case_id']} ({shap_exp['target_class']})", fontweight="bold", color=NAVY, fontsize=9.5)
    ax2.tick_params(axis="y", labelsize=7.8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.6)
    out = FIG_DIR / "fig7_retrieval_and_treeshap.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig8_latency_and_gantt() -> Path:
    """Redesigned Decoupled Latency SLA + BITS Dissertation Gantt Timeline."""
    demo = json.loads((METRICS_DIR / "midsem_demo_summary.json").read_text(encoding="utf-8"))
    lat = demo["end_to_end_latency_profile_50_cases"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.25]})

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
    b95 = ax1.bar(x + w / 2, p95, width=w, label="Observed p95 (ms)", color=NAVY)
    for b, v in zip(b95, p95):
        ax1.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)
    ax1.plot(x, slas, color=CRIMSON, marker="D", markersize=4.8, linestyle="--", lw=1.2, label="SLA Budget (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in stages], fontsize=7.8)
    ax1.set_ylim(0, 290)
    ax1.set_ylabel("Latency (ms)", fontsize=8.5)
    ax1.set_title("(a) 50-Case Decoupled Latency vs. SLA Budgets", fontweight="bold", color=NAVY, fontsize=9.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=7.3, loc="upper left")

    phases = [
        ("Phase 1: Problem & Schemas", 0, 17, TEAL, "Done"),
        ("Phase 2: PaySim 6.36M & 15k", 18, 19, TEAL, "Done"),
        ("Phase 3: ML, SHAP & ChromaDB", 38, 19, TEAL, "Done"),
        ("Phase 4: Mid-Sem Evaluation", 58, 5, GOLD, "Done"),
        ("Phase 5: LangGraph & Ollama UI", 63, 20, NAVY, "Next"),
        ("Phase 6: Ablations A–D & Audit", 84, 12, NAVY, "Plan"),
        ("Phase 7: Thesis & Final Viva", 97, 35, SLATE, "Plan"),
    ]
    y_pos = np.arange(len(phases))[::-1]
    for y, (label, start, dur, col, tag) in zip(y_pos, phases):
        ax2.barh(y, dur, left=start, height=0.56, color=col, alpha=0.92)
        ax2.text(start + dur + 1.8, y, tag, va="center", ha="left", fontsize=7.0, fontweight="bold", color=col)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([p[0] for p in phases], fontsize=7.8)
    ax2.set_xlim(0, 146)
    ax2.set_xticks([0, 31, 61, 92, 132])
    ax2.set_xticklabels(["24 Oct", "24 Nov", "24 Dec", "24 Jan", "05 Mar"], fontsize=7.8)
    ax2.axvline(59, color=CRIMSON, linestyle="--", lw=1.1, label="Mid-Sem Milestone (22 Dec)")
    ax2.set_title("(b) BITS WILP S1-26 Execution Roadmap (Oct 2026 – Mar 2027)", fontweight="bold", color=NAVY, fontsize=9.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=7.3, loc="lower right")

    fig.tight_layout(pad=0.6)
    out = FIG_DIR / "fig8_latency_and_gantt.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig9_architecture_artifacts() -> Path:
    """Detailed Architecture Artifacts & Physical Repository Deployment Diagram."""
    fig, ax = plt.subplots(figsize=(11.2, 6.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.972, "FRAUDSCOPE — Detailed Architecture Artifacts & Physical Repository Map", ha="center", va="center", fontsize=12.2, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.942, "End-to-End Traceability Across Source Code, Data Splits, Model/Vector/XAI Artifacts, Audit Ledger & Documentation", ha="center", va="center", fontsize=8.2, color=SLATE)

    # Band 1: Source Code & Schema Artifacts
    _band(ax, 0.02, 0.72, 0.96, 0.20, "1. SOURCE CODE & SCHEMA ARTIFACTS (fraudscope/ — 3,326 LOC | Pydantic v2 + Python 3.12)", fill=BLUE_LIGHT, edge="#93C5FD", label_color=NAVY)
    _card(ax, 0.035, 0.74, 0.22, 0.135, "config.py & schemas/", "7 Pydantic v2 Contracts (468 LOC)\nG1 Transaction | 24-d Features\nG2 Pred | G3 Ret | G4 Evidence", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.275, 0.74, 0.22, 0.135, "data/ & profiling/", "paysim_pipeline.py (23 features)\nsynthetic_generator.py (15k)\nbehaviour_profiler.py (24-d)", edge=TEAL, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.515, 0.74, 0.22, 0.135, "models/, xai/ & retrieval/", "trainer.py | predictor.py | eval\ntreeshap_explainer.py (SHAP)\ndense_retriever.py | bm25", edge=TEAL, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.755, 0.74, 0.21, 0.135, "persistence/ & demo/", "case_store.py | registry.py\naudit_ledger.py (SHA-256)\nmidsem_app.py (Streamlit UI)", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.1)

    # Band 2: Data & Relational Storage Artifacts
    _band(ax, 0.02, 0.49, 0.96, 0.20, "2. DATA & RELATIONAL STORAGE ARTIFACTS (data/ — Leakage-Free Chronological 70/15/15 Splits)", fill=TEAL_LIGHT, edge="#5EEAD4", label_color=TEAL)
    _card(ax, 0.035, 0.51, 0.22, 0.135, "data/raw/paysim.csv", "Public PaySim Corpus\n6,362,620 Rows | 8,213 Frauds\n493.5 MB | Zero HSBC Data", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.275, 0.51, 0.22, 0.135, "data/processed/paysim/", "paysim_train.parquet (4.43M)\npaysim_val.parquet (973k)\npaysim_test.parquet (956k)", edge=TEAL, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.515, 0.51, 0.22, 0.135, "data/synthetic/", "synthetic_train/val/test.parquet\n15,000 Cases (12k LEGIT, 3k Fraud)\nprecedent_archive.parquet (3.6k)", edge=TEAL, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.755, 0.51, 0.21, 0.135, "fraudscope_cases.duckdb", "Embedded DuckDB Store (9.4 MB)\nsynthetic_cases (15,000 rows)\nprecedent_archive (3,600 rows)", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.1)

    # Band 3: ML, Vector, XAI & Benchmark Artifacts
    _band(ax, 0.02, 0.26, 0.96, 0.20, "3. ML, VECTOR, XAI & BENCHMARK ARTIFACTS (artifacts/ — Calibrated Models, Embeddings & Plots)", fill=GREEN_LIGHT, edge="#86EFAC", label_color=GREEN)
    _card(ax, 0.035, 0.28, 0.22, 0.135, "artifacts/models/", "6 Calibrated .joblib Bundles\npaysim_{lgb,rf,lr} + typology_*\n+ 6 *_meta.json Metadata Files", edge=GREEN, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.275, 0.28, 0.22, 0.135, "artifacts/chromadb/", "Persistent HNSW Vector Store\nfraudscope_closed_cases\n3,600 x 384-d MiniLM Vectors", edge=TEAL, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.515, 0.28, 0.22, 0.135, "artifacts/shap/", "sample_waterfall.html (Plotly)\nsample_explanation.json\nAdditivity Error 1.38e-14", edge=GREEN, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.755, 0.28, 0.21, 0.135, "artifacts/metrics/", "paysim & synthetic_model.json\ntreeshap & retrieval_bench.json\nmidsem_demo_summary.json", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.1)

    # Band 4: Governance, Testing & Dissertation Deliverable Artifacts
    _band(ax, 0.02, 0.03, 0.96, 0.20, "4. GOVERNANCE, VERIFICATION & DISSERTATION DELIVERABLES (audit/, tests/, scripts/, docs/)", fill=GOLD_LIGHT, edge="#FCD34D", label_color=GOLD)
    _card(ax, 0.035, 0.05, 0.22, 0.135, "artifacts/audit/", "fraudscope_audit_ledger.jsonl\nSHA-256 Hash-Chained Ledger\n14 Events | Chain Valid: True", edge=GOLD, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.275, 0.05, 0.22, 0.135, "tests/ (14/14 PASS)", "6 Automated Test Suites\nG1–G4 Gates | Splits | ML/XAI\nRetrieval | Audit | AppTest UI", edge=GREEN, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.515, 0.05, 0.22, 0.135, "scripts/ (8 Runners)", "Data | Training | Retrieval\nMid-Sem Demo | Audit Check\nDiagrams | DOCX & PDF Builders", edge=NAVY, fill="#FFFFFF", header_bar=True, fs=7.1)
    _card(ax, 0.755, 0.05, 0.21, 0.135, "docs/ Deliverables", "2024AD05177_Mid_Sem_Report.pdf\nTechnical_Architecture_Flows.pdf\nREVIEW_COMMENTS_RESPONSE.md", edge=GOLD, fill="#FFFFFF", header_bar=True, fs=7.1)

    # Subtle vertical flow markers between bands (at clean gaps)
    for bx in (0.145, 0.385, 0.625, 0.86):
        _arrow(ax, bx, 0.72, bx, 0.692, color=SLATE, lw=1.1)
        _arrow(ax, bx, 0.49, bx, 0.462, color=SLATE, lw=1.1)
        _arrow(ax, bx, 0.26, bx, 0.232, color=SLATE, lw=1.1)

    out = FIG_DIR / "fig9_architecture_artifacts.png"
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    outputs = [
        fig1_system_architecture(),
        fig2_sequence_diagram(),
        fig3_pipeline_and_gates(),
        fig4_data_flow_lineage(),
        fig5_code_flow_graph(),
        fig6_paysim_and_models(),
        fig7_retrieval_and_treeshap(),
        fig8_latency_and_gantt(),
        fig9_architecture_artifacts(),
    ]
    for p in outputs:
        print(f"Generated: {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
