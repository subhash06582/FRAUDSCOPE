"""Generate presentation-grade 300-DPI Functional Block, State Flow, and Decision Flow diagrams."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.config import DOCS_DIR  # noqa: E402

FIG_DIR = DOCS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Presentation Palette (Executive Navy / Teal / Gold / Emerald / Crimson)
NAVY = "#0F294A"
NAVY_SOFT = "#EEF4FB"
TEAL = "#0D7377"
TEAL_SOFT = "#EDF9F9"
GOLD = "#B7791F"
GOLD_SOFT = "#FFFBEB"
CRIMSON = "#B91C1C"
CRIMSON_SOFT = "#FEF2F2"
EMERALD = "#15803D"
EMERALD_SOFT = "#F0FDF4"
SLATE = "#1E293B"
MUTED = "#475569"
BORDER = "#CBD5E1"
SHADOW = "#DCE3EC"


def _banner(ax, title: str, subtitle: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (0.012, 0.905),
            0.976,
            0.082,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            fc=NAVY,
            ec=NAVY,
            zorder=2,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.012, 0.905),
            0.976,
            0.007,
            boxstyle="square,pad=0",
            fc=GOLD,
            ec=GOLD,
            zorder=3,
        )
    )
    ax.text(0.5, 0.960, title, ha="center", va="center", fontsize=12.2, fontweight="bold", color="#FFFFFF", zorder=4)
    ax.text(0.5, 0.927, subtitle, ha="center", va="center", fontsize=8.6, color="#CBD5E1", zorder=4)


def _card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    header: str,
    body: str,
    *,
    accent: str = TEAL,
    body_fc: str = "#FFFFFF",
    ls: str = "-",
    step: str | None = None,
    hdr_ratio: float = 0.34,
    hdr_size: float = 8.6,
    body_size: float = 7.7,
) -> None:
    # Subtle drop shadow
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.004, y - 0.005),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            fc=SHADOW,
            ec="none",
            alpha=0.75,
            zorder=2,
        )
    )
    # Card body
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            fc=body_fc,
            ec=accent,
            lw=1.6,
            linestyle=ls,
            zorder=3,
        )
    )
    # Header bar
    hh = h * hdr_ratio
    ax.add_patch(
        FancyBboxPatch(
            (x, y + h - hh),
            w,
            hh,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            fc=accent,
            ec=accent,
            lw=0.8,
            zorder=4,
        )
    )
    # Square bottom corners of header strip for clean join
    ax.add_patch(
        FancyBboxPatch(
            (x - 0.004, y + h - hh - 0.002),
            w + 0.008,
            hh * 0.38,
            boxstyle="square,pad=0",
            fc=accent,
            ec="none",
            zorder=4,
        )
    )
    tx = x + w / 2 + (0.008 if step else 0.0)
    ax.text(tx, y + h - hh / 2 + 0.001, header, ha="center", va="center", fontsize=hdr_size, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(x + w / 2, y + (h - hh) / 2 - 0.002, body, ha="center", va="center", fontsize=body_size, color=SLATE, linespacing=1.32, zorder=5)

    if step:
        c = Circle((x + 0.012, y + h - hh / 2 + 0.001), 0.011, fc="#FFFFFF", ec=accent, lw=1.2, zorder=6)
        ax.add_patch(c)
        ax.text(x + 0.012, y + h - hh / 2 + 0.001, step, ha="center", va="center", fontsize=7.4, fontweight="bold", color=accent, zorder=7)


def _diamond(
    ax,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    cond: str,
    *,
    fc: str = GOLD_SOFT,
    ec: str = GOLD,
) -> None:
    # Shadow
    spts = [(cx + 0.004, cy + h / 2 - 0.005), (cx + w / 2 + 0.004, cy - 0.005), (cx + 0.004, cy - h / 2 - 0.005), (cx - w / 2 + 0.004, cy - 0.005)]
    ax.add_patch(Polygon(spts, closed=True, fc=SHADOW, ec="none", alpha=0.75, zorder=2))
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.9, zorder=3))
    ax.text(cx, cy + h * 0.12, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#78350F", zorder=4)
    ax.text(cx, cy - h * 0.14, cond, ha="center", va="center", fontsize=7.8, fontweight="bold", color=SLATE, zorder=4)


def _arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = NAVY,
    lw: float = 1.6,
    ls: str = "-",
    rad: float = 0.0,
    label: str = "",
    lx: float | None = None,
    ly: float | None = None,
    label_bg: str = "#FFFFFF",
    label_color: str | None = None,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6.5,head_width=3.6",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=4,
    )
    ax.add_patch(arr)
    if label:
        tx = lx if lx is not None else (x1 + x2) / 2
        ty = ly if ly is not None else (y1 + y2) / 2
        ax.text(
            tx,
            ty,
            label,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=label_color or color,
            bbox={"boxstyle": "round,pad=0.22", "fc": label_bg, "ec": color, "lw": 0.7, "alpha": 0.96},
            zorder=8,
        )


def _legend(ax, items: list[tuple[str, str, str]]) -> None:
    ax.add_patch(FancyBboxPatch((0.012, 0.008), 0.976, 0.036, boxstyle="round,pad=0.003,rounding_size=0.008", fc="#F8FAFC", ec=BORDER, lw=1.0, zorder=2))
    n = len(items)
    step = 0.94 / n
    for idx, (color, ls, text) in enumerate(items):
        x0 = 0.032 + idx * step
        ax.add_patch(FancyBboxPatch((x0, 0.017), 0.020, 0.018, boxstyle="round,pad=0.001,rounding_size=0.003", fc=color, ec=color, lw=1.2, ls=ls, zorder=3))
        ax.text(x0 + 0.028, 0.026, text, ha="left", va="center", fontsize=7.8, fontweight="bold", color=SLATE, zorder=3)


def generate_functional_block_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(15.5, 8.6), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _banner(
        ax,
        "FRAUDSCOPE — SYSTEM FUNCTIONAL BLOCK DIAGRAM",
        "End-to-End Signal Flow: Telemetry Inputs -> Deterministic & ML Processing Blocks -> Human-in-the-Loop Governance -> On-Premises Tier 4 Storage",
    )

    # 4 Clean Architectural Zones
    zones = [
        (0.015, 0.255, 0.175, 0.625, NAVY_SOFT, "#93C5FD", "ZONE 1: TELEMETRY INPUTS"),
        (0.205, 0.255, 0.565, 0.625, TEAL_SOFT, "#5EEAD4", "ZONE 2: CORE MULTI-AGENT PROCESSING ENGINE (TIER 1 + TIER 2)"),
        (0.785, 0.255, 0.200, 0.625, GOLD_SOFT, "#FCD34D", "ZONE 3: HITL GOVERNANCE"),
        (0.015, 0.058, 0.970, 0.178, "#F8FAFC", BORDER, "ZONE 4: ON-PREMISES PERSISTENCE, VECTOR INDEX & TAMPER-EVIDENT AUDIT BUS (TIER 4)"),
    ]
    for zx, zy, zw, zh, fc, ec, lbl in zones:
        ax.add_patch(FancyBboxPatch((zx, zy), zw, zh, boxstyle="round,pad=0.005,rounding_size=0.012", fc=fc, ec=ec, lw=1.3, zorder=1))
        ax.text(zx + zw / 2, zy + zh - 0.019, lbl, ha="center", va="center", fontsize=8.2, fontweight="bold", color=NAVY, zorder=2)

    # Zone 1: Telemetry Inputs (4 crisp cards)
    _card(ax, 0.028, 0.725, 0.149, 0.115, "Transaction Feed", "PaySim 6.36M / 15k Corpus\nAmount, Step, Channel", accent=NAVY)
    _card(ax, 0.028, 0.580, 0.149, 0.115, "Device & IP Signals", "Fingerprint, VPN / Rooted\nGeo-Velocity & Country", accent=NAVY)
    _card(ax, 0.028, 0.435, 0.149, 0.115, "KYC & Baseline", "Tenure, Income, Risk Tier\n30d / 90d Rolling History", accent=NAVY)
    _card(ax, 0.028, 0.285, 0.149, 0.120, "Beneficiary Graph", "Payee Age, Fan-In / Out\nScam Call & CNP Flags", accent=NAVY)

    # Zone 2: Row 1 (Tier 1 G1 -> Agent 1 -> Agent 2)
    _card(ax, 0.220, 0.680, 0.148, 0.155, "Gate G1 Validator", "Pydantic v2 Strict Schema\nextra='forbid' Guard\nFail -> Repair Queue", accent=GOLD, body_fc="#FFFDF7", step="1")
    _card(ax, 0.398, 0.680, 0.165, 0.155, "Agent 1: Profiler", "24-d Behavioral Vector\nDeterministic float32\n0.028 ms p50 Latency", accent=TEAL, step="2")
    _card(ax, 0.593, 0.680, 0.165, 0.155, "Agent 2: ML + G2", "Cost-Sensitive LightGBM\n+ Isotonic Calibration\nG2 (<0.60) Escalation", accent=TEAL, step="3")

    # Zone 2: Row 2 (Agent 3 -> Agent 4 -> Agent 5 TreeSHAP)
    _card(ax, 0.220, 0.480, 0.165, 0.150, "Agent 3: Retriever", "ChromaDB + MiniLM-L6\n0.940 P@5 / 0.940 MRR\nG3 (<0.50) Disclaimer", accent=TEAL, step="4")
    _card(ax, 0.415, 0.480, 0.160, 0.150, "Agent 4: Correlator", "Cross-Channel Rules\nEvidence Index [0, 1]\nG4 Conflict Hold [P5]", accent=GOLD, body_fc="#FFFDF7", ls="--", step="5")
    _card(ax, 0.605, 0.480, 0.153, 0.150, "Agent 5: TreeSHAP", "Exact 24-f Attribution\n7.19 ms p50 | 1e-14 err\nPlotly Waterfall UI", accent=TEAL, step="6")

    # Zone 2: Row 3 (Async LLM + Agent 6 CWU@K)
    _card(ax, 0.220, 0.280, 0.245, 0.145, "Agent 5: Async LLM Drafter [P5]", "Local Ollama Llama-3.2-3B (Non-Decisional)\n3-Retry Schema Guard + Extractive Fallback\nOff Scoring Critical Path (1.5–3.0 s Async)", accent=GOLD, body_fc="#FFFDF7", ls="--", step="7")
    _card(ax, 0.495, 0.280, 0.263, 0.145, "Agent 6: CWU@K Prioritizer [P5]", "Composite Utility: P(Fraud) * Exposure * Evid * Sim\nFixed Daily Capacity Budget K Optimization\nG4 Lead Queue Pin + G5 (>$10k) Hard-Stop", accent=GOLD, body_fc="#FFFDF7", ls="--", step="8")

    # Zone 3: Governance & Output Interfaces
    _card(ax, 0.800, 0.680, 0.172, 0.155, "Investigator UI", "Live Streamlit Workbench\nBenchmarks, TreeSHAP\nChromaDB vs BM25 View", accent=NAVY)
    _card(ax, 0.800, 0.480, 0.172, 0.150, "HITL Safety Queues", "G2 Senior Analyst Queue\nG4 Fraud Ops Lead Hold\nG5 L2 Manager (>$10k)", accent=CRIMSON, body_fc=CRIMSON_SOFT)
    _card(ax, 0.800, 0.280, 0.172, 0.145, "SAR & Case Closure", "Gate G6 Accredited Sign\nZero Autonomous Freeze\nImmutable Compliance Pack", accent=EMERALD, body_fc=EMERALD_SOFT)

    # Zone 4: Tier 4 Persistence Bus
    _card(ax, 0.032, 0.072, 0.215, 0.125, "DuckDB Case Store", "fraudscope_cases.duckdb\n15k Alerts + 3,600 Precedents", accent=NAVY, hdr_ratio=0.36)
    _card(ax, 0.272, 0.072, 0.218, 0.125, "ChromaDB Vector Store", "3,600 x 384-d MiniLM-L6-v2\nTrain-Only Cosine HNSW Index", accent=TEAL, hdr_ratio=0.36)
    _card(ax, 0.515, 0.072, 0.215, 0.125, "Model & XAI Registry", "Frozen .joblib Model Bundles\nIsotonic Calibrators + SHAP", accent=NAVY, hdr_ratio=0.36)
    _card(ax, 0.755, 0.072, 0.215, 0.125, "SHA-256 Audit Ledger", "Append-Only Hash Chain JSONL\n14 Verified Events (Tamper-Evident)", accent=EMERALD, body_fc=EMERALD_SOFT, hdr_ratio=0.36)

    # Clean Signal Arrows
    for yin in (0.782, 0.637, 0.492, 0.345):
        _arrow(ax, 0.179, yin, 0.216, 0.757, color=MUTED, lw=1.2)

    _arrow(ax, 0.371, 0.757, 0.394, 0.757, color=NAVY)
    _arrow(ax, 0.566, 0.757, 0.589, 0.757, color=NAVY)
    # Agent 2 -> Row 2
    _arrow(ax, 0.675, 0.676, 0.680, 0.634, color=TEAL)
    _arrow(ax, 0.625, 0.676, 0.495, 0.634, color=TEAL)
    _arrow(ax, 0.595, 0.676, 0.305, 0.634, color=TEAL)
    # Row 2 horizontal
    _arrow(ax, 0.388, 0.555, 0.411, 0.555, color=TEAL)
    _arrow(ax, 0.578, 0.555, 0.601, 0.555, color=TEAL)
    # Row 2 -> Row 3
    _arrow(ax, 0.640, 0.476, 0.435, 0.430, color=GOLD, ls="--", label="Async", lx=0.525, ly=0.456)
    _arrow(ax, 0.695, 0.476, 0.670, 0.430, color=NAVY)
    _arrow(ax, 0.495, 0.476, 0.555, 0.430, color=NAVY)
    # Zone 2 -> Zone 3
    _arrow(ax, 0.761, 0.575, 0.796, 0.745, color=NAVY)
    _arrow(ax, 0.761, 0.375, 0.796, 0.545, color=CRIMSON, label="G4 / G5", lx=0.778, ly=0.460)
    _arrow(ax, 0.761, 0.340, 0.796, 0.352, color=EMERALD)
    _arrow(ax, 0.886, 0.476, 0.886, 0.430, color=NAVY)

    # Clean Bus Connections into Zone 4 (vertical drop lines that don't cross Zone 4 title)
    _arrow(ax, 0.102, 0.281, 0.125, 0.203, color=NAVY, ls=":")
    _arrow(ax, 0.305, 0.476, 0.365, 0.203, color=TEAL, ls=":")
    _arrow(ax, 0.625, 0.276, 0.625, 0.203, color=NAVY, ls=":")
    _arrow(ax, 0.886, 0.276, 0.865, 0.203, color=EMERALD, ls=":")

    _legend(
        ax,
        [
            (TEAL, "-", "Verified Core Blocks (Phases 1–4)"),
            (GOLD, "--", "Scheduled Phase 5 Blocks [P5]"),
            (CRIMSON, "-", "Mandatory HITL Hard-Stop Queues"),
            (EMERALD, "-", "Regulatory Closure & SHA-256 Audit"),
        ],
    )

    out = FIG_DIR / "fig11_functional_block_diagram.png"
    fig.tight_layout(pad=0.15)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out


def generate_state_flow_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(15.5, 8.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _banner(
        ax,
        "FRAUDSCOPE — ALERT LIFECYCLE & LANGGRAPH STATE FLOW DIAGRAM",
        "Deterministic State Machine (InvestigationState): Every State Mutates Typed Pydantic v2 Fields & Logs an Immutable SHA-256 Audit Event",
    )

    # Start Node
    ax.add_patch(Circle((0.048, 0.785), 0.020, fc=NAVY, ec=NAVY, zorder=4))
    ax.text(0.048, 0.745, "START\nAlert Arrives", ha="center", va="top", fontsize=8.0, fontweight="bold", color=NAVY)

    # Row 1: Synchronous Analytical Happy Path (S1 -> S2 -> S3 -> S4)
    _card(ax, 0.100, 0.720, 0.158, 0.130, "S1: INGESTED", "Raw JSON Payload\nTier 1 Gate G1 Check", accent=NAVY, body_fc=NAVY_SOFT, step="1")
    _card(ax, 0.308, 0.720, 0.165, 0.130, "S2: PROFILED", "deviation_vector[24]\nAgent 1 (0.028 ms)", accent=TEAL, body_fc=TEAL_SOFT, step="2")
    _card(ax, 0.525, 0.720, 0.172, 0.130, "S3: CLASSIFIED", "calibrated_p_fraud\ntypology_probs[5]", accent=TEAL, body_fc=TEAL_SOFT, step="3")
    _card(ax, 0.755, 0.720, 0.215, 0.130, "S4: PRECEDENTS", "Top-5 ChromaDB Matches\nG3 Flag if max_sim < 0.50", accent=TEAL, body_fc=TEAL_SOFT, step="4")

    # Row 2: Exception States + Correlation + XAI
    _card(ax, 0.095, 0.505, 0.168, 0.115, "S1_ERR: REJECTED", "REJECT_TO_REPAIR_QUEUE\nML Inference Blocked", accent=CRIMSON, body_fc=CRIMSON_SOFT)
    _card(ax, 0.308, 0.505, 0.165, 0.115, "S6A: XAI_READY", "Exact TreeSHAP (7.19 ms)\nClean Auto-Triage Path", accent=TEAL, body_fc=TEAL_SOFT, step="6")
    _card(ax, 0.525, 0.505, 0.172, 0.115, "S3_G2: UNCLASSIFIED", "top_conf < 0.60 Override\nFlag Senior Analyst Queue", accent=GOLD, body_fc=GOLD_SOFT)
    _card(ax, 0.755, 0.505, 0.215, 0.115, "S5: CORRELATED [P5]", "evidence_index in [0, 1]\nconflict_flags: list[str]", accent=GOLD, body_fc=GOLD_SOFT, ls="--", step="5")

    # Row 3: Async Note + Queue + G5 Hold + G4 Conflict Hold
    _card(ax, 0.035, 0.265, 0.220, 0.125, "S7: ASYNC NOTE [P5]", "Ollama Llama-3.2-3B Draft\nor Extractive Fallback", accent=GOLD, body_fc=GOLD_SOFT, ls="--")
    _card(ax, 0.295, 0.265, 0.195, 0.125, "S8: PRIORITIZED [P5]", "CWU@K Composite Rank\nStandard / Lead Queue", accent=GOLD, body_fc=GOLD_SOFT, ls="--", step="7")
    _card(ax, 0.530, 0.265, 0.185, 0.125, "S9_G5: L2 HOLD [P5]", "Freeze > $10,000 Stop\nZero Autonomous Freeze", accent=CRIMSON, body_fc=CRIMSON_SOFT, ls="--")
    _card(ax, 0.755, 0.265, 0.215, 0.125, "S6B: G4_CONFLICT_HOLD", "autonomous_routing=False\nRead-Only TreeSHAP Only", accent=CRIMSON, body_fc=CRIMSON_SOFT)

    # Row 4: Terminal Adjudication & Cryptographic Seal
    _card(ax, 0.285, 0.072, 0.275, 0.120, "S10: HUMAN ADJUDICATED", "Investigator Decision + Gate G6 Sign-Off\nSAR Filing or False-Positive Closure", accent=EMERALD, body_fc=EMERALD_SOFT, step="8")
    _card(ax, 0.620, 0.072, 0.255, 0.120, "S11: SHA256_SEALED", "Immutable Hash-Chained Audit Event\nfraudscope_audit_ledger.jsonl (Terminal)", accent=NAVY, body_fc=NAVY_SOFT, step="9")

    # End Double Circle
    ax.add_patch(Circle((0.935, 0.132), 0.024, fc="#FFFFFF", ec=NAVY, lw=2.2, zorder=4))
    ax.add_patch(Circle((0.935, 0.132), 0.014, fc=NAVY, ec=NAVY, zorder=5))
    ax.text(0.935, 0.095, "END", ha="center", va="top", fontsize=8.0, fontweight="bold", color=NAVY)

    # Transitions (Zero crossings!)
    _arrow(ax, 0.068, 0.785, 0.096, 0.785, color=NAVY)
    _arrow(ax, 0.262, 0.785, 0.304, 0.785, color=EMERALD, label="G1 Pass", ly=0.818)
    _arrow(ax, 0.179, 0.716, 0.179, 0.625, color=CRIMSON, label="G1 Fail", lx=0.132, ly=0.672)
    _arrow(ax, 0.477, 0.785, 0.521, 0.785, color=TEAL)
    _arrow(ax, 0.701, 0.785, 0.751, 0.785, color=EMERALD, label="conf >= 0.60", ly=0.818)
    _arrow(ax, 0.611, 0.716, 0.611, 0.625, color=GOLD, label="G2: < 0.60", lx=0.562, ly=0.672)
    _arrow(ax, 0.701, 0.585, 0.751, 0.740, color=GOLD, rad=-0.12)
    _arrow(ax, 0.862, 0.716, 0.862, 0.625, color=TEAL, label="Top-5", lx=0.902, ly=0.672)

    # S5 -> S6A (routed cleanly below S3_G2) & S5 -> S6B (G4 conflict)
    _arrow(ax, 0.752, 0.508, 0.476, 0.508, color=EMERALD, rad=-0.20, label="Clean (conflicts == 0)", lx=0.612, ly=0.448)
    _arrow(ax, 0.862, 0.501, 0.862, 0.395, color=CRIMSON, label="G4: conflicts > 0", lx=0.922, ly=0.450)

    # S6A -> Async Note & S8 Prioritized
    _arrow(ax, 0.305, 0.530, 0.155, 0.395, color=GOLD, ls="--", label="Async Thread", lx=0.200, ly=0.465)
    _arrow(ax, 0.390, 0.501, 0.390, 0.395, color=NAVY, label="Sync Score", lx=0.340, ly=0.450)

    # S6B -> S8 (Pin to Fraud Ops Lead Queue, routed above S9_G5)
    _arrow(ax, 0.752, 0.365, 0.494, 0.370, color=CRIMSON, rad=0.18, label="Pin Lead Queue", lx=0.625, ly=0.415)

    # S7 Async Note -> S10
    _arrow(ax, 0.150, 0.261, 0.281, 0.145, color=GOLD, ls="--", label="Attach Draft", lx=0.185, ly=0.195)

    # S8 -> S9_G5 & S10
    _arrow(ax, 0.494, 0.325, 0.526, 0.325, color=CRIMSON, label=">$10k", ly=0.355)
    _arrow(ax, 0.392, 0.261, 0.392, 0.197, color=EMERALD, label="<= $10k", lx=0.348, ly=0.230)
    _arrow(ax, 0.622, 0.261, 0.520, 0.197, color=NAVY, label="L2 Sign-Off", lx=0.605, ly=0.228)

    # S10 -> S11 -> End
    _arrow(ax, 0.564, 0.132, 0.616, 0.132, color=EMERALD, label="G6 Seal", ly=0.165)
    _arrow(ax, 0.879, 0.132, 0.908, 0.132, color=NAVY)

    _legend(
        ax,
        [
            (TEAL, "-", "Synchronous Verified States (Phases 1–4)"),
            (GOLD, "--", "Phase 5 Orchestration / Async States [P5]"),
            (CRIMSON, "-", "Safety Hold / Rejection States (G1, G4, G5)"),
            (EMERALD, "-", "Human Adjudication & Cryptographic Seal (G6)"),
        ],
    )

    out = FIG_DIR / "fig12_state_flow_diagram.png"
    fig.tight_layout(pad=0.15)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out


def generate_decision_flow_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(15.5, 8.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _banner(
        ax,
        "FRAUDSCOPE — END-TO-END DECISION FLOW DIAGRAM",
        "Six Calibrated Human-in-the-Loop Safety Gates (G1–G6), Non-Decisional LLM Fallback Guard & Capacity-Constrained CWU@K Alert Triage",
    )

    # ROW 1: Intake -> G1 -> Agent 1+2 -> G2 -> Agent 3 -> G3
    _card(ax, 0.018, 0.775, 0.115, 0.100, "Incoming Alert", "JSON Payload", accent=NAVY, body_fc=NAVY_SOFT)
    _diamond(ax, 0.225, 0.825, 0.128, 0.115, "GATE G1", "Schema Valid?")
    _card(ax, 0.155, 0.625, 0.140, 0.095, "Reject to Repair Q", "AuditEvent Logged\nBlock ML Inference", accent=CRIMSON, body_fc=CRIMSON_SOFT)

    _card(ax, 0.330, 0.775, 0.150, 0.100, "Agents 1 & 2", "24-d + Cal. LGBM\n(0.75 ms p50)", accent=TEAL, body_fc=TEAL_SOFT)
    _diamond(ax, 0.568, 0.825, 0.128, 0.115, "GATE G2", "Conf >= 0.60?")
    _card(ax, 0.498, 0.625, 0.140, 0.095, "Tag UNCLASSIFIED", "Senior Analyst Flag\nContinue Pipeline", accent=GOLD, body_fc=GOLD_SOFT)

    _card(ax, 0.672, 0.775, 0.132, 0.100, "Agent 3 Retrieval", "ChromaDB Top-5\nTypology Filter", accent=TEAL, body_fc=TEAL_SOFT)
    _diamond(ax, 0.892, 0.825, 0.128, 0.115, "GATE G3", "Sim >= 0.50?")
    _card(ax, 0.820, 0.625, 0.142, 0.095, "Attach Disclaimer", "'Low-Precedent\nSupport' Flag", accent=GOLD, body_fc=GOLD_SOFT)

    # ROW 2: Agent 4 -> Gate G4 -> Agent 5 TreeSHAP -> Async LLM Guard
    _card(ax, 0.735, 0.455, 0.175, 0.100, "Agent 4 Correlator", "Cross-Channel Rules\nEvidence Index [P5]", accent=GOLD, body_fc=GOLD_SOFT, ls="--")
    _diamond(ax, 0.585, 0.505, 0.142, 0.118, "GATE G4", "Conflicts == 0?")
    _card(ax, 0.508, 0.295, 0.155, 0.100, "G4_CONFLICT_HOLD", "Halt Auto-Routing\nRead-Only TreeSHAP", accent=CRIMSON, body_fc=CRIMSON_SOFT)

    _card(ax, 0.320, 0.455, 0.155, 0.100, "Agent 5 TreeSHAP", "Exact 24-f XAI\n7.19 ms p50 (Sync)", accent=TEAL, body_fc=TEAL_SOFT)
    _diamond(ax, 0.175, 0.505, 0.148, 0.118, "ASYNC LLM [P5]", "Valid <= 3 Retries?")
    _card(ax, 0.018, 0.295, 0.145, 0.100, "Extractive Fallback", "Deterministic Template\nZero Hallucination", accent=GOLD, body_fc=GOLD_SOFT)
    _card(ax, 0.188, 0.295, 0.148, 0.100, "Grounded Note", "Llama-3.2-3B Draft\nNon-Decisional", accent=EMERALD, body_fc=EMERALD_SOFT)

    # ROW 3: Agent 6 CWU@K -> Gate G5 -> Gate G6 -> SHA-256 Seal
    _card(ax, 0.355, 0.165, 0.178, 0.105, "Agent 6 CWU@K [P5]", "Rank Top-K by Utility\nP(Fraud)*Exp*Evid*Sim", accent=GOLD, body_fc=GOLD_SOFT, ls="--")
    _diamond(ax, 0.635, 0.217, 0.140, 0.115, "GATE G5", "Freeze > $10k?")
    _card(ax, 0.560, 0.055, 0.150, 0.088, "L2 Manager Backlog", "Mandatory Human Sign\n(Zero Auto-Freeze)", accent=CRIMSON, body_fc=CRIMSON_SOFT)

    _diamond(ax, 0.822, 0.217, 0.132, 0.115, "GATE G6", "SAR / Closure?")
    _card(ax, 0.748, 0.055, 0.228, 0.088, "Accredited Sign + SHA-256", "Seal in Audit Ledger JSONL\nImmutable Regulatory Closure", accent=EMERALD, body_fc=EMERALD_SOFT)

    # Row 1 Arrows
    _arrow(ax, 0.137, 0.825, 0.158, 0.825, color=NAVY)
    _arrow(ax, 0.225, 0.766, 0.225, 0.725, color=CRIMSON, label="NO", lx=0.198, ly=0.746)
    _arrow(ax, 0.291, 0.825, 0.326, 0.825, color=EMERALD, label="YES", ly=0.855)
    _arrow(ax, 0.484, 0.825, 0.502, 0.825, color=NAVY)
    _arrow(ax, 0.568, 0.766, 0.568, 0.725, color=GOLD, label="NO", lx=0.540, ly=0.746)
    _arrow(ax, 0.634, 0.825, 0.668, 0.825, color=EMERALD, label="YES", ly=0.855)
    _arrow(ax, 0.642, 0.675, 0.705, 0.771, color=GOLD, rad=-0.12)
    _arrow(ax, 0.808, 0.825, 0.826, 0.825, color=NAVY)
    _arrow(ax, 0.892, 0.766, 0.892, 0.725, color=GOLD, label="NO", lx=0.865, ly=0.746)
    # G3 -> Agent 4 (clean exterior arc)
    _arrow(ax, 0.892, 0.621, 0.835, 0.560, color=GOLD)
    _arrow(ax, 0.958, 0.825, 0.914, 0.505, color=EMERALD, rad=-0.32, label="YES", lx=0.978, ly=0.675)

    # Row 2 Arrows
    _arrow(ax, 0.731, 0.505, 0.659, 0.505, color=NAVY)
    _arrow(ax, 0.585, 0.444, 0.585, 0.400, color=CRIMSON, label="NO (Conflict)", lx=0.645, ly=0.422)
    _arrow(ax, 0.512, 0.505, 0.479, 0.505, color=EMERALD, label="YES", ly=0.535)
    _arrow(ax, 0.316, 0.505, 0.252, 0.505, color=GOLD, ls="--")
    _arrow(ax, 0.130, 0.460, 0.090, 0.400, color=GOLD, label="NO", lx=0.088, ly=0.432)
    _arrow(ax, 0.215, 0.460, 0.255, 0.400, color=EMERALD, label="YES", lx=0.258, ly=0.432)

    # Into Agent 6 CWU@K
    _arrow(ax, 0.398, 0.451, 0.425, 0.275, color=NAVY, label="Sync Score", lx=0.388, ly=0.365)
    _arrow(ax, 0.565, 0.291, 0.490, 0.275, color=CRIMSON, label="Pin Lead Q", lx=0.538, ly=0.268)
    _arrow(ax, 0.262, 0.291, 0.382, 0.275, color=EMERALD, ls="--")
    _arrow(ax, 0.090, 0.291, 0.351, 0.215, color=GOLD, ls="--", rad=0.14)

    # Row 3 Arrows: Agent 6 -> G5 -> G6 -> SHA-256
    _arrow(ax, 0.537, 0.217, 0.562, 0.217, color=NAVY)
    _arrow(ax, 0.635, 0.157, 0.635, 0.147, color=CRIMSON)
    ax.text(0.605, 0.152, "YES", ha="center", va="center", fontsize=7.6, fontweight="bold", color=CRIMSON, bbox={"boxstyle": "round,pad=0.18", "fc": "#FFFFFF", "ec": CRIMSON, "lw": 0.7}, zorder=8)
    _arrow(ax, 0.708, 0.217, 0.753, 0.217, color=EMERALD, label="NO", ly=0.246)
    _arrow(ax, 0.714, 0.099, 0.744, 0.099, color=NAVY, label="L2 OK", ly=0.125)
    _arrow(ax, 0.822, 0.157, 0.822, 0.147, color=EMERALD)
    ax.text(0.852, 0.152, "YES", ha="center", va="center", fontsize=7.6, fontweight="bold", color=EMERALD, bbox={"boxstyle": "round,pad=0.18", "fc": "#FFFFFF", "ec": EMERALD, "lw": 0.7}, zorder=8)

    _legend(
        ax,
        [
            (TEAL, "-", "Verified Deterministic / ML Processing"),
            (GOLD, "-", "HITL Decision Diamonds & Fallback Guards"),
            (CRIMSON, "-", "Hard-Stop Rejections & Escalation Holds"),
            (EMERALD, "-", "Approved Path & Cryptographic Audit Seal"),
        ],
    )

    out = FIG_DIR / "fig13_decision_flow_diagram.png"
    fig.tight_layout(pad=0.15)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out


def main() -> None:
    for fn in (generate_functional_block_diagram, generate_state_flow_diagram, generate_decision_flow_diagram):
        p = fn()
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
