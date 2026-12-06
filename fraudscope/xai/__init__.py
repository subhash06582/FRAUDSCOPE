"""Phase 3: Exact TreeSHAP Feature Attribution & Waterfall Visualization."""

from fraudscope.xai.treeshap_explainer import (
    TreeShapExplainerAgent,
    benchmark_treeshap_latency,
    create_waterfall_figure,
)

__all__ = [
    "TreeShapExplainerAgent",
    "benchmark_treeshap_latency",
    "create_waterfall_figure",
]
