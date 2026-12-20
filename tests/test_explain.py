"""Unit tests for Phase 8 explainability and cost-sensitive error analysis."""

from __future__ import annotations

import numpy as np
import torch

from chainwatch.explain.analysis import (
    compute_confusion_dict,
    compute_threshold_and_cost_sweep,
    explain_scratch_gnn_node,
)
from chainwatch.models.gnn_scratch import ScratchGCN


def test_scratch_gnn_node_explanation_shapes_and_scores() -> None:
    torch.manual_seed(42)
    x = np.random.default_rng(42).normal(size=(12, 8)).astype(np.float32)
    edges = np.array([[0, 1, 2, 3, 4, 5, 2], [1, 2, 3, 4, 5, 6, 4]], dtype=np.int64)
    model = ScratchGCN(in_channels=8, hidden_channels=12, num_layers=1, dropout=0.0)
    exp = explain_scratch_gnn_node(model, x, edges, center_node=2, num_hops=2, max_nodes=12)

    assert exp["center_global"] == 2
    assert 0.0 <= exp["base_prob"] <= 1.0
    assert exp["center_feature_attr"].shape == (8,)
    assert len(exp["edge_importance"]) == exp["sub_edges_local"].shape[1]
    assert np.all(exp["edge_importance"] >= 0.0)


def test_threshold_and_cost_sweep_monotonic_ratios() -> None:
    rng = np.random.default_rng(42)
    y = np.array([1] * 30 + [0] * 170, dtype=np.int32)
    p = np.clip(y * 0.72 + rng.normal(0.12, 0.14, size=200), 0.01, 0.99)

    cm = compute_confusion_dict(y, p, 0.5)
    assert cm["tp"] + cm["fp"] + cm["fn"] + cm["tn"] == 200

    sweep, best = compute_threshold_and_cost_sweep(y, p, cost_ratios=(1, 10, 25))
    assert len(sweep) == 37
    # Higher miss cost (FN:FP = 25:1) should pick a lower or equal threshold than 1:1
    assert best["25:1"]["optimal_threshold"] <= best["1:1"]["optimal_threshold"]
