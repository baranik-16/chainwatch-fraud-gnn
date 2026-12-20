"""Unit tests for evaluation metrics, ECE, bootstrap CIs, and baseline models."""

from __future__ import annotations

import numpy as np

from chainwatch.models.classical import DegreeHeuristic, PyTorchMLPClassifier
from chainwatch.training.metrics import (
    bootstrap_metric_cis,
    compute_binary_metrics,
    compute_ece,
    paired_bootstrap_test,
    select_best_f1_threshold,
)


def test_binary_metrics_and_ece_perfect_predictions() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int32)
    y_prob = np.array([0.99, 0.95, 0.90, 0.05, 0.02, 0.01, 0.03, 0.04], dtype=np.float64)
    m = compute_binary_metrics(y_true, y_prob, threshold=0.5)
    assert m["illicit_f1"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["mcc"] == 1.0
    assert m["ece"] < 0.06
    ece, bins = compute_ece(y_true, y_prob, n_bins=5)
    assert len(bins) == 5
    assert 0.0 <= ece <= 1.0


def test_bootstrap_and_paired_test() -> None:
    rng = np.random.default_rng(42)
    y_true = np.array([1] * 40 + [0] * 160, dtype=np.int32)
    prob_strong = np.clip(y_true * 0.75 + rng.normal(0.15, 0.1, size=200), 0.01, 0.99)
    prob_weak = rng.uniform(0.05, 0.95, size=200)

    cis = bootstrap_metric_cis(y_true, prob_strong, n_bootstrap=100, seed=42)
    assert cis["pr_auc"]["ci_low"] <= cis["pr_auc"]["point"] <= cis["pr_auc"]["ci_high"]

    test_res = paired_bootstrap_test(y_true, prob_strong, prob_weak, metric="pr_auc", n_bootstrap=100, seed=42)
    assert test_res["diff_a_minus_b"] > 0.3
    assert test_res["p_value"] < 0.05

    thr = select_best_f1_threshold(y_true, prob_strong)
    assert 0.05 <= thr <= 0.95


def test_degree_heuristic_and_mlp_smoke() -> None:
    edges = np.array([[0, 1, 2, 2, 2], [1, 2, 3, 4, 5]], dtype=np.int64)
    deg = DegreeHeuristic.compute_degrees(edges, n_nodes=6)
    y = np.array([1, 1, 0, 0, 0, 0], dtype=np.int8)
    h = DegreeHeuristic().fit(deg, y)
    probs = h.predict_proba(deg)
    assert probs.shape == (6,)
    assert np.all((probs > 0) & (probs <= 1.0))

    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 12)).astype(np.float32)
    y_bin = (x[:, 0] > 0.8).astype(np.int8)
    mlp = PyTorchMLPClassifier(hidden_dims=(16,), epochs=4, batch_size=16, seed=42, device="cpu")
    mlp.fit(x[:48], y_bin[:48], x_val=x[48:], y_val=y_bin[48:])
    p = mlp.predict_proba(x[48:])
    assert p.shape == (16,)
    assert np.all((p >= 0.0) & (p <= 1.0))
