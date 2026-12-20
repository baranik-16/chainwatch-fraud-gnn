"""Unit tests for Phase 7 drift diagnostics (PSI, KS, embedding shift)."""

from __future__ import annotations

import numpy as np

from chainwatch.drift.diagnostics import (
    compute_embedding_drift,
    compute_feature_group_drift,
    compute_psi_1d,
)


def test_psi_is_near_zero_for_identical_distribution_and_high_under_shift() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=2000)
    same = rng.normal(0.0, 1.0, size=2000)
    shifted = rng.normal(2.0, 1.5, size=2000)

    psi_same = compute_psi_1d(ref, same)
    psi_shift = compute_psi_1d(ref, shifted)
    assert psi_same < 0.05
    assert psi_shift > 0.50


def test_feature_group_and_embedding_drift_detects_shift() -> None:
    rng = np.random.default_rng(42)
    x_ref = rng.normal(0.0, 1.0, size=(500, 10))
    x_same = rng.normal(0.0, 1.0, size=(500, 10))
    x_shift = rng.normal(1.8, 1.0, size=(500, 10))

    d_same = compute_feature_group_drift(x_ref, x_same)
    d_shift = compute_feature_group_drift(x_ref, x_shift)
    assert d_shift["mean_psi"] > d_same["mean_psi"] + 0.5
    assert d_shift["mean_ks"] > d_same["mean_ks"] + 0.3

    e_same = compute_embedding_drift(x_ref, x_same)
    e_shift = compute_embedding_drift(x_ref, x_shift)
    assert e_shift["embedding_l2_shift"] > e_same["embedding_l2_shift"] + 3.0
    assert e_shift["embedding_mean_ks"] > 0.4
