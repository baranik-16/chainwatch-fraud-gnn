"""Concept drift diagnostics: PSI, KS, label-prior shift, and GNN embedding drift."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import ks_2samp


def compute_psi_1d(
    ref: np.ndarray,
    curr: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current 1D samples.

    Bins are derived strictly from quantiles of `ref` so thresholds are fixed at training time.
    """
    ref = np.asarray(ref, dtype=np.float64)
    curr = np.asarray(curr, dtype=np.float64)
    if len(ref) == 0 or len(curr) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        # Near-constant feature: fall back to min/max split
        lo, hi = float(np.min(ref)), float(np.max(ref))
        if hi - lo < 1e-12:
            return 0.0
        edges = np.linspace(lo, hi, n_bins + 1)

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(curr, bins=edges)
    ref_p = np.clip(ref_hist / max(1, len(ref)), eps, 1.0)
    cur_p = np.clip(cur_hist / max(1, len(curr)), eps, 1.0)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def compute_feature_group_drift(
    x_ref: np.ndarray,
    x_curr: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute per-feature PSI and two-sample KS statistics for a feature matrix."""
    n_feats = x_ref.shape[1]
    psis = np.zeros(n_feats, dtype=np.float64)
    ks_stats = np.zeros(n_feats, dtype=np.float64)

    for j in range(n_feats):
        psis[j] = compute_psi_1d(x_ref[:, j], x_curr[:, j], n_bins=n_bins)
        ks_stats[j] = float(ks_2samp(x_ref[:, j], x_curr[:, j]).statistic)

    return {
        "mean_psi": float(np.mean(psis)),
        "median_psi": float(np.median(psis)),
        "max_psi": float(np.max(psis)),
        "frac_psi_gt_020": float(np.mean(psis > 0.20)),
        "frac_psi_gt_025": float(np.mean(psis > 0.25)),
        "mean_ks": float(np.mean(ks_stats)),
        "max_ks": float(np.max(ks_stats)),
        "per_feature_psi": psis,
        "per_feature_ks": ks_stats,
    }


def compute_embedding_drift(
    z_ref: np.ndarray,
    z_curr: np.ndarray,
) -> dict[str, float]:
    """Measure GNN embedding distribution shift via centroid cosine distance, L2 shift, and mean KS."""
    z_ref = np.asarray(z_ref, dtype=np.float64)
    z_curr = np.asarray(z_curr, dtype=np.float64)

    mu_ref = z_ref.mean(axis=0)
    mu_curr = z_curr.mean(axis=0)
    norm_ref = float(np.linalg.norm(mu_ref)) + 1e-12
    norm_curr = float(np.linalg.norm(mu_curr)) + 1e-12
    cosine_dist = float(1.0 - np.dot(mu_ref, mu_curr) / (norm_ref * norm_curr))
    l2_centroid_shift = float(np.linalg.norm(mu_curr - mu_ref))

    # Mean KS across embedding dimensions
    ks_dims = [float(ks_2samp(z_ref[:, j], z_curr[:, j]).statistic) for j in range(z_ref.shape[1])]
    return {
        "embedding_cosine_dist": cosine_dist,
        "embedding_l2_shift": l2_centroid_shift,
        "embedding_mean_ks": float(np.mean(ks_dims)),
    }
