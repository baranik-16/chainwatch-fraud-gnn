"""Evaluation metrics, calibration (ECE), per-timestep curves, and bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability bin statistics."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n = len(y_true)
    bins: list[dict[str, float]] = []
    if n == 0:
        return 0.0, bins

    for i in range(n_bins):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        mask = (y_prob >= lo) & (y_prob <= hi) if i == n_bins - 1 else (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
            bins.append(
                {
                    "bin_lower": lo,
                    "bin_upper": hi,
                    "count": count,
                    "avg_confidence": avg_conf,
                    "empirical_positive_rate": avg_acc,
                }
            )
        else:
            bins.append(
                {
                    "bin_lower": lo,
                    "bin_upper": hi,
                    "count": 0,
                    "avg_confidence": (lo + hi) / 2.0,
                    "empirical_positive_rate": 0.0,
                }
            )
    return float(ece), bins


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute headline illicit-class and secondary binary classification metrics.

    Never returns raw accuracy as a headline metric due to severe class imbalance.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(np.int32)

    has_both = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else 0.0
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred)) if has_both else 0.0
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if has_both else 0.0
    ece, _ = compute_ece(y_true, y_prob, n_bins=10)

    return {
        "illicit_f1": f1,
        "precision": precision,
        "recall": recall,
        "pr_auc": pr_auc,
        "mcc": mcc,
        "roc_auc": roc_auc,
        "balanced_accuracy": bal_acc,
        "ece": ece,
        "threshold": float(threshold),
    }


def select_best_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray | None = None,
) -> float:
    """Select the probability threshold maximizing illicit F1 on a validation set."""
    if grid is None:
        grid = np.linspace(0.05, 0.95, 91)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in grid:
        score = float(f1_score(y_true, (y_prob >= thr).astype(np.int32), pos_label=1, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def compute_per_timestep_metrics(
    time_steps: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Compute per-timestep illicit F1, precision, recall, PR-AUC, and counts."""
    rows: list[dict[str, Any]] = []
    for t in sorted(np.unique(time_steps).tolist()):
        mask = time_steps == t
        yt = y_true[mask]
        yp = y_prob[mask]
        m = compute_binary_metrics(yt, yp, threshold=threshold)
        rows.append(
            {
                "time_step": int(t),
                "n_labelled": int(len(yt)),
                "n_illicit": int((yt == 1).sum()),
                "n_predicted_illicit": int((yp >= threshold).sum()),
                **m,
            }
        )
    return rows


def bootstrap_metric_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute percentile bootstrap confidence intervals for headline metrics."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n = len(y_true)
    keys = ("illicit_f1", "precision", "recall", "pr_auc", "mcc", "roc_auc")
    samples: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = y_prob[idx]
        m = compute_binary_metrics(yt, yp, threshold=threshold)
        for k in keys:
            samples[k].append(m[k])

    alpha = (1.0 - confidence) / 2.0
    out: dict[str, dict[str, float]] = {}
    point = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    for k in keys:
        arr = np.asarray(samples[k], dtype=np.float64)
        out[k] = {
            "point": float(point[k]),
            "ci_low": float(np.quantile(arr, alpha)) if len(arr) else float(point[k]),
            "ci_high": float(np.quantile(arr, 1.0 - alpha)) if len(arr) else float(point[k]),
        }
    return out


def paired_bootstrap_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    metric: str = "pr_auc",
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap test for `metric(A) - metric(B)`."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.int32)
    prob_a = np.asarray(prob_a, dtype=np.float64)
    prob_b = np.asarray(prob_b, dtype=np.float64)
    n = len(y_true)

    obs_a = compute_binary_metrics(y_true, prob_a, threshold=threshold_a)[metric]
    obs_b = compute_binary_metrics(y_true, prob_b, threshold=threshold_b)[metric]
    obs_diff = obs_a - obs_b

    diffs: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        ma = compute_binary_metrics(yt, prob_a[idx], threshold=threshold_a)[metric]
        mb = compute_binary_metrics(yt, prob_b[idx], threshold=threshold_b)[metric]
        diffs.append(ma - mb)

    arr = np.asarray(diffs, dtype=np.float64)
    # Two-sided bootstrap p-value around 0 via shifted null or fraction crossing 0
    p_pos = float(np.mean(arr <= 0.0))
    p_neg = float(np.mean(arr >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "metric": metric,
        "score_a": float(obs_a),
        "score_b": float(obs_b),
        "diff_a_minus_b": float(obs_diff),
        "ci_low": float(np.quantile(arr, 0.025)) if len(arr) else 0.0,
        "ci_high": float(np.quantile(arr, 0.975)) if len(arr) else 0.0,
        "p_value": p_two_sided,
    }
