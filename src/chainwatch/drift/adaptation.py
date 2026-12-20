"""Online drift adaptation strategies strictly respecting labelling delay (t uses labels <= t-1)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from catboost import CatBoostClassifier

from chainwatch.data.pipeline import ProcessedElliptic, fit_scale_features
from chainwatch.training.metrics import compute_binary_metrics, compute_per_timestep_metrics


@dataclass
class AdaptationResult:
    strategy: str
    description: str
    n_retrains: int
    total_train_seconds: float
    retrain_steps: list[int]
    overall_metrics: dict[str, float]
    pre_shutdown_pr_auc: float
    post_shutdown_pr_auc: float
    post_shutdown_f1: float
    per_step: list[dict[str, Any]]
    probs_labelled: np.ndarray


def _fit_catboost(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    params: dict[str, Any],
    seed: int = 42,
    sample_weight: np.ndarray | None = None,
) -> CatBoostClassifier:
    use_cw = bool(params.get("use_class_weight", True))
    model = CatBoostClassifier(
        iterations=int(params.get("iterations", 350)),
        depth=int(params.get("depth", 8)),
        learning_rate=float(params.get("learning_rate", 0.1)),
        l2_leaf_reg=float(params.get("l2_leaf_reg", 2.2)),
        auto_class_weights="Balanced" if use_cw else None,
        random_seed=seed,
        verbose=0,
        thread_count=-1,
        allow_writing_files=False,
    )
    model.fit(x_tr, y_tr, sample_weight=sample_weight)
    return model


def tune_sliding_window_k_on_validation(
    proc: ProcessedElliptic,
    cb_params: dict[str, Any],
    candidate_ks: list[int],
    label_delay: int = 1,
    seed: int = 42,
) -> tuple[int, dict[int, float]]:
    """Select sliding window size `k` strictly on pre-test validation steps `30..34`."""
    raw_x, _ = proc.select_features("full")
    is_lab = (proc.labels == 0) | (proc.labels == 1)
    scores: dict[int, float] = {}

    for k in candidate_ks:
        preds: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for t in range(30, 35):
            tr_end = t - label_delay
            tr_start = max(1, tr_end - k + 1)
            tr_all = (proc.time_steps >= tr_start) & (proc.time_steps <= tr_end)
            tr_lab = tr_all & is_lab
            ev_lab = (proc.time_steps == t) & is_lab
            sx, _ = fit_scale_features(raw_x, tr_all)
            clf = _fit_catboost(sx[tr_lab], proc.labels[tr_lab], cb_params, seed=seed)
            preds.append(clf.predict_proba(sx[ev_lab])[:, 1])
            ys.append(proc.labels[ev_lab])
        m = compute_binary_metrics(np.concatenate(ys), np.concatenate(preds), threshold=0.5)
        scores[k] = float(m["pr_auc"])

    best_k = max(scores, key=lambda kk: scores[kk])
    return best_k, scores


def run_adaptation_strategy(
    proc: ProcessedElliptic,
    cb_params: dict[str, Any],
    strategy: str,
    threshold: float = 0.64,
    label_delay: int = 1,
    sliding_k: int = 12,
    periodic_interval: int = 3,
    recency_half_life: float = 6.0,
    step_psi_map: dict[int, float] | None = None,
    psi_trigger_threshold: float = 0.20,
    seed: int = 42,
) -> AdaptationResult:
    """Evaluate a drift adaptation strategy sequentially across steps `35..49`.

    Strictly causal: when predicting step `t`, ONLY labels from steps `<= t - label_delay`
    are ever observed (`label_delay >= 1`).
    """
    if label_delay < 1:
        raise ValueError("label_delay must be >= 1.")

    raw_x, _ = proc.select_features("full")
    is_lab = (proc.labels == 0) | (proc.labels == 1)
    eval_steps = list(range(35, 50))

    # Initial fit on steps 1..34 (shared starting point at t=35)
    init_tr_all = (proc.time_steps >= 1) & (proc.time_steps <= 34)
    init_tr_lab = init_tr_all & is_lab
    sx_init, scaler_curr = fit_scale_features(raw_x, init_tr_all)
    t0 = time.perf_counter()
    model_curr = _fit_catboost(sx_init[init_tr_lab], proc.labels[init_tr_lab], cb_params, seed=seed)
    total_sec = time.perf_counter() - t0

    n_retrains = 0
    retrain_steps: list[int] = []
    probs_all: list[np.ndarray] = []
    ys_all: list[np.ndarray] = []
    steps_all: list[np.ndarray] = []

    desc_map = {
        "static_1_34": "Static CatBoost trained once on steps 1–34 (0 retrainings).",
        "expanding_periodic": f"Expanding window [1..t-{label_delay}] retrained every {periodic_interval} steps.",
        "expanding_every_step": f"Expanding window [1..t-{label_delay}] retrained at every step.",
        "sliding_window": f"Sliding window of last k={sliding_k} steps [t-{sliding_k}..t-{label_delay}].",
        "recency_weighted": f"Expanding window [1..t-{label_delay}] with exponential recency decay (half-life={recency_half_life}).",
        "drift_triggered_psi": f"Retrains on recency-weighted window only when incoming unlabelled PSI > {psi_trigger_threshold:.2f}.",
    }

    for idx_t, t in enumerate(eval_steps):
        tr_end = t - label_delay
        assert tr_end < t, "Causal violation: training end must precede eval step t."

        should_retrain = False
        tr_start = 1
        use_recency = False

        if strategy == "static_1_34":
            should_retrain = False
        elif strategy == "expanding_periodic":
            should_retrain = idx_t > 0 and (idx_t % periodic_interval == 0)
            tr_start = 1
        elif strategy == "expanding_every_step":
            should_retrain = idx_t > 0
            tr_start = 1
        elif strategy == "sliding_window":
            should_retrain = True  # every step slides window forward
            tr_start = max(1, tr_end - sliding_k + 1)
        elif strategy == "recency_weighted":
            should_retrain = True
            tr_start = 1
            use_recency = True
        elif strategy == "drift_triggered_psi":
            curr_psi = (step_psi_map or {}).get(t, 0.0)
            should_retrain = idx_t > 0 and curr_psi >= psi_trigger_threshold
            tr_start = max(1, tr_end - sliding_k + 1)
            use_recency = True
        else:
            raise ValueError(f"Unknown adaptation strategy: {strategy}")

        if should_retrain:
            tr_all = (proc.time_steps >= tr_start) & (proc.time_steps <= tr_end)
            tr_lab = tr_all & is_lab
            sx_tr, scaler_curr = fit_scale_features(raw_x, tr_all)
            sw: np.ndarray | None = None
            if use_recency:
                age = (tr_end - proc.time_steps[tr_lab]).astype(np.float64)
                decay = np.log(2.0) / max(1.0, recency_half_life)
                sw = np.exp(-decay * age)
                sw = sw / np.mean(sw)

            t_fit0 = time.perf_counter()
            model_curr = _fit_catboost(
                sx_tr[tr_lab], proc.labels[tr_lab], cb_params, seed=seed, sample_weight=sw
            )
            total_sec += time.perf_counter() - t_fit0
            n_retrains += 1
            retrain_steps.append(t)

        # Evaluate strictly on step t using scaler_curr fit on training window <= t-1
        ev_lab = (proc.time_steps == t) & is_lab
        x_ev = scaler_curr.transform(raw_x[ev_lab]).astype(np.float32, copy=False)
        p_t = np.asarray(model_curr.predict_proba(x_ev)[:, 1], dtype=np.float64)

        probs_all.append(p_t)
        ys_all.append(proc.labels[ev_lab])
        steps_all.append(proc.time_steps[ev_lab])

    probs_cat = np.concatenate(probs_all)
    ys_cat = np.concatenate(ys_all)
    steps_cat = np.concatenate(steps_all)

    overall = compute_binary_metrics(ys_cat, probs_cat, threshold=threshold)
    per_step = compute_per_timestep_metrics(steps_cat, ys_cat, probs_cat, threshold=threshold)
    pre_pr = float(np.mean([r["pr_auc"] for r in per_step if r["time_step"] <= 42]))
    post_pr = float(np.mean([r["pr_auc"] for r in per_step if r["time_step"] >= 43]))
    post_f1 = float(np.mean([r["illicit_f1"] for r in per_step if r["time_step"] >= 43]))

    return AdaptationResult(
        strategy=strategy,
        description=desc_map[strategy],
        n_retrains=n_retrains,
        total_train_seconds=total_sec,
        retrain_steps=retrain_steps,
        overall_metrics=overall,
        pre_shutdown_pr_auc=pre_pr,
        post_shutdown_pr_auc=post_pr,
        post_shutdown_f1=post_f1,
        per_step=per_step,
        probs_labelled=probs_cat,
    )
