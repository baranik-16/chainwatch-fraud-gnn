"""Phase 6: Run Optuna tuning (equal budget across 10 models), 5-seed retrain, ensemble & selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import optuna
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from chainwatch.data.pipeline import load_processed
from chainwatch.training.metrics import (
    bootstrap_metric_cis,
    compute_binary_metrics,
    compute_ece,
    compute_per_timestep_metrics,
    paired_bootstrap_test,
    select_best_f1_threshold,
)
from chainwatch.training.tracking import mlflow_run
from chainwatch.tuning.optuna_runner import (
    PreparedDataCache,
    fit_and_predict_model,
    run_optuna_study,
)
from chainwatch.utils.config import get_project_root, load_config, save_config
from chainwatch.utils.logging import get_logger

MODEL_FAMILY = {
    "random_forest": "classical",
    "xgboost": "classical",
    "lightgbm": "classical",
    "catboost": "classical",
    "mlp": "classical_nn",
    "scratch_gcn": "gnn_scratch",
    "scratch_gat": "gnn_scratch",
    "scratch_sage": "gnn_scratch",
    "hybrid_sage_xgb": "hybrid",
    "temporal_evolve_gcn_gru": "temporal_gnn",
    "ensemble_diverse": "ensemble",
}


def fit_validation_ensemble_weights(
    y_val: np.ndarray,
    val_probs_dict: dict[str, np.ndarray],
    candidate_names: list[str],
) -> dict[str, float]:
    """Optimize simplex blending weights strictly on validation (30-34) via log-loss + PR-AUC tie-break.

    Using strictly proper validation log-loss avoids overfitting degenerate step-function PR-AUC ties
    while ensuring well-calibrated ensemble probabilities.
    """
    p_mat = np.column_stack([np.clip(val_probs_dict[n], 1e-6, 1 - 1e-6) for n in candidate_names])
    y = y_val.astype(np.float64)
    k = len(candidate_names)

    def nll(w: np.ndarray) -> float:
        blend = np.clip(p_mat @ w, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(blend) + (1.0 - y) * np.log(1.0 - blend)))

    res = minimize(
        nll,
        x0=np.ones(k) / k,
        method="SLSQP",
        bounds=[(0.05, 1.0)] * k,  # enforce >=5% diversity contribution from each selected family
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    w_opt = res.x / np.sum(res.x)
    return {name: round(float(w), 4) for name, w in zip(candidate_names, w_opt, strict=True)}


def plot_optuna_summaries(
    studies: dict[str, optuna.Study],
    out_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Optimization history grid
    names = list(studies.keys())
    ncols = 5
    nrows = (len(names) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(17, 3.4 * nrows), sharey=False)
    axes_flat = np.ravel(axes)
    for ax, name in zip(axes_flat, names, strict=False):
        st = studies[name]
        vals = [
            t.value for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
        ]
        if vals:
            best_so_far = np.maximum.accumulate(vals)
            ax.scatter(range(1, len(vals) + 1), vals, s=16, alpha=0.55, color="#64748B", label="Trial")
            ax.plot(range(1, len(vals) + 1), best_so_far, color="#D94F3D", linewidth=1.8, label="Best")
            ax.set_title(f"{name}\n(best={max(vals):.4f})", fontsize=9.5, fontweight="bold")
        else:
            ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("Completed Trial", fontsize=8)
        ax.set_ylabel("Val PR-AUC", fontsize=8)
    for ax in axes_flat[len(names) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "optuna_history.png", dpi=170)
    plt.close(fig)

    # 2. Hyperparameter importances for 4 representative models
    rep_models = [m for m in ["xgboost", "catboost", "scratch_sage", "hybrid_sage_xgb"] if m in studies]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, name in zip(np.ravel(axes), rep_models, strict=False):
        st = studies[name]
        try:
            imp = optuna.importance.get_param_importances(st)
            top = list(imp.items())[:8][::-1]
            ax.barh([k for k, _ in top], [v for _, v in top], color="#2A7F8E")
            ax.set_title(f"Param Importance: {name}", fontweight="bold")
            ax.set_xlabel("fANOVA Importance")
        except Exception:
            ax.set_title(f"{name} (insufficient variance)")
    fig.tight_layout()
    fig.savefig(out_dir / "optuna_importance.png", dpi=170)
    plt.close(fig)


def plot_leaderboard_and_curves(
    lb_df: pd.DataFrame,
    y_test: np.ndarray,
    test_probs_mean: dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Forest plot of Final Leaderboard with 95% CIs
    df_s = lb_df.sort_values("pr_auc_mean", ascending=True)
    fam_palette = {
        "ensemble": "#111827",
        "classical": "#2A7F8E",
        "classical_nn": "#7C8798",
        "hybrid": "#2563EB",
        "gnn_scratch": "#D97724",
        "temporal_gnn": "#D94F3D",
    }
    colors = [fam_palette.get(f, "#475569") for f in df_s["family"]]
    y_pos = np.arange(len(df_s))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    for ax, metric, title in [
        (axes[0], "pr_auc", "Final Test PR-AUC (95% Bootstrap CI)"),
        (axes[1], "illicit_f1", "Final Test Illicit F1 (95% Bootstrap CI)"),
    ]:
        pts = df_s[f"{metric}_point"].to_numpy()
        lo = np.maximum(0.0, pts - df_s[f"{metric}_ci_low"].to_numpy())
        hi = np.maximum(0.0, df_s[f"{metric}_ci_high"].to_numpy() - pts)
        ax.barh(y_pos, pts, color=colors, alpha=0.88)
        ax.errorbar(pts, y_pos, xerr=[lo, hi], fmt="none", ecolor="#0F172A", capsize=3, linewidth=1.2)
        for i, val in enumerate(pts):
            ax.text(val + hi[i] + 0.012, i, f"{val:.4f}", va="center", fontsize=8.5, fontweight="bold")
        ax.set_xlim(0.0, 1.05)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(metric.replace("_", " ").upper())

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_s["model"], fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_dir / "leaderboard_final.png", dpi=180)
    plt.close(fig)

    # 2. PR curves & Reliability diagrams for top 5 models
    top5 = lb_df.sort_values("pr_auc_point", ascending=False)["model"].head(5).tolist()
    curve_colors = ["#111827", "#2A7F8E", "#D97724", "#2563EB", "#D94F3D"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    for name, c in zip(top5, curve_colors, strict=False):
        probs = test_probs_mean[name]
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        axes[0].plot(rec, prec, label=f"{name} (AP={ap:.4f})", color=c, linewidth=1.9)

        ece, bins = compute_ece(y_test, probs, n_bins=10)
        xs = [b["avg_confidence"] for b in bins if b["count"] > 0]
        ys = [b["empirical_positive_rate"] for b in bins if b["count"] > 0]
        axes[1].plot(xs, ys, marker="o", markersize=4.5, label=f"{name} (ECE={ece:.4f})", color=c, linewidth=1.7)

    axes[0].axhline(float(np.mean(y_test)), color="#94A3B8", linestyle="--", linewidth=1.0, label="Test Prior (6.5%)")
    axes[0].set_title("Precision-Recall Curves (Top 5 Models, Test 35–49)", fontweight="bold")
    axes[0].set_xlabel("Recall (Illicit)")
    axes[0].set_ylabel("Precision (Illicit)")
    axes[0].legend(loc="lower left", fontsize=8.5)

    axes[1].plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.1, label="Perfect Calibration")
    axes[1].set_title("Calibration Reliability Diagram (Top 5 Models)", fontweight="bold")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Empirical Illicit Frequency")
    axes[1].legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "calibration_pr_curves.png", dpi=180)
    plt.close(fig)


def main() -> None:
    logger = get_logger("chainwatch.tuning")
    root = get_project_root()
    cfg = load_config(root / "configs" / "tuning.yaml", base_config_path=root / "configs" / "base.yaml")
    save_config(cfg, root / "results" / "tuning" / "tuning_config_used.yaml")

    proc = load_processed(root / "data" / "processed" / "elliptic_processed.npz")
    cache = PreparedDataCache.build(proc)
    logger.info("Prepared tuning cache on device: %s | budget=%d trials/model", cache.device, cfg["n_trials"])

    storage_url = f"sqlite:///{(root / 'optuna_studies.db').as_posix()}"
    models: list[str] = list(cfg["models"])
    n_trials = int(cfg["n_trials"])
    optuna_seed = int(cfg["optuna_seed"])
    eval_seeds: list[int] = list(cfg["eval_seeds"])

    studies: dict[str, optuna.Study] = {}
    best_params_all: dict[str, Any] = {}

    # Stage 1: Equal-budget Optuna tuning strictly on train 1-29 -> val 30-34
    for m_name in models:
        logger.info("Tuning %-25s (%d trials, TPE + MedianPruner) ...", m_name, n_trials)
        st = run_optuna_study(
            model_name=m_name,
            cache=cache,
            storage_url=storage_url,
            n_trials=n_trials,
            seed=optuna_seed,
        )
        studies[m_name] = st
        best_trial = st.best_trial
        best_params_all[m_name] = {
            "best_val_pr_auc": float(best_trial.value),
            "best_epoch": int(best_trial.user_attrs.get("best_epoch", 80)),
            "n_trials_total": len(st.trials),
            "n_trials_complete": len([t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]),
            "n_trials_pruned": len([t for t in st.trials if t.state == optuna.trial.TrialState.PRUNED]),
            "params": dict(best_trial.params),
        }
        logger.info(
            "  -> %-25s best val PR-AUC = %.4f | params = %s",
            m_name,
            best_trial.value,
            best_trial.params,
        )

    tuning_dir = root / "results" / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    (tuning_dir / "best_params.json").write_text(json.dumps(best_params_all, indent=2), encoding="utf-8")
    plot_optuna_summaries(studies, tuning_dir)

    # Stage 2: Fit each winning config on 1-29 (for val blend weights & thresholds) AND 5-seed retrain on 1-34 -> test 35-49
    val_probs_by_model: dict[str, np.ndarray] = {}
    val_thresholds: dict[str, float] = {}
    test_probs_mean: dict[str, np.ndarray] = {}
    test_probs_all_eval_mean: dict[str, np.ndarray] = {}
    leaderboard_rows: list[dict[str, Any]] = []
    per_step_all: dict[str, list[dict[str, Any]]] = {}

    ckpt_dir = root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    y_val = proc.labels[cache.tune_split.eval_labelled_mask]
    y_test = proc.labels[cache.primary_split.eval_labelled_mask]
    test_steps_labelled = proc.time_steps[cache.primary_split.eval_labelled_mask]

    for m_name in models:
        bp = best_params_all[m_name]["params"]
        best_ep = best_params_all[m_name]["best_epoch"]

        # Validation probabilities (train 1-29 -> val 30-34) for threshold & ensemble fitting
        val_seed_probs = []
        val_epochs = []
        for s in eval_seeds[:3]:
            rv = fit_and_predict_model(m_name, bp, cache, split_mode="tune", seed=s)
            val_seed_probs.append(rv["probs_labelled"])
            if rv["best_epoch"] > 0:
                val_epochs.append(rv["best_epoch"])
        p_val_mean = np.mean(val_seed_probs, axis=0)
        val_probs_by_model[m_name] = p_val_mean
        val_thr = select_best_f1_threshold(y_val, p_val_mean)
        val_thresholds[m_name] = val_thr

        # Final 5-seed retrain on 1-34 -> evaluate ONCE on 35-49
        final_ep = int(round(float(np.median(val_epochs)))) if val_epochs else best_ep
        seed_metrics: list[dict[str, float]] = []
        seed_test_probs: list[np.ndarray] = []
        seed_all_eval_probs: list[np.ndarray] = []
        train_secs: list[float] = []
        infer_ms_list: list[float] = []

        for idx_s, s in enumerate(eval_seeds):
            rt = fit_and_predict_model(
                m_name,
                bp,
                cache,
                split_mode="primary",
                seed=s,
                fixed_epochs=final_ep,
                return_all_eval_nodes=True,
            )
            p_te = rt["probs_labelled"]
            seed_test_probs.append(p_te)
            seed_all_eval_probs.append(rt["probs_all_eval"])
            train_secs.append(rt["train_seconds"])
            infer_ms_list.append(rt["infer_ms_per_10k"])
            seed_metrics.append(compute_binary_metrics(y_test, p_te, threshold=val_thr))

            # Save seed-42 checkpoint for downstream SHAP / GNNExplainer / Live Inference API
            if idx_s == 0:
                if m_name in {"random_forest", "xgboost", "lightgbm", "catboost"}:
                    joblib.dump(rt["model"], ckpt_dir / f"{m_name}_seed42.joblib")
                elif m_name in {"scratch_gcn", "scratch_gat", "scratch_sage", "temporal_evolve_gcn_gru"}:
                    torch.save(
                        {"state_dict": rt["model"].state_dict(), "params": bp},
                        ckpt_dir / f"{m_name}_seed42.pt",
                    )

        p_mean = np.mean(seed_test_probs, axis=0)
        p_all_eval = np.mean(seed_all_eval_probs, axis=0)
        test_probs_mean[m_name] = p_mean
        test_probs_all_eval_mean[m_name] = p_all_eval

        cis = bootstrap_metric_cis(
            y_test, p_mean, threshold=val_thr, n_bootstrap=int(cfg["bootstrap_samples"]), seed=42
        )
        per_step = compute_per_timestep_metrics(test_steps_labelled, y_test, p_mean, threshold=val_thr)
        per_step_all[m_name] = per_step
        post_shutdown_prs = [r["pr_auc"] for r in per_step if r["time_step"] >= 43]
        pre_shutdown_prs = [r["pr_auc"] for r in per_step if r["time_step"] <= 42]

        ece_val, _ = compute_ece(y_test, p_mean, n_bins=10)
        row = {
            "model": m_name,
            "family": MODEL_FAMILY[m_name],
            "val_pr_auc": float(average_precision_score(y_val, p_val_mean)),
            "val_threshold": round(val_thr, 4),
            "pr_auc_mean": float(np.mean([m["pr_auc"] for m in seed_metrics])),
            "pr_auc_std": float(np.std([m["pr_auc"] for m in seed_metrics])),
            "pr_auc_point": cis["pr_auc"]["point"],
            "pr_auc_ci_low": cis["pr_auc"]["ci_low"],
            "pr_auc_ci_high": cis["pr_auc"]["ci_high"],
            "illicit_f1_mean": float(np.mean([m["illicit_f1"] for m in seed_metrics])),
            "illicit_f1_std": float(np.std([m["illicit_f1"] for m in seed_metrics])),
            "illicit_f1_point": cis["illicit_f1"]["point"],
            "illicit_f1_ci_low": cis["illicit_f1"]["ci_low"],
            "illicit_f1_ci_high": cis["illicit_f1"]["ci_high"],
            "precision_point": cis["precision"]["point"],
            "recall_point": cis["recall"]["point"],
            "mcc_point": cis["mcc"]["point"],
            "roc_auc_point": cis["roc_auc"]["point"],
            "ece": ece_val,
            "pre_shutdown_pr_auc_mean": float(np.mean(pre_shutdown_prs)),
            "post_shutdown_pr_auc_mean": float(np.mean(post_shutdown_prs)),
            "per_step_pr_auc_std": float(np.std([r["pr_auc"] for r in per_step])),
            "train_seconds": float(np.mean(train_secs)),
            "infer_ms_per_10k": float(np.mean(infer_ms_list)),
        }
        leaderboard_rows.append(row)
        logger.info(
            "[FINAL 5-seed] %-25s | PR-AUC=%.4f [%.4f, %.4f] | F1=%.4f | ECE=%.4f | post43=%.4f",
            m_name,
            row["pr_auc_point"],
            row["pr_auc_ci_low"],
            row["pr_auc_ci_high"],
            row["illicit_f1_point"],
            row["ece"],
            row["post_shutdown_pr_auc_mean"],
        )

        with mlflow_run(
            experiment_name=cfg["experiment_name"],
            run_name=f"final_{m_name}",
            params={"model": m_name, "family": row["family"], **bp},
        ) as mlf:
            mlf.log_metrics(
                {
                    "val_pr_auc": row["val_pr_auc"],
                    "test_pr_auc": row["pr_auc_point"],
                    "test_f1": row["illicit_f1_point"],
                    "test_ece": row["ece"],
                    "post_shutdown_pr_auc": row["post_shutdown_pr_auc_mean"],
                }
            )

    # Stage 3: Build diverse validation-fit ensemble (top 2 classical + best hybrid/graph)
    classical_ranked = sorted(
        [r for r in leaderboard_rows if r["family"] == "classical"],
        key=lambda r: r["val_pr_auc"],
        reverse=True,
    )
    graph_ranked = sorted(
        [r for r in leaderboard_rows if r["family"] in {"hybrid", "gnn_scratch", "temporal_gnn"}],
        key=lambda r: r["val_pr_auc"],
        reverse=True,
    )
    # Pick top 3 diverse models strictly by validation PR-AUC (zero test peeking!)
    ens_members = [classical_ranked[0]["model"], classical_ranked[1]["model"], graph_ranked[0]["model"]]
    if len(classical_ranked) >= 3:
        ens_members.insert(2, classical_ranked[2]["model"])

    ens_weights = fit_validation_ensemble_weights(y_val, val_probs_by_model, ens_members)
    logger.info("Validation-fit Diverse Ensemble weights: %s", ens_weights)

    ens_val_probs = sum(ens_weights[m] * val_probs_by_model[m] for m in ens_members)
    ens_thr = select_best_f1_threshold(y_val, ens_val_probs)
    ens_test_probs = sum(ens_weights[m] * test_probs_mean[m] for m in ens_members)
    ens_all_eval_probs = sum(ens_weights[m] * test_probs_all_eval_mean[m] for m in ens_members)

    test_probs_mean["ensemble_diverse"] = ens_test_probs
    test_probs_all_eval_mean["ensemble_diverse"] = ens_all_eval_probs

    ens_cis = bootstrap_metric_cis(
        y_test, ens_test_probs, threshold=ens_thr, n_bootstrap=int(cfg["bootstrap_samples"]), seed=42
    )
    ens_per_step = compute_per_timestep_metrics(test_steps_labelled, y_test, ens_test_probs, threshold=ens_thr)
    per_step_all["ensemble_diverse"] = ens_per_step
    ens_ece, _ = compute_ece(y_test, ens_test_probs, n_bins=10)

    ens_row = {
        "model": "ensemble_diverse",
        "family": "ensemble",
        "val_pr_auc": float(average_precision_score(y_val, ens_val_probs)),
        "val_threshold": round(ens_thr, 4),
        "pr_auc_mean": ens_cis["pr_auc"]["point"],
        "pr_auc_std": 0.0,
        "pr_auc_point": ens_cis["pr_auc"]["point"],
        "pr_auc_ci_low": ens_cis["pr_auc"]["ci_low"],
        "pr_auc_ci_high": ens_cis["pr_auc"]["ci_high"],
        "illicit_f1_mean": ens_cis["illicit_f1"]["point"],
        "illicit_f1_std": 0.0,
        "illicit_f1_point": ens_cis["illicit_f1"]["point"],
        "illicit_f1_ci_low": ens_cis["illicit_f1"]["ci_low"],
        "illicit_f1_ci_high": ens_cis["illicit_f1"]["ci_high"],
        "precision_point": ens_cis["precision"]["point"],
        "recall_point": ens_cis["recall"]["point"],
        "mcc_point": ens_cis["mcc"]["point"],
        "roc_auc_point": ens_cis["roc_auc"]["point"],
        "ece": ens_ece,
        "pre_shutdown_pr_auc_mean": float(np.mean([r["pr_auc"] for r in ens_per_step if r["time_step"] <= 42])),
        "post_shutdown_pr_auc_mean": float(np.mean([r["pr_auc"] for r in ens_per_step if r["time_step"] >= 43])),
        "per_step_pr_auc_std": float(np.std([r["pr_auc"] for r in ens_per_step])),
        "train_seconds": float(sum(r["train_seconds"] for r in leaderboard_rows if r["model"] in ens_members)),
        "infer_ms_per_10k": float(sum(r["infer_ms_per_10k"] for r in leaderboard_rows if r["model"] in ens_members)),
    }
    leaderboard_rows.append(ens_row)
    val_thresholds["ensemble_diverse"] = ens_thr

    lb_df = pd.DataFrame(leaderboard_rows).sort_values("pr_auc_point", ascending=False).reset_index(drop=True)
    lb_df.to_csv(root / "results" / "leaderboard.csv", index=False)

    # Save cached test predictions in data/processed/ (git-ignored) for Phase 7, 8, and 9!
    np.savez_compressed(
        root / "data" / "processed" / "phase6_test_predictions.npz",
        eval_all_tx_ids=proc.tx_ids[cache.primary_split.eval_all_mask],
        eval_all_time_steps=proc.time_steps[cache.primary_split.eval_all_mask],
        eval_all_labels=proc.labels[cache.primary_split.eval_all_mask],
        **{f"prob_{k}": v.astype(np.float32) for k, v in test_probs_all_eval_mean.items()},
    )
    joblib.dump(cache.scalers[("primary", "full")], ckpt_dir / "scaler_primary_full.joblib")
    joblib.dump(cache.scalers[("primary", "local")], ckpt_dir / "scaler_primary_local.joblib")

    # Stage 4: Paired bootstrap statistical tests among the top 3 models
    top3 = lb_df["model"].head(3).tolist()
    stat_tests: list[dict[str, Any]] = []
    for i in range(len(top3)):
        for j in range(i + 1, len(top3)):
            ma, mb = top3[i], top3[j]
            for metric in ("pr_auc", "illicit_f1"):
                res_t = paired_bootstrap_test(
                    y_test,
                    test_probs_mean[ma],
                    test_probs_mean[mb],
                    metric=metric,
                    threshold_a=val_thresholds[ma],
                    threshold_b=val_thresholds[mb],
                    n_bootstrap=int(cfg["bootstrap_samples"]),
                    seed=42,
                )
                stat_tests.append({"model_a": ma, "model_b": mb, **res_t})

    # Save structured leaderboard + per-step + statistical tests JSON
    summary_payload = {
        "n_trials_per_model": n_trials,
        "eval_seeds": eval_seeds,
        "ensemble_weights": ens_weights,
        "val_thresholds": val_thresholds,
        "leaderboard": lb_df.to_dict(orient="records"),
        "per_step_metrics": per_step_all,
        "paired_bootstrap_tests_top3": stat_tests,
    }
    (root / "results" / "leaderboard_details.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (root / "results" / "statistical_tests.json").write_text(
        json.dumps(stat_tests, indent=2), encoding="utf-8"
    )

    plot_leaderboard_and_curves(lb_df, y_test, test_probs_mean, root / "results" / "figures")
    logger.info("Phase 6 complete! Top 3 models by Test PR-AUC: %s", top3)


if __name__ == "__main__":
    main()
