"""Phase 7: Diagnose concept drift (PSI/KS/prior/embedding) and benchmark adaptation strategies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from chainwatch.data.graph import build_edge_index
from chainwatch.data.pipeline import load_processed
from chainwatch.drift.adaptation import (
    AdaptationResult,
    run_adaptation_strategy,
    tune_sliding_window_k_on_validation,
)
from chainwatch.drift.diagnostics import compute_embedding_drift, compute_feature_group_drift
from chainwatch.models.gnn_scratch import ScratchGCN
from chainwatch.training.gnn_trainer import extract_gnn_embeddings
from chainwatch.utils.config import get_project_root
from chainwatch.utils.logging import get_logger


def plot_drift_diagnosis(
    diag_df: pd.DataFrame,
    per_step_models: dict[str, list[dict[str, Any]]],
    out_path: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    steps = diag_df["time_step"].to_numpy()

    # Panel A: Per-step PR-AUC across top static models
    ax = axes[0, 0]
    model_styles = [
        ("catboost", "CatBoost (Winner)", "#111827", "-"),
        ("ensemble_diverse", "Diverse Ensemble", "#2A7F8E", "--"),
        ("hybrid_sage_xgb", "Hybrid SAGE+XGB", "#2563EB", "-."),
        ("scratch_gcn", "ScratchGCN", "#D97724", "-"),
        ("temporal_evolve_gcn_gru", "EvolveGCN-GRU", "#D94F3D", ":"),
    ]
    for m_key, label, color, ls in model_styles:
        if m_key in per_step_models:
            rows = per_step_models[m_key]
            ax.plot(
                [r["time_step"] for r in rows],
                [r["pr_auc"] for r in rows],
                marker="o",
                markersize=3.8,
                label=label,
                color=color,
                linestyle=ls,
                linewidth=1.8,
            )
    ax.axvspan(42.5, 49.5, color="#D94F3D", alpha=0.10, label="Shutdown Regime (43–49)")
    ax.set_title("A. Static Model Collapse Across Test Steps (PR-AUC)", fontweight="bold")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="lower left")

    # Panel B: Feature Drift (PSI) - Local vs Aggregated
    ax = axes[0, 1]
    ax.plot(steps, diag_df["local_mean_psi"], marker="o", label="Local Features Mean PSI (93)", color="#D94F3D", linewidth=1.9)
    ax.plot(steps, diag_df["agg_mean_psi"], marker="s", label="Aggregated Features Mean PSI (72)", color="#2A7F8E", linewidth=1.9)
    ax.axhline(0.20, color="#64748B", linestyle="--", linewidth=1.1, label="PSI Trigger (0.20)")
    ax.axvspan(42.5, 49.5, color="#D94F3D", alpha=0.10)
    ax.set_title("B. Covariate Shift: Mean PSI vs Train (1–34)", fontweight="bold")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Mean PSI")
    ax.legend(fontsize=8.5)

    # Panel C: Feature Drift (KS) + GNN Embedding Drift
    ax = axes[1, 0]
    ax.plot(steps, diag_df["local_mean_ks"], marker="o", label="Local Mean KS", color="#D94F3D", linewidth=1.8)
    ax.plot(steps, diag_df["agg_mean_ks"], marker="s", label="Aggregated Mean KS", color="#2A7F8E", linewidth=1.8)
    ax.plot(steps, diag_df["embedding_mean_ks"], marker="^", label="ScratchGCN Embedding Mean KS", color="#D97724", linewidth=2.0)
    ax.axvspan(42.5, 49.5, color="#D94F3D", alpha=0.10)
    ax.set_title("C. Feature & GNN Embedding Drift (KS Statistic)", fontweight="bold")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Mean Two-Sample KS Statistic")
    ax.legend(fontsize=8.5)

    # Panel D: Label-Prior Drift vs Static CatBoost Recall
    ax = axes[1, 1]
    ax.bar(steps, diag_df["illicit_rate_labelled"] * 100.0, color="#94A3B8", alpha=0.55, label="Empirical Illicit % (Labelled)")
    ax.axhline(11.58, color="#475569", linestyle="--", linewidth=1.1, label="Train Prior (11.58%)")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Illicit Rate Among Labelled (%)", color="#334155")
    ax.axvspan(42.5, 49.5, color="#D94F3D", alpha=0.10)

    ax2 = ax.twinx()
    if "catboost" in per_step_models:
        cb_rows = per_step_models["catboost"]
        ax2.plot(
            [r["time_step"] for r in cb_rows],
            [r["recall"] for r in cb_rows],
            marker="o",
            color="#D94F3D",
            linewidth=2.0,
            label="Static CatBoost Recall",
        )
        ax2.plot(
            [r["time_step"] for r in cb_rows],
            [r["illicit_f1"] for r in cb_rows],
            marker="s",
            color="#111827",
            linewidth=1.8,
            linestyle="--",
            label="Static CatBoost F1",
        )
    ax2.set_ylabel("Static CatBoost Recall / F1")
    ax2.set_ylim(0, 1.05)
    ax2.grid(False)
    ax.set_title("D. Label-Prior Collapse vs Detection Recall", fontweight="bold")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_drift_adaptation(results: list[AdaptationResult], out_path: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    colors = {
        "static_1_34": "#64748B",
        "expanding_periodic": "#2A7F8E",
        "expanding_every_step": "#1E3A5F",
        "sliding_window": "#D97724",
        "recency_weighted": "#2563EB",
        "drift_triggered_psi": "#D94F3D",
    }

    # Left: Per-step PR-AUC across 35-49
    for r in results:
        ax_steps = [row["time_step"] for row in r.per_step]
        ax_vals = [row["pr_auc"] for row in r.per_step]
        lw = 2.4 if r.strategy in {"static_1_34", "drift_triggered_psi", "recency_weighted"} else 1.6
        axes[0].plot(
            ax_steps,
            ax_vals,
            marker="o",
            markersize=4,
            linewidth=lw,
            label=f"{r.strategy} (post43={r.post_shutdown_pr_auc:.3f})",
            color=colors.get(r.strategy, "#334155"),
        )
    axes[0].axvspan(42.5, 49.5, color="#D94F3D", alpha=0.09, label="Shutdown (43–49)")
    axes[0].set_title("Per-Step PR-AUC: Static vs Adaptive CatBoost (Delay = 1 Step)", fontweight="bold")
    axes[0].set_xlabel("Time Step")
    axes[0].set_ylabel("PR-AUC")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8, loc="lower left")

    # Right: Cost vs Performance Trade-off (Train Compute Seconds vs Overall & Post-43 PR-AUC)
    for r in results:
        c = colors.get(r.strategy, "#334155")
        axes[1].scatter(
            r.total_train_seconds,
            r.overall_metrics["pr_auc"],
            s=110 + 18 * r.n_retrains,
            color=c,
            alpha=0.9,
            edgecolors="#0F172A",
            linewidth=1.0,
        )
        axes[1].annotate(
            f"{r.strategy}\n({r.n_retrains} retrains, post43={r.post_shutdown_pr_auc:.3f})",
            (r.total_train_seconds, r.overall_metrics["pr_auc"]),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=8,
        )
    axes[1].set_title("Compute Cost vs Test PR-AUC Trade-Off", fontweight="bold")
    axes[1].set_xlabel("Total Training Compute Time Across Steps 35–49 (seconds)")
    axes[1].set_ylabel("Overall Test PR-AUC (Steps 35–49)")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    logger = get_logger("chainwatch.drift")
    root = get_project_root()
    drift_dir = root / "results" / "drift"
    drift_dir.mkdir(parents=True, exist_ok=True)

    proc = load_processed(root / "data" / "processed" / "elliptic_processed.npz")
    lb_details = json.loads((root / "results" / "leaderboard_details.json").read_text(encoding="utf-8"))
    best_params = json.loads((root / "results" / "tuning" / "best_params.json").read_text(encoding="utf-8"))

    # 1. Feature Drift (PSI & KS for Local vs Aggregated) + Label Prior Drift
    x_local, local_names = proc.select_features("local")
    x_agg, agg_names = proc.select_features("agg")
    x_full, all_names = proc.select_features("full")
    ref_mask = (proc.time_steps >= 1) & (proc.time_steps <= 34)

    # 2. GNN Embedding Drift using saved tuned ScratchGCN seed-42 checkpoint
    ckpt = torch.load(root / "checkpoints" / "scratch_gcn_seed42.pt", map_location="cpu", weights_only=False)
    gcn_params = ckpt["params"]
    gcn_fg = gcn_params.get("feature_group", "local")
    gcn_scaler = joblib.load(root / "checkpoints" / f"scaler_primary_{gcn_fg}.joblib")
    gcn_raw, _ = proc.select_features(gcn_fg)
    gcn_scaled = gcn_scaler.transform(gcn_raw).astype(np.float32)

    gcn_model = ScratchGCN(
        in_channels=gcn_scaled.shape[1],
        hidden_channels=int(gcn_params["hidden_channels"]),
        num_layers=int(gcn_params["num_layers"]),
        dropout=float(gcn_params["dropout"]),
        norm="layer",
        residual=bool(gcn_params["residual"]),
        raw_skip=bool(gcn_params["raw_skip"]),
    )
    gcn_model.load_state_dict(ckpt["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gcn_model = gcn_model.to(device)

    all_edges_gcn = build_edge_index(
        proc.edge_index, proc.time_steps, allowed_steps=None, undirected=bool(gcn_params.get("undirected", True))
    )
    z_all = extract_gnn_embeddings(gcn_model, gcn_scaled, all_edges_gcn, device=device)
    z_ref = z_all[ref_mask]

    diag_rows: list[dict[str, Any]] = []
    step_psi_map: dict[int, float] = {}
    post43_psi_accum = np.zeros(x_full.shape[1], dtype=np.float64)
    n_post = 0

    for t in range(35, 50):
        t_mask = proc.time_steps == t
        t_lab = t_mask & ((proc.labels == 0) | (proc.labels == 1))
        n_lab = int(t_lab.sum())
        n_ill = int((proc.labels[t_lab] == 1).sum())

        d_loc = compute_feature_group_drift(x_local[ref_mask], x_local[t_mask])
        d_agg = compute_feature_group_drift(x_agg[ref_mask], x_agg[t_mask])
        d_emb = compute_embedding_drift(z_ref, z_all[t_mask])

        mean_all_psi = float(
            (d_loc["mean_psi"] * x_local.shape[1] + d_agg["mean_psi"] * x_agg.shape[1]) / x_full.shape[1]
        )
        step_psi_map[t] = mean_all_psi

        if t >= 43:
            post43_psi_accum += np.concatenate([d_loc["per_feature_psi"], d_agg["per_feature_psi"]])
            n_post += 1

        diag_rows.append(
            {
                "time_step": t,
                "n_nodes": int(t_mask.sum()),
                "n_labelled": n_lab,
                "n_illicit": n_ill,
                "illicit_rate_labelled": n_ill / max(1, n_lab),
                "all_mean_psi": mean_all_psi,
                "local_mean_psi": d_loc["mean_psi"],
                "local_max_psi": d_loc["max_psi"],
                "local_frac_psi_gt_025": d_loc["frac_psi_gt_025"],
                "local_mean_ks": d_loc["mean_ks"],
                "agg_mean_psi": d_agg["mean_psi"],
                "agg_max_psi": d_agg["max_psi"],
                "agg_frac_psi_gt_025": d_agg["frac_psi_gt_025"],
                "agg_mean_ks": d_agg["mean_ks"],
                **d_emb,
            }
        )
        logger.info(
            "Step %2d | illicit_rate=%.2f%% | PSI(loc=%.3f, agg=%.3f) | KS(loc=%.3f, emb=%.3f)",
            t,
            100.0 * n_ill / max(1, n_lab),
            d_loc["mean_psi"],
            d_agg["mean_psi"],
            d_loc["mean_ks"],
            d_emb["embedding_mean_ks"],
        )

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(drift_dir / "per_step_diagnostics.csv", index=False)

    # Top 12 most drifted features post-shutdown (steps 43-49)
    post43_psi_mean = post43_psi_accum / max(1, n_post)
    top_idx = np.argsort(post43_psi_mean)[::-1][:12]
    top_drifted_features = [
        {
            "feature": all_names[int(i)],
            "group": "local" if int(i) < len(local_names) else "agg",
            "post43_mean_psi": round(float(post43_psi_mean[int(i)]), 4),
        }
        for i in top_idx
    ]

    # 3. Tune sliding window k strictly on validation steps 30-34 (zero test tuning!)
    cb_params = best_params["catboost"]["params"]
    cb_thr = float(lb_details["val_thresholds"]["catboost"])
    best_k, val_k_scores = tune_sliding_window_k_on_validation(
        proc, cb_params, candidate_ks=[8, 12, 18, 24], label_delay=1, seed=42
    )
    logger.info("Validation-selected sliding window k=%d | val scores=%s", best_k, val_k_scores)

    # 4. Run static + 5 adaptation strategies strictly with label_delay=1
    # Trigger PSI threshold: median+1 std of pre-test/early PSI = 0.20 (standard industry PSI alert)
    strategies = [
        "static_1_34",
        "expanding_periodic",
        "expanding_every_step",
        "sliding_window",
        "recency_weighted",
        "drift_triggered_psi",
    ]
    adapt_results: list[AdaptationResult] = []
    for strat in strategies:
        res = run_adaptation_strategy(
            proc=proc,
            cb_params=cb_params,
            strategy=strat,
            threshold=cb_thr,
            label_delay=1,
            sliding_k=best_k,
            periodic_interval=3,
            recency_half_life=6.0,
            step_psi_map=step_psi_map,
            psi_trigger_threshold=0.20,
            seed=42,
        )
        adapt_results.append(res)
        logger.info(
            "Strategy %-22s | retrains=%2d | time=%5.1fs | PR-AUC=%.4f | F1=%.4f | pre43=%.4f | post43=%.4f (F1=%.4f)",
            res.strategy,
            res.n_retrains,
            res.total_train_seconds,
            res.overall_metrics["pr_auc"],
            res.overall_metrics["illicit_f1"],
            res.pre_shutdown_pr_auc,
            res.post_shutdown_pr_auc,
            res.post_shutdown_f1,
        )

    summary_rows = [
        {
            "strategy": r.strategy,
            "description": r.description,
            "label_delay": 1,
            "n_retrains": r.n_retrains,
            "retrain_steps": ",".join(str(s) for s in r.retrain_steps),
            "total_train_seconds": round(r.total_train_seconds, 2),
            "overall_pr_auc": r.overall_metrics["pr_auc"],
            "overall_illicit_f1": r.overall_metrics["illicit_f1"],
            "overall_precision": r.overall_metrics["precision"],
            "overall_recall": r.overall_metrics["recall"],
            "overall_mcc": r.overall_metrics["mcc"],
            "overall_ece": r.overall_metrics["ece"],
            "pre_shutdown_pr_auc_mean": r.pre_shutdown_pr_auc,
            "post_shutdown_pr_auc_mean": r.post_shutdown_pr_auc,
            "post_shutdown_f1_mean": r.post_shutdown_f1,
        }
        for r in adapt_results
    ]
    pd.DataFrame(summary_rows).to_csv(drift_dir / "adaptation_summary.csv", index=False)

    per_step_adapt_rows = [
        {"strategy": r.strategy, **row}
        for r in adapt_results
        for row in r.per_step
    ]
    pd.DataFrame(per_step_adapt_rows).to_csv(drift_dir / "adaptation_per_step.csv", index=False)

    drift_payload = {
        "label_delay_steps": 1,
        "shutdown_start_step": 43,
        "sliding_window_val_scores": {str(k): round(v, 5) for k, v in val_k_scores.items()},
        "selected_sliding_k": best_k,
        "psi_trigger_threshold": 0.20,
        "top_drifted_features_post43": top_drifted_features,
        "per_step_diagnostics": diag_rows,
        "adaptation_summary": summary_rows,
        "adaptation_per_step": {r.strategy: r.per_step for r in adapt_results},
    }
    (drift_dir / "drift_summary.json").write_text(json.dumps(drift_payload, indent=2), encoding="utf-8")

    plot_drift_diagnosis(diag_df, lb_details["per_step_metrics"], root / "results" / "figures" / "drift_diagnosis.png")
    plot_drift_adaptation(adapt_results, root / "results" / "figures" / "drift_adaptation.png")
    logger.info("Saved Phase 7 drift diagnostics, adaptation tables, JSON, and 2 figures.")


if __name__ == "__main__":
    main()
