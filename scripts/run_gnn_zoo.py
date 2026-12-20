"""Phase 5: Train 5-seed GNN zoo, PyG references, ablations, Hybrid GNN+XGB, and Temporal EvolveGCN-GRU."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from chainwatch.data.graph import build_edge_index
from chainwatch.data.pipeline import FeatureGroup, fit_scale_features, load_processed
from chainwatch.data.splits import get_primary_split, get_tuning_split
from chainwatch.models.gnn_pyg import PyGGAT, PyGGCN, PyGGraphSAGE
from chainwatch.models.gnn_scratch import ScratchGAT, ScratchGCN, ScratchGraphSAGE
from chainwatch.models.hybrid import HybridGNNXGBoost
from chainwatch.models.temporal import EvolveGCNGRU
from chainwatch.training.gnn_trainer import (
    GNNTrainConfig,
    build_temporal_snapshots,
    predict_gnn_proba,
    predict_temporal_gnn,
    train_full_graph_gnn,
    train_temporal_gnn,
)
from chainwatch.training.metrics import compute_binary_metrics
from chainwatch.training.tracking import mlflow_run
from chainwatch.utils.config import get_project_root, load_config, save_config
from chainwatch.utils.logging import get_logger

METRIC_COLS = [
    "pr_auc",
    "illicit_f1",
    "precision",
    "recall",
    "mcc",
    "roc_auc",
    "balanced_accuracy",
    "ece",
]


def instantiate_gnn(arch: str, in_channels: int, params: dict[str, Any]) -> torch.nn.Module:
    common = {
        "in_channels": in_channels,
        "hidden_channels": int(params["hidden_channels"]),
        "num_layers": int(params["num_layers"]),
        "dropout": float(params["dropout"]),
        "norm": str(params["norm"]),
        "residual": bool(params["residual"]),
        "raw_skip": bool(params["raw_skip"]),
    }
    if arch == "scratch_gcn":
        return ScratchGCN(**common)
    if arch == "scratch_gat":
        return ScratchGAT(
            **common,
            heads=int(params["heads"]),
            attn_dropout=float(params["attn_dropout"]),
        )
    if arch == "scratch_sage":
        return ScratchGraphSAGE(**common)
    if arch == "pyg_gcn":
        return PyGGCN(**common)
    if arch == "pyg_gat":
        return PyGGAT(
            **common,
            heads=int(params["heads"]),
            attn_dropout=float(params["attn_dropout"]),
        )
    if arch == "pyg_sage":
        return PyGGraphSAGE(**common)
    raise ValueError(f"Unknown GNN arch: {arch}")


def aggregate_runs(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    group_cols = ["split", "name", "family", "feature_group"]
    agg_dict: dict[str, list[str]] = {c: ["mean", "std"] for c in METRIC_COLS}
    agg_dict["train_seconds"] = ["mean"]
    agg_dict["best_epoch"] = ["mean"]
    out = df.groupby(group_cols, as_index=False).agg(agg_dict)
    out.columns = [
        "_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in out.columns
    ]
    for c in METRIC_COLS:
        out[f"{c}_std"] = out[f"{c}_std"].fillna(0.0)
    return out.sort_values(["split", "pr_auc_mean"], ascending=[True, False]).reset_index(drop=True)


def plot_training_curves(histories: dict[str, list[dict[str, float]]], out_path: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = {
        "scratch_gcn_full": "#2A7F8E",
        "scratch_gat_full": "#D97724",
        "scratch_sage_full": "#1E3A5F",
        "temporal_evolve_gcn_gru_full": "#D94F3D",
    }
    for name, hist in histories.items():
        if not hist:
            continue
        df_h = pd.DataFrame(hist)
        c = colors.get(name, "#475569")
        axes[0].plot(df_h["epoch"], df_h["train_loss"], label=name, color=c, linewidth=1.8)
        if "val_pr_auc" in df_h.columns:
            axes[1].plot(df_h["epoch"], df_h["val_pr_auc"], label=name, color=c, linewidth=1.8)

    axes[0].set_title("Training Loss (Steps 1–29, Seed 42)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted BCE Loss")
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Validation PR-AUC (Steps 30–34, Seed 42)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val PR-AUC")
    axes[1].set_ylim(0.5, 1.0)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_gnn_zoo_comparison(
    test_df: pd.DataFrame, out_path: Path, catboost_ref_pr_auc: float | None = None
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    df_sorted = test_df.sort_values("pr_auc_mean", ascending=True)
    family_colors = {
        "scratch_gnn": "#2A7F8E",
        "pyg_ref": "#64748B",
        "ablation": "#D97724",
        "hybrid": "#1E40AF",
        "temporal": "#D94F3D",
    }
    bar_colors = [family_colors.get(f, "#475569") for f in df_sorted["family"]]

    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), sharey=True)
    y_pos = np.arange(len(df_sorted))

    axes[0].barh(
        y_pos,
        df_sorted["pr_auc_mean"],
        xerr=df_sorted["pr_auc_std"],
        color=bar_colors,
        capsize=2.5,
        alpha=0.92,
    )
    if catboost_ref_pr_auc is not None:
        axes[0].axvline(
            catboost_ref_pr_auc,
            color="#111827",
            linestyle="--",
            linewidth=1.3,
            label=f"CatBoost Baseline ({catboost_ref_pr_auc:.4f})",
        )
        axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_sorted["name"], fontsize=9)
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xlabel("Test PR-AUC (Steps 35–49, 5-seed mean ± std)")
    axes[0].set_title("GNN Model Zoo: Test PR-AUC", fontweight="bold")

    axes[1].barh(
        y_pos,
        df_sorted["illicit_f1_mean"],
        xerr=df_sorted["illicit_f1_std"],
        color=bar_colors,
        capsize=2.5,
        alpha=0.92,
    )
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_xlabel("Test Illicit F1 (Steps 35–49, 5-seed mean ± std)")
    axes[1].set_title("GNN Model Zoo: Test Illicit F1", fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    logger = get_logger("chainwatch.gnn_zoo")
    root = get_project_root()
    cfg = load_config(root / "configs" / "gnn_zoo.yaml", base_config_path=root / "configs" / "base.yaml")
    save_config(cfg, root / "results" / "gnn_zoo_config_used.yaml")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Running Phase 5 GNN Zoo on device: %s", device)

    proc = load_processed(root / "data" / "processed" / "elliptic_processed.npz")
    tune_split = get_tuning_split(proc.time_steps, proc.labels)
    primary_split = get_primary_split(proc.time_steps, proc.labels)

    # Pre-scale feature matrices per split & feature group (fit strictly on train_all_mask)
    scaled_cache: dict[tuple[str, FeatureGroup], np.ndarray] = {}
    for split_name, sp in [("tune", tune_split), ("primary", primary_split)]:
        for fg in ("local", "full"):
            raw_x, _ = proc.select_features(fg)
            sx, _ = fit_scale_features(raw_x, sp.train_all_mask)
            scaled_cache[(split_name, fg)] = sx

    # Pre-build restricted edge_index tensors for directed & undirected
    edge_cache: dict[tuple[str, bool], torch.Tensor] = {}
    for undir in (True, False):
        edge_cache[("tune_tr", undir)] = build_edge_index(
            proc.edge_index, proc.time_steps, allowed_steps=set(range(1, 30)), undirected=undir
        )
        edge_cache[("tune_val", undir)] = build_edge_index(
            proc.edge_index, proc.time_steps, allowed_steps=set(range(30, 35)), undirected=undir
        )
        edge_cache[("prim_tr", undir)] = build_edge_index(
            proc.edge_index, proc.time_steps, allowed_steps=set(range(1, 35)), undirected=undir
        )
        edge_cache[("prim_te", undir)] = build_edge_index(
            proc.edge_index, proc.time_steps, allowed_steps=set(range(35, 50)), undirected=undir
        )

    seeds: list[int] = list(cfg["seeds"])
    defaults: dict[str, Any] = dict(cfg["defaults"])
    all_rows: list[dict[str, Any]] = []
    saved_histories: dict[str, list[dict[str, float]]] = {}

    # 1. Static GNN variants (from-scratch, PyG refs, ablations)
    for var in cfg["variants"]:
        params = {**defaults, **var}
        name: str = params["name"]
        arch: str = params["arch"]
        fg: FeatureGroup = params["feature_group"]
        undir: bool = bool(params["undirected"])

        if name in {"scratch_gcn_full", "scratch_gat_full", "scratch_sage_full"}:
            family = "scratch_gnn"
        elif arch.startswith("pyg_"):
            family = "pyg_ref"
        else:
            family = "ablation"

        x_tune = scaled_cache[("tune", fg)]
        x_prim = scaled_cache[("primary", fg)]

        best_epochs: list[int] = []
        val_prs: list[float] = []
        for seed in seeds:
            model = instantiate_gnn(arch, x_tune.shape[1], params)
            tr_cfg = GNNTrainConfig(
                lr=float(params["lr"]),
                weight_decay=float(params["weight_decay"]),
                epochs=int(params["epochs"]),
                patience=int(params["patience"]),
                loss_type=str(params["loss_type"]),
                seed=seed,
            )
            res = train_full_graph_gnn(
                model=model,
                x=x_tune,
                labels=proc.labels,
                train_edge_index=edge_cache[("tune_tr", undir)],
                train_labelled_mask=tune_split.train_labelled_mask,
                val_edge_index=edge_cache[("tune_val", undir)],
                val_labelled_mask=tune_split.eval_labelled_mask,
                config=tr_cfg,
                device=device,
            )
            probs = predict_gnn_proba(
                res.model, x_tune, edge_cache[("tune_val", undir)], tune_split.eval_labelled_mask
            )
            m = compute_binary_metrics(proc.labels[tune_split.eval_labelled_mask], probs)
            all_rows.append(
                {
                    "split": "val",
                    "name": name,
                    "family": family,
                    "feature_group": fg,
                    "seed": seed,
                    "best_epoch": res.best_epoch,
                    "train_seconds": res.train_seconds,
                    **m,
                }
            )
            best_epochs.append(res.best_epoch)
            val_prs.append(m["pr_auc"])
            if seed == seeds[0] and name in {"scratch_gcn_full", "scratch_gat_full", "scratch_sage_full"}:
                saved_histories[name] = res.history

        # Retrain on 1-34 for median best epoch (zero peeking at test!) and evaluate once on 35-49
        final_epochs = max(25, int(round(float(np.median(best_epochs)))))
        test_prs: list[float] = []
        test_f1s: list[float] = []
        for seed in seeds:
            model = instantiate_gnn(arch, x_prim.shape[1], params)
            tr_cfg = GNNTrainConfig(
                lr=float(params["lr"]),
                weight_decay=float(params["weight_decay"]),
                epochs=final_epochs,
                patience=final_epochs,
                loss_type=str(params["loss_type"]),
                seed=seed,
            )
            res = train_full_graph_gnn(
                model=model,
                x=x_prim,
                labels=proc.labels,
                train_edge_index=edge_cache[("prim_tr", undir)],
                train_labelled_mask=primary_split.train_labelled_mask,
                config=tr_cfg,
                device=device,
            )
            probs = predict_gnn_proba(
                res.model, x_prim, edge_cache[("prim_te", undir)], primary_split.eval_labelled_mask
            )
            m = compute_binary_metrics(proc.labels[primary_split.eval_labelled_mask], probs)
            all_rows.append(
                {
                    "split": "test",
                    "name": name,
                    "family": family,
                    "feature_group": fg,
                    "seed": seed,
                    "best_epoch": final_epochs,
                    "train_seconds": res.train_seconds,
                    **m,
                }
            )
            test_prs.append(m["pr_auc"])
            test_f1s.append(m["illicit_f1"])

        logger.info(
            "%-26s | val PR-AUC=%.4f | test PR-AUC=%.4f+-%.4f | test F1=%.4f+-%.4f | ep=%d",
            name,
            float(np.mean(val_prs)),
            float(np.mean(test_prs)),
            float(np.std(test_prs)),
            float(np.mean(test_f1s)),
            float(np.std(test_f1s)),
            final_epochs,
        )

        with mlflow_run(
            experiment_name=cfg["experiment_name"],
            run_name=name,
            params={
                "arch": arch,
                "feature_group": fg,
                "undirected": undir,
                "num_layers": params["num_layers"],
                "residual": params["residual"],
                "raw_skip": params["raw_skip"],
                "loss_type": params["loss_type"],
                "final_epochs": final_epochs,
            },
        ) as mlf:
            mlf.log_metrics(
                {
                    "val_pr_auc_mean": float(np.mean(val_prs)),
                    "test_pr_auc_mean": float(np.mean(test_prs)),
                    "test_pr_auc_std": float(np.std(test_prs)),
                    "test_f1_mean": float(np.mean(test_f1s)),
                    "test_f1_std": float(np.std(test_f1s)),
                }
            )

    # 2. Hybrid models: ScratchGraphSAGE embeddings + Raw features -> XGBoost (full & local)
    for fg in ("full", "local"):
        h_name = f"hybrid_sage_xgb_{fg}"
        x_tune = scaled_cache[("tune", fg)]
        x_prim = scaled_cache[("primary", fg)]
        val_prs, test_prs, test_f1s = [], [], []
        for seed in seeds:
            hyb_val = HybridGNNXGBoost(hidden_channels=128, num_layers=2, gnn_epochs=100, seed=seed)
            hyb_val.fit(
                x_tune,
                proc.labels,
                edge_cache[("tune_tr", True)],
                tune_split.train_labelled_mask,
                edge_cache[("tune_val", True)],
                tune_split.eval_labelled_mask,
            )
            p_val = hyb_val.predict_proba(
                x_tune, edge_cache[("tune_val", True)], tune_split.eval_labelled_mask
            )
            mv = compute_binary_metrics(proc.labels[tune_split.eval_labelled_mask], p_val)
            all_rows.append(
                {
                    "split": "val",
                    "name": h_name,
                    "family": "hybrid",
                    "feature_group": fg,
                    "seed": seed,
                    "best_epoch": 100,
                    "train_seconds": hyb_val.train_seconds_,
                    **mv,
                }
            )
            val_prs.append(mv["pr_auc"])

            hyb_test = HybridGNNXGBoost(hidden_channels=128, num_layers=2, gnn_epochs=80, seed=seed)
            hyb_test.fit(
                x_prim,
                proc.labels,
                edge_cache[("prim_tr", True)],
                primary_split.train_labelled_mask,
            )
            p_te = hyb_test.predict_proba(
                x_prim, edge_cache[("prim_te", True)], primary_split.eval_labelled_mask
            )
            mt = compute_binary_metrics(proc.labels[primary_split.eval_labelled_mask], p_te)
            all_rows.append(
                {
                    "split": "test",
                    "name": h_name,
                    "family": "hybrid",
                    "feature_group": fg,
                    "seed": seed,
                    "best_epoch": 80,
                    "train_seconds": hyb_test.train_seconds_,
                    **mt,
                }
            )
            test_prs.append(mt["pr_auc"])
            test_f1s.append(mt["illicit_f1"])

        logger.info(
            "%-26s | val PR-AUC=%.4f | test PR-AUC=%.4f+-%.4f | test F1=%.4f+-%.4f",
            h_name,
            float(np.mean(val_prs)),
            float(np.mean(test_prs)),
            float(np.std(test_prs)),
            float(np.mean(test_f1s)),
            float(np.std(test_f1s)),
        )

    # 3. Temporal model: EvolveGCN-GRU (full features, causal over snapshots 1..49)
    t_name = "temporal_evolve_gcn_gru_full"
    snaps_tune = build_temporal_snapshots(
        scaled_cache[("tune", "full")], proc.labels, proc.time_steps, proc.edge_index, max_step=34, undirected=True
    )
    snaps_prim = build_temporal_snapshots(
        scaled_cache[("primary", "full")], proc.labels, proc.time_steps, proc.edge_index, max_step=49, undirected=True
    )
    t_best_epochs, t_val_prs, t_test_prs, t_test_f1s = [], [], [], []
    for seed in seeds:
        t_model = EvolveGCNGRU(in_channels=165, hidden_channels=128, gru_hidden=64, dropout=0.3, raw_skip=True)
        res = train_temporal_gnn(
            model=t_model,
            snapshots=snaps_tune,
            train_end_step=29,
            val_range=(30, 34),
            config=GNNTrainConfig(lr=2e-3, weight_decay=1e-4, epochs=120, patience=25, seed=seed),
            device=device,
        )
        _, y_v, p_v = predict_temporal_gnn(res.model, snaps_tune, (30, 34))
        mv = compute_binary_metrics(y_v, p_v)
        all_rows.append(
            {
                "split": "val",
                "name": t_name,
                "family": "temporal",
                "feature_group": "full",
                "seed": seed,
                "best_epoch": res.best_epoch,
                "train_seconds": res.train_seconds,
                **mv,
            }
        )
        t_best_epochs.append(res.best_epoch)
        t_val_prs.append(mv["pr_auc"])
        if seed == seeds[0]:
            saved_histories[t_name] = res.history

    t_final_epochs = max(25, int(round(float(np.median(t_best_epochs)))))
    for seed in seeds:
        t_model = EvolveGCNGRU(in_channels=165, hidden_channels=128, gru_hidden=64, dropout=0.3, raw_skip=True)
        res = train_temporal_gnn(
            model=t_model,
            snapshots=snaps_prim,
            train_end_step=34,
            val_range=None,
            config=GNNTrainConfig(lr=2e-3, weight_decay=1e-4, epochs=t_final_epochs, patience=t_final_epochs, seed=seed),
            device=device,
        )
        _, y_te, p_te = predict_temporal_gnn(res.model, snaps_prim, (35, 49))
        mt = compute_binary_metrics(y_te, p_te)
        all_rows.append(
            {
                "split": "test",
                "name": t_name,
                "family": "temporal",
                "feature_group": "full",
                "seed": seed,
                "best_epoch": t_final_epochs,
                "train_seconds": res.train_seconds,
                **mt,
            }
        )
        t_test_prs.append(mt["pr_auc"])
        t_test_f1s.append(mt["illicit_f1"])

    logger.info(
        "%-26s | val PR-AUC=%.4f | test PR-AUC=%.4f+-%.4f | test F1=%.4f+-%.4f | ep=%d",
        t_name,
        float(np.mean(t_val_prs)),
        float(np.mean(t_test_prs)),
        float(np.std(t_test_prs)),
        float(np.mean(t_test_f1s)),
        float(np.std(t_test_f1s)),
        t_final_epochs,
    )

    pd.DataFrame(all_rows).to_csv(root / "results" / "gnn_zoo_per_seed.csv", index=False)
    agg = aggregate_runs(all_rows)
    val_df = agg[agg["split"] == "val"].drop(columns=["split"]).reset_index(drop=True)
    test_df = agg[agg["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)
    val_df.to_csv(root / "results" / "gnn_zoo_val.csv", index=False)
    test_df.to_csv(root / "results" / "gnn_zoo.csv", index=False)

    # Read CatBoost baseline reference PR-AUC from saved Phase 3 results (never hardcoded)
    catboost_ref: float | None = None
    base_csv = root / "results" / "baselines.csv"
    if base_csv.exists():
        bdf = pd.read_csv(base_csv)
        cb = bdf[(bdf["model"] == "catboost") & (bdf["feature_group"] == "full")]
        if not cb.empty:
            catboost_ref = float(cb["pr_auc_mean"].iloc[0])

    plot_training_curves(saved_histories, root / "results" / "figures" / "gnn_training_curves.png")
    plot_gnn_zoo_comparison(
        test_df, root / "results" / "figures" / "gnn_zoo_comparison.png", catboost_ref_pr_auc=catboost_ref
    )
    logger.info("Saved gnn_zoo.csv, gnn_zoo_val.csv, training curves, and comparison figure.")


if __name__ == "__main__":
    main()
