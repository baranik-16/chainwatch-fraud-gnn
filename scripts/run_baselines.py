"""Phase 3: Train and evaluate classical ML baselines across all 3 feature groups."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from chainwatch.data.pipeline import FeatureGroup, fit_scale_features, load_processed
from chainwatch.data.splits import TemporalSplit, get_primary_split, get_tuning_split
from chainwatch.models.classical import (
    DegreeHeuristic,
    PyTorchMLPClassifier,
    build_classical_model,
    predict_positive_proba,
)
from chainwatch.training.metrics import compute_binary_metrics
from chainwatch.training.tracking import mlflow_run
from chainwatch.utils.config import get_project_root, load_config, save_config
from chainwatch.utils.logging import get_logger
from chainwatch.utils.seed import seed_everything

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


def aggregate_seed_runs(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    group_cols = ["split", "model", "feature_group", "imbalance_strategy"]
    agg_dict: dict[str, list[str]] = {c: ["mean", "std"] for c in METRIC_COLS}
    agg_dict["train_seconds"] = ["mean"]
    grouped = df.groupby(group_cols, as_index=False).agg(agg_dict)
    grouped.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col for col in grouped.columns
    ]
    for c in METRIC_COLS:
        std_col = f"{c}_std"
        grouped[std_col] = grouped[std_col].fillna(0.0)
    return grouped.sort_values(["split", "pr_auc_mean"], ascending=[True, False]).reset_index(drop=True)


def evaluate_degree_heuristic(
    degrees: np.ndarray,
    labels: np.ndarray,
    split: TemporalSplit,
    split_label: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    h = DegreeHeuristic().fit(degrees[split.train_labelled_mask], labels[split.train_labelled_mask])
    train_sec = time.perf_counter() - t0
    probs = h.predict_proba(degrees[split.eval_labelled_mask])
    y_eval = labels[split.eval_labelled_mask]
    m = compute_binary_metrics(y_eval, probs, threshold=h.threshold_)
    return {
        "split": split_label,
        "model": "degree_heuristic",
        "feature_group": "topology_only",
        "imbalance_strategy": "quantile_prior",
        "seed": 42,
        "train_seconds": train_sec,
        **m,
    }


def run_single_fit(
    model_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    seed: int,
    strategy: str = "class_weight",
    mlp_cfg: dict[str, Any] | None = None,
    use_eval_for_early_stop: bool = False,
) -> tuple[dict[str, float], float]:
    seed_everything(seed)
    x_tr, y_tr = x_train, y_train
    use_weight = strategy == "class_weight"

    if strategy == "smote":
        sm = SMOTE(random_state=seed)
        x_tr, y_tr = sm.fit_resample(x_train, y_train)
        use_weight = False

    overrides: dict[str, Any] | None = None
    if model_name == "mlp" and mlp_cfg:
        overrides = {
            "hidden_dims": tuple(mlp_cfg["hidden_dims"]),
            "dropout": float(mlp_cfg["dropout"]),
            "lr": float(mlp_cfg["lr"]),
            "weight_decay": float(mlp_cfg["weight_decay"]),
            "batch_size": int(mlp_cfg["batch_size"]),
            "epochs": int(mlp_cfg["epochs"]) if use_eval_for_early_stop else 30,
            "patience": int(mlp_cfg["patience"]),
        }

    model = build_classical_model(
        model_name,
        seed=seed,
        y_train=y_tr,
        use_class_weight=use_weight,
        overrides=overrides,
    )

    t0 = time.perf_counter()
    if isinstance(model, PyTorchMLPClassifier):
        if use_eval_for_early_stop:
            model.fit(x_tr, y_tr, x_val=x_eval, y_val=y_eval)
        else:
            model.fit(x_tr, y_tr)
    else:
        model.fit(x_tr, y_tr)
    train_sec = time.perf_counter() - t0

    probs = predict_positive_proba(model, x_eval)
    metrics = compute_binary_metrics(y_eval, probs, threshold=0.5)
    return metrics, train_sec


def plot_baselines_comparison(test_df: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    df_plot = test_df[test_df["feature_group"].isin(["local", "agg", "full"])].copy()
    order = (
        df_plot[df_plot["feature_group"] == "full"]
        .sort_values("pr_auc_mean", ascending=False)["model"]
        .tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=False)
    palette = {"full": "#1E6F7E", "local": "#D97724", "agg": "#7C8798"}

    for ax, metric, title in [
        (axes[0], "pr_auc", "Test PR-AUC (Steps 35–49)"),
        (axes[1], "illicit_f1", "Test Illicit F1 (Steps 35–49)"),
    ]:
        sns.barplot(
            data=df_plot,
            x="model",
            y=f"{metric}_mean",
            hue="feature_group",
            order=order,
            hue_order=["full", "local", "agg"],
            palette=palette,
            ax=ax,
            errorbar=None,
        )
        # Add error bars manually for mean +- std
        n_groups = 3
        width = 0.8 / n_groups
        for i, grp in enumerate(["full", "local", "agg"]):
            sub = df_plot[df_plot["feature_group"] == grp].set_index("model")
            xs = [idx - 0.4 + (i + 0.5) * width for idx in range(len(order))]
            ys = [sub.loc[m, f"{metric}_mean"] for m in order]
            errs = [sub.loc[m, f"{metric}_std"] for m in order]
            ax.errorbar(xs, ys, yerr=errs, fmt="none", ecolor="#1F2933", capsize=3, linewidth=1.0)

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(title.split(" (")[0])
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis="x", rotation=22)

    # Mark degree heuristic reference line
    deg_row = test_df[test_df["model"] == "degree_heuristic"]
    if not deg_row.empty:
        axes[0].axhline(
            float(deg_row["pr_auc_mean"].iloc[0]),
            color="#D94F3D",
            linestyle="--",
            linewidth=1.2,
            label="Degree Heuristic",
        )
        axes[1].axhline(
            float(deg_row["illicit_f1_mean"].iloc[0]),
            color="#D94F3D",
            linestyle="--",
            linewidth=1.2,
            label="Degree Heuristic",
        )

    axes[0].legend(title="Feature Group", loc="upper right", fontsize=8.5)
    axes[1].legend(title="Feature Group", loc="upper right", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    logger = get_logger("chainwatch.baselines")
    root = get_project_root()
    cfg = load_config(root / "configs" / "baselines.yaml", base_config_path=root / "configs" / "base.yaml")
    save_config(cfg, root / "results" / "baselines_config_used.yaml")

    proc = load_processed(root / "data" / "processed" / "elliptic_processed.npz")
    tuning_split = get_tuning_split(proc.time_steps, proc.labels)
    primary_split = get_primary_split(proc.time_steps, proc.labels)
    degrees = DegreeHeuristic.compute_degrees(proc.edge_index, proc.n_nodes)

    seeds: list[int] = list(cfg["seeds"])
    feature_groups: list[FeatureGroup] = list(cfg["feature_groups"])
    models: list[str] = list(cfg["models"])
    mlp_cfg = cfg["mlp"]

    all_rows: list[dict[str, Any]] = []

    for split_label, split, allow_early_stop in [
        ("val", tuning_split, True),
        ("test", primary_split, False),
    ]:
        # Naive degree heuristic
        deg_row = evaluate_degree_heuristic(degrees, proc.labels, split, split_label)
        all_rows.append(deg_row)
        logger.info(
            "[%s] degree_heuristic | PR-AUC=%.4f | F1=%.4f | MCC=%.4f",
            split_label,
            deg_row["pr_auc"],
            deg_row["illicit_f1"],
            deg_row["mcc"],
        )

        for fg in feature_groups:
            raw_x, _ = proc.select_features(fg)
            # Fit scaler strictly on training nodes of this split
            scaled_x, _ = fit_scale_features(raw_x, split.train_all_mask)
            x_tr = scaled_x[split.train_labelled_mask]
            y_tr = proc.labels[split.train_labelled_mask]
            x_ev = scaled_x[split.eval_labelled_mask]
            y_ev = proc.labels[split.eval_labelled_mask]

            for model_name in models:
                # Deterministic solver for logistic_regression runs once cleanly, still logged per seed?
                # Running all 5 seeds uniformly keeps exact protocol parity.
                seed_pr_aucs: list[float] = []
                seed_f1s: list[float] = []
                for seed in seeds:
                    metrics, train_sec = run_single_fit(
                        model_name=model_name,
                        x_train=x_tr,
                        y_train=y_tr,
                        x_eval=x_ev,
                        y_eval=y_ev,
                        seed=seed,
                        strategy="class_weight",
                        mlp_cfg=mlp_cfg,
                        use_eval_for_early_stop=allow_early_stop,
                    )
                    row = {
                        "split": split_label,
                        "model": model_name,
                        "feature_group": fg,
                        "imbalance_strategy": "class_weight",
                        "seed": seed,
                        "train_seconds": train_sec,
                        **metrics,
                    }
                    all_rows.append(row)
                    seed_pr_aucs.append(metrics["pr_auc"])
                    seed_f1s.append(metrics["illicit_f1"])

                logger.info(
                    "[%s] %-19s | %-5s | PR-AUC=%.4f+-%.4f | F1=%.4f+-%.4f",
                    split_label,
                    model_name,
                    fg,
                    float(np.mean(seed_pr_aucs)),
                    float(np.std(seed_pr_aucs)),
                    float(np.mean(seed_f1s)),
                    float(np.std(seed_f1s)),
                )

                with mlflow_run(
                    experiment_name=cfg["experiment_name"],
                    run_name=f"{split_label}_{model_name}_{fg}",
                    params={
                        "split": split_label,
                        "model": model_name,
                        "feature_group": fg,
                        "imbalance_strategy": "class_weight",
                        "n_seeds": len(seeds),
                    },
                ) as mlf:
                    mlf.log_metrics(
                        {
                            "pr_auc_mean": float(np.mean(seed_pr_aucs)),
                            "pr_auc_std": float(np.std(seed_pr_aucs)),
                            "illicit_f1_mean": float(np.mean(seed_f1s)),
                            "illicit_f1_std": float(np.std(seed_f1s)),
                        }
                    )

    # Resampling ablation (full features, val + test)
    ablation_rows: list[dict[str, Any]] = []
    ab_cfg = cfg["resampling_ablation"]
    raw_full, _ = proc.select_features(ab_cfg["feature_group"])
    for split_label, split in [("val", tuning_split), ("test", primary_split)]:
        scaled_x, _ = fit_scale_features(raw_full, split.train_all_mask)
        x_tr = scaled_x[split.train_labelled_mask]
        y_tr = proc.labels[split.train_labelled_mask]
        x_ev = scaled_x[split.eval_labelled_mask]
        y_ev = proc.labels[split.eval_labelled_mask]

        for model_name in ab_cfg["models"]:
            for strategy in ab_cfg["strategies"]:
                for seed in seeds[:3]:
                    metrics, train_sec = run_single_fit(
                        model_name=model_name,
                        x_train=x_tr,
                        y_train=y_tr,
                        x_eval=x_ev,
                        y_eval=y_ev,
                        seed=seed,
                        strategy=strategy,
                    )
                    ablation_rows.append(
                        {
                            "split": split_label,
                            "model": model_name,
                            "feature_group": ab_cfg["feature_group"],
                            "imbalance_strategy": strategy,
                            "seed": seed,
                            "train_seconds": train_sec,
                            **metrics,
                        }
                    )

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(root / "results" / "baselines_per_seed.csv", index=False)

    agg_df = aggregate_seed_runs(all_rows)
    val_df = agg_df[agg_df["split"] == "val"].drop(columns=["split"]).reset_index(drop=True)
    test_df = agg_df[agg_df["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)
    val_df.to_csv(root / "results" / "baselines_val.csv", index=False)
    test_df.to_csv(root / "results" / "baselines.csv", index=False)

    ab_agg = aggregate_seed_runs(ablation_rows)
    ab_agg.to_csv(root / "results" / "baselines_resampling_ablation.csv", index=False)

    plot_baselines_comparison(test_df, root / "results" / "figures" / "baselines_comparison.png")
    logger.info("Saved baselines.csv, baselines_val.csv, ablation CSV, and comparison figure.")


if __name__ == "__main__":
    main()
