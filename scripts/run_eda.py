"""Phase 1: Verify the real Elliptic dataset and generate EDA figures and statistics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from chainwatch.data.loader import load_elliptic_raw, summarize_dataset
from chainwatch.utils.config import get_project_root
from chainwatch.utils.logging import get_logger
from chainwatch.utils.seed import seed_everything

# Clean publication styling
PALETTE = {
    "illicit": "#D94F3D",
    "licit": "#2A7F8E",
    "unknown": "#9AA5B1",
    "accent": "#C98A2C",
    "ink": "#1F2933",
}


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "axes.edgecolor": "#CBD2D9",
            "axes.linewidth": 0.8,
            "grid.color": "#E4E7EB",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def compute_per_timestep_stats(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Compute per-timestep node, class, edge, and connected component statistics."""
    tx_to_step = pd.Series(nodes["time_step"].to_numpy(), index=nodes["txId"].to_numpy())
    edge_steps = edges["txId1"].map(tx_to_step).to_numpy()
    edges_with_step = edges.assign(time_step=edge_steps)

    rows: list[dict[str, Any]] = []
    for t, grp in nodes.groupby("time_step", sort=True):
        t_int = int(t)
        n_total = int(len(grp))
        n_illicit = int((grp["label"] == 1).sum())
        n_licit = int((grp["label"] == 0).sum())
        n_unknown = int((grp["label"] == -1).sum())
        n_labelled = n_illicit + n_licit

        t_edges = edges_with_step[edges_with_step["time_step"] == t_int]
        g = nx.DiGraph()
        g.add_nodes_from(grp["txId"].to_numpy())
        g.add_edges_from(zip(t_edges["txId1"].to_numpy(), t_edges["txId2"].to_numpy(), strict=True))
        comp_sizes = [len(c) for c in nx.weakly_connected_components(g)]
        n_components = len(comp_sizes)
        largest_comp = max(comp_sizes) if comp_sizes else 0
        isolated = int(sum(1 for _, deg in g.degree() if deg == 0))

        rows.append(
            {
                "time_step": t_int,
                "n_nodes": n_total,
                "n_edges": int(len(t_edges)),
                "n_illicit": n_illicit,
                "n_licit": n_licit,
                "n_unknown": n_unknown,
                "n_labelled": n_labelled,
                "illicit_rate_labelled": (n_illicit / n_labelled) if n_labelled > 0 else 0.0,
                "illicit_rate_all": n_illicit / n_total if n_total > 0 else 0.0,
                "n_wcc": n_components,
                "largest_wcc_size": largest_comp,
                "largest_wcc_frac": largest_comp / n_total if n_total > 0 else 0.0,
                "n_isolated_nodes": isolated,
            }
        )
    return pd.DataFrame(rows)


def compute_degree_stats(nodes: pd.DataFrame, edges: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-node in/out/total degrees and summary statistics."""
    in_deg = edges["txId2"].value_counts()
    out_deg = edges["txId1"].value_counts()

    deg_df = pd.DataFrame(
        {
            "txId": nodes["txId"],
            "label": nodes["label"],
            "in_degree": nodes["txId"].map(in_deg).fillna(0).astype(np.int32),
            "out_degree": nodes["txId"].map(out_deg).fillna(0).astype(np.int32),
        }
    )
    deg_df["total_degree"] = deg_df["in_degree"] + deg_df["out_degree"]

    summary: dict[str, Any] = {}
    for name, sub in [
        ("all", deg_df),
        ("illicit", deg_df[deg_df["label"] == 1]),
        ("licit", deg_df[deg_df["label"] == 0]),
        ("unknown", deg_df[deg_df["label"] == -1]),
    ]:
        summary[name] = {
            "mean_in": round(float(sub["in_degree"].mean()), 4),
            "mean_out": round(float(sub["out_degree"].mean()), 4),
            "mean_total": round(float(sub["total_degree"].mean()), 4),
            "median_total": float(sub["total_degree"].median()),
            "p95_total": float(np.percentile(sub["total_degree"], 95)),
            "max_total": int(sub["total_degree"].max()),
            "isolated_count": int((sub["total_degree"] == 0).sum()),
        }
    return deg_df, summary


def plot_class_and_timesteps(per_step: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 2.2]})

    # Left: overall class counts
    counts = summary["class_counts"]
    labels = ["Illicit (1)", "Licit (2)", "Unknown"]
    values = [counts["illicit"], counts["licit"], counts["unknown"]]
    colors = [PALETTE["illicit"], PALETTE["licit"], PALETTE["unknown"]]
    bars = axes[0].bar(labels, values, color=colors, width=0.58)
    axes[0].set_title("Overall Class Distribution (203,769 Nodes)")
    axes[0].set_ylabel("Number of Transactions")
    for bar, val in zip(bars, values, strict=True):
        pct = 100.0 * val / summary["n_nodes"]
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 2500,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(values) * 1.18)

    # Right: per-step stacked counts
    t = per_step["time_step"]
    axes[1].bar(t, per_step["n_illicit"], label="Illicit", color=PALETTE["illicit"])
    axes[1].bar(
        t,
        per_step["n_licit"],
        bottom=per_step["n_illicit"],
        label="Licit",
        color=PALETTE["licit"],
    )
    axes[1].bar(
        t,
        per_step["n_unknown"],
        bottom=per_step["n_illicit"] + per_step["n_licit"],
        label="Unknown",
        color=PALETTE["unknown"],
        alpha=0.75,
    )
    axes[1].axvline(29.5, color="#475569", linestyle="--", linewidth=1.1, label="Tune Val (30)")
    axes[1].axvline(34.5, color="#111827", linestyle="-", linewidth=1.4, label="Test Split (35)")
    axes[1].axvline(42.5, color=PALETTE["illicit"], linestyle=":", linewidth=1.4, label="Shutdown (~43)")
    axes[1].set_title("Transactions per Time Step (1–49)")
    axes[1].set_xlabel("Time Step")
    axes[1].set_ylabel("Transactions")
    axes[1].legend(loc="upper right", ncol=2, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "01_class_and_timestep_counts.png")
    plt.close(fig)


def plot_illicit_ratio(per_step: pd.DataFrame, out_dir: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(12, 4.6))
    t = per_step["time_step"]

    ax1.bar(t, per_step["n_illicit"], color=PALETTE["illicit"], alpha=0.38, label="Illicit Count")
    ax1.set_xlabel("Time Step (approx. 2-week intervals)")
    ax1.set_ylabel("Illicit Transaction Count", color=PALETTE["illicit"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["illicit"])

    ax2 = ax1.twinx()
    ax2.plot(
        t,
        per_step["illicit_rate_labelled"] * 100.0,
        color=PALETTE["ink"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        label="Illicit % of Labelled",
    )
    ax2.set_ylabel("Illicit Share Among Labelled Nodes (%)", color=PALETTE["ink"])
    ax2.grid(False)

    ax1.axvline(34.5, color="#111827", linestyle="--", linewidth=1.3)
    ax1.axvspan(42.5, 49.5, color=PALETTE["illicit"], alpha=0.09, label="Late-Period Shutdown Zone (43–49)")
    ax1.text(35.0, ax1.get_ylim()[1] * 0.90, "Test Period (35–49)", fontsize=9, fontweight="bold")
    ax1.text(43.0, ax1.get_ylim()[1] * 0.78, "Shutdown\nRegime", fontsize=8.5, color=PALETTE["illicit"])

    ax1.set_title("Illicit Volume & Labelled Illicit Rate Across Time Steps")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "02_illicit_ratio_per_step.png")
    plt.close(fig)


def plot_degrees(deg_df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    # Left: log-log degree distributions
    for col, label, color in [
        ("in_degree", "In-Degree", PALETTE["licit"]),
        ("out_degree", "Out-Degree", PALETTE["accent"]),
        ("total_degree", "Total Degree", PALETTE["ink"]),
    ]:
        vc = deg_df[col].value_counts().sort_index()
        vc = vc[vc.index > 0]
        axes[0].loglog(vc.index, vc.values, marker=".", linestyle="none", alpha=0.75, label=label, color=color)
    axes[0].set_title("Log-Log Degree Distributions (All Nodes)")
    axes[0].set_xlabel("Degree (k > 0)")
    axes[0].set_ylabel("Node Count")
    axes[0].legend()

    # Right: illicit vs licit total degree (capped at 15 for readability)
    labelled = deg_df[deg_df["label"].isin([0, 1])].copy()
    labelled["Class"] = labelled["label"].map({1: "Illicit", 0: "Licit"})
    labelled["total_deg_clipped"] = labelled["total_degree"].clip(upper=15)
    sns.histplot(
        data=labelled,
        x="total_deg_clipped",
        hue="Class",
        stat="density",
        common_norm=False,
        discrete=True,
        multiple="dodge",
        shrink=0.8,
        palette={"Illicit": PALETTE["illicit"], "Licit": PALETTE["licit"]},
        ax=axes[1],
    )
    axes[1].set_title("Total Degree Density: Illicit vs Licit (Capped at 15)")
    axes[1].set_xlabel("Total Degree (clipped at 15)")
    axes[1].set_ylabel("Density")

    fig.tight_layout()
    fig.savefig(out_dir / "03_degree_distributions.png")
    plt.close(fig)


def plot_components(per_step: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    t = per_step["time_step"]

    axes[0].plot(t, per_step["n_wcc"], marker="o", markersize=4, color=PALETTE["licit"], linewidth=1.8)
    axes[0].axvline(34.5, color="#111827", linestyle="--", linewidth=1.1)
    axes[0].set_title("Weakly Connected Components per Time Step")
    axes[0].set_xlabel("Time Step")
    axes[0].set_ylabel("Number of Components")

    axes[1].bar(t, per_step["largest_wcc_frac"] * 100.0, color=PALETTE["accent"], alpha=0.85)
    axes[1].axvline(34.5, color="#111827", linestyle="--", linewidth=1.1)
    axes[1].set_title("Largest Connected Component Share per Time Step")
    axes[1].set_xlabel("Time Step")
    axes[1].set_ylabel("Largest WCC (% of Step Nodes)")

    fig.tight_layout()
    fig.savefig(out_dir / "04_connected_components.png")
    plt.close(fig)


def plot_features_and_correlations(
    nodes: pd.DataFrame, local_cols: list[str], agg_cols: list[str], out_dir: Path
) -> dict[str, Any]:
    labelled = nodes[nodes["label"].isin([0, 1])]
    y = labelled["label"].to_numpy(dtype=np.float64)
    all_cols = local_cols + agg_cols
    x = labelled[all_cols].to_numpy(dtype=np.float64)

    # Point-biserial (Pearson) correlation with binary label
    y_centered = y - y.mean()
    y_norm = np.linalg.norm(y_centered)
    x_centered = x - x.mean(axis=0, keepdims=True)
    x_norm = np.linalg.norm(x_centered, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        corrs = np.where(x_norm > 0, (x_centered.T @ y_centered) / (x_norm * y_norm), 0.0)

    corr_df = pd.DataFrame(
        {
            "feature": all_cols,
            "group": ["Local"] * len(local_cols) + ["Aggregated"] * len(agg_cols),
            "corr": corrs,
            "abs_corr": np.abs(corrs),
        }
    ).sort_values("abs_corr", ascending=False)

    top15 = corr_df.head(15).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    bar_colors = [
        PALETTE["illicit"] if g == "Local" else PALETTE["licit"] for g in top15["group"]
    ]
    axes[0].barh(top15["feature"], top15["corr"], color=bar_colors)
    axes[0].axvline(0, color="#334155", linewidth=0.8)
    axes[0].set_title("Top-15 Feature Correlations with Illicit Label")
    axes[0].set_xlabel("Pearson Correlation (red=Local, teal=Aggregated)")

    # Right: distribution of |corr| for local vs aggregated features
    sns.boxplot(
        data=corr_df,
        x="group",
        y="abs_corr",
        hue="group",
        palette={"Local": PALETTE["illicit"], "Aggregated": PALETTE["licit"]},
        legend=False,
        ax=axes[1],
    )
    sns.stripplot(
        data=corr_df,
        x="group",
        y="abs_corr",
        color="#1F2933",
        alpha=0.45,
        size=3.5,
        ax=axes[1],
    )
    axes[1].set_title("Absolute Label Correlation: Local (93) vs Aggregated (72)")
    axes[1].set_xlabel("Feature Group")
    axes[1].set_ylabel("|Correlation with Illicit Label|")

    fig.tight_layout()
    fig.savefig(out_dir / "05_feature_distributions_correlations.png")
    plt.close(fig)

    # Check feature scales on all nodes
    feat_means = nodes[all_cols].mean()
    feat_stds = nodes[all_cols].std()

    return {
        "top_10_correlated_features": [
            {"feature": row.feature, "group": row.group, "corr": round(float(row.corr), 4)}
            for row in corr_df.head(10).itertuples()
        ],
        "mean_abs_corr_local": round(
            float(corr_df[corr_df["group"] == "Local"]["abs_corr"].mean()), 4
        ),
        "mean_abs_corr_agg": round(
            float(corr_df[corr_df["group"] == "Aggregated"]["abs_corr"].mean()), 4
        ),
        "global_feature_mean_range": [
            round(float(feat_means.min()), 4),
            round(float(feat_means.max()), 4),
        ],
        "global_feature_std_range": [
            round(float(feat_stds.min()), 4),
            round(float(feat_stds.max()), 4),
        ],
    }


def plot_tsne(nodes: pd.DataFrame, all_cols: list[str], out_dir: Path, seed: int = 42) -> None:
    labelled = nodes[nodes["label"].isin([0, 1])].copy()
    rng = np.random.default_rng(seed)

    # Stratified sample: up to 1,000 illicit + 2,000 licit
    illicit_idx = labelled[labelled["label"] == 1].index.to_numpy()
    licit_idx = labelled[labelled["label"] == 0].index.to_numpy()
    s_illicit = rng.choice(illicit_idx, size=min(1000, len(illicit_idx)), replace=False)
    s_licit = rng.choice(licit_idx, size=min(2000, len(licit_idx)), replace=False)
    sample = labelled.loc[np.concatenate([s_illicit, s_licit])].copy()

    x = StandardScaler().fit_transform(sample[all_cols].to_numpy(dtype=np.float32))
    x_pca = PCA(n_components=30, random_state=seed).fit_transform(x)
    emb = TSNE(n_components=2, perplexity=35, random_state=seed, init="pca", learning_rate="auto").fit_transform(
        x_pca
    )
    sample["tsne_1"] = emb[:, 0]
    sample["tsne_2"] = emb[:, 1]
    sample["Class"] = sample["label"].map({1: "Illicit", 0: "Licit"})
    sample["Regime"] = np.where(
        sample["time_step"] <= 34,
        "Train (1–34)",
        np.where(sample["time_step"] <= 42, "Test Pre-Shutdown (35–42)", "Test Shutdown (43–49)"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for cls, color, alpha in [("Licit", PALETTE["licit"], 0.4), ("Illicit", PALETTE["illicit"], 0.72)]:
        sub = sample[sample["Class"] == cls]
        axes[0].scatter(sub["tsne_1"], sub["tsne_2"], s=10, c=color, alpha=alpha, label=cls, edgecolors="none")
    axes[0].set_title("t-SNE of Labelled Sample (n=3,000) by Class")
    axes[0].set_xlabel("t-SNE 1")
    axes[0].set_ylabel("t-SNE 2")
    axes[0].legend(markerscale=2)

    regime_colors = {
        "Train (1–34)": "#64748B",
        "Test Pre-Shutdown (35–42)": PALETTE["accent"],
        "Test Shutdown (43–49)": PALETTE["illicit"],
    }
    for reg, color in regime_colors.items():
        sub = sample[sample["Regime"] == reg]
        axes[1].scatter(sub["tsne_1"], sub["tsne_2"], s=10, c=color, alpha=0.55, label=reg, edgecolors="none")
    axes[1].set_title("t-SNE of Labelled Sample (n=3,000) by Temporal Regime")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    axes[1].legend(markerscale=2, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "06_tsne_labelled_sample.png")
    plt.close(fig)


def main() -> None:
    seed_everything(42)
    setup_plot_style()
    logger = get_logger("chainwatch.eda")

    root = get_project_root()
    raw_dir = root / "data" / "raw"
    out_dir = root / "results" / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Elliptic dataset from %s ...", raw_dir)
    dataset = load_elliptic_raw(raw_dir)
    summary = summarize_dataset(dataset)

    logger.info(
        "Verified: %d nodes, %d edges, %d time steps (%d..%d), %d local + %d agg features",
        summary["n_nodes"],
        summary["n_edges"],
        summary["n_time_steps"],
        summary["time_step_min"],
        summary["time_step_max"],
        summary["n_local_features"],
        summary["n_agg_features"],
    )
    logger.info(
        "Classes: illicit=%d (%.2f%%), licit=%d (%.2f%%), unknown=%d (%.2f%%) | cross-step edges=%d",
        summary["class_counts"]["illicit"],
        summary["class_fractions_all_nodes"]["illicit"] * 100,
        summary["class_counts"]["licit"],
        summary["class_fractions_all_nodes"]["licit"] * 100,
        summary["class_counts"]["unknown"],
        summary["class_fractions_all_nodes"]["unknown"] * 100,
        summary["n_cross_timestep_edges"],
    )

    per_step = compute_per_timestep_stats(dataset.nodes, dataset.edges)
    per_step.to_csv(out_dir / "per_timestep.csv", index=False)

    deg_df, deg_summary = compute_degree_stats(dataset.nodes, dataset.edges)
    summary["degree_summary"] = deg_summary
    summary["total_wcc_across_49_steps"] = int(per_step["n_wcc"].sum())
    summary["total_isolated_nodes"] = int(per_step["n_isolated_nodes"].sum())
    summary["split_counts"] = {
        "train_1_29_labelled": int(per_step[per_step["time_step"] <= 29]["n_labelled"].sum()),
        "train_1_29_illicit": int(per_step[per_step["time_step"] <= 29]["n_illicit"].sum()),
        "val_30_34_labelled": int(
            per_step[(per_step["time_step"] >= 30) & (per_step["time_step"] <= 34)]["n_labelled"].sum()
        ),
        "val_30_34_illicit": int(
            per_step[(per_step["time_step"] >= 30) & (per_step["time_step"] <= 34)]["n_illicit"].sum()
        ),
        "final_train_1_34_labelled": int(per_step[per_step["time_step"] <= 34]["n_labelled"].sum()),
        "final_train_1_34_illicit": int(per_step[per_step["time_step"] <= 34]["n_illicit"].sum()),
        "test_35_49_labelled": int(per_step[per_step["time_step"] >= 35]["n_labelled"].sum()),
        "test_35_49_illicit": int(per_step[per_step["time_step"] >= 35]["n_illicit"].sum()),
        "test_post_shutdown_43_49_labelled": int(
            per_step[per_step["time_step"] >= 43]["n_labelled"].sum()
        ),
        "test_post_shutdown_43_49_illicit": int(
            per_step[per_step["time_step"] >= 43]["n_illicit"].sum()
        ),
    }

    logger.info("Generating EDA figures in %s ...", out_dir)
    plot_class_and_timesteps(per_step, summary, out_dir)
    plot_illicit_ratio(per_step, out_dir)
    plot_degrees(deg_df, out_dir)
    plot_components(per_step, out_dir)
    feat_summary = plot_features_and_correlations(
        dataset.nodes, dataset.local_feature_cols, dataset.agg_feature_cols, out_dir
    )
    summary["feature_analysis"] = feat_summary
    plot_tsne(dataset.nodes, dataset.all_feature_cols, out_dir, seed=42)

    with (out_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info("Saved EDA summary and 6 figures to %s", out_dir)


if __name__ == "__main__":
    main()
