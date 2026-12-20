"""Phase 8: SHAP analysis (CatBoost), ScratchGCN subgraph explanations, and error/cost analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from chainwatch.data.pipeline import load_processed
from chainwatch.explain.analysis import (
    compute_confusion_dict,
    compute_threshold_and_cost_sweep,
    explain_scratch_gnn_node,
)
from chainwatch.models.gnn_scratch import ScratchGCN
from chainwatch.utils.config import get_project_root
from chainwatch.utils.logging import get_logger


def compute_node_neighbourhood_profiles(
    proc_labels: np.ndarray,
    edge_index: np.ndarray,
    n_nodes: int,
) -> dict[str, np.ndarray]:
    """Compute in/out/total degree and 1-hop neighbour class mix for every node."""
    in_deg = np.zeros(n_nodes, dtype=np.int32)
    out_deg = np.zeros(n_nodes, dtype=np.int32)
    nbr_illicit = np.zeros(n_nodes, dtype=np.int32)
    nbr_licit = np.zeros(n_nodes, dtype=np.int32)
    nbr_unknown = np.zeros(n_nodes, dtype=np.int32)

    src, dst = edge_index[0], edge_index[1]
    np.add.at(out_deg, src, 1)
    np.add.at(in_deg, dst, 1)

    for u_arr, v_arr in [(src, dst), (dst, src)]:
        v_lab = proc_labels[v_arr]
        np.add.at(nbr_illicit, u_arr, (v_lab == 1).astype(np.int32))
        np.add.at(nbr_licit, u_arr, (v_lab == 0).astype(np.int32))
        np.add.at(nbr_unknown, u_arr, (v_lab == -1).astype(np.int32))

    tot_deg = in_deg + out_deg
    denom = np.maximum(1, tot_deg)
    return {
        "in_degree": in_deg,
        "out_degree": out_deg,
        "total_degree": tot_deg,
        "nbr_illicit_frac": nbr_illicit / denom,
        "nbr_licit_frac": nbr_licit / denom,
        "nbr_unknown_frac": nbr_unknown / denom,
    }


def plot_shap_summary(
    shap_df: pd.DataFrame,
    local_share: float,
    agg_share: float,
    spearman_rho: float,
    out_path: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.5, 0.85, 1.25]})

    # Panel A: Top 15 global SHAP features
    top15 = shap_df.head(15).iloc[::-1]
    colors = ["#D94F3D" if g == "local" else "#2A7F8E" for g in top15["group"]]
    axes[0].barh(top15["feature"], top15["mean_abs_shap"], color=colors)
    axes[0].set_title("A. Top-15 CatBoost Global SHAP (Test 35–49)", fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP Value| (red=Local, teal=Agg)")

    # Panel B: Local vs Aggregated total SHAP share
    axes[1].bar(
        ["Local (93)", "Aggregated (72)"],
        [local_share * 100.0, agg_share * 100.0],
        color=["#D94F3D", "#2A7F8E"],
        width=0.52,
    )
    for i, pct in enumerate([local_share * 100.0, agg_share * 100.0]):
        axes[1].text(i, pct + 1.5, f"{pct:.1f}%", ha="center", fontweight="bold")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Share of Total Mean |SHAP| (%)")
    axes[1].set_title("B. Attribution Share by Group", fontweight="bold")

    # Panel C: Pre-Shutdown (35-42) vs Post-Shutdown (43-49) SHAP Stability
    loc_sub = shap_df[shap_df["group"] == "local"]
    agg_sub = shap_df[shap_df["group"] == "agg"]
    axes[2].scatter(loc_sub["pre43_mean_abs_shap"], loc_sub["post43_mean_abs_shap"], s=24, alpha=0.75, color="#D94F3D", label="Local")
    axes[2].scatter(agg_sub["pre43_mean_abs_shap"], agg_sub["post43_mean_abs_shap"], s=24, alpha=0.75, color="#2A7F8E", label="Aggregated")
    max_v = max(float(shap_df["pre43_mean_abs_shap"].max()), float(shap_df["post43_mean_abs_shap"].max())) * 1.05
    axes[2].plot([0, max_v], [0, max_v], color="#64748B", linestyle="--", linewidth=1.0)
    for row in shap_df.head(5).itertuples():
        axes[2].annotate(row.feature, (row.pre43_mean_abs_shap, row.post43_mean_abs_shap), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    axes[2].set_title(f"C. SHAP Temporal Stability (Spearman ρ = {spearman_rho:.3f})", fontweight="bold")
    axes[2].set_xlabel("Pre-Shutdown (35–42) Mean |SHAP|")
    axes[2].set_ylabel("Post-Shutdown (43–49) Mean |SHAP|")
    axes[2].legend(fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_gnn_subgraphs(
    explanations: list[dict[str, Any]],
    proc_labels: np.ndarray,
    proc_tx_ids: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    label_color = {1: "#D94F3D", 0: "#2A7F8E", -1: "#94A3B8"}

    for ax, exp in zip(np.ravel(axes), explanations, strict=False):
        g = nx.DiGraph()
        ego_nodes = exp["ego_nodes_global"]
        for local_i, glob_i in enumerate(ego_nodes.tolist()):
            g.add_node(local_i, label=int(proc_labels[glob_i]), tx_id=int(proc_tx_ids[glob_i]))

        edges_l = exp["sub_edges_local"]
        imp = exp["edge_importance"]
        max_imp = float(np.max(imp)) if len(imp) > 0 and float(np.max(imp)) > 0 else 1.0
        for k in range(edges_l.shape[1]):
            g.add_edge(int(edges_l[0, k]), int(edges_l[1, k]), weight=float(imp[k] / max_imp))

        pos = nx.spring_layout(g, seed=42, k=0.8)
        node_colors = [label_color[g.nodes[n]["label"]] for n in g.nodes()]
        node_sizes = [
            420 if n == exp["center_local"] else 140 + 180 * float(exp["node_salience"][n] / (float(np.max(exp["node_salience"])) + 1e-9))
            for n in g.nodes()
        ]
        edge_widths = [0.7 + 3.8 * g[u][v]["weight"] for u, v in g.edges()]
        edge_colors = [plt.cm.YlOrRd(0.2 + 0.8 * g[u][v]["weight"]) for u, v in g.edges()]

        nx.draw_networkx_edges(
            g, pos, ax=ax, width=edge_widths, edge_color=edge_colors, arrows=True, arrowsize=10, alpha=0.88
        )
        nx.draw_networkx_nodes(
            g,
            pos,
            ax=ax,
            node_color=node_colors,
            node_size=node_sizes,
            edgecolors=["#0F172A" if n == exp["center_local"] else "#FFFFFF" for n in g.nodes()],
            linewidths=[2.6 if n == exp["center_local"] else 0.9 for n in g.nodes()],
        )
        cx, cy = pos[exp["center_local"]]
        ax.text(cx, cy + 0.10, f"Target {exp['tx_id']}", ha="center", fontsize=8.5, fontweight="bold", bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.85})
        ax.set_title(
            f"{exp['case_type']} | txId={exp['tx_id']} (t={exp['time_step']})\n"
            f"ScratchGCN p={exp['base_prob']:.3f} | CatBoost p={exp['catboost_prob']:.3f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.axis("off")

    fig.suptitle(
        "From-Scratch ScratchGCN Explanations (Node: Red=Illicit, Teal=Licit, Grey=Unknown | Edge heat = Counterfactual |Δlogit|)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_error_and_cost(
    cm_pre: dict[str, Any],
    cm_post: dict[str, Any],
    sweep: list[dict[str, float]],
    out_path: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel A: Pre- vs Post-Shutdown Confusion Matrices (row-normalized heatmap with raw counts)
    for ax, cm, title in [
        (axes[0], cm_pre, "A. Pre-Shutdown (Steps 35–42)\nCatBoost Confusion Matrix"),
        (axes[1], cm_post, "B. Post-Shutdown (Steps 43–49)\nCatBoost Confusion Matrix"),
    ]:
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=np.int64)
        row_pct = mat / np.maximum(1, mat.sum(axis=1, keepdims=True)) * 100.0
        annot = np.array(
            [[f"{mat[r, c]:,}\n({row_pct[r, c]:.1f}%)" for c in range(2)] for r in range(2)]
        )
        sns.heatmap(
            row_pct,
            annot=annot,
            fmt="",
            cmap="YlOrRd",
            vmin=0,
            vmax=100,
            cbar=False,
            xticklabels=["Pred Licit", "Pred Illicit"],
            yticklabels=["True Licit", "True Illicit"],
            ax=ax,
        )
        ax.set_title(f"{title} (F1={cm['illicit_f1']:.3f})", fontweight="bold", fontsize=10)

    # Panel C: Cost-Sensitive Curves across FN:FP ratios
    df_sw = pd.DataFrame(sweep)
    for r, col in [(1, "#2A7F8E"), (5, "#2563EB"), (10, "#D97724"), (25, "#D94F3D")]:
        axes[2].plot(df_sw["threshold"], df_sw[f"cost_per_1k_r{r}"], label=f"FN:FP = {r}:1", color=col, linewidth=2.0)
        best_i = int(df_sw[f"cost_per_1k_r{r}"].idxmin())
        axes[2].scatter(df_sw.loc[best_i, "threshold"], df_sw.loc[best_i, f"cost_per_1k_r{r}"], color=col, s=55, zorder=5)
    axes[2].set_title("C. Cost-Sensitive Operating Thresholds\n(Expected Cost per 1,000 Labelled Tx)", fontweight="bold", fontsize=10)
    axes[2].set_xlabel("Risk Score Threshold")
    axes[2].set_ylabel("Expected Cost / 1,000 Transactions")
    axes[2].legend(fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    logger = get_logger("chainwatch.explain")
    root = get_project_root()
    out_dir = root / "results" / "explain"
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = load_processed(root / "data" / "processed" / "elliptic_processed.npz")
    lb_details = json.loads((root / "results" / "leaderboard_details.json").read_text(encoding="utf-8"))
    preds_npz = np.load(root / "data" / "processed" / "phase6_test_predictions.npz")

    cb_thr = float(lb_details["val_thresholds"]["catboost"])
    eval_all_mask = proc.time_steps >= 35
    eval_global_idx = np.nonzero(eval_all_mask)[0]
    eval_steps = preds_npz["eval_all_time_steps"]
    eval_labels = preds_npz["eval_all_labels"]
    cb_probs_all = preds_npz["prob_catboost"].astype(np.float64)
    gcn_probs_all = preds_npz["prob_scratch_gcn"].astype(np.float64)

    lab_in_eval = (eval_labels == 0) | (eval_labels == 1)
    y_test = eval_labels[lab_in_eval]
    p_cb_lab = cb_probs_all[lab_in_eval]
    t_lab = eval_steps[lab_in_eval]

    # 1. Tree SHAP on winning CatBoost seed-42 model across ALL labelled test nodes (16,670)
    #    plus top flagged unlabelled nodes for the Demo Pack!
    logger.info("Computing exact TreeSHAP for winning CatBoost on all 16,670 labelled test nodes...")
    cb_model = joblib.load(root / "checkpoints" / "catboost_seed42.joblib")
    scaler_full = joblib.load(root / "checkpoints" / "scaler_primary_full.joblib")
    x_full_raw, all_names = proc.select_features("full")
    x_eval_scaled = scaler_full.transform(x_full_raw[eval_all_mask]).astype(np.float32)

    explainer = shap.TreeExplainer(cb_model)
    shap_lab = explainer.shap_values(x_eval_scaled[lab_in_eval])
    if isinstance(shap_lab, list):
        shap_lab = shap_lab[1]
    shap_lab = np.asarray(shap_lab, dtype=np.float32)

    pre_mask = t_lab <= 42
    post_mask = t_lab >= 43

    mean_abs_all = np.mean(np.abs(shap_lab), axis=0)
    mean_abs_pre = np.mean(np.abs(shap_lab[pre_mask]), axis=0)
    mean_abs_post = np.mean(np.abs(shap_lab[post_mask]), axis=0)

    groups = ["local" if n.startswith("f_local_") else "agg" for n in all_names]
    shap_df = pd.DataFrame(
        {
            "feature": all_names,
            "group": groups,
            "mean_abs_shap": mean_abs_all,
            "pre43_mean_abs_shap": mean_abs_pre,
            "post43_mean_abs_shap": mean_abs_post,
            "abs_change_post_minus_pre": mean_abs_post - mean_abs_pre,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df.to_csv(out_dir / "shap_global_importance.csv", index=False)

    total_shap = float(mean_abs_all.sum())
    local_share = float(shap_df[shap_df["group"] == "local"]["mean_abs_shap"].sum() / total_shap)
    agg_share = float(shap_df[shap_df["group"] == "agg"]["mean_abs_shap"].sum() / total_shap)
    rho_val = float(spearmanr(mean_abs_pre, mean_abs_post).statistic)
    logger.info(
        "SHAP complete | Local share=%.1f%%, Agg share=%.1f%% | Pre vs Post Spearman rho=%.4f | Top feature=%s",
        local_share * 100,
        agg_share * 100,
        rho_val,
        shap_df.iloc[0]["feature"],
    )

    # Save compact top-10 SHAP per node for all labelled test nodes + top 1,500 highest-risk unknown test nodes
    unknown_in_eval = eval_labels == -1
    unk_idx = np.nonzero(unknown_in_eval)[0]
    top_unk_idx = unk_idx[np.argsort(cb_probs_all[unk_idx])[::-1][:1500]]
    shap_unk = explainer.shap_values(x_eval_scaled[top_unk_idx])
    if isinstance(shap_unk, list):
        shap_unk = shap_unk[1]
    shap_unk = np.asarray(shap_unk, dtype=np.float32)

    explain_eval_indices = np.concatenate([np.nonzero(lab_in_eval)[0], top_unk_idx])
    explain_shap_full = np.vstack([shap_lab, shap_unk])
    # Keep top 8 features by |SHAP| per node for super compact demo-pack storage
    top_k = 8
    top_feat_idx = np.argsort(np.abs(explain_shap_full), axis=1)[:, -top_k:][:, ::-1].astype(np.int16)
    top_feat_vals = np.take_along_axis(explain_shap_full, top_feat_idx, axis=1).astype(np.float32)
    np.savez_compressed(
        root / "data" / "processed" / "phase8_test_shap_top8.npz",
        tx_ids=preds_npz["eval_all_tx_ids"][explain_eval_indices],
        top_feat_idx=top_feat_idx,
        top_feat_vals=top_feat_vals,
        feature_names=np.array(all_names),
    )

    plot_shap_summary(shap_df, local_share, agg_share, rho_val, root / "results" / "figures" / "shap_global_and_stability.png")

    # 2. From-Scratch ScratchGCN Subgraph Explanations (2 Illicit TPs + 2 False Positives)
    logger.info("Running ScratchGCN gradient + edge-occlusion explanations on representative TP & FP nodes...")
    gcn_ckpt = torch.load(root / "checkpoints" / "scratch_gcn_seed42.pt", map_location="cpu", weights_only=False)
    gp = gcn_ckpt["params"]
    gcn_fg = gp.get("feature_group", "local")
    gcn_scaler = joblib.load(root / "checkpoints" / f"scaler_primary_{gcn_fg}.joblib")
    x_gcn_raw, gcn_feat_names = proc.select_features(gcn_fg)
    x_gcn_scaled = gcn_scaler.transform(x_gcn_raw).astype(np.float32)

    gcn_model = ScratchGCN(
        in_channels=x_gcn_scaled.shape[1],
        hidden_channels=int(gp["hidden_channels"]),
        num_layers=int(gp["num_layers"]),
        dropout=float(gp["dropout"]),
        norm="layer",
        residual=bool(gp["residual"]),
        raw_skip=bool(gp["raw_skip"]),
    )
    gcn_model.load_state_dict(gcn_ckpt["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gcn_model = gcn_model.to(device)

    profiles = compute_node_neighbourhood_profiles(proc.labels, proc.edge_index, proc.n_nodes)
    eval_deg = profiles["total_degree"][eval_global_idx]

    # Pick 2 high-confidence Illicit TPs (moderate degree 3..15 for legible subgraphs) and 2 high-confidence FPs
    tp_cand = np.nonzero((eval_labels == 1) & (gcn_probs_all >= 0.85) & (eval_deg >= 3) & (eval_deg <= 12))[0]
    tp_sorted = tp_cand[np.argsort(gcn_probs_all[tp_cand])[::-1]]
    fp_cand = np.nonzero((eval_labels == 0) & (gcn_probs_all >= 0.80) & (eval_deg >= 3) & (eval_deg <= 12))[0]
    fp_sorted = fp_cand[np.argsort(gcn_probs_all[fp_cand])[::-1]]

    selected_cases = [
        ("True Positive (Illicit)", int(tp_sorted[0])),
        ("True Positive (Illicit)", int(tp_sorted[min(5, len(tp_sorted) - 1)])),
        ("False Positive (Licit)", int(fp_sorted[0])),
        ("False Positive (Licit)", int(fp_sorted[min(5, len(fp_sorted) - 1)])),
    ]

    gnn_exps: list[dict[str, Any]] = []
    gnn_exp_summaries: list[dict[str, Any]] = []
    for case_type, eval_local_i in selected_cases:
        glob_i = int(eval_global_idx[eval_local_i])
        exp = explain_scratch_gnn_node(
            gcn_model,
            x_gcn_scaled,
            proc.edge_index,
            center_node=glob_i,
            num_hops=2,
            max_nodes=28,
            undirected=bool(gp.get("undirected", True)),
        )
        exp["case_type"] = case_type
        exp["tx_id"] = int(proc.tx_ids[glob_i])
        exp["time_step"] = int(proc.time_steps[glob_i])
        exp["catboost_prob"] = float(cb_probs_all[eval_local_i])
        gnn_exps.append(exp)

        top_f = np.argsort(np.abs(exp["center_feature_attr"]))[::-1][:5]
        gnn_exp_summaries.append(
            {
                "case_type": case_type,
                "tx_id": exp["tx_id"],
                "time_step": exp["time_step"],
                "gcn_prob": round(exp["base_prob"], 4),
                "catboost_prob": round(exp["catboost_prob"], 4),
                "ego_n_nodes": int(len(exp["ego_nodes_global"])),
                "ego_n_edges": int(exp["sub_edges_local"].shape[1]),
                "max_edge_delta_logit": round(float(np.max(exp["edge_importance"])) if len(exp["edge_importance"]) else 0.0, 4),
                "top_5_features": [
                    {"feature": gcn_feat_names[int(j)], "grad_x_input": round(float(exp["center_feature_attr"][int(j)]), 4)}
                    for j in top_f
                ],
            }
        )

    plot_gnn_subgraphs(gnn_exps, proc.labels, proc.tx_ids, root / "results" / "figures" / "gnn_explanations_subgraphs.png")

    # 3. Error Analysis: Pre/Post Confusion Matrices, TP/FP/FN/TN Structural Profiles, Threshold & Cost Sweep
    cm_all = compute_confusion_dict(y_test, p_cb_lab, cb_thr)
    cm_pre = compute_confusion_dict(y_test[pre_mask], p_cb_lab[pre_mask], cb_thr)
    cm_post = compute_confusion_dict(y_test[post_mask], p_cb_lab[post_mask], cb_thr)

    y_pred_lab = (p_cb_lab >= cb_thr).astype(np.int32)
    lab_global_idx = eval_global_idx[lab_in_eval]
    quadrant_profiles: dict[str, dict[str, float]] = {}
    for q_name, q_mask in [
        ("TP", (y_test == 1) & (y_pred_lab == 1)),
        ("FP", (y_test == 0) & (y_pred_lab == 1)),
        ("FN", (y_test == 1) & (y_pred_lab == 0)),
        ("TN", (y_test == 0) & (y_pred_lab == 0)),
    ]:
        g_idx = lab_global_idx[q_mask]
        quadrant_profiles[q_name] = {
            "count": int(q_mask.sum()),
            "mean_prob": round(float(p_cb_lab[q_mask].mean()), 4) if q_mask.any() else 0.0,
            "mean_time_step": round(float(t_lab[q_mask].mean()), 2) if q_mask.any() else 0.0,
            "pct_post_shutdown": round(100.0 * float((t_lab[q_mask] >= 43).mean()), 2) if q_mask.any() else 0.0,
            "mean_total_degree": round(float(profiles["total_degree"][g_idx].mean()), 3) if len(g_idx) else 0.0,
            "mean_in_degree": round(float(profiles["in_degree"][g_idx].mean()), 3) if len(g_idx) else 0.0,
            "mean_out_degree": round(float(profiles["out_degree"][g_idx].mean()), 3) if len(g_idx) else 0.0,
            "mean_nbr_illicit_frac": round(float(profiles["nbr_illicit_frac"][g_idx].mean()), 4) if len(g_idx) else 0.0,
            "mean_nbr_licit_frac": round(float(profiles["nbr_licit_frac"][g_idx].mean()), 4) if len(g_idx) else 0.0,
            "mean_nbr_unknown_frac": round(float(profiles["nbr_unknown_frac"][g_idx].mean()), 4) if len(g_idx) else 0.0,
        }

    sweep, best_by_ratio = compute_threshold_and_cost_sweep(y_test, p_cb_lab, cost_ratios=(1, 5, 10, 25))
    pd.DataFrame(sweep).to_csv(out_dir / "threshold_cost_sweep.csv", index=False)

    # Identify clean operating points (High-Precision >= 0.95, Balanced val-tuned, High-Recall >= 0.80)
    hp_cands = [r for r in sweep if r["precision"] >= 0.95]
    op_high_prec = max(hp_cands, key=lambda r: r["recall"]) if hp_cands else sweep[-1]
    hr_cands = [r for r in sweep if r["recall"] >= 0.80]
    op_high_rec = max(hr_cands, key=lambda r: r["precision"]) if hr_cands else sweep[0]
    op_balanced = min(sweep, key=lambda r: abs(r["threshold"] - cb_thr))

    summary = {
        "winning_model": "catboost",
        "val_tuned_threshold": cb_thr,
        "shap_summary": {
            "local_attribution_share": round(local_share, 4),
            "agg_attribution_share": round(agg_share, 4),
            "pre_vs_post_spearman_rho": round(rho_val, 4),
            "top_15_features": shap_df.head(15).to_dict(orient="records"),
        },
        "gnn_explanations": gnn_exp_summaries,
        "confusion_matrices": {
            "all_test_35_49": cm_all,
            "pre_shutdown_35_42": cm_pre,
            "post_shutdown_43_49": cm_post,
        },
        "quadrant_structural_profiles": quadrant_profiles,
        "operating_points": {
            "high_precision": op_high_prec,
            "balanced_val_tuned": op_balanced,
            "high_recall": op_high_rec,
        },
        "cost_sensitive_optimal": best_by_ratio,
    }
    (out_dir / "error_analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_error_and_cost(cm_pre, cm_post, sweep, root / "results" / "figures" / "error_and_cost_analysis.png")
    logger.info("Phase 8 complete! Confusion pre43 F1=%.4f vs post43 F1=%.4f", cm_pre["illicit_f1"], cm_post["illicit_f1"])


if __name__ == "__main__":
    main()
