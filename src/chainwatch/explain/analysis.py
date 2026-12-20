"""SHAP summarization, from-scratch GNN edge/node attribution, and cost-sensitive error analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from chainwatch.data.graph import extract_ego_subgraph


def explain_scratch_gnn_node(
    model: torch.nn.Module,
    x_scaled: np.ndarray,
    full_edge_index: np.ndarray,
    center_node: int,
    num_hops: int = 2,
    max_nodes: int = 40,
    undirected: bool = True,
) -> dict[str, Any]:
    """Explain a single node prediction of our from-scratch GNN via gradient & edge-occlusion attribution.

    - Node feature importance: `|x_c * d(logit_c)/d(x_c)|` on the ego-subgraph.
    - Edge importance: counterfactual `|logit_base - logit_without_edge|` for every edge in the ego-subgraph.
    """
    dev = next(model.parameters()).device
    model.eval()

    ego_nodes, sub_edges_dir = extract_ego_subgraph(
        full_edge_index, center_node=center_node, num_hops=num_hops, max_nodes=max_nodes
    )
    remap = {int(g): i for i, g in enumerate(ego_nodes.tolist())}
    center_local = remap[int(center_node)]

    src_l = np.array([remap[int(u)] for u in sub_edges_dir[0].tolist()], dtype=np.int64)
    dst_l = np.array([remap[int(v)] for v in sub_edges_dir[1].tolist()], dtype=np.int64)

    def _to_model_edges(s: np.ndarray, d: np.ndarray) -> torch.Tensor:
        if len(s) == 0:
            return torch.empty((2, 0), dtype=torch.long, device=dev)
        if undirected:
            s_u = np.concatenate([s, d])
            d_u = np.concatenate([d, s])
            return torch.from_numpy(np.vstack([s_u, d_u])).to(dev)
        return torch.from_numpy(np.vstack([s, d])).to(dev)

    x_sub = torch.from_numpy(x_scaled[ego_nodes].astype(np.float32)).to(dev)
    x_sub.requires_grad_(True)
    e_full = _to_model_edges(src_l, dst_l)

    logits = model(x_sub, e_full)
    center_logit = logits[center_local]
    base_logit = float(center_logit.item())
    base_prob = float(torch.sigmoid(center_logit).item())

    # Gradient x Input attribution for the center node and every node in ego-subgraph
    center_logit.backward()
    grad_x_inp = (x_sub.grad * x_sub).detach().cpu().numpy()
    node_salience = np.linalg.norm(grad_x_inp, axis=1)
    center_feat_attr = grad_x_inp[center_local]

    # Counterfactual edge-occlusion importance for every directed edge in the ego-subgraph
    edge_scores: list[float] = []
    x_det = x_sub.detach()
    with torch.no_grad():
        for k in range(len(src_l)):
            keep = np.ones(len(src_l), dtype=bool)
            keep[k] = False
            e_occ = _to_model_edges(src_l[keep], dst_l[keep])
            occ_logit = float(model(x_det, e_occ)[center_local].item())
            edge_scores.append(abs(base_logit - occ_logit))

    return {
        "center_global": int(center_node),
        "center_local": int(center_local),
        "ego_nodes_global": ego_nodes,
        "sub_edges_local": np.vstack([src_l, dst_l]) if len(src_l) > 0 else np.empty((2, 0), dtype=np.int64),
        "base_logit": base_logit,
        "base_prob": base_prob,
        "node_salience": node_salience,
        "center_feature_attr": center_feat_attr,
        "edge_importance": np.array(edge_scores, dtype=np.float64),
    }


def compute_confusion_dict(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, int | float]:
    y_pred = (y_prob >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "illicit_f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def compute_threshold_and_cost_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_ratios: tuple[int, ...] = (1, 5, 10, 25),
) -> tuple[list[dict[str, float]], dict[str, dict[str, float]]]:
    """Sweep thresholds `0.05..0.95` and compute expected cost per 1,000 tx for each FN:FP cost ratio."""
    thresholds = np.linspace(0.05, 0.95, 37)
    n = max(1, len(y_true))
    sweep: list[dict[str, float]] = []

    for thr in thresholds:
        cm = compute_confusion_dict(y_true, y_prob, float(thr))
        row: dict[str, float] = {
            "threshold": round(float(thr), 4),
            "precision": cm["precision"],
            "recall": cm["recall"],
            "illicit_f1": cm["illicit_f1"],
            "flagged_rate": float((cm["tp"] + cm["fp"]) / n),
            "tp": float(cm["tp"]),
            "fp": float(cm["fp"]),
            "fn": float(cm["fn"]),
        }
        for r in cost_ratios:
            row[f"cost_per_1k_r{r}"] = float((r * cm["fn"] + cm["fp"]) * 1000.0 / n)
        sweep.append(row)

    best_by_ratio: dict[str, dict[str, float]] = {}
    for r in cost_ratios:
        key = f"cost_per_1k_r{r}"
        best_row = min(sweep, key=lambda d: d[key])
        default_row = min(sweep, key=lambda d: abs(d["threshold"] - 0.5))
        best_by_ratio[f"{r}:1"] = {
            "cost_ratio_fn_to_fp": float(r),
            "optimal_threshold": best_row["threshold"],
            "optimal_cost_per_1k": round(best_row[key], 3),
            "default_050_cost_per_1k": round(default_row[key], 3),
            "cost_reduction_pct": round(
                100.0 * (default_row[key] - best_row[key]) / max(1e-9, default_row[key]), 2
            ),
            "precision": round(best_row["precision"], 4),
            "recall": round(best_row["recall"], 4),
            "illicit_f1": round(best_row["illicit_f1"], 4),
        }

    return sweep, best_by_ratio
