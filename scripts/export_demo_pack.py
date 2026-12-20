"""Phase 9: Export compact (<50 MB) compressed demo pack into `artifacts/`."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from chainwatch.data.pipeline import load_processed
from chainwatch.training.metrics import compute_ece
from chainwatch.utils.config import get_project_root
from chainwatch.utils.logging import get_logger


def _downsample_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_points: int = 80,
) -> list[dict[str, float]]:
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    n = len(prec)
    idx = np.linspace(0, n - 1, min(max_points, n), dtype=int)
    idx = np.unique(idx)
    pts: list[dict[str, float]] = []
    for i in idx:
        t_val = float(thr[min(int(i), len(thr) - 1)]) if len(thr) > 0 else 0.5
        pts.append(
            {
                "recall": round(float(rec[i]), 5),
                "precision": round(float(prec[i]), 5),
                "threshold": round(t_val, 5),
            }
        )
    return pts


def main() -> None:
    logger = get_logger("chainwatch.export_demo_pack")
    root = get_project_root()
    art_dir = root / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    proc = load_processed(root / "data" / "processed" / "elliptic_processed.npz")
    eda_summary = json.loads((root / "results" / "eda" / "summary.json").read_text(encoding="utf-8"))
    lb_details = json.loads((root / "results" / "leaderboard_details.json").read_text(encoding="utf-8"))
    best_params = json.loads((root / "results" / "tuning" / "best_params.json").read_text(encoding="utf-8"))
    drift_summary = json.loads((root / "results" / "drift" / "drift_summary.json").read_text(encoding="utf-8"))
    error_analysis = json.loads((root / "results" / "explain" / "error_analysis.json").read_text(encoding="utf-8"))
    preds_npz = np.load(root / "data" / "processed" / "phase6_test_predictions.npz")
    shap_npz = np.load(root / "data" / "processed" / "phase8_test_shap_top8.npz")

    # 1. Build test_transactions.parquet (all 67,504 test nodes, steps 35..49)
    eval_mask = proc.time_steps >= 35
    eval_global_idx = np.nonzero(eval_mask)[0]
    tx_ids = preds_npz["eval_all_tx_ids"].astype(np.int64)
    time_steps = preds_npz["eval_all_time_steps"].astype(np.int16)
    labels = preds_npz["eval_all_labels"].astype(np.int8)

    # Compute exact degrees and 1-hop neighbour label counts for every node
    in_deg = np.zeros(proc.n_nodes, dtype=np.int16)
    out_deg = np.zeros(proc.n_nodes, dtype=np.int16)
    nbr_ill = np.zeros(proc.n_nodes, dtype=np.int16)
    nbr_lic = np.zeros(proc.n_nodes, dtype=np.int16)
    src_all, dst_all = proc.edge_index[0], proc.edge_index[1]
    np.add.at(out_deg, src_all, 1)
    np.add.at(in_deg, dst_all, 1)
    for u_a, v_a in [(src_all, dst_all), (dst_all, src_all)]:
        v_lab = proc.labels[v_a]
        np.add.at(nbr_ill, u_a, (v_lab == 1).astype(np.int16))
        np.add.at(nbr_lic, u_a, (v_lab == 0).astype(np.int16))

    tx_data: dict[str, Any] = {
        "txId": tx_ids,
        "time_step": time_steps,
        "label": labels,
        "in_degree": in_deg[eval_global_idx],
        "out_degree": out_deg[eval_global_idx],
        "total_degree": (in_deg[eval_global_idx] + out_deg[eval_global_idx]).astype(np.int16),
        "nbr_illicit_count": nbr_ill[eval_global_idx],
        "nbr_licit_count": nbr_lic[eval_global_idx],
    }

    model_names = [r["model"] for r in lb_details["leaderboard"]]
    for m_name in model_names:
        tx_data[f"prob_{m_name}"] = np.round(preds_npz[f"prob_{m_name}"].astype(np.float32), 5)

    tx_df = pd.DataFrame(tx_data)
    tx_df.to_parquet(art_dir / "test_transactions.parquet", index=False, compression="zstd")

    # 2. Build test_edges.parquet (all directed payment edges in steps 35..49)
    in_test_edge = (proc.time_steps[src_all] >= 35) & (proc.time_steps[dst_all] >= 35)
    edges_df = pd.DataFrame(
        {
            "src_txId": proc.tx_ids[src_all[in_test_edge]].astype(np.int64),
            "dst_txId": proc.tx_ids[dst_all[in_test_edge]].astype(np.int64),
            "time_step": proc.time_steps[src_all[in_test_edge]].astype(np.int16),
        }
    )
    edges_df.to_parquet(art_dir / "test_edges.parquet", index=False, compression="zstd")

    # 3. Copy compact per-node top-8 SHAP pack
    np.savez_compressed(
        art_dir / "test_shap_top8.npz",
        tx_ids=shap_npz["tx_ids"].astype(np.int64),
        top_feat_idx=shap_npz["top_feat_idx"].astype(np.int16),
        top_feat_vals=np.round(shap_npz["top_feat_vals"].astype(np.float32), 5),
        feature_names=shap_npz["feature_names"],
    )

    # 4. Precompute PR curves + Calibration reliability curves for every model
    lab_mask = (labels == 0) | (labels == 1)
    y_test = labels[lab_mask]
    curves_by_model: dict[str, Any] = {}
    for m_name in model_names:
        probs = preds_npz[f"prob_{m_name}"][lab_mask].astype(np.float64)
        ece, bins = compute_ece(y_test, probs, n_bins=10)
        curves_by_model[m_name] = {
            "pr_curve": _downsample_pr_curve(y_test, probs, max_points=75),
            "ece": round(ece, 5),
            "reliability_bins": [
                {k: round(float(v), 5) if isinstance(v, float) else int(v) for k, v in b.items()}
                for b in bins
            ],
            "per_step": lb_details["per_step_metrics"][m_name],
        }

    models_payload = {
        "n_trials_per_model": lb_details["n_trials_per_model"],
        "eval_seeds": lb_details["eval_seeds"],
        "default_model": "catboost",
        "default_threshold": float(lb_details["val_thresholds"]["catboost"]),
        "ensemble_weights": lb_details["ensemble_weights"],
        "val_thresholds": lb_details["val_thresholds"],
        "best_params": {k: v["params"] for k, v in best_params.items()},
        "leaderboard": lb_details["leaderboard"],
        "paired_bootstrap_tests_top3": lb_details["paired_bootstrap_tests_top3"],
        "curves": curves_by_model,
    }
    (art_dir / "models.json").write_text(json.dumps(models_payload, indent=2), encoding="utf-8")

    # 5. Export drift.json & error_analysis.json
    (art_dir / "drift.json").write_text(json.dumps(drift_summary, indent=2), encoding="utf-8")
    (art_dir / "error_analysis.json").write_text(json.dumps(error_analysis, indent=2), encoding="utf-8")

    # 6. Export overview.json (fast single-call payload for Home / Overview screen)
    winner = lb_details["leaderboard"][0]
    best_gnn = next(r for r in lb_details["leaderboard"] if r["family"] == "gnn_scratch")
    best_hybrid = next(r for r in lb_details["leaderboard"] if r["family"] == "hybrid")
    static_drift = next(r for r in drift_summary["adaptation_summary"] if r["strategy"] == "static_1_34")
    best_adapt = max(drift_summary["adaptation_summary"], key=lambda r: r["overall_pr_auc"])

    overview_payload = {
        "dataset": {
            "name": "Elliptic Bitcoin Dataset",
            "n_nodes": eda_summary["n_nodes"],
            "n_edges": eda_summary["n_edges"],
            "n_time_steps": eda_summary["n_time_steps"],
            "n_local_features": eda_summary["n_local_features"],
            "n_agg_features": eda_summary["n_agg_features"],
            "n_illicit": eda_summary["class_counts"]["illicit"],
            "n_licit": eda_summary["class_counts"]["licit"],
            "n_unknown": eda_summary["class_counts"]["unknown"],
            "illicit_rate_all": eda_summary["class_fractions_all_nodes"]["illicit"],
            "illicit_rate_labelled": eda_summary["illicit_rate_among_labelled"],
            "test_steps": [35, 49],
            "test_nodes_total": int(len(tx_df)),
            "test_edges_total": int(len(edges_df)),
            "test_labelled": eda_summary["split_counts"]["test_35_49_labelled"],
            "test_illicit": eda_summary["split_counts"]["test_35_49_illicit"],
        },
        "headline_models": {
            "overall_best": winner,
            "best_hybrid": best_hybrid,
            "best_pure_gnn": best_gnn,
        },
        "leaderboard_preview": lb_details["leaderboard"][:6],
        "drift_highlight": {
            "shutdown_step": 43,
            "static_pr_auc": round(float(static_drift["overall_pr_auc"]), 4),
            "static_post43_pr_auc": round(float(static_drift["post_shutdown_pr_auc_mean"]), 4),
            "best_adaptive_strategy": best_adapt["strategy"],
            "adaptive_pr_auc": round(float(best_adapt["overall_pr_auc"]), 4),
            "adaptive_post43_pr_auc": round(float(best_adapt["post_shutdown_pr_auc_mean"]), 4),
        },
        "shap_highlight": {
            "local_share": error_analysis["shap_summary"]["local_attribution_share"],
            "agg_share": error_analysis["shap_summary"]["agg_attribution_share"],
            "top_features": error_analysis["shap_summary"]["top_15_features"][:6],
        },
    }
    (art_dir / "overview.json").write_text(json.dumps(overview_payload, indent=2), encoding="utf-8")

    # 7. Check total size (<50 MB) and write artifacts/README.md
    files = sorted(p for p in art_dir.iterdir() if p.is_file() and p.name != "README.md")
    total_bytes = sum(p.stat().st_size for p in files)
    total_mb = total_bytes / (1024 * 1024)
    if total_mb >= 50.0:
        raise RuntimeError(f"Artifacts directory exceeded 50 MB limit: {total_mb:.2f} MB")

    lines = [
        "# ChainWatch Precomputed Demo Pack (`artifacts/`)",
        "",
        f"Total size: **{total_mb:.2f} MB** (strictly under the 50 MB budget). "
        "This self-contained pack lets the FastAPI backend and React web UI run cleanly even when "
        "`data/raw/` and `data/processed/` are not present on disk.",
        "",
        "## Included Files",
        "",
        "| File | Size | Contents |",
        "| --- | ---: | --- |",
    ]
    desc_map = {
        "test_transactions.parquet": "All 67,504 test-period transactions (steps 35–49), degrees, neighbour class counts, and risk scores for all 11 models (Zstd Parquet).",
        "test_edges.parquet": "All 77,512 directed payment-flow edges across steps 35–49 for live 1–2 hop ego-subgraph extraction (Zstd Parquet).",
        "test_shap_top8.npz": "Top-8 CatBoost TreeSHAP contributors for 100% of labelled test nodes (16,670) plus the top 1,500 highest-risk unlabelled test nodes (18,170 total).",
        "models.json": "11-model leaderboard with 95% bootstrap CIs, paired statistical tests, ensemble weights, PR curves, reliability bins, and per-step curves.",
        "drift.json": "Per-step local/agg PSI & KS, GNN embedding drift, top drifted features, and all 6 causal adaptation strategies.",
        "error_analysis.json": "Global SHAP summary, ScratchGCN subgraph cases, pre/post-shutdown confusion matrices, quadrant profiles, and cost-sensitive sweep.",
        "overview.json": "Single-request summary payload for the Overview screen.",
    }
    for p in files:
        sz_kb = p.stat().st_size / 1024.0
        sz_str = f"{sz_kb / 1024.0:.2f} MB" if sz_kb >= 1024.0 else f"{sz_kb:.1f} KB"
        lines.append(f"| `{p.name}` | {sz_str} | {desc_map.get(p.name, '')} |")

    lines.extend(
        [
            "",
            "## Sampling Policy",
            "- **Transactions & Edges (steps 35–49):** **0% downsampling** — 100% of the 67,504 test transactions and 77,512 directed test edges are included.",
            "- **Per-Node SHAP:** Included for 100% of all 16,670 labelled test transactions plus the top 1,500 highest-risk unlabelled transactions (18,170 nodes). Remaining low-risk unlabelled transactions display global SHAP drivers or live TreeSHAP when local checkpoints exist.",
            "- **Raw Anonymised Features:** Excluded from `artifacts/` to respect dataset redistribution terms and keep the repo lightweight; live `/predict` uses `data/processed/` when present locally.",
        ]
    )
    (art_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Exported demo pack to %s (total %.2f MB across %d files)", art_dir, total_mb, len(files))


if __name__ == "__main__":
    main()
