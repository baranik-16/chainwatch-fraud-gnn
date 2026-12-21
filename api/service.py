"""In-memory artifact store, fast subgraph engine, and optional live CatBoost inference."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _resolve_project_root() -> Path:
    try:
        from chainwatch.utils.config import get_project_root

        return get_project_root()
    except ImportError:
        return Path(__file__).resolve().parent.parent


def _label_text(val: int) -> str:
    if val == 1:
        return "illicit"
    if val == 0:
        return "licit"
    return "unknown"


def _outcome(label: int, flagged: bool) -> str:
    if label == 1:
        return "tp" if flagged else "fn"
    if label == 0:
        return "fp" if flagged else "tn"
    return "unknown"


class ChainWatchStore:
    """Loads precomputed demo pack from `artifacts/` and optionally mounts live model checkpoints."""

    def __init__(
        self,
        artifacts_dir: Path | None = None,
        allow_live: bool = True,
    ) -> None:
        root = _resolve_project_root()
        self.root = root
        local_artifacts = Path(__file__).resolve().parent / "artifacts"
        if artifacts_dir is not None:
            self.artifacts_dir = artifacts_dir
        elif (local_artifacts / "overview.json").exists():
            self.artifacts_dir = local_artifacts
        else:
            self.artifacts_dir = root / "artifacts"

        # Load compact JSON artefacts
        self.overview: dict[str, Any] = json.loads(
            (self.artifacts_dir / "overview.json").read_text(encoding="utf-8")
        )
        self.models_data: dict[str, Any] = json.loads(
            (self.artifacts_dir / "models.json").read_text(encoding="utf-8")
        )
        self.drift_data: dict[str, Any] = json.loads(
            (self.artifacts_dir / "drift.json").read_text(encoding="utf-8")
        )
        self.error_data: dict[str, Any] = json.loads(
            (self.artifacts_dir / "error_analysis.json").read_text(encoding="utf-8")
        )

        self.default_model: str = self.models_data["default_model"]
        self.default_threshold: float = float(self.models_data["default_threshold"])
        self.val_thresholds: dict[str, float] = {
            k: float(v) for k, v in self.models_data["val_thresholds"].items()
        }
        self.model_families: dict[str, str] = {
            r["model"]: r["family"] for r in self.models_data["leaderboard"]
        }
        self.model_names: list[str] = [r["model"] for r in self.models_data["leaderboard"]]

        # Load test transactions (67,504 rows, steps 35..49)
        self.tx_df = pd.read_parquet(self.artifacts_dir / "test_transactions.parquet")
        self.tx_id_to_row: dict[int, int] = {
            int(tx): i for i, tx in enumerate(self.tx_df["txId"].to_numpy().tolist())
        }
        # Precompute per-row number of models flagging at their val threshold
        prob_cols = [f"prob_{m}" for m in self.model_names]
        votes = np.zeros(len(self.tx_df), dtype=np.int16)
        for m, col in zip(self.model_names, prob_cols, strict=True):
            votes += (self.tx_df[col].to_numpy() >= self.val_thresholds[m]).astype(np.int16)
        self.tx_df["model_votes_flagged"] = votes

        # Pre-slice per timestep for instant <2 ms queries
        self.step_slices: dict[int, pd.DataFrame] = {
            int(t): grp.reset_index(drop=True)
            for t, grp in self.tx_df.groupby("time_step", sort=True)
        }

        # Load directed test edges (77,512 edges) and build fast adjacency lists in txId space
        self.edges_df = pd.read_parquet(self.artifacts_dir / "test_edges.parquet")
        self.out_adj: dict[int, list[int]] = {}
        self.in_adj: dict[int, list[int]] = {}
        for u, v in zip(
            self.edges_df["src_txId"].to_numpy().tolist(),
            self.edges_df["dst_txId"].to_numpy().tolist(),
            strict=True,
        ):
            self.out_adj.setdefault(u, []).append(v)
            self.in_adj.setdefault(v, []).append(u)

        # Load compact per-node top-8 SHAP contributors
        shap_npz = np.load(self.artifacts_dir / "test_shap_top8.npz")
        self.shap_feature_names: list[str] = shap_npz["feature_names"].tolist()
        self.shap_feat_idx: np.ndarray = shap_npz["top_feat_idx"]
        self.shap_feat_vals: np.ndarray = shap_npz["top_feat_vals"]
        self.shap_tx_to_idx: dict[int, int] = {
            int(tx): i for i, tx in enumerate(shap_npz["tx_ids"].tolist())
        }

        # Optional live inference mode (requires local checkpoints + processed data)
        self.live_model: Any | None = None
        self.live_scaler: Any | None = None
        self.live_features: np.ndarray | None = None
        self.live_tx_to_idx: dict[int, int] | None = None
        self.live_inference_available: bool = False

        force_demo = os.environ.get("CHAINWATCH_DEMO_ONLY", "0") == "1"
        if allow_live and not force_demo:
            self._try_load_live_inference()

    def _try_load_live_inference(self) -> None:
        model_path = self.root / "checkpoints" / "catboost_seed42.joblib"
        scaler_path = self.root / "checkpoints" / "scaler_primary_full.joblib"
        proc_path = self.root / "data" / "processed" / "elliptic_processed.npz"
        if model_path.exists() and scaler_path.exists() and proc_path.exists():
            try:
                import joblib
            except ImportError:
                return
            self.live_model = joblib.load(model_path)
            self.live_scaler = joblib.load(scaler_path)
            data = np.load(proc_path, allow_pickle=False)
            self.live_features = data["features"]
            self.live_tx_to_idx = {int(tx): i for i, tx in enumerate(data["tx_ids"].tolist())}
            self.live_inference_available = True

    @property
    def mode(self) -> str:
        return "full_live" if self.live_inference_available else "demo_pack"

    def get_timesteps_summary(self) -> list[dict[str, Any]]:
        cb_per_step = {
            int(r["time_step"]): r for r in self.models_data["curves"][self.default_model]["per_step"]
        }
        adapt_per_step = {
            int(r["time_step"]): r
            for r in self.drift_data["adaptation_per_step"]["sliding_window"]
        }
        out: list[dict[str, Any]] = []
        for diag in self.drift_data["per_step_diagnostics"]:
            t = int(diag["time_step"])
            df_t = self.step_slices[t]
            prob_col = f"prob_{self.default_model}"
            flagged = int((df_t[prob_col].to_numpy() >= self.default_threshold).sum())
            out.append(
                {
                    "time_step": t,
                    "n_nodes": int(diag["n_nodes"]),
                    "n_labelled": int(diag["n_labelled"]),
                    "n_illicit": int(diag["n_illicit"]),
                    "illicit_rate_labelled": float(diag["illicit_rate_labelled"]),
                    "is_shutdown_regime": t >= 43,
                    "local_mean_psi": float(diag["local_mean_psi"]),
                    "agg_mean_psi": float(diag["agg_mean_psi"]),
                    "all_mean_psi": float(diag["all_mean_psi"]),
                    "embedding_mean_ks": float(diag["embedding_mean_ks"]),
                    "static_pr_auc": float(cb_per_step[t]["pr_auc"]),
                    "static_illicit_f1": float(cb_per_step[t]["illicit_f1"]),
                    "adaptive_pr_auc": float(adapt_per_step[t]["pr_auc"]),
                    "flagged_count_default": flagged,
                }
            )
        return out

    def query_timestep_transactions(
        self,
        time_step: int,
        model: str | None = None,
        threshold: float | None = None,
        filter_mode: str = "all",
        search_tx: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> dict[str, Any]:
        if time_step not in self.step_slices:
            raise KeyError(f"Time step {time_step} not in test range 35..49")
        m_name = model or self.default_model
        if m_name not in self.model_families:
            raise KeyError(f"Unknown model: {m_name}")
        thr = self.val_thresholds[m_name] if threshold is None else float(threshold)

        df_t = self.step_slices[time_step]
        probs = df_t[f"prob_{m_name}"].to_numpy(dtype=np.float64)
        labels = df_t["label"].to_numpy(dtype=np.int8)
        flagged = probs >= thr

        is_lab = (labels == 0) | (labels == 1)
        tp = int(((labels == 1) & flagged).sum())
        fp = int(((labels == 0) & flagged).sum())
        fn = int(((labels == 1) & (~flagged)).sum())
        tn = int(((labels == 0) & (~flagged)).sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        stats = {
            "time_step": time_step,
            "model": m_name,
            "threshold": round(thr, 4),
            "n_total": int(len(df_t)),
            "n_labelled": int(is_lab.sum()),
            "n_illicit": int((labels == 1).sum()),
            "n_flagged_total": int(flagged.sum()),
            "n_flagged_labelled": int((flagged & is_lab).sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "illicit_f1": round(f1, 4),
        }

        # Apply filter pill
        if filter_mode == "all":
            mask = np.ones(len(df_t), dtype=bool)
        elif filter_mode == "flagged":
            mask = flagged
        elif filter_mode == "illicit":
            mask = labels == 1
        elif filter_mode == "missed":
            mask = (labels == 1) & (~flagged)
        elif filter_mode == "false_alarm":
            mask = (labels == 0) & flagged
        else:
            raise ValueError(f"Unknown filter mode: {filter_mode}")

        if search_tx:
            q = search_tx.strip()
            tx_str = df_t["txId"].astype(str)
            mask = mask & tx_str.str.contains(q, regex=False).to_numpy()

        idx_match = np.nonzero(mask)[0]
        # Rank descending by risk heat (risk_score)
        order = idx_match[np.argsort(probs[idx_match])[::-1]]

        total_matching = int(len(order))
        total_pages = max(1, (total_matching + page_size - 1) // page_size)
        page_clamped = max(1, min(page, total_pages))
        start = (page_clamped - 1) * page_size
        page_idx = order[start : start + page_size]

        items: list[dict[str, Any]] = []
        sub = df_t.iloc[page_idx]
        for row_idx, r in zip(page_idx.tolist(), sub.itertuples(index=False), strict=True):
            p_val = float(probs[row_idx])
            lab = int(r.label)
            flg = bool(flagged[row_idx])
            items.append(
                {
                    "txId": int(r.txId),
                    "time_step": int(r.time_step),
                    "label": lab,
                    "label_text": _label_text(lab),
                    "risk_score": round(p_val, 5),
                    "flagged": flg,
                    "outcome": _outcome(lab, flg),
                    "in_degree": int(r.in_degree),
                    "out_degree": int(r.out_degree),
                    "total_degree": int(r.total_degree),
                    "nbr_illicit_count": int(r.nbr_illicit_count),
                    "nbr_licit_count": int(r.nbr_licit_count),
                    "model_votes_flagged": int(r.model_votes_flagged),
                    "total_models": len(self.model_names),
                }
            )

        return {
            "stats": stats,
            "filter": filter_mode,
            "total_matching": total_matching,
            "page": page_clamped,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": items,
        }

    def get_transaction_detail(self, tx_id: int, model: str | None = None) -> dict[str, Any]:
        if tx_id not in self.tx_id_to_row:
            raise KeyError(f"Transaction {tx_id} not found in test period (steps 35..49).")
        m_name = model or self.default_model
        if m_name not in self.model_families:
            raise KeyError(f"Unknown model: {m_name}")

        row = self.tx_df.iloc[self.tx_id_to_row[tx_id]]
        lab = int(row["label"])
        thr = self.val_thresholds[m_name]
        risk = float(row[f"prob_{m_name}"])
        flg = risk >= thr

        votes = [
            {
                "model": m,
                "family": self.model_families[m],
                "risk_score": round(float(row[f"prob_{m}"]), 5),
                "threshold": round(self.val_thresholds[m], 4),
                "flagged": bool(float(row[f"prob_{m}"]) >= self.val_thresholds[m]),
            }
            for m in self.model_names
        ]

        if tx_id in self.shap_tx_to_idx:
            s_i = self.shap_tx_to_idx[tx_id]
            f_idxs = self.shap_feat_idx[s_i]
            f_vals = self.shap_feat_vals[s_i]
            shap_source = "node_exact"
            shap_list = [
                {
                    "feature": self.shap_feature_names[int(fi)],
                    "group": "local" if self.shap_feature_names[int(fi)].startswith("f_local_") else "agg",
                    "shap_value": round(float(fv), 5),
                }
                for fi, fv in zip(f_idxs.tolist(), f_vals.tolist(), strict=True)
            ]
        else:
            shap_source = "global_fallback"
            shap_list = [
                {
                    "feature": item["feature"],
                    "group": item["group"],
                    "shap_value": round(float(item["mean_abs_shap"]), 5),
                }
                for item in self.error_data["shap_summary"]["top_15_features"][:8]
            ]

        return {
            "txId": int(tx_id),
            "time_step": int(row["time_step"]),
            "label": lab,
            "label_text": _label_text(lab),
            "primary_model": m_name,
            "risk_score": round(risk, 5),
            "threshold": round(thr, 4),
            "flagged": flg,
            "outcome": _outcome(lab, flg),
            "in_degree": int(row["in_degree"]),
            "out_degree": int(row["out_degree"]),
            "total_degree": int(row["total_degree"]),
            "nbr_illicit_count": int(row["nbr_illicit_count"]),
            "nbr_licit_count": int(row["nbr_licit_count"]),
            "model_votes": votes,
            "shap_source": shap_source,
            "shap_contributors": shap_list,
        }

    def get_neighbors(
        self,
        tx_id: int,
        hops: int = 2,
        max_nodes: int = 60,
        model: str | None = None,
    ) -> dict[str, Any]:
        if tx_id not in self.tx_id_to_row:
            raise KeyError(f"Transaction {tx_id} not found in test period.")
        m_name = model or self.default_model
        prob_col = f"prob_{m_name}"

        visited: dict[int, int] = {tx_id: 0}
        queue: deque[int] = deque([tx_id])
        truncated = False

        while queue:
            curr = queue.popleft()
            depth = visited[curr]
            if depth >= hops:
                continue
            nbrs = self.out_adj.get(curr, []) + self.in_adj.get(curr, [])
            for nb in nbrs:
                if nb not in visited:
                    if len(visited) >= max_nodes:
                        truncated = True
                        break
                    visited[nb] = depth + 1
                    queue.append(nb)
            if truncated:
                break

        node_set = set(visited.keys())
        nodes_out: list[dict[str, Any]] = []
        for nid, hop in sorted(visited.items(), key=lambda kv: (kv[1], kv[0])):
            r = self.tx_df.iloc[self.tx_id_to_row[nid]]
            lab = int(r["label"])
            nodes_out.append(
                {
                    "txId": int(nid),
                    "label": lab,
                    "label_text": _label_text(lab),
                    "risk_score": round(float(r[prob_col]), 5),
                    "hop": int(hop),
                    "degree": int(r["total_degree"]),
                    "is_center": nid == tx_id,
                }
            )

        edges_out: list[dict[str, int]] = []
        seen_e: set[tuple[int, int]] = set()
        for u in node_set:
            for v in self.out_adj.get(u, []):
                if v in node_set and (u, v) not in seen_e:
                    seen_e.add((u, v))
                    edges_out.append({"source": int(u), "target": int(v)})

        center_step = int(self.tx_df.iloc[self.tx_id_to_row[tx_id]]["time_step"])
        return {
            "center_txId": int(tx_id),
            "time_step": center_step,
            "hops": hops,
            "n_nodes": len(nodes_out),
            "n_edges": len(edges_out),
            "truncated": truncated,
            "nodes": nodes_out,
            "edges": edges_out,
        }

    def run_predict(
        self, tx_id: int | None = None, features: list[float] | None = None
    ) -> dict[str, Any]:
        """Run live CatBoost inference if checkpoints + processed data exist, else fallback cleanly."""
        if not self.live_inference_available:
            cached_score = None
            cached_flag = None
            if tx_id is not None and tx_id in self.tx_id_to_row:
                cached_score = round(
                    float(self.tx_df.iloc[self.tx_id_to_row[tx_id]][f"prob_{self.default_model}"]), 5
                )
                cached_flag = cached_score >= self.default_threshold
            return {
                "live_inference_available": False,
                "mode": "demo_pack",
                "model": self.default_model,
                "threshold": self.default_threshold,
                "txId": tx_id,
                "risk_score": cached_score,
                "flagged": cached_flag,
                "latency_ms": None,
                "shap_contributors": [],
                "message": (
                    "Running in demo-pack mode (no local data/processed or checkpoints mounted). "
                    + (
                        "Returned precomputed test-period risk score from artifacts/."
                        if cached_score is not None
                        else "Download the Elliptic dataset and run Phase 6 to enable live scoring for arbitrary feature vectors."
                    )
                ),
            }

        assert self.live_model is not None and self.live_scaler is not None
        t0 = time.perf_counter()
        if features is not None:
            if len(features) != 165:
                raise ValueError(f"Expected 165 features (93 local + 72 agg), got {len(features)}")
            x_raw = np.asarray(features, dtype=np.float32).reshape(1, -1)
        elif tx_id is not None:
            assert self.live_tx_to_idx is not None and self.live_features is not None
            if tx_id not in self.live_tx_to_idx:
                raise KeyError(f"txId {tx_id} not found in processed Elliptic dataset.")
            x_raw = self.live_features[self.live_tx_to_idx[tx_id]].reshape(1, -1)
        else:
            raise ValueError("Provide either `txId` or 165-element `features` array.")

        x_sc = self.live_scaler.transform(x_raw).astype(np.float32)
        prob = float(self.live_model.predict_proba(x_sc)[0, 1])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Include exact SHAP if cached for this txId
        shap_list: list[dict[str, Any]] = []
        if tx_id is not None and tx_id in self.shap_tx_to_idx:
            s_i = self.shap_tx_to_idx[tx_id]
            shap_list = [
                {
                    "feature": self.shap_feature_names[int(fi)],
                    "group": "local" if self.shap_feature_names[int(fi)].startswith("f_local_") else "agg",
                    "shap_value": round(float(fv), 5),
                }
                for fi, fv in zip(
                    self.shap_feat_idx[s_i].tolist(), self.shap_feat_vals[s_i].tolist(), strict=True
                )
            ]

        return {
            "live_inference_available": True,
            "mode": "full_live",
            "model": self.default_model,
            "threshold": self.default_threshold,
            "txId": tx_id,
            "risk_score": round(prob, 5),
            "flagged": prob >= self.default_threshold,
            "latency_ms": round(latency_ms, 3),
            "shap_contributors": shap_list,
            "message": "Live CatBoost inference executed on local scaled feature vector.",
        }


@lru_cache(maxsize=1)
def get_store() -> ChainWatchStore:
    return ChainWatchStore()
