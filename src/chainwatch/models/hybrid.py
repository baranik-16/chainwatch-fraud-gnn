"""Hybrid GNN + XGBoost model: frozen from-scratch GNN embeddings concatenated with raw features."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from xgboost import XGBClassifier

from chainwatch.models.gnn_scratch import ScratchGraphSAGE
from chainwatch.training.gnn_trainer import (
    GNNTrainConfig,
    extract_gnn_embeddings,
    train_full_graph_gnn,
)


@dataclass
class HybridGNNXGBoost:
    """Two-stage leakage-free hybrid: ScratchGraphSAGE encoder -> `[X_raw || Z_gnn]` -> XGBoost."""

    hidden_channels: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    gnn_epochs: int = 120
    gnn_lr: float = 3e-3
    xgb_params: dict[str, Any] | None = None
    seed: int = 42

    encoder_: ScratchGraphSAGE | None = None
    xgb_: XGBClassifier | None = None
    train_seconds_: float = 0.0

    def fit(
        self,
        x_scaled: np.ndarray,
        labels: np.ndarray,
        train_edge_index: torch.Tensor,
        train_labelled_mask: np.ndarray,
        val_edge_index: torch.Tensor | None = None,
        val_labelled_mask: np.ndarray | None = None,
    ) -> HybridGNNXGBoost:
        t0 = time.perf_counter()
        encoder = ScratchGraphSAGE(
            in_channels=x_scaled.shape[1],
            hidden_channels=self.hidden_channels,
            num_layers=self.num_layers,
            dropout=self.dropout,
            norm="layer",
            residual=True,
            raw_skip=False,
        )
        gnn_cfg = GNNTrainConfig(
            lr=self.gnn_lr,
            epochs=self.gnn_epochs,
            patience=25,
            seed=self.seed,
        )
        res = train_full_graph_gnn(
            model=encoder,
            x=x_scaled,
            labels=labels,
            train_edge_index=train_edge_index,
            train_labelled_mask=train_labelled_mask,
            val_edge_index=val_edge_index,
            val_labelled_mask=val_labelled_mask,
            config=gnn_cfg,
        )
        self.encoder_ = res.model

        # Extract training embeddings strictly using training graph
        z_train = extract_gnn_embeddings(
            self.encoder_, x_scaled, train_edge_index, mask=train_labelled_mask
        )
        x_hybrid_tr = np.hstack([x_scaled[train_labelled_mask], z_train])
        y_tr = labels[train_labelled_mask]

        n_pos = max(1, int((y_tr == 1).sum()))
        n_neg = max(1, int((y_tr == 0).sum()))
        params: dict[str, Any] = {
            "n_estimators": 350,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": n_neg / n_pos,
            "tree_method": "hist",
            "eval_metric": "aucpr",
            "random_state": self.seed,
            "n_jobs": -1,
        }
        if self.xgb_params:
            params.update(self.xgb_params)

        self.xgb_ = XGBClassifier(**params)
        self.xgb_.fit(x_hybrid_tr, y_tr)
        self.train_seconds_ = time.perf_counter() - t0
        return self

    def predict_proba(
        self,
        x_scaled: np.ndarray,
        eval_edge_index: torch.Tensor,
        eval_mask: np.ndarray,
    ) -> np.ndarray:
        if self.encoder_ is None or self.xgb_ is None:
            raise RuntimeError("HybridGNNXGBoost must be fit before predict_proba.")
        z_eval = extract_gnn_embeddings(
            self.encoder_, x_scaled, eval_edge_index, mask=eval_mask
        )
        x_hybrid_ev = np.hstack([x_scaled[eval_mask], z_eval])
        return np.asarray(self.xgb_.predict_proba(x_hybrid_ev)[:, 1], dtype=np.float64)
