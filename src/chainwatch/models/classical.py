"""Classical ML baselines, PyTorch MLP, and naive degree heuristic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from chainwatch.training.metrics import compute_binary_metrics
from chainwatch.utils.seed import seed_everything


@dataclass
class DegreeHeuristic:
    """Naive topology-only baseline scoring lower-degree transactions as higher risk.

    EDA showed illicit nodes have lower mean total degree (2.01) than licit nodes (3.10).
    This baseline produces a continuous score `1 / (1 + total_degree)` and calibrates its
    threshold strictly on the training split to match empirical precision/recall trade-off.
    """

    threshold_: float = 0.5

    @staticmethod
    def compute_degrees(edge_index: np.ndarray, n_nodes: int) -> np.ndarray:
        deg = np.zeros(n_nodes, dtype=np.float32)
        np.add.at(deg, edge_index[0], 1.0)
        np.add.at(deg, edge_index[1], 1.0)
        return deg

    @staticmethod
    def score_from_degrees(degrees: np.ndarray) -> np.ndarray:
        return (1.0 / (1.0 + degrees)).astype(np.float64)

    def fit(self, degrees_train: np.ndarray, y_train: np.ndarray) -> DegreeHeuristic:
        scores = self.score_from_degrees(degrees_train)
        illicit_rate = float(np.mean(y_train == 1))
        self.threshold_ = float(np.quantile(scores, max(0.0, 1.0 - illicit_rate)))
        return self

    def predict_proba(self, degrees: np.ndarray) -> np.ndarray:
        return self.score_from_degrees(degrees)


class TabularMLP(nn.Module):
    """Residual-free feedforward MLP with BatchNorm and Dropout for tabular features."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PyTorchMLPClassifier:
    """Scikit-learn-style wrapper around TabularMLP with CUDA + class-weighted BCE."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (256, 128),
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        epochs: int = 40,
        patience: int = 8,
        use_class_weight: bool = True,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.use_class_weight = use_class_weight
        self.seed = seed
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_: TabularMLP | None = None

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> PyTorchMLPClassifier:
        seed_everything(self.seed)
        self.model_ = TabularMLP(
            in_dim=x_train.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

        n_pos = max(1, int((y_train == 1).sum()))
        n_neg = max(1, int((y_train == 0).sum()))
        pos_weight = torch.tensor(
            [n_neg / n_pos if self.use_class_weight else 1.0],
            dtype=torch.float32,
            device=self.device,
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        ds = TensorDataset(
            torch.from_numpy(x_train.astype(np.float32, copy=False)),
            torch.from_numpy(y_train.astype(np.float32, copy=False)),
        )
        g = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, generator=g, drop_last=False)

        best_val = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        stale = 0

        for _epoch in range(self.epochs):
            self.model_.train()
            for xb, yb in loader:
                if len(xb) < 2:
                    continue
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model_(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=2.0)
                optimizer.step()
            scheduler.step()

            if x_val is not None and y_val is not None:
                val_probs = self.predict_proba(x_val)
                val_pr_auc = compute_binary_metrics(y_val, val_probs)["pr_auc"]
                if val_pr_auc > best_val + 1e-4:
                    best_val = val_pr_auc
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("MLP has not been fit yet.")
        self.model_.eval()
        probs: list[np.ndarray] = []
        batch = 4096
        for start in range(0, len(x), batch):
            xb = torch.from_numpy(x[start : start + batch].astype(np.float32, copy=False)).to(
                self.device
            )
            p = torch.sigmoid(self.model_(xb)).cpu().numpy()
            probs.append(p)
        return np.concatenate(probs).astype(np.float64)


def build_classical_model(
    model_name: str,
    seed: int = 42,
    y_train: np.ndarray | None = None,
    use_class_weight: bool = True,
    overrides: dict[str, Any] | None = None,
) -> Any:
    """Factory for classical tabular models with uniform imbalance handling."""
    overrides = overrides or {}
    pos_ratio = 1.0
    if y_train is not None and use_class_weight:
        n_pos = max(1, int((y_train == 1).sum()))
        n_neg = max(1, int((y_train == 0).sum()))
        pos_ratio = n_neg / n_pos

    if model_name == "logistic_regression":
        params = {
            "max_iter": 1000,
            "class_weight": "balanced" if use_class_weight else None,
            "random_state": seed,
            "solver": "lbfgs",
        }
        params.update(overrides)
        return LogisticRegression(**params)

    if model_name == "random_forest":
        params = {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_leaf": 2,
            "class_weight": "balanced_subsample" if use_class_weight else None,
            "random_state": seed,
            "n_jobs": -1,
        }
        params.update(overrides)
        return RandomForestClassifier(**params)

    if model_name == "xgboost":
        params = {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": pos_ratio if use_class_weight else 1.0,
            "tree_method": "hist",
            "eval_metric": "aucpr",
            "random_state": seed,
            "n_jobs": -1,
        }
        params.update(overrides)
        return XGBClassifier(**params)

    if model_name == "lightgbm":
        params = {
            "n_estimators": 300,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "class_weight": "balanced" if use_class_weight else None,
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        params.update(overrides)
        return LGBMClassifier(**params)

    if model_name == "catboost":
        params = {
            "iterations": 500,
            "depth": 6,
            "learning_rate": 0.05,
            "auto_class_weights": "Balanced" if use_class_weight else None,
            "random_seed": seed,
            "verbose": 0,
            "thread_count": -1,
            "allow_writing_files": False,
        }
        params.update(overrides)
        return CatBoostClassifier(**params)

    if model_name == "mlp":
        params = {
            "hidden_dims": (256, 128),
            "dropout": 0.3,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 512,
            "epochs": 40,
            "patience": 8,
            "use_class_weight": use_class_weight,
            "seed": seed,
        }
        params.update(overrides)
        return PyTorchMLPClassifier(**params)

    raise ValueError(f"Unknown classical model: {model_name}")


def predict_positive_proba(model: Any, x: np.ndarray) -> np.ndarray:
    """Return 1D positive-class probabilities from any classical model."""
    if isinstance(model, PyTorchMLPClassifier):
        return model.predict_proba(x)
    probs = model.predict_proba(x)
    return np.asarray(probs[:, 1], dtype=np.float64)
