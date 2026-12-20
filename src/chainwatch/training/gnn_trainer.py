"""Reusable PyTorch GNN training loop with weighted BCE / focal loss and early stopping."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from chainwatch.utils.seed import seed_everything


class FocalBCEWithLogitsLoss(nn.Module):
    """Binary focal loss with positive class weighting for severe imbalance."""

    def __init__(self, pos_weight: float = 1.0, gamma: float = 2.0) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        focal = (1.0 - pt).pow(self.gamma) * bce
        weights = torch.where(targets > 0.5, self.pos_weight, 1.0)
        return (weights * focal).mean()


@dataclass
class GNNTrainConfig:
    lr: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 180
    patience: int = 30
    grad_clip: float = 2.0
    loss_type: str = "weighted_bce"  # "weighted_bce" or "focal"
    focal_gamma: float = 2.0
    pos_weight_scale: float = 1.0  # scales n_neg/n_pos (1.0 = full inverse frequency)
    eval_every: int = 2
    seed: int = 42


@dataclass
class GNNTrainResult:
    model: nn.Module
    best_epoch: int
    best_val_pr_auc: float
    train_seconds: float
    history: list[dict[str, float]] = field(default_factory=list)


def _compact_subgraph(
    x: np.ndarray,
    edge_index: torch.Tensor,
    node_mask: np.ndarray,
) -> tuple[np.ndarray, torch.Tensor, np.ndarray]:
    """Slice `x` and remap `edge_index` strictly to active `node_mask` indices.

    Mathematically identical to running on the full graph whenever no edge crosses
    `node_mask` (guaranteed on Elliptic temporal splits), while eliminating wasted
    GPU compute on inactive nodes (e.g. 13x smaller validation graphs).
    """
    active_idx = np.nonzero(node_mask)[0]
    if len(active_idx) == len(x):
        return x, edge_index, active_idx
    x_sub = x[active_idx]
    if edge_index.numel() == 0:
        return x_sub, edge_index, active_idx
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    keep = node_mask[src] & node_mask[dst]
    s_new = np.searchsorted(active_idx, src[keep])
    d_new = np.searchsorted(active_idx, dst[keep])
    e_sub = torch.from_numpy(np.vstack([s_new, d_new]).astype(np.int64))
    return x_sub, e_sub, active_idx


def _active_mask_from_edges(n_nodes: int, edge_index: torch.Tensor, labelled_mask: np.ndarray) -> np.ndarray:
    """Infer the active subgraph nodes (all nodes touched by `edge_index` or `labelled_mask`)."""
    active = labelled_mask.copy()
    if edge_index.numel() > 0:
        e_np = edge_index.cpu().numpy()
        active[e_np[0]] = True
        active[e_np[1]] = True
    return active


def _make_criterion(
    y_train: np.ndarray,
    loss_type: str,
    focal_gamma: float,
    pos_weight_scale: float,
    device: torch.device,
) -> nn.Module:
    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = max(1, int((y_train == 0).sum()))
    pw = (n_neg / n_pos) * pos_weight_scale
    if loss_type == "focal":
        return FocalBCEWithLogitsLoss(pos_weight=pw, gamma=focal_gamma)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32, device=device))


def train_full_graph_gnn(
    model: nn.Module,
    x: np.ndarray,
    labels: np.ndarray,
    train_edge_index: torch.Tensor,
    train_labelled_mask: np.ndarray,
    val_edge_index: torch.Tensor | None = None,
    val_labelled_mask: np.ndarray | None = None,
    config: GNNTrainConfig | None = None,
    device: str | None = None,
    trial: Any | None = None,
) -> GNNTrainResult:
    """Train a static GNN on compactly sliced train/val subgraphs with zero leakage.

    Supports optional Optuna `trial` pruning via `trial.report` / `trial.should_prune()`.
    """
    cfg = config or GNNTrainConfig()
    seed_everything(cfg.seed)
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    # Compact training subgraph (all nodes in train_edge_index + train_labelled_mask)
    tr_active = _active_mask_from_edges(len(x), train_edge_index, train_labelled_mask)
    x_tr_np, e_tr_compact, tr_idx = _compact_subgraph(x, train_edge_index, tr_active)
    tr_lab_local = train_labelled_mask[tr_idx]
    y_tr_local = labels[tr_idx]

    model = model.to(dev)
    x_tr_t = torch.from_numpy(x_tr_np.astype(np.float32, copy=False)).to(dev)
    y_tr_t = torch.from_numpy(np.clip(y_tr_local, 0, 1).astype(np.float32)).to(dev)
    tr_mask_t = torch.from_numpy(tr_lab_local).to(dev)
    tr_edges_t = e_tr_compact.to(dev)

    has_val = val_edge_index is not None and val_labelled_mask is not None
    x_val_t = None
    val_edges_t = None
    val_lab_local = None
    y_val_np = None
    if has_val and val_edge_index is not None and val_labelled_mask is not None:
        val_active = _active_mask_from_edges(len(x), val_edge_index, val_labelled_mask)
        x_val_np, e_val_compact, val_idx = _compact_subgraph(x, val_edge_index, val_active)
        val_lab_local = val_labelled_mask[val_idx]
        y_val_np = labels[val_idx][val_lab_local]
        x_val_t = torch.from_numpy(x_val_np.astype(np.float32, copy=False)).to(dev)
        val_edges_t = e_val_compact.to(dev)

    criterion = _make_criterion(
        labels[train_labelled_mask], cfg.loss_type, cfg.focal_gamma, cfg.pos_weight_scale, dev
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))

    best_val = -1.0
    best_epoch = cfg.epochs
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tr_t, tr_edges_t)
        loss = criterion(logits[tr_mask_t], y_tr_t[tr_mask_t])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        entry: dict[str, float] = {"epoch": float(epoch), "train_loss": float(loss.item())}

        if (
            has_val
            and x_val_t is not None
            and val_edges_t is not None
            and val_lab_local is not None
            and y_val_np is not None
            and (epoch % cfg.eval_every == 0 or epoch == cfg.epochs or epoch == 1)
        ):
            model.eval()
            with torch.no_grad():
                val_logits = model(x_val_t, val_edges_t)
                val_probs = torch.sigmoid(val_logits[val_lab_local]).cpu().numpy()
            val_pr_auc = float(average_precision_score(y_val_np, val_probs))
            entry["val_pr_auc"] = val_pr_auc

            if trial is not None:
                import optuna

                trial.report(val_pr_auc, step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            if val_pr_auc > best_val + 1e-4:
                best_val = val_pr_auc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += cfg.eval_every
                if stale_epochs >= cfg.patience:
                    history.append(entry)
                    break
        history.append(entry)

    train_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    return GNNTrainResult(
        model=model,
        best_epoch=best_epoch,
        best_val_pr_auc=best_val,
        train_seconds=train_sec,
        history=history,
    )


@torch.no_grad()
def predict_gnn_proba(
    model: nn.Module,
    x: np.ndarray,
    edge_index: torch.Tensor,
    mask: np.ndarray | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Compute positive-class probabilities from a trained GNN on compact active subgraph."""
    dev = next(model.parameters()).device if device is None else torch.device(device)
    model.eval()
    if mask is not None:
        active = _active_mask_from_edges(len(x), edge_index, mask)
        x_sub, e_sub, idx = _compact_subgraph(x, edge_index, active)
        local_mask = mask[idx]
        x_t = torch.from_numpy(x_sub.astype(np.float32, copy=False)).to(dev)
        logits = model(x_t, e_sub.to(dev))[local_mask]
    else:
        x_t = torch.from_numpy(x.astype(np.float32, copy=False)).to(dev)
        logits = model(x_t, edge_index.to(dev))
    return torch.sigmoid(logits).cpu().numpy().astype(np.float64)


@torch.no_grad()
def extract_gnn_embeddings(
    model: Any,
    x: np.ndarray,
    edge_index: torch.Tensor,
    mask: np.ndarray | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Extract node embeddings `[N, hidden_channels]` (or `[M, hidden_channels]` if mask given)."""
    dev = next(model.parameters()).device if device is None else torch.device(device)
    model.eval()
    if mask is not None:
        active = _active_mask_from_edges(len(x), edge_index, mask)
        x_sub, e_sub, idx = _compact_subgraph(x, edge_index, active)
        local_mask = mask[idx]
        x_t = torch.from_numpy(x_sub.astype(np.float32, copy=False)).to(dev)
        return model.encode(x_t, e_sub.to(dev))[local_mask].cpu().numpy().astype(np.float32)
    x_t = torch.from_numpy(x.astype(np.float32, copy=False)).to(dev)
    return model.encode(x_t, edge_index.to(dev)).cpu().numpy().astype(np.float32)


def build_temporal_snapshots(
    x: np.ndarray,
    labels: np.ndarray,
    time_steps: np.ndarray,
    edge_index: np.ndarray,
    max_step: int,
    undirected: bool = True,
) -> list[dict[str, Any]]:
    """Pre-slice steps `1..max_step` into compact per-snapshot local tensors."""
    snapshots: list[dict[str, Any]] = []
    src_all, dst_all = edge_index[0], edge_index[1]

    for t in range(1, max_step + 1):
        idx = np.nonzero(time_steps == t)[0]
        local_x = x[idx].astype(np.float32, copy=False)
        local_y = labels[idx]
        in_step = (time_steps[src_all] == t) & (time_steps[dst_all] == t)
        s = np.searchsorted(idx, src_all[in_step])
        d = np.searchsorted(idx, dst_all[in_step])
        if undirected and len(s) > 0:
            s_u = np.concatenate([s, d])
            d_u = np.concatenate([d, s])
            s, d = s_u, d_u
        local_e = torch.from_numpy(np.vstack([s, d]).astype(np.int64))
        snapshots.append(
            {
                "time_step": t,
                "global_idx": idx,
                "x": torch.from_numpy(local_x),
                "y": torch.from_numpy(np.clip(local_y, 0, 1).astype(np.float32)),
                "y_raw": local_y,
                "labelled_mask": torch.from_numpy((local_y == 0) | (local_y == 1)),
                "edge_index": local_e,
            }
        )
    return snapshots


def train_temporal_gnn(
    model: nn.Module,
    snapshots: list[dict[str, Any]],
    train_end_step: int,
    val_range: tuple[int, int] | None = None,
    config: GNNTrainConfig | None = None,
    device: str | None = None,
    trial: Any | None = None,
) -> GNNTrainResult:
    """Train `EvolveGCNGRU` causally over snapshots `1..train_end_step`."""
    cfg = config or GNNTrainConfig(lr=2e-3, epochs=120, patience=25)
    seed_everything(cfg.seed)
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)

    dev_snaps = [(s["x"].to(dev), s["edge_index"].to(dev)) for s in snapshots]
    train_snaps = dev_snaps[:train_end_step]
    train_masks_dev = [snapshots[i]["labelled_mask"].to(dev) for i in range(train_end_step)]
    tr_targets = torch.cat(
        [snapshots[i]["y"][snapshots[i]["labelled_mask"]].to(dev) for i in range(train_end_step)]
    )
    train_y_all = np.concatenate(
        [s["y_raw"][s["labelled_mask"].numpy()] for s in snapshots[:train_end_step]]
    )
    criterion = _make_criterion(
        train_y_all, cfg.loss_type, cfg.focal_gamma, cfg.pos_weight_scale, dev
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))

    best_val = -1.0
    best_epoch = cfg.epochs
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits_list = model.forward_sequence(train_snaps)
        tr_logits = torch.cat([logits_list[i][train_masks_dev[i]] for i in range(train_end_step)])
        loss = criterion(tr_logits, tr_targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        entry: dict[str, float] = {"epoch": float(epoch), "train_loss": float(loss.item())}

        if val_range is not None and (epoch % cfg.eval_every == 0 or epoch == cfg.epochs or epoch == 1):
            v_start, v_end = val_range
            model.eval()
            with torch.no_grad():
                all_logits = model.forward_sequence(dev_snaps[:v_end])
            val_probs_list: list[np.ndarray] = []
            val_y_list: list[np.ndarray] = []
            for t in range(v_start, v_end + 1):
                s = snapshots[t - 1]
                mask_np = s["labelled_mask"].numpy()
                val_probs_list.append(torch.sigmoid(all_logits[t - 1][mask_np]).cpu().numpy())
                val_y_list.append(s["y_raw"][mask_np])
            val_pr_auc = float(
                average_precision_score(np.concatenate(val_y_list), np.concatenate(val_probs_list))
            )
            entry["val_pr_auc"] = val_pr_auc

            if trial is not None:
                import optuna

                trial.report(val_pr_auc, step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            if val_pr_auc > best_val + 1e-4:
                best_val = val_pr_auc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += cfg.eval_every
                if stale_epochs >= cfg.patience:
                    history.append(entry)
                    break
        history.append(entry)

    train_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return GNNTrainResult(
        model=model,
        best_epoch=best_epoch,
        best_val_pr_auc=best_val,
        train_seconds=train_sec,
        history=history,
    )


@torch.no_grad()
def predict_temporal_gnn(
    model: nn.Module,
    snapshots: list[dict[str, Any]],
    eval_range: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run causal sequence inference through `eval_range[1]` and return `(global_idx, y_true, probs)`."""
    dev = next(model.parameters()).device
    model.eval()
    dev_snaps = [(s["x"].to(dev), s["edge_index"].to(dev)) for s in snapshots[: eval_range[1]]]
    logits_list = model.forward_sequence(dev_snaps)

    idx_out: list[np.ndarray] = []
    y_out: list[np.ndarray] = []
    p_out: list[np.ndarray] = []
    for t in range(eval_range[0], eval_range[1] + 1):
        s = snapshots[t - 1]
        mask_np = s["labelled_mask"].numpy()
        idx_out.append(s["global_idx"][mask_np])
        y_out.append(s["y_raw"][mask_np])
        p_out.append(torch.sigmoid(logits_list[t - 1][mask_np]).cpu().numpy().astype(np.float64))
    return np.concatenate(idx_out), np.concatenate(y_out), np.concatenate(p_out)
