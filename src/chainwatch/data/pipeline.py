"""Processed dataset caching, feature group selection, and train-only scaling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.preprocessing import StandardScaler

from chainwatch.data.graph import assert_no_cross_timestep_edges
from chainwatch.data.loader import N_AGG_FEATURES, N_LOCAL_FEATURES, load_elliptic_raw

FeatureGroup = Literal["local", "agg", "full"]


@dataclass(frozen=True)
class ProcessedElliptic:
    """Cached, zero-copy-friendly NumPy arrays for all downstream ML & GNN models."""

    tx_ids: np.ndarray  # [N] int64
    time_steps: np.ndarray  # [N] int32
    labels: np.ndarray  # [N] int8 (1=illicit, 0=licit, -1=unknown)
    features: np.ndarray  # [N, 165] float32 (93 local + 72 agg; time_step excluded)
    edge_index: np.ndarray  # [2, E] int64 (directed, 0-based node indices)
    local_feature_names: tuple[str, ...]
    agg_feature_names: tuple[str, ...]

    @property
    def n_nodes(self) -> int:
        return int(self.features.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edge_index.shape[1])

    @property
    def all_feature_names(self) -> tuple[str, ...]:
        return self.local_feature_names + self.agg_feature_names

    def tx_id_to_index(self) -> dict[int, int]:
        return {int(tx): idx for idx, tx in enumerate(self.tx_ids.tolist())}

    def select_features(self, group: FeatureGroup = "full") -> tuple[np.ndarray, list[str]]:
        """Slice feature matrix by feature group (`local`, `agg`, or `full`)."""
        if group == "local":
            return self.features[:, :N_LOCAL_FEATURES].copy(), list(self.local_feature_names)
        if group == "agg":
            return self.features[:, N_LOCAL_FEATURES:].copy(), list(self.agg_feature_names)
        if group == "full":
            return self.features.copy(), list(self.all_feature_names)
        raise ValueError(f"Unknown feature group: {group}. Expected 'local', 'agg', or 'full'.")


def fit_scale_features(
    features: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, StandardScaler]:
    """Fit a StandardScaler strictly on `train_mask` rows and transform all rows.

    Returns float32 scaled features and the fitted scaler.
    """
    if train_mask.dtype != np.bool_ or train_mask.shape[0] != features.shape[0]:
        raise ValueError("train_mask must be a 1D boolean array matching feature rows.")
    if not np.any(train_mask):
        raise ValueError("train_mask must contain at least one True entry.")

    scaler = StandardScaler()
    scaler.fit(features[train_mask])
    scaled = scaler.transform(features).astype(np.float32, copy=False)
    return scaled, scaler


def build_and_cache_processed(
    raw_dir: Path | str = "data/raw",
    processed_dir: Path | str = "data/processed",
    force: bool = False,
) -> ProcessedElliptic:
    """Convert raw Elliptic CSVs to compact `.npz` cache or load cached version."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "elliptic_processed.npz"

    if cache_path.exists() and not force:
        return load_processed(cache_path)

    ds = load_elliptic_raw(raw_dir)
    nodes = ds.nodes
    edges = ds.edges

    tx_ids = nodes["txId"].to_numpy(dtype=np.int64)
    time_steps = nodes["time_step"].to_numpy(dtype=np.int32)
    labels = nodes["label"].to_numpy(dtype=np.int8)
    features = nodes[ds.all_feature_cols].to_numpy(dtype=np.float32)

    # Map txId -> 0..N-1
    id_map = {int(tx): idx for idx, tx in enumerate(tx_ids.tolist())}
    src = np.fromiter((id_map[int(u)] for u in edges["txId1"].to_numpy()), dtype=np.int64, count=len(edges))
    dst = np.fromiter((id_map[int(v)] for v in edges["txId2"].to_numpy()), dtype=np.int64, count=len(edges))
    edge_index = np.vstack([src, dst])

    assert_no_cross_timestep_edges(edge_index, time_steps)
    assert features.shape == (len(tx_ids), N_LOCAL_FEATURES + N_AGG_FEATURES)

    np.savez(
        cache_path,
        tx_ids=tx_ids,
        time_steps=time_steps,
        labels=labels,
        features=features,
        edge_index=edge_index,
        local_feature_names=np.array(ds.local_feature_cols),
        agg_feature_names=np.array(ds.agg_feature_cols),
    )

    return ProcessedElliptic(
        tx_ids=tx_ids,
        time_steps=time_steps,
        labels=labels,
        features=features,
        edge_index=edge_index,
        local_feature_names=tuple(ds.local_feature_cols),
        agg_feature_names=tuple(ds.agg_feature_cols),
    )


def load_processed(cache_path: Path | str = "data/processed/elliptic_processed.npz") -> ProcessedElliptic:
    """Load the cached processed Elliptic dataset."""
    path = Path(cache_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed cache not found at {path}. Run scripts/build_processed.py first."
        )
    data = np.load(path, allow_pickle=False)
    return ProcessedElliptic(
        tx_ids=data["tx_ids"],
        time_steps=data["time_steps"],
        labels=data["labels"],
        features=data["features"],
        edge_index=data["edge_index"],
        local_feature_names=tuple(data["local_feature_names"].tolist()),
        agg_feature_names=tuple(data["agg_feature_names"].tolist()),
    )
