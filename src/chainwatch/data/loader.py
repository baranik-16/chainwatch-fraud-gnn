"""Unified loader and integrity verifier for the real Elliptic Bitcoin dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_RAW_FILES = (
    "elliptic_txs_features.csv",
    "elliptic_txs_classes.csv",
    "elliptic_txs_edgelist.csv",
)

# Elliptic CSV has 167 columns:
#   col 0       : txId
#   col 1       : time_step (1..49)
#   cols 2..94  : 93 local transaction features (f_local_0 .. f_local_92)
#   cols 95..166: 72 1-hop aggregated neighbour features (f_agg_0 .. f_agg_71)
N_LOCAL_FEATURES = 93
N_AGG_FEATURES = 72
EXPECTED_FEATURE_CSV_COLS = 2 + N_LOCAL_FEATURES + N_AGG_FEATURES  # 167

CLASS_MAP: dict[str, int] = {"1": 1, "2": 0, "unknown": -1}


@dataclass(frozen=True)
class EllipticDataset:
    """In-memory representation of the verified Elliptic dataset."""

    nodes: pd.DataFrame
    edges: pd.DataFrame
    local_feature_cols: list[str]
    agg_feature_cols: list[str]
    all_feature_cols: list[str]


def check_raw_files(raw_dir: Path | str) -> dict[str, Path]:
    """Verify that all three Elliptic CSV files exist and are non-empty."""
    base = Path(raw_dir)
    paths: dict[str, Path] = {}
    missing: list[str] = []
    for fname in EXPECTED_RAW_FILES:
        fpath = base / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            missing.append(str(fpath))
        else:
            paths[fname] = fpath
    if missing:
        raise FileNotFoundError(
            "Missing or empty Elliptic raw dataset files:\n  - " + "\n  - ".join(missing)
        )
    return paths


def load_elliptic_raw(raw_dir: Path | str = "data/raw") -> EllipticDataset:
    """Load, validate, and unify the Elliptic Bitcoin dataset.

    Returns an `EllipticDataset` where `nodes` has columns:
      `txId`, `time_step`, `label` (1=illicit, 0=licit, -1=unknown),
      `f_local_0..f_local_92`, `f_agg_0..f_agg_71`.
    And `edges` has integer columns `txId1`, `txId2`.
    """
    paths = check_raw_files(raw_dir)

    features_df = pd.read_csv(paths["elliptic_txs_features.csv"], header=None)
    if features_df.shape[1] != EXPECTED_FEATURE_CSV_COLS:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_CSV_COLS} columns in elliptic_txs_features.csv, "
            f"found {features_df.shape[1]}."
        )

    local_cols = [f"f_local_{i}" for i in range(N_LOCAL_FEATURES)]
    agg_cols = [f"f_agg_{i}" for i in range(N_AGG_FEATURES)]
    all_feat_cols = local_cols + agg_cols
    features_df.columns = ["txId", "time_step", *all_feat_cols]

    features_df["txId"] = features_df["txId"].astype(np.int64)
    features_df["time_step"] = features_df["time_step"].astype(np.int32)
    features_df[all_feat_cols] = features_df[all_feat_cols].astype(np.float32)

    classes_df = pd.read_csv(paths["elliptic_txs_classes.csv"])
    if list(classes_df.columns) != ["txId", "class"]:
        raise ValueError(
            f"Unexpected columns in elliptic_txs_classes.csv: {list(classes_df.columns)}"
        )
    classes_df["txId"] = classes_df["txId"].astype(np.int64)
    classes_df["class"] = classes_df["class"].astype(str).str.strip()

    unknown_vals = set(classes_df["class"].unique()) - set(CLASS_MAP.keys())
    if unknown_vals:
        raise ValueError(f"Unexpected class values in classes CSV: {unknown_vals}")
    classes_df["label"] = classes_df["class"].map(CLASS_MAP).astype(np.int8)

    if len(features_df) != len(classes_df):
        raise ValueError(
            f"Row mismatch: features has {len(features_df)}, classes has {len(classes_df)}"
        )

    nodes = features_df.merge(classes_df[["txId", "label"]], on="txId", how="inner", validate="1:1")
    if len(nodes) != len(features_df):
        raise ValueError("txId mismatch between features and classes CSVs.")

    # Order columns cleanly: txId, time_step, label, f_local_*, f_agg_*
    nodes = nodes[["txId", "time_step", "label", *all_feat_cols]]

    # Sort deterministically by (time_step, txId) for reproducible indexing
    nodes = nodes.sort_values(["time_step", "txId"], kind="mergesort").reset_index(drop=True)

    edges_df = pd.read_csv(paths["elliptic_txs_edgelist.csv"])
    if list(edges_df.columns) != ["txId1", "txId2"]:
        raise ValueError(
            f"Unexpected columns in elliptic_txs_edgelist.csv: {list(edges_df.columns)}"
        )
    edges_df["txId1"] = edges_df["txId1"].astype(np.int64)
    edges_df["txId2"] = edges_df["txId2"].astype(np.int64)

    tx_set = set(nodes["txId"].to_numpy())
    if not set(edges_df["txId1"].to_numpy()).issubset(tx_set) or not set(
        edges_df["txId2"].to_numpy()
    ).issubset(tx_set):
        raise ValueError("Edgelist contains txIds not present in nodes.")

    return EllipticDataset(
        nodes=nodes,
        edges=edges_df,
        local_feature_cols=local_cols,
        agg_feature_cols=agg_cols,
        all_feature_cols=all_feat_cols,
    )


def summarize_dataset(dataset: EllipticDataset) -> dict[str, Any]:
    """Compute exact verification statistics for the loaded Elliptic dataset."""
    nodes = dataset.nodes
    edges = dataset.edges

    n_nodes = int(len(nodes))
    n_edges = int(len(edges))
    n_illicit = int((nodes["label"] == 1).sum())
    n_licit = int((nodes["label"] == 0).sum())
    n_unknown = int((nodes["label"] == -1).sum())
    n_labelled = n_illicit + n_licit

    tx_to_step = pd.Series(nodes["time_step"].to_numpy(), index=nodes["txId"].to_numpy())
    src_steps = edges["txId1"].map(tx_to_step).to_numpy()
    dst_steps = edges["txId2"].map(tx_to_step).to_numpy()
    n_cross_step = int((src_steps != dst_steps).sum())
    n_self_loops = int((edges["txId1"].to_numpy() == edges["txId2"].to_numpy()).sum())
    n_duplicate_edges = int(edges.duplicated(subset=["txId1", "txId2"]).sum())

    missing_values = int(nodes[dataset.all_feature_cols].isna().sum().sum())

    return {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "n_feature_columns_total_excl_txid": 1 + len(dataset.all_feature_cols),
        "n_local_features": len(dataset.local_feature_cols),
        "n_agg_features": len(dataset.agg_feature_cols),
        "time_step_min": int(nodes["time_step"].min()),
        "time_step_max": int(nodes["time_step"].max()),
        "n_time_steps": int(nodes["time_step"].nunique()),
        "class_counts": {
            "illicit": n_illicit,
            "licit": n_licit,
            "unknown": n_unknown,
            "labelled_total": n_labelled,
        },
        "class_fractions_all_nodes": {
            "illicit": round(n_illicit / n_nodes, 6),
            "licit": round(n_licit / n_nodes, 6),
            "unknown": round(n_unknown / n_nodes, 6),
        },
        "illicit_rate_among_labelled": round(n_illicit / n_labelled, 6),
        "n_cross_timestep_edges": n_cross_step,
        "n_self_loops": n_self_loops,
        "n_duplicate_edges": n_duplicate_edges,
        "n_missing_feature_values": missing_values,
    }
