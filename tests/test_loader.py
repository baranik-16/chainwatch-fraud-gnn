"""Unit tests for the Elliptic dataset loader and verifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chainwatch.data.loader import (
    EXPECTED_FEATURE_CSV_COLS,
    N_AGG_FEATURES,
    N_LOCAL_FEATURES,
    check_raw_files,
    load_elliptic_raw,
    summarize_dataset,
)
from chainwatch.utils.config import get_project_root


def test_load_elliptic_raw_on_mini_synthetic_csvs(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_nodes = 12
    tx_ids = np.arange(100, 100 + n_nodes, dtype=np.int64)
    steps = np.array([1] * 6 + [2] * 6, dtype=np.int32)
    feats = rng.normal(size=(n_nodes, N_LOCAL_FEATURES + N_AGG_FEATURES)).astype(np.float32)

    feat_df = pd.DataFrame(np.column_stack([tx_ids, steps, feats]))
    assert feat_df.shape[1] == EXPECTED_FEATURE_CSV_COLS
    feat_df.to_csv(tmp_path / "elliptic_txs_features.csv", header=False, index=False)

    classes = ["1", "2", "unknown"] * 4
    pd.DataFrame({"txId": tx_ids, "class": classes}).to_csv(
        tmp_path / "elliptic_txs_classes.csv", index=False
    )

    edges = pd.DataFrame({"txId1": [100, 101, 106, 107], "txId2": [101, 102, 107, 108]})
    edges.to_csv(tmp_path / "elliptic_txs_edgelist.csv", index=False)

    ds = load_elliptic_raw(tmp_path)
    summary = summarize_dataset(ds)

    assert summary["n_nodes"] == 12
    assert summary["n_edges"] == 4
    assert summary["n_local_features"] == 93
    assert summary["n_agg_features"] == 72
    assert summary["class_counts"]["illicit"] == 4
    assert summary["class_counts"]["licit"] == 4
    assert summary["class_counts"]["unknown"] == 4
    assert summary["n_cross_timestep_edges"] == 0


def test_missing_raw_files_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        check_raw_files(tmp_path)


def test_real_elliptic_summary_matches_expected() -> None:
    raw_dir = get_project_root() / "data" / "raw"
    if not (raw_dir / "elliptic_txs_features.csv").exists():
        pytest.skip("Real Elliptic dataset not present in data/raw")

    ds = load_elliptic_raw(raw_dir)
    summary = summarize_dataset(ds)
    assert summary["n_nodes"] == 203769
    assert summary["n_edges"] == 234355
    assert summary["n_time_steps"] == 49
    assert summary["n_cross_timestep_edges"] == 0
    assert summary["n_missing_feature_values"] == 0
