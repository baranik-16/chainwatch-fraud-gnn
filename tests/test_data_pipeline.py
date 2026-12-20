"""Unit tests for Phase 2 pipeline: leakage prevention, splits, scaler, and graph builder."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from chainwatch.data.graph import (
    assert_no_cross_timestep_edges,
    build_edge_index,
    extract_ego_subgraph,
)
from chainwatch.data.pipeline import fit_scale_features, load_processed
from chainwatch.data.splits import (
    get_primary_split,
    get_rolling_splits,
    get_tuning_split,
    make_temporal_split,
)
from chainwatch.utils.config import get_project_root


def test_temporal_splits_have_zero_leakage() -> None:
    steps = np.repeat(np.arange(1, 50, dtype=np.int32), 10)
    labels = np.tile(np.array([1, 0, -1, 0, -1, -1, 0, -1, 1, 0], dtype=np.int8), 49)

    tune = get_tuning_split(steps, labels)
    primary = get_primary_split(steps, labels)

    for sp in (tune, primary):
        assert not np.any(sp.train_all_mask & sp.eval_all_mask)
        assert not np.any(sp.train_labelled_mask & sp.eval_labelled_mask)
        assert steps[sp.train_all_mask].max() < steps[sp.eval_all_mask].min()
        assert np.all(np.isin(labels[sp.train_labelled_mask], [0, 1]))
        assert np.all(np.isin(labels[sp.eval_labelled_mask], [0, 1]))
        # Unlabelled nodes must remain in all_mask for message passing
        assert (labels[sp.train_all_mask] == -1).any()
        assert (labels[sp.eval_all_mask] == -1).any()

    with pytest.raises(ValueError, match="Temporal leakage"):
        make_temporal_split(steps, labels, (1, 35), (35, 49))


def test_rolling_splits_respect_label_delay() -> None:
    steps = np.repeat(np.arange(1, 50, dtype=np.int32), 4)
    labels = np.tile(np.array([1, 0, -1, 0], dtype=np.int8), 49)

    exp_splits = get_rolling_splits(steps, labels, mode="expanding", label_delay=1)
    assert len(exp_splits) == 15  # steps 35..49
    for sp in exp_splits:
        assert sp.train_steps[0] == 1
        assert sp.train_steps[1] == sp.eval_steps[0] - 1

    slide_splits = get_rolling_splits(
        steps, labels, mode="sliding", window_size=10, label_delay=2
    )
    assert len(slide_splits) == 15
    for sp in slide_splits:
        assert sp.train_steps[1] == sp.eval_steps[0] - 2
        assert sp.train_steps[1] - sp.train_steps[0] + 1 == 10

    with pytest.raises(ValueError, match="label_delay"):
        get_rolling_splits(steps, labels, mode="expanding", label_delay=0)


def test_scaler_fits_strictly_on_train_mask() -> None:
    rng = np.random.default_rng(42)
    x_a = rng.normal(size=(100, 8)).astype(np.float32)
    x_b = x_a.copy()
    train_mask = np.zeros(100, dtype=bool)
    train_mask[:60] = True

    # Perturb test rows drastically in x_b
    x_b[60:] += 5000.0

    scaled_a, scaler_a = fit_scale_features(x_a, train_mask)
    scaled_b, scaler_b = fit_scale_features(x_b, train_mask)

    assert np.allclose(scaler_a.mean_, scaler_b.mean_)
    assert np.allclose(scaler_a.scale_, scaler_b.scale_)
    assert np.allclose(scaled_a[train_mask], scaled_b[train_mask])
    assert scaled_a.dtype == np.float32


def test_graph_builder_enforces_no_cross_step_and_filters() -> None:
    time_steps = np.array([1, 1, 1, 2, 2, 2], dtype=np.int32)
    bad_edges = np.array([[0, 2], [1, 3]], dtype=np.int64)
    with pytest.raises(AssertionError, match="crossing time steps"):
        assert_no_cross_timestep_edges(bad_edges, time_steps)

    good_edges = np.array([[0, 1, 3, 4], [1, 2, 4, 5]], dtype=np.int64)
    # Directed restricted to step 1
    e_dir = build_edge_index(good_edges, time_steps, allowed_steps={1}, undirected=False)
    assert e_dir.shape == (2, 2)
    assert torch.all(torch.isin(e_dir, torch.tensor([0, 1, 2])))

    # Undirected + self loops restricted to step 1
    e_undir = build_edge_index(
        good_edges, time_steps, allowed_steps={1}, undirected=True, add_self_loops=True
    )
    # 2 directed -> 4 undirected + 3 self loops = 7
    assert e_undir.shape == (2, 7)
    assert torch.all(torch.isin(e_undir, torch.tensor([0, 1, 2])))


def test_ego_subgraph_extraction() -> None:
    edges = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64)
    nodes_1, sub_1 = extract_ego_subgraph(edges, center_node=2, num_hops=1)
    assert set(nodes_1.tolist()) == {1, 2, 3}
    assert sub_1.shape[1] == 2

    nodes_2, sub_2 = extract_ego_subgraph(edges, center_node=2, num_hops=2)
    assert set(nodes_2.tolist()) == {0, 1, 2, 3, 4}
    assert sub_2.shape[1] == 4


def test_real_processed_cache_integrity() -> None:
    cache_path = get_project_root() / "data" / "processed" / "elliptic_processed.npz"
    if not cache_path.exists():
        pytest.skip("Processed cache not built yet")

    proc = load_processed(cache_path)
    assert proc.n_nodes == 203769
    assert proc.n_edges == 234355
    assert proc.features.shape == (203769, 165)
    assert proc.select_features("local")[0].shape == (203769, 93)
    assert proc.select_features("agg")[0].shape == (203769, 72)
    assert len(proc.tx_id_to_index()) == 203769
    assert_no_cross_timestep_edges(proc.edge_index, proc.time_steps)

    # Edge index bounds valid
    assert proc.edge_index.min() >= 0
    assert proc.edge_index.max() < proc.n_nodes
