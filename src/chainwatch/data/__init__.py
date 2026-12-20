"""Data loading, preprocessing, splitting, and graph construction utilities."""

from chainwatch.data.graph import (
    assert_no_cross_timestep_edges,
    build_edge_index,
    extract_ego_subgraph,
)
from chainwatch.data.loader import (
    N_AGG_FEATURES,
    N_LOCAL_FEATURES,
    EllipticDataset,
    check_raw_files,
    load_elliptic_raw,
    summarize_dataset,
)
from chainwatch.data.pipeline import (
    FeatureGroup,
    ProcessedElliptic,
    build_and_cache_processed,
    fit_scale_features,
    load_processed,
)
from chainwatch.data.splits import (
    TemporalSplit,
    get_primary_split,
    get_rolling_splits,
    get_tuning_split,
    make_temporal_split,
)

__all__ = [
    "EllipticDataset",
    "FeatureGroup",
    "N_AGG_FEATURES",
    "N_LOCAL_FEATURES",
    "ProcessedElliptic",
    "TemporalSplit",
    "assert_no_cross_timestep_edges",
    "build_and_cache_processed",
    "build_edge_index",
    "check_raw_files",
    "extract_ego_subgraph",
    "fit_scale_features",
    "get_primary_split",
    "get_rolling_splits",
    "get_tuning_split",
    "load_elliptic_raw",
    "load_processed",
    "make_temporal_split",
    "summarize_dataset",
]
