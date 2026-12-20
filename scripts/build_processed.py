"""Phase 2: Build cached processed Elliptic artefacts and print split summaries."""

from __future__ import annotations

import argparse
import json

from chainwatch.data.graph import build_edge_index
from chainwatch.data.pipeline import build_and_cache_processed
from chainwatch.data.splits import get_primary_split, get_rolling_splits, get_tuning_split
from chainwatch.utils.config import get_project_root
from chainwatch.utils.logging import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed Elliptic cache.")
    parser.add_argument("--force", action="store_true", help="Rebuild cache even if it exists.")
    args = parser.parse_args()

    logger = get_logger("chainwatch.pipeline")
    root = get_project_root()

    proc = build_and_cache_processed(
        raw_dir=root / "data" / "raw",
        processed_dir=root / "data" / "processed",
        force=args.force,
    )
    logger.info(
        "Processed Elliptic ready: %d nodes, %d directed edges, features=%s",
        proc.n_nodes,
        proc.n_edges,
        proc.features.shape,
    )

    tuning_split = get_tuning_split(proc.time_steps, proc.labels)
    primary_split = get_primary_split(proc.time_steps, proc.labels)
    rolling_exp = get_rolling_splits(proc.time_steps, proc.labels, mode="expanding", label_delay=1)
    rolling_slide = get_rolling_splits(
        proc.time_steps, proc.labels, mode="sliding", window_size=15, label_delay=1
    )

    train_dir_edges = build_edge_index(
        proc.edge_index, proc.time_steps, allowed_steps=set(range(1, 35)), undirected=False
    )
    train_undir_edges = build_edge_index(
        proc.edge_index, proc.time_steps, allowed_steps=set(range(1, 35)), undirected=True
    )

    summary = {
        "n_nodes": proc.n_nodes,
        "n_edges_directed": proc.n_edges,
        "feature_shapes": {
            "local": list(proc.select_features("local")[0].shape),
            "agg": list(proc.select_features("agg")[0].shape),
            "full": list(proc.select_features("full")[0].shape),
        },
        "train_1_34_edges_directed": int(train_dir_edges.shape[1]),
        "train_1_34_edges_undirected": int(train_undir_edges.shape[1]),
        "splits": [
            tuning_split.summary(proc.labels),
            primary_split.summary(proc.labels),
        ],
        "rolling_expanding_folds": len(rolling_exp),
        "rolling_sliding_k15_folds": len(rolling_slide),
    }

    out_path = root / "results" / "split_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Split summary:\n%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
