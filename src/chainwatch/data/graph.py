"""Graph construction, temporal filtering, and ego-subgraph extraction."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch


def assert_no_cross_timestep_edges(edge_index: np.ndarray, time_steps: np.ndarray) -> None:
    """Assert that every edge connects two nodes from the exact same time step."""
    if edge_index.size == 0:
        return
    src_t = time_steps[edge_index[0]]
    dst_t = time_steps[edge_index[1]]
    n_cross = int((src_t != dst_t).sum())
    if n_cross > 0:
        raise AssertionError(f"Found {n_cross} edges crossing time steps.")


def build_edge_index(
    edge_index: np.ndarray,
    time_steps: np.ndarray,
    allowed_steps: set[int] | list[int] | tuple[int, ...] | None = None,
    undirected: bool = False,
    add_self_loops: bool = False,
    n_nodes: int | None = None,
) -> torch.Tensor:
    """Construct a PyTorch `edge_index` tensor (shape `[2, E]`, int64) with strict guarantees.

    - Always asserts zero edges cross time steps.
    - If `allowed_steps` is provided, keeps ONLY edges whose endpoints both lie in `allowed_steps`
      (and only adds self-loops for nodes inside `allowed_steps`).
    - Deduplicates edges deterministically.
    """
    assert_no_cross_timestep_edges(edge_index, time_steps)
    total_nodes = int(len(time_steps)) if n_nodes is None else int(n_nodes)

    src = edge_index[0].astype(np.int64, copy=False)
    dst = edge_index[1].astype(np.int64, copy=False)

    if allowed_steps is not None:
        allowed_arr = np.isin(time_steps, list(allowed_steps))
        keep = allowed_arr[src] & allowed_arr[dst]
        src = src[keep]
        dst = dst[keep]
        loop_nodes = np.nonzero(allowed_arr)[0].astype(np.int64)
    else:
        loop_nodes = np.arange(total_nodes, dtype=np.int64)

    if undirected and src.size > 0:
        src_u = np.concatenate([src, dst])
        dst_u = np.concatenate([dst, src])
        src, dst = src_u, dst_u

    if add_self_loops and loop_nodes.size > 0:
        src = np.concatenate([src, loop_nodes])
        dst = np.concatenate([dst, loop_nodes])

    if src.size == 0:
        return torch.empty((2, 0), dtype=torch.long)

    # Deduplicate edges deterministically using 1D integer keys
    keys = src * np.int64(total_nodes) + dst
    _, unique_idx = np.unique(keys, return_index=True)
    unique_idx.sort()
    edges_dedup = np.vstack([src[unique_idx], dst[unique_idx]])
    return torch.from_numpy(edges_dedup.astype(np.int64, copy=False))


def extract_ego_subgraph(
    edge_index: np.ndarray,
    center_node: int,
    num_hops: int = 2,
    max_nodes: int = 120,
    undirected_traversal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a 1..k hop ego-subgraph around `center_node` (indices in global node space).

    Returns:
        `(node_indices, sub_edges)` where `sub_edges` has shape `[2, E_sub]` in global node IDs
        preserving original edge directions.
    """
    src = edge_index[0]
    dst = edge_index[1]

    adj: dict[int, list[int]] = {}
    for u, v in zip(src.tolist(), dst.tolist(), strict=True):
        adj.setdefault(u, []).append(v)
        if undirected_traversal:
            adj.setdefault(v, []).append(u)

    visited: dict[int, int] = {int(center_node): 0}
    queue: deque[int] = deque([int(center_node)])

    while queue and len(visited) < max_nodes:
        curr = queue.popleft()
        depth = visited[curr]
        if depth >= num_hops:
            continue
        for nbr in adj.get(curr, []):
            if nbr not in visited:
                visited[nbr] = depth + 1
                queue.append(nbr)
                if len(visited) >= max_nodes:
                    break

    node_set = set(visited.keys())
    node_arr = np.array(sorted(node_set), dtype=np.int64)
    edge_mask = np.isin(src, node_arr) & np.isin(dst, node_arr)
    sub_edges = np.vstack([src[edge_mask], dst[edge_mask]]).astype(np.int64)
    return node_arr, sub_edges
