"""Numerical parity, autograd gradcheck, and edge-case tests for from-scratch GNN layers."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.autograd import gradcheck
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from chainwatch.data.graph import build_edge_index
from chainwatch.data.pipeline import load_processed
from chainwatch.models.gnn_scratch import (
    GATLayer,
    GCNLayer,
    SAGELayer,
    ScratchGAT,
    ScratchGCN,
    ScratchGraphSAGE,
)
from chainwatch.utils.config import get_project_root
from chainwatch.utils.seed import seed_everything


def _random_graph(n_nodes: int = 40, n_edges: int = 120, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n_nodes, 16), generator=g)
    src = torch.randint(0, n_nodes, (n_edges,), generator=g)
    dst = torch.randint(0, n_nodes, (n_edges,), generator=g)
    edge_index = torch.stack([src, dst], dim=0)
    return x, edge_index


def _real_elliptic_subgraph() -> tuple[torch.Tensor, torch.Tensor]:
    cache_path = get_project_root() / "data" / "processed" / "elliptic_processed.npz"
    if not cache_path.exists():
        pytest.skip("Processed Elliptic cache not found")
    proc = load_processed(cache_path)
    # Extract all nodes from time step 1 as a real connected Bitcoin transaction graph
    mask = proc.time_steps == 1
    idx = np.nonzero(mask)[0]
    remap = {int(old): new for new, old in enumerate(idx.tolist())}
    e_step1 = build_edge_index(proc.edge_index, proc.time_steps, allowed_steps={1}, undirected=False)
    src = torch.tensor([remap[int(u)] for u in e_step1[0].tolist()], dtype=torch.long)
    dst = torch.tensor([remap[int(v)] for v in e_step1[1].tolist()], dtype=torch.long)
    x = torch.from_numpy(proc.features[idx[: len(idx)]].astype(np.float32))
    return x, torch.stack([src, dst], dim=0)


def test_gnn_scratch_has_zero_pyg_imports() -> None:
    src_path = Path(get_project_root()) / "src" / "chainwatch" / "models" / "gnn_scratch.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch_geometric")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("torch_geometric")


@pytest.mark.parametrize("graph_kind", ["random", "real_elliptic", "isolated", "self_loops", "duplicates"])
def test_gcn_parity_against_pyg(graph_kind: str) -> None:
    seed_everything(42)
    if graph_kind == "random":
        x, edge_index = _random_graph(40, 120)
    elif graph_kind == "real_elliptic":
        x, edge_index = _real_elliptic_subgraph()
    elif graph_kind == "isolated":
        x = torch.randn(10, 16)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)  # nodes 3..9 isolated
    elif graph_kind == "self_loops":
        x = torch.randn(12, 16)
        edge_index = torch.tensor([[0, 1, 2, 0, 5], [1, 2, 3, 0, 5]], dtype=torch.long)
    else:  # duplicates
        x = torch.randn(12, 16)
        edge_index = torch.tensor([[0, 0, 1, 2, 2], [1, 1, 2, 3, 3]], dtype=torch.long)

    in_c, out_c = x.size(1), 24
    scratch = GCNLayer(in_c, out_c, add_self_loops=True, normalize=True, bias=True)
    ref = GCNConv(in_c, out_c, add_self_loops=True, normalize=True, bias=True)

    with torch.no_grad():
        ref.lin.weight.copy_(scratch.lin.weight)
        ref.bias.copy_(scratch.bias)

    scratch.eval()
    ref.eval()
    y_scratch = scratch(x, edge_index)
    y_ref = ref(x, edge_index)
    assert torch.allclose(y_scratch, y_ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("concat", [True, False])
@pytest.mark.parametrize("graph_kind", ["random", "real_elliptic", "isolated", "self_loops", "duplicates"])
def test_gat_parity_against_pyg(graph_kind: str, concat: bool) -> None:
    seed_everything(42)
    if graph_kind == "random":
        x, edge_index = _random_graph(32, 96)
    elif graph_kind == "real_elliptic":
        x, edge_index = _real_elliptic_subgraph()
        # Subsample first 300 edges for fast test execution while keeping real Elliptic features
        keep = (edge_index[0] < 400) & (edge_index[1] < 400)
        x = x[:400]
        edge_index = edge_index[:, keep]
    elif graph_kind == "isolated":
        x = torch.randn(10, 16)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    elif graph_kind == "self_loops":
        x = torch.randn(10, 16)
        edge_index = torch.tensor([[0, 1, 0, 3], [1, 2, 0, 3]], dtype=torch.long)
    else:
        x = torch.randn(10, 16)
        edge_index = torch.tensor([[0, 0, 1, 1], [1, 1, 2, 2]], dtype=torch.long)

    in_c, out_c, heads = x.size(1), 8, 4
    scratch = GATLayer(in_c, out_c, heads=heads, concat=concat, dropout=0.0, add_self_loops=True)
    ref = GATConv(in_c, out_c, heads=heads, concat=concat, dropout=0.0, add_self_loops=True)

    with torch.no_grad():
        ref.lin.weight.copy_(scratch.lin.weight)
        ref.att_src.copy_(scratch.att_src)
        ref.att_dst.copy_(scratch.att_dst)
        ref.bias.copy_(scratch.bias)

    scratch.eval()
    ref.eval()
    y_scratch = scratch(x, edge_index)
    y_ref = ref(x, edge_index)
    assert torch.allclose(y_scratch, y_ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("graph_kind", ["random", "real_elliptic", "isolated", "self_loops", "duplicates"])
def test_sage_parity_against_pyg(graph_kind: str, normalize: bool) -> None:
    seed_everything(42)
    if graph_kind == "random":
        x, edge_index = _random_graph(40, 120)
    elif graph_kind == "real_elliptic":
        x, edge_index = _real_elliptic_subgraph()
    elif graph_kind == "isolated":
        x = torch.randn(10, 16)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    elif graph_kind == "self_loops":
        x = torch.randn(10, 16)
        edge_index = torch.tensor([[0, 1, 0, 4], [1, 2, 0, 4]], dtype=torch.long)
    else:
        x = torch.randn(10, 16)
        edge_index = torch.tensor([[0, 0, 2, 2], [1, 1, 3, 3]], dtype=torch.long)

    in_c, out_c = x.size(1), 20
    scratch = SAGELayer(in_c, out_c, normalize=normalize, root_weight=True, bias=True)
    ref = SAGEConv(in_c, out_c, aggr="mean", normalize=normalize, root_weight=True, bias=True)

    with torch.no_grad():
        ref.lin_l.weight.copy_(scratch.lin_neigh.weight)
        ref.lin_l.bias.copy_(scratch.lin_neigh.bias)
        ref.lin_r.weight.copy_(scratch.lin_root.weight)

    scratch.eval()
    ref.eval()
    y_scratch = scratch(x, edge_index)
    y_ref = ref(x, edge_index)
    assert torch.allclose(y_scratch, y_ref, atol=1e-5, rtol=1e-4)


def test_autograd_gradcheck_float64_all_layers() -> None:
    seed_everything(42)
    edge_index = torch.tensor([[0, 1, 2, 3, 1], [1, 2, 0, 2, 3]], dtype=torch.long)
    x = torch.randn((5, 4), dtype=torch.float64, requires_grad=True)  # node 4 isolated

    gcn = GCNLayer(4, 3).double()
    assert gradcheck(lambda inp: gcn(inp, edge_index), (x,), eps=1e-6, atol=1e-4)

    gat = GATLayer(4, 3, heads=2, concat=True, dropout=0.0).double()
    assert gradcheck(lambda inp: gat(inp, edge_index), (x,), eps=1e-6, atol=1e-4)

    sage = SAGELayer(4, 3, normalize=False).double()
    assert gradcheck(lambda inp: sage(inp, edge_index), (x,), eps=1e-6, atol=1e-4)


@pytest.mark.parametrize("num_layers", [1, 2, 3])
@pytest.mark.parametrize("raw_skip", [False, True])
def test_full_scratch_models_forward_backward(num_layers: int, raw_skip: bool) -> None:
    x, edge_index = _random_graph(24, 60)
    y = torch.randint(0, 2, (24,), dtype=torch.float32)

    for model in [
        ScratchGCN(16, 32, num_layers=num_layers, residual=True, raw_skip=raw_skip),
        ScratchGAT(16, 32, heads=4, num_layers=num_layers, residual=True, raw_skip=raw_skip),
        ScratchGraphSAGE(16, 32, num_layers=num_layers, residual=False, raw_skip=raw_skip),
    ]:
        emb = model.encode(x, edge_index)
        assert emb.shape == (24, 32)
        logits = model(x, edge_index)
        assert logits.shape == (24,)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
