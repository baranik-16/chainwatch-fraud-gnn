"""From-scratch Graph Neural Network layers and models implemented in pure PyTorch.

No PyTorch Geometric (`torch_geometric`) imports are used anywhere in this module.
All message-passing primitives (self-loop insertion, symmetric degree normalization,
numerically stable scatter-max edge softmax, and mean neighbour aggregation) are built
directly on core PyTorch tensor operations (`index_add_`, `scatter_reduce_`).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

NormType = Literal["batch", "layer", "none"]


def add_remaining_self_loops_pure(
    edge_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Add self-loops `(i, i)` only for nodes that do not already possess one."""
    device = edge_index.device
    src, dst = edge_index[0], edge_index[1]
    has_loop = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    if src.numel() > 0:
        loop_mask = src == dst
        if loop_mask.any():
            has_loop[src[loop_mask]] = True
    missing = torch.nonzero(~has_loop, as_tuple=False).view(-1)
    if missing.numel() == 0:
        return edge_index
    loops = torch.stack([missing, missing], dim=0)
    return torch.cat([edge_index, loops], dim=1)


def replace_self_loops_pure(
    edge_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Remove any existing self-loops and append one clean self-loop per node."""
    device = edge_index.device
    if edge_index.numel() > 0:
        non_loop = edge_index[0] != edge_index[1]
        edge_index = edge_index[:, non_loop]
    nodes = torch.arange(num_nodes, dtype=torch.long, device=device)
    loops = torch.stack([nodes, nodes], dim=0)
    return torch.cat([edge_index, loops], dim=1)


def edge_softmax_pure(
    scores: torch.Tensor,
    dst: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Numerically stable edge-wise softmax grouped by target node `dst`.

    Args:
        scores: Tensor of shape `[E, H]` (or `[E]`).
        dst: Target node index tensor of shape `[E]`.
        num_nodes: Total number of nodes `N`.

    Returns:
        Normalized attention weights with the same shape as `scores`.
    """
    if scores.numel() == 0:
        return scores

    squeeze_back = False
    if scores.dim() == 1:
        scores = scores.unsqueeze(-1)
        squeeze_back = True

    heads = scores.size(1)
    dst_expand = dst.unsqueeze(-1).expand(-1, heads)

    # Compute max score per destination node & head via native scatter_reduce_
    max_per_node = torch.full(
        (num_nodes, heads),
        fill_value=-float("inf"),
        dtype=scores.dtype,
        device=scores.device,
    )
    max_per_node.scatter_reduce_(0, dst_expand, scores, reduce="amax", include_self=False)
    # Guard against isolated nodes where no incoming edge exists (never indexed by dst anyway)
    shifted = scores - max_per_node[dst]
    exp_scores = torch.exp(shifted)

    denom = torch.zeros((num_nodes, heads), dtype=scores.dtype, device=scores.device)
    denom.index_add_(0, dst, exp_scores)
    alpha = exp_scores / (denom[dst] + 1e-16)

    return alpha.squeeze(-1) if squeeze_back else alpha


class GCNLayer(nn.Module):
    """From-scratch Graph Convolutional Network layer (Kipf & Welling, 2017).

    Computes:
        `H = D^{-1/2} (A + I) D^{-1/2} X W + b`
    using pure PyTorch `index_add_` message passing.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        add_self_loops: bool = True,
        normalize: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.add_self_loops = add_self_loops
        self.normalize = normalize

        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        edges = (
            add_remaining_self_loops_pure(edge_index, num_nodes)
            if self.add_self_loops
            else edge_index
        )
        h = self.lin(x)

        out = torch.zeros((num_nodes, self.out_channels), dtype=h.dtype, device=h.device)
        if edges.numel() > 0:
            src, dst = edges[0], edges[1]
            if self.normalize:
                edge_weight = torch.ones(src.size(0), dtype=h.dtype, device=h.device)
                deg = torch.zeros(num_nodes, dtype=h.dtype, device=h.device)
                deg.index_add_(0, dst, edge_weight)
                deg_inv_sqrt = deg.pow(-0.5)
                deg_inv_sqrt = torch.where(
                    torch.isinf(deg_inv_sqrt), torch.zeros_like(deg_inv_sqrt), deg_inv_sqrt
                )
                norm = deg_inv_sqrt[src] * edge_weight * deg_inv_sqrt[dst]
                messages = h[src] * norm.unsqueeze(-1)
            else:
                messages = h[src]
            out.index_add_(0, dst, messages)

        if self.bias is not None:
            out = out + self.bias
        return out


class GATLayer(nn.Module):
    """From-scratch Multi-Head Graph Attention layer (Velickovic et al., 2018).

    Uses decomposed additive attention:
        `e_ij^h = LeakyReLU(a_src^h · z_i^h + a_dst^h · z_j^h)`
    with numerically stable edge-wise softmax via `scatter_reduce_` and `index_add_`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops

        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))

        out_dim = heads * out_channels if concat else out_channels
        if bias:
            self.bias = nn.Parameter(torch.empty(out_dim))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        edges = (
            replace_self_loops_pure(edge_index, num_nodes)
            if self.add_self_loops
            else edge_index
        )

        # Project nodes to [N, H, F_out]
        z = self.lin(x).view(num_nodes, self.heads, self.out_channels)

        # Decomposed attention scores per node: [N, H]
        alpha_src = (z * self.att_src).sum(dim=-1)
        alpha_dst = (z * self.att_dst).sum(dim=-1)

        out = torch.zeros(
            (num_nodes, self.heads, self.out_channels), dtype=z.dtype, device=z.device
        )
        if edges.numel() > 0:
            src, dst = edges[0], edges[1]
            e_ij = F.leaky_relu(alpha_src[src] + alpha_dst[dst], negative_slope=self.negative_slope)
            attn = edge_softmax_pure(e_ij, dst, num_nodes)
            attn = F.dropout(attn, p=self.dropout, training=self.training)
            messages = z[src] * attn.unsqueeze(-1)
            out.index_add_(0, dst, messages)

        out = out.reshape(num_nodes, self.heads * self.out_channels) if self.concat else out.mean(dim=1)
        if self.bias is not None:
            out = out + self.bias
        return out


class SAGELayer(nn.Module):
    """From-scratch GraphSAGE mean-aggregator layer (Hamilton et al., 2017).

    Computes:
        `h_j' = W_root x_j + W_neigh * mean_{i in N(j)}(x_i) + b`
    handling isolated nodes cleanly (zero neighbour mean when in-degree is 0).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        normalize: bool = False,
        root_weight: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalize = normalize
        self.root_weight = root_weight

        self.lin_neigh = nn.Linear(in_channels, out_channels, bias=bias)
        self.lin_root = nn.Linear(in_channels, out_channels, bias=False) if root_weight else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_channels) if self.in_channels > 0 else 0.0
        nn.init.uniform_(self.lin_neigh.weight, -bound, bound)
        if self.lin_neigh.bias is not None:
            nn.init.zeros_(self.lin_neigh.bias)
        if self.lin_root is not None:
            nn.init.uniform_(self.lin_root.weight, -bound, bound)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        neigh_sum = torch.zeros_like(x)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            neigh_sum.index_add_(0, dst, x[src])
            deg = torch.zeros(num_nodes, dtype=x.dtype, device=x.device)
            deg.index_add_(0, dst, torch.ones(src.size(0), dtype=x.dtype, device=x.device))
            neigh_mean = neigh_sum / deg.clamp(min=1.0).unsqueeze(-1)
        else:
            neigh_mean = neigh_sum

        out = self.lin_neigh(neigh_mean)
        if self.lin_root is not None:
            out = out + self.lin_root(x)
        if self.normalize:
            out = F.normalize(out, p=2, dim=-1)
        return out


def _make_norm(norm: NormType, dim: int) -> nn.Module:
    if norm == "batch":
        return nn.BatchNorm1d(dim)
    if norm == "layer":
        return nn.LayerNorm(dim)
    if norm == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm type: {norm}")


class _BaseScratchGNN(nn.Module):
    """Shared encoder + classification head supporting depth 1-3, residual & raw-feature skip."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int = 1,
        num_layers: int = 2,
        dropout: float = 0.3,
        norm: NormType = "layer",
        residual: bool = True,
        raw_skip: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.residual = residual
        self.raw_skip = raw_skip

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.res_projs = nn.ModuleList()

        head_in = hidden_channels + (in_channels if raw_skip else 0)
        self.head = nn.Linear(head_in, out_channels)
        self._norm_type = norm

    def _build_layers(self, make_layer) -> None:
        for i in range(self.num_layers):
            in_dim = self.in_channels if i == 0 else self.hidden_channels
            self.convs.append(make_layer(in_dim, self.hidden_channels, i))
            self.norms.append(_make_norm(self._norm_type, self.hidden_channels))
            if self.residual:
                self.res_projs.append(
                    nn.Identity() if in_dim == self.hidden_channels else nn.Linear(in_dim, self.hidden_channels, bias=False)
                )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute hidden node embeddings of shape `[N, hidden_channels]`."""
        h = x
        for idx, (conv, norm) in enumerate(zip(self.convs, self.norms, strict=True)):
            h_in = h
            h = conv(h, edge_index)
            h = norm(h)
            if self.residual:
                h = h + self.res_projs[idx](h_in)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        emb = self.encode(x, edge_index)
        feat = torch.cat([emb, x], dim=-1) if self.raw_skip else emb
        logits = self.head(feat)
        return logits.squeeze(-1) if self.out_channels == 1 else logits


class ScratchGCN(_BaseScratchGNN):
    """Configurable multi-layer GCN built exclusively from `GCNLayer`."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 1,
        num_layers: int = 2,
        dropout: float = 0.3,
        norm: NormType = "layer",
        residual: bool = True,
        raw_skip: bool = False,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout,
            norm=norm,
            residual=residual,
            raw_skip=raw_skip,
        )
        self._build_layers(lambda d_in, d_out, _i: GCNLayer(d_in, d_out))


class ScratchGAT(_BaseScratchGNN):
    """Configurable multi-layer GAT built exclusively from `GATLayer`."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 1,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.3,
        attn_dropout: float = 0.2,
        norm: NormType = "layer",
        residual: bool = True,
        raw_skip: bool = False,
    ) -> None:
        if hidden_channels % heads != 0:
            raise ValueError(f"hidden_channels ({hidden_channels}) must be divisible by heads ({heads})")
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout,
            norm=norm,
            residual=residual,
            raw_skip=raw_skip,
        )
        self.heads = heads
        self.attn_dropout = attn_dropout
        per_head = hidden_channels // heads
        self._build_layers(
            lambda d_in, _d_out, _i: GATLayer(
                d_in,
                per_head,
                heads=heads,
                concat=True,
                dropout=attn_dropout,
            )
        )


class ScratchGraphSAGE(_BaseScratchGNN):
    """Configurable multi-layer GraphSAGE built exclusively from `SAGELayer`."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 1,
        num_layers: int = 2,
        dropout: float = 0.3,
        norm: NormType = "layer",
        residual: bool = True,
        raw_skip: bool = False,
        l2_normalize: bool = False,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=dropout,
            norm=norm,
            residual=residual,
            raw_skip=raw_skip,
        )
        self._build_layers(lambda d_in, d_out, _i: SAGELayer(d_in, d_out, normalize=l2_normalize))
