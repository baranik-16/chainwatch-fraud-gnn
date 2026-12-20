"""PyTorch Geometric reference GNN models used strictly for parity benchmarking."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from chainwatch.models.gnn_scratch import NormType, _make_norm


class _BasePyGGNN(nn.Module):
    """Reference PyG GNN matching `_BaseScratchGNN` depth, norm, residual, and raw skip."""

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
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.residual = residual
        self.raw_skip = raw_skip
        self._norm_type = norm

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.res_projs = nn.ModuleList()
        head_in = hidden_channels + (in_channels if raw_skip else 0)
        self.head = nn.Linear(head_in, out_channels)

    def _build_layers(self, make_layer) -> None:
        for i in range(self.num_layers):
            in_dim = self.in_channels if i == 0 else self.hidden_channels
            self.convs.append(make_layer(in_dim, self.hidden_channels, i))
            self.norms.append(_make_norm(self._norm_type, self.hidden_channels))
            if self.residual:
                self.res_projs.append(
                    nn.Identity()
                    if in_dim == self.hidden_channels
                    else nn.Linear(in_dim, self.hidden_channels, bias=False)
                )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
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


class PyGGCN(_BasePyGGNN):
    def __init__(self, in_channels: int, hidden_channels: int = 128, **kwargs) -> None:
        super().__init__(in_channels=in_channels, hidden_channels=hidden_channels, **kwargs)
        self._build_layers(lambda d_in, d_out, _i: GCNConv(d_in, d_out))


class PyGGAT(_BasePyGGNN):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        heads: int = 4,
        attn_dropout: float = 0.2,
        **kwargs,
    ) -> None:
        super().__init__(in_channels=in_channels, hidden_channels=hidden_channels, **kwargs)
        per_head = hidden_channels // heads
        self._build_layers(
            lambda d_in, _d_out, _i: GATConv(
                d_in, per_head, heads=heads, concat=True, dropout=attn_dropout
            )
        )


class PyGGraphSAGE(_BasePyGGNN):
    def __init__(self, in_channels: int, hidden_channels: int = 128, **kwargs) -> None:
        super().__init__(in_channels=in_channels, hidden_channels=hidden_channels, **kwargs)
        self._build_layers(lambda d_in, d_out, _i: SAGEConv(d_in, d_out, aggr="mean"))
