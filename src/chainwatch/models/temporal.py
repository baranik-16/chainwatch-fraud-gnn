"""Temporal Graph Neural Network: causal snapshot-evolving GCN+GRU (`EvolveGCNGRU`).

Because Elliptic transactions are disjoint across the 49 snapshots (zero cross-timestep edges),
node-level recurrence has length 1. Instead, `EvolveGCNGRU` processes snapshots `t = 1..T`
sequentially using our pure-PyTorch `GCNLayer` spatial encoder while a causal `GRUCell`
tracks graph-level feature & embedding regime statistics over time and modulates each snapshot's
node representations via learned FiLM scale/shift + residual skip (EvolveGCN-inspired).
At test step `t`, the GRU only observes graph statistics up to `t` (never future steps or labels).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from chainwatch.models.gnn_scratch import GCNLayer


class EvolveGCNGRU(nn.Module):
    """Pure-PyTorch temporal GCN with causal GRU snapshot-context evolution."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        gru_hidden: int = 64,
        dropout: float = 0.3,
        raw_skip: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.gru_hidden = gru_hidden
        self.dropout = dropout
        self.raw_skip = raw_skip

        self.conv1 = GCNLayer(in_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.res1 = nn.Linear(in_channels, hidden_channels, bias=False)

        self.conv2 = GCNLayer(hidden_channels, hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)

        # Summarizes snapshot mean + std of layer-1 spatial embeddings -> causal GRU state
        self.snap_proj = nn.Linear(hidden_channels * 2, gru_hidden)
        self.gru = nn.GRUCell(gru_hidden, gru_hidden)

        # FiLM modulation (scale + shift) conditioned on causal temporal state c_t
        self.film_gamma = nn.Linear(gru_hidden, hidden_channels)
        self.film_beta = nn.Linear(gru_hidden, hidden_channels)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

        head_in = hidden_channels + (in_channels if raw_skip else 0)
        self.head = nn.Linear(head_in, 1)

    def forward_sequence(
        self,
        snapshots: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> list[torch.Tensor]:
        """Run causally over ordered `(x_t, edge_index_t)` snapshots.

        Returns a list of per-snapshot logit tensors `[N_t]`.
        """
        device = snapshots[0][0].device
        c_t = torch.zeros(self.gru_hidden, device=device, dtype=snapshots[0][0].dtype)
        outputs: list[torch.Tensor] = []

        for x_t, edge_t in snapshots:
            h1 = self.norm1(self.conv1(x_t, edge_t)) + self.res1(x_t)
            h1 = F.dropout(F.relu(h1), p=self.dropout, training=self.training)

            # Causal snapshot summary (mean & std of spatial embeddings at step t)
            snap_mean = h1.mean(dim=0)
            snap_std = h1.std(dim=0, unbiased=False)
            snap_vec = torch.tanh(self.snap_proj(torch.cat([snap_mean, snap_std], dim=-1)))
            c_t = self.gru(snap_vec, c_t)

            h2 = self.norm2(self.conv2(h1, edge_t)) + h1
            gamma = self.film_gamma(c_t)
            beta = self.film_beta(c_t)
            h2 = h2 * (1.0 + gamma) + beta
            h2 = F.dropout(F.relu(h2), p=self.dropout, training=self.training)

            feat = torch.cat([h2, x_t], dim=-1) if self.raw_skip else h2
            outputs.append(self.head(feat).squeeze(-1))

        return outputs
