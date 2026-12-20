"""Unit tests for Phase 5 models: PyG references, EvolveGCNGRU causality, Focal loss, and Hybrid."""

from __future__ import annotations

import numpy as np
import torch

from chainwatch.models.gnn_pyg import PyGGAT, PyGGCN, PyGGraphSAGE
from chainwatch.models.hybrid import HybridGNNXGBoost
from chainwatch.models.temporal import EvolveGCNGRU
from chainwatch.training.gnn_trainer import FocalBCEWithLogitsLoss


def test_pyg_reference_models_smoke() -> None:
    x = torch.randn(16, 12)
    e = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=torch.long)
    for model in (PyGGCN(12, 16), PyGGAT(12, 16, heads=4), PyGGraphSAGE(12, 16)):
        out = model(x, e)
        assert out.shape == (16,)


def test_evolve_gcn_gru_is_strictly_causal() -> None:
    """Perturbing snapshot t=2 MUST NOT affect logits emitted at snapshot t=0 or t=1."""
    torch.manual_seed(42)
    model = EvolveGCNGRU(in_channels=10, hidden_channels=16, gru_hidden=8, dropout=0.0)
    model.eval()

    e = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    snaps_a = [(torch.randn(5, 10), e) for _ in range(3)]
    snaps_b = [
        (snaps_a[0][0].clone(), e),
        (snaps_a[1][0].clone(), e),
        (snaps_a[2][0] + 100.0, e),  # massive perturbation at future step 2
    ]

    with torch.no_grad():
        out_a = model.forward_sequence(snaps_a)
        out_b = model.forward_sequence(snaps_b)

    assert torch.allclose(out_a[0], out_b[0], atol=1e-6)
    assert torch.allclose(out_a[1], out_b[1], atol=1e-6)
    assert not torch.allclose(out_a[2], out_b[2], atol=1e-3)


def test_focal_loss_and_hybrid_smoke() -> None:
    loss_fn = FocalBCEWithLogitsLoss(pos_weight=5.0, gamma=2.0)
    logits = torch.tensor([1.5, -1.5, 0.2, -0.4], requires_grad=True)
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0])
    loss = loss_fn(logits, targets)
    assert loss.item() > 0.0
    loss.backward()
    assert logits.grad is not None

    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 8)).astype(np.float32)
    labels = np.array([1] * 8 + [0] * 24 + [-1] * 8, dtype=np.int8)
    edges = torch.tensor(
        [list(range(0, 39)), list(range(1, 40))], dtype=torch.long
    )
    train_mask = np.zeros(40, dtype=bool)
    train_mask[:24] = True
    train_mask &= labels >= 0
    eval_mask = np.zeros(40, dtype=bool)
    eval_mask[24:32] = True

    hyb = HybridGNNXGBoost(
        hidden_channels=16,
        num_layers=1,
        gnn_epochs=5,
        xgb_params={"n_estimators": 10, "max_depth": 3},
        seed=42,
    )
    hyb.fit(x, labels, edges, train_mask)
    probs = hyb.predict_proba(x, edges, eval_mask)
    assert probs.shape == (8,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
