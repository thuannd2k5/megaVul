"""Tests for src.losses - shapes, reductions, gradient flow."""
import pytest
import torch

from src.losses import (
    FocalLoss,
    build_loss,
    class_balanced_weights,
    inverse_frequency_weights,
)


def test_focal_loss_reduces_to_ce_when_gamma_zero():
    torch.manual_seed(0)
    logits = torch.randn(8, 5)
    target = torch.randint(0, 5, (8,))
    focal = FocalLoss(gamma=0.0)(logits, target)
    ce = torch.nn.functional.cross_entropy(logits, target)
    # With γ=0 and no class weights, focal loss equals standard CE.
    assert torch.allclose(focal, ce, atol=1e-6)


def test_focal_loss_down_weights_easy_examples():
    # Build logits where the correct class has very high confidence.
    logits = torch.tensor([[10.0, 0.0, 0.0]])
    target = torch.tensor([0])
    ce = torch.nn.functional.cross_entropy(logits, target).item()
    focal2 = FocalLoss(gamma=2.0)(logits, target).item()
    focal5 = FocalLoss(gamma=5.0)(logits, target).item()
    # Easy example -> focal heavily reduces the loss.
    assert focal2 < ce
    assert focal5 < focal2


def test_class_balanced_weights_have_mean_one():
    w = class_balanced_weights([10, 100, 1000], beta=0.9999)
    assert pytest.approx(w.mean().item(), abs=1e-4) == 1.0
    # Rarer classes weighted more.
    assert w[0] > w[1] > w[2]


def test_inverse_frequency_weights():
    w = inverse_frequency_weights([10, 100, 1000])
    assert pytest.approx(w.mean().item(), abs=1e-4) == 1.0
    assert w[0] > w[1] > w[2]


def test_build_loss_factory():
    counts = [50, 200, 500]
    for kind in ["ce", "weighted_ce", "focal", "cb_focal"]:
        loss_fn = build_loss(kind, counts)
        logits = torch.randn(4, 3, requires_grad=True)
        y = torch.tensor([0, 1, 2, 0])
        loss = loss_fn(logits, y)
        assert loss.dim() == 0
        loss.backward()
        assert logits.grad is not None


def test_build_loss_unknown_raises():
    with pytest.raises(ValueError):
        build_loss("nonexistent_loss", [1, 2, 3])


# ===================== Taxonomy-aware losses (M1 / M2) =====================
from src.losses import (
    HierarchicalSoftLabelLoss,
    build_hier_loss,
    to_coarse_targets,
)


def _toy_siblings():
    # 4 fine classes: {0,1} share a parent, {2,3} share a parent.
    return [[0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0]]


def test_to_coarse_targets_maps_fine_to_coarse():
    f2c = [0, 0, 1, 1]  # classes 0,1 -> group 0 ; classes 2,3 -> group 1
    y = torch.tensor([0, 1, 2, 3, 2])
    coarse = to_coarse_targets(y, f2c)
    assert coarse.tolist() == [0, 0, 1, 1, 1]


def test_hier_loss_reduces_to_ce_when_smoothing_zero():
    torch.manual_seed(0)
    logits = torch.randn(8, 4)
    target = torch.randint(0, 4, (8,))
    hier = HierarchicalSoftLabelLoss(_toy_siblings(), smoothing=0.0, gamma=0.0)
    ce = torch.nn.functional.cross_entropy(logits, target)
    # smoothing=0, gamma=0, alpha=None -> plain CE.
    assert torch.allclose(hier(logits, target), ce, atol=1e-6)


def test_hier_loss_reduces_to_focal_when_smoothing_zero():
    torch.manual_seed(0)
    logits = torch.randn(8, 4)
    target = torch.randint(0, 4, (8,))
    hier = HierarchicalSoftLabelLoss(_toy_siblings(), smoothing=0.0, gamma=2.0)
    focal = FocalLoss(gamma=2.0)(logits, target)
    # With no smoothing, M2 must equal Focal exactly (clean ablation property).
    assert torch.allclose(hier(logits, target), focal, atol=1e-6)


def test_hier_soft_targets_put_mass_on_siblings():
    loss = HierarchicalSoftLabelLoss(_toy_siblings(), smoothing=0.2)
    target = torch.tensor([0])           # class 0, sibling is class 1
    q = loss._soft_targets(target, K=4)
    assert torch.allclose(q[0, 0], torch.tensor(0.8))   # gold mass
    assert torch.allclose(q[0, 1], torch.tensor(0.2))   # sibling gets all eps
    assert torch.allclose(q[0, 2], torch.tensor(0.0))
    assert torch.allclose(q.sum(), torch.tensor(1.0))   # still a distribution


def test_hier_soft_targets_no_sibling_keeps_full_mass():
    # Class 2 has a sibling (3) in the toy set; make a lone-class set instead.
    lone = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    loss = HierarchicalSoftLabelLoss(lone, smoothing=0.3)
    q = loss._soft_targets(torch.tensor([1]), K=3)
    assert torch.allclose(q[0, 1], torch.tensor(1.0))   # no sibling -> mass stays
    assert torch.allclose(q.sum(), torch.tensor(1.0))


def test_build_hier_loss_variants_flow_gradients():
    counts = [50, 200, 30, 500]
    for base in ["ce", "focal", "cb_focal"]:
        loss_fn = build_hier_loss(_toy_siblings(), class_counts=counts,
                                  base=base, smoothing=0.1)
        logits = torch.randn(4, 4, requires_grad=True)
        y = torch.tensor([0, 1, 2, 3])
        loss = loss_fn(logits, y)
        assert loss.dim() == 0 and torch.isfinite(loss)
        loss.backward()
        assert logits.grad is not None


def test_build_hier_loss_unknown_base_raises():
    with pytest.raises(ValueError):
        build_hier_loss(_toy_siblings(), class_counts=[1, 1, 1, 1], base="nope")
