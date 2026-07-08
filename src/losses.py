"""Loss functions for imbalanced multi-class classification.

Implemented:
  * Standard cross-entropy (CE)         -- baseline
  * Class-weighted CE (inverse-freq)    -- weak baseline
  * Focal Loss (Lin et al., 2017)
  * Class-Balanced Focal Loss (Cui et al., 2019)

The Class-Balanced reweighting uses the *effective number of samples*:
    w_c = (1 - beta) / (1 - beta^{n_c})
which we then normalise so the weights have mean 1 (mathematically
equivalent to multiplying the loss by a constant, but it keeps the loss
magnitude comparable to the unweighted case for monitoring).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------ inverse-frequency weights ------------------------------
def inverse_frequency_weights(
    class_counts: Sequence[int], device: torch.device | str = "cpu"
) -> torch.Tensor:
    """w_c proportional to 1 / n_c, normalised to mean 1."""
    counts = torch.tensor(class_counts, dtype=torch.float, device=device)
    w = 1.0 / counts.clamp(min=1.0)
    return w * (w.numel() / w.sum())


# ------------------ Class-balanced weights (Cui et al., 2019) --------------
def class_balanced_weights(
    class_counts: Sequence[int],
    beta: float = 0.9999,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    counts = torch.tensor(class_counts, dtype=torch.float, device=device)
    effective_num = 1.0 - torch.pow(beta, counts)
    w = (1.0 - beta) / effective_num.clamp(min=1e-12)
    return w * (w.numel() / w.sum())


# ------------------ Focal loss (Lin et al., 2017) --------------------------
class FocalLoss(nn.Module):
    """Multi-class focal loss.

    Args:
        alpha:   optional per-class weight vector of shape (K,).
        gamma:   focusing parameter; γ=0 reduces to weighted CE.
        reduction: 'mean' (default) | 'sum' | 'none'.
    """

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        # `register_buffer` so .to(device) moves the weights with the model.
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)  # (B,)
        pt = log_pt.exp()
        focal = (1.0 - pt) ** self.gamma
        loss = -focal * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha.gather(0, target)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# ------------------ Factory used by train.py -------------------------------
def build_loss(
    kind: str,
    class_counts: Sequence[int] | None,
    gamma: float = 2.0,
    beta: float = 0.9999,
    device: torch.device | str = "cpu",
) -> nn.Module:
    kind = kind.lower()
    if kind == "ce":
        return nn.CrossEntropyLoss()
    if kind == "weighted_ce":
        assert class_counts is not None, "weighted_ce needs class_counts"
        w = inverse_frequency_weights(class_counts, device=device)
        return nn.CrossEntropyLoss(weight=w)
    if kind == "focal":
        return FocalLoss(alpha=None, gamma=gamma)
    if kind == "cb_focal":
        assert class_counts is not None, "cb_focal needs class_counts"
        w = class_balanced_weights(class_counts, beta=beta, device=device)
        return FocalLoss(alpha=w, gamma=gamma)
    raise ValueError(f"Unknown loss kind: {kind}")


# ======================= Taxonomy-aware components =========================
# These power the paper's methodological contribution (M1 multi-task coarse
# head, M2 hierarchy-aware soft labels). They sit on top of the flat losses
# above and reduce to them when the taxonomy signal is switched off, which
# keeps the ablation clean.

def to_coarse_targets(
    fine_targets: torch.Tensor, fine_to_coarse: Sequence[int]
) -> torch.Tensor:
    """Map fine-class targets (B,) to coarse-group targets (B,).

    ``fine_to_coarse[k]`` is the coarse-group id of fine class ``k`` (see
    ``src.cwe_hierarchy.fine_to_coarse_index``). Used by the M1 auxiliary head.
    """
    lut = torch.as_tensor(list(fine_to_coarse), dtype=torch.long,
                          device=fine_targets.device)
    return lut[fine_targets]


class HierarchicalSoftLabelLoss(nn.Module):
    """Hierarchy-aware soft-label loss (the paper's M2 mechanism).

    Standard training puts all label mass on the gold class. Here we keep
    ``1 - smoothing`` on the gold class and spread ``smoothing`` uniformly over
    the gold class's *siblings* -- the other fine classes sharing its coarse
    parent. Confusing two memory-safety CWEs (e.g. CWE-787 vs CWE-125) is then
    penalised less than confusing a memory-safety CWE with an access-control
    one, encoding the CWE taxonomy directly in the objective. If a class has no
    sibling in the retained label space, its smoothed mass stays on the gold
    class (so it is never thrown away).

    The loss is a strict generalisation of (CB-)Focal: with ``smoothing=0`` it
    reproduces ``FocalLoss(alpha, gamma)`` exactly, so switching M2 on/off in an
    ablation isolates the taxonomy effect and nothing else.

        loss_i = - alpha[y_i] * sum_k  q_{i,k} * (1 - p_{i,k})^gamma * log p_{i,k}

    where q_i is the sibling-smoothed target distribution for example i, p_i is
    the softmax over the K logits, alpha is an optional per-class weight vector
    (e.g. the class-balanced weights from ``class_balanced_weights``), and gamma
    is the focal focusing parameter.

    Args:
        sibling_matrix: K x K 0/1 matrix; (i, j)=1 iff i, j share a coarse
            parent and i != j (see ``cwe_hierarchy.sibling_indicator``).
        smoothing: total mass moved from the gold class to its siblings.
        alpha: optional per-class weight vector of shape (K,).
        gamma: focal focusing parameter; 0 disables focal modulation.
        reduction: 'mean' (default) | 'sum' | 'none'.
    """

    def __init__(
        self,
        sibling_matrix,
        smoothing: float = 0.1,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        sib = torch.as_tensor(sibling_matrix, dtype=torch.float)
        self.register_buffer("sibling", sib)                 # (K, K)
        self.register_buffer("sib_count", sib.sum(dim=1))    # (K,)
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None
        self.smoothing = float(smoothing)
        self.gamma = float(gamma)
        self.reduction = reduction

    def _soft_targets(self, target: torch.Tensor, K: int) -> torch.Tensor:
        """Build the (B, K) sibling-smoothed target distribution."""
        B = target.shape[0]
        q = torch.zeros(B, K, device=target.device, dtype=torch.float)
        sib_count = self.sib_count.to(target.device)            # (K,)
        n_sib = sib_count[target]                               # (B,)
        has_sib = n_sib > 0
        # Gold-class mass: 1 - smoothing when siblings exist, else full 1.0.
        gold_mass = torch.where(
            has_sib,
            torch.full_like(n_sib, 1.0 - self.smoothing),
            torch.ones_like(n_sib),
        )
        q.scatter_(1, target.unsqueeze(1), gold_mass.unsqueeze(1))
        # Sibling mass: smoothing / n_sib spread over the sibling set.
        if self.smoothing > 0:
            sib_rows = self.sibling.to(target.device)[target]   # (B, K)
            per_sib = torch.where(
                has_sib, self.smoothing / n_sib.clamp(min=1.0),
                torch.zeros_like(n_sib),
            ).unsqueeze(1)                                       # (B, 1)
            q = q + sib_rows * per_sib
        return q

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        K = logits.shape[1]
        log_p = F.log_softmax(logits, dim=-1)                  # (B, K)
        p = log_p.exp()
        q = self._soft_targets(target, K)                      # (B, K)
        focal = (1.0 - p) ** self.gamma                        # (B, K)
        per_class = q * focal * (-log_p)                       # (B, K)
        loss = per_class.sum(dim=1)                            # (B,)
        if self.alpha is not None:
            loss = loss * self.alpha.to(target.device).gather(0, target)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_hier_loss(
    sibling_matrix,
    class_counts: Sequence[int] | None,
    base: str = "cb_focal",
    smoothing: float = 0.1,
    gamma: float = 2.0,
    beta: float = 0.9999,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Build the M2 hierarchy-aware loss with the imbalance handling implied by
    ``base`` (so M2 layers cleanly on top of the main CB-Focal recipe).

      * base='ce'        -> sibling-smoothed CE         (alpha=None, gamma=0)
      * base='focal'     -> sibling-smoothed Focal       (alpha=None, gamma)
      * base='cb_focal'  -> sibling-smoothed CB-Focal     (alpha=CB weights, gamma)
    """
    base = base.lower()
    if base == "ce":
        return HierarchicalSoftLabelLoss(sibling_matrix, smoothing=smoothing,
                                         alpha=None, gamma=0.0)
    if base == "focal":
        return HierarchicalSoftLabelLoss(sibling_matrix, smoothing=smoothing,
                                         alpha=None, gamma=gamma)
    if base == "cb_focal":
        assert class_counts is not None, "cb_focal base needs class_counts"
        w = class_balanced_weights(class_counts, beta=beta, device=device)
        return HierarchicalSoftLabelLoss(sibling_matrix, smoothing=smoothing,
                                         alpha=w, gamma=gamma)
    raise ValueError(f"Unknown hier base loss: {base}")
