"""
Loss functions for multi-label classification with class imbalance.

Includes:
    * FocalLoss      — Lin et al. 2017, with multi-label sigmoid extension
    * AsymmetricLoss — Ridnik et al. 2021 (ASL), the SOTA for multi-label

Both handle class weights and pos_weight for further imbalance correction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multi-label focal loss.

        FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma:      Focusing parameter (typical 1.0 - 2.0).
        alpha:      Optional per-class weight tensor of shape [num_labels].
        pos_weight: Optional positive-class weight tensor of shape [num_labels].
        reduction:  'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
        pos_weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Numerically stable BCE-with-logits per-element loss.
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight
        )
        # p_t = exp(-bce) for both positive and negative targets.
        p_t = torch.exp(-bce)
        focal_term = (1.0 - p_t).clamp(min=1e-8) ** self.gamma
        loss = focal_term * bce
        if self.alpha is not None:
            loss = loss * self.alpha.to(loss.device)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for Multi-Label Classification (Ridnik et al. 2021).

    Significantly outperforms BCE / focal on imbalanced multi-label problems
    by decoupling positive / negative focusing and probability shifting.

    Args:
        gamma_neg:    focusing for negatives (default 4)
        gamma_pos:    focusing for positives (default 1)
        clip:         probability margin clip for negatives (default 0.05)
        eps:          numerical stability term
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x_sigmoid = torch.sigmoid(logits)
        xs_pos = x_sigmoid
        xs_neg = 1.0 - x_sigmoid
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1 - targets)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            loss = loss * one_sided_w

        loss = -loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(name: str, **kwargs) -> nn.Module:
    """Factory: 'bce' | 'focal' | 'asl'."""
    name = name.lower()
    if name in {"bce", "bcewithlogits"}:
        return nn.BCEWithLogitsLoss(
            pos_weight=kwargs.get("pos_weight"),
        )
    if name == "focal":
        return FocalLoss(
            gamma=kwargs.get("gamma", 2.0),
            alpha=kwargs.get("alpha"),
            pos_weight=kwargs.get("pos_weight"),
        )
    if name in {"asl", "asymmetric"}:
        return AsymmetricLoss(
            gamma_neg=kwargs.get("gamma_neg", 4.0),
            gamma_pos=kwargs.get("gamma_pos", 1.0),
            clip=kwargs.get("clip", 0.05),
        )
    raise ValueError(f"Unknown loss: {name}")
