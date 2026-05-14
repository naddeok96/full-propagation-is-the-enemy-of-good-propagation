"""Loss functions for deterministic and variance-only VDP models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .models import is_vdp_model, logits_from_output


@dataclass
class LossBreakdown:
    total: float
    ce: float
    gaussian_nll: float
    kl: float


def diagonal_gaussian_nll(
    target: Tensor,
    mean: Tensor,
    var: Tensor,
    var_eps: float = 1e-4,
    reduction: str = "mean",
) -> Tensor:
    """Negative log-likelihood under independent Gaussian dimensions.

    ``target``, ``mean``, and ``var`` are shaped ``[batch, num_classes]``.
    The variance is clamped for numerical stability.  A small nll weight is
    recommended for classification; cross entropy remains the primary loss.
    """

    var = var.clamp_min(var_eps)
    nll_per_dim = 0.5 * ((target - mean).pow(2) / var + torch.log(var))
    nll = nll_per_dim.sum(dim=1)
    if reduction == "sum":
        return nll.sum()
    if reduction == "none":
        return nll
    return nll.mean()


def vdp_classification_loss(
    output: Dict[str, Tensor],
    target: Tensor,
    model: nn.Module,
    dataset_size: int,
    ce_weight: float = 1.0,
    nll_weight: float = 0.01,
    kl_weight: float = 1.0,
    var_eps: float = 1e-4,
) -> Tuple[Tensor, LossBreakdown]:
    """CE + probability-space Gaussian NLL + KL/N for VDP models."""

    logits = output["logits"]
    probs = output["probs"]
    prob_var = output["prob_var"]
    num_classes = logits.shape[1]
    one_hot = F.one_hot(target, num_classes=num_classes).to(dtype=logits.dtype)

    ce = F.cross_entropy(logits, target)
    gaussian_nll = diagonal_gaussian_nll(one_hot, probs, prob_var, var_eps=var_eps)
    if hasattr(model, "kl_divergence"):
        kl_raw = model.kl_divergence()
    else:
        kl_raw = torch.zeros((), device=logits.device)
    kl = kl_raw / max(1, dataset_size)
    total = ce_weight * ce + nll_weight * gaussian_nll + kl_weight * kl
    breakdown = LossBreakdown(
        total=float(total.detach().cpu()),
        ce=float(ce.detach().cpu()),
        gaussian_nll=float(gaussian_nll.detach().cpu()),
        kl=float(kl.detach().cpu()),
    )
    return total, breakdown


def compute_training_loss(
    output: Tensor | Dict[str, Tensor],
    target: Tensor,
    model: nn.Module,
    dataset_size: int,
    ce_weight: float = 1.0,
    nll_weight: float = 0.01,
    kl_weight: float = 1.0,
    var_eps: float = 1e-4,
) -> Tuple[Tensor, LossBreakdown]:
    """Dispatch deterministic CE or VDP objective based on model output."""

    if isinstance(output, dict):
        return vdp_classification_loss(
            output,
            target,
            model,
            dataset_size,
            ce_weight=ce_weight,
            nll_weight=nll_weight,
            kl_weight=kl_weight,
            var_eps=var_eps,
        )
    ce = F.cross_entropy(logits_from_output(output), target)
    breakdown = LossBreakdown(total=float(ce.detach().cpu()), ce=float(ce.detach().cpu()), gaussian_nll=0.0, kl=0.0)
    return ce, breakdown
