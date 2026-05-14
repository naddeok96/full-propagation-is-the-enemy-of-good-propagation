"""FGSM attacks parameterized by desired SNR levels."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .metrics import signal_to_noise_db
from .models import logits_from_output


def epsilon_for_snr(x: Tensor, snr_db: float, eps: float = 1e-12) -> Tensor:
    """Return a per-sample L-infinity FGSM epsilon for an approximate SNR.

    For a sign perturbation, each changed pixel has magnitude epsilon, so the
    intended noise power is epsilon^2.  We set epsilon from each image's signal
    power, then clipping may make the actual SNR slightly different; the eval
    script records actual SNR after clipping.
    """

    x_flat = x.detach().reshape(x.shape[0], -1)
    signal_power = x_flat.pow(2).mean(dim=1, keepdim=True).clamp_min(eps)
    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    epsilon = torch.sqrt(signal_power / snr_linear)
    return epsilon.view(-1, *([1] * (x.dim() - 1)))


def fgsm_snr_attack(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    snr_db: float,
    targeted: bool = False,
    target_class: Optional[int] = None,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> Tuple[Tensor, Tensor]:
    """Generate an FGSM adversarial batch with a target SNR in pixel space.

    Args:
        model: Any model returning logits or a VDP output dict.
        x: Clean images in [0, 1].
        y: True labels.
        snr_db: Desired signal-to-noise ratio in dB. Lower means stronger attack.
        targeted: If true, move toward ``target_class`` by minimizing CE for that
            target. If false, move away from the true class.
        target_class: CIFAR-10 class index for a targeted attack.

    Returns:
        x_adv and actual per-sample SNR in dB after clipping.
    """

    was_training = model.training
    model.eval()
    x_adv = x.detach().clone().requires_grad_(True)
    output = model(x_adv)
    logits = logits_from_output(output)
    if targeted:
        if target_class is None:
            raise ValueError("target_class must be provided for targeted FGSM")
        labels = torch.full_like(y, int(target_class))
        loss = F.cross_entropy(logits, labels)
        direction = -1.0
    else:
        loss = F.cross_entropy(logits, y)
        direction = 1.0
    model.zero_grad(set_to_none=True)
    if x_adv.grad is not None:
        x_adv.grad.zero_()
    loss.backward()
    grad_sign = x_adv.grad.detach().sign()
    eps = epsilon_for_snr(x, snr_db).to(x.device, x.dtype)
    adv = torch.clamp(x.detach() + direction * eps * grad_sign, min=clip_min, max=clip_max)
    actual_snr = signal_to_noise_db(x.detach(), adv.detach())
    if was_training:
        model.train()
    return adv.detach(), actual_snr
