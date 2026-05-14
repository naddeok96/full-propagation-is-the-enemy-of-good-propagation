"""Metrics for training and SNR attack evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import torch
from torch import Tensor
import torch.nn.functional as F

from .models import logits_from_output, probs_from_output


@dataclass
class BatchMetrics:
    correct: int = 0
    total: int = 0
    loss_sum: float = 0.0
    entropy_sum: float = 0.0
    confidence_sum: float = 0.0
    prob_var_sum: float = 0.0
    prob_var_count: int = 0
    logit_var_sum: float = 0.0
    logit_var_count: int = 0
    actual_snr_sum: float = 0.0
    actual_snr_count: int = 0

    def update_predictions(self, output: Tensor | Dict[str, Tensor], target: Tensor, loss: Optional[float] = None) -> None:
        logits = logits_from_output(output)
        probs = probs_from_output(output)
        pred = logits.argmax(dim=1)
        batch = int(target.numel())
        self.correct += int((pred == target).sum().detach().cpu())
        self.total += batch
        if loss is not None:
            self.loss_sum += float(loss) * batch
        entropy = predictive_entropy(probs)
        self.entropy_sum += float(entropy.sum().detach().cpu())
        self.confidence_sum += float(probs.max(dim=1).values.sum().detach().cpu())
        if isinstance(output, dict):
            prob_var = output.get("prob_var")
            if prob_var is not None:
                self.prob_var_sum += float(prob_var.sum(dim=1).sum().detach().cpu())
                self.prob_var_count += batch
            logit_var = output.get("logit_var")
            if logit_var is not None:
                self.logit_var_sum += float(logit_var.mean(dim=1).sum().detach().cpu())
                self.logit_var_count += batch

    def update_snr(self, actual_snr_db: Optional[Tensor]) -> None:
        if actual_snr_db is None:
            return
        actual_snr_db = actual_snr_db.detach()
        finite = torch.isfinite(actual_snr_db)
        if finite.any():
            self.actual_snr_sum += float(actual_snr_db[finite].sum().cpu())
            self.actual_snr_count += int(finite.sum().cpu())

    def as_dict(self) -> dict:
        total = max(1, self.total)
        return {
            "accuracy": self.correct / total,
            "loss": self.loss_sum / total if self.loss_sum else float("nan"),
            "avg_entropy": self.entropy_sum / total,
            "avg_confidence": self.confidence_sum / total,
            "avg_prob_variance": self.prob_var_sum / self.prob_var_count if self.prob_var_count else float("nan"),
            "avg_logit_variance": self.logit_var_sum / self.logit_var_count if self.logit_var_count else float("nan"),
            "actual_snr_db": self.actual_snr_sum / self.actual_snr_count if self.actual_snr_count else float("nan"),
            "n": self.total,
        }


def predictive_entropy(probs: Tensor, eps: float = 1e-8) -> Tensor:
    return -(probs.clamp_min(eps) * probs.clamp_min(eps).log()).sum(dim=1)


def accuracy_from_logits(logits: Tensor, target: Tensor) -> float:
    return float((logits.argmax(dim=1) == target).float().mean().detach().cpu())


def signal_to_noise_db(clean: Tensor, perturbed: Tensor, eps: float = 1e-12) -> Tensor:
    """Per-sample SNR in dB for tensors in [0, 1] pixel space."""

    clean_flat = clean.detach().reshape(clean.shape[0], -1)
    noise_flat = (perturbed.detach() - clean.detach()).reshape(clean.shape[0], -1)
    signal_power = clean_flat.pow(2).mean(dim=1).clamp_min(eps)
    noise_power = noise_flat.pow(2).mean(dim=1).clamp_min(eps)
    return 10.0 * torch.log10(signal_power / noise_power)
