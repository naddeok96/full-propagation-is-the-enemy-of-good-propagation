"""Training and checkpoint helpers."""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import LossBreakdown, compute_training_loss
from .metrics import BatchMetrics
from .models import build_model, logits_from_output, model_config_to_dict


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def append_csv_row(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    dataset_size: int,
    ce_weight: float,
    nll_weight: float,
    kl_weight: float,
    var_eps: float,
    amp: bool = False,
) -> Dict[str, float]:
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=amp and device.type == "cuda")
    metrics = BatchMetrics()
    ce_sum = 0.0
    nll_sum = 0.0
    kl_sum = 0.0
    pbar = tqdm(loader, desc="train", leave=False)
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            output = model(x)
            loss, breakdown = compute_training_loss(
                output,
                y,
                model,
                dataset_size=dataset_size,
                ce_weight=ce_weight,
                nll_weight=nll_weight,
                kl_weight=kl_weight,
                var_eps=var_eps,
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch = y.numel()
        metrics.update_predictions(output, y, loss=float(loss.detach().cpu()))
        ce_sum += breakdown.ce * batch
        nll_sum += breakdown.gaussian_nll * batch
        kl_sum += breakdown.kl * batch
        pbar.set_postfix(acc=f"{metrics.correct / max(1, metrics.total):.3f}", loss=f"{loss.item():.3f}")
    result = metrics.as_dict()
    total = max(1, metrics.total)
    result.update({"ce": ce_sum / total, "gaussian_nll": nll_sum / total, "kl": kl_sum / total})
    return result


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    dataset_size: int,
    ce_weight: float = 1.0,
    nll_weight: float = 0.01,
    kl_weight: float = 1.0,
    var_eps: float = 1e-4,
    desc: str = "eval",
) -> Dict[str, float]:
    model.eval()
    metrics = BatchMetrics()
    ce_sum = 0.0
    nll_sum = 0.0
    kl_sum = 0.0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        output = model(x)
        loss, breakdown = compute_training_loss(
            output,
            y,
            model,
            dataset_size=dataset_size,
            ce_weight=ce_weight,
            nll_weight=nll_weight,
            kl_weight=kl_weight,
            var_eps=var_eps,
        )
        batch = y.numel()
        metrics.update_predictions(output, y, loss=float(loss.detach().cpu()))
        ce_sum += breakdown.ce * batch
        nll_sum += breakdown.gaussian_nll * batch
        kl_sum += breakdown.kl * batch
    result = metrics.as_dict()
    total = max(1, metrics.total)
    result.update({"ce": ce_sum / total, "gaussian_nll": nll_sum / total, "kl": kl_sum / total})
    return result


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    epoch: int,
    model_type: str,
    model_kwargs: Dict[str, Any],
    metrics: Dict[str, float],
    args: Optional[Dict[str, Any]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_type": model_type,
        "model_kwargs": model_kwargs,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "metrics": metrics,
        "args": args or {},
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[nn.Module, Dict[str, Any]]:
    ckpt = torch.load(path, map_location=device)
    model_type = ckpt.get("model_type")
    model_kwargs = ckpt.get("model_kwargs", {})
    if model_type is None:
        raise KeyError(f"Checkpoint {path} does not contain model_type")
    model = build_model(model_type, **model_kwargs).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def write_json(path: str | Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
