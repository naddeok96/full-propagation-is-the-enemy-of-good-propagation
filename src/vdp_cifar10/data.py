"""CIFAR-10 data loading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Subset


@dataclass
class DataLoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    train_size: int
    val_size: int
    test_size: int


def _import_torchvision():
    try:
        from torchvision import datasets, transforms  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on local install
        raise RuntimeError(
            "torchvision could not be imported. Install a PyTorch/torchvision pair "
            "with matching CUDA/CPU build, then retry."
        ) from exc
    return datasets, transforms


def get_transforms(augment: bool = True):
    """Return train and eval transforms that keep tensors in [0, 1]."""

    _, transforms = _import_torchvision()
    train_ops = []
    if augment:
        train_ops.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ])
    train_ops.append(transforms.ToTensor())
    eval_ops = [transforms.ToTensor()]
    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def get_cifar10_loaders(
    data_dir: str | Path = "data",
    batch_size: int = 128,
    val_size: int = 5000,
    num_workers: int = 4,
    seed: int = 0,
    download: bool = True,
    augment: bool = True,
    pin_memory: bool = True,
) -> DataLoaders:
    """Create train/val/test loaders for CIFAR-10.

    CIFAR images are returned in [0, 1]. Models perform mean/std normalization
    internally so adversarial SNR is measured in pixel space.
    """

    datasets, _ = _import_torchvision()
    data_dir = Path(data_dir)
    train_tf, eval_tf = get_transforms(augment=augment)
    full_train_aug = datasets.CIFAR10(root=str(data_dir), train=True, transform=train_tf, download=download)
    full_train_eval = datasets.CIFAR10(root=str(data_dir), train=True, transform=eval_tf, download=download)
    test_set = datasets.CIFAR10(root=str(data_dir), train=False, transform=eval_tf, download=download)

    val_size = int(val_size)
    val_size = min(max(val_size, 0), len(full_train_aug) - 1)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(full_train_aug), generator=generator).tolist()
    val_indices = perm[:val_size]
    train_indices = perm[val_size:]

    train_set = Subset(full_train_aug, train_indices)
    val_set = Subset(full_train_eval, val_indices)

    common = dict(num_workers=num_workers, pin_memory=pin_memory)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, drop_last=False, **common)
    return DataLoaders(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        train_size=len(train_set),
        val_size=len(val_set),
        test_size=len(test_set),
    )
