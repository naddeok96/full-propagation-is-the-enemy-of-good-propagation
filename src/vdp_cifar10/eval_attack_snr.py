"""Evaluate checkpoints under FGSM attacks at several SNR levels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
from tqdm import tqdm

from .attacks import fgsm_snr_attack
from .constants import CIFAR10_CLASSES
from .data import get_cifar10_loaders
from .metrics import BatchMetrics
from .train_utils import get_device, load_checkpoint, set_seed


def parse_checkpoint_arg(item: str) -> Tuple[str, str]:
    if "=" not in item:
        path = Path(item)
        return path.stem, item
    name, path = item.split("=", 1)
    return name.strip(), path.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more name=path checkpoint specs, e.g. regular=runs/regular/checkpoints/best.pt",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-csv", default="results/fgsm_snr_results.csv")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--snr-db", type=float, nargs="+", default=[40, 35, 30, 25, 20, 15])
    parser.add_argument("--targeted", action="store_true", help="Use targeted FGSM instead of untargeted FGSM")
    parser.add_argument("--target-class", type=int, default=3, help="Target class for targeted FGSM; 3 is cat in CIFAR-10")
    parser.add_argument("--max-batches", type=int, default=None, help="Debug option to evaluate only the first N batches")
    return parser.parse_args()


@torch.no_grad()
def evaluate_clean(model: nn.Module, loader, device: torch.device, max_batches: Optional[int] = None) -> Dict[str, float]:
    model.eval()
    metrics = BatchMetrics()
    for batch_idx, (x, y) in enumerate(tqdm(loader, desc="clean", leave=False)):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        output = model(x)
        metrics.update_predictions(output, y)
    return metrics.as_dict()


def evaluate_fgsm_snr(
    model: nn.Module,
    loader,
    device: torch.device,
    snr_db: float,
    targeted: bool,
    target_class: int,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    metrics = BatchMetrics()
    for batch_idx, (x, y) in enumerate(tqdm(loader, desc=f"fgsm {snr_db:g}dB", leave=False)):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x_adv, actual_snr = fgsm_snr_attack(
            model,
            x,
            y,
            snr_db=snr_db,
            targeted=targeted,
            target_class=target_class,
        )
        with torch.no_grad():
            output = model(x_adv)
        metrics.update_predictions(output, y)
        metrics.update_snr(actual_snr)
    return metrics.as_dict()


def write_rows(path: str | Path, rows: List[Dict[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    loaders = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_size=1,
        num_workers=args.num_workers,
        seed=args.seed,
        download=args.download,
        augment=False,
        pin_memory=device.type == "cuda",
    )

    attack_name = "targeted_fgsm" if args.targeted else "untargeted_fgsm"
    target_name = CIFAR10_CLASSES[args.target_class] if 0 <= args.target_class < len(CIFAR10_CLASSES) else str(args.target_class)
    rows: List[Dict[str, object]] = []

    for ckpt_name, ckpt_path in map(parse_checkpoint_arg, args.checkpoints):
        model, ckpt = load_checkpoint(ckpt_path, device)
        model_type = ckpt.get("model_type", ckpt_name)
        print(f"Evaluating {ckpt_name} ({model_type}) from {ckpt_path}")
        clean = evaluate_clean(model, loaders.test, device, max_batches=args.max_batches)
        clean_row = {
            "checkpoint_name": ckpt_name,
            "model_type": model_type,
            "attack": "clean",
            "targeted": False,
            "target_class": "",
            "target_class_name": "",
            "requested_snr_db": "clean",
            **clean,
            "delta_accuracy_vs_clean": 0.0,
            "delta_avg_entropy_vs_clean": 0.0,
            "delta_avg_prob_variance_vs_clean": 0.0,
            "delta_avg_logit_variance_vs_clean": 0.0,
        }
        rows.append(clean_row)
        for snr_db in args.snr_db:
            result = evaluate_fgsm_snr(
                model,
                loaders.test,
                device,
                snr_db=snr_db,
                targeted=args.targeted,
                target_class=args.target_class,
                max_batches=args.max_batches,
            )
            row = {
                "checkpoint_name": ckpt_name,
                "model_type": model_type,
                "attack": attack_name,
                "targeted": args.targeted,
                "target_class": args.target_class if args.targeted else "",
                "target_class_name": target_name if args.targeted else "",
                "requested_snr_db": snr_db,
                **result,
                "delta_accuracy_vs_clean": result["accuracy"] - clean["accuracy"],
                "delta_avg_entropy_vs_clean": result["avg_entropy"] - clean["avg_entropy"],
                "delta_avg_prob_variance_vs_clean": result["avg_prob_variance"] - clean["avg_prob_variance"]
                if result["avg_prob_variance"] == result["avg_prob_variance"] and clean["avg_prob_variance"] == clean["avg_prob_variance"]
                else float("nan"),
                "delta_avg_logit_variance_vs_clean": result["avg_logit_variance"] - clean["avg_logit_variance"]
                if result["avg_logit_variance"] == result["avg_logit_variance"] and clean["avg_logit_variance"] == clean["avg_logit_variance"]
                else float("nan"),
            }
            rows.append(row)
            print(
                f"  snr={snr_db:g}dB acc={result['accuracy']:.4f} "
                f"prob_var={result['avg_prob_variance']:.6g} entropy={result['avg_entropy']:.4f}"
            )

    write_rows(args.out_csv, rows)
    print(f"Wrote {args.out_csv}")


if __name__ == "__main__":
    main()
