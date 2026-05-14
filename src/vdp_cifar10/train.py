"""Train regular, full-VDP, or head-only-VDP CNNs on CIFAR-10."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

import torch

from .data import get_cifar10_loaders
from .models import ModelConfig, build_model, model_config_to_dict
from .train_utils import (
    append_csv_row,
    evaluate,
    get_device,
    save_checkpoint,
    set_seed,
    train_one_epoch,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-type", choices=["regular", "vdp_full", "vdp_head"], required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if missing")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--scheduler", choices=["cosine", "none"], default="cosine")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision")

    # Architecture / VDP knobs.
    parser.add_argument("--head-hidden-dim", type=int, default=256)
    parser.add_argument("--activation", choices=["elu", "relu"], default="elu")
    parser.add_argument("--prior-std", type=float, default=1.0)
    parser.add_argument("--rho-init", type=float, default=-8.0)
    parser.add_argument("--var-eps", type=float, default=1e-8)
    parser.add_argument("--no-input-normalize", action="store_true")

    # VDP objective weights. For regular CNN only CE is used.
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--nll-weight", type=float, default=0.01)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--loss-var-eps", type=float, default=1e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    run_name = args.run_name or f"{args.model_type}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(args.out_dir) / run_name
    ckpt_dir = run_dir / "checkpoints"
    metrics_csv = run_dir / "metrics.csv"
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = ModelConfig(
        head_hidden_dim=args.head_hidden_dim,
        activation=args.activation,
        normalize_inputs=not args.no_input_normalize,
        prior_std=args.prior_std,
        rho_init=args.rho_init,
        var_eps=args.var_eps,
    )
    model_kwargs = model_config_to_dict(cfg)
    write_json(run_dir / "config.json", {"args": vars(args), "model_kwargs": model_kwargs})

    loaders = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_size=args.val_size,
        num_workers=args.num_workers,
        seed=args.seed,
        download=args.download,
        augment=not args.no_augment,
        pin_memory=device.type == "cuda",
    )
    model = build_model(args.model_type, **model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            loaders.train,
            optimizer,
            device,
            dataset_size=loaders.train_size,
            ce_weight=args.ce_weight,
            nll_weight=args.nll_weight,
            kl_weight=args.kl_weight,
            var_eps=args.loss_var_eps,
            amp=args.amp,
        )
        val_metrics = evaluate(
            model,
            loaders.val,
            device,
            dataset_size=loaders.train_size,
            ce_weight=args.ce_weight,
            nll_weight=args.nll_weight,
            kl_weight=args.kl_weight,
            var_eps=args.loss_var_eps,
            desc="val",
        )
        if scheduler is not None:
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        row: Dict[str, Any] = {
            "epoch": epoch,
            "model_type": args.model_type,
            "lr": lr,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        append_csv_row(metrics_csv, row)
        print(
            f"epoch={epoch:03d} train_acc={train_metrics['accuracy']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f}"
        )

        save_checkpoint(
            ckpt_dir / "last.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            args.model_type,
            model_kwargs,
            metrics=val_metrics,
            args=vars(args),
        )
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            save_checkpoint(
                ckpt_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                args.model_type,
                model_kwargs,
                metrics=val_metrics,
                args=vars(args),
            )

    test_metrics = evaluate(
        model,
        loaders.test,
        device,
        dataset_size=loaders.train_size,
        ce_weight=args.ce_weight,
        nll_weight=args.nll_weight,
        kl_weight=args.kl_weight,
        var_eps=args.loss_var_eps,
        desc="test",
    )
    append_csv_row(metrics_csv, {"epoch": "test", "model_type": args.model_type, **{f"test_{k}": v for k, v in test_metrics.items()}})
    write_json(run_dir / "test_metrics.json", test_metrics)
    print(f"test_acc={test_metrics['accuracy']:.4f} test_loss={test_metrics['loss']:.4f}")


if __name__ == "__main__":
    main()
