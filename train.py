from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from apmfusion.data import PairedFusionDataset
from apmfusion.losses import APMFusionObjective
from apmfusion.model import APMFusion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train APMFusion on FMB or MSRS.")
    parser.add_argument("--dataset", choices=("FMB", "MSRS"), default="FMB")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--train-list", default="train.txt")
    parser.add_argument("--visible-dir", default="Visible")
    parser.add_argument("--infrared-dir", default="Infrared")
    parser.add_argument("--label-dir", default="Label")
    parser.add_argument("--image-ext", default=".png")
    parser.add_argument("--label-ext", default=".png")
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--scales", type=float, nargs="+", default=(0.5, 0.75, 1.0, 1.25, 1.5, 1.75))
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--poly-power", type=float, default=0.9)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", default=None, help="Optional checkpoint created by this training script")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
    return device


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith("bias") or "norm" in name.lower() or ".bn" in name.lower():
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)


def learning_rate(step: int, total_steps: int, warmup_steps: int, base_lr: float, power: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * step / warmup_steps
    progress = min(float(step) / max(1, total_steps), 1.0)
    return base_lr * (1.0 - progress) ** power


def main() -> None:
    args = parse_args()
    args.num_classes = args.num_classes or (15 if args.dataset == "FMB" else 9)
    output_dir = Path(args.output_dir or f"./checkpoints/APMFusion_{args.dataset}").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output_dir / "train.log", encoding="utf-8")],
    )
    logger = logging.getLogger("apmfusion")

    set_seed(args.seed)
    device = resolve_device(args.device)
    logger.info("Dataset: %s | device: %s", args.dataset, device)

    base_dataset = PairedFusionDataset(
        root=args.dataset_root,
        split_file=args.train_list,
        visible_dir=args.visible_dir,
        infrared_dir=args.infrared_dir,
        label_dir=args.label_dir,
        image_ext=args.image_ext,
        label_ext=args.label_ext,
        crop_size=args.crop_size,
        scales=tuple(args.scales),
    )
    padded_length = ((len(base_dataset) + args.batch_size - 1) // args.batch_size) * args.batch_size
    dataset = PairedFusionDataset(
        root=args.dataset_root,
        split_file=args.train_list,
        visible_dir=args.visible_dir,
        infrared_dir=args.infrared_dir,
        label_dir=args.label_dir,
        image_ext=args.image_ext,
        label_ext=args.label_ext,
        crop_size=args.crop_size,
        scales=tuple(args.scales),
        padded_length=padded_length,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    operator_cfg = [
        {"attn_dim": 32, "num_heads": 1, "sr_ratio": 16},
        {"attn_dim": 64, "num_heads": 2, "sr_ratio": 8},
        {"attn_dim": 96, "num_heads": 3, "sr_ratio": 4},
    ]
    model = APMFusion(
        in_chans=3,
        num_classes=args.num_classes,
        embed_dims=(32, 64, 128),
        factor_dim=96,
        align_corners=False,
        operator_level_cfg=operator_cfg,
        semantic_in_level=2,
    ).to(device)
    objective = APMFusionObjective(num_classes=args.num_classes).to(device)
    optimizer = make_optimizer(model, args.learning_rate, args.weight_decay)

    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        logger.info("Resuming from %s at epoch %d", args.resume, start_epoch)

    steps_per_epoch = len(loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    model.train()
    step = (start_epoch - 1) * steps_per_epoch

    for epoch in range(start_epoch, args.epochs + 1):
        total_loss = 0.0
        for batch_index, batch in enumerate(loader):
            lr = learning_rate(step, total_steps, warmup_steps, args.learning_rate, args.poly_power)
            for group in optimizer.param_groups:
                group["lr"] = lr

            visible = batch["visible"].to(device, non_blocking=True)
            infrared = batch["infrared"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            outputs = model(visible, infrared, return_dict=True)
            loss, terms = objective(visible, infrared, labels, valid, outputs)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            step += 1

            if (batch_index + 1) % 20 == 0 or batch_index + 1 == steps_per_epoch:
                logger.info(
                    "epoch %d/%d batch %d/%d lr %.3e loss %.4f fuse %.4f seg %.4f rec %.4f",
                    epoch, args.epochs, batch_index + 1, steps_per_epoch, lr,
                    float(loss.detach()), float(terms["fusion"].detach()),
                    float(terms["semantic"].detach()), float(terms["reconstruction"].detach()),
                )

        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "dataset": args.dataset,
            "num_classes": args.num_classes,
            "model_config": {"embed_dims": [32, 64, 128], "factor_dim": 96, "marm": operator_cfg},
        }
        torch.save(payload, output_dir / "last.pth")
        if epoch == args.epochs:
            torch.save(payload, output_dir / f"apmfusion_{args.dataset.lower()}_final.pth")
        logger.info("epoch %d complete; mean loss %.5f", epoch, total_loss / max(1, steps_per_epoch))

    config = vars(args)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    logger.info("Training complete. Final weights: %s", output_dir / f"apmfusion_{args.dataset.lower()}_final.pth")


if __name__ == "__main__":
    main()
