import argparse
import os
import sys
import logging
import warnings
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from tqdm import tqdm

# ── Silence albumentations network check (fires even after setLevel) ──────────
logging.getLogger("albumentations.check_version").setLevel(logging.CRITICAL)
logging.getLogger("albumentations").setLevel(logging.CRITICAL)
logging.disable(logging.ERROR)           # blanket-suppress ERROR during import
import albumentations                    # noqa: F401  — trigger the check now
logging.disable(logging.NOTSET)         # re-enable after import
warnings.filterwarnings("ignore", category=UserWarning, message=".*blur_limit.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*pin_memory.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*xlim.*")

from models.segformer_eem_ffm import SegFormerEEMFFM
from datasets.corrosion_dataset import CorrosionDataset
from losses.focal_loss import FocalLoss
from utils import (AverageMeter, Timer,
                   compute_mIoU, compute_per_class_IoU, compute_accuracy,
                   batch_to_numpy, save_checkpoint, load_checkpoint,
                   print_metrics, vram_usage, CLASS_NAMES)


# ── Argument parser ───────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser(
        description="Train SegFormer+EEM+FFM for metal corrosion segmentation")
    # ── Data
    p.add_argument("--train_img",  default="data/final/train/images",
                   help="Path to training images directory")
    p.add_argument("--train_mask", default="data/final/train/masks",
                   help="Path to training masks directory")
    p.add_argument("--val_img",    default="data/final/val/images",
                   help="Path to validation images directory")
    p.add_argument("--val_mask",   default="data/final/val/masks",
                   help="Path to validation masks directory")
    # ── Model
    p.add_argument("--backbone",         default="b0",
                   choices=["b0", "b1", "b2"],
                   help="MiT backbone variant (paper uses b0)")
    p.add_argument("--num_classes",      type=int,  default=4,
                   help="Number of segmentation classes (4: BG/Fair/Poor/Severe)")
    p.add_argument("--decoder_channels", type=int,  default=64,
                   help="Unified decoder channel width D (paper uses 64)")
    p.add_argument("--pretrained",       action="store_true", default=True,
                   help="Load ImageNet-pretrained MiT encoder weights")
    # ── Training  (paper Table 2 best settings)
    p.add_argument("--epochs",        type=int,   default=300,
                   help="Total training epochs (paper: 300)")
    p.add_argument("--batch_size",    type=int,   default=16,
                   help="Batch size (paper: 16)")
    p.add_argument("--lr",            type=float, default=1e-4,
                   help="Initial learning rate (paper: 0.0001)")
    p.add_argument("--focal_gamma",   type=float, default=2.0,
                   help="Focal loss γ (paper: 2)")
    p.add_argument("--weight_decay",  type=float, default=0.0,
                   help="Optimizer weight decay (paper uses plain Adam=0)")
    p.add_argument("--workers",       type=int,   default=4)
    p.add_argument("--seed",          type=int,   default=42)
    # ── Checkpoints / outputs
    p.add_argument("--ckpt_dir",  default="checkpoints",
                   help="Directory for saving checkpoints")
    p.add_argument("--out_dir",   default="results",
                   help="Directory for saving loss curves and results")
    p.add_argument("--resume",    default=None,
                   help="Path to checkpoint to resume from")
    return p.parse_args()


# ── One epoch helpers ─────────────────────────────────────────────────────────

def _train_one_epoch(model, loader, criterion, optimizer, scaler,
                     autocast_ctx, device, epoch, total_epochs):
    model.train()
    loss_meter = AverageMeter("train_loss")
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader,
                desc=f"  Train [{epoch:03d}/{total_epochs}]",
                ncols=90, bar_format="{l_bar}{bar:28}{r_bar}",
                leave=False, file=sys.stdout)

    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device,  non_blocking=True)

        with autocast_ctx:
            logits = model(images)
            loss   = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        loss_meter.update(loss.item(), images.size(0))
        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", refresh=False)

    pbar.close()
    return loss_meter.avg


def _val_one_epoch(model, loader, criterion, autocast_ctx,
                   device, num_classes, epoch, total_epochs):
    model.eval()
    loss_meter            = AverageMeter("val_loss")
    all_preds, all_labels = [], []

    pbar = tqdm(loader,
                desc=f"  Val   [{epoch:03d}/{total_epochs}]",
                ncols=90, bar_format="{l_bar}{bar:28}{r_bar}",
                leave=False, file=sys.stdout)

    with torch.no_grad():
        for images, masks in pbar:
            images = images.to(device, non_blocking=True)
            masks  = masks.to(device,  non_blocking=True)

            with autocast_ctx:
                logits = model(images)
                loss   = criterion(logits, masks)

            loss_meter.update(loss.item(), images.size(0))
            p, l = batch_to_numpy(logits, masks)
            all_preds.append(p)
            all_labels.append(l)
            pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", refresh=False)

    pbar.close()

    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return (loss_meter.avg,
            compute_mIoU(all_preds, all_labels, num_classes),
            compute_accuracy(all_preds, all_labels),
            compute_per_class_IoU(all_preds, all_labels, num_classes))


# ── Loss curve plotter ────────────────────────────────────────────────────────

def save_loss_curves(train_losses, val_losses, out_path: str):
    """
    Save training and validation loss curves — replicates Fig. 5 of the paper.
    Called every epoch so the plot is always up to date.
    """
    epochs = list(range(1, len(train_losses) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    n = len(train_losses)

    # Training loss
    axes[0].plot(epochs, train_losses, color="#1f77b4", linewidth=1.2)
    axes[0].set_title("(a) Training loss curves", fontsize=12)
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Loss")
    if n > 1:
        axes[0].set_xlim(1, n)
    axes[0].grid(True, alpha=0.3)

    # Validation loss
    axes[1].plot(epochs, val_losses, color="#ff7f0e", linewidth=1.2)
    axes[1].set_title("(b) Validation loss curves", fontsize=12)
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Loss")
    if n > 1:
        axes[1].set_xlim(1, n)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("SegFormer + EEM + FFM  —  Loss Curves", fontsize=13,
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = get_args()

    # ── Device ────────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device, device_str = torch.device("cuda"), "cuda"
    else:
        device, device_str = torch.device("cpu"), "cpu"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device_str == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.out_dir,  exist_ok=True)

    use_amp      = (device_str == "cuda")
    scaler       = torch.amp.GradScaler("cuda", enabled=use_amp)
    autocast_ctx = torch.amp.autocast(device_type=device_str, enabled=use_amp)

    W = 66
    print("═" * W)
    print("  SegFormer + EEM + FFM  —  Metal Corrosion Segmentation")
    print("═" * W)
    print(f"  Backbone    : MiT-{args.backbone.upper()}")
    print(f"  Device      : {device}")
    print(f"  AMP         : {use_amp}")
    print(f"  Epochs      : {args.epochs}   Batch: {args.batch_size}")
    print(f"  LR          : {args.lr}  (cosine annealing)")
    print(f"  Focal γ     : {args.focal_gamma}")
    print(f"  Decoder D   : {args.decoder_channels}")
    print("═" * W)

    # ── Datasets ──────────────────────────────────────────────────────────────
    print("\n[1/4] Loading datasets ...")
    train_ds = CorrosionDataset(args.train_img, args.train_mask, split="train")
    val_ds   = CorrosionDataset(args.val_img,   args.val_mask,   split="val")
    print(f"  Train : {len(train_ds):>5} patches")
    print(f"  Val   : {len(val_ds):>5} patches")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=use_amp,
        drop_last=True,
        persistent_workers=(args.workers > 0))
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=use_amp,
        persistent_workers=(args.workers > 0))

    # ── Model ─────────────────────────────────────────────────────────────────
    print(f"\n[2/4] Building model ...")
    model = SegFormerEEMFFM(
        num_classes      = args.num_classes,
        decoder_channels = args.decoder_channels,
        pretrained       = args.pretrained,
        backbone         = args.backbone,
    ).to(device)

    p = model.count_parameters()
    print(f"  {model}")
    print(f"  Total params: {p['total_M']:.2f} M  "
          f"(trainable: {p['trainable_M']:.2f} M)")

    # ── Loss ──────────────────────────────────────────────────────────────────
    print(f"\n[3/4] Setting up loss ...")
    # Paper: Focal Loss, γ=2, no alpha weighting mentioned
    criterion = FocalLoss(gamma=args.focal_gamma)
    print(f"  FocalLoss(γ={args.focal_gamma})")

    # ── Optimizer + scheduler (paper: Adam, lr=0.0001, cosine annealing) ─────
    # Paper mentions "momentum=0.9" — Adam's beta1 corresponds to momentum
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),          # momentum=0.9 as stated in paper
        weight_decay=args.weight_decay,
    )
    # Cosine annealing over full 300 epochs (eta_min near zero)
    scheduler = CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Resume ────────────────────────────────────────────────────────────────
    start_epoch = 1
    best_mIoU   = 0.0
    train_losses: list = []
    val_losses:   list = []

    if args.resume and Path(args.resume).exists():
        print(f"\n  Resuming from {args.resume} ...")
        ckpt        = load_checkpoint(args.resume, model, optimizer,
                                      device=str(device))
        start_epoch = ckpt.get("epoch", 0) + 1
        best_mIoU   = ckpt.get("best_mIoU", 0.0)
        train_losses = ckpt.get("train_losses", [])
        val_losses   = ckpt.get("val_losses",   [])
        # Fast-forward scheduler
        for _ in range(start_epoch - 1):
            scheduler.step()
        print(f"  Resumed from epoch {start_epoch-1}  "
              f"best mIoU={best_mIoU:.2f}%")

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"\n[4/4] Training for {args.epochs} epochs ...")
    print("─" * W)

    timer     = Timer()
    epoch_bar = tqdm(
        range(start_epoch, args.epochs + 1),
        desc="  Overall", ncols=90,
        bar_format="{l_bar}{bar:28}{r_bar}", unit="ep",
        file=sys.stdout, initial=start_epoch - 1, total=args.epochs)

    curves_path = os.path.join(args.out_dir, "loss_curves.png")

    for epoch in epoch_bar:

        # Train
        train_loss = _train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            autocast_ctx, device, epoch, args.epochs)

        # Validate
        val_loss, mIoU, acc, per_cls = _val_one_epoch(
            model, val_loader, criterion, autocast_ctx,
            device, args.num_classes, epoch, args.epochs)

        # LR step (cosine annealing)
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        # Record losses for curves
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Update progress bar
        done  = epoch - start_epoch + 1
        total = args.epochs - start_epoch + 1
        epoch_bar.set_postfix(
            tr=f"{train_loss:.4f}", val=f"{val_loss:.4f}",
            mIoU=f"{mIoU:.2f}%", lr=f"{lr_now:.2e}",
            VRAM=vram_usage())

        tqdm.write(
            f"  [{epoch:03d}/{args.epochs}] "
            f"train {train_loss:.4f} | val {val_loss:.4f} | "
            f"mIoU {mIoU:.2f}% | acc {acc:.2f}% | "
            f"lr {lr_now:.2e} | {vram_usage()} | "
            f"ETA {timer.eta(done, total)}")

        # Per-class breakdown every 10 epochs
        if epoch % 10 == 0 or epoch == 1:
            row = "  " + " | ".join(
                f"{n[:4]}={v:.1f}%"
                for n, v in zip(CLASS_NAMES, per_cls))
            tqdm.write(row)

        # ── Save loss curves (updated every epoch) ────────────────────────────
        save_loss_curves(train_losses, val_losses, curves_path)

        # ── Checkpoints ────────────────────────────────────────────────────────
        state = {
            "epoch":        epoch,
            "backbone":     args.backbone,
            "model_state":  model.state_dict(),
            "optimizer":    optimizer.state_dict(),
            "best_mIoU":    best_mIoU,
            "mIoU":         mIoU,
            "acc":          acc,
            "per_cls":      per_cls,
            "train_losses": train_losses,
            "val_losses":   val_losses,
        }
        save_checkpoint(state, os.path.join(args.ckpt_dir, "last.pth"))

        if mIoU > best_mIoU:
            best_mIoU         = mIoU
            state["best_mIoU"] = best_mIoU
            save_checkpoint(state, os.path.join(args.ckpt_dir, "best.pth"))
            tqdm.write(f"  ✔ New best mIoU: {best_mIoU:.2f}% → checkpoints/best.pth")

        if epoch % 50 == 0:
            save_checkpoint(
                state,
                os.path.join(args.ckpt_dir, f"epoch_{epoch:03d}.pth"))

    epoch_bar.close()

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "═" * W)
    print("  Training complete!")
    print(f"  Backbone     : SegFormer MiT-{args.backbone.upper()}")
    print(f"  Best val mIoU: {best_mIoU:.2f}%  (paper target: 67.69%)")
    print(f"  Duration     : {timer.elapsed()}")
    print(f"  Checkpoint   : {args.ckpt_dir}/best.pth")
    print(f"  Loss curves  : {curves_path}")
    print("═" * W)
    print("\n  Run evaluation:")
    print("    python evaluate.py --checkpoint checkpoints/best.pth")
    print("    python evaluate.py --checkpoint checkpoints/best.pth --tta --batch_size 4")


if __name__ == "__main__":
    main()