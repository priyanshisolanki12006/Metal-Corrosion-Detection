import argparse
import os
import logging
import warnings
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path

# ── Silence albumentations background version-check (fires mid-run in a thread)
# Must patch the logger BEFORE albumentations is imported anywhere in the process.
logging.getLogger("albumentations.check_version").setLevel(logging.CRITICAL)
logging.getLogger("albumentations").setLevel(logging.CRITICAL)
logging.disable(logging.ERROR)
import albumentations  # noqa: F401  — force import now so the check fires & is swallowed
logging.disable(logging.NOTSET)

# Belt-and-suspenders: monkey-patch the version-check function itself so the
# background thread becomes a no-op even if it fires late during inference.
try:
    import albumentations.check_version as _acv
    _acv.fetch_version_info = lambda: None   # type: ignore
    _acv.check_for_updates  = lambda: None   # type: ignore
except Exception:
    pass

warnings.filterwarnings("ignore", category=UserWarning, message=".*pin_memory.*")

from models.segformer_eem_ffm import SegFormerEEMFFM
from datasets.corrosion_dataset import CorrosionDataset
from utils import (compute_mIoU, compute_per_class_IoU, compute_accuracy,
                   batch_to_numpy, load_checkpoint, print_metrics, CLASS_NAMES)


# ── Colour map (BGR for OpenCV) ───────────────────────────────────────────────
CLASS_BGR     = {0: (0, 0, 0), 1: (0, 200, 0), 2: (0, 200, 200), 3: (0, 0, 200)}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    c = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls, bgr in CLASS_BGR.items():
        c[mask == cls] = bgr
    return c


def unnormalize(t: torch.Tensor) -> np.ndarray:
    img = t.cpu().numpy().transpose(1, 2, 0)
    img = (img * IMAGENET_STD + IMAGENET_MEAN) * 255
    return cv2.cvtColor(img.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def make_comparison(img_t, gt_mask, pred_mask):
    H = 400
    def rh(im):
        s = H / im.shape[0]
        return cv2.resize(im, (int(im.shape[1] * s), H),
                          interpolation=cv2.INTER_NEAREST)
    orig = rh(unnormalize(img_t))
    gt_c = rh(mask_to_color(gt_mask))
    pr_c = rh(mask_to_color(pred_mask))
    ov   = cv2.addWeighted(orig, 0.5, pr_c, 0.5, 0)
    div  = np.full((H, 3, 3), 200, dtype=np.uint8)
    panel = np.hstack([orig, div, gt_c, div, pr_c, div, ov])
    for i, lbl in enumerate(["Original", "Ground Truth", "Prediction", "Overlay"]):
        cv2.putText(panel, lbl, (i * (orig.shape[1] + 3) + 4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return panel


# ── FLOPs / Params measurement ────────────────────────────────────────────────

def compute_flops_params(model: torch.nn.Module,
                          input_size: tuple = (1, 3, 512, 512),
                          device: torch.device = torch.device("cpu")
                          ) -> tuple[float, float]:
    """
    Returns (GFLOPs, Params_MB) for a single forward pass.
    Uses thop if available, falls back to a manual parameter count.
    """
    params_mb = sum(p.numel() for p in model.parameters()) * 4 / 1024**2

    try:
        from thop import profile
        dummy = torch.zeros(input_size, device=device)
        macs, _ = profile(model, inputs=(dummy,), verbose=False)
        gflops = macs * 2 / 1e9   # MACs → FLOPs (×2)
    except ImportError:
        # thop not installed: fall back to fvcore if available
        try:
            from fvcore.nn import FlopCountAnalysis
            dummy  = torch.zeros(input_size, device=device)
            flops  = FlopCountAnalysis(model, dummy)
            gflops = flops.total() / 1e9
        except ImportError:
            gflops = float("nan")
            print("  [INFO] Install 'thop' or 'fvcore' for FLOPs measurement: "
                  "pip install thop")

    return gflops, params_mb


def measure_fps(model: torch.nn.Module,
                device: torch.device,
                input_size: tuple = (1, 3, 512, 512),
                n_warmup: int = 10,
                n_runs:   int = 100) -> float:
    """
    Measure inference FPS with warm-up (single-image batch, as in the paper).
    """
    model.eval()
    dummy = torch.zeros(input_size, device=device)

    with torch.no_grad():
        # Warm-up
        for _ in range(n_warmup):
            _ = model(dummy)

        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    return n_runs / elapsed   # frames per second


# ── TTA helpers ───────────────────────────────────────────────────────────────

def _tta_augments():
    """
    8 deterministic augmentations for TTA:
    original, hflip, rot90, rot90+hflip, rot180, rot180+hflip, rot270, rot270+hflip.
    Returns list of (forward_fn, inverse_fn) pairs on (B,C,H,W) tensors.
    """
    hflip  = lambda x: torch.flip(x, [3])
    rot90  = lambda x: torch.rot90(x,  1, [2, 3])
    rot180 = lambda x: torch.rot90(x,  2, [2, 3])
    rot270 = lambda x: torch.rot90(x,  3, [2, 3])
    irot90  = lambda x: torch.rot90(x, -1, [2, 3])
    irot180 = lambda x: torch.rot90(x, -2, [2, 3])
    irot270 = lambda x: torch.rot90(x, -3, [2, 3])
    iden   = lambda x: x

    return [
        (iden,                           iden),
        (hflip,                          hflip),
        (rot90,                          irot90),
        (lambda x: hflip(rot90(x)),      lambda x: irot90(hflip(x))),
        (rot180,                         irot180),
        (lambda x: hflip(rot180(x)),     lambda x: irot180(hflip(x))),
        (rot270,                         irot270),
        (lambda x: hflip(rot270(x)),     lambda x: irot270(hflip(x))),
    ]


def predict_with_tta(model, images, autocast_ctx, num_classes):
    augments  = _tta_augments()
    acc_probs = None
    for fwd, inv in augments:
        aug_imgs   = fwd(images)
        with autocast_ctx:
            logits = model(aug_imgs)
        probs = F.softmax(inv(logits), dim=1)
        acc_probs = probs if acc_probs is None else acc_probs + probs
    return acc_probs / len(augments)


def predict_standard(model, images, autocast_ctx):
    with autocast_ctx:
        return model(images)


# ── Main evaluation ───────────────────────────────────────────────────────────

def evaluate(args):
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp    = (device_str == "cuda")

    # Load checkpoint
    raw_ckpt = torch.load(args.checkpoint, map_location="cpu")
    backbone = raw_ckpt.get("backbone", "b0")

    model = SegFormerEEMFFM(
        num_classes      = args.num_classes,
        decoder_channels = args.decoder_channels,
        pretrained       = False,
        backbone         = backbone,
    ).to(device)
    model.load_state_dict(raw_ckpt["model_state"])
    model.eval()

    trained_epoch = raw_ckpt.get("epoch", "?")
    best_val_mIoU = raw_ckpt.get("best_mIoU", 0.0)

    # ── Model-level metrics (Params + FLOPs + FPS) ────────────────────────────
    print("=" * 64)
    print("  Evaluation — SegFormer + EEM + FFM")
    print("=" * 64)
    print(f"  Checkpoint   : {args.checkpoint}")
    print(f"  Backbone     : MiT-{backbone.upper()}")
    print(f"  Trained epoch: {trained_epoch}")
    print(f"  Best val mIoU: {best_val_mIoU:.2f}%")
    print(f"  Eval split   : {args.split}")
    print(f"  TTA          : {'YES (8 augmentations)' if args.tta else 'NO'}")
    print(f"  Device       : {device}")
    print("=" * 64)

    print("\n  Computing model-level metrics ...")
    gflops, params_mb = compute_flops_params(
        model, input_size=(1, 3, 512, 512), device=device)
    fps = measure_fps(model, device,
                      input_size=(1, 3, 512, 512),
                      n_warmup=10, n_runs=100)

    print(f"  Params : {params_mb:.2f} MB")
    print(f"  FLOPs  : {gflops:.2f} GFLOPs")
    print(f"  FPS    : {fps:.2f}  (single-image, device={device})")

    # ── Dataset ───────────────────────────────────────────────────────────────
    img_dir  = getattr(args, f"{args.split}_img")
    mask_dir = getattr(args, f"{args.split}_mask")
    ds       = CorrosionDataset(img_dir, mask_dir, split="test")
    loader   = DataLoader(ds, batch_size=args.batch_size,
                          shuffle=False, num_workers=args.workers,
                          pin_memory=use_amp)
    print(f"\n  Patches      : {len(ds)}")
    print("=" * 64)

    # ── Output directories ────────────────────────────────────────────────────
    pred_dir = Path(args.out_dir) / args.split / "predictions"
    comp_dir = Path(args.out_dir) / args.split / "comparisons"
    if args.save_visuals:
        pred_dir.mkdir(parents=True, exist_ok=True)
        comp_dir.mkdir(parents=True, exist_ok=True)

    # ── Inference loop ────────────────────────────────────────────────────────
    all_preds, all_labels = [], []
    img_idx      = 0
    autocast_ctx = torch.amp.autocast(device_type=device_str, enabled=use_amp)

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(loader):
            images_gpu = images.to(device, non_blocking=True)

            if args.tta:
                probs   = predict_with_tta(model, images_gpu,
                                           autocast_ctx, args.num_classes)
                preds_b = probs.argmax(dim=1).cpu().numpy()
            else:
                logits  = predict_standard(model, images_gpu, autocast_ctx)
                preds_b = logits.argmax(dim=1).cpu().numpy()

            labels_b = masks.numpy()
            all_preds.append(preds_b.reshape(-1))
            all_labels.append(labels_b.reshape(-1))

            if args.save_visuals:
                for b in range(images.size(0)):
                    fname = f"{img_idx:05d}.png"
                    cv2.imwrite(str(pred_dir / fname),
                                mask_to_color(preds_b[b]))
                    comp = make_comparison(images[b], labels_b[b], preds_b[b])
                    cv2.imwrite(str(comp_dir / fname), comp,
                                [cv2.IMWRITE_PNG_COMPRESSION, 6])
                    img_idx += 1

            if (batch_idx + 1) % 5 == 0:
                print(f"  Processed {min((batch_idx+1)*args.batch_size, len(ds))}"
                      f"/{len(ds)}", end="\r")

    print()

    # ── Compute segmentation metrics ──────────────────────────────────────────
    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    mIoU    = compute_mIoU(all_preds, all_labels, args.num_classes)
    acc     = compute_accuracy(all_preds, all_labels)
    per_cls = compute_per_class_IoU(all_preds, all_labels, args.num_classes)

    # ── Print results in paper Table 6 format ─────────────────────────────────
    tta_label = " (with TTA)" if args.tta else ""
    print(f"\n{'='*64}")
    print(f"  {args.split.upper()} SET RESULTS{tta_label}")
    print(f"{'='*64}")
    print(f"  mIoU   : {mIoU:6.2f}%   (paper Table 6: 67.69%)")
    print(f"  Acc    : {acc:6.2f}%   (paper Table 6: 86.56%)")
    print(f"  FPS    : {fps:6.2f}   (paper Table 6: 62.56)")
    print(f"  Params : {params_mb:6.2f} MB  (paper Table 6:  3.60 MB)")
    print(f"  FLOPs  : {gflops:6.2f} GFLOPs  (paper Table 6:  3.06 GFLOPs)")
    print(f"{'─'*64}")
    print_metrics(mIoU, acc, per_cls)

    print("\n  Pixel distribution (GT vs Pred):")
    total_px = len(all_labels)
    for c, name in enumerate(CLASS_NAMES):
        gt_n  = int(np.sum(all_labels == c))
        pr_n  = int(np.sum(all_preds  == c))
        print(f"    {name:10s}  GT={100*gt_n/total_px:.1f}%  "
              f"Pred={100*pr_n/total_px:.1f}%")

    if args.save_visuals:
        print(f"\n  Visuals saved → {args.out_dir}/{args.split}/")

    return mIoU, acc, fps, params_mb, gflops


# ── CLI ───────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",       default="checkpoints/best.pth")
    p.add_argument("--split",            default="test",
                   choices=["test", "val"])
    # Data paths — Virginia Tech public corrosion dataset
    p.add_argument("--test_img",         default="data/final/test/images")
    p.add_argument("--test_mask",        default="data/final/test/masks")
    p.add_argument("--val_img",          default="data/final/val/images")
    p.add_argument("--val_mask",         default="data/final/val/masks")
    # Model
    p.add_argument("--num_classes",      type=int, default=4)
    p.add_argument("--decoder_channels", type=int, default=64)
    # Inference
    p.add_argument("--batch_size",       type=int, default=8)
    p.add_argument("--workers",          type=int, default=4)
    p.add_argument("--tta",              action="store_true", default=False,
                   help="Test-Time Augmentation: 8 flips/rotations averaged.")
    # Visuals
    p.add_argument("--save_visuals",     action="store_true", default=False)
    p.add_argument("--out_dir",          default="results")
    return p.parse_args()


if __name__ == "__main__":
    args = get_args()
    evaluate(args)