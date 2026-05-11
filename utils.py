import os
import time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path


# ── Class metadata ────────────────────────────────────────────────────────────
# Paper dataset: 4 classes (Table 1)
CLASS_NAMES  = ["Background", "Fair",   "Poor",   "Severe"]
CLASS_COLORS = ["Black",      "Green",  "Yellow", "Red"]


# ── Running average ───────────────────────────────────────────────────────────

class AverageMeter:
    """Tracks a running mean of any scalar (loss, mIoU, …)."""

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count

    def __repr__(self):
        return f"{self.name}: {self.avg:.4f}"


# ── Segmentation metrics (paper Sec. Evaluation metrics) ─────────────────────

def compute_mIoU(preds:       np.ndarray,
                 labels:      np.ndarray,
                 num_classes: int = 4) -> float:
    """
    Mean IoU (%) over all classes.
    IoU_c = TP / (TP + FP + FN).
    If a class is absent from both prediction AND ground truth,
    it contributes 1.0 (correctly not predicted) rather than 0.0.
    """
    ious = []
    for c in range(num_classes):
        tp    = int(np.sum((preds == c) & (labels == c)))
        fp    = int(np.sum((preds == c) & (labels != c)))
        fn    = int(np.sum((preds != c) & (labels == c)))
        denom = tp + fp + fn
        ious.append(tp / denom if denom > 0 else 1.0)
    return float(np.mean(ious)) * 100.0


def compute_per_class_IoU(preds:       np.ndarray,
                          labels:      np.ndarray,
                          num_classes: int = 4) -> list:
    """Per-class IoU (%) list. Returns 0.0 for absent classes."""
    results = []
    for c in range(num_classes):
        tp    = int(np.sum((preds == c) & (labels == c)))
        fp    = int(np.sum((preds == c) & (labels != c)))
        fn    = int(np.sum((preds != c) & (labels == c)))
        denom = tp + fp + fn
        results.append(float(tp / denom) * 100.0 if denom > 0 else 0.0)
    return results


def compute_accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    """Overall pixel accuracy in [0, 100]."""
    return float(np.mean(preds == labels)) * 100.0


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str,
                    model:     nn.Module,
                    optimizer: torch.optim.Optimizer = None,
                    device:    str = "cpu") -> dict:
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


# ── Timer ─────────────────────────────────────────────────────────────────────

class Timer:
    def __init__(self):
        self._start = time.time()

    def elapsed(self) -> str:
        s = int(time.time() - self._start)
        return f"{s//3600:02d}h{(s%3600)//60:02d}m{s%60:02d}s"

    def eta(self, done: int, total: int) -> str:
        if done == 0:
            return "--"
        elapsed_s = time.time() - self._start
        eta_s     = int(elapsed_s / done * (total - done))
        return f"{eta_s//3600:02d}h{(eta_s%3600)//60:02d}m{eta_s%60:02d}s"


# ── VRAM ──────────────────────────────────────────────────────────────────────

def vram_usage() -> str:
    if not torch.cuda.is_available():
        return "N/A"
    a = torch.cuda.memory_allocated() / 1024**3
    r = torch.cuda.memory_reserved()  / 1024**3
    return f"{a:.2f}/{r:.2f}GB"


# ── Batch → numpy ─────────────────────────────────────────────────────────────

def batch_to_numpy(logits: torch.Tensor, masks: torch.Tensor):
    """Convert logits + masks to flat int32 numpy arrays for metric computation."""
    preds  = logits.argmax(dim=1).detach().cpu().numpy().reshape(-1)
    labels = masks.detach().cpu().numpy().reshape(-1)
    return preds.astype(np.int32), labels.astype(np.int32)


# ── Pretty metric printer (matches paper Table 6 style) ──────────────────────

def print_metrics(mIoU:    float,
                  acc:     float,
                  per_cls: list,
                  prefix:  str = ""):
    """
    Print segmentation metrics in the style of paper Table 6.
    per_cls  : list of per-class IoU values (%)
    """
    sep = "─" * 52
    print(f"{prefix}{sep}")
    print(f"{prefix}  mIoU     : {mIoU:6.2f}%   (paper Table 6: ~67.69%)")
    print(f"{prefix}  Accuracy : {acc:6.2f}%   (paper Table 6: ~86.56%)")
    print(f"{prefix}  Per-class IoU:")
    for c, (name, col) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        bar = "█" * max(0, int(per_cls[c] / 5))
        print(f"{prefix}    {col:7s} {name:10s}: {per_cls[c]:5.2f}%  {bar}")
    print(f"{prefix}{sep}")