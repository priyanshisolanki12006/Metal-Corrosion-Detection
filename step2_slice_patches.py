import cv2
import numpy as np
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
PATCH_SIZE        = 512
STRIDE            = PATCH_SIZE // 2    # 0.5 overlap = 256px

MIN_CORROSION_PCT = 0.10               # at least 10% corrosion pixels
MAX_CORROSION_PCT = 0.90               # at most 90% corrosion pixels

# ── Color map ─────────────────────────────────────────────────────────────────
CLASS_BGR = {
    0: (0,   0,   0),      # Background → Black
    1: (0,   200, 0),      # Fair       → Green
    2: (0,   200, 200),    # Poor       → Yellow
    3: (0,   0,   200),    # Severe     → Red
}


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    color = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for c, bgr in CLASS_BGR.items():
        color[mask == c] = bgr
    return color


def pad_to_minimum(img: np.ndarray, is_mask: bool) -> np.ndarray:
    """Pad image so both dimensions are at least PATCH_SIZE."""
    H, W = img.shape[:2]
    ph   = max(0, PATCH_SIZE - H)
    pw   = max(0, PATCH_SIZE - W)
    if ph > 0 or pw > 0:
        mode = cv2.BORDER_CONSTANT if is_mask else cv2.BORDER_REFLECT
        img  = cv2.copyMakeBorder(img, 0, ph, 0, pw, mode, value=0)
    return img


def is_valid_patch(mask_patch: np.ndarray) -> bool:
    """
    Returns True if patch meets min/max corrosion criteria.
    corrosion = any pixel with class > 0 (Fair, Poor, or Severe)
    """
    total    = mask_patch.size
    corr_px  = int(np.sum(mask_patch > 0))
    corr_pct = corr_px / total
    return MIN_CORROSION_PCT <= corr_pct <= MAX_CORROSION_PCT


def slice_split(conv_split_dir: Path, out_split_dir: Path) -> int:
    """
    Slide window over all images in a split, save valid patches.
    Returns total number of patches written.
    """
    img_dir  = conv_split_dir / "images"
    mask_dir = conv_split_dir / "masks"

    out_img   = out_split_dir / "images";        out_img.mkdir(parents=True, exist_ok=True)
    out_mask  = out_split_dir / "masks";         out_mask.mkdir(parents=True, exist_ok=True)
    out_color = out_split_dir / "masks_colored"; out_color.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(img_dir.glob("*.png"))
    total_kept   = 0
    total_skipped = 0

    for i, img_path in enumerate(img_paths, 1):
        mask_path = mask_dir / img_path.name
        if not mask_path.exists():
            continue

        img  = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue

        # Align mask to image size if needed
        if img.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST)

        img  = pad_to_minimum(img,  is_mask=False)
        mask = pad_to_minimum(mask, is_mask=True)
        mask = np.clip(mask, 0, 3).astype(np.uint8)

        H, W  = img.shape[:2]
        stem  = img_path.stem
        kept  = 0

        y = 0
        while y + PATCH_SIZE <= H:
            x = 0
            while x + PATCH_SIZE <= W:
                img_patch  = img [y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                mask_patch = mask[y:y+PATCH_SIZE, x:x+PATCH_SIZE]

                if is_valid_patch(mask_patch):
                    fname = f"{stem}_{y:04d}_{x:04d}.png"
                    cv2.imwrite(str(out_img   / fname), img_patch)
                    cv2.imwrite(str(out_mask  / fname), mask_patch)
                    cv2.imwrite(str(out_color / fname), mask_to_color(mask_patch))
                    kept += 1
                else:
                    total_skipped += 1

                x += STRIDE
            y += STRIDE

        total_kept += kept
        if i % 50 == 0 or i == len(img_paths):
            print(f"    {i}/{len(img_paths)} images  →  {total_kept} patches kept  "
                  f"({total_skipped} skipped)", end="\r")

    print()
    return total_kept


def print_distribution(out_split_dir: Path, label: str):
    counts = np.zeros(4, dtype=np.int64)
    mask_dir = out_split_dir / "masks"
    for p in sorted(mask_dir.glob("*.png")):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            for c in range(4):
                counts[c] += int(np.sum(m == c))
    total = counts.sum()
    names = ["Background", "Fair", "Poor", "Severe"]
    print(f"\n  {label} pixel distribution:")
    for c, name in enumerate(names):
        pct = 100.0 * counts[c] / total if total > 0 else 0.0
        bar = "█" * int(pct / 3)
        print(f"    {name:10s}: {pct:5.2f}%  {bar}")
    print(f"\n  Paper reference:")
    print(f"    Train: BG=64.5%  Fair=21.0%  Poor=10.9%  Severe=2.4%")
    print(f"    Test:  BG=67.2%  Fair=19.9%  Poor=12.8%  Severe=1.7%")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    CONV_DIR    = Path("data/converted")
    PATCHES_DIR = Path("data/patches")

    print("=" * 60)
    print("  Sliding Window Patch Extraction")
    print("=" * 60)
    print(f"  Patch size    : {PATCH_SIZE}×{PATCH_SIZE}")
    print(f"  Stride        : {STRIDE}px  (0.5 overlap)")
    print(f"  Min corrosion : {MIN_CORROSION_PCT*100:.0f}%  "
          f"(patch must have at least this much corrosion)")
    print(f"  Max corrosion : {MAX_CORROSION_PCT*100:.0f}%  "
          f"(patch must not be almost entirely corrosion)")
    print()

    for split in ["Train", "Test"]:
        conv_dir = CONV_DIR / split
        out_dir  = PATCHES_DIR / split

        if not (conv_dir / "images").exists():
            print(f"  Skipping {split} — {conv_dir}/images not found")
            continue

        n_src = len(list((conv_dir / "images").glob("*.png")))
        print(f"[{split}]  {n_src} source images")

        n = slice_split(conv_dir, out_dir)
        print(f"  Patches kept  : {n}")
        print_distribution(out_dir, split)
        print()

    print("=" * 60)
    print("Step 2 complete → data/patches/")
    print("\nNext: python scripts/step3_make_splits.py")