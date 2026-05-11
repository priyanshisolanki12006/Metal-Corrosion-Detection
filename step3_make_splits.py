"""
step3_make_splits.py — Patch-level val split

Patch filename format from step2: {stem}_{y:04d}_{x:04d}.png

SPLIT STRATEGY
───────────────
  Train patches : data/patches/Train/  (396 source images)
  Test  patches : data/patches/Test/   (44  source images — completely separate)

  From Train patches:
    → 90% randomly assigned to train
    → 10% randomly assigned to val

  Test patches go directly to test — they come from a physically separate
  set of 44 images that never appear in the Train folder.

NOTE: No leakage check needed. Train and Test come from different source
folders. Even if filenames collide (both have "0_0000_0256.png"), they are
completely different images.
"""

import random
import shutil
from pathlib import Path

RANDOM_SEED        = 42
VAL_PATCH_FRACTION = 0.10


def fast_copy(filenames, src_img, src_mask, src_color,
              dst_img, dst_mask, dst_color, label):
    for d in [dst_img, dst_mask, dst_color]:
        d.mkdir(parents=True, exist_ok=True)
    total = len(filenames)
    for i, fname in enumerate(filenames, 1):
        for src, dst in [(src_img, dst_img), (src_mask, dst_mask)]:
            s = src / fname
            if s.exists():
                shutil.copy2(str(s), str(dst / fname))
        if src_color.exists():
            s = src_color / fname
            if s.exists():
                shutil.copy2(str(s), str(dst_color / fname))
        if i % 500 == 0 or i == total:
            print(f"    {label}: {i}/{total}", end="\r")
    if total > 0:
        print()


if __name__ == "__main__":
    PATCHES_DIR = Path("data/patches")
    FINAL_DIR   = Path("data/final")

    random.seed(RANDOM_SEED)

    tr_img   = PATCHES_DIR / "Train" / "images"
    tr_mask  = PATCHES_DIR / "Train" / "masks"
    tr_color = PATCHES_DIR / "Train" / "masks_colored"
    te_img   = PATCHES_DIR / "Test"  / "images"
    te_mask  = PATCHES_DIR / "Test"  / "masks"
    te_color = PATCHES_DIR / "Test"  / "masks_colored"

    # ── Patch-level train/val split ────────────────────────────────────────────
    all_patches = sorted(p.name for p in tr_img.glob("*.png"))
    random.shuffle(all_patches)

    n_val   = max(1, int(len(all_patches) * VAL_PATCH_FRACTION))
    n_train = len(all_patches) - n_val

    val_files   = all_patches[:n_val]
    train_files = all_patches[n_val:]

    print(f"Patch-level split ({VAL_PATCH_FRACTION*100:.0f}% val):")
    print(f"  Total train patches : {len(all_patches)}")
    print(f"  → train             : {n_train}")
    print(f"  → val               : {n_val}")

    # ── Copy splits ────────────────────────────────────────────────────────────
    print("\n[train]")
    fast_copy(train_files, tr_img, tr_mask, tr_color,
              FINAL_DIR/"train"/"images", FINAL_DIR/"train"/"masks",
              FINAL_DIR/"train"/"masks_colored", "train")

    print("[val]")
    fast_copy(val_files, tr_img, tr_mask, tr_color,
              FINAL_DIR/"val"/"images", FINAL_DIR/"val"/"masks",
              FINAL_DIR/"val"/"masks_colored", "val")

    test_files = sorted(p.name for p in te_img.glob("*.png"))
    print(f"[test]  ({len(test_files)} patches from 44 held-out images)")
    fast_copy(test_files, te_img, te_mask, te_color,
              FINAL_DIR/"test"/"images", FINAL_DIR/"test"/"masks",
              FINAL_DIR/"test"/"masks_colored", "test")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*45}")
    print("Final split summary:")
    targets = {"train": 5121, "val": 570, "test": 338}
    for split in ["train", "val", "test"]:
        n = len(list((FINAL_DIR / split / "images").glob("*.png")))
        t = targets[split]
        print(f"  {split:6s}: {n:5d} patches  (paper ~{t})")

    print(f"\n  Train and test come from separate source folders.")
    print(f"  No cross-contamination possible.")
    print(f"\n{'='*45}")
    print("Step 3 complete → data/final/")
    print("\nNext:")
    print("  python train.py --backbone b0 --alpha_mode sqrt "
          "--batch_size 16 --freeze_epochs 30")