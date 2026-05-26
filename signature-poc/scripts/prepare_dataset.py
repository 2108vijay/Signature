#!/usr/bin/env python3
"""
Merge Kaggle + manual samples, convert labels to YOLO format,
split into train / val / test, and save locally.

Usage:
    python scripts/prepare_dataset.py [--val 0.15] [--test 0.10]
"""

import os
import shutil
import random
import argparse
from pathlib import Path
from loguru import logger
import cv2
import numpy as np

ROOT       = Path(__file__).resolve().parent.parent
RAW_DIR    = ROOT / "dataset" / "raw"
PROC_DIR   = ROOT / "dataset" / "processed"

SPLITS = ["train", "val", "test"]

# ── Utilities ─────────────────────────────────────────────────────────────────

def gather_samples(raw_dir: Path) -> list[tuple[Path, Path | None]]:
    """
    Walk raw_dir recursively.
    Returns list of (image_path, label_path_or_None).
    Supports .jpg, .jpeg, .png, .bmp, .tiff.
    """
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    samples  = []
    for img in sorted(raw_dir.rglob("*")):
        if img.suffix.lower() not in img_exts:
            continue
        label = img.with_suffix(".txt")
        samples.append((img, label if label.exists() else None))
    return samples


def make_split_dirs():
    for split in SPLITS:
        (PROC_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (PROC_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def split_samples(samples, val_ratio, test_ratio):
    random.shuffle(samples)
    n      = len(samples)
    n_test = int(n * test_ratio)
    n_val  = int(n * val_ratio)
    return {
        "test":  samples[:n_test],
        "val":   samples[n_test: n_test + n_val],
        "train": samples[n_test + n_val:],
    }


def create_stub_label(img_path: Path) -> str:
    """
    For images without labels, create a full-image stub.
    Class 0 (signature), bbox = entire image.
    Flag for manual review.
    """
    return "0 0.5 0.5 1.0 1.0  # AUTO-STUB: needs manual review\n"


def copy_to_split(splits: dict):
    stats = {s: 0 for s in SPLITS}
    unlabelled = 0

    for split, items in splits.items():
        img_out_dir = PROC_DIR / "images" / split
        lbl_out_dir = PROC_DIR / "labels" / split

        for img_path, lbl_path in items:
            # Normalise image → JPEG
            dst_img = img_out_dir / (img_path.stem + ".jpg")
            img = cv2.imread(str(img_path))
            if img is None:
                logger.warning(f"  Cannot read image: {img_path.name} — skipping")
                continue
            cv2.imwrite(str(dst_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Copy / create label
            dst_lbl = lbl_out_dir / (img_path.stem + ".txt")
            if lbl_path:
                shutil.copy2(lbl_path, dst_lbl)
            else:
                dst_lbl.write_text(create_stub_label(img_path))
                unlabelled += 1

            stats[split] += 1

    return stats, unlabelled


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val",  type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.10)
    parser.add_argument("--seed", type=int,   default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    logger.info("Gathering all raw samples …")
    samples = gather_samples(RAW_DIR)
    logger.info(f"  Found {len(samples)} images total")

    if len(samples) == 0:
        logger.error("No images found. Run download_dataset.py first.")
        return

    make_split_dirs()
    splits = split_samples(samples, args.val, args.test)

    for split, items in splits.items():
        logger.info(f"  {split:5s}: {len(items)} samples")

    logger.info("Copying to processed/ …")
    stats, unlabelled = copy_to_split(splits)

    logger.success("\nDataset ready!")
    for split, count in stats.items():
        logger.info(f"  {split:5s}: {count} images + labels")
    if unlabelled:
        logger.warning(f"  {unlabelled} images had NO labels → stub '0 0.5 0.5 1.0 1.0' created")
        logger.warning("  Review these in dataset/processed/labels/ before training!")

    logger.info(f"\nNext step:  python scripts/augment_dataset.py")


if __name__ == "__main__":
    main()
