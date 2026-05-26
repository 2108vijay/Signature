#!/usr/bin/env python3
"""
Download signature datasets from Kaggle.
Saves everything locally first for manual review.

Usage:
    python scripts/download_dataset.py [--dataset all|sig|nist|div]
"""

import os
import sys
import zipfile
import shutil
import argparse
from pathlib import Path
from loguru import logger

# ── Config ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
RAW_DIR     = ROOT / "dataset" / "raw" / "kaggle"
MANUAL_DIR  = ROOT / "dataset" / "raw" / "manual"

DATASETS = {
    "sig": {
        "slug":        "robinreni/signature-verification-dataset",
        "description": "Signature Verification Dataset (~5 000 samples)",
        "out_dir":     RAW_DIR / "signature-verification",
    },
    "div": {
        "slug":        "divyanshrai03/handwritten-signatures",
        "description": "Handwritten Signatures (~2 000 samples)",
        "out_dir":     RAW_DIR / "handwritten-signatures",
    },
    "cedar": {
        "slug":        "ishaanv/NIST-Special-Database-4",
        "description": "NIST SD-4 Fingerprint/Sig database",
        "out_dir":     RAW_DIR / "nist-sd4",
    },
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def check_kaggle_auth():
    """Make sure Kaggle credentials exist."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        logger.error("kaggle.json not found at ~/.kaggle/kaggle.json")
        logger.info("Get your API key from https://www.kaggle.com/account → 'Create New Token'")
        logger.info("Then:  mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json")
        sys.exit(1)
    logger.info("Kaggle credentials found ✓")


def download_dataset(key: str):
    """Download and extract a single dataset."""
    import subprocess
    info    = DATASETS[key]
    out_dir = info["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading: {info['description']}")
    logger.info(f"  Slug : {info['slug']}")
    logger.info(f"  Into : {out_dir}")

    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", info["slug"],
         "--path", str(out_dir), "--unzip"],
        capture_output=False,
    )
    if result.returncode != 0:
        logger.error(f"Download failed for {key}")
    else:
        count = sum(1 for _ in out_dir.rglob("*") if _.is_file())
        logger.success(f"  ✓ {count} files saved to {out_dir}")


def create_manual_placeholder():
    """Create folder structure for the user's 100 samples."""
    for sub in ["images", "labels"]:
        (MANUAL_DIR / sub).mkdir(parents=True, exist_ok=True)

    readme = MANUAL_DIR / "README.txt"
    readme.write_text(
        "MANUAL DATASET — Your 100 verified samples\n"
        "===========================================\n\n"
        "images/  ← put your .jpg / .png files here\n"
        "labels/  ← YOLO-format .txt label files here\n\n"
        "Label format (one object per line):\n"
        "  <class_id> <x_center> <y_center> <width> <height>\n"
        "  (all values normalised 0-1)\n\n"
        "Classes:\n"
        "  0 = signature\n"
        "  1 = initials\n"
        "  2 = stamp\n\n"
        "Tool to label images: https://github.com/HumanSignal/label-studio\n"
        "                  or: https://www.makesense.ai  (free, browser-based)\n"
    )
    logger.info(f"Manual sample folder ready → {MANUAL_DIR}")


def print_summary():
    logger.info("\n── Dataset Download Summary ──────────────────────────────")
    total = 0
    for key, info in DATASETS.items():
        out_dir = info["out_dir"]
        count   = sum(1 for _ in out_dir.rglob("*") if _.is_file()) if out_dir.exists() else 0
        total  += count
        logger.info(f"  {key:8s}  {count:5d} files  →  {out_dir.relative_to(ROOT)}")
    manual_count = sum(1 for _ in MANUAL_DIR.rglob("*") if _.is_file()) if MANUAL_DIR.exists() else 0
    logger.info(f"  {'manual':8s}  {manual_count:5d} files  →  dataset/raw/manual/")
    logger.info(f"\n  TOTAL: {total + manual_count} files")
    logger.info("\nNext step:  python scripts/prepare_dataset.py")

# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download Kaggle signature datasets")
    parser.add_argument(
        "--dataset", default="all",
        choices=["all"] + list(DATASETS.keys()),
        help="Which dataset to download (default: all)"
    )
    args = parser.parse_args()

    check_kaggle_auth()
    create_manual_placeholder()

    keys = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    for key in keys:
        download_dataset(key)

    print_summary()


if __name__ == "__main__":
    main()
