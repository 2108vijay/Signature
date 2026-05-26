#!/usr/bin/env python3
"""
Augment the training set to reach a target count.
Applies signature-specific transforms: noise, blur, rotation,
perspective warp, brightness jitter, JPEG compression, etc.

Usage:
    python scripts/augment_dataset.py --count 2000
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from loguru import logger

ROOT      = Path(__file__).resolve().parent.parent
TRAIN_IMG = ROOT / "dataset" / "processed" / "images" / "train"
TRAIN_LBL = ROOT / "dataset" / "processed" / "labels" / "train"
AUG_IMG   = ROOT / "dataset" / "augmented"  / "images" / "train"
AUG_LBL   = ROOT / "dataset" / "augmented"  / "labels" / "train"


# ── Transform library ─────────────────────────────────────────────────────────

def add_gaussian_noise(img, sigma_range=(5, 30)):
    sigma = random.uniform(*sigma_range)
    noise = np.random.randn(*img.shape) * sigma
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def random_blur(img):
    k = random.choice([3, 5, 7])
    blur_type = random.choice(["gaussian", "motion", "median"])
    if blur_type == "gaussian":
        return cv2.GaussianBlur(img, (k, k), 0)
    elif blur_type == "median":
        return cv2.medianBlur(img, k)
    else:  # motion blur
        kernel = np.zeros((k, k))
        kernel[int((k - 1) / 2), :] = np.ones(k) / k
        angle  = random.uniform(0, 180)
        M      = cv2.getRotationMatrix2D((k / 2, k / 2), angle, 1)
        kernel = cv2.warpAffine(kernel, M, (k, k))
        return cv2.filter2D(img, -1, kernel)


def random_rotate(img, max_angle=15):
    h, w  = img.shape[:2]
    angle = random.uniform(-max_angle, max_angle)
    M     = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))


def random_perspective(img, strength=0.05):
    h, w  = img.shape[:2]
    d     = int(min(h, w) * strength)
    pts1  = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    pts2  = np.float32([
        [random.randint(0, d), random.randint(0, d)],
        [w - random.randint(0, d), random.randint(0, d)],
        [random.randint(0, d), h - random.randint(0, d)],
        [w - random.randint(0, d), h - random.randint(0, d)],
    ])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    return cv2.warpPerspective(img, M, (w, h), borderValue=(255, 255, 255))


def random_brightness_contrast(img):
    alpha = random.uniform(0.7, 1.3)   # contrast
    beta  = random.uniform(-40, 40)    # brightness
    return np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)


def jpeg_compress(img, quality_range=(30, 85)):
    q   = random.randint(*quality_range)
    enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1]
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def random_ink_fade(img):
    """Simulate faded ink — lighten random local regions."""
    out  = img.copy().astype(np.float32)
    h, w = img.shape[:2]
    for _ in range(random.randint(1, 4)):
        x1, y1 = random.randint(0, w - 1), random.randint(0, h - 1)
        x2, y2 = min(w, x1 + random.randint(20, 80)), min(h, y1 + random.randint(20, 80))
        out[y1:y2, x1:x2] = np.clip(out[y1:y2, x1:x2] * random.uniform(1.1, 1.6), 0, 255)
    return out.astype(np.uint8)


def random_scan_artifact(img):
    """Add horizontal/vertical scan lines."""
    out = img.copy()
    h   = img.shape[0]
    for _ in range(random.randint(0, 3)):
        y = random.randint(0, h - 1)
        out[y, :] = np.clip(out[y, :].astype(np.float32) * random.uniform(0.5, 0.9), 0, 255)
    return out


TRANSFORMS = [
    add_gaussian_noise,
    random_blur,
    random_rotate,
    random_perspective,
    random_brightness_contrast,
    jpeg_compress,
    random_ink_fade,
    random_scan_artifact,
]


def augment_image(img: np.ndarray) -> np.ndarray:
    """Apply 2-4 random transforms."""
    chosen = random.sample(TRANSFORMS, k=random.randint(2, 4))
    for fn in chosen:
        img = fn(img)
    return img


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=2000,
                        help="Target total images in augmented train set")
    parser.add_argument("--seed",  type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    AUG_IMG.mkdir(parents=True, exist_ok=True)
    AUG_LBL.mkdir(parents=True, exist_ok=True)

    images = sorted(TRAIN_IMG.glob("*.jpg"))
    if not images:
        logger.error("No training images found. Run prepare_dataset.py first.")
        return

    # Copy originals first
    logger.info(f"Copying {len(images)} original training images …")
    for img_path in images:
        shutil.copy2(img_path, AUG_IMG / img_path.name)
        lbl = TRAIN_LBL / img_path.with_suffix(".txt").name
        if lbl.exists():
            shutil.copy2(lbl, AUG_LBL / lbl.name)

    need = max(0, args.count - len(images))
    logger.info(f"Generating {need} augmented samples (target = {args.count}) …")

    idx = 0
    with tqdm(total=need) as pbar:
        while idx < need:
            src = random.choice(images)
            img = cv2.imread(str(src))
            if img is None:
                continue

            aug    = augment_image(img)
            stem   = f"aug_{idx:05d}_{src.stem}"
            dst    = AUG_IMG / f"{stem}.jpg"
            cv2.imwrite(str(dst), aug, [cv2.IMWRITE_JPEG_QUALITY, 90])

            # Labels unchanged (bbox stays the same after most spatial txs are
            # approximate here; for production use albumentations with bbox_params)
            lbl_src = TRAIN_LBL / src.with_suffix(".txt").name
            if lbl_src.exists():
                shutil.copy2(lbl_src, AUG_LBL / f"{stem}.txt")

            idx  += 1
            pbar.update(1)

    total = len(list(AUG_IMG.glob("*.jpg")))
    logger.success(f"Augmented dataset ready: {total} images → {AUG_IMG}")
    logger.info("Next step:  python src/detection/train.py")


if __name__ == "__main__":
    main()
