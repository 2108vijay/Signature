#!/usr/bin/env python3
"""
src/detection/train.py

Train YOLOv8 on the signature dataset.
Checkpoints saved to models/weights/.

Usage:
    python src/detection/train.py [--epochs 100] [--model yolov8n]
"""

import argparse
import shutil
from pathlib import Path
from loguru import logger

ROOT        = Path(__file__).resolve().parent.parent.parent
DATASET_CFG = ROOT / "configs" / "dataset.yaml"
WEIGHTS_DIR = ROOT / "models" / "weights"
TRAIN_CFG   = ROOT / "configs" / "train.yaml"


def write_train_config():
    cfg = f"""
# YOLOv8 Training Configuration
path: {ROOT / 'dataset' / 'augmented'}
train: images/train
val:   {ROOT / 'dataset' / 'processed' / 'images' / 'val'}
test:  {ROOT / 'dataset' / 'processed' / 'images' / 'test'}

nc: 3
names:
  0: signature
  1: initials
  2: stamp
"""
    TRAIN_CFG.write_text(cfg)
    logger.info(f"Training config written → {TRAIN_CFG}")


def train(args):
    from ultralytics import YOLO

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    write_train_config()

    model_name = f"{args.model}.pt"
    logger.info(f"Loading pre-trained model: {model_name}")
    model = YOLO(model_name)   # downloads if not cached

    logger.info(f"Starting training for {args.epochs} epochs …")
    results = model.train(
        data         = str(TRAIN_CFG),
        epochs       = args.epochs,
        imgsz        = args.imgsz,
        batch        = args.batch,
        device       = args.device,
        patience     = 20,          # early stopping
        save         = True,
        save_period  = 10,
        val          = True,
        plots        = True,
        project      = str(ROOT / "outputs"),
        name         = "signature_detection",
        exist_ok     = True,

        # Augmentation (YOLOv8 built-in)
        degrees      = 10,
        translate    = 0.1,
        scale        = 0.5,
        shear        = 2.0,
        perspective  = 0.001,
        flipud       = 0.0,
        fliplr       = 0.0,
        mosaic       = 0.8,
        mixup        = 0.1,
        copy_paste   = 0.1,
    )

    # Copy best weights to models/weights/
    run_dir  = ROOT / "outputs" / "signature_detection"
    best_src = run_dir / "weights" / "best.pt"
    best_dst = WEIGHTS_DIR / "best.pt"
    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        logger.success(f"Best weights → {best_dst}")

    # Validate on test set
    logger.info("Running final validation on test split …")
    model = YOLO(str(best_dst))
    metrics = model.val(data=str(TRAIN_CFG), split="test")
    logger.success(
        f"Test results: mAP50={metrics.box.map50:.3f}  "
        f"mAP50-95={metrics.box.map:.3f}  "
        f"Precision={metrics.box.mp:.3f}  "
        f"Recall={metrics.box.mr:.3f}"
    )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="yolov8n",
                        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"])
    parser.add_argument("--epochs",  type=int,   default=100)
    parser.add_argument("--imgsz",   type=int,   default=640)
    parser.add_argument("--batch",   type=int,   default=16)
    parser.add_argument("--device",  default="0",
                        help="CUDA device index, or 'cpu'")
    args = parser.parse_args()

    logger.info("=== Signature Detection — YOLOv8 Training ===")
    logger.info(f"Model : {args.model}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"ImgSz : {args.imgsz}")
    logger.info(f"Batch : {args.batch}")
    logger.info(f"Device: {args.device}")

    train(args)


if __name__ == "__main__":
    main()
