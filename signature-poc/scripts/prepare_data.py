"""
prepare_data.py — Data preparation pipeline
Run this after downloading datasets and importing your manual samples.
Steps: validate → augment → split train/val/test
"""

import argparse
from pathlib import Path

from loguru import logger
from rich.console import Console

console = Console()

def main(args):
    from src.dataset.augmentor import SignatureAugmentor

    console.print("\n[bold cyan]Step 1: Augmenting manual dataset[/bold cyan]")
    augmentor = SignatureAugmentor(
        output_dir="data/augmented",
        target_per_image=args.augment_factor,
    )
    total = augmentor.augment_dataset(args.source_dir)
    console.print(f"[green]✓[/green] {total} augmented images")

    console.print("\n[bold cyan]Step 2: Splitting into train/val/test[/bold cyan]")
    train, val, test = augmentor.split_dataset(
        "data/augmented",
        output_base="data/processed",
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
    console.print(f"[green]✓[/green] Train: {train} | Val: {val} | Test: {test}")
    console.print(f"\n[bold]Dataset ready at: data/processed/[/bold]")
    console.print("Next step: [cyan]python scripts/train.py[/cyan]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare dataset for training")
    parser.add_argument("--source-dir", default="data/raw/manual_manual",
                        help="Source directory with images (default: data/raw/manual_manual)")
    parser.add_argument("--augment-factor", type=int, default=12,
                        help="Number of augmented images per original (default: 12)")
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    main(parser.parse_args())
