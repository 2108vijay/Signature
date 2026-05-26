"""
Kaggle Dataset Downloader for Signature Detection POC
Downloads, extracts, and organises datasets locally for manual review.
"""

import os
import json
import shutil
import subprocess
import sys
from pathlib import Path
from datetime import datetime

from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

# Curated list of recommended Kaggle datasets for signature detection
RECOMMENDED_DATASETS = [
    {
        "id": "robinreni/signature-verification-dataset",
        "name": "Signature Verification Dataset",
        "description": "1600 genuine + forged signatures, 55 users",
        "size_mb": 45,
        "classes": ["genuine", "forged"],
        "priority": 1,
    },
    {
        "id": "divyanshrai3101/handwritten-signatures",
        "name": "Handwritten Signatures",
        "description": "Multi-author signature images",
        "size_mb": 30,
        "classes": ["signature"],
        "priority": 2,
    },
    {
        "id": "patrickaudriaz/tobacco800",
        "name": "Tobacco800 Document Dataset",
        "description": "Real business forms/documents with embedded signatures",
        "size_mb": 200,
        "classes": ["signature", "stamp", "form"],
        "priority": 3,
    },
    {
        "id": "ishaanv/SigNet",
        "name": "SigNet Signature Dataset",
        "description": "4000 genuine + 4000 forged — strong benchmark",
        "size_mb": 120,
        "classes": ["genuine", "forged"],
        "priority": 1,
    },
]


class KaggleDownloader:
    def __init__(self, output_dir: str = "data/raw", preview_dir: str = "data/preview"):
        self.output_dir = Path(output_dir)
        self.preview_dir = Path(preview_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)

    def setup_credentials(self):
        """Verify or write Kaggle API credentials."""
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        if not kaggle_json.exists():
            env_user = os.getenv("KAGGLE_USERNAME")
            env_key = os.getenv("KAGGLE_KEY")
            if env_user and env_key:
                kaggle_json.parent.mkdir(exist_ok=True)
                with open(kaggle_json, "w") as f:
                    json.dump({"username": env_user, "key": env_key}, f)
                kaggle_json.chmod(0o600)
                logger.info("Kaggle credentials written from environment variables")
                return True
            else:
                console.print(Panel(
                    "[red]Kaggle credentials not found![/red]\n\n"
                    "Option 1: Set environment variables:\n"
                    "  export KAGGLE_USERNAME=your_username\n"
                    "  export KAGGLE_KEY=your_api_key\n\n"
                    "Option 2: Place kaggle.json in ~/.kaggle/kaggle.json\n"
                    "  (get your API key at https://www.kaggle.com/account)\n\n"
                    "Option 3: Run: python scripts/setup.py --configure-kaggle",
                    title="Kaggle Setup Required",
                ))
                return False
        return True

    def list_recommended(self):
        """Display recommended datasets in a formatted table."""
        table = Table(title="Recommended Kaggle Datasets for Signature Detection")
        table.add_column("Priority", style="cyan", width=8)
        table.add_column("Name", style="white", width=32)
        table.add_column("Description", style="dim", width=38)
        table.add_column("Size", style="green", width=8)
        table.add_column("Kaggle ID", style="yellow")
        for ds in sorted(RECOMMENDED_DATASETS, key=lambda x: x["priority"]):
            table.add_row(
                str(ds["priority"]), ds["name"], ds["description"],
                f"~{ds['size_mb']}MB", ds["id"],
            )
        console.print(table)

    def download(self, dataset_id: str, unzip: bool = True) -> Path:
        """Download a Kaggle dataset by its ID (owner/dataset-name)."""
        if not self.setup_credentials():
            raise EnvironmentError("Kaggle credentials not configured")

        dataset_name = dataset_id.split("/")[-1]
        dest = self.output_dir / dataset_name
        dest.mkdir(exist_ok=True)

        logger.info(f"Downloading dataset: {dataset_id}")
        console.print(f"\n[cyan]Downloading[/cyan] {dataset_id}...")

        cmd = [sys.executable, "-m", "kaggle", "datasets", "download",
               "-d", dataset_id, "-p", str(dest)]
        if unzip:
            cmd.append("--unzip")

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            logger.info(result.stdout)
        except subprocess.CalledProcessError as e:
            logger.error(f"Download failed: {e.stderr}")
            raise

        self._generate_preview_index(dest, dataset_id)
        console.print(f"[green]✓[/green] Downloaded to: {dest}")
        return dest

    def download_all_recommended(self, priority_max: int = 2):
        """Download all recommended datasets up to a given priority level."""
        targets = [d for d in RECOMMENDED_DATASETS if d["priority"] <= priority_max]
        console.print(f"\n[cyan]Downloading {len(targets)} recommended datasets...[/cyan]")
        for ds in targets:
            try:
                self.download(ds["id"])
            except Exception as e:
                logger.warning(f"Skipping {ds['id']}: {e}")

    def _generate_preview_index(self, dataset_dir: Path, dataset_id: str):
        """
        Generate a JSON index + copy 20 sample images to preview dir
        so you can manually review before training.
        """
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        images = [p for p in dataset_dir.rglob("*") if p.suffix.lower() in image_extensions]

        preview_subdir = self.preview_dir / dataset_id.replace("/", "_")
        preview_subdir.mkdir(parents=True, exist_ok=True)

        sample_images = images[:20]
        for img in sample_images:
            try:
                shutil.copy2(img, preview_subdir / img.name)
            except Exception:
                pass

        index = {
            "dataset_id": dataset_id,
            "downloaded_at": datetime.now().isoformat(),
            "total_images": len(images),
            "preview_count": len(sample_images),
            "preview_dir": str(preview_subdir),
            "image_paths": [str(p) for p in images],
            "status": "pending_review",
        }
        index_path = dataset_dir / "dataset_index.json"
        with open(index_path, "w") as f:
            json.dump(index, f, indent=2)

        console.print(
            f"[blue]Preview:[/blue] {len(sample_images)} samples → {preview_subdir}\n"
            f"[blue]Total images:[/blue] {len(images)}"
        )

    def import_manual_dataset(self, source_dir: str, label: str = "manual") -> Path:
        """
        Import your 100 manually checked images.
        Expects images in source_dir (with optional YOLO .txt labels alongside).
        """
        source = Path(source_dir)
        dest = self.output_dir / f"manual_{label}"
        dest.mkdir(exist_ok=True)

        image_extensions = {".jpg", ".jpeg", ".png"}
        copied = 0
        for img in source.rglob("*"):
            if img.suffix.lower() in image_extensions:
                shutil.copy2(img, dest / img.name)
                copied += 1
                label_file = img.with_suffix(".txt")
                if label_file.exists():
                    shutil.copy2(label_file, dest / label_file.name)

        self._generate_preview_index(dest, f"manual/{label}")
        console.print(f"[green]✓[/green] Imported {copied} manual images to {dest}")
        return dest

    def review_status(self):
        """Print download + review status of all local datasets."""
        table = Table(title="Local Dataset Review Status")
        table.add_column("Dataset", style="white")
        table.add_column("Images", style="cyan")
        table.add_column("Status", style="yellow")
        table.add_column("Downloaded", style="dim")

        for index_file in sorted(self.output_dir.rglob("dataset_index.json")):
            with open(index_file) as f:
                idx = json.load(f)
            status_color = "green" if idx["status"] == "approved" else "yellow"
            table.add_row(
                idx["dataset_id"],
                str(idx["total_images"]),
                f"[{status_color}]{idx['status']}[/{status_color}]",
                idx["downloaded_at"][:10],
            )
        console.print(table)

    def approve_dataset(self, dataset_id: str):
        """Mark a dataset as approved after manual review."""
        dataset_name = dataset_id.split("/")[-1]
        for index_path in self.output_dir.rglob("dataset_index.json"):
            with open(index_path) as f:
                idx = json.load(f)
            if idx["dataset_id"] == dataset_id:
                idx["status"] = "approved"
                idx["approved_at"] = datetime.now().isoformat()
                with open(index_path, "w") as f:
                    json.dump(idx, f, indent=2)
                console.print(f"[green]✓[/green] Approved: {dataset_id}")
                return
        console.print(f"[red]Not found:[/red] {dataset_id}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Kaggle Dataset Manager")
    parser.add_argument("--list", action="store_true", help="List recommended datasets")
    parser.add_argument("--download", type=str, metavar="ID", help="Download dataset by kaggle ID")
    parser.add_argument("--download-all", action="store_true", help="Download top priority datasets")
    parser.add_argument("--import-manual", type=str, metavar="DIR", help="Import your manual dataset folder")
    parser.add_argument("--status", action="store_true", help="Show review status of all local datasets")
    parser.add_argument("--approve", type=str, metavar="ID", help="Approve a dataset after review")
    args = parser.parse_args()

    dl = KaggleDownloader()
    if args.list:
        dl.list_recommended()
    elif args.download:
        dl.download(args.download)
    elif args.download_all:
        dl.download_all_recommended()
    elif args.import_manual:
        dl.import_manual_dataset(args.import_manual)
    elif args.status:
        dl.review_status()
    elif args.approve:
        dl.approve_dataset(args.approve)
    else:
        parser.print_help()
