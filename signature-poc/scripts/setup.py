"""
setup.py — One-shot project setup: install deps, create dirs, configure credentials.
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

console = Console()

def install_requirements():
    console.print("[cyan]Installing Python dependencies...[/cyan]")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"])
    console.print("[green]✓[/green] Dependencies installed")

def create_directories():
    dirs = [
        "data/raw", "data/processed/images/train", "data/processed/images/val",
        "data/processed/images/test", "data/processed/labels/train",
        "data/processed/labels/val", "data/processed/labels/test",
        "data/augmented", "data/preview",
        "models", "outputs/signatures", "outputs/annotated", "outputs/reports",
        "runs/train",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    console.print(f"[green]✓[/green] {len(dirs)} directories created")

def copy_env():
    if not Path(".env").exists() and Path(".env.example").exists():
        import shutil
        shutil.copy(".env.example", ".env")
        console.print("[green]✓[/green] .env created from .env.example — edit it with your credentials")
    else:
        console.print("[yellow]?[/yellow] .env already exists — keeping it")

def configure_kaggle(username: str = None, key: str = None):
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        if username and key:
            kaggle_json.parent.mkdir(exist_ok=True)
            with open(kaggle_json, "w") as f:
                json.dump({"username": username, "key": key}, f)
            kaggle_json.chmod(0o600)
            console.print(f"[green]✓[/green] Kaggle credentials saved to {kaggle_json}")
        else:
            console.print(Panel(
                "To configure Kaggle:\n"
                "  python scripts/setup.py --kaggle-user YOUR_USERNAME --kaggle-key YOUR_KEY\n\n"
                "Or set environment variables:\n"
                "  export KAGGLE_USERNAME=...\n  export KAGGLE_KEY=...",
                title="Kaggle credentials needed"
            ))

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Project setup")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--kaggle-user", type=str)
    parser.add_argument("--kaggle-key", type=str)
    args = parser.parse_args()

    console.print("\n[bold]Signature Detection POC — Setup[/bold]\n")
    create_directories()
    copy_env()
    if not args.skip_install:
        install_requirements()
    configure_kaggle(args.kaggle_user, args.kaggle_key)

    console.print(Panel(
        "[green]Setup complete![/green]\n\n"
        "Next steps:\n"
        "  1. Edit [cyan].env[/cyan] with your MinIO + Kaggle credentials\n"
        "  2. [cyan]python src/dataset/kaggle_downloader.py --list[/cyan]\n"
        "  3. [cyan]python src/dataset/kaggle_downloader.py --download robinreni/signature-verification-dataset[/cyan]\n"
        "  4. [cyan]python src/dataset/kaggle_downloader.py --import-manual /path/to/your/100/images[/cyan]\n"
        "  5. [cyan]python scripts/prepare_data.py[/cyan]\n"
        "  6. [cyan]python scripts/train.py --epochs 100[/cyan]\n"
        "  7. [cyan]streamlit run dashboard.py[/cyan]",
        title="Done!"
    ))

if __name__ == "__main__":
    main()
