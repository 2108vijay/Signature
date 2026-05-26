"""
run_pipeline.py — Run the full detection pipeline on one image or a directory.
"""

import argparse
import json
from pathlib import Path

from rich.console import Console

console = Console()

def main(args):
    from src.detection.pipeline import SignaturePipeline

    pipeline = SignaturePipeline(
        model_path=args.model,
        confidence=args.confidence,
        enable_storage=not args.no_storage,
    )

    if args.image:
        result = pipeline.run(args.image)
        det = result.get("detection", {})
        qual = result.get("quality", {})
        console.print(f"\n[bold]Result for: {args.image}[/bold]")
        console.print(f"  Quality grade : [cyan]{qual.get('grade')}[/cyan] ({qual.get('score')}/100)")
        console.print(f"  Enhanced      : {'yes' if qual.get('enhanced') else 'no'}")
        console.print(f"  Signatures    : [cyan]{det.get('signature_count', 0)}[/cyan]")
        console.print(f"  Verified      : [{'green' if det.get('verified') else 'red'}]{det.get('verified')}[/]")
        console.print(f"  Total time    : {result.get('total_ms', 0):.0f}ms")
        console.print(f"\n  Report saved  : outputs/reports/")
        console.print(f"  Annotated     : {result.get('output', {}).get('annotated', 'N/A')}")

    elif args.batch:
        results = pipeline.run_batch(args.batch)
        verified = sum(1 for r in results if r.get("detection", {}).get("verified"))
        console.print(f"\n[bold]Batch complete:[/bold] {len(results)} images, {verified} verified")

    else:
        console.print("[red]Provide --image or --batch[/red]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run signature detection pipeline")
    parser.add_argument("--image", type=str, help="Path to a single image")
    parser.add_argument("--batch", type=str, help="Path to a directory of images")
    parser.add_argument("--model", default="models/signature_yolov8.pt")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--no-storage", action="store_true", help="Disable MinIO storage")
    main(parser.parse_args())
