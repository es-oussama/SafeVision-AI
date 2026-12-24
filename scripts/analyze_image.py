"""Optional command-line analysis using the same pipeline and reports as the UI."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.detector import PPEDetector
from src.model_registry import DEFAULT_MODE, PROFILES
from src.pipeline import analyze_frame
from src.reporting import csv_bytes, json_bytes, pdf_bytes, summary
from src.utils import load_image, png_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/image-analysis"))
    parser.add_argument("--language", choices=["fr", "en"], default="fr")
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--iou", type=float, default=.45)
    parser.add_argument("--mode", choices=list(PROFILES), default=DEFAULT_MODE)
    args = parser.parse_args()
    original = load_image(args.image.read_bytes())
    detector = PPEDetector(mode=args.mode)
    detector.warmup()
    analysis = analyze_frame(detector, original, args.confidence, args.iou, args.language)
    exports = {
        "annotated.png": png_bytes(analysis.annotated),
        "report.csv": csv_bytes(analysis, args.language),
        "report.json": json_bytes(analysis, detector.metadata, args.image.name, args.language),
        "report.pdf": pdf_bytes(analysis, original, detector.metadata, args.image.name, args.language),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in exports.items():
        target = args.output / name
        if target.exists():
            parser.error(f"Output already exists: {target}. Choose a new --output directory.")
    for name, content in exports.items():
        (args.output / name).write_bytes(content)
    print(json.dumps(summary(analysis), indent=2))
    print(f"Exports: {args.output.resolve()}")


if __name__ == "__main__":
    main()
