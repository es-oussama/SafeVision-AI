"""Alternate V1/V2 rendering on identical real detections to isolate UI overhead."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.compliance import assess_compliance
from src.detector import PPEDetector
from src.utils import ROOT, load_image, sha256_file
from src.visualization import annotate


def distribution(values):
    return {"mean_ms": float(np.mean(values)), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True, help="Trusted previous visualization.py, captured before the redesign")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=40)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("safevision_trusted_v1_renderer", args.baseline)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    pixels = load_image(args.image.read_bytes())
    detector = PPEDetector()
    detector.warmup()
    inferred = detector.predict(pixels)
    comp = assess_compliance(inferred.detections, (inferred.width, inferred.height))
    for _ in range(4):
        baseline.annotate(pixels, comp)
        annotate(pixels, comp)
    values = {"v1": [], "v2": []}
    for run in range(args.runs):
        order = [("v1", baseline.annotate), ("v2", annotate)]
        if run % 2:
            order.reverse()
        for name, renderer in order:
            started = perf_counter()
            rendered = renderer(pixels, comp)
            values[name].append((perf_counter() - started) * 1000)
            assert rendered.shape == pixels.shape
    payload = {
        "measured_at": datetime.now(timezone.utc).isoformat(), "scope": "annotation_only_same_detections_alternating_order",
        "runs_per_renderer": args.runs, "warmup_per_renderer": 4,
        "model_sha256": detector.metadata["sha256"], "input_sha256": sha256_file(args.image),
        "baseline_renderer_sha256": sha256_file(args.baseline),
        "v2_renderer_sha256": sha256_file(ROOT / "src" / "visualization.py"),
        "detections": len(inferred.detections), "people": len(comp.people),
        "v1_annotation": distribution(values["v1"]), "v2_annotation": distribution(values["v2"]),
        "notes": "Isolates Pillow annotation overhead; no accuracy claim or browser rendering measurement. "
                 "The detector and association code are unchanged. Full-pipeline CPU timings are measured separately.",
    }
    path = ROOT / "docs" / "ui_v2_render_comparison.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
