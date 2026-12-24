"""Compare preserved/current annotation pixels and warmed rendering time only.

No detector, checkpoint deserialization, model inference, tracking or association
is run. Supply lossless diagnostic PNGs with controlled geometry, or prediction
JSONs produced by diagnose_video_frames.py to replay their exact associations.
The preserved renderer is executable trusted local project source.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASELINE = ROOT / "outputs/rendering-2026-12-10/baseline/visualization.py"
BASELINE_SHA256 = "a560a6445ec9dbe2fd6d74623b88e7ef4e8a921ff46c585c9cb8323f5e9188bd"
VARIANTS = {
    "default": {}, "no_scores": {"scores": False}, "no_equipment": {"equipment": False},
    "hidden": {"boxes": False, "labels": False},
}


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_renderer(path):
    name = "safevision_rendering_baseline_" + sha256_file(path)[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot import the preserved renderer.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_png(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        if image.format != "PNG" or image.width * image.height > 24_000_000:
            raise ValueError("Use a lossless PNG with at most 24 megapixels.")
        return np.asarray(image.convert("RGB")).copy()


def controlled_scenes(width, height):
    """Fixed rendering workloads, expressly not predictions about these pixels."""
    from src.schemas import ComplianceResult, Detection, PersonCompliance
    def box(identifier, cls, xyxy, confidence=.93):
        x1, y1, x2, y2 = xyxy
        return Detection(identifier, cls, confidence, (x1 * width, y1 * height, x2 * width, y2 * height))
    p1 = box("T0001", 1, (.08, .05, .34, .95), .87)
    p2 = box("T0002", 1, (.37, .05, .69, .95), .79)
    helmet = box("H1", 0, (.15, .03, .26, .16))
    vest1 = box("V1", 2, (.12, .30, .30, .65))
    vest2 = box("V2", 2, (.42, .30, .63, .66), .71)
    mixed = ComplianceResult((PersonCompliance(p1, helmet, vest1), PersonCompliance(p2, None, vest2)), ())
    crowded = ComplianceResult(tuple(PersonCompliance(
        box(f"T{index + 20:04d}", 1, coords, .51 + index * .13), None, None,
        ambiguous=index == 1, partial=index == 0)
        for index, coords in enumerate(((0., 0., .42, .98), (.25, .04, .68, .99), (.52, .03, .99, .97)))),
        (box("H_orphan", 0, (.74, .86, .88, .96), .48),))
    equipment_only = ComplianceResult((), (box("H", 0, (.10, .20, .24, .35), .64),
                                           box("V", 2, (.48, .30, .75, .76), .82)))
    return [("mixed", mixed), ("crowded", crowded), ("equipment_only", equipment_only)]


def diagnostic_case(path):
    """Read actual saved associations, without recomputing their assignment."""
    from src.schemas import ComplianceResult, Detection, PersonCompliance
    payload = json.loads(path.read_text(encoding="utf-8"))
    source = next((folder / "original.png" for folder in path.parents if (folder / "original.png").is_file()), None)
    if source is None:
        raise ValueError(f"No ancestor original.png found for {path}.")
    pixels = load_png(source)
    actual_pixels = hashlib.sha256(pixels.tobytes()).hexdigest()
    expected_pixels = payload.get("source_rgb_pixels", {}).get("sha256_bytes_c_order")
    if expected_pixels is not None and expected_pixels != actual_pixels:
        raise ValueError("Diagnostic RGB pixels do not match its original PNG.")
    def detection(value):
        return Detection(value["id"], int(value["class_id"]), float(value["confidence"]),
                         tuple(value["bbox_xyxy_original_pixels"]))
    all_items = tuple(detection(value) for value in payload["detections"])
    lookup = {item.id: item for item in all_items}
    if len(lookup) != len(all_items):
        raise ValueError("Diagnostic detection IDs are not unique.")
    people, assigned = [], set()
    for row in payload["association"]["people"]:
        if any(identifier is not None and identifier not in lookup for identifier in (row["hardhat_id"], row["vest_id"])):
            raise ValueError("A saved PPE association references a missing detection.")
        hardhat, vest = lookup.get(row["hardhat_id"]), lookup.get(row["vest_id"])
        person = PersonCompliance(lookup[row["detection"]["id"]], hardhat, vest,
                                  bool(row["ambiguous"]), bool(row["partial"]), bool(row["small"]))
        if person.status != row["status"]:
            raise ValueError("Diagnostic status differs from its saved PPE associations.")
        people.append(person)
        assigned.update(item.id for item in (hardhat, vest) if item is not None)
    ambiguous = tuple(row["equipment"]["id"] for row in payload["association"]["equipment"] if row["ambiguous"])
    comp = ComplianceResult(tuple(people), tuple(item for item in all_items if item.class_id != 1 and item.id not in assigned), ambiguous)
    model = payload.get("model", {})
    checkpoint = ROOT / "models" / str(model.get("checkpoint", ""))
    if checkpoint.is_file() and model.get("sha256") != sha256_file(checkpoint):
        raise ValueError("Diagnostic checkpoint SHA differs from the current local file.")
    return {"name": path.parent.name + "-" + hashlib.sha256(str(path).encode()).hexdigest()[:8],
            "pixels": pixels, "compliance": comp, "source": source,
            "diagnostic": str(path), "diagnostic_sha256": sha256_file(path), "model": model,
            "scope": "replay_saved_diagnostic_associations_no_new_detection"}


def scaled_case(case, width):
    import numpy as np
    from PIL import Image
    original = case["pixels"]
    height = max(2, round(original.shape[0] * width / original.shape[1]))
    pixels = np.asarray(Image.fromarray(original).resize((width, height), Image.Resampling.LANCZOS)).copy()
    sx, sy = width / original.shape[1], height / original.shape[0]
    scaled = {}
    def item(value):
        if value is None:
            return None
        if value.id not in scaled:
            x1, y1, x2, y2 = value.bbox
            scaled[value.id] = replace(value, bbox=(x1 * sx, y1 * sy, x2 * sx, y2 * sy))
        return scaled[value.id]
    compliance = replace(case["compliance"],
        people=tuple(replace(person, person=item(person.person), hardhat=item(person.hardhat), vest=item(person.vest))
                     for person in case["compliance"].people),
        unassigned=tuple(item(value) for value in case["compliance"].unassigned))
    return pixels, compliance


def distribution(values):
    ordered = sorted(values)
    position = (len(ordered) - 1) * .95
    low, fraction = int(position), position % 1
    p95 = ordered[low] + fraction * (ordered[min(low + 1, len(ordered) - 1)] - ordered[low])
    return {"mean_ms": statistics.mean(values), "median_ms": statistics.median(values),
            "p95_ms": p95, "min_ms": min(values), "max_ms": max(values), "runs_ms": values}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, nargs="+", help="Lossless PNG pixels; three controlled geometry scenes per image.")
    source.add_argument("--diagnostics", type=Path, nargs="+", help="Saved prediction.json files from diagnose_video_frames.py.")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--expected-baseline-sha256", default=BASELINE_SHA256)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report; existing files are refused.")
    parser.add_argument("--widths", type=int, nargs="+", default=[240, 800, 1280])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args(argv)
    if args.output.exists() or not args.baseline.is_file():
        parser.error("Output must be new and the preserved baseline must exist.")
    if sha256_file(args.baseline) != args.expected_baseline_sha256:
        parser.error("Preserved baseline checksum differs from the expected source.")
    if not 2 <= args.runs <= 200 or not 1 <= args.warmup <= 20:
        parser.error("Use 2..200 measured runs and 1..20 warmups.")
    if not args.widths or any(width < 96 or width > 1920 for width in args.widths):
        parser.error("Rendering widths must be in 96..1920.")
    args.widths = sorted(set(args.widths))
    values = args.images or args.diagnostics
    if len(values) > 12 or any(not path.is_file() for path in values):
        parser.error("Supply at most twelve existing source files.")
    return args


def main(argv=None):
    args = parse_args(argv)
    import numpy as np
    import PIL
    from src import visualization as current
    baseline = load_renderer(args.baseline)
    if args.diagnostics:
        cases = [diagnostic_case(path.resolve()) for path in args.diagnostics]
    else:
        cases = []
        for source in args.images:
            pixels = load_png(source)
            for name, comp in controlled_scenes(pixels.shape[1], pixels.shape[0]):
                cases.append({"name": source.stem + "-" + name, "pixels": pixels,
                              "compliance": comp, "source": source.resolve(),
                              "scope": "controlled_geometry_on_supplied_pixels_not_detector_outputs"})
    checkpoints = {str(path.relative_to(ROOT)): sha256_file(path) for path in sorted((ROOT / "models").glob("best*.pt"))}
    report = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "running", "scope": "warmed_RGB_annotation_only_not_network_or_full_pipeline_FPS",
              "timing_exclusions": ["image decode/resize", "inference", "association", "tracking", "exports", "hashing"],
              "python": platform.python_version(), "platform": platform.platform(),
              "packages": {"Pillow": PIL.__version__, "numpy": np.__version__},
              "baseline": {"path": str(args.baseline.resolve()), "sha256": sha256_file(args.baseline)},
              "current": {"path": str(Path(current.__file__).resolve()), "sha256": sha256_file(current.__file__)},
              "checkpoint_sha256": checkpoints, "models_loaded": False,
              "runs_per_renderer_per_case": args.runs, "warmups_per_renderer_per_case": args.warmup,
              "order": "baseline/current on even runs; current/baseline on odd runs",
              "sources": [], "pixel_checks": [], "timings": [],
              "limitations": ["Controlled or saved geometry is not an accuracy evaluation.",
                              "Fixed labels measure warmed reuse; changing-video cache hit rates can differ.",
                              "Render-only savings cannot be presented as complete webcam/video FPS gains."]}
    for case in cases:
        report["sources"].append({key: str(value) if isinstance(value, Path) else value for key, value in case.items()
                                  if key not in ("pixels", "compliance")})
        report["sources"][-1].update(source_sha256=sha256_file(case["source"]),
            pixels_sha256=hashlib.sha256(case["pixels"].tobytes()).hexdigest())
        for width in args.widths:
            pixels, compliance = scaled_case(case, width)
            before = pixels.copy()
            for language in ("fr", "en"):
                for variant, flags in VARIANTS.items():
                    old = baseline.annotate(pixels, compliance, language, baseline.RenderOptions(**flags))
                    new = current.annotate(pixels, compliance, language, current.RenderOptions(**flags))
                    equal = bool(np.array_equal(old, new))
                    report["pixel_checks"].append({"case": case["name"], "width": width, "height": pixels.shape[0],
                        "language": language, "variant": variant, "equal": equal,
                        "baseline_pixels_sha256": hashlib.sha256(old.tobytes()).hexdigest(),
                        "current_pixels_sha256": hashlib.sha256(new.tobytes()).hexdigest(),
                        "different_channel_values": int(np.count_nonzero(old != new))})
                functions = {"baseline": baseline.annotate, "current": current.annotate}
                for function in functions.values():
                    for _ in range(args.warmup):
                        function(pixels, compliance, language)
                durations = {"baseline": [], "current": []}
                for index in range(args.runs):
                    for name in (("baseline", "current") if index % 2 == 0 else ("current", "baseline")):
                        started = perf_counter_ns()
                        functions[name](pixels, compliance, language)
                        durations[name].append((perf_counter_ns() - started) / 1_000_000)
                old, new = (distribution(durations[key]) for key in ("baseline", "current"))
                report["timings"].append({"case": case["name"], "width": width, "language": language,
                    "variant": "default", "baseline": old, "current": new,
                    "mean_render_speedup_ratio": old["mean_ms"] / new["mean_ms"],
                    "mean_render_time_change_percent": (new["mean_ms"] - old["mean_ms"]) / old["mean_ms"] * 100})
            if not np.array_equal(pixels, before):
                raise RuntimeError("A renderer mutated its source pixels.")
    report["baseline_source_unchanged"] = sha256_file(args.baseline) == report["baseline"]["sha256"]
    report["current_source_unchanged"] = sha256_file(current.__file__) == report["current"]["sha256"]
    report["checkpoints_unchanged"] = all(sha256_file(ROOT / name) == digest for name, digest in checkpoints.items())
    report["sources_unchanged"] = all(sha256_file(row["source"]) == row["source_sha256"] for row in report["sources"])
    report["current_geometry_cache"] = ({name: value.cache_info()._asdict() for name, value in vars(current).items()
                                         if callable(value) and hasattr(value, "cache_info")})
    report["torch_imported"] = "torch" in sys.modules
    report["all_pixels_equal"] = all(row["equal"] for row in report["pixel_checks"])
    passed = (report["all_pixels_equal"] and report["baseline_source_unchanged"] and report["current_source_unchanged"]
              and report["checkpoints_unchanged"] and report["sources_unchanged"] and not report["torch_imported"])
    report["status"] = "passed" if passed else "failed"
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": report["status"], "pixel_checks": len(report["pixel_checks"]),
                      "timed_cases": len(report["timings"]), "output": str(args.output)}, ensure_ascii=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
