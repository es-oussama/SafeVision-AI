"""Validate three existing PPE models and compare geometry on identical outputs.

Models run once per image. The preserved baseline association receives exactly
the current detector outputs; no baseline forward or accuracy claim is made.
Import and --help are standard-library only. Execute after other CPU campaigns.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_video_confidence import (
    BACKEND_FILES, MODES, RuntimeThreadVerifier, atomic_json, fingerprint, now, sha256,
)
from scripts.evaluate_video_tracking import write_csv

VERSION = "final_image_geometry_ab_shared_predictions_v1"


def cases_from_sources(sources, controls, include_bus=False):
    manifest = json.loads((sources / "manifest.json").read_text(encoding="utf-8"))
    cases = []
    for source in manifest["sources"]:
        for sample in source["samples"]:
            path = ROOT / sample["path"]
            if not path.is_file():
                raise FileNotFoundError(path)
            cases.append({"case_id": f"{source['id']}-{sample['frame_index']:06d}",
                "path": str(path.resolve()), "file_sha256": sha256(path),
                "expected_rgb_sha256": sample["rgb_sha256"], "source_id": source["id"],
                "source_video_sha256": source["sha256"], "frame_index": sample["frame_index"],
                "category": "original_real_industrial_video_frame_unannotated"})
    if len(cases) != 18:
        raise ValueError("Expected the 18 frozen original source PNGs")
    for stem in ("unworn-hardhat", "unworn-vest"):
        path = controls / (stem + ".jpg")
        if not path.is_file():
            raise FileNotFoundError(path)
        cases.append({"case_id": stem, "path": str(path.resolve()), "file_sha256": sha256(path),
            "category": "real_object_photo_control_not_annotated_ground_truth", "source_id": "object-controls",
            "expected_rgb_sha256": None, "frame_index": None})
    if include_bus:
        path = ROOT / "assets/demo/bus.jpg"
        cases.append({"case_id": "bus-nonindustrial", "path": str(path.resolve()), "file_sha256": sha256(path),
            "category": "nonindustrial_demonstration_control_not_ground_truth", "source_id": "bus",
            "expected_rgb_sha256": None, "frame_index": None})
    return cases


def verify_assignment(compliance, detections):
    assigned = [item.id for person in compliance.people for item in (person.hardhat, person.vest) if item]
    known = {item.id for item in detections}
    if len(assigned) != len(set(assigned)) or not set(assigned) <= known:
        raise ValueError("An equipment ID was assigned to multiple people or was not a current detection")
    if set(assigned) & {item.id for item in compliance.unassigned}:
        raise ValueError("Assigned equipment also appears as unassigned")


def validate_exports(exports, expected_headers, model_sha):
    if any(not value for value in exports.values()):
        raise ValueError("An actual export is empty")
    if not exports["annotated.png"].startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("PNG magic is invalid")
    if not exports["report.pdf"].startswith(b"%PDF-") or not exports["report.pdf"].rstrip().endswith(b"%%EOF"):
        raise ValueError("PDF header/trailer is invalid")
    header = next(csv.reader(io.StringIO(exports["report.csv"].decode("utf-8-sig"))))
    if header != expected_headers:
        raise ValueError("CSV translated headers differ from the production contract")
    payload = json.loads(exports["report.json"])
    if payload["model"]["sha256"] != model_sha or payload["thresholds"] != {"confidence": .25, "nms_iou": .45}:
        raise ValueError("JSON export model or parameters changed")
    return {"nonempty": True, "png_magic": True, "pdf_header_and_eof": True,
            "csv_headers": header, "json_model_and_parameters": True}


def checkpoint(output, manifest, completed, status="running", error=None):
    rows = [job["summary"] for job in completed]
    if rows:
        write_csv(output / "results.csv", rows, list(rows[0]))
    atomic_json(output / "summary.json", {"schema_version": 1, "status": status, "updated_at": now(),
        "config_sha256": manifest["config_sha256"], "completed": len(rows), "expected": len(manifest["jobs"]),
        "error": error, "results": rows,
        "scope": "Counts/associations and actual exports on unannotated inputs; no accuracy, recall or precision estimated. A/B changes only association geometry, using one shared production detector output per image/model."})


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Refusing an existing output directory: {args.output}")
    cases = cases_from_sources(args.sources, args.controls, args.include_bus)
    baseline_path = args.baseline_code / "src/compliance.py"
    if not baseline_path.is_file():
        raise FileNotFoundError(baseline_path)
    credits = args.controls / "sources.json"
    if not credits.is_file():
        raise FileNotFoundError("Real object controls require their existing sources.json credits")
    from src.model_registry import PROFILES
    models = {mode: {"path": str(PROFILES[mode].path.resolve()), "sha256": sha256(PROFILES[mode].path),
        "architecture": PROFILES[mode].architecture, "input_size": PROFILES[mode].input_size} for mode in args.modes}
    config = {"version": VERSION, "cases": cases, "modes": args.modes, "threads": args.threads,
        "models": models,
        "confidence": .25, "nms_iou": .45, "tracking": False, "warmup_runs_per_model": 2,
        "baseline_geometry": {"path": str(baseline_path.resolve()), "sha256": sha256(baseline_path)},
        "production_sha256": {name: sha256(ROOT / name) for name in BACKEND_FILES},
        "script_sha256": sha256(__file__), "source_manifest_sha256": sha256(args.sources / "manifest.json"),
        "control_credits": {"path": str(credits.resolve()), "sha256": sha256(credits)}}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    jobs = [{"job_id": f"{mode}/{case['case_id']}", "mode": mode, "case": case}
            for mode in args.modes for case in cases]
    manifest = {"schema_version": 1, "created_at": now(), "config": config,
                "config_sha256": fingerprint(config), "jobs": jobs,
                "a_b_scope": "Only geometric assignment is replayed from preserved baseline code on current, identical post-NMS detections. Baseline PNG uses the current renderer; this does not benchmark an old full pipeline."}
    atomic_json(output / "manifest.json", manifest)
    completed, directory, verifier = [], None, None
    checkpoint(output, manifest, completed)
    try:
        import torch
        from src.detector import PPEDetector
        from src.i18n import tr
        from src.pipeline import analyze_frame
        from src.reporting import csv_bytes, json_bytes, pdf_bytes, summary
        from src.utils import load_image, png_bytes
        from src.visualization import annotate
        spec = importlib.util.spec_from_file_location("safevision_preserved_geometry", baseline_path)
        preserved = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(preserved)
        representative = next(case["case_id"] for case in cases if case["source_id"] == "video3")
        for mode in args.modes:
            loaded = perf_counter()
            detector = PPEDetector(mode=mode, threads=args.threads)
            if detector.metadata["sha256"] != models[mode]["sha256"]:
                raise ValueError("Loaded model does not match the campaign checkpoint fingerprint")
            atomic_json(output / f"model-{mode}.json", {"constructor_seconds": perf_counter() - loaded, "model": detector.metadata})
            verifier = RuntimeThreadVerifier(args.threads, torch.get_num_threads)
            first = load_image(Path(cases[0]["path"]).read_bytes())
            for warmup in range(2):
                analyze_frame(detector, first, .25, .45, "fr")
                verifier.warmup(warmup + 1)
            for index, case in enumerate(cases):
                directory = output / mode / case["case_id"]
                directory.mkdir(parents=True, exist_ok=False)
                path = Path(case["path"])
                if sha256(path) != case["file_sha256"] or sha256(baseline_path) != config["baseline_geometry"]["sha256"]:
                    raise ValueError("An image or the preserved geometry changed during validation")
                for name, expected in config["production_sha256"].items():
                    if sha256(ROOT / name) != expected:
                        raise ValueError(f"Production code changed during the image campaign: {name}")
                rgb = load_image(path.read_bytes())
                pixels = hashlib.sha256(rgb.tobytes()).hexdigest()
                if case["expected_rgb_sha256"] and pixels != case["expected_rgb_sha256"]:
                    raise ValueError("Decoded PNG pixels differ from the source-frame manifest")
                analysis = analyze_frame(detector, rgb, .25, .45, "fr")
                verifier.progress(index + 1, len(cases), None, {"frame_index": index})
                stage = perf_counter()
                before = preserved.assess_compliance(analysis.inference.detections, (analysis.inference.width, analysis.inference.height))
                before_ms = (perf_counter() - stage) * 1000
                verify_assignment(before, analysis.inference.detections)
                verify_assignment(analysis.compliance, analysis.inference.detections)
                before_png = png_bytes(annotate(rgb, before, "fr"))
                after_png = png_bytes(analysis.annotated)
                (directory / "baseline-geometry.png").write_bytes(before_png)
                (directory / "current-geometry.png").write_bytes(after_png)
                (directory / "report.json").write_bytes(json_bytes(analysis, detector.metadata, path.name, "fr"))
                baseline_payload = {"source": case, "rgb_sha256": pixels, "model": detector.metadata,
                    "scope": "Preserved association only, replayed on the same current high-confidence detections; no second inference or baseline total pipeline timing.",
                    "geometry_sha256": config["baseline_geometry"]["sha256"], "association_ms": before_ms,
                    "detections": [asdict(item) for item in analysis.inference.detections],
                    "people": [{**asdict(person), "status": person.status} for person in before.people],
                    "unassigned_equipment": [asdict(item) for item in before.unassigned],
                    "ambiguous_equipment_ids": before.ambiguous_equipment}
                atomic_json(directory / "baseline-geometry.json", baseline_payload)
                after = summary(analysis)
                row = {"mode": mode, "case_id": case["case_id"], "category": case["category"],
                    "source_sha256": case["file_sha256"], "rgb_sha256": pixels, "model_sha256": detector.metadata["sha256"],
                    "input_size": detector.input_size, "actual_threads": int(torch.get_num_threads()),
                    "confidence": .25, "nms_iou": .45, "tracking": False,
                    "people": after["people"], "hardhats": after["hardhats"], "vests": after["vests"],
                    "baseline_compliant": before.compliant_count, "current_compliant": after["detected_compliant"],
                    "baseline_to_review": before.review_count, "current_to_review": after["to_review"],
                    "baseline_orphans": len(before.unassigned), "current_orphans": after["unassigned_equipment"],
                    "baseline_ambiguous_equipment": len(before.ambiguous_equipment),
                    "current_ambiguous_equipment": len(analysis.compliance.ambiguous_equipment),
                    "baseline_association_ms": before_ms, "current_association_ms": analysis.association_ms,
                    "network_ms": analysis.inference.inference_ms, "detector_ms": analysis.inference.detector_ms,
                    "analysis_ms": analysis.total_ms, "single_owner_invariant": True}
                export_checks = {}
                if case["case_id"] == representative:
                    for language in ("fr", "en"):
                        localized = replace(analysis, annotated=annotate(rgb, analysis.compliance, language))
                        exports = {"annotated.png": png_bytes(localized.annotated), "report.csv": csv_bytes(localized, language),
                            "report.json": json_bytes(localized, detector.metadata, path.name, language),
                            "report.pdf": pdf_bytes(localized, rgb, detector.metadata, path.name, language)}
                        expected_headers = [tr(key, language) for key in ("person_id", "person_conf", "helmet", "vest", "status",
                            "helmet_conf", "vest_conf", "ambiguous", "partial", "small")]
                        export_checks[language] = validate_exports(exports, expected_headers, detector.metadata["sha256"])
                        export_dir = directory / ("exports-" + language)
                        export_dir.mkdir()
                        for name, content in exports.items():
                            (export_dir / name).write_bytes(content)
                artifacts = {file.relative_to(directory).as_posix(): {"path": file.relative_to(output).as_posix(),
                    "size_bytes": file.stat().st_size, "sha256": sha256(file)} for file in directory.rglob("*") if file.is_file()}
                payload = {"schema_version": 1, "status": "completed", "config_sha256": manifest["config_sha256"],
                    "mode": mode, "case": case, "summary": row, "actual_input_rgb_shape": list(rgb.shape),
                    "baseline_geometry": baseline_payload, "current_report": json.loads((directory / "report.json").read_bytes()),
                    "export_checks": export_checks, "artifacts": artifacts,
                    "interpretation": "A reduction in orphan observations is a geometric behavior change, not proof of correct ownership. Inspect the boxes and annotate ground truth before measuring quality."}
                atomic_json(directory / "completed.json", payload)
                completed.append(payload)
                checkpoint(output, manifest, completed)
                print(f"{mode} {case['case_id']}: people={row['people']}, orphans {row['baseline_orphans']} -> {row['current_orphans']}", flush=True)
            proof = verifier.finalize(SimpleNamespace(frames_written=len(cases), frames_analyzed=len(cases)), 2)
            if sha256(Path(models[mode]["path"])) != models[mode]["sha256"]:
                raise ValueError("Checkpoint changed during image validation")
            atomic_json(output / f"thread-proof-{mode}.json", proof)
        checkpoint(output, manifest, completed, status="completed")
        return 0
    except BaseException as exc:
        atomic_json((directory or output) / "failure.json", {"error_type": type(exc).__name__, "error": str(exc),
            "failed_at": now(), "thread_proof": verifier.snapshot() if verifier else None})
        checkpoint(output, manifest, completed, status="failed", error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "outputs/final-validation-20261210/sources")
    parser.add_argument("--controls", type=Path, default=ROOT / "assets/validation-controls")
    parser.add_argument("--baseline-code", type=Path, default=ROOT / "outputs/final-validation-20261210/baseline-code")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--include-bus", action="store_true", help="Add the explicitly nonindustrial unannotated bus control")
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes) or not 1 <= args.threads <= (os.cpu_count() or 1):
        parser.error("Use distinct model modes and a valid CPU thread budget")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
