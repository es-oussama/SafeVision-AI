"""Render a before/after ownership audit from immutable recorded detections.

No detector, Torch or Ultralytics is imported. Source PNGs are verified against
the production RGB fingerprint, and both association versions are replayed on
the exact same original boxes. This is a qualitative audit, not ground truth,
recall, precision, or an image-vs-video neural-network experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len({row["frame_index"] for row in rows}) != len(rows):
        raise ValueError("Duplicate frame indices in the immutable trace.")
    return {row["frame_index"]: row for row in rows}


def person_signature(people):
    return {person["id"]: (person["status"], person["hardhat_id"], person["vest_id"], person["ambiguous"])
            for person in people}


def result_signature(result):
    return {person.person.id: (person.status, person.hardhat.id if person.hardhat else None,
                              person.vest.id if person.vest else None, person.ambiguous)
            for person in result.people}


def find_original(evidence_root, frame_index):
    candidates = [evidence_root / "sources" / "case569" / "original.png"] if frame_index == 569 else []
    candidates += [evidence_root / "baseline-case-video3" / f"frame_{frame_index:06d}" / "original.png",
                   evidence_root / "annotation-pack" / "images" / f"video3-frame-{frame_index:06d}.png",
                   evidence_root / "sources" / "video3" / f"frame-{frame_index:06d}.png"]
    return next((path for path in candidates if path.is_file()), None)


def extract_missing(video_path, requests, destination):
    """Optional sequential original decoding; never run during CPU measurements."""
    import cv2
    from PIL import Image
    capture = cv2.VideoCapture(str(video_path))
    pending = set(requests)
    extracted = {}
    try:
        if not capture.isOpened():
            raise ValueError("Cannot decode the original video.")
        for index in range(max(pending) + 1):
            ok, bgr = capture.read()
            if not ok:
                raise ValueError("Original video ended before an audit frame.")
            if index in pending:
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if hashlib.sha256(image.tobytes()).hexdigest() != requests[index]["rgb_sha256"]:
                    raise ValueError("Decoded audit pixels differ from the recorded model input.")
                path = destination / f"frame-{index:06d}-original.png"
                image.save(path, format="PNG")
                extracted[index] = path
    finally:
        capture.release()
    return extracted


def contact_sheet(records, output_path, title, tile_width):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 15)
    tile_height = round(records[0]["height"] / records[0]["width"] * tile_width)
    row_height, top = tile_height + 92, 52
    canvas = Image.new("RGB", (tile_width * 3, top + row_height * len(records)), "#F1F5F9")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 5), title, font=font, fill="#0F172A")
    for col, label in enumerate(("Original pixels", "Before: ordinary geometry", "After: bounded recovery")):
        draw.text((col * tile_width + 10, 29), label, font=font, fill="#0F172A")
    for row, record in enumerate(records):
        for col, key in enumerate(("original_png", "before_png", "after_png")):
            with Image.open(record[key]) as image:
                tile = image.convert("RGB").resize((tile_width, tile_height), Image.Resampling.LANCZOS)
            x, y = col * tile_width, top + row * row_height
            canvas.paste(tile, (x, y))
            if col == 0:
                caption = f"Frame {record['frame_index']} | {record['timestamp_seconds']:.3f}s | selected qualitative case"
            else:
                result = record["before" if col == 1 else "after"]
                caption = (f"Unassigned={len(result['unassigned_equipment_ids'])}; "
                           + "; ".join(f"{p['id']}: H={p['hardhat_id'] or '-'} V={p['vest_id'] or '-'}"
                                      + (" [ambiguous]" if p['ambiguous'] else "") for p in result["people"]))
            draw.multiline_text((x + 7, y + tile_height + 6), "\n".join(textwrap.wrap(caption, width=max(30, tile_width // 8))),
                                font=font, fill="#0F172A", spacing=2)
    canvas.save(output_path, format="PNG")


def describe(result):
    return {"people": [{"id": person.person.id, "status": person.status,
                        "hardhat_id": person.hardhat.id if person.hardhat else None,
                        "vest_id": person.vest.id if person.vest else None,
                        "ambiguous": person.ambiguous, "partial": person.partial}
                       for person in result.people],
            "unassigned_equipment_ids": [item.id for item in result.unassigned],
            "ambiguous_equipment_ids": list(result.ambiguous_equipment)}


def run(args):
    import numpy as np
    from PIL import Image
    from scripts.diagnose_video_frames import association_trace
    from src.compliance import ASSOCIATION_POLICY, assess_compliance
    from src.schemas import Detection
    from src.utils import load_image
    from src.visualization import annotate
    from types import SimpleNamespace

    if args.output.exists():
        raise ValueError("Use a new output folder; previous proofs are never overwritten.")
    before_file = args.evidence_root / "baseline" / "jobs" / args.job_id / "raw-predictions.jsonl"
    after_file = args.evidence_root / "after" / "jobs" / args.job_id / "raw-predictions.jsonl"
    before_meta_file, after_meta_file = before_file.with_name("completed.json"), after_file.with_name("completed.json")
    before_meta, after_meta = [json.loads(path.read_text(encoding="utf-8")) for path in (before_meta_file, after_meta_file)]
    if any(meta["status"] != "completed" for meta in (before_meta, after_meta)):
        raise ValueError("Only completed immutable jobs can be audited.")
    if (before_meta["video"]["model"]["sha256"] != after_meta["video"]["model"]["sha256"]
            or before_meta["video"]["parameters"] != after_meta["video"]["parameters"]
            or before_meta["job"]["source_sha256"] != after_meta["job"]["source_sha256"]):
        raise ValueError("Before/after source, model or inference settings differ.")
    before_rows, after_rows = read_rows(before_file), read_rows(after_file)
    originals = {index: find_original(args.evidence_root, index) for index in args.frames}
    missing = [index for index, path in originals.items() if path is None]
    if missing and not args.extract_missing:
        raise ValueError(f"Missing original PNGs for {missing}; --extract-missing explicitly allows sequential decode.")
    if set(args.frames) - before_rows.keys() or set(args.frames) - after_rows.keys():
        raise ValueError("Requested frame absent from the recorded jobs.")
    baseline_code = args.evidence_root / "baseline-code" / "src" / "compliance.py"
    spec = importlib.util.spec_from_file_location("safevision_archived_compliance_audit", baseline_code)
    archived = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archived)
    code_files = [Path(__file__).resolve(), baseline_code, ROOT / "src" / "compliance.py",
                  ROOT / "scripts" / "diagnose_video_frames.py", ROOT / "src" / "visualization.py"]
    input_files = [before_file, after_file, before_meta_file, after_meta_file, *code_files]
    hashes = {str(path.resolve()): digest(path) for path in input_files}
    args.output.mkdir(parents=True, exist_ok=False)
    if missing:
        source = Path(before_meta["job"]["source"]["path"])
        if digest(source) != before_meta["job"]["source_sha256"]:
            raise ValueError("Original source video SHA differs from the immutable job.")
        extracted = args.output / "extracted-originals"
        extracted.mkdir()
        originals.update(extract_missing(source, {index: before_rows[index] for index in missing}, extracted))
    records = []
    for index in args.frames:
        before_row, after_row = before_rows[index], after_rows[index]
        compared_keys = ("rgb_sha256", "rgb_shape", "rgb_dtype", "width", "height", "detections",
                         "tracking_candidates", "tracking_candidate_confidence", "timestamp_seconds")
        if any(before_row[key] != after_row[key] for key in compared_keys):
            raise ValueError(f"Inputs or predictions differ before/after on frame {index}.")
        original = originals[index]
        rgb = load_image(original.read_bytes())
        rgb_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        if rgb_sha != before_row["rgb_sha256"] or list(rgb.shape) != before_row["rgb_shape"]:
            raise ValueError("Original PNG does not reproduce the model's recorded RGB input.")
        detections = tuple(Detection(item["id"], item["class_id"], item["confidence"], tuple(item["bbox"]))
                           for item in before_row["detections"])
        frozen_detections = tuple((item.id, item.class_id, item.confidence, item.bbox) for item in detections)
        before = archived.assess_compliance(detections, (before_row["width"], before_row["height"]))
        after = assess_compliance(detections, (before_row["width"], before_row["height"]))
        if result_signature(before) != person_signature(before_row["analysis"]["people_details"]):
            raise ValueError("Archived association replay differs from its immutable baseline record.")
        if result_signature(after) != person_signature(after_row["analysis"]["people_details"]):
            raise ValueError("Current association replay differs from its immutable after record.")
        if any(len(result.unassigned) != row["analysis"]["unassigned_equipment"]
               for result, row in ((before, before_row), (after, after_row))):
            raise ValueError("Replayed orphan count differs from its immutable record.")
        destination = args.output / f"frame-{index:06d}"
        destination.mkdir()
        copied_original = destination / "original.png"
        shutil.copyfile(original, copied_original)
        before_png, after_png = destination / "before.png", destination / "after.png"
        Image.fromarray(annotate(rgb, before, "fr")).save(before_png, format="PNG")
        Image.fromarray(annotate(rgb, after, "fr")).save(after_png, format="PNG")
        png_reloaded = load_image(copied_original.read_bytes())
        if not np.array_equal(png_reloaded, rgb) or frozen_detections != tuple(
                (item.id, item.class_id, item.confidence, item.bbox) for item in detections):
            raise RuntimeError("The audit altered source pixels or source detections.")
        evidence = association_trace(SimpleNamespace(inference=SimpleNamespace(detections=detections), compliance=after))
        record = {"frame_index": index, "timestamp_seconds": before_row["timestamp_seconds"],
                  "width": before_row["width"], "height": before_row["height"],
                  "rgb_sha256": rgb_sha, "source_png": str(original.resolve()),
                  "source_png_sha256": digest(original), "png_image_path_rgb_identical": True,
                  "exact_before_after_predictions_equal": True,
                  "association_replays_match_recorded_jobs": True,
                  "detections_unchanged": True,
                  "original_png": str(copied_original.resolve()),
                  "before_png": str(before_png.resolve()), "after_png": str(after_png.resolve()),
                  "before": describe(before), "after": describe(after), "association_evidence": evidence,
                  "raw_detections": before_row["detections"],
                  "source_video_sha256": before_meta["job"]["source_sha256"],
                  "model": before_meta["video"]["model"], "parameters": before_meta["video"]["parameters"],
                  "scope": "same recorded model boxes; association-only replay; original PNG pixel check; not new inference, exhaustive ground truth or accuracy"}
        write_json(destination / "comparison.json", record)
        records.append(record)
    for start in range(0, len(records), 4):
        contact_sheet(records[start:start + 4], args.output / f"contact-{start // 4 + 1:02d}.png",
                      "SafeVision ownership audit — recorded detections, no new inference", args.tile_width)
    if any(digest(path) != sha for path, sha in hashes.items()):
        raise RuntimeError("An immutable source or code file changed during the audit.")
    if "torch" in sys.modules or "ultralytics" in sys.modules:
        raise RuntimeError("The association-only audit unexpectedly imported a model runtime.")
    manifest = {"scope": "selected qualitative cases only; lower orphan counts are not precision/recall",
                "association_policy": ASSOCIATION_POLICY, "model": before_meta["video"]["model"],
                "parameters": before_meta["video"]["parameters"], "inference_performed": False,
                "torch_imported": False, "ultralytics_imported": False,
                "input_code_sha256": hashes, "source_files_unchanged": True,
                "frames": records, "visual_review_status": "awaiting_human_qualitative_inspection"}
    write_json(args.output / "manifest.json", manifest)
    print(f"Verified {len(records)} cases without inference: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, default=ROOT / "outputs/final-validation-20261210")
    parser.add_argument("--job-id", default="01-df2f645caad8")
    parser.add_argument("--frames", type=int, nargs="+", default=[91, 115, 118, 186, 214, 300, 479, 569, 261, 461])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extract-missing", action="store_true", help="Decode missing originals sequentially; run after CPU measurements.")
    parser.add_argument("--tile-width", type=int, default=640)
    args = parser.parse_args()
    if not 256 <= args.tile_width <= 960 or len(args.frames) > 20 or any(index < 0 for index in args.frames):
        parser.error("Select at most20 nonnegative frames and tile width256..960.")
    args.evidence_root, args.output = args.evidence_root.resolve(), args.output.resolve()
    args.frames = list(dict.fromkeys(args.frames))
    run(args)


if __name__ == "__main__":
    main()
