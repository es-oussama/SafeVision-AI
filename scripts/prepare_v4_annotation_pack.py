"""Create a blind human annotation pack from the frozen 30 original PNGs.

Standard library only: no application/model imports, inference or annotations
copied from software output. PNG bytes are copied without decoding or rewriting.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import shutil
import struct

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).with_name("v4_annotation_tool")
VERSION = "safevision_blind_annotation_tool_v1"
CLASSES = {"0": "Hardhat", "1": "Person", "2": "Safety Vest"}
IDENTITY_FIELDS = ("image_id", "image_file", "file_sha256", "width", "height", "rgb_sha256",
                   "source_id", "source_video_sha256", "frame_index", "timestamp_seconds",
                   "selection_type", "selection_reasons")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def checked_filename(value: str) -> str:
    if (not isinstance(value, str) or not value or value in (".", "..")
            or any(character in value for character in '/\\<>:"|?*\x00')
            or Path(value).name != value or PureWindowsPath(value).name != value
            or value.endswith((" ", ".")) or Path(value).suffix.lower() != ".png"):
        raise ValueError("An image_file must be a single safe PNG basename")
    if any(ord(character) < 32 for character in value) or value.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *[f"COM{number}" for number in range(1,10)], *[f"LPT{number}" for number in range(1,10)]}:
        raise ValueError("Reserved or control-character PNG basename")
    return value


def png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(33)
    if len(header) != 33 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[8:16] != b"\x00\x00\x00\rIHDR":
        raise ValueError(f"Invalid PNG header: {path}")
    width, height = struct.unpack(">II", header[16:24])
    if not width or not height:
        raise ValueError("PNG dimensions must be positive")
    return width, height


def read_sources(source: Path, expected_count: int = 30) -> tuple[list[dict], dict]:
    source = source.resolve()
    manifest_path, annotations_path = source / "manifest.json", source / "annotations.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    original = json.loads(annotations_path.read_text(encoding="utf-8"))
    images = manifest["images"]
    if len(images) != expected_count or manifest["total_frames"] != expected_count:
        raise ValueError(f"Expected exactly {expected_count} source images")
    existing = original["items"]
    if len(existing) != expected_count or len({item["image_file"] for item in existing}) != expected_count:
        raise ValueError("Original annotation identities are incomplete or duplicated")
    by_name = {item["image_file"]: item for item in existing}
    image_root = (source / "images").resolve()
    items, names, hashes, rgb_hashes, frames = [], set(), set(), set(), set()
    for index, metadata in enumerate(images, 1):
        name = checked_filename(metadata["image_file"])
        path = (image_root / name).resolve()
        path.relative_to(image_root)  # Also rejects symlinks escaping the original pack.
        if name in names or metadata["file_sha256"] in hashes or metadata["rgb_sha256"] in rgb_hashes:
            raise ValueError("Duplicate image name, file bytes or original RGB fingerprint")
        if any(not isinstance(metadata[key], str) or len(metadata[key]) != 64 or any(character not in '0123456789abcdef' for character in metadata[key])
               for key in ("file_sha256", "rgb_sha256", "source_video_sha256")):
            raise ValueError("Expected SHA256 hex fingerprints")
        if (any(type(metadata[key]) is not int or metadata[key] <= 0 for key in ("width", "height"))
                or type(metadata["frame_index"]) is not int or metadata["frame_index"] < 0
                or type(metadata["timestamp_seconds"]) not in (int, float) or not math.isfinite(metadata["timestamp_seconds"]) or metadata["timestamp_seconds"] < 0):
            raise ValueError("Invalid original dimensions or frame/time identity")
        frame = (metadata["source_id"], metadata["frame_index"])
        if frame in frames:
            raise ValueError("Duplicate source/frame identity")
        if sha256(path) != metadata["file_sha256"]:
            raise ValueError(f"Original PNG hash mismatch: {name}")
        if png_dimensions(path) != (metadata["width"], metadata["height"]):
            raise ValueError(f"Original PNG dimensions mismatch: {name}")
        legacy = by_name[name]
        if type(legacy["image_id"]) is not int or legacy["image_id"] != index or any(legacy.get(key) != metadata.get(key) for key in IDENTITY_FIELDS if key != "image_id"):
            raise ValueError("Source manifest and original image identities disagree")
        identity = {key: index if key == "image_id" else metadata[key] for key in IDENTITY_FIELDS}
        items.append({**identity, "annotation_status": "unannotated", "objects": None,
                      "person_equipment_relations": None, "confirmed_empty": None,
                      "all_visible_target_objects_reviewed": None, "annotator": None, "annotated_at": None,
                      "reviewer": None, "reviewed_at": None, "notes": ""})
        names.add(name); hashes.add(metadata["file_sha256"]); rgb_hashes.add(metadata["rgb_sha256"]); frames.add(frame)
    return items, {"source_pack": str(source), "source_manifest_sha256": sha256(manifest_path),
                   "source_annotations_sha256": sha256(annotations_path),
                   "source_manifest_version": manifest.get("version"),
                   "source_selection_limit": manifest.get("selection_limit"),
                   "source_selection_counts": dict(Counter(item["selection_type"] for item in items))}


def prepare(source: Path, output: Path, *, expected_count: int = 30, assets: Path = ASSETS,
            schema: Path = ROOT / "docs/V4_ANNOTATION_SCHEMA.md") -> dict:
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Choose a fresh directory; existing human work is never overwritten")
    items, provenance = read_sources(source, expected_count)
    templates = {name: assets / name for name in ("annotation.html", "annotation.js", "annotation.css", "GUIDE_FR.md")}
    for path in [*templates.values(), schema]:
        if not path.is_file():
            raise FileNotFoundError(path)
    document = {"schema_version": 1, "format": "safevision_human_ground_truth_v1", "classes": CLASSES,
                "annotation_status": "unannotated", "annotation_policy": None,
                "bbox_format": "XYXY absolute original-image pixels, visible extent only",
                "objects_null_means": "unknown/unannotated; never a confirmed negative",
                "provenance": provenance, "items": items}
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    for item in items:
        origin = source.resolve() / "images" / item["image_file"]
        target = output / "images" / item["image_file"]
        with origin.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        if sha256(target) != item["file_sha256"]:
            raise ValueError("Copied original PNG differs from frozen bytes")
    write_json(output / "annotations.json", document)
    embedded = json.dumps(document, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    markup = templates["annotation.html"].read_text(encoding="utf-8")
    if markup.count("__ANNOTATION_TEMPLATE_JSON__") != 1:
        raise ValueError("The HTML template must contain exactly one embedded-data placeholder")
    (output / "annotation.html").write_text(markup.replace("__ANNOTATION_TEMPLATE_JSON__", embedded), encoding="utf-8", newline="\n")
    for name in ("annotation.js", "annotation.css", "GUIDE_FR.md"):
        with templates[name].open("rb") as reader, (output / name).open("xb") as writer:
            shutil.copyfileobj(reader, writer)
    with schema.open("rb") as reader, (output / "V4_ANNOTATION_SCHEMA.md").open("xb") as writer:
        shutil.copyfileobj(reader, writer)
    artifacts = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                 for path in output.iterdir() if path.is_file()}
    manifest = {"version": VERSION, "status": "prepared_unannotated", "created_at": datetime.now(timezone.utc).isoformat(),
                "generator_sha256": sha256(Path(__file__)), "template_sha256": {name: sha256(path) for name, path in templates.items()},
                "schema_sha256": sha256(schema), **provenance, "total_frames": len(items),
                "images": [{key: item[key] for key in IDENTITY_FIELDS} for item in items],
                "human_annotations_created": False, "human_review_performed": False,
                "model_inference_performed": False, "predictions_prefilled": False,
                "rgb_verification": "Source file SHA and PNG header verified; copied PNG bytes are identical. RGB hashes preserved from frozen source manifest, not recomputed by this stdlib-only generator.",
                "selection_limit": "Selected development/diagnostic frames, including model-triggered selection; not an independent V4 test set.",
                "save_behavior": "Browser memory only. Export a JSON file explicitly; no autosave/server/storage writes by the offline tool.",
                "artifacts": artifacts}
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/final-validation-20261210/annotation-pack")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "outputs")
    result = prepare(args.source, args.output)
    print(json.dumps({"status": result["status"], "frames": result["total_frames"], "output": str(args.output.resolve()),
                      "human_annotations_created": False, "inference_performed": False}, indent=2))


if __name__ == "__main__":
    main()
