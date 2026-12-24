"""Integrity and blind-initialization tests; no model, decoder or inference."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import zlib

import pytest

from scripts.prepare_v4_annotation_pack import ASSETS, ROOT, checked_filename, prepare, read_sources, sha256


def png_bytes(width, height, color):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    pixels = bytes(color) * width * height
    raw = b"".join(b"\x00" + pixels[row*width*3:(row+1)*width*3] for row in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


@pytest.fixture
def original_pack(tmp_path):
    source = tmp_path / "source"
    (source / "images").mkdir(parents=True)
    images = []
    for index in range(2):
        data = png_bytes(5+index, 4, (20+index, 40, 60))
        name = f"clip-frame-{index:06d}.png"
        (source / "images" / name).write_bytes(data)
        images.append({"image_file": name, "file_sha256": hashlib.sha256(data).hexdigest(), "width": 5+index, "height": 4,
                       "rgb_sha256": hashlib.sha256(bytes((20+index,40,60)) * (5+index) * 4).hexdigest(),
                       "source_id": "clip", "source_video_sha256": "a"*64, "frame_index": index,
                       "timestamp_seconds": index/25, "selection_type": "time_spaced_original_sample", "selection_reasons": ["fixture"]})
    (source / "manifest.json").write_text(json.dumps({"images": images, "total_frames": 2}), encoding="utf-8")
    # Deliberately populated legacy labels must never enter a blind human pack.
    legacy = [{"image_id": index+1, **deepcopy(image), "objects": [{"model_prediction": True}],
               "annotation_status": "verified", "annotator": "old", "reviewer": "old2"} for index,image in enumerate(images)]
    (source / "annotations.json").write_text(json.dumps({"items": legacy}), encoding="utf-8")
    return source


def update_manifest(source, mutate):
    path = source / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    mutate(value)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_pack_preserves_png_bytes_and_starts_blind(original_pack, tmp_path):
    originals = {path.name: sha256(path) for path in (original_pack / "images").iterdir()}
    output = tmp_path / "new-pack"
    result = prepare(original_pack, output, expected_count=2)
    document = json.loads((output / "annotations.json").read_text(encoding="utf-8"))
    assert document["format"] == "safevision_human_ground_truth_v1"
    assert document["annotation_policy"] is None
    assert document["classes"] == {"0":"Hardhat","1":"Person","2":"Safety Vest"}
    for item in document["items"]:
        assert item["annotation_status"] == "unannotated"
        for field in ("objects","person_equipment_relations","confirmed_empty","all_visible_target_objects_reviewed", "annotator","annotated_at","reviewer","reviewed_at"):
            assert item[field] is None
        assert sha256(output / "images" / item["image_file"]) == originals[item["image_file"]]
    assert originals == {path.name: sha256(path) for path in (original_pack / "images").iterdir()}
    assert result["model_inference_performed"] is result["predictions_prefilled"] is result["human_review_performed"] is False
    markup = (output / "annotation.html").read_text(encoding="utf-8")
    assert "__ANNOTATION_TEMPLATE_JSON__" not in markup
    assert '"objects": null' in markup
    assert '"model_prediction"' not in markup
    assert not any(path.suffix.lower() in (".pt", ".npz") for path in output.rglob("*"))


@pytest.mark.parametrize("name", ["../escape.png", "..\\escape.png", "/absolute.png", "C:\\escape.png", "nested/file.png", "good.png:stream", "CON.png", "NUL.extra.png", "COM1.png", "LPT9.png", "bad\x01.png", "a.png.", "a.jpg"])
def test_unsafe_names_refused(name):
    with pytest.raises(ValueError):
        checked_filename(name)


def test_path_traversal_fails_before_any_output(original_pack, tmp_path):
    update_manifest(original_pack, lambda value: value["images"][0].update(image_file="../escape.png"))
    output = tmp_path / "not-created"
    with pytest.raises(ValueError):
        prepare(original_pack, output, expected_count=2)
    assert not output.exists()


def test_changed_source_bytes_refused(original_pack, tmp_path):
    (original_pack / "images/clip-frame-000000.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        prepare(original_pack, tmp_path / "new", expected_count=2)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("field", ["image_file", "file_sha256", "rgb_sha256"])
def test_duplicate_sources_refused(original_pack, field):
    update_manifest(original_pack, lambda value: value["images"][1].update({field:value["images"][0][field]}))
    with pytest.raises(ValueError, match="Duplicate"):
        read_sources(original_pack, expected_count=2)


def test_existing_human_work_never_overwritten(original_pack, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "human-work.json"
    sentinel.write_text("human work", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare(original_pack, output, expected_count=2)
    assert sentinel.read_text(encoding="utf-8") == "human work"


def test_png_dimensions_checked_even_when_hash_matches(original_pack):
    update_manifest(original_pack, lambda value: value["images"][0].update(width=6))
    with pytest.raises(ValueError, match="dimensions mismatch"):
        read_sources(original_pack, expected_count=2)


def test_original_identity_order_is_fixed(original_pack):
    path = original_pack / "annotations.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["items"][0]["image_id"] = 2
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="identities disagree"):
        read_sources(original_pack, expected_count=2)


def test_tool_templates_present_and_no_network_dependencies():
    markup = (ASSETS / "annotation.html").read_text(encoding="utf-8")
    script = (ASSETS / "annotation.js").read_text(encoding="utf-8")
    assert markup.count("__ANNOTATION_TEMPLATE_JSON__") == 1
    assert 'src="annotation.js"' in markup
    assert "fetch(" not in script and "XMLHttpRequest" not in script and "localStorage" not in script
    assert (ROOT / "docs/V4_ANNOTATION_SCHEMA.md").is_file()
