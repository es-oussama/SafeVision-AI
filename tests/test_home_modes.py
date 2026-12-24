"""Home must keep final test scores separate from active-engine timings."""

import json

from src.model_registry import PROFILES
from src.ui import home
from src.utils import sha256_file


def _metadata(mode):
    profile = PROFILES[mode]
    return {"mode": mode, "checkpoint": profile.filename, "architecture": profile.architecture,
            "input_size": profile.input_size, "size_bytes": profile.path.stat().st_size,
            "sha256": sha256_file(profile.path)}


def test_home_uses_v2_test_scores_and_explicit_colab_profile_reference(monkeypatch, tmp_path):
    monkeypatch.setattr(home, "ROOT", tmp_path)
    # The old checkpoint benchmark must not be mistaken for a selected mode.
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/local_benchmark.json").write_text('{"network_inference":{"mean_ms":999}}')
    for mode, expected in (("fast", "96,53 ms"), ("balanced", "152,36 ms"), ("detailed", "396,94 ms")):
        rows = home.engine_items("fr", _metadata(mode))
        assert len(rows) == 8
        assert [row[1] for row in rows[:4]] == ["91,86 %", "77,83 %", "86,32 %", "51,82 %"]
        assert all("V2 · Test Colab · 82 images / 345 instances" == row[2] for row in rows[:4])
        assert rows[4][1] == expected and "Colab" in rows[4][0]
        assert rows[5][2].startswith(PROFILES[mode].filename)
        assert rows[7][1] == f"{PROFILES[mode].input_size} × {PROFILES[mode].input_size}"
        assert all(row[1] != "47" for row in rows)
    assert "Colab CPU inference" == home.engine_items("en", _metadata("balanced"))[4][0]


def test_home_local_timing_requires_both_matching_sha_and_input_size(monkeypatch, tmp_path):
    monkeypatch.setattr(home, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    path = tmp_path / "docs/final_benchmark.json"
    active = _metadata("balanced")
    entry = {"model": dict(active), "network_input": [640, 640],
             "network_inference": {"mean_ms": 123.4}, "analysis_throughput_fps": 7.8}

    def write():
        path.write_text(json.dumps({"models": {"balanced": entry}}), encoding="utf-8")
        home._read_benchmark.cache_clear()

    write()
    rows = home.engine_items("en", active)
    assert rows[4][:2] == ("Local CPU network inference", "123.40 ms")
    assert rows[6][:2] == ("Local CPU full throughput", "7.80 FPS")
    entry["model"]["sha256"] = "0" * 64
    write()
    assert home.cpu_reference(active) is None
    assert home.engine_items("en", active)[4][:2] == ("Colab CPU inference", "152.36 ms")
    entry["model"]["sha256"] = active["sha256"]
    entry["network_input"] = [416, 416]
    write()
    assert home.cpu_reference(active) is None
