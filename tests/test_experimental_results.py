"""Protect source provenance and the validation/test split of academic results."""

import hashlib
import json

import pandas as pd
import pytest
from PIL import Image

from scripts.import_final_archive import safe_member
from src.model_performance import (
    ROOT, RESULTS_DIR, MODEL_COMPARISON, FINAL_TEST_V2, VALIDATION_TEST,
    BY_CLASS, VALIDATION_BY_CLASS, COMPARISON_FIGURE, training_history,
)


def test_archive_payloads_and_original_model_still_match_manifest():
    manifest = json.loads((ROOT / "docs/final_import_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 29
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        assert path.stat().st_size == entry["size_bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    original = manifest["original_model"]
    for name in (original["path"], original["backup"], "models/best_v1.pt"):
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == original["sha256"]


def test_validation_results_come_from_three_model_csv_without_rounding():
    source = pd.read_csv(RESULTS_DIR / "comparaison_V1_V2_V3.csv")
    assert MODEL_COMPARISON["Version"].tolist() == ["V1", "V2", "V3"]
    assert MODEL_COMPARISON["Input size"].tolist() == [416, 640, 640]
    for metric in ("Precision", "Recall", "mAP50", "mAP50-95"):
        assert MODEL_COMPARISON[f"{metric} (%)"].tolist() == pytest.approx(source[metric] * 100)
    assert MODEL_COMPARISON["CPU Colab (ms)"].tolist() == pytest.approx(source["Inference_CPU_ms"])
    for _, row in MODEL_COMPARISON.iterrows():
        assert row["Size (MB)"] == pytest.approx((ROOT / f"models/best_{row['Version'].lower()}.pt").stat().st_size / 1e6)


def test_test_metrics_are_v2_only_and_missing_class_metric_is_not_invented():
    source = pd.read_csv(RESULTS_DIR / "resultats_finaux_test_V2.csv").iloc[0]
    assert FINAL_TEST_V2["Version"] == "V2"
    assert (FINAL_TEST_V2["images"], FINAL_TEST_V2["instances"]) == (82, 345)
    assert FINAL_TEST_V2["mAP50 (%)"] == pytest.approx(source["mAP50"] * 100)
    assert FINAL_TEST_V2["CPU Colab (ms)"] == pytest.approx(source["Inference_CPU_ms"])
    assert BY_CLASS.columns.tolist() == ["Class", "Precision (%)", "Recall (%)", "AP50 (%)"]
    assert BY_CLASS["AP50 (%)"].tolist() == [89.8, 84.3, 84.8]
    assert len(VALIDATION_BY_CLASS) == 9
    assert "AP50-95 (%)" in VALIDATION_BY_CLASS
    v2 = MODEL_COMPARISON.set_index("Version").loc["V2"]
    assert VALIDATION_TEST["Validation (%)"].tolist() == pytest.approx([v2[f"{m} (%)"] for m in VALIDATION_TEST["Metric"]])
    assert VALIDATION_TEST["Test (%)"].tolist() == pytest.approx([FINAL_TEST_V2[f"{m} (%)"] for m in VALIDATION_TEST["Metric"]])


@pytest.mark.parametrize("version", ["V1", "V2", "V3"])
def test_training_history_is_authentic_complete_and_safe_to_modify_in_ui(version):
    source = pd.read_csv(RESULTS_DIR / version / "results.csv")
    actual = training_history(version)
    pd.testing.assert_frame_equal(source, actual)
    assert actual["epoch"].tolist() == list(range(1, 51))
    actual.loc[0, "epoch"] = -1
    assert training_history(version).loc[0, "epoch"] == 1


@pytest.mark.parametrize("name", ["../unsafe", "/models/best.pt", "results/../../unsafe", "C:/unsafe", "results\\unsafe", "unexpected/file"])
def test_importer_rejects_unsafe_archive_paths(name):
    with pytest.raises(ValueError):
        safe_member(name)


def test_comparison_figure_is_real_local_png_with_source_provenance():
    with Image.open(COMPARISON_FIGURE) as figure:
        assert figure.format == "PNG"
        assert figure.width > 1000 and figure.height > 700
        assert figure.info["Source"].endswith("comparaison_V1_V2_V3.csv")
