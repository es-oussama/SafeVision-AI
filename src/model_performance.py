"""Authentic archived Colab results, kept separate from local measurements.

CSV files under ``models/experiments/final/results`` are byte-preserved archive
payloads. Public tables express detection metrics as percentages without rounding
the source precision. CPU timings and FPS in this module are Colab measurements.
No validation/test evaluation is run when importing this module.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ROOT = ROOT / "models/experiments/final"
RESULTS_DIR = EXPERIMENT_ROOT / "results"
COMPARISON_SOURCE = RESULTS_DIR / "comparaison_V1_V2_V3.csv"
CLASS_COMPARISON_SOURCE = RESULTS_DIR / "comparaison_par_classe.csv"
FINAL_TEST_SOURCE = RESULTS_DIR / "resultats_finaux_test_V2.csv"
SUPPLIED_CONTEXT_SOURCE = EXPERIMENT_ROOT / "supplied_context.json"
COMPARISON_FIGURE = EXPERIMENT_ROOT / "derived/comparaison_performances.png"
METRICS = ("Precision", "Recall", "mAP50", "mAP50-95")
VERSIONS = ("V1", "V2", "V3")
CLASSES = ("Hardhat", "Person", "Safety Vest")


def _csv(path: Path, required: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError(f"Incomplete experimental CSV: {path.name}")
    for column in required - {"Modele", "Classe"}:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if frame[column].isna().any():
            raise ValueError(f"Missing experimental metric: {path.name} / {column}")
    return frame


def model_comparison() -> pd.DataFrame:
    """Validation percentages and archived Colab CPU measurements.

    Columns: Version, Model, Architecture, Input size, Precision (%), Recall (%),
    mAP50 (%), mAP50-95 (%), CPU Colab (ms), Inference FPS Colab, Size (MB).
    Size uses decimal MB (1 MB = 1,000,000 bytes), not MiB.
    """
    source = _csv(COMPARISON_SOURCE, {"Modele", *METRICS, "Inference_CPU_ms", "FPS", "Taille_Mo"})
    frame = source.rename(columns={"Modele": "Model", "Inference_CPU_ms": "CPU Colab (ms)",
                                   "FPS": "Inference FPS Colab", "Taille_Mo": "Size (MB)"})
    for metric in METRICS:
        frame[f"{metric} (%)"] = frame.pop(metric) * 100
    frame.insert(0, "Version", frame["Model"].str.extract(r"^(V[123])\b", expand=False))
    frame.insert(2, "Architecture", frame["Model"].str.extract(r"(YOLOv8[ns])", expand=False))
    frame.insert(3, "Input size", frame["Model"].str.extract(r"(\d+)$", expand=False).astype(int))
    if list(frame["Version"]) != list(VERSIONS):
        raise ValueError("Expected the three ordered validation experiments V1, V2, V3")
    return frame[["Version", "Model", "Architecture", "Input size", *[f"{m} (%)" for m in METRICS],
                  "CPU Colab (ms)", "Inference FPS Colab", "Size (MB)"]]


def per_class_validation() -> pd.DataFrame:
    """Nine validation rows (three classes for each version), never test rows."""
    source = _csv(CLASS_COMPARISON_SOURCE, {"Modele", "Classe", "Precision", "Recall", "AP50", "AP50-95"})
    frame = source.rename(columns={"Modele": "Model", "Classe": "Class"})
    frame.insert(0, "Version", frame["Model"].str.extract(r"^(V[123])\b", expand=False))
    for metric in ("Precision", "Recall", "AP50", "AP50-95"):
        frame[f"{metric} (%)"] = frame.pop(metric) * 100
    if len(frame) != 9 or any(set(g["Class"]) != set(CLASSES) for _, g in frame.groupby("Version")):
        raise ValueError("Expected all nine validation model/class combinations")
    return frame


MODEL_COMPARISON = model_comparison()
validation_per_class = per_class_validation()
VALIDATION_BY_CLASS = validation_per_class

_supplied = json.loads(SUPPLIED_CONTEXT_SOURCE.read_text(encoding="utf-8"))
VALIDATION_DATASET = dict(_supplied["validation_dataset"])
TEST_DATASET = dict(_supplied["test_dataset"])
_final_csv = _csv(FINAL_TEST_SOURCE, {"Modele", *METRICS, "Inference_CPU_ms"})
if len(_final_csv) != 1:
    raise ValueError("Expected one final V2 test evaluation")
_final_row = _final_csv.iloc[0]
FINAL_TEST_V2 = {f"{metric} (%)": float(_final_row[metric]) * 100 for metric in METRICS}
FINAL_TEST_V2.update({"Model": str(_final_row["Modele"]), "Version": "V2",
                      "CPU Colab (ms)": float(_final_row["Inference_CPU_ms"]),
                      "images": TEST_DATASET["images"], "instances": TEST_DATASET["instances"],
                      "source": FINAL_TEST_SOURCE.relative_to(ROOT).as_posix(), "split": "test"})

# Compatibility exports used by the existing dashboard. Both columns refer to
# V2. BY_CLASS is the final test table supplied by the user, not validation CSV.
_v2 = MODEL_COMPARISON.set_index("Version").loc["V2"]
VALIDATION_TEST = pd.DataFrame({"Metric": list(METRICS),
    "Validation (%)": [float(_v2[f"{metric} (%)"]) for metric in METRICS],
    "Test (%)": [FINAL_TEST_V2[f"{metric} (%)"] for metric in METRICS]})
BY_CLASS = pd.DataFrame(_supplied["final_test_v2_by_class"])
FINAL_TEST_V2_BY_CLASS = BY_CLASS
FINAL_TEST_BY_CLASS_SOURCE = _supplied["provenance"]

FINAL_TEST_ARTIFACTS = {path.stem: path for path in sorted((RESULTS_DIR / "Final_Test_V2").glob("*")) if path.is_file()}
TRAINING_ARTIFACTS = {version: {"args": RESULTS_DIR / version / "args.yaml",
                                "history": RESULTS_DIR / version / "results.csv",
                                "figure": RESULTS_DIR / version / "results.png"}
                      for version in VERSIONS}
V4_RESULTS = ROOT / 'outputs/v4-comparison-20261215/intake-complete/results'
if (V4_RESULTS / 'results.csv').is_file():
    TRAINING_ARTIFACTS['V4'] = {'args': V4_RESULTS / 'args.yaml',
                                'history': V4_RESULTS / 'results.csv',
                                'figure': V4_RESULTS / 'results.png'}


@lru_cache(maxsize=4)
def _training_history(version: str) -> pd.DataFrame:
    if version not in TRAINING_ARTIFACTS:
        raise ValueError(f"Unknown experiment version: {version}")
    return _csv(TRAINING_ARTIFACTS[version]["history"],
                {"epoch", "train/box_loss", "train/cls_loss", "train/dfl_loss", "val/box_loss",
                 "val/cls_loss", "val/dfl_loss", "metrics/precision(B)", "metrics/recall(B)",
                 "metrics/mAP50(B)", "metrics/mAP50-95(B)"})


def training_history(version: str) -> pd.DataFrame:
    """A copy of archived per-epoch data, distinct from final evaluation."""
    return _training_history(version).copy(deep=True)


def industrial_comparison() -> pd.DataFrame:
    """Colab illustration checks only; these counts are not accuracy metrics."""
    return pd.read_csv(RESULTS_DIR / "comparaison_images_industrielles.csv")
