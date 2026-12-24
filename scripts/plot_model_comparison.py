"""Recreate the missing comparison figure from the three-model source CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.model_performance import COMPARISON_FIGURE, COMPARISON_SOURCE, model_comparison


def plot_comparison(destination: Path = COMPARISON_FIGURE) -> Path:
    frame = model_comparison()
    colors = ["#64748B", "#2563EB", "#0F766E"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    x = np.arange(4)
    width = 0.25
    metrics = ["Precision (%)", "Recall (%)", "mAP50 (%)", "mAP50-95 (%)"]
    for i, row in frame.iterrows():
        bars = axes[0, 0].bar(x + (i - 1) * width, [row[m] for m in metrics], width,
                               label=row["Version"], color=colors[i])
        axes[0, 0].bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    axes[0, 0].set(xticks=x, xticklabels=["Precision", "Recall", "mAP50", "mAP50-95"],
                   ylim=(0, 108), ylabel="%", title="Validation — 114 images / 286 instances")
    axes[0, 0].legend(frame["Version"], loc="lower left", ncol=3, frameon=False)
    panels = [(axes[0, 1], "CPU Colab (ms)", "CPU inference — Colab", "ms", "%.2f"),
              (axes[1, 0], "Inference FPS Colab", "Inference throughput — Colab", "FPS", "%.2f"),
              (axes[1, 1], "Size (MB)", "Checkpoint size — decimal MB", "MB", "%.2f")]
    labels = [f"{r['Version']}\n{r['Architecture']} · {r['Input size']} px" for _, r in frame.iterrows()]
    for ax, column, title, unit, fmt in panels:
        bars = ax.bar(labels, frame[column], color=colors, width=0.55)
        ax.bar_label(bars, fmt=fmt, padding=4)
        ax.set(title=title, ylabel=unit, ylim=(0, frame[column].max() * 1.22))
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.16)
    fig.suptitle("SafeVision AI — V1 / V2 / V3 experimental comparison", fontsize=16, fontweight="bold")
    fig.supxlabel("Source: comparaison_V1_V2_V3.csv · Validation results and archived Colab CPU timing; not a local benchmark", fontsize=9)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180, facecolor="white", metadata={"Source": COMPARISON_SOURCE.relative_to(ROOT).as_posix(),
                                                               "Software": "Matplotlib; scripts/plot_model_comparison.py"})
    plt.close(fig)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=COMPARISON_FIGURE)
    print(plot_comparison(parser.parse_args().output))
