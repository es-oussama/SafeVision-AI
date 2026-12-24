"""Plot recorded before/after video observations; no inference or decoding.

Complete FPS includes raw-trace fingerprint/JSONL instrumentation. Counts are
repeated observations, not precision, recall or verified unique workers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_video_confidence import atomic_json, fingerprint, now, sha256
from scripts.evaluate_video_tracking import write_csv

VERSION = "final_three_video_before_after_plots_v1"
FIELDS = ["mode", "input_size", "confidence", "nms_iou", "tracking", "every_n", "actual_threads", "verified_frames",
    "frames_written", "frames_analyzed", "source_sha256", "model_sha256", "wall_seconds", "processing_fps",
    "network_mean_ms", "network_total_seconds", "decode_seconds", "association_seconds", "tracking_seconds",
    "render_seconds", "encoding_seconds_total", "output_validation_seconds", "instrumentation_capture_seconds",
    "process_cpu_seconds", "sampled_peak_rss_bytes", "mean_process_cpu_percent",
    "source_video_seconds", "output_video_seconds", "duration_error_seconds", "source_audio_streams", "output_audio_streams",
    "person_observations", "hardhat_observations", "safety_vest_observations", "unassigned_equipment_observations",
    "compliant_person_observations", "review_person_observations", "observed_track_fragments", "review_event_count"]


def load_campaign(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    progress = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (progress["status"] != "completed" or progress["completed"] != 3
            or fingerprint(manifest["config"]) != manifest["config_sha256"]
            or progress["config_sha256"] != manifest["config_sha256"]):
        raise ValueError("Wait for all three committed jobs of an intact campaign")
    jobs = []
    for planned in manifest["jobs"]:
        path = folder / "jobs" / planned["job_id"] / "completed.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["status"] != "completed" or payload["job"] != planned or payload["config_sha256"] != manifest["config_sha256"]:
            raise ValueError("Completed job does not match its source campaign")
        jobs.append((payload, sha256(path)))
    if len(jobs) != 3:
        raise ValueError("Expected exactly three source videos per campaign")
    return manifest, jobs


def plot_groups(rows, phases, keys, destination, title, disclaimer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sources = list(dict.fromkeys(row["source_name"] for row in rows))
    columns = min(3, len(keys))
    nrows = (len(keys) + columns - 1) // columns
    figure, axes = plt.subplots(nrows, columns, figsize=(5.4 * columns, 4.1 * nrows),
                                squeeze=False, layout="constrained")
    colors = ("#64748B", "#0F766E")
    for ax, (field, label, unit) in zip(axes.flat, keys):
        for phase_index, (phase, legend) in enumerate(phases):
            selected = {row["source_name"]: row for row in rows if row["phase"] == phase}
            values = [selected[source][field] for source in sources]
            positions = [index + (phase_index - .5) * .36 for index in range(len(sources))]
            bars = ax.bar(positions, values, width=.34, label=legend, color=colors[phase_index])
            ax.bar_label(bars, labels=[f"{value:.2f}" if isinstance(value, float) else str(value) for value in values],
                         padding=3, fontsize=8)
        ax.set_xticks(range(len(sources)), [name.replace("istockphoto-1165368204-640_adpp_is.mp4", "iStock").replace(".mp4", "") for name in sources])
        ax.set(title=label, ylabel=unit)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=.18)
    axes[0, 0].legend(fontsize=9)
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    figure.suptitle(title, fontsize=15)
    figure.supxlabel(disclaimer, fontsize=9)
    saved = []
    for extension in ("png", "svg"):
        path = destination.with_suffix("." + extension)
        figure.savefig(path, dpi=170, facecolor="white")
        saved.append(path.name)
    plt.close(figure)
    return saved


def run(args):
    if args.output.exists():
        raise FileExistsError("Choose a new comparison-plots directory; raw results are never overwritten")
    baseline_manifest, baseline = load_campaign(args.baseline)
    after_manifest, after = load_campaign(args.after)
    for key in ("sources", "model", "parameters"):
        if baseline_manifest["config"][key] != after_manifest["config"][key]:
            raise ValueError(f"Before/after sources/model/settings differ: {key}")
    rows, provenance = [], []
    for phase, jobs in (("baseline", baseline), ("after", after)):
        for payload, completed_sha in jobs:
            row = {"phase": phase, "source_name": payload["job"]["source"]["file_name"],
                   **{field: payload["summary"].get(field) for field in FIELDS}}
            if row["processing_fps"] != row["frames_written"] / row["wall_seconds"]:
                raise ValueError("Complete FPS does not match written frames / measured wall duration")
            rows.append(row)
            provenance.append({"phase": phase, "job_id": payload["job"]["job_id"], "completed_json_sha256": completed_sha,
                "raw_trace_sha256": payload["artifacts"]["raw-predictions.jsonl"]["sha256"],
                "same_source_pixels_and_timestamps_as_baseline": payload.get("comparison", {}).get("same_source_pixels_and_timestamps"),
                "exact_predictions_equal_to_baseline": payload.get("comparison", {}).get("exact_thresholded_predictions_equal")})
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "comparison_six_jobs.csv", rows, list(rows[0]))
    atomic_json(args.output / "comparison_six_jobs.json", {"rows": rows, "provenance": provenance})
    phases = (("baseline", "Avant"), ("after", "Après"))
    saved = []
    saved += plot_groups(rows, phases,
        [("processing_fps", "Débit du traitement complet", "Frames écrites / seconde murale"),
         ("wall_seconds", "Temps complet par vidéo", "Secondes"),
         ("network_mean_ms", "Forward réseau moyen", "Millisecondes / frame analysée")],
        args.output / "full_processing", "Trois vidéos · mesures avant/après instrumentées",
        "Temps complets : décodage, analyse, rendu, export, validation et capture SHA/JSONL inclus · chargement et deux warmups exclus")
    saved += plot_groups(rows, phases,
        [("person_observations", "Person détectées cumulées", "Observations répétées"),
         ("hardhat_observations", "Casques détectés cumulés", "Observations répétées"),
         ("safety_vest_observations", "Gilets détectés cumulés", "Observations répétées")],
        args.output / "detection_observations", "Détections au seuil utilisateur · mêmes sources avant/après",
        "Comptes de sorties du modèle, pas précision/rappel ni objets uniques · les durées des trois sources diffèrent")
    saved += plot_groups(rows, phases,
        [("unassigned_equipment_observations", "EPI non associés cumulés", "Observations répétées"),
         ("compliant_person_observations", "Conformes détectés cumulés", "Observations personne/frame"),
         ("review_person_observations", "À vérifier cumulés", "Observations personne/frame")],
        args.output / "association_and_status", "Association et statuts instantanés · observations avant/après",
        "Une association supplémentaire n'est pas une preuve de bonne attribution · valider les boîtes/propriétaires manuellement")
    saved += plot_groups(rows, phases,
        [("decode_seconds", "Décodage OpenCV", "Secondes cumulées"),
         ("network_total_seconds", "Forwards réseau", "Secondes cumulées"),
         ("association_seconds", "Association géométrique", "Secondes cumulées"),
         ("tracking_seconds", "Suivi ByteTrack", "Secondes cumulées"),
         ("render_seconds", "Rendu final", "Secondes cumulées"),
         ("encoding_seconds_total", "Écriture et encodage final", "Secondes cumulées"),
         ("output_validation_seconds", "Validation de l'export", "Secondes cumulées"),
         ("instrumentation_capture_seconds", "Instrumentation SHA/trace JSONL", "Secondes cumulées")],
        args.output / "stage_times", "Temps enregistrés par étape · valeurs brutes",
        "Certains timers sont imbriqués : ne pas les additionner · CPU/charge/encodage peuvent varier entre passages, sans cause établie")
    atomic_json(args.output / "manifest.json", {"version": VERSION, "status": "completed", "created_at": now(),
        "script_sha256": sha256(__file__), "baseline_manifest_sha256": sha256(args.baseline / "manifest.json"),
        "after_manifest_sha256": sha256(args.after / "manifest.json"), "job_provenance": provenance,
        "processing_fps_definition": "frames_written / process_video wall seconds; tracing instrumentation included, model load/warm-ups excluded",
        "scope": "Descriptive paired-source outputs from one pass per phase. No precision, recall, mAP, MOTA, real-identity count, speedup significance or general performance ranking.",
        "raw_inputs_modified": False, "inference_performed": False,
        "files": [{"path": path.name, "sha256": sha256(path)} for path in args.output.iterdir() if path.is_file()]})
    print(json.dumps({"status": "completed", "csv_rows": len(rows), "figures": len(saved), "output": str(args.output)}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "outputs/final-validation-20261210/baseline")
    parser.add_argument("--after", type=Path, default=ROOT / "outputs/final-validation-20261210/after")
    parser.add_argument("--output", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
