"""Analyze committed video-confidence results without Torch, decoding or inference.

Count changes and no-person sequences describe observations, not precision,
recall, missing real people, identity continuity, or ground-truth accuracy.
Timing anomalies are retained and located, without claiming their cause.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo


ANALYSIS_VERSION = "video_observation_stability_v2_unfiltered_forward_and_stage_timings"
MODE_LABELS = {"fast": "V1 · Fast · 416 px", "balanced": "V2 · Balanced · 640 px", "detailed": "V3 · Detailed · 640 px"}
MODES = ("fast", "balanced", "detailed")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def _write_csv(path, rows, columns):
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _percentile(values, probability=.95):
    values = sorted(values)
    point = (len(values) - 1) * probability
    lower, upper = math.floor(point), math.ceil(point)
    return values[lower] + (values[upper] - values[lower]) * (point - lower)


def observation_sequences(frames, predicate, source_duration):
    """Bound runs by the next analyzed timestamp, or verified video end.

    These are runs of analyzed observations; with sampling they do not establish
    what happened in unobserved frames. They are never a false-negative label.
    """
    result, first = [], None
    for index in range(len(frames) + 1):
        matches = index < len(frames) and predicate(frames[index])
        if matches and first is None:
            first = index
        if not matches and first is not None:
            start, last = frames[first], frames[index - 1]
            end_seconds = frames[index]["timestamp_seconds"] if index < len(frames) else source_duration
            result.append({"first_frame_index": start["frame_index"], "last_frame_index": last["frame_index"],
                "analyzed_observations": index - first, "start_source_seconds": start["timestamp_seconds"],
                "end_source_seconds_exclusive": end_seconds,
                "source_duration_seconds": max(0., end_seconds - start["timestamp_seconds"])})
            first = None
    return result


def stage_timing_anomalies(payload, absolute_seconds=30., source_multiple=5.):
    """Flag long wall-clock stage timers, separately from network forwards.

    These explicit descriptive thresholds cannot establish suspension, CPU
    contention, an encoder issue, or another cause. Aggregate timers can overlap
    their component timers and are labelled so they must not be summed.
    """
    video, job = payload["video"], payload["job"]
    source_seconds = video["durations"]["source_video_seconds"]
    stages = ("source_probe_seconds", "opencv_decode_seconds", "association_seconds_total",
        "standard_annotation_seconds", "tracking_seconds_total", "tracked_annotation_seconds",
        "render_seconds_total", "intermediate_write_seconds", "final_encoding_seconds",
        "encoding_seconds_total", "output_validation_seconds", "publish_seconds")
    anomalies = []
    for stage in stages:
        seconds = video.get("timing_metrics", {}).get(stage)
        if seconds is None:
            continue
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid stage timer {stage}: {job['job_id']}")
        absolute = seconds > absolute_seconds
        ratio = seconds / source_seconds if source_seconds > 0 else None
        relative = ratio is not None and ratio > source_multiple
        if absolute or relative:
            anomalies.append({"job_id": job["job_id"], "mode": job["mode"], "confidence": job["confidence"],
                "stage": stage, "stage_wall_seconds_raw": seconds,
                "source_video_seconds": source_seconds, "stage_to_source_duration_ratio": ratio,
                "absolute_threshold_seconds": absolute_seconds, "source_duration_multiple_threshold": source_multiple,
                "above_absolute_threshold": absolute, "above_source_duration_multiple": relative,
                "is_aggregate_timer": stage in ("encoding_seconds_total", "render_seconds_total"),
                "frame_index": None, "timestamp_source_seconds": None,
                "location_scope": "whole-job stage timer; per-frame stage timestamps were not recorded",
                "job_wall_seconds_raw": video["elapsed_seconds_including_encoding"],
                "python_process_cpu_seconds_raw": payload.get("process_cpu_seconds"),
                "cpu_scope": "Python/native threads only; external FFmpeg child CPU is excluded, so CPU/wall differences do not diagnose waiting",
                "network_max_ms_raw": max(frame["inference_ms"] for frame in video["frames"]),
                "cause": "not_established", "excluded_from_raw_statistics": False})
    return anomalies


def analyze_job(payload, anomaly_ms=5000., stage_seconds=30., stage_source_multiple=5.):
    planned, video = payload["job"], payload["video"]
    frames = video["frames"]
    if not frames:
        raise ValueError(f"No analyzed frame records: {planned['job_id']}")
    if any(right["timestamp_seconds"] <= left["timestamp_seconds"] for left, right in zip(frames, frames[1:])):
        raise ValueError(f"Non-increasing source timestamps: {planned['job_id']}")
    network = [float(frame["inference_ms"]) for frame in frames]
    if any(not math.isfinite(value) or value < 0 for value in network):
        raise ValueError(f"Invalid network measurement: {planned['job_id']}")
    duration = video["durations"]["source_video_seconds"]
    no_person = observation_sequences(frames, lambda frame: frame["people"] == 0, duration)
    ppe_no_person = observation_sequences(frames,
        lambda frame: frame["people"] == 0 and frame["hardhats"] + frame["vests"] > 0, duration)
    people = [frame["people"] for frame in frames]
    unassigned = [frame["unassigned_equipment"] for frame in frames]
    changes = sum(left != right for left, right in zip(people, people[1:]))
    stage_anomalies = stage_timing_anomalies(payload, stage_seconds, stage_source_multiple)
    row = {"job_id": planned["job_id"], "order": planned["order"], "mode": planned["mode"], "confidence": planned["confidence"],
        "analyzed_frames": len(frames), "source_video_seconds": duration,
        "no_person_frames": sum(value == 0 for value in people),
        "no_person_with_ppe_frames": sum(frame["people"] == 0 and frame["hardhats"] + frame["vests"] > 0 for frame in frames),
        "person_count_change_transitions": changes, "person_count_change_fraction": changes / (len(people) - 1) if len(people) > 1 else None,
        "person_count_total_variation": sum(abs(left - right) for left, right in zip(people, people[1:])),
        "person_count_mean": statistics.mean(people), "person_count_min": min(people), "person_count_max": max(people),
        "no_person_sequence_count": len(no_person),
        "longest_no_person_sequence_observations": max((item["analyzed_observations"] for item in no_person), default=0),
        "longest_no_person_sequence_source_seconds": max((item["source_duration_seconds"] for item in no_person), default=0.),
        "no_person_with_ppe_sequence_count": len(ppe_no_person),
        "longest_no_person_with_ppe_source_seconds": max((item["source_duration_seconds"] for item in ppe_no_person), default=0.),
        "unassigned_equipment_observations": sum(unassigned), "unassigned_nonzero_frames": sum(value > 0 for value in unassigned),
        "unassigned_mean_per_analyzed_frame": statistics.mean(unassigned), "unassigned_max_per_analyzed_frame": max(unassigned),
        "network_mean_ms_raw": statistics.mean(network), "network_median_ms_raw": statistics.median(network),
        "network_p95_ms_raw": _percentile(network), "network_max_ms_raw": max(network),
        "network_anomalies_above_threshold": sum(value > anomaly_ms for value in network),
        "anomaly_threshold_ms": anomaly_ms, "raw_wall_seconds": video["elapsed_seconds_including_encoding"],
        "raw_processing_fps": video["processing_fps"], "raw_process_cpu_seconds": payload.get("process_cpu_seconds"),
        "stage_anomaly_present": bool(stage_anomalies), "stage_anomaly_count": len(stage_anomalies),
        "stage_absolute_threshold_seconds": stage_seconds, "stage_source_duration_multiple_threshold": stage_source_multiple,
        "raw_final_encoding_seconds": video.get("timing_metrics", {}).get("final_encoding_seconds"),
        "raw_encoding_seconds_total": video.get("timing_metrics", {}).get("encoding_seconds_total"),
        "raw_analysis_seconds_total": video.get("timing_metrics", {}).get("analysis_seconds_total")}
    anomalies = [{"job_id": planned["job_id"], "mode": planned["mode"], "confidence": planned["confidence"],
        "frame_index": frame["frame_index"], "timestamp_source_seconds": frame["timestamp_seconds"],
        "network_inference_ms_raw": frame["inference_ms"], "detector_ms_raw": frame["detector_ms"],
        "analysis_ms_raw": frame["total_ms"], "people_detected": frame["people"], "hardhats_detected": frame["hardhats"],
        "vests_detected": frame["vests"], "unassigned_equipment": frame["unassigned_equipment"],
        "cause": "not_established", "excluded_from_raw_statistics": False}
        for frame in frames if frame["inference_ms"] > anomaly_ms]
    return {"metrics": row, "no_person_sequences": no_person, "no_person_with_ppe_sequences": ppe_no_person,
            "timing_anomalies": anomalies, "stage_timing_anomalies": stage_anomalies}


def plot_temporal_counts(benchmark, completed, confidences, generated_at):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    folder = benchmark / "plots" / "stability"
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    saved = []
    for confidence in confidences:
        selected = {job["job"]["mode"]: job for job in completed if abs(job["job"]["confidence"] - confidence) < 1e-9}
        if set(selected) != set(MODES):
            raise ValueError(f"Three completed modes required for temporal plot confidence {confidence:.2f}")
        figure, axes = plt.subplots(2, 3, figsize=(16, 7.5), sharex="col", sharey="row", layout="constrained")
        for column, mode in enumerate(MODES):
            frames = selected[mode]["video"]["frames"]
            times = [frame["timestamp_seconds"] for frame in frames] + [selected[mode]["video"]["durations"]["source_video_seconds"]]
            axes[0, column].step(times, [frame["people"] for frame in frames] + [frames[-1]["people"]], where="post", color="#2563EB", linewidth=1.4)
            axes[1, column].step(times, [frame["unassigned_equipment"] for frame in frames] + [frames[-1]["unassigned_equipment"]], where="post", color="#B45309", linewidth=1.4)
            axes[0, column].set_title(MODE_LABELS[mode])
            axes[1, column].set_xlabel("Temps source (s)")
            for row in (0, 1):
                axes[row, column].set_ylim(bottom=0)
                axes[row, column].yaxis.set_major_locator(MaxNLocator(integer=True))
                axes[row, column].grid(alpha=.2)
        axes[0, 0].set_ylabel("Personnes détectées / frame")
        axes[1, 0].set_ylabel("EPI non associés / frame")
        parameters = next(iter(selected.values()))["video"]["parameters"]
        figure.suptitle(f"Observations temporelles · confiance {confidence:.2f} · IoU {parameters['nms_iou']:g} · N={parameters['every_n']} · " +
                       ("suivi activé" if parameters.get("tracking", False) else "suivi désactivé"), fontsize=14)
        figure.supxlabel("Variations observées, sans vérité terrain : ni précision/rappel ni preuve de personnes manquées", fontsize=9)
        for extension in ("png", "svg"):
            path = folder / f"temporal_counts_conf_{confidence:.2f}.{extension}"
            figure.savefig(path, dpi=175, facecolor="white")
            saved.append(path.relative_to(benchmark).as_posix())
        plt.close(figure)
    _write_json(folder / "manifest.json", {"generated_at": generated_at, "confidence_thresholds": confidences,
        "source": "unmodified committed per-frame counts and source timestamps", "files": saved})
    return saved


def run(benchmark, *, anomaly_ms=5000., stage_seconds=30., stage_source_multiple=5., confidences=(.25, .15), no_plots=False):
    benchmark = Path(benchmark).resolve()
    manifest = _read_json(benchmark / "manifest.json")
    completed, hashes, missing = [], {}, []
    for planned in manifest["jobs"]:
        relative = Path("jobs") / planned["job_id"] / "completed.json"
        path = benchmark / relative
        if not path.exists():
            missing.append(planned["job_id"])
            continue
        payload = _read_json(path)
        if payload.get("status") != "completed" or payload["job"] != planned or payload["config_sha256"] != manifest["config_sha256"]:
            raise ValueError(f"Invalid committed job: {planned['job_id']}")
        completed.append(payload)
        hashes[relative.as_posix()] = _sha256(path)
    if missing:
        raise ValueError(f"Analysis deferred: {len(completed)}/{len(manifest['jobs'])} jobs completed; wait for every planned job. No plots generated.")
    generated_at = datetime.now(ZoneInfo("Africa/Casablanca")).isoformat()
    analyses = [analyze_job(payload, anomaly_ms, stage_seconds, stage_source_multiple) for payload in completed]
    metrics = [item["metrics"] for item in analyses]
    anomalies = [anomaly for item in analyses for anomaly in item["timing_anomalies"]]
    stage_anomalies = [anomaly for item in analyses for anomaly in item["stage_timing_anomalies"]]
    output = benchmark / "stability"
    output.mkdir(exist_ok=True)
    _write_csv(output / "metrics.csv", metrics, list(metrics[0]))
    anomaly_columns = ["job_id", "mode", "confidence", "frame_index", "timestamp_source_seconds", "network_inference_ms_raw",
        "detector_ms_raw", "analysis_ms_raw", "people_detected", "hardhats_detected", "vests_detected", "unassigned_equipment",
        "cause", "excluded_from_raw_statistics"]
    _write_csv(output / "timing_anomalies.csv", anomalies, anomaly_columns)
    stage_columns = ["job_id", "mode", "confidence", "stage", "stage_wall_seconds_raw", "source_video_seconds",
        "stage_to_source_duration_ratio", "absolute_threshold_seconds", "source_duration_multiple_threshold",
        "above_absolute_threshold", "above_source_duration_multiple", "is_aggregate_timer", "frame_index",
        "timestamp_source_seconds", "location_scope", "job_wall_seconds_raw", "python_process_cpu_seconds_raw",
        "cpu_scope", "network_max_ms_raw", "cause", "excluded_from_raw_statistics"]
    _write_csv(output / "stage_timing_anomalies.csv", stage_anomalies, stage_columns)
    common = {"analysis_version": ANALYSIS_VERSION, "generated_at": generated_at,
        "benchmark_config_sha256": manifest["config_sha256"], "source_job_sha256": hashes,
        "raw_input_files_modified": False, "outliers_removed": False,
        "scope": "observed count changes and no-person runs, NOT accuracy, precision, recall, MOTA, identity stability or verified missed people",
        "limitations": "No-person observations may be correct. PPE can exist without a person. Counts can vary with actual scene content, occlusion or detections. A no-person run is not ground truth of a missed worker. Timings remain raw, including identified anomalies; their cause is not established. Reruns belong in a separate campaign, never substituted silently."}
    _write_json(output / "metrics.json", {**common, "jobs": analyses})
    _write_json(output / "timing_anomalies.json", {**common, "threshold_ms": anomaly_ms, "comparison": "strictly_greater_than",
        "anomaly_count": len(anomalies), "anomalies": anomalies,
        "raw_job_statistics": [{key: row[key] for key in ("job_id", "mode", "confidence", "network_mean_ms_raw",
            "network_median_ms_raw", "network_p95_ms_raw", "network_max_ms_raw", "network_anomalies_above_threshold")} for row in metrics]})
    _write_json(output / "stage_timing_anomalies.json", {**common,
        "rule": "stage wall seconds strictly above the absolute threshold OR strictly above the source duration multiplied by the relative threshold",
        "absolute_threshold_seconds": stage_seconds, "source_duration_multiple_threshold": stage_source_multiple,
        "stage_anomaly_count": len(stage_anomalies),
        "jobs_with_stage_anomalies": sum(row["stage_anomaly_present"] for row in metrics),
        "anomalies": stage_anomalies,
        "interpretation": "Descriptive long-duration stage flags, separate from network-forward anomalies. Correlated aggregate and component timers may both be flagged; never sum them. No cause is established; source/user information does not prove suspension or contention."})
    lines = ["SafeVision AI — anomalies de mesure conservées intégralement", f"Analyse : {generated_at}",
        f"Seuil : forward strictement supérieur à {anomaly_ms:g} ms", f"Nombre : {len(anomalies)}", "",
        "Aucune valeur n'a été retirée des statistiques brutes. Aucune cause n'est établie.",
        "Une répétition séparée peut compléter la campagne, sans remplacer ses mesures initiales.", ""]
    for row in metrics:
        lines.append(f"{row['job_id']} : médiane {row['network_median_ms_raw']:.3f} ms ; P95 {row['network_p95_ms_raw']:.3f} ms ; maximum {row['network_max_ms_raw']:.3f} ms")
    for anomaly in anomalies:
        lines.append(f"ANOMALIE {anomaly['job_id']} : frame {anomaly['frame_index']}, temps source {anomaly['timestamp_source_seconds']:.6f} s, réseau {anomaly['network_inference_ms_raw']:.3f} ms ; cause non établie")
    lines.extend(["", "Anomalies d'étapes (distinctes des forwards réseau)",
        f"Règle descriptive : étape > {stage_seconds:g} s OU > {stage_source_multiple:g} fois la durée source.",
        f"Nombre de drapeaux : {len(stage_anomalies)} ; jobs concernés : {sum(row['stage_anomaly_present'] for row in metrics)}.",
        "Un timer agrégé peut recouvrir un timer composant ; ne pas additionner ces drapeaux.",
        "Ces timers ne localisent aucune frame et ne prouvent ni veille ni contention. Cause non établie.",
        "Le temps CPU du processus Python exclut les processus FFmpeg enfants."])
    for anomaly in stage_anomalies:
        lines.append(f"ÉTAPE {anomaly['job_id']} : {anomaly['stage']} = {anomaly['stage_wall_seconds_raw']:.6f} s "
                     f"({anomaly['stage_to_source_duration_ratio']:.3f} fois la durée source) ; "
                     f"maximum forward {anomaly['network_max_ms_raw']:.3f} ms ; cause non établie")
    (output / "timing_anomalies.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plots = [] if no_plots else plot_temporal_counts(benchmark, completed, confidences, generated_at)
    _write_json(output / "manifest.json", {**common, "expected_jobs": len(manifest["jobs"]), "analyzed_jobs": len(completed),
        "plots": plots, "files": ["metrics.csv", "metrics.json", "timing_anomalies.csv", "timing_anomalies.json", "timing_anomalies.txt",
                                   "stage_timing_anomalies.csv", "stage_timing_anomalies.json"]})
    return {"jobs_analyzed": len(completed), "timing_anomalies": len(anomalies),
            "stage_timing_anomalies": len(stage_anomalies), "output": str(output), "plots": plots}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--anomaly-ms", type=float, default=5000.)
    parser.add_argument("--stage-seconds", type=float, default=30., help="Flag stages longer than this OR the source-duration multiple")
    parser.add_argument("--stage-source-multiple", type=float, default=5.)
    parser.add_argument("--confidences", type=float, nargs="+", default=[.25, .15])
    parser.add_argument("--no-plots", action="store_true", help="Produce tabular/JSON timing and observation reports only")
    args = parser.parse_args()
    if not math.isfinite(args.anomaly_ms) or args.anomaly_ms <= 0:
        parser.error("--anomaly-ms must be finite and positive")
    if any(not math.isfinite(value) or value <= 0 for value in (args.stage_seconds, args.stage_source_multiple)):
        parser.error("Stage thresholds must be finite and positive")
    if any(not math.isfinite(value) or not 0 < value <= 1 for value in args.confidences):
        parser.error("Confidence values must be finite and in (0, 1]")
    print(json.dumps(run(args.benchmark, anomaly_ms=args.anomaly_ms, stage_seconds=args.stage_seconds,
        stage_source_multiple=args.stage_source_multiple, confidences=args.confidences, no_plots=args.no_plots), indent=2))


if __name__ == "__main__":
    main()
