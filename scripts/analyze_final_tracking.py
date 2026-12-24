"""Describe recorded person-track fragments without inference or decoding.

Uses immutable completed.json and raw-predictions.jsonl from the final video
runner. Observed intervals/gaps are not verified visibility, identity or MOTA.
An optional later --after campaign is compared without changing the baseline.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_video_confidence import atomic_json, fingerprint, now, sha256
from scripts.evaluate_video_tracking import write_csv

VERSION = "final_recorded_track_fragment_analysis_v1"


def load_job(folder, source_name):
    folder = folder.resolve()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    progress = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if progress["status"] != "completed" or fingerprint(manifest["config"]) != manifest["config_sha256"]:
        raise ValueError("A completed, unmodified campaign is required")
    matches = [job for job in manifest["jobs"] if job["source"]["file_name"] == source_name]
    if len(matches) != 1:
        raise ValueError("Expected exactly one completed job for the selected source filename")
    planned = matches[0]
    completed_path = folder / "jobs" / planned["job_id"] / "completed.json"
    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    if completed["job"] != planned or completed["config_sha256"] != manifest["config_sha256"] or completed["status"] != "completed":
        raise ValueError("Completed job differs from its campaign manifest")
    artifact = completed["artifacts"]["raw-predictions.jsonl"]
    raw_path = (folder / artifact["path"]).resolve()
    raw_path.relative_to(folder)
    if raw_path.stat().st_size != artifact["size_bytes"] or sha256(raw_path) != artifact["sha256"]:
        raise ValueError("The raw prediction trace was changed")
    raw = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    if (len(raw) != completed["video"]["frames_analyzed"]
            or [frame["frame_index"] for frame in raw] != list(range(len(raw)))
            or [frame["analysis"] for frame in raw] != completed["video"]["frames"]):
        raise ValueError("Raw and completed source-frame observations disagree")
    return {"manifest": manifest, "completed": completed, "raw": raw,
        "provenance": {"campaign": str(folder), "manifest_sha256": sha256(folder / "manifest.json"),
            "completed_json_sha256": sha256(completed_path), "raw_trace_sha256": artifact["sha256"]}}


def analyze(bundle):
    payload, raw = bundle["completed"], bundle["raw"]
    video = payload["video"]
    duration = video["durations"]["source_video_seconds"]
    tracks, events, frame_rows, gaps = {}, [], [], []
    seen, previous_ids, previous_tracks = set(), set(), {}
    segments = []
    for index, row in enumerate(raw):
        frame = row["analysis"]
        start = row["timestamp_seconds"]
        end = raw[index + 1]["timestamp_seconds"] if index + 1 < len(raw) else duration
        if end <= start:
            raise ValueError("Source observation intervals must have positive duration")
        present = frame["tracking"]["tracks"]
        current_ids = {item["local_id"] for item in present}
        low_candidates = sum(item["confidence"] < .25 for item in row["tracking_candidates"])
        new_ids = current_ids - seen
        returned_ids = (current_ids - previous_ids) & seen
        frame_rows.append({"frame_index": index, "timestamp_seconds": start, "interval_end_source_seconds": end,
            "people_at_user_threshold": frame["people"], "hardhats_at_user_threshold": frame["hardhats"],
            "vests_at_user_threshold": frame["vests"], "unassigned_equipment": frame["unassigned_equipment"],
            "observed_tracks": len(present), "high_confidence_track_observations": sum(not item["is_low_confidence"] for item in present),
            "low_confidence_track_observations": sum(item["is_low_confidence"] for item in present),
            "person_tracking_candidates": len(row["tracking_candidates"]), "person_candidates_below_user_threshold": low_candidates,
            "newly_observed_fragment_ids": len(new_ids), "reappearing_observed_ids": len(returned_ids),
            "absent_vs_previous_observation_ids": len(previous_ids - current_ids),
            "new_review_events": len(frame["tracking"]["new_events"]),
            "cumulative_observed_fragments": len(seen | current_ids)})
        for item in present:
            local = item["local_id"]
            if local not in tracks:
                tracks[local] = {"local_id": local, "display_id": item["display_id"],
                    "session_track_id": item["session_track_id"], "first_frame": index, "last_frame": index,
                    "first_source_seconds": start, "last_source_seconds": start,
                    "last_observation_end_source_seconds": end, "observations": 0, "high_confidence_observations": 0,
                    "low_confidence_observations": 0, "observed_interval_seconds": 0., "high_confidence_interval_seconds": 0.,
                    "low_confidence_interval_seconds": 0., "observation_runs": 1, "gap_count": 0,
                    "missing_interval_seconds_between_observations": 0., "maximum_gap_seconds": 0.,
                    "adjacent_high_confidence_status_changes": 0, "status_counts": Counter(), "confidence_sum": 0.,
                    "confidence_min": item["confidence"], "confidence_max": item["confidence"], "review_event_count": 0}
            track = tracks[local]
            if local in previous_tracks:
                before = previous_tracks[local]
                if before["frame_index"] != index - 1:
                    missing = start - before["end"]
                    track["gap_count"] += 1
                    track["observation_runs"] += 1
                    track["missing_interval_seconds_between_observations"] += missing
                    track["maximum_gap_seconds"] = max(track["maximum_gap_seconds"], missing)
                    gaps.append({"local_id": local, "display_id": item["display_id"],
                        "previous_observation_frame": before["frame_index"], "next_observation_frame": index,
                        "first_missing_frame": before["frame_index"] + 1, "last_missing_frame": index - 1,
                        "gap_start_source_seconds": before["end"], "gap_end_source_seconds": start,
                        "missing_interval_seconds": missing})
                elif not item["is_low_confidence"] and not before["low"] and item["status"] != before["status"]:
                    track["adjacent_high_confidence_status_changes"] += 1
            previous_tracks[local] = {"frame_index": index, "end": end, "low": item["is_low_confidence"], "status": item["status"]}
            low = bool(item["is_low_confidence"])
            track.update(last_frame=index, last_source_seconds=start, last_observation_end_source_seconds=end)
            track["observations"] += 1
            track["low_confidence_observations" if low else "high_confidence_observations"] += 1
            track["observed_interval_seconds"] += end - start
            track["low_confidence_interval_seconds" if low else "high_confidence_interval_seconds"] += end - start
            track["status_counts"]["low_confidence_unknown" if low else item["status"]] += 1
            track["confidence_sum"] += item["confidence"]
            track["confidence_min"] = min(track["confidence_min"], item["confidence"])
            track["confidence_max"] = max(track["confidence_max"], item["confidence"])
            segments.append({"local_id": local, "start": start, "end": end, "low": low})
        for event in frame["tracking"]["new_events"]:
            events.append(event)
            tracks[event["local_id"]]["review_event_count"] += 1
        seen |= current_ids
        previous_ids = current_ids
    rows = []
    for local, track in sorted(tracks.items()):
        track = dict(track)
        track["first_to_last_timestamp_seconds"] = track["last_source_seconds"] - track["first_source_seconds"]
        track["observation_span_source_seconds"] = track["last_observation_end_source_seconds"] - track["first_source_seconds"]
        track["confidence_mean"] = track.pop("confidence_sum") / track["observations"]
        track["status_counts_json"] = json.dumps(dict(track.pop("status_counts")), sort_keys=True)
        rows.append(track)
    info = video["tracking"]
    if len(rows) != info["observed_person_track_count"] or len(events) != info["review_event_count"]:
        raise ValueError("Track/event totals disagree with the completed production result")
    result = {"source_file_name": payload["job"]["source"]["file_name"], "source_sha256": payload["job"]["source_sha256"],
        "phase": bundle["manifest"]["config"]["phase"], "frames": len(raw), "source_duration_seconds": duration,
        "session_id": payload["tracking_audit"]["session_id"], "tracker_parameters": payload["tracking_audit"]["parameters"],
        "observed_track_fragments": len(rows), "fragments_with_gaps": sum(row["gap_count"] > 0 for row in rows),
        "within_id_observation_runs": sum(row["observation_runs"] for row in rows), "observation_gaps": len(gaps),
        "low_confidence_track_observations": sum(row["low_confidence_observations"] for row in rows),
        "below_user_threshold_person_candidates": sum(row["person_candidates_below_user_threshold"] for row in frame_rows),
        "review_events": len(events), "event_reasons": dict(Counter(event["status"] for event in events)),
        "true_unique_workers": None, "ground_truth_identity_switches": None, "ground_truth_fragmentation": None,
        "scope": "Recorded person-track fragments, not actual identities. Observation intervals approximate source-frame display intervals; they do not prove a real person's visibility or equipment state. An observed gap does not establish occlusion or tracker failure.",
        "interval_definition": "Each present-ID observation covers its source timestamp up to the next analyzed source timestamp, or verified source-video end. Missing intervals are excluded from observed duration. Concurrent fragments may make summed observation durations exceed video duration.",
        "event_scope": "Human-review events generated by the recorded policy, not verified unsafe acts. A new fragment can signal the same real person again; proving such duplicate identity requires manual trajectories.",
        "provenance": bundle["provenance"], "tracklets": rows, "gaps": gaps, "events": events}
    return result, frame_rows, segments


def plot_timeline(result, frames, segments, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    rows = result["tracklets"]
    figure, axes = plt.subplots(3, 1, figsize=(14, max(10., len(rows) * .28 + 5)),
        gridspec_kw={"height_ratios": [max(3., len(rows) * .25), 1.5, 1.5]}, sharex=True, layout="constrained")
    for item in segments:
        axes[0].broken_barh([(item["start"], item["end"] - item["start"])], (item["local_id"] - .32, .64),
            facecolors="#D97706" if item["low"] else "#2563EB", linewidth=0)
    for event in result["events"]:
        axes[0].plot(event["timestamp_seconds"], event["local_id"], marker="x", color="#B91C1C", markersize=8)
    axes[0].set_yticks([row["local_id"] for row in rows], [row["display_id"] for row in rows])
    axes[0].set(ylabel="Fragments locaux observés", title="Bleu : au seuil utilisateur · Orange : observation faible · × : événement à vérifier")
    axes[0].invert_yaxis()
    times = [frame["timestamp_seconds"] for frame in frames]
    axes[1].step(times, [frame["people_at_user_threshold"] for frame in frames], where="post", label="Person détectées au seuil", color="#2563EB")
    axes[1].step(times, [frame["low_confidence_track_observations"] for frame in frames], where="post", label="Observations suivies faibles", color="#D97706")
    axes[1].step(times, [frame["unassigned_equipment"] for frame in frames], where="post", label="EPI non associés", color="#7C3AED", alpha=.8)
    axes[1].set_ylabel("Observations / frame")
    axes[1].legend(ncol=3, fontsize=9)
    running_events, cumulative = 0, []
    for frame in frames:
        running_events += frame["new_review_events"]
        cumulative.append(running_events)
    axes[2].step(times, [frame["cumulative_observed_fragments"] for frame in frames], where="post", label="Fragments observés cumulés", color="#0F766E")
    axes[2].step(times, cumulative, where="post", label="Événements à vérifier cumulés", color="#B91C1C")
    axes[2].set(xlabel="Temps source (s)", ylabel="Comptes cumulés")
    axes[2].legend(fontsize=9)
    for ax in axes:
        ax.grid(alpha=.18)
        ax.set_xlim(0, result["source_duration_seconds"])
        if ax is not axes[0]:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    figure.suptitle(f"{result['source_file_name']} · {result['phase']} · {result['observed_track_fragments']} fragments, {result['review_events']} événements", fontsize=15)
    figure.supxlabel("Identifiants observés sans ReID ni vérité terrain : aucun nombre de travailleurs uniques ou score d'identité déduit", fontsize=9)
    paths = []
    for extension in ("png", "svg"):
        destination = folder / ("track_timeline." + extension)
        figure.savefig(destination, dpi=165, facecolor="white")
        paths.append(destination.name)
    plt.close(figure)
    return paths


def save_phase(bundle, folder, no_plots):
    folder.mkdir(parents=True, exist_ok=False)
    result, frames, segments = analyze(bundle)
    write_csv(folder / "tracklets.csv", result["tracklets"], list(result["tracklets"][0]))
    write_csv(folder / "frame_observations.csv", frames, list(frames[0]))
    gap_columns = ["local_id", "display_id", "previous_observation_frame", "next_observation_frame", "first_missing_frame",
                   "last_missing_frame", "gap_start_source_seconds", "gap_end_source_seconds", "missing_interval_seconds"]
    write_csv(folder / "observation_gaps.csv", result["gaps"], gap_columns)
    event_columns = ["event_id", "session_id", "session_track_id", "local_id", "timestamp_seconds", "first_observed_seconds",
                     "status", "consecutive_observations", "scope"]
    write_csv(folder / "events.csv", result["events"], event_columns)
    plots = [] if no_plots else plot_timeline(result, frames, segments, folder)
    atomic_json(folder / "analysis.json", {**result, "plots": plots})
    return result


def run(args):
    if args.output.exists():
        raise FileExistsError("Choose a new analysis output; existing evidence is never overwritten")
    baseline = load_job(args.baseline, args.source)
    after = load_job(args.after, args.source) if args.after else None
    if after:
        for key in ("sources", "model", "parameters"):
            if baseline["manifest"]["config"][key] != after["manifest"]["config"][key]:
                raise ValueError(f"Before/after input settings differ: {key}")
    args.output.mkdir(parents=True, exist_ok=False)
    before_result = save_phase(baseline, args.output / "baseline", args.no_plots)
    comparison = None
    if after:
        after_result = save_phase(after, args.output / "after", args.no_plots)
        fields = ("observed_track_fragments", "fragments_with_gaps", "within_id_observation_runs", "observation_gaps",
                  "low_confidence_track_observations", "below_user_threshold_person_candidates", "review_events")
        comparison_rows = [{"metric": field, "baseline": before_result[field], "after": after_result[field],
                            "delta": after_result[field] - before_result[field]} for field in fields]
        write_csv(args.output / "comparison.csv", comparison_rows, ["metric", "baseline", "after", "delta"])
        same_pixels = all(a["rgb_sha256"] == b["rgb_sha256"] for a, b in zip(baseline["raw"], after["raw"])) and len(baseline["raw"]) == len(after["raw"])
        same_predictions = same_pixels and all(a["detections"] == b["detections"] and a["tracking_candidates"] == b["tracking_candidates"]
                                               for a, b in zip(baseline["raw"], after["raw"]))
        comparison = {"metrics": comparison_rows, "same_source_pixels": same_pixels, "same_exact_model_predictions": same_predictions,
            "baseline_session": before_result["session_id"], "after_session": after_result["session_id"],
            "session_ids_distinct": before_result["session_id"] != after_result["session_id"],
            "baseline_policy": before_result["tracker_parameters"], "after_policy": after_result["tracker_parameters"],
            "scope": "Descriptive algorithm traces only. Fewer fragments, gaps or events are not automatically more correct; real identity continuity and safety events require annotated trajectories/equipment changes."}
        atomic_json(args.output / "comparison.json", comparison)
    atomic_json(args.output / "manifest.json", {"version": VERSION, "status": "completed", "generated_at": now(),
        "script_sha256": sha256(__file__), "baseline": baseline["provenance"], "after": after["provenance"] if after else None,
        "inference_performed": False, "accuracy_metrics_computed": False,
        "files": [{"path": path.relative_to(args.output).as_posix(), "sha256": sha256(path)} for path in args.output.rglob("*") if path.is_file()]})
    print(json.dumps({"status": "completed", "source": args.source, "baseline_fragments": before_result["observed_track_fragments"],
                      "baseline_events": before_result["review_events"], "after_compared": bool(comparison), "output": str(args.output)}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "outputs/final-validation-20261210/baseline")
    parser.add_argument("--after", type=Path)
    parser.add_argument("--source", default="video3s.mp4")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
