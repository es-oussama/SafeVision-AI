"""Prepare original, unannotated frames for a manual PPE/ownership audit.

No inference or model imports. Keeps 18 time-spaced original PNGs and selects up
to 12 additional model-triggered diagnostic frames from a completed baseline.
Output is explicitly NOT COCO: unknown annotations are null, never empty labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_video_confidence import atomic_json, fingerprint, now, sha256

VERSION = "manual_annotation_original_frames_v1"


def candidate_reason(raw, previous):
    """Describe model trace triggers, without declaring model errors as truth."""
    frame = raw["analysis"]
    detections = raw["detections"]
    by_class = {class_id: [item for item in detections if item["class_id"] == class_id] for class_id in (0, 1, 2)}
    reasons, score = [], 0
    if frame["unassigned_equipment"]:
        reasons.append("model_equipment_unassigned"); score += 30
        if all(by_class.values()):
            reasons.append("all_three_model_classes_present_but_equipment_unassigned"); score += 30
            if all(max(item["confidence"] for item in values) >= .8 for values in by_class.values()):
                reasons.append("all_three_model_classes_have_score_at_least_0_8"); score += 40
    if not frame["people"] and frame["hardhats"] + frame["vests"]:
        reasons.append("model_ppe_without_person_at_user_threshold"); score += 25
    width, height = raw["width"], raw["height"]
    if any(item["bbox"][0] <= 2 or item["bbox"][1] <= 2 or item["bbox"][2] >= width - 2
           or item["bbox"][3] >= height - 2 for item in by_class[1]):
        reasons.append("model_person_box_touches_image_boundary"); score += 20
    tracks = frame["tracking"]["tracks"]
    ids = {item["local_id"] for item in tracks}
    if any(item["is_low_confidence"] for item in tracks):
        reasons.append("low_confidence_tracking_recovery_observation"); score += 12
    if frame["tracking"]["new_events"]:
        reasons.append("model_temporally_confirmed_review_event"); score += 20
    if previous is not None:
        old = previous["analysis"]
        old_ids = {item["local_id"] for item in old["tracking"]["tracks"]}
        if ids != old_ids:
            reasons.append("observed_track_membership_change"); score += 10
        if frame["people"] != old["people"]:
            reasons.append("model_person_count_change"); score += 10
        before_status = {item["local_id"]: item["status"] for item in old["tracking"]["tracks"]}
        if any(item["local_id"] in before_status and item["status"] != before_status[item["local_id"]] for item in tracks):
            reasons.append("instantaneous_model_status_change_on_observed_id"); score += 15
    return score, reasons


def choose_extras(candidates, already_selected, maximum=12, minimum_gap=.4):
    """Round-robin sources and separate neighboring trigger observations."""
    selected = []
    queues = {source: sorted(values, key=lambda item: (-item["selection_score"], item["frame_index"]))
              for source, values in candidates.items()}
    taken = {source: list(values) for source, values in already_selected.items()}
    while len(selected) < maximum:
        progress = False
        for source, queue in queues.items():
            while queue:
                candidate = queue.pop(0)
                if all(abs(candidate["timestamp_seconds"] - item["timestamp_seconds"]) >= minimum_gap
                       for item in taken.setdefault(source, [])):
                    selected.append(candidate)
                    taken[source].append(candidate)
                    progress = True
                    break
            if len(selected) >= maximum:
                break
        if not progress:
            break
    return selected


def frame_metadata(path):
    from PIL import Image
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return {"width": rgb.width, "height": rgb.height,
                "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()}


def extract_originals(source, selected, folder):
    """Decode sequentially; do not seek to an approximate keyframe or annotate."""
    if not selected:
        return []
    import cv2
    from PIL import Image
    requested = {item["frame_index"]: item for item in selected}
    capture = cv2.VideoCapture(source["path"])
    extracted, index = [], 0
    try:
        while requested:
            ok, bgr = capture.read()
            if not ok:
                raise ValueError(f"Source ended before selected frames: {source['id']}")
            if index in requested:
                item = requested.pop(index)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                digest = hashlib.sha256(rgb.tobytes()).hexdigest()
                if digest != item["expected_rgb_sha256"]:
                    raise ValueError("Selected source pixels differ from the baseline input fingerprint")
                destination = folder / f"{source['id']}-frame-{index:06d}.png"
                Image.fromarray(rgb).save(destination, format="PNG")
                extracted.append({**item, "image_file": destination.name,
                    "file_sha256": sha256(destination), **frame_metadata(destination)})
            index += 1
    finally:
        capture.release()
    return extracted


INSTRUCTIONS = """# Échantillon à annoter — SafeVision AI

Les PNG sont les pixels RGB d'origine décodés, à leur résolution d'origine, sans
boîte ni annotation de modèle. Ce dossier ne contient aucune vérité terrain déjà
validée. `annotations.json` est un format de travail, **pas un dataset COCO**.
Les champs `objects: null` et `person_equipment_relations: null` signifient
« non annoté ». Ne jamais les transformer automatiquement en listes vides : une
image non annotée n'est pas une image négative confirmée.

## Travail humain requis

1. Examiner l'image originale entière, sans utiliser une prédiction comme vérité.
2. Dessiner une boîte serrée XYXY en pixels originaux pour chaque objet visible
   des classes 0 Hardhat, 1 Person, 2 Safety Vest. Annoter aussi les faux négatifs
   éventuels ; ne pas recopier uniquement les objets suggérés par un modèle.
3. Donner un `object_id` unique dans l'image. Pour chaque objet, renseigner
   `visibility` (full/partial/occluded/uncertain), `truncated_by_image_boundary`,
   `bbox_extent: visible_only`, et une note si les limites sont incertaines.
   Ne pas inventer l'étendue cachée d'une personne ni un équipement invisible.
4. Pour chaque EPI, préciser `wear_state` (worn/unworn/uncertain) et
   `owner_person_id`. Une personne hors champ ou une attribution incertaine
   nécessite un propriétaire null avec `ownership_state: outside_view` ou
   `uncertain` ; null ne signifie pas automatiquement « équipement non porté ».
5. Consigner les relations personne-casque/gilet, avec `ownership_state`
   (assigned/unworn/outside_view/uncertain). Un EPI a au plus un propriétaire.
   Une personne partielle peut posséder un EPI visible ; décrire les occultations
   et les vues de dos. Ne pas créer les classes NO-Hardhat ou NO-Safety Vest.
6. Une absence certaine d'objets n'est validée qu'après examen complet : mettre
   alors explicitement `objects: []`, `confirmed_empty: true`, et signer.
7. Faire une deuxième revue, compléter `annotation_status: reviewed`,
   `all_visible_target_objects_reviewed: true`, le nom et la date du réviseur.
   Conserver les cas incertains ou à ignorer avec leur justification explicite.

## Portée et mesures futures

Les 18 frames initiales sont espacées dans les trois vidéos. Les frames
supplémentaires sont choisies par des déclencheurs du modèle : elles servent à
l'audit de cas difficiles et sont biaisées par cette sélection. Cet ensemble
court et corrélé n'est pas un échantillon aléatoire de tous les chantiers.
Les raisons de sélection sont des observations du logiciel, pas des erreurs
confirmées. Aucun calcul de précision/rappel/mAP/MOTA ne doit utiliser ce paquet
tant que les objets et relations ne sont pas entièrement annotés et revus.
Une future évaluation doit fixer les règles d'IoU, d'appariement un-à-un et des
zones ignorées avant le calcul ; évaluer séparément détection et association.

La fragmentation d'identité réelle nécessiterait en plus des trajectoires
annotées entre frames : ces boîtes isolées n'en constituent pas une annotation.
"""


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Refusing an existing annotation folder: {args.output}")
    sources_manifest_path = args.sources / "manifest.json"
    source_manifest = json.loads(sources_manifest_path.read_text(encoding="utf-8"))
    baseline_manifest = json.loads((args.baseline / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((args.baseline / "summary.json").read_text(encoding="utf-8"))
    if (summary["status"] != "completed" or summary["completed"] != 3
            or baseline_manifest["config"]["phase"] != "baseline"
            or fingerprint(baseline_manifest["config"]) != baseline_manifest["config_sha256"]
            or summary["config_sha256"] != baseline_manifest["config_sha256"]):
        raise ValueError("Wait for the intact three-video baseline to finish before selecting audit frames")
    source_by_sha = {source["sha256"]: source for source in source_manifest["sources"]}
    candidates, already, baseline_hashes = {}, {}, {}
    for planned in baseline_manifest["jobs"]:
        source = source_by_sha[planned["source_sha256"]]
        if sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError("A source video changed since the original source manifest")
        payload_path = args.baseline / "jobs" / planned["job_id"] / "completed.json"
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        if payload["status"] != "completed" or payload["config_sha256"] != baseline_manifest["config_sha256"]:
            raise ValueError("A baseline job is not a completed matching measurement")
        artifact = payload["artifacts"]["raw-predictions.jsonl"]
        raw_path = (args.baseline / artifact["path"]).resolve()
        raw_path.relative_to(args.baseline.resolve())
        if sha256(raw_path) != artifact["sha256"]:
            raise ValueError("The baseline raw trace changed")
        baseline_hashes[str(raw_path)] = artifact["sha256"]
        original_indices = {sample["frame_index"] for sample in source["samples"]}
        already[source["id"]], candidates[source["id"]] = [], []
        previous = None
        with raw_path.open(encoding="utf-8") as stream:
            for line in stream:
                raw = json.loads(line)
                if raw["frame_index"] in original_indices:
                    already[source["id"]].append({"frame_index": raw["frame_index"], "timestamp_seconds": raw["timestamp_seconds"]})
                score, reasons = candidate_reason(raw, previous)
                if score and raw["frame_index"] not in original_indices:
                    candidates[source["id"]].append({"source_id": source["id"], "source_video_sha256": source["sha256"],
                        "frame_index": raw["frame_index"], "timestamp_seconds": raw["timestamp_seconds"],
                        "selection_score": score, "selection_reasons": reasons,
                        "expected_rgb_sha256": raw["rgb_sha256"], "selection_type": "model_triggered_audit_not_random"})
                previous = raw
    extras = choose_extras(candidates, already, args.extra_frames, args.minimum_gap_seconds)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    items = []
    try:
        for source in source_manifest["sources"]:
            stamps = {item["frame_index"]: item["timestamp_seconds"] for item in already[source["id"]]}
            for sample in source["samples"]:
                original = ROOT / sample["path"]
                destination = images / f"{source['id']}-frame-{sample['frame_index']:06d}.png"
                shutil.copyfile(original, destination)
                meta = frame_metadata(destination)
                if meta["rgb_sha256"] != sample["rgb_sha256"]:
                    raise ValueError("An initial PNG differs from its original RGB source fingerprint")
                items.append({"image_file": destination.name, "file_sha256": sha256(destination), **meta,
                    "source_id": source["id"], "source_video_sha256": source["sha256"], "frame_index": sample["frame_index"],
                    "timestamp_seconds": stamps[sample["frame_index"]], "selection_type": "time_spaced_original_sample",
                    "selection_reasons": ["preexisting_six_time_spaced_frames_per_source"]})
            items.extend(extract_originals(source, [item for item in extras if item["source_id"] == source["id"]], images))
        annotated_items = [{"image_id": index + 1, **item, "annotation_status": "unannotated", "objects": None,
            "person_equipment_relations": None, "confirmed_empty": None,
            "all_visible_target_objects_reviewed": None, "reviewer": None, "reviewed_at": None}
            for index, item in enumerate(items)]
        atomic_json(output / "annotations.json", {"schema_version": 1, "format": "safevision_manual_audit_NOT_COCO",
            "annotation_status": "unannotated", "classes": {"0": "Hardhat", "1": "Person", "2": "Safety Vest"},
            "bbox_format": "XYXY absolute original-image pixels, visible extent only",
            "objects_null_means": "unknown/unannotated, never a confirmed negative image",
            "precision_recall_computed": False, "items": annotated_items})
        (output / "ANNOTATION_INSTRUCTIONS.md").write_text(INSTRUCTIONS, encoding="utf-8")
        atomic_json(output / "manifest.json", {"version": VERSION, "status": "prepared_unannotated", "created_at": now(),
            "script_sha256": sha256(__file__), "source_manifest": str(sources_manifest_path.resolve()),
            "source_manifest_sha256": sha256(sources_manifest_path),
            "baseline_manifest_sha256": sha256(args.baseline / "manifest.json"), "baseline_trace_sha256": baseline_hashes,
            "initial_frames": sum(len(source["samples"]) for source in source_manifest["sources"]),
            "additional_trigger_frames": len(extras), "total_frames": len(items), "selection_minimum_gap_seconds": args.minimum_gap_seconds,
            "images": items, "model_inference_performed": False, "images_have_model_overlays": False,
            "accuracy_metrics_computed": False,
            "selection_limit": "A targeted manual audit combining 18 time-spaced frames and model-triggered extras from three correlated clips; not a statistically representative deployment test."})
        print(json.dumps({"status": "prepared_unannotated", "initial_frames": 18, "additional_frames": len(extras),
                          "total_frames": len(items), "output": str(output), "inference_performed": False}, indent=2))
        return 0
    except BaseException as exc:
        atomic_json(output / "failure.json", {"error_type": type(exc).__name__, "error": str(exc), "failed_at": now()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "outputs/final-validation-20261210/sources")
    parser.add_argument("--baseline", type=Path, default=ROOT / "outputs/final-validation-20261210/baseline")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-frames", type=int, default=12)
    parser.add_argument("--minimum-gap-seconds", type=float, default=.4)
    args = parser.parse_args()
    if not 0 <= args.extra_frames <= 12 or not args.minimum_gap_seconds >= 0:
        parser.error("Use 0–12 extra frames and a nonnegative minimum time gap")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
