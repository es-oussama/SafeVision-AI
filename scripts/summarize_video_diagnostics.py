"""Read completed video-frame diagnostics and build contacts/reason summaries.

Only JSON and existing PNG files are read. No model, Torch, Ultralytics, NMS or
new inference is imported or executed. Contact thumbnails are for visual review;
the original full-resolution PNG controls remain in each diagnostic directory.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_video_frames import file_sha256, write_json


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def orphan_records(prediction, context):
    """Use actual association outcomes; never infer an absent worker or PPE."""
    return [{**context, **item} for item in prediction["association"]["equipment"] if item["outcome"] != "assigned"]


def summarize_prediction(prediction, pre_nms, context):
    orphans = orphan_records(prediction, context)
    counts = prediction["counts"]
    actual = prediction["actual_nms_arguments"]
    raw_count = len(prediction["raw_post_nms_original_rows"])
    if len(orphans) != counts["unassigned_equipment"]:
        raise ValueError("Association trace and reported unassigned-equipment count disagree.")
    outcomes = Counter(item["outcome"] for item in orphans)
    return {**context, "people_boxes": counts["people"], "hardhat_boxes": counts["hardhats"],
        "vest_boxes": counts["vests"], "unassigned_equipment_boxes": counts["unassigned_equipment"],
        "orphan_outcomes": dict(outcomes), "raw_post_nms_rows": raw_count,
        "actual_nms_confidence": actual["conf"], "actual_nms_iou": actual["iou"],
        "max_det": actual["max_det"], "max_det_reached": raw_count >= actual["max_det"],
        "actual_torch_intraop_threads": actual.get("actual_torch_intraop_threads"),
        "declared_detector_threads": actual.get("declared_detector_threads"),
        "input_shape_matches_profile": prediction["input_shape_matches_profile"],
        "pre_nms_eligible_best_class_person_anchors": pre_nms["nms_eligible_best_class_counts"]["1"],
        "person_class_score_above_threshold_anchors": pre_nms.get("person_class_score_above_threshold_anchors"),
        "person_score_above_threshold_but_equipment_class_wins_anchors": pre_nms.get(
            "person_score_above_threshold_but_equipment_class_wins_anchors"),
        "application_filter_outcomes": dict(Counter(item["application_outcome"]
                                                    for item in prediction["post_nms_application_trace"]))}


def gather(directories, modes, tracking_settings, contact_frames):
    diagnostics, rows, orphans, evidence = [], [], [], {}
    expected_source, checkpoint_shas, source_pixels = None, {}, {}
    confidences = set()
    for directory in directories:
        manifest_path = directory / "manifest.json"
        manifest = load_json(manifest_path)
        if not manifest["status"].startswith("completed_"):
            raise ValueError(f"Diagnostic is incomplete or extraction-only: {directory}")
        if not manifest.get("source_video_sha256_unchanged_after_diagnostic"):
            raise ValueError(f"Source changed during diagnostic: {directory}")
        if not manifest.get("source_code_sha256_unchanged_after_diagnostic"):
            raise ValueError(f"Code changed during diagnostic: {directory}")
        source_sha = manifest["source_video_sha256"]
        expected_source = expected_source or source_sha
        if source_sha != expected_source:
            raise ValueError("All diagnostics must refer to the exact same source MP4 checksum.")
        confidence = float(manifest["command_arguments"]["confidence"])
        if confidence in confidences:
            raise ValueError("Provide one completed diagnostic per confidence threshold.")
        confidences.add(confidence)
        frames = {int(info["frame_index_zero_based"]): info for info in manifest["extracted_frames"]}
        if not set(contact_frames) <= set(frames):
            raise ValueError(f"Contact frames missing from diagnostic: {directory}")
        for mode in modes:
            sha = manifest["models"][mode]["sha256"]
            if checkpoint_shas.setdefault(mode, sha) != sha:
                raise ValueError(f"Checkpoint changed between diagnostics for mode {mode}.")
            if not manifest["models"][mode].get("checkpoint_sha256_unchanged_after_diagnostic"):
                raise ValueError(f"Checkpoint integrity not confirmed for mode {mode}.")
        evidence[str(manifest_path)] = file_sha256(manifest_path)
        for frame_index, info in frames.items():
            pixel_info = info["rgb_pixels"]
            if source_pixels.setdefault(frame_index, pixel_info) != pixel_info:
                raise ValueError(f"Decoded frame pixels differ across diagnostics at index {frame_index}.")
            original_path = directory / f"frame_{frame_index:06d}" / "original.png"
            original_sha = file_sha256(original_path)
            if original_sha != info["png_file_sha256"]:
                raise ValueError(f"Source PNG changed after extraction: {original_path}")
            evidence[str(original_path)] = original_sha
            for mode in modes:
                for tracking in tracking_settings:
                    leaf = directory / f"frame_{frame_index:06d}" / mode / ("tracking_on" if tracking else "tracking_off") / "video_frame"
                    path = leaf / "prediction.json"
                    prediction, pre_nms = load_json(path), load_json(leaf / "pre_nms_candidates.json")
                    if (prediction["model"]["sha256"] != checkpoint_shas[mode]
                            or prediction["source_rgb_pixels"] != pixel_info
                            or prediction["thresholds"]["user_confidence"] != confidence
                            or prediction["tracking_enabled_for_candidate_collection"] != tracking):
                        raise ValueError(f"Prediction provenance does not match its parent manifest: {path}")
                    context = {"confidence": confidence, "mode": mode, "tracking": tracking,
                        "frame_index": frame_index, "timestamp_seconds": info["timestamp_seconds_from_first_frame"],
                        "prediction_json": str(path)}
                    rows.append(summarize_prediction(prediction, pre_nms, context))
                    orphans.extend(orphan_records(prediction, context))
                    evidence[str(path)] = file_sha256(path)
                    evidence[str(leaf / "pre_nms_candidates.json")] = file_sha256(leaf / "pre_nms_candidates.json")
                    evidence[str(leaf / "annotated.png")] = file_sha256(leaf / "annotated.png")
        pairs = [{"frame_index": result["frame_index_zero_based"], "mode": result["mode"],
                  "tracking": pair["tracking_enabled"], "pair_passed": pair["pair_passed"],
                  "same_raw_network_predictions": pair["same_raw_network_predictions"],
                  "same_post_nms_rows": pair["same_post_nms_rows"],
                  "same_association_results": pair["same_association_results"]}
                 for result in manifest["comparisons"] for pair in result["same_configuration_image_vs_video_pairs"]]
        diagnostics.append({"directory": str(directory), "confidence": confidence,
            "status": manifest["status"], "source_video_sha256": source_sha,
            "checkpoint_sha256": {mode: manifest["models"][mode]["sha256"] for mode in modes},
            "image_vs_video_pairs": pairs})
    return sorted(diagnostics, key=lambda item: item["confidence"]), rows, orphans, evidence


def create_contacts(output, diagnostics, rows, frames, modes, tracking_settings, tile_width):
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
        title_font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 23)
    except OSError:
        font, title_font = ImageFont.load_default(size=16), ImageFont.load_default(size=23)
    lookup = {(row["confidence"], row["mode"], row["tracking"], row["frame_index"]): row for row in rows}
    contacts, gap, header, caption_height = [], 14, 84, 59
    for diagnostic in diagnostics:
        directory, confidence = Path(diagnostic["directory"]), diagnostic["confidence"]
        with Image.open(directory / f"frame_{frames[0]:06d}" / "original.png") as first:
            tile_height = round(tile_width * first.height / first.width)
        columns = len(modes) + 1
        width = gap + columns * (tile_width + gap)
        height = header + gap + len(frames) * (tile_height + caption_height + gap) + 38
        for tracking in tracking_settings:
            canvas = Image.new("RGB", (width, height), "#f1f5f9")
            draw = ImageDraw.Draw(canvas)
            draw.text((gap, 12), f"SafeVision AI · confiance {confidence:.2f} · suivi {'actif' if tracking else 'désactivé'}",
                      font=title_font, fill="#0f172a")
            draw.text((gap, 48), "PNG source et annotations réelles · aperçu redimensionné · originaux pleine résolution conservés", font=font, fill="#475569")
            for row_index, frame_index in enumerate(frames):
                source = directory / f"frame_{frame_index:06d}" / "original.png"
                paths = [("Original", source)] + [(mode.capitalize(), directory / f"frame_{frame_index:06d}" /
                    mode / ("tracking_on" if tracking else "tracking_off") / "video_frame" / "annotated.png") for mode in modes]
                top = header + gap + row_index * (tile_height + caption_height + gap)
                for column, (label, path) in enumerate(paths):
                    left = gap + column * (tile_width + gap)
                    with Image.open(path) as image:
                        preview = ImageOps.contain(image.convert("RGB"), (tile_width, tile_height), Image.Resampling.LANCZOS)
                        canvas.paste(preview, (left + (tile_width - preview.width) // 2, top + (tile_height - preview.height) // 2))
                    draw.text((left, top + tile_height + 4), f"{label} · frame {frame_index}", font=font, fill="#0f172a")
                    if column:
                        record = lookup[(confidence, modes[column - 1], tracking, frame_index)]
                        caption = f"P {record['people_boxes']} · H {record['hardhat_boxes']} · V {record['vest_boxes']} · non associés {record['unassigned_equipment_boxes']}"
                    else:
                        caption = "Aucune annotation de référence exhaustive"
                    draw.text((left, top + tile_height + 29), caption, font=font, fill="#475569")
            draw.text((gap, height - 31), "P/H/V = boîtes détectées, pas une mesure d'accuracy. Le suivi ici ne modifie que les candidats de la passe de détection.", font=font, fill="#475569")
            name = f"contact_c{round(confidence * 100):02d}_tracking_{'on' if tracking else 'off'}.png"
            canvas.save(output / name, format="PNG")
            contacts.append({"confidence": confidence, "tracking": tracking, "path": name,
                             "source_diagnostic": str(directory), "frames": frames, "modes": modes})
    return contacts


def report_markdown(payload):
    rows, diagnostics, orphans = payload["frames"], payload["diagnostics"], payload["orphan_equipment"]
    pair_count = sum(len(item["image_vs_video_pairs"]) for item in diagnostics)
    failed_pairs = sum(not pair["pair_passed"] for item in diagnostics for pair in item["image_vs_video_pairs"])
    outcomes = Counter(item["outcome"] for item in orphans)
    lines = ["# SafeVision AI — synthèse des diagnostics de frames réelles", "",
        f"Dérivée uniquement des JSON/PNG existants, le {payload['created_at_utc']}. Aucune nouvelle inférence.", "",
        f"Source SHA-256 : `{diagnostics[0]['source_video_sha256']}`.", "",
        f"Paires image/frame à configuration identique dans les manifestes complets : **{pair_count}**, dont **{failed_pairs}** en différence au critère du diagnostic. Ce total peut inclure les deux réglages de suivi ; le tableau et les contacts respectent le réglage demandé à cette synthèse.", "",
        "Ces comptes concernent les frames échantillonnées, jamais une annotation exhaustive ou une mesure de précision/rappel. Les anchors pré-NMS sont multiples par objet : leur nombre n'est pas un nombre de personnes.", "",
        "## Contacts à inspecter", "",
        "Chaque ligne montre le même instant ; colonnes Original, Fast, Balanced, Detailed. Les miniatures sont redimensionnées uniquement pour la lecture. Les originaux et annotations pleine résolution restent dans les dossiers de diagnostic.", ""]
    for contact in payload["contacts"]:
        lines += [f"![Confiance {contact['confidence']:.2f}, suivi {'actif' if contact['tracking'] else 'désactivé'}]({contact['path']})", ""]
    lines += ["## Comptes des sorties conservées", "",
        "P = boîtes Person, H = Hardhat, V = Safety Vest. Une augmentation de P n'est pas un meilleur rappel démontré. Le tableau CSV contient toutes les frames ; les contacts n'en montrent que quatre.", "",
        "| Seuil | Profil | Suivi | Frame | P | H | V | EPI non associés | Motifs d'orphelins |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in sorted(rows, key=lambda item: (item["confidence"], item["tracking"], item["frame_index"], item["mode"])):
        reason = ", ".join(f"{key}: {value}" for key, value in row["orphan_outcomes"].items()) or "—"
        lines.append(f"| {row['confidence']:.2f} | {row['mode']} | {'on' if row['tracking'] else 'off'} | {row['frame_index']} | "
                     f"{row['people_boxes']} | {row['hardhat_boxes']} | {row['vest_boxes']} | {row['unassigned_equipment_boxes']} | {reason} |")
    lines += ["", "## Motifs d'EPI non associés", "",
        f"**{len(orphans)} observations d'EPI non associés** dans ces analyses ; une même pièce vue à plusieurs instants est comptée plusieurs fois. Les motifs détaillés et les scores de chaque paire personne–EPI figurent dans `orphan_equipment.json`.", ""]
    lines.extend(f"- `{reason}` : {count}" for reason, count in sorted(outcomes.items()))
    if not outcomes:
        lines.append("Aucun EPI non associé dans les analyses sélectionnées. Cela ne démontre pas une détection parfaite.")
    max_rows = max(row["raw_post_nms_rows"] for row in rows)
    capped = sum(row["max_det_reached"] for row in rows)
    losses = [row["person_score_above_threshold_but_equipment_class_wins_anchors"] for row in rows]
    lines += ["", "## Lecture du pré/post-NMS", "",
        f"Maximum de lignes post-NMS dans ces cas : **{max_rows}** ; **{capped}** cas atteignent leur limite `max_det`. Une limite non atteinte n'a pas tronqué ces sorties ; une limite atteinte ne suffit pas, à elle seule, à prouver une troncature.", "",
        "`person_score_above_threshold_but_equipment_class_wins_anchors` compte les anchors dont le score Person dépasse le seuil mais dont la meilleure classe est casque/gilet. Ces anchors ne sont pas proposés comme Person dans le chemin NMS mono-label utilisé. Ce constat ne prouve ni qu'une vraie personne a été manquée ni que ces anchors la représentent.", "",
        f"Ce champ est disponible pour {sum(value is not None for value in losses)}/{len(losses)} analyses ; ses valeurs individuelles restent dans le CSV/JSON. Des anchors admissibles mais non retenus ne sont pas automatiquement attribués à une suppression précise sans preuve.", "",
        "## Limites du domaine et inspection visuelle", "",
        "Le contact original montre une scène de chantier avec filigrane de vidéo de stock, éclairage contrasté et travailleur vu surtout de dos. Ces propriétés peuvent différer du jeu de validation ; leur effet réel sur chaque prédiction doit être observé, pas supposé. Les scores des trois checkpoints ne sont pas une échelle de qualité calibrée commune.", "",
        "Le script ne juge pas automatiquement si une boîte est un faux positif, un doublon ou une personne réelle. Une personne bien détectée avec une boîte partielle peut aussi modifier les conditions géométriques d'association. L'absence de Person au seuil empêche l'association d'un EPI, même si cet EPI est détecté séparément.", "",
        "**Lecture humaine à compléter après ouverture des contacts et des PNG pleine résolution :** localisation de la personne centrale, boîtes Person supplémentaires dans le décor, boîtes partielles/dupliquées, casque/gilet présents dans les pixels, et motifs géométriques réellement déclenchés. Aucun commentaire visuel spécifique n'est inventé par ce rapport automatique.", "",
        "Les mesures instrumentées ne servent pas au classement CPU. Les benchmarks isolés et l'export complet de la vidéo sont des preuves distinctes.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 100, 200, 291])
    parser.add_argument("--modes", choices=["fast", "balanced", "detailed"], nargs="+", default=["fast", "balanced", "detailed"])
    parser.add_argument("--tracking", choices=["off", "on", "both"], default="off")
    parser.add_argument("--tile-width", type=int, default=512)
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    if args.output.exists() or not 256 <= args.tile_width <= 1024:
        parser.error("Use a new output directory and tile width 256..1024.")
    if not 1 <= len(args.frames) <= 12 or any(index < 0 for index in args.frames):
        parser.error("Select 1..12 nonnegative contact frame indices.")
    frames, modes = sorted(set(args.frames)), list(dict.fromkeys(args.modes))
    settings = [False, True] if args.tracking == "both" else [args.tracking == "on"]
    diagnostics, rows, orphans, evidence = gather([path.resolve() for path in args.diagnostics], modes, settings, frames)
    args.output.mkdir(parents=True, exist_ok=False)
    contacts = create_contacts(args.output, diagnostics, rows, frames, modes, settings, args.tile_width)
    payload = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "derived selected-frame prediction evidence; no new inference; no ground-truth accuracy",
        "script_sha256": file_sha256(Path(__file__)), "input_evidence_sha256": evidence,
        "diagnostics": diagnostics, "frames": rows, "orphan_equipment": orphans, "contacts": contacts}
    write_json(args.output / "orphan_equipment.json", orphans)
    with (args.output / "frame_statistics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                          for key, value in row.items()} for row in rows)
    (args.output / "report.md").write_text(report_markdown(payload), encoding="utf-8")
    payload["artifact_sha256"] = {name: file_sha256(args.output / name) for name in
        ["orphan_equipment.json", "frame_statistics.csv", "report.md", *(item["path"] for item in contacts)]}
    write_json(args.output / "summary.json", payload)
    if "torch" in sys.modules or "ultralytics" in sys.modules:
        raise RuntimeError("Unexpected neural inference runtime imported by summary generation.")
    print(f"Derived {len(rows)} analysis records, {len(orphans)} orphan observations, {len(contacts)} contacts: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
