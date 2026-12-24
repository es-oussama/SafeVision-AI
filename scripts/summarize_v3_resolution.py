"""Summarize the recorded V3 resolution experiment without running inference.

Only standard-library readers are used before plotting. Plotting imports are
delayed until requested; this module never imports the application or torch.
The source images are an unannotated, correlated audit sample, not ground truth.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import statistics
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
VERSION = "v3_resolution_descriptive_summary_v1"
RESOLUTIONS = (640, 960, 1280)
CONFIDENCES = (.15, .25)
TIMINGS = ("network_ms", "detector_ms", "association_ms", "analysis_ms")
COUNTS = ("persons", "hardhats", "vests", "compliant", "review", "unassigned", "ambiguous", "ambiguous_people")
LABELS = {
    "network_ms": "Forward réseau", "detector_ms": "Détecteur complet",
    "association_ms": "Association", "analysis_ms": "Analyse sans rendu",
    "persons": "Personnes", "hardhats": "Casques", "vests": "Gilets",
    "compliant": "Conformes détectés", "review": "À vérifier",
    "unassigned": "EPI non associés", "ambiguous": "EPI ambigus", "ambiguous_people": "Personnes ambiguës",
}
LIMITS = [
    "30 images corrélées provenant de trois clips ; 12 images supplémentaires ont été sélectionnées selon les sorties du modèle de référence.",
    "Annotations humaines non validées : les comptes décrivent les sorties du modèle et ne mesurent ni précision, ni rappel, ni mAP.",
    "Une personne non détectée disparaît aussi du dénominateur des statuts ; davantage de verts ou moins d'EPI non associés ne prouve pas une meilleure association.",
    "Les répétitions de timing ne sont pas de nouvelles images et ne sont jamais additionnées aux comptes de détections.",
    "Les résolutions suivent un ordre alterné sur trois passages ; le seuil 0,15 précède 0,25 dans chaque paire. Un écart de temps entre seuils reste descriptif.",
    "Les percentiles et différences sont descriptifs de cette machine et de cet échantillon ; aucune significativité statistique ni performance de webcam n'est déduite.",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No rows to write")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def percentile(values: list[float], proportion: float) -> float:
    """Linear interpolation, equivalent to NumPy's default quantile method."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot summarize an empty sample")
    position = (len(ordered) - 1) * proportion
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def describe(values: list[float]) -> dict:
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Timings must be finite nonnegative milliseconds")
    mean = statistics.mean(values)
    return {"n": len(values), "mean_ms": mean, "median_ms": statistics.median(values),
            "q25_ms": percentile(values, .25), "q75_ms": percentile(values, .75),
            "p95_ms": percentile(values, .95), "min_ms": min(values), "max_ms": max(values),
            "reciprocal_mean_per_second": 1000 / mean if mean else None}


@dataclass(frozen=True)
class Case:
    image_id: str
    source: str
    frame_index: int
    resolution: int
    confidence: float
    original: Path
    annotated: Path
    prediction: Path
    report: Path
    counts: dict[str, int]
    timings: tuple[dict[str, float], ...]
    source_file_sha256: str

    @property
    def key(self):
        return self.image_id, self.resolution, self.confidence


def validate_cases(cases: list[Case], repeats: int) -> None:
    counts = Counter(case.key for case in cases)
    if len(cases) != 180 or any(count != 1 for count in counts.values()):
        raise ValueError("Expected exactly 30 images × 3 resolutions × 2 thresholds")
    images = {case.image_id for case in cases}
    if len(images) != 30:
        raise ValueError("Expected 30 unique image IDs")
    expected = {(image, size, conf) for image in images for size in RESOLUTIONS for conf in CONFIDENCES}
    if set(counts) != expected:
        raise ValueError("Incomplete paired experiment")
    hashes_by_image: dict[str, set[str]] = defaultdict(set)
    for case in cases:
        hashes_by_image[case.image_id].add(case.source_file_sha256)
        if set(case.counts) != set(COUNTS) or any(type(value) is not int or value < 0 for value in case.counts.values()):
            raise ValueError(f"Invalid output counters: {case.key}")
        if case.counts["compliant"] + case.counts["review"] != case.counts["persons"]:
            raise ValueError(f"Person statuses do not cover detected people: {case.key}")
        if len(case.timings) != repeats:
            raise ValueError(f"Wrong number of timing repeats: {case.key}")
        for timing in case.timings:
            if set(timing) != set(TIMINGS):
                raise ValueError(f"Missing timing stage: {case.key}")
            for field in TIMINGS:
                describe([float(timing[field])])
        for path in (case.original, case.annotated, case.prediction, case.report):
            if not path.is_file():
                raise FileNotFoundError(path)
    if any(len(values) != 1 for values in hashes_by_image.values()):
        raise ValueError("The source file hash varies between configurations")
    if len({case.source_file_sha256 for case in cases}) != 30:
        raise ValueError("Expected 30 distinct original PNG hashes")


def summarize(cases: list[Case]) -> tuple[list[dict], list[dict], list[dict]]:
    config_rows, source_rows, pairs = [], [], []
    for size in RESOLUTIONS:
        for conf in CONFIDENCES:
            chosen = [case for case in cases if (case.resolution, case.confidence) == (size, conf)]
            row = {"resolution": size, "confidence": conf, "unique_images": len(chosen),
                   "timing_samples": sum(len(case.timings) for case in chosen)}
            for field in TIMINGS:
                stats = describe([float(timing[field]) for case in chosen for timing in case.timings])
                row.update({f"{field}_{key}": value for key, value in stats.items()})
                image_medians = [statistics.median(timing[field] for timing in case.timings) for case in chosen]
                row[f"{field}_median_of_image_medians"] = statistics.median(image_medians)
            row.update({f"{field}_observations": sum(case.counts[field] for case in chosen) for field in COUNTS})
            config_rows.append(row)
            for source in sorted({case.source for case in chosen}):
                subset = [case for case in chosen if case.source == source]
                by_source = {"resolution": size, "confidence": conf, "source": source,
                             "unique_images": len(subset), "timing_samples": sum(len(case.timings) for case in subset)}
                for field in TIMINGS:
                    by_source.update({f"{field}_{key}": value for key, value in describe([
                        float(timing[field]) for case in subset for timing in case.timings]).items()})
                by_source.update({f"{field}_observations": sum(case.counts[field] for case in subset) for field in COUNTS})
                source_rows.append(by_source)
    indexed = {case.key: case for case in cases}
    for case in cases:
        if case.resolution == 640:
            continue
        baseline = indexed[case.image_id, 640, case.confidence]
        row = {"image_id": case.image_id, "source": case.source, "frame_index": case.frame_index,
               "resolution": case.resolution, "baseline_resolution": 640, "confidence": case.confidence}
        for field in TIMINGS:
            value = statistics.median(timing[field] for timing in case.timings)
            reference = statistics.median(timing[field] for timing in baseline.timings)
            row.update({f"{field}_median": value, f"{field}_baseline_median": reference,
                        f"{field}_delta_ms": value - reference,
                        f"{field}_ratio": value / reference if reference else None})
        row.update({f"{field}_delta_observations": case.counts[field] - baseline.counts[field] for field in COUNTS})
        pairs.append(row)
    return config_rows, source_rows, pairs


def url(path: Path, folder: Path) -> str:
    return quote(Path(os.path.relpath(path, folder)).as_posix(), safe="/.")


def gallery(cases: list[Case], summaries: list[dict], output: Path) -> Path:
    """Render an offline review aid; it contains no automated quality score."""
    escape = html.escape
    sections = []
    by_image = defaultdict(list)
    for case in cases:
        by_image[case.image_id].append(case)
    sources = sorted({case.source for case in cases})
    for image_id, selected in sorted(by_image.items(), key=lambda item: (item[1][0].source, item[1][0].frame_index)):
        selected.sort(key=lambda case: (case.resolution, case.confidence))
        first = selected[0]
        original_url = url(first.original, output)
        cells = []
        for case in selected:
            counts = " · ".join(f"{LABELS[field]} : {case.counts[field]}" for field in COUNTS)
            timing = statistics.median(sample["network_ms"] for sample in case.timings)
            cells.append(f'''<figure><figcaption><strong>{case.resolution} px · seuil {case.confidence:.2f}</strong>
<small>{escape(counts)}</small><small>Forward médian : {timing:.1f} ms · {len(case.timings)} passages</small></figcaption>
<a href="{url(case.annotated, output)}" target="_blank" rel="noopener"><img data-src="{url(case.annotated, output)}" alt="{escape(image_id)} : {case.resolution} px, seuil {case.confidence:.2f}" loading="lazy"></a>
<a class="data" href="{url(case.prediction, output)}">Prédictions JSON</a><a class="data" href="{url(case.report, output)}">Rapport et provenance</a></figure>''')
        target_note = ("<p class='note'>Cas signalé par l'utilisateur : casque noir près du bord haut, visibilité et attribution à examiner. Ne pas assimiler automatiquement la difficulté à une petite taille.</p>"
                       if first.source == "video3" and first.frame_index == 576 else "")
        sections.append(f'''<section data-source="{escape(first.source)}" id="{escape(image_id)}" hidden><h2>{escape(image_id)} <span>{escape(first.source)} · frame {first.frame_index}</span></h2>
<p><a href="{original_url}" target="_blank" rel="noopener">Original en pleine taille</a> · SHA256 <code>{escape(first.source_file_sha256)}</code></p>
<details><summary>Afficher l'original sans boîtes</summary><img class="original" data-src="{original_url}" loading="lazy" alt="Original sans annotations"></details>
{target_note}<div class="comparison">{''.join(cells)}</div></section>''')
    rows = []
    for summary in summaries:
        count_values = "".join(f"<td>{summary[field + '_observations']}</td>" for field in COUNTS)
        rows.append(f"<tr><th>{summary['resolution']}</th><td>{summary['confidence']:.2f}</td>"
                    f"<td>{summary['unique_images']}</td><td>{summary['timing_samples']}</td>"
                    f"<td>{summary['network_ms_median_ms']:.1f}</td><td>{summary['detector_ms_median_ms']:.1f}</td>"
                    f"{count_values}</tr>")
    heading_counts = "".join(f"<th>{escape(LABELS[field])}</th>" for field in COUNTS)
    options = "".join(f'<option value="{escape(source)}">{escape(source)}</option>' for source in sources)
    image_options = "".join(f'<option value="{escape(image_id)}" data-source="{escape(selected[0].source)}">{escape(image_id)}</option>'
                            for image_id, selected in sorted(by_image.items(), key=lambda item: (item[1][0].source, item[1][0].frame_index)))
    target = next((case.image_id for case in cases if case.source == "video3" and case.frame_index == 576), cases[0].image_id)
    document = f'''<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SafeVision V3 — revue des résolutions CPU</title><style>
:root{{font-family:system-ui,sans-serif;color:#172033;background:#f4f6f9}}body{{margin:0;padding:24px}}main{{max-width:2400px;margin:auto}}h1{{font-size:1.8rem;margin-bottom:.4rem}}p,li{{line-height:1.5}}a{{color:#145dae}}header,section{{background:white;border:1px solid #d5dce6;border-radius:10px;padding:20px;margin-bottom:24px}}[hidden]{{display:none!important}}h2 span{{font-size:1rem;font-weight:400;color:#526174}}code{{overflow-wrap:anywhere;font-size:.8rem}}.comparison{{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px;margin-top:18px}}figure{{margin:0;min-width:0;border:1px solid #d5dce6;border-radius:6px;overflow:hidden}}figcaption{{padding:10px;min-height:140px;line-height:1.4}}figcaption strong,figcaption small{{display:block}}figcaption small{{margin-top:8px;color:#526174;font-size:.8rem}}img{{display:block;width:100%;height:auto}}.original{{max-width:960px;margin-top:12px}}.data{{display:block;font-size:.8rem;padding:8px}}.note{{border-left:4px solid #ad6b12;padding:8px 12px;background:#fff7e8}}.table-wrap{{overflow-x:auto}}table{{border-collapse:collapse;font-size:.85rem}}th,td{{padding:8px 10px;border-bottom:1px solid #d5dce6;text-align:right;white-space:nowrap}}th{{text-align:left}}nav{{display:flex;gap:10px;flex-wrap:wrap;font-size:.8rem;margin:14px 0}}label{{display:block;margin-top:18px}}select,button{{font:inherit;padding:6px;max-width:100%}}.muted{{color:#526174}}@media(max-width:1600px){{.comparison{{grid-template-columns:repeat(3,minmax(0,1fr))}}}}@media(max-width:780px){{body{{padding:10px}}header,section{{padding:12px}}.comparison{{grid-template-columns:repeat(2,minmax(0,1fr))}}figcaption{{min-height:165px}}}}@media(max-width:450px){{.comparison{{grid-template-columns:1fr}}figcaption{{min-height:0}}}}
</style><main><header><h1>V3 : comparaison descriptive de 640, 960 et 1280 px</h1>
<p>Même checkpoint, mêmes images originales, seuils 0,15 / 0,25, IoU NMS 0,45. Galerie d'aide à la revue visuelle ; aucune image n'est validée comme vérité terrain par cet outil.</p>
<ul>{''.join('<li>'+escape(note)+'</li>' for note in LIMITS)}</ul>
<p class="muted">Les comptes cumulent les observations sur 30 images par réglage, prédictions du premier passage vérifiées identiques aux deux autres. Les temps portent sur 90 passages par réglage (trois répétitions de chaque image). Le forward réseau et le détecteur sont des timers imbriqués : ne pas les additionner. Aucun rendu n'entre dans le temps d'analyse.</p>
<div class="table-wrap"><table><thead><tr><th>Entrée px</th><th>Seuil</th><th>Images</th><th>Passages</th><th>Forward médian ms</th><th>Détecteur médian ms</th>{heading_counts}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<label>Source <select id="source-filter"><option value="all">Toutes les sources</option>{options}</select></label>
<label>Image à examiner <select id="image-filter">{image_options}</select></label>
<nav><button id="previous-image" type="button">Image précédente</button><button id="next-image" type="button">Image suivante</button><span id="image-position" aria-live="polite"></span></nav>
<p class="muted">Une seule image est chargée dans ses six réglages à la fois. L'original se charge uniquement à l'ouverture du volet. Aucun service externe ou CDN.</p>
<p>Revue conseillée : repartir de l'original, repérer les personnes et EPI visibles, puis comparer omissions, faux positifs et attribution au bon porteur. Séparer port non détecté, hors champ, ambiguïté et EPI au sol. Une boîte ou un score supplémentaire ne constitue pas une preuve de bon port.</p>
<p><a href="review_template.csv">Fiche de revue à compléter</a> · <a href="configuration_summary.csv">Table CSV</a> · <a href="paired_deltas_vs_640.csv">Différences appariées</a></p></header>{''.join(sections)}</main>
<noscript>Activez JavaScript pour sélectionner une image. Les PNG et les JSON restent accessibles directement dans le dossier du benchmark.</noscript>
<script>
const sourceFilter=document.getElementById('source-filter'), imageFilter=document.getElementById('image-filter');
const sections=Array.from(document.querySelectorAll('section[data-source]'));
function available(){{return Array.from(imageFilter.options).filter(option=>sourceFilter.value==='all'||option.dataset.source===sourceFilter.value);}}
function showImage(id){{
  imageFilter.value=id;
  for(const section of sections){{
    const visible=section.id===id; section.hidden=!visible;
    for(const image of section.querySelectorAll('img[data-src]')){{
      if(visible&&!image.closest('details'))image.src=image.dataset.src;
      else image.removeAttribute('src');
    }}
    if(!visible)for(const detail of section.querySelectorAll('details'))detail.open=false;
  }}
  const choices=available(), index=choices.findIndex(option=>option.value===id);
  document.getElementById('image-position').textContent=`${{index+1}} / ${{choices.length}}`;
  document.getElementById('previous-image').disabled=index<=0;
  document.getElementById('next-image').disabled=index>=choices.length-1;
}}
imageFilter.addEventListener('change',()=>showImage(imageFilter.value));
sourceFilter.addEventListener('change',()=>{{
  const choices=available();
  for(const option of imageFilter.options)option.disabled=!choices.includes(option);
  showImage(choices.some(option=>option.value===imageFilter.value)?imageFilter.value:choices[0].value);
}});
for(const [button,step] of [['previous-image',-1],['next-image',1]])document.getElementById(button).addEventListener('click',()=>{{
  const choices=available(), index=choices.findIndex(option=>option.value===imageFilter.value);showImage(choices[index+step].value);
}});
for(const detail of document.querySelectorAll('details'))detail.addEventListener('toggle',()=>{{
  const image=detail.querySelector('img'); if(detail.open&&!detail.closest('section').hidden)image.src=image.dataset.src;else image.removeAttribute('src');
}});
const requested=decodeURIComponent(location.hash.slice(1));
showImage(sections.some(section=>section.id===requested)?requested:{json.dumps(target)});
</script></html>'''
    path = output / "gallery.html"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(document)
    return path


def plots(cases: list[Case], summaries: list[dict], output: Path) -> list[str]:
    # Keep font-cache/config writes on the study drive, independently of C: TEMP.
    os.environ["MPLCONFIGDIR"] = str(output / ".matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = { .15: "#177e89", .25: "#a34d10" }
    saved = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, field in zip(axes, ("network_ms", "detector_ms", "analysis_ms")):
        for conf in CONFIDENCES:
            selected = sorted((row for row in summaries if row["confidence"] == conf), key=lambda row: row["resolution"])
            medians = [row[f"{field}_median_ms"] for row in selected]
            lower = [median - row[f"{field}_q25_ms"] for median, row in zip(medians, selected)]
            upper = [row[f"{field}_q75_ms"] - median for median, row in zip(medians, selected)]
            ax.errorbar(RESOLUTIONS, medians, yerr=[lower, upper], marker="o", capsize=5,
                        color=colors[conf], label=f"Seuil {conf:.2f}")
        ax.set(title=LABELS[field], xlabel="Entrée carrée demandée (px)", ylabel="Millisecondes par image",
               xticks=RESOLUTIONS, ylim=(0, None))
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle("V3 · CPU · médiane et intervalle interquartile des timings", fontsize=15)
    fig.supxlabel("30 images/config · 3 passages/image (n=90) · timers imbriqués, non additionnables · décodage, chargement et exports exclus", fontsize=9)
    for extension in ("png", "svg"):
        path = output / f"timing_comparison.{extension}"
        fig.savefig(path, dpi=170, facecolor="white")
        saved.append(path.name)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), layout="constrained")
    for ax, field in zip(axes.flat, COUNTS):
        for conf in CONFIDENCES:
            selected = sorted((row for row in summaries if row["confidence"] == conf), key=lambda row: row["resolution"])
            values = [row[f"{field}_observations"] for row in selected]
            offset = -.18 if conf == .15 else .18
            positions = [index + offset for index in range(3)]
            bars = ax.bar(positions, values, width=.34, color=colors[conf], label=f"Seuil {conf:.2f}")
            ax.bar_label(bars, padding=3, fontsize=8)
        ax.set(title=LABELS[field], ylabel="Observations sur 30 images", xticks=range(3), xticklabels=RESOLUTIONS)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.margins(y=.18)
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Sorties du modèle · mêmes 30 images originales par réglage", fontsize=15)
    fig.supxlabel("Comptes descriptifs ; pas des objets uniques ni une mesure de précision/rappel. Plus de détections ou de statuts verts ne prouve pas une meilleure qualité.", fontsize=9)
    for extension in ("png", "svg"):
        path = output / f"detection_and_association_counts.{extension}"
        fig.savefig(path, dpi=170, facecolor="white")
        saved.append(path.name)
    plt.close(fig)
    return saved


def load_study(folder: Path) -> tuple[list[Case], dict, list[Path]]:
    """Read the benchmark author's committed cases, never a partially filled run."""
    inputs = [folder / name for name in ("manifest.json", "summary.json", "cases.csv", "measurements.jsonl")]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads(inputs[0].read_text(encoding="utf-8"))
    summary = json.loads(inputs[1].read_text(encoding="utf-8"))
    if summary.get("status") != "completed" or manifest.get("status") != "completed":
        raise ValueError("Wait for the benchmark's completed summary")
    for path in inputs[1:]:
        expected = manifest["result_files"][path.name]
        if expected["sha256"] != sha256(path) or expected["size_bytes"] != path.stat().st_size:
            raise ValueError(f"The committed source artifact changed: {path}")
    with inputs[2].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 180:
        raise ValueError("The cases CSV must contain all 180 unique image/configuration cases")
    with inputs[3].open(encoding="utf-8") as stream:
        measurements = [json.loads(line) for line in stream if line.strip()]
    measurement_count = len(measurements)
    if measurement_count != 540:
        raise ValueError("Expected 540 recorded timed measurements")
    measured = {}
    for measurement in measurements:
        size, conf = int(measurement["input_size"]), float(measurement["confidence"])
        proof = measurement["actual_forward"]
        if (proof["shape"] != [1, 3, size, size] or proof["device"] != "cpu"
                or proof["dtype"] != "torch.float32" or proof["threads"] != 4):
            raise ValueError("A recorded actual forward violates the CPU/BCHW/FP32 contract")
        key = measurement["case_id"], size, conf, int(measurement["repeat"])
        if key in measured:
            raise ValueError("Duplicate timed case/repeat")
        measured[key] = measurement
    model_hashes = {row["model_sha256"] for row in rows}
    if len(model_hashes) != 1:
        raise ValueError("The checkpoint differs between configurations")
    counter_fields = {"persons": "people", "hardhats": "hardhats", "vests": "vests",
                      "compliant": "detected_compliant", "review": "to_review",
                      "unassigned": "unassigned_equipment", "ambiguous": "ambiguous_equipment",
                      "ambiguous_people": "ambiguous_people"}
    file_hash_cache = {}
    cases = []
    for row in rows:
        if row["repeated_predictions_equal"].lower() not in ("true", "1"):
            raise ValueError(f"Repeated predictions differ; do not silently choose a count: {row['case_id']}")
        if len({row[f"prediction_sha256_r{repeat}"] for repeat in range(1, 4)}) != 1:
            raise ValueError(f"Repeated prediction hashes disagree: {row['case_id']}")
        if (int(row["threads"]) != 4 or row["tracking"].lower() not in ("false", "0")
                or not math.isclose(float(row["nms_iou"]), .45, abs_tol=1e-12)):
            raise ValueError("CPU4 / tracking=False / IoU=.45 experimental contract violated")
        if row["mode"] != "detailed" or row["checkpoint"] != "best_v3.pt" or row["architecture"] != "YOLOv8s":
            raise ValueError("The CSV is not the intended V3 checkpoint experiment")
        for repeat in range(1, 4):
            measurement = measured[row["case_id"], int(row["input_size"]), float(row["confidence"]), repeat]
            if (measurement["rgb_sha256"] != row["rgb_sha256"] or measurement["model_sha256"] != row["model_sha256"]
                    or measurement["tracking"] is not False or measurement["nms_iou"] != .45
                    or measurement["prediction_sha256"] != row[f"prediction_sha256_r{repeat}"]):
                raise ValueError("The measurements and cases CSV disagree on provenance/predictions")
            for field in TIMINGS:
                if float(row[f"{field}_r{repeat}"]) != float(measurement[field]):
                    raise ValueError("The measurements and cases CSV disagree on timing")
            if any(int(row[source_field]) != measurement["counts"][source_field] for source_field in counter_fields.values()):
                raise ValueError("Repeated output counters differ; no arbitrary deduplication is permitted")
        original = Path(row["image_path"]).resolve()
        if original not in file_hash_cache:
            file_hash_cache[original] = sha256(original)
        if file_hash_cache[original] != row["source_sha256"]:
            raise ValueError(f"Source PNG changed: {original}")
        artifact_paths = {}
        for key in ("annotation_path", "prediction_path", "report_json"):
            path = (folder / row[key]).resolve()
            path.relative_to(folder)
            if not path.is_file():
                raise FileNotFoundError(path)
            artifact_paths[key] = path
        report = json.loads(artifact_paths["report_json"].read_text(encoding="utf-8"))
        model = report["model"]
        if int(model["input_size"]) != int(row["input_size"]) or model["sha256"] != row["model_sha256"]:
            raise ValueError("Per-case report labels the producing model incorrectly")
        cases.append(Case(image_id=row["case_id"], source=row["source_id"], frame_index=int(row["frame_index"]),
            resolution=int(row["input_size"]), confidence=float(row["confidence"]), original=original,
            annotated=artifact_paths["annotation_path"], prediction=artifact_paths["prediction_path"], report=artifact_paths["report_json"],
            counts={field: int(row[source_field]) for field, source_field in counter_fields.items()},
            timings=tuple({field: float(row[f"{field}_r{repeat}"]) for field in TIMINGS} for repeat in range(1, 4)),
            source_file_sha256=row["source_sha256"]))
    return cases, {"manifest": manifest, "benchmark_summary": summary,
                   "model_sha256": next(iter(model_hashes)), "measurements_recorded": measurement_count,
                   "counter_source": "one identical prediction per case; all three prediction hashes checked",
                   "report_model_resolution_and_hash_checked": True}, inputs


def run(args) -> int:
    study = args.study.resolve()
    output = args.output.resolve()
    output.relative_to(ROOT / "outputs")
    if output.exists():
        raise FileExistsError("Choose a fresh output directory to preserve the source evidence")
    cases, provenance, inputs = load_study(study)
    validate_cases(cases, repeats=3)
    summaries, by_source, paired = summarize(cases)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "configuration_summary.csv", summaries)
    write_csv(output / "source_summary.csv", by_source)
    write_csv(output / "paired_deltas_vs_640.csv", paired)
    references = [{"image_id": case.image_id, "resolution": case.resolution, "confidence": case.confidence,
                   "original": str(case.original), "original_sha256": case.source_file_sha256,
                   "annotation": str(case.annotated), "annotation_sha256": sha256(case.annotated),
                   "prediction": str(case.prediction), "prediction_file_sha256": sha256(case.prediction),
                   "report": str(case.report), "report_sha256": sha256(case.report)} for case in cases]
    write_csv(output / "gallery_asset_references.csv", references)
    reviews = [{"image_id": case.image_id, "source": case.source, "frame_index": case.frame_index,
                "resolution": case.resolution, "confidence": case.confidence,
                "human_review_status": "not_reviewed", "omitted_visible_people": "", "omitted_visible_ppe": "",
                "false_positive_boxes": "", "incorrect_owner_associations": "", "uncertainty_or_out_of_view": "",
                "paired_visual_conclusion_vs_640_same_threshold": "", "reviewer": "", "reviewed_at": "", "notes": ""}
               for case in cases]
    write_csv(output / "review_template.csv", reviews)
    gallery(cases, summaries, output)
    if not args.no_plots:
        plots(cases, summaries, output)
    artifacts = [{"path": path.name, "sha256": sha256(path), "bytes": path.stat().st_size}
                 for path in sorted(output.iterdir()) if path.is_file()]
    write_json(output / "summary.json", {"version": VERSION, "status": "completed_descriptive_only",
        "created_at": datetime.now(timezone.utc).isoformat(), "script_sha256": sha256(Path(__file__)),
        "inference_performed": False, "ground_truth_metrics_computed": False, "production_modified": False,
        "source": provenance, "source_artifacts": [{"path": str(path), "sha256": sha256(path)} for path in inputs],
        "unique_images": 30, "configuration_cases": len(cases), "timing_samples": sum(len(case.timings) for case in cases),
        "configuration_summary": summaries, "limits": LIMITS, "artifacts": artifacts})
    print(json.dumps({"status": "completed_descriptive_only", "cases": len(cases), "output": str(output)}, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
