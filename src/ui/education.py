"""Sourced validation, final test, learning history and local CPU analytics."""

from functools import lru_cache
from html import escape
import json
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.i18n import choose, tr, number
from src.model_performance import (
    MODEL_COMPARISON, VALIDATION_BY_CLASS, VALIDATION_TEST, BY_CLASS, FINAL_TEST_V2,
    VALIDATION_DATASET, TEST_DATASET, RESULTS_DIR, COMPARISON_FIGURE,
    FINAL_TEST_ARTIFACTS, TRAINING_ARTIFACTS, training_history,
)
from src.model_registry import get_profile
from src.final_validation_results import final_results, MODEL_LABELS, CPU_RESULTS_PATH
from src.utils import ROOT, sha256_file
from src.ui.components import page_header, section_title, pipeline_diagram, table, note, error_message
from src.ui.design import plot_theme, icon


COLORS = {"V1": "#60A5FA", "V2": "#2563EB", "V3": "#10B981", "V4": "#A855F7"}


def _plot(figure, title, height=350, grouped=False):
    layout = {"title": title}
    if grouped:
        layout["barmode"] = "group"
    st.plotly_chart(plot_theme(figure, height=height, **layout), width="stretch", theme=None,
                    config={"displayModeBar": False, "responsive": True})


def _metric_name(metric, language):
    base = metric.split(" (")[0]
    return {"Precision": tr("metric_precision", language), "Recall": tr("metric_recall", language)}.get(base, base)


def _class_name(name, language):
    return tr({"Hardhat": "hardhat_class", "Person": "person_class", "Safety Vest": "vest_class"}[name], language)


def _formatted(frame, language, class_column=False):
    displayed = frame.copy()
    if class_column:
        displayed["Class"] = displayed["Class"].map(lambda name: _class_name(name, language))
    renamed = {"Class": tr("class_header", language), "Version": choose(language, "Version", "Version"),
               "Model": choose(language, "Modèle", "Model"),
               "Input size": choose(language, "Entrée (px)", "Input (px)"),
               "Architecture": choose(language, "Architecture", "Architecture"),
               "CPU Colab (ms)": "CPU Colab (ms)",
               "Inference FPS Colab": choose(language, "FPS Colab · inférence", "Colab inference FPS"),
               "Size (MB)": choose(language, "Taille (Mo)", "Size (MB)")}
    for column in displayed.columns:
        if column.endswith(" (%)"):
            displayed[column] = displayed[column].map(lambda value: number(value, language, 2) + " %")
            renamed[column] = _metric_name(column, language) + " (%)"
        elif column in {"CPU Colab (ms)", "Inference FPS Colab", "Size (MB)"}:
            displayed[column] = displayed[column].map(lambda value: number(value, language, 2))
    return displayed.rename(columns=renamed)


def _bar(figure, name, x, y, language, color):
    values = list(y)
    figure.add_trace(go.Bar(name=name, x=list(x), y=values, marker_color=color,
        text=[number(value, language, 2) for value in values], textposition="auto",
        hovertemplate="%{x}<br>%{text}<extra>%{fullData.name}</extra>"))


def _validation(language):
    section_title(choose(language, "Trois expériences, un même jeu de validation", "Three experiments, one validation set"),
                  choose(language, "114 images · 286 instances · évaluations Colab archivées", "114 images · 286 instances · archived Colab evaluations"))
    metrics = ["Precision (%)", "Recall (%)", "mAP50 (%)", "mAP50-95 (%)"]
    figure = go.Figure()
    for _, row in MODEL_COMPARISON.iterrows():
        _bar(figure, row["Version"], [_metric_name(metric, language) for metric in metrics],
             [row[metric] for metric in metrics], language, COLORS[row["Version"]])
    figure.update_yaxes(range=[0, 105], title="%")
    _plot(figure, choose(language, "Détection d'objets · validation", "Object detection · validation"), grouped=True)
    table(_formatted(MODEL_COMPARISON[["Version", "Architecture", "Input size", *metrics]], language))
    st.caption("Source : comparaison_V1_V2_V3.csv · " +
               choose(language, "Les arrondis sont réservés à l'affichage.", "Values are rounded for display only."))
    v1, v2, v3 = [MODEL_COMPARISON.set_index("Version").loc[version] for version in ("V1", "V2", "V3")]
    gain = number(v2["Recall (%)"] - v1["Recall (%)"], language, 2)
    note(choose(language,
        f"Pourquoi V2 par défaut : +{gain} points de rappel face à V1, avec le modèle compact YOLOv8n. V3 obtient la meilleure mAP50-95, mais ses poids sont plus volumineux et son inférence CPU Colab est plus lente. Le choix d'un mode ne garantit pas le meilleur résultat sur chaque image.",
        f"Why V2 is the default: +{gain} recall points over V1 while retaining the compact YOLOv8n model. V3 has the highest mAP50-95, but larger weights and slower archived Colab CPU inference. No mode guarantees the best result on every image."), "info", "cpu")

    section_title(choose(language, "Comparaison par classe · validation", "Per-class comparison · validation"))
    class_metric = st.selectbox(choose(language, "Métrique par classe", "Per-class metric"),
        ["Precision (%)", "Recall (%)", "AP50 (%)", "AP50-95 (%)"],
        format_func=lambda value: _metric_name(value, language) + " (%)", key="performance_validation_metric")
    figure = go.Figure()
    for version in ("V1", "V2", "V3"):
        rows = VALIDATION_BY_CLASS[VALIDATION_BY_CLASS["Version"] == version]
        _bar(figure, version, [_class_name(name, language) for name in rows["Class"]], rows[class_metric], language, COLORS[version])
    figure.update_yaxes(range=[0, 105], title="%")
    _plot(figure, _metric_name(class_metric, language) + " · Validation", grouped=True)
    table(_formatted(VALIDATION_BY_CLASS.drop(columns="Model"), language, class_column=True))
    st.caption("Source : comparaison_par_classe.csv · " + choose(language, "Validation uniquement, pas le test final.", "Validation only, separate from the final test."))

    section_title(choose(language, "Vitesse Colab et taille des poids", "Colab speed and checkpoint size"))
    left, right = st.columns(2)
    for column, title, unit, container in (
        ("CPU Colab (ms)", choose(language, "Inférence CPU · Colab", "CPU inference · Colab"), "ms", left),
        ("Size (MB)", choose(language, "Poids · taille décimale", "Weights · decimal size"), choose(language, "Mo", "MB"), right),
    ):
        figure = go.Figure(go.Bar(x=MODEL_COMPARISON["Version"], y=MODEL_COMPARISON[column],
            marker_color=[COLORS[version] for version in MODEL_COMPARISON["Version"]],
            text=[number(value, language, 2) for value in MODEL_COMPARISON[column]], textposition="auto"))
        figure.update_yaxes(title=unit, rangemode="tozero")
        with container:
            _plot(figure, title, height=320)
    table(_formatted(MODEL_COMPARISON[["Version", "CPU Colab (ms)", "Inference FPS Colab", "Size (MB)"]], language))
    st.caption(choose(language,
        "Temps archivés sur Colab, distincts des mesures locales. 1 Mo = 1 000 000 octets. L'ancien CSV V1/V2 conserve un autre passage CPU, sans mélange des résultats.",
        "Archived Colab timings, separate from local measurements. 1 MB = 1,000,000 bytes. The older V1/V2 CSV retains a different CPU run; these timings are not mixed."))
    if COMPARISON_FIGURE.is_file():
        with st.expander(choose(language, "Figure comparative reconstruite depuis le CSV", "Comparison figure recreated from the CSV")):
            st.image(str(COMPARISON_FIGURE), caption="comparaison_performances.png · Matplotlib · comparaison_V1_V2_V3.csv")


def _test(language):
    section_title(choose(language, "Évaluation finale du modèle principal V2", "Final evaluation of the primary V2 model"),
                  choose(language, "82 images de test · 345 instances · aucune métrique de test fournie pour V1 ou V3", "82 test images · 345 instances · no test metrics supplied for V1 or V3"))
    figure = go.Figure()
    names = [_metric_name(metric, language) for metric in VALIDATION_TEST["Metric"]]
    for column, title, color in (("Validation (%)", "Validation V2 · 114 images", "#60A5FA"),
                                 ("Test (%)", "Test V2 · 82 images", "#2563EB")):
        _bar(figure, title, names, VALIDATION_TEST[column], language, color)
    figure.update_yaxes(range=[0, 105], title="%")
    _plot(figure, choose(language, "V2 · validation et test séparés", "V2 · separate validation and test splits"), grouped=True)
    displayed = VALIDATION_TEST.copy()
    displayed["Metric"] = names
    for column in ("Validation (%)", "Test (%)"):
        displayed[column] = displayed[column].map(lambda value: number(value, language, 2) + " %")
    table(displayed.rename(columns={"Metric": choose(language, "Métrique", "Metric")}))
    st.caption("Source : resultats_finaux_test_V2.csv · CPU Colab : " + number(FINAL_TEST_V2["CPU Colab (ms)"], language, 2) + " ms")
    section_title(choose(language, "Résultats par classe · test V2", "Per-class results · V2 test"))
    table(_formatted(BY_CLASS, language, class_column=True))
    note(choose(language,
        "Les scores globaux proviennent du CSV de test. Les scores de test par classe et les comptages des jeux ont été fournis dans la demande de finalisation. L'AP50-95 de test par classe n'a pas été fourni. Ces scores évaluent les objets, pas la justesse des associations PPE.",
        "Global scores come from the test CSV. Final per-class test scores and dataset counts were supplied in the finalization request. Per-class test AP50-95 was not supplied. These scores evaluate objects, not PPE association accuracy."), "info", "file-text")
    section_title(choose(language, "Courbes et matrices authentiques", "Authentic curves and confusion matrices"))
    labels = {
        "confusion_matrix": choose(language, "Matrice de confusion", "Confusion matrix"),
        "confusion_matrix_normalized": choose(language, "Matrice de confusion normalisée", "Normalized confusion matrix"),
        "BoxPR_curve": choose(language, "Courbe précision / rappel", "Precision / recall curve"),
        "BoxP_curve": choose(language, "Précision selon la confiance", "Precision over confidence"),
        "BoxR_curve": choose(language, "Rappel selon la confiance", "Recall over confidence"),
        "BoxF1_curve": choose(language, "F1 selon la confiance", "F1 over confidence"),
    }
    available = [name for name in labels if name in FINAL_TEST_ARTIFACTS]
    if available:
        selected = st.selectbox(choose(language, "Courbe de test", "Test artifact"), available,
                                format_func=lambda value: labels[value], key="performance_test_artifact")
        st.image(str(FINAL_TEST_ARTIFACTS[selected]), caption="Final_Test_V2/" + FINAL_TEST_ARTIFACTS[selected].name)
    if st.checkbox(choose(language, "Voir les lots annotés du test", "Show annotated test batches"), key="performance_show_batches"):
        batch = st.selectbox(choose(language, "Lot", "Batch"), [0, 1, 2], key="performance_test_batch")
        for col, kind, label in zip(st.columns(2), ("labels", "pred"),
                (choose(language, "Annotations du dataset", "Dataset annotations"), choose(language, "Prédictions V2", "V2 predictions"))):
            path = FINAL_TEST_ARTIFACTS.get(f"val_batch{batch}_{kind}")
            if path:
                col.image(str(path), caption=label + " · " + path.name)


def _learning(language):
    from ultralytics.utils import YAML
    section_title(choose(language, "Historique d'apprentissage réel", "Actual learning history"),
                  choose(language, "Historiques enregistrés sur Google Colab.", "Recorded Google Colab histories."))
    versions = list(TRAINING_ARTIFACTS)
    version = st.selectbox(choose(language, "Expérience", "Experiment"), versions, index=versions.index("V4") if "V4" in versions else 1, key="performance_learning_version")
    history = training_history(version)
    source = TRAINING_ARTIFACTS[version]
    args = YAML.load(source["args"])
    st.caption(f"{version} · {len(history)} epochs · " + source["history"].relative_to(ROOT).as_posix())
    loss = st.selectbox(choose(language, "Composante de perte", "Loss component"), ["box", "cls", "dfl"],
        format_func=lambda value: {"box": choose(language, "Localisation des boîtes", "Box localization"),
                                  "cls": choose(language, "Classification", "Classification"), "dfl": "Distribution Focal Loss"}[value],
        key="performance_learning_loss")
    losses, metrics = st.columns(2)
    figure = go.Figure()
    for split, label, color in (("train", choose(language, "Entraînement", "Training"), "#2563EB"), ("val", "Validation", "#10B981")):
        figure.add_trace(go.Scatter(x=history["epoch"], y=history[f"{split}/{loss}_loss"], mode="lines", name=label,
                                    line=dict(color=color, width=2)))
    figure.update_xaxes(title="Epoch")
    figure.update_yaxes(title=choose(language, "Perte", "Loss"), rangemode="tozero")
    with losses:
        _plot(figure, choose(language, "Pertes entraînement / validation", "Training / validation loss"))
    figure = go.Figure()
    for metric, column, color in (("Precision", "precision", "#60A5FA"), ("Recall", "recall", "#2563EB"),
                                  ("mAP50", "mAP50", "#10B981"), ("mAP50-95", "mAP50-95", "#F59E0B")):
        figure.add_trace(go.Scatter(x=history["epoch"], y=history[f"metrics/{column}(B)"] * 100,
            mode="lines", name=_metric_name(metric, language), line=dict(color=color, width=2)))
    figure.update_xaxes(title="Epoch")
    figure.update_yaxes(title="%", range=[0, 105])
    with metrics:
        _plot(figure, choose(language, "Métriques de validation par epoch", "Per-epoch validation metrics"))
    st.caption(choose(language,
        "Ces courbes proviennent de results.csv. Les mesures par epoch et l'évaluation finale des checkpoints sont distinctes ; le dernier epoch n'est pas substitué aux scores finaux.",
        "These curves come from results.csv. Per-epoch metrics and the final checkpoint evaluation are distinct; the last epoch is not substituted for final scores."))
    with st.expander(choose(language, "Figure originale d'apprentissage", "Original learning figure")):
        st.image(str(source["figure"]), caption=f"{version}/results.png · " + choose(language, "fichier original de l'archive", "original archive file"))
    section_title(choose(language, "Paramètres archivés", "Archived settings"))
    fields = ["model", "imgsz", "epochs", "batch", "optimizer", "lr0", "patience", "seed", "pretrained", "freeze", "mosaic", "mixup", "fliplr"]
    table(pd.DataFrame({choose(language, "Paramètre", "Parameter"): fields,
                        tr("value_header", language): [str(args.get(key)) for key in fields]}))
    with st.expander(choose(language, "Configuration originale complète · args.yaml", "Full original configuration · args.yaml")):
        st.code(source["args"].read_text(encoding="utf-8"), language="yaml")
    section_title(tr('ui_from_image_to_result_af5aef', language))
    pipeline_diagram(language)
    explanations = [
        (tr('ui_preprocessing_normalization_d7a06b', language), tr('ui_correct_exif_orientation_rgb_bgr_conversion_for_opencv_8117c2', language)),
        (tr('ui_backbone_neck_detection_head_07f9a8', language), tr('ui_the_convolutional_backbone_uses_c2f_blocks_and_sppf_to_83f381', language)),
        (tr('ui_feature_maps_transfer_learning_fine_tuning_7f575c', language), choose(language,
            "Les cartes de caractéristiques sont des activations convolutionnelles apprises. Les configurations utilisent yolov8n.pt pour V1/V2 et yolov8s.pt pour V3/V4, préentraînés sur COCO puis affinés pour les trois classes PPE. pretrained=true et freeze=null sont archivés.",
            "Feature maps are learned convolutional activations. The configurations start from COCO-pretrained yolov8n.pt for V1/V2 and yolov8s.pt for V3/V4, then fine-tune on the three PPE classes. pretrained=true and freeze=null are archived.")),
        (tr('ui_reading_the_metrics_483bf6', language), tr('ui_precision_fraction_of_positive_predictions_that_are_co_43f93b', language)),
    ]
    for title, text in explanations:
        with st.expander(title):
            st.write(text)
    legacy = ROOT / "models/training"
    feature_maps = sorted(legacy.glob("feature_maps*.png"))[:12]
    if feature_maps:
        with st.expander(choose(language, "Cartes de caractéristiques locales", "Local feature maps")):
            st.caption(choose(language,
                "Visualisations locales conservées. Leur présence ne prouve pas qu'elles proviennent de l'expérience actuellement sélectionnée.",
                "Retained local visualizations. Their presence does not establish that they belong to the currently selected experiment."))
            for path in feature_maps:
                st.image(str(path), caption=path.name)


@lru_cache(maxsize=6)
def _checkpoint_hash(path, modified, size):
    return sha256_file(path)


def _benchmark_rows(payload, language):
    if payload.get("measurement_origin") != "this_local_computer_NOT_Colab":
        raise ValueError("Expected an explicitly local benchmark")
    rows = []
    for mode in payload['models']:
        profile = get_profile(mode)
        entry = payload["models"][mode]
        recorded = entry["model"]
        stat = profile.path.stat()
        actual_hash = _checkpoint_hash(profile.path, stat.st_mtime_ns, stat.st_size)
        if (recorded["sha256"] != actual_hash or recorded["input_size"] != profile.input_size
                or entry["network_input"] != [profile.input_size] * 2
                or recorded["architecture"] != profile.architecture or recorded["mode"] != mode
                or recorded["threads"] != payload["threads"]):
            raise ValueError(f"Benchmark provenance differs from the current {mode} checkpoint/configuration")
        record = {"Mode": tr("mode_" + mode, language), "key": mode, "entry": entry}
        for key in ("network_inference", "complete_detector", "analysis_including_association_and_annotation"):
            if any(not math.isfinite(entry[key][statistic]) or entry[key][statistic] < 0 for statistic in ("mean_ms", "p95_ms")):
                raise ValueError("Invalid benchmark timing distribution")
        rows.append(record)
    return rows


def _cpu(language):
    section_title(choose(language, "Mesures CPU locales", "Local CPU measurements"),
                  choose(language, "Latence mesurée sur cet ordinateur, distincte de l'accuracy et des temps Colab", "Latency measured on this computer, separate from accuracy and Colab timings"))
    path = CPU_RESULTS_PATH if CPU_RESULTS_PATH.is_file() else ROOT / "docs/final_benchmark.json"
    if not path.is_file():
        note(choose(language,
            "Le benchmark local final des trois modes n'est pas encore disponible. Les valeurs Colab présentées ailleurs ne décrivent pas cet ordinateur.",
            "The final local three-mode benchmark is not available yet. Colab values shown elsewhere do not describe this computer."), "info", "cpu")
    else:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = _benchmark_rows(payload, language)
            st.caption(str(payload["cpu"]) + " · " + str(payload["threads"]) + " threads CPU · " + str(payload["measured_at"]))
            st.caption(choose(language, "Passages mesurés par mode : ", "Measured runs per mode: ") +
                " · ".join(row["Mode"] + " " + str(row["entry"]["measured_runs"]) for row in rows) +
                " · " + choose(language, "échauffements par modèle/image : ", "warm-up runs per model/image: ") + str(payload["warmup_runs_per_model_per_input"]))
            statistic = st.radio(choose(language, "Statistique de latence", "Latency statistic"), ["mean_ms", "p95_ms"],
                format_func=lambda value: choose(language, "Moyenne", "Mean") if value == "mean_ms" else "P95",
                horizontal=True, key="performance_cpu_statistic")
            figure = go.Figure()
            labels = [row["Mode"] for row in rows]
            stages = [
                ("network_inference", choose(language, "Réseau seul", "Network only"), "#60A5FA"),
                ("complete_detector", choose(language, "Détecteur complet", "Complete detector"), "#2563EB"),
                ("analysis_including_association_and_annotation", choose(language, "Analyse complète", "Complete analysis"), "#10B981"),
            ]
            for key, label, color in stages:
                _bar(figure, label, labels, [row["entry"][key][statistic] for row in rows], language, color)
            figure.update_yaxes(title="ms", rangemode="tozero")
            _plot(figure, choose(language, "Latence CPU locale", "Local CPU latency"), grouped=True, height=370)
            displayed = []
            for row in rows:
                entry = row["entry"]
                values = {choose(language, "Mode", "Mode"): row["Mode"]}
                for key, label, _ in stages:
                    values[label + " · ms"] = number(entry[key]["mean_ms"], language, 2)
                values["P95 · ms"] = number(entry["analysis_including_association_and_annotation"]["p95_ms"], language, 2)
                values[choose(language, "FPS analyse", "Analysis FPS")] = number(entry["analysis_throughput_fps"], language, 2)
                values[choose(language, "Passages", "Runs")] = entry["measured_runs"]
                displayed.append(values)
            table(pd.DataFrame(displayed))
            note(choose(language,
                "Réseau : passage avant seul. Détecteur : prétraitement, réseau et NMS. Analyse : détecteur, association PPE et annotation. Chargement, échauffement, décodage des fichiers, interface, exports et encodage vidéo sont exclus de ces latences. Les FPS d'analyse ne sont pas une promesse de FPS webcam.",
                "Network: forward pass only. Detector: preprocessing, network and NMS. Analysis: detector, PPE association and annotation. Loading, warm-up, file decoding, UI, exports and video encoding are excluded. Analysis FPS do not promise webcam FPS."), "info", "cpu")
            with st.expander(choose(language, "Protocole, entrées et empreintes vérifiées", "Protocol, inputs and verified checksums")):
                st.caption(choose(language,
                    "Les empreintes SHA-256, architectures, résolutions et nombres de threads ont été rapprochés des modèles chargés. L'ordre des modèles alterne pendant les mesures.",
                    "Checkpoint hashes, architectures, resolutions and thread counts match the loaded models. Model order rotates during measurement."))
                st.json(payload)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            error_message(choose(language,
                "Les mesures locales ne peuvent pas être affichées : le fichier est incomplet ou sa provenance ne correspond plus aux modèles actuels.",
                "Local measurements cannot be shown: the file is incomplete or its provenance no longer matches the current models."), exc, language)
    section_title(choose(language, "Référence Colab · comparaison séparée", "Colab reference · separate comparison"))
    table(_formatted(MODEL_COMPARISON[["Version", "CPU Colab (ms)", "Inference FPS Colab", "Size (MB)"]], language))
    st.caption(choose(language,
        "Matériel et protocoles différents : aucun calcul de gain local/Colab n'est présenté. Les scènes générées du benchmark local vérifient la latence, sans mesurer une précision terrain.",
        "Different hardware and protocols: no local-versus-Colab speedup is claimed. Generated scenes in the local benchmark measure latency, not field accuracy."))


def _current_detection_results(payload, language):
    evaluation = payload['independent28']
    section_title(choose(language, "Comparaison des quatre modèles", "Four-model comparison"),
                  choose(language, "28 images et annotations revues par IA, résultats provisoires", "28 images with AI-reviewed annotations, provisional results"))
    st.caption(choose(language,
        "Entrée 640 × 640 pour les quatre modèles, CPU 4 threads, confiance 0,25, NMS 0,45, correspondance IoU 0,50. AP calculée avec confiance minimale 0,001 et dix IoU de 0,50 à 0,95.",
        "All four models use 640 × 640, CPU 4 threads, confidence 0.25, NMS 0.45 and matching IoU 0.50. AP uses confidence floor 0.001 and ten IoUs from 0.50 to 0.95."))
    columns = {'mode': 'Version', 'tp': 'TP', 'fp': 'FP', 'fn': 'FN', 'support': choose(language, 'Objets', 'Objects'),
               'precision': 'Precision (%)', 'recall': 'Recall (%)', 'f1': 'F1 (%)',
               'map50': 'mAP50 (%)', 'map50_95': 'mAP50-95 (%)'}
    frame = pd.DataFrame(evaluation['global_metrics'])[list(columns)].rename(columns=columns)
    frame['Version'] = frame['Version'].map(MODEL_LABELS)
    for column in frame.columns:
        if column.endswith('(%)'):
            frame[column] = frame[column] * 100
    figure = go.Figure()
    for _, row in frame.iterrows():
        _bar(figure, row['Version'], ['Precision', 'Recall', 'F1', 'mAP50', 'mAP50-95'],
             [row[name + ' (%)'] for name in ['Precision', 'Recall', 'F1', 'mAP50', 'mAP50-95']], language, COLORS[row['Version']])
    figure.update_yaxes(range=[0, 105], title='%')
    _plot(figure, choose(language, 'Réserve indépendante, référence IA provisoire', 'Independent reserve, provisional AI reference'), grouped=True)
    table(frame.round(2))
    selected = st.selectbox(choose(language, 'Résultats par classe du modèle', 'Per-class model results'), list(MODEL_LABELS),
                            index=3, format_func=MODEL_LABELS.get, key='performance_final_class_model')
    rows = [row for row in evaluation['class_metrics'] if row['mode'] == selected]
    class_frame = pd.DataFrame(rows)[['class_name', 'tp', 'fp', 'fn', 'support', 'precision', 'recall', 'f1', 'ap50', 'ap50_95']]
    class_frame['class_name'] = class_frame['class_name'].map(lambda name: _class_name(name, language))
    for name in ['precision', 'recall', 'f1', 'ap50', 'ap50_95']:
        class_frame[name] = (class_frame[name] * 100).round(2)
    table(class_frame.rename(columns={'class_name': choose(language, 'Classe', 'Class'), 'support': choose(language, 'Objets', 'Objects'),
                                      'precision': 'Precision (%)', 'recall': 'Recall (%)', 'f1': 'F1 (%)',
                                      'ap50': 'AP50 (%)', 'ap50_95': 'AP50-95 (%)'}))
    support = evaluation['global_metrics'][0]['support']
    ignored = evaluation['global_metrics'][0]['ignored_gt']
    note(choose(language,
        f"La référence comprend {support} objets évalués et {ignored} zones ambiguës ignorées selon la classe. Les images viennent de six groupes de sources. Évaluation assistée par IA, avec zéro signature humaine et aucune revue humaine indépendante. Le score global P/R/F1 agrège les objets, la mAP moyenne les AP des classes.",
        f"The reference includes {support} evaluated objects and {ignored} ambiguous regions ignored by class. Images come from six source groups. AI-assisted evaluation with zero human signatures and no independent human review. Global P/R/F1 pools object counts, while mAP averages class AP."), 'info', 'file-text')
    section_title(choose(language, 'Casques sombres et associations', 'Dark hardhats and associations'))
    dark = [row for row in evaluation['strata'] if row['tag'] == 'helmet_color' and row['value'] == 'dark']
    table(pd.DataFrame([{'Version': MODEL_LABELS[row['mode']], 'TP': row['tp'], 'FN': row['fn'],
                         'Recall (%)': round(row['recall'] * 100, 2), choose(language, 'Objets', 'Objects'): row['support']} for row in dark]))
    association = pd.DataFrame(evaluation['association_metrics'])
    association['mode'] = association['mode'].map(MODEL_LABELS)
    table(association[['mode', 'tp_links', 'fp_links', 'fn_links', 'reference_links', 'unassigned_equipment_detections']].rename(
        columns={'mode': 'Version', 'tp_links': 'TP liens', 'fp_links': 'FP liens', 'fn_links': 'FN liens',
                 'reference_links': choose(language, 'Liens attendus', 'Expected links'),
                 'unassigned_equipment_detections': choose(language, 'EPI non associés', 'Unassigned PPE')}))
    st.caption(choose(language, 'Les liens sont rapprochés des relations annotées. Le statut « Conforme détecté » indique deux équipements détectés et associés.',
                             'Links are matched to annotated ownership. “Detected compliant” indicates two detected and assigned equipment items.'))
    st.download_button(choose(language, 'Exporter les mesures des quatre modèles', 'Export four-model measurements'),
                       data=json.dumps(evaluation, ensure_ascii=False, indent=2).encode('utf-8'),
                       file_name='safevision-final-validation-PRELIMINARY.json', mime='application/json', key='download_final_validation')


def _current_diagnostic(payload, language):
    section_title(choose(language, 'Diagnostic des 30 frames', '30-frame diagnostic'))
    st.caption(choose(language, 'Trois clips, 140 objets, référence provisoire. V1 utilise 416 px et V2/V3/V4 utilisent 640 px.',
                             'Three clips, 140 objects, provisional reference. V1 uses 416 px and V2/V3/V4 use 640 px.'))
    rows = []
    for row in payload['diagnostic30']['global_metrics']:
        rows.append({'Version': MODEL_LABELS[row['mode']], 'TP': row['tp'], 'FP': row['fp'], 'FN': row['fn'],
                     'Precision (%)': row['precision'] * 100, 'Recall (%)': row['recall'] * 100, 'F1 (%)': row['f1'] * 100})
    table(pd.DataFrame(rows).round(2))
    note(choose(language,
        'Sur ce diagnostic, V4 obtient 92,37 % de F1 global et manque les dix occurrences de casques sombres. Les frames intermédiaires de video3 présentent aussi des personnes manquées et des gilets non associés.',
        'On this diagnostic V4 reaches 92.37% global F1 and misses all ten dark-hardhat occurrences. Intermediate video3 frames also contain missed people and unassigned vests.'), 'warning')


def _current_videos(payload, language):
    section_title(choose(language, 'Trois vidéos réelles', 'Three real videos'),
                  choose(language, '12 passages et 4 300 frames analysées', '12 runs and 4,300 analyzed frames'))
    rows = []
    for job in payload['videos']['jobs']:
        rows.append({'Video': job['source_id'], 'Version': MODEL_LABELS[job['mode']],
                     'Frames': job['frames_analyzed'], choose(language, 'Temps (s)', 'Time (s)'): round(job['wall_seconds'], 2),
                     'FPS': round(job['processing_fps'], 2),
                     choose(language, 'Personnes cumulées', 'Cumulative person detections'): job['detection_totals']['person']})
    table(pd.DataFrame(rows))
    st.caption(choose(language,
        'Confiance 0,25, NMS 0,45, N=1, suivi désactivé. Le débit mural comprend rendu et export. Les vidéos gardent leurs frames, leurs cadences et leurs durées.',
        'Confidence 0.25, NMS 0.45, N=1, tracking disabled. Wall throughput includes rendering and export. Videos retain frame counts, frame rates and durations.'))
    note(choose(language,
        'Le passage video3/V2 contient deux appels chronométrés de 222,33 s et 2 350,81 s. La cause reste indéterminée. Ce temps brut est signalé pour l’interprétation du tableau. Les vidéos complètes disposent de comptages de détection, leur annotation exhaustive reste à réaliser pour mesurer une précision vidéo.',
        'The video3/V2 run contains timed calls lasting 222.33 s and 2,350.81 s. Their cause is undetermined. This raw timing is flagged for interpreting the table. Full videos have detection counts, exhaustive annotations would be needed to measure video accuracy.'), 'warning')
    repeat = payload.get('video_timing_repeat')
    if repeat:
        st.info(choose(language,
            f"Le contrôle répété V2/video3 analyse {repeat['frames_analyzed']} frames en {repeat['wall_seconds']:.2f} s, à {repeat['processing_fps']:.2f} FPS. Les comptes et associations reproduisent le passage initial.",
            f"The V2/video3 timing repeat analyzes {repeat['frames_analyzed']} frames in {repeat['wall_seconds']:.2f} s at {repeat['processing_fps']:.2f} FPS. Counts and assignments reproduce the original run."))
    tracking = payload.get('v4_real_tracking')
    if tracking:
        section_title(choose(language, 'V4 avec ByteTrack', 'V4 with ByteTrack'))
        measured_sha = payload['independent28']['models']['experimental_v4']['sha256']
        if any(job['model']['sha256'] != measured_sha for job in tracking['jobs']):
            st.error(choose(language, 'Provenance du suivi V4 à vérifier.', 'V4 tracking provenance requires verification.'))
            return
        table(pd.DataFrame([{
            'Video': job['clip'], 'Frames': job['frames_analyzed'],
            choose(language, 'Trajectoires observées', 'Observed tracks'): job['tracking']['observed_person_track_count'],
            choose(language, 'Personnes cumulées', 'Cumulative person detections'): job['tracking']['cumulative_person_detections'],
            choose(language, 'Événements à vérifier', 'Review events'): job['tracking']['review_event_count'],
            choose(language, 'Temps (s)', 'Time (s)'): round(job['wall_seconds'], 2),
            choose(language, 'Écart durée (ms)', 'Duration difference (ms)'): round(job['durations']['duration_error_seconds']*1000, 6),
        } for job in tracking['jobs']]))
        st.caption(choose(language,
            '1 075 frames réellement analysées, confiance 0,25, NMS 0,45, N=1, CPU 4 threads. Les identifiants sont distincts entre sessions. Sur video3, le travailleur de droite passe de T0002 à T0003. Les trajectoires peuvent donc se fragmenter. Le casque sombre apparaît détecté sur certaines frames intermédiaires.',
            '1,075 frames actually analyzed, confidence 0.25, NMS 0.45, N=1, CPU 4 threads. IDs are distinct between sessions. In video3 the worker on the right changes from T0002 to T0003, showing track fragmentation. The dark hardhat is detected on some intermediate frames.'))


def performance_page(detector, language):
    page_header(tr('ui_model_analytics_89bf93', language),
        choose(language, "Comparaison V1–V4, références annotées et mesures locales.", "V1–V4 comparison, annotated references and local measurements."), language, "INTELLIGENCE")
    try:
        payload = final_results()
    except (ValueError, KeyError, OSError, TypeError) as exc:
        error_message(choose(language, 'Les résultats publiés demandent une vérification de provenance.',
                                       'Published results require a provenance check.'), exc, language)
        return
    if payload:
        v4 = next(row for row in payload['independent28']['global_metrics'] if row['mode'] == 'experimental_v4')
        for col, key, label in zip(st.columns(4), ['precision', 'recall', 'f1', 'map50_95'], ['Precision', 'Recall', 'F1', 'mAP50-95']):
            col.metric(label + ' · V4', number(v4[key] * 100, language, 2) + ' %')
        st.caption(choose(language, 'V4 sur les 28 images indépendantes, référence visuelle IA provisoire, protocole 640 px.',
                                 'V4 on the 28 independent images, provisional AI visual reference, 640 px protocol.'))
        independent, diagnostic, videos, learning, execution, history = st.tabs([
            choose(language, 'Évaluation 28 images', '28-image evaluation'), 'Diagnostic 30',
            choose(language, 'Vidéos', 'Videos'), choose(language, 'Apprentissage', 'Learning'),
            choose(language, 'CPU local', 'Local CPU'), choose(language, 'Archives Colab', 'Colab archives')])
        with independent:
            _current_detection_results(payload, language)
        with diagnostic:
            _current_diagnostic(payload, language)
        with videos:
            _current_videos(payload, language)
        with learning:
            _learning(language)
        with execution:
            _cpu(language)
        with history:
            _validation(language)
            _test(language)
        return
    for col, metric in zip(st.columns(4), ("Precision", "Recall", "mAP50", "mAP50-95")):
        col.metric(_metric_name(metric, language) + " · Test V2", number(FINAL_TEST_V2[f"{metric} (%)"], language, 2) + " %")
    note(choose(language,
        "Indicateurs ci-dessus : test final V2 sur Colab, 82 images / 345 instances. Le mode actif ne modifie pas ces évaluations archivées. Le dataset complet n'est pas présent pour une réévaluation locale de précision.",
        "Indicators above: final V2 test on Colab, 82 images / 345 instances. The active mode does not change these archived evaluations. The full dataset is not present for local accuracy reevaluation."), "info", "file-text")
    validation, test, learning, execution = st.tabs([
        "Validation", choose(language, "Test final V2", "Final V2 test"),
        choose(language, "Apprentissage", "Learning"), choose(language, "CPU local", "Local CPU")])
    with validation:
        _validation(language)
    with test:
        _test(language)
    with learning:
        _learning(language)
    with execution:
        _cpu(language)
    note(tr('ui_limits_imperfect_recall_occlusions_small_objects_and_d_68298a', language), "warning")


def about_page(detector, language):
    page_header(tr("nav_about", language), tr("slogan", language), language, "INTELLIGENCE")
    st.html('<div class="sv-tech-badges">' + ''.join(f'<span>{name}</span>' for name in ("Python 3.11", "PyTorch", "YOLOv8n / YOLOv8s", "OpenCV", "Streamlit")) + '</div>')
    section_title(tr('ui_ai_engineering_from_model_to_product_fc66a8', language))
    st.write(tr('ui_safevision_ai_is_a_final_year_engineering_project_in_a_34985a', language))
    problem, method = st.columns(2)
    with problem, st.container(border=True):
        section_title(tr('ui_the_industrial_need_c57796', language))
        st.write(tr('ui_manual_review_of_construction_imagery_is_repetitive_a__88a085', language))
    with method, st.container(border=True):
        section_title(tr('ui_the_technical_approach_9fa379', language))
        st.write(choose(language,
            'Quatre modèles locaux détectent Hardhat, Person et Safety Vest. V1/V2 utilisent YOLOv8n et V3/V4 utilisent YOLOv8s. Leurs sorties alimentent une association géométrique personne–équipement et une vérification humaine.',
            'Four local models detect Hardhat, Person and Safety Vest. V1/V2 use YOLOv8n and V3/V4 use YOLOv8s. Their outputs support geometric person–equipment association and human review.'))
    section_title(tr('ui_project_stages_5e3d9e', language))
    stages = [
        ("layers", tr('ui_prepare_the_data_f083ae', language), tr('ui_class_filtering_remapping_and_dataset_preprocessing_10ae42', language)),
        ("scan-eye", tr('ui_understand_representations_8c537d', language), tr('ui_convolutional_feature_map_extraction_and_study_in_cola_7e1d31', language)),
        ("cpu", tr('ui_transfer_learning_and_fine_tuning_ab1c37', language), tr('ui_adapt_representations_to_three_ppe_classes_50_epochs_o_657d22', language)),
        ("shield-check", tr('ui_deliver_local_assistance_7d292c', language), tr('ui_cpu_inference_associations_bilingual_ui_and_verifiable_d4c0b8', language)),
    ]
    for col, (symbol, title, text) in zip(st.columns(4), stages):
        with col, st.container(border=True):
            st.html(f'<div class="sv-action-card">{icon(symbol)}<div><strong>{escape(title)}</strong><p>{escape(text)}</p></div></div>')
    section_title(tr('ui_data_provenance_de5802', language))
    st.write(choose(language,
        'V1–V3 utilisent le corpus historique Construction Site Safety V27. V4 utilise 988 images expérimentales, réparties en 861 images train et 127 validation, issues de Construction-PPE et de la collection Roboflow commune V1/V27/V30. Les annotations V4 restent provisoires. Les 28 photos réservées proviennent de sources distinctes documentées.',
        'V1–V3 use the historical Construction Site Safety V27 corpus. V4 uses 988 experimental images, with 861 training and 127 validation images, drawn from Construction-PPE and the shared Roboflow V1/V27/V30 collection. V4 annotations remain provisional. The 28 reserved photographs have separately documented sources.'))
    st.markdown("[" + tr("dataset_header", language) + " · CC BY 4.0](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/27) · "
                "[Ultralytics · AGPL-3.0 / Enterprise](https://www.ultralytics.com/license)")
    st.markdown('[Construction-PPE · CC BY 4.0](https://docs.ultralytics.com/datasets/detect/construction-ppe/) · '
                '[Construction Site Safety V30 · CC BY 4.0](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30)')
    section_title(tr('ui_application_architecture_c8d4a7', language))
    pipeline_diagram(language)
    with st.expander(tr('ui_ppe_association_decision_rules_971855', language), expanded=True):
        st.write(tr('ui_scoring_combines_equipment_containment_vertical_positi_625f7e', language))
        table(pd.DataFrame({tr('helmet', language): ["✓", "–", "✓", "–"],
                            tr('ui_vest_18acb6', language): ["✓", "✓", "–", "–"],
                            tr("status", language): [tr(key, language) for key in ("detected_compliant", "check_hardhat", "check_vest", "check_equipment")]}), tr("status", language))
    section_title(tr('ui_documented_results_8dce74', language))
    st.write(choose(language,
        'La page Performances présente les comparaisons V1–V4 sur 28 photos avec référence visuelle IA provisoire, le diagnostic de 30 frames et les mesures CPU. Cette évaluation assistée par IA ne constitue pas une validation humaine indépendante. Les courbes Colab conservent leurs ensembles et protocoles d’origine.',
        'The Performance page presents V1–V4 comparisons on 28 photographs using a provisional AI visual reference, the 30-frame diagnostic and CPU measurements. This AI-assisted evaluation does not constitute independent human validation. Colab curves retain their original datasets and protocols.'))
    st.caption(choose(language,
        'Outil universitaire d’assistance à la vérification humaine. Toute décision de sécurité exige les procédures et contrôles humains du site.',
        'University project supporting human review. Safety decisions require the site’s human checks and procedures.'))
    note(tr('ui_local_inference_only_without_a_detection_api_or_paid_s_5f129a', language))
    note(tr("warning", language), "warning")
    with st.expander(tr('ui_loaded_checkpoint_versions_0f75fa', language)):
        st.json(detector.metadata)
