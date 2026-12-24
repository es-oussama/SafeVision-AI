"""Product home: inspection entry points, sourced measurements and real history."""
from datetime import datetime
from functools import lru_cache
from html import escape
import json
from zoneinfo import ZoneInfo

import streamlit as st

from src.i18n import choose, tr, number
from src.model_performance import FINAL_TEST_V2, MODEL_COMPARISON, VALIDATION_TEST
from src.final_validation_results import final_results
from src.utils import ROOT
from src.ui.components import section_title
from src.ui.design import icon, image_uri
from src.ui.state import select_section, open_inspection


@lru_cache(maxsize=2)
def _read_benchmark(path, modified):
    return json.loads(path.read_text(encoding="utf-8"))


def cpu_reference(metadata):
    """Only use a local run produced by these weights at this input resolution."""
    path = (ROOT / 'outputs/v4-comparison-20261215/cpu-four-models.json'
            if metadata and metadata.get('mode') == 'experimental_v4'
            else ROOT / "docs/final_benchmark.json")
    if not metadata or not path.is_file():
        return None
    try:
        payload = _read_benchmark(path, path.stat().st_mtime_ns)
        entry = payload["models"][metadata["mode"]]
        recorded = entry["model"]
        if (recorded["sha256"] == metadata["sha256"]
                and recorded["input_size"] == metadata["input_size"]
                and entry["network_input"] == [metadata["input_size"]] * 2):
            return entry
    except (KeyError, TypeError, ValueError, OSError):
        pass
    return None


def active_model_label(metadata, language):
    if not metadata:
        return tr("local_engine", language)
    mode = metadata.get("mode")
    name = tr("mode_" + mode, language) if mode in {"fast", "balanced", "detailed", "experimental_v4"} else metadata["checkpoint"]
    size = metadata["input_size"]
    return f"{name} · {metadata['architecture']} · {size} × {size}"


def hero(language):
    active = st.session_state.get("active_model_info")
    st.html('<div class="sv-home-top"><span><strong>SafeVision AI</strong> / ' + tr("inspection_hub", language) + '</span>'
            '<span class="sv-model-pill"><span class="sv-dot"></span>' + escape(active_model_label(active, language)) + '</span></div>')
    with st.container(key="product_hero"):
        text, visual = st.columns([1.06, 1.15], gap="large", vertical_alignment="center")
        with text:
            st.html('<div class="sv-hero-copy"><div class="sv-hero-eyebrow">' + icon("scan-eye") + tr("hero_eyebrow", language) + '</div>'
                    '<h1>' + tr("hero_line_1", language) + '<br><span>' + tr("hero_line_2", language) + '</span></h1>'
                    '<p>' + tr("hero_description", language) + '</p></div>')
            primary, secondary = st.columns([1.25, 1])
            primary.button(tr("start_inspection", language), type="primary", key="hero_start", width="stretch",
                           on_click=select_section, args=(st.session_state, "image"))
            secondary.button(tr("explore_model", language), key="hero_model", width="stretch",
                             on_click=select_section, args=(st.session_state, "performance"))
        with visual:
            st.html('<div class="sv-hero-photo"><img src="' + image_uri("inspection") + '" alt="' + escape(tr("industrial_alt", language)) + '"/>'
                    '<span class="sv-vision-box" style="left:32%;top:8%;width:60%;height:88%"></span>'
                    '<span class="sv-vision-box" style="left:18%;top:29%;width:15%;height:66%"></span></div>'
                    '<p class="sv-illustration-credit">' + tr("illustration_notice", language) + '</p>')


def inspection_modes(language):
    section_title(tr("modes_heading", language))
    modes = [("image", "inspection", "image", "mode_images", "mode_image_description", "image_action"),
             ("video", "video", "video", "mode_videos", "mode_video_description", "video_action"),
             ("live", "monitoring", "cctv", "mode_live", "mode_live_description", "live_action")]
    for col, (page, photo, symbol, title, description, action) in zip(st.columns(3, gap="medium"), modes):
        with col, st.container(key="mode_" + page):
            st.html('<div class="sv-mode-card"><div class="sv-mode-photo"><img src="' + image_uri(photo) + '" alt="' +
                    escape(tr(title, language)) + '"/></div><div class="sv-mode-body"><div class="sv-mode-title">' +
                    icon(symbol) + '<h3>' + tr(title, language) + '</h3></div><p>' + tr(description, language) + '</p></div></div>')
            st.button(tr(action, language) + " →", key="open_mode_" + page, width="stretch",
                      on_click=select_section, args=(st.session_state, page))


def engine_items(language, metadata):
    """Four final V2 test metrics followed by four active-engine measurements."""
    test = list(VALIDATION_TEST["Test (%)"])
    test_source = f"V2 · Test Colab · {FINAL_TEST_V2['images']} images / {FINAL_TEST_V2['instances']} instances"
    items = [(tr(label, language) if not label.startswith("mAP") else label,
              number(value, language, 2) + " %", test_source)
             for label, value in zip(("metric_precision", "metric_recall", "mAP50", "mAP50-95"), test)]
    if metadata and metadata.get('mode') == 'experimental_v4':
        try:
            payload = final_results()
            if payload:
                v4 = next(row for row in payload['independent28']['global_metrics'] if row['mode'] == 'experimental_v4')
                source = choose(language, 'V4 · 28 images · référence IA provisoire · 640 px',
                                'V4 · 28 images · provisional AI reference · 640 px')
                items = [(label, number(v4[key] * 100, language, 2) + ' %', source)
                         for key, label in [('precision', tr('metric_precision', language)),
                                            ('recall', tr('metric_recall', language)), ('f1', 'F1'), ('map50_95', 'mAP50-95')]]
        except (ValueError, KeyError, OSError, TypeError):
            items = [(label, '—', choose(language, 'Résultats V4 à vérifier', 'V4 results require verification'))
                     for label in ['Precision', 'Recall', 'F1', 'mAP50-95']]
    if not metadata:
        unavailable = choose(language, "Moteur indisponible", "Engine unavailable")
        items += [(label, "—", unavailable) for label in (
            choose(language, "Inférence CPU", "CPU inference"), tr("model_size", language),
            choose(language, "Débit", "Throughput"), choose(language, "Résolution", "Resolution"))]
        return items
    checkpoint = metadata["checkpoint"]
    benchmark = cpu_reference(metadata)
    size = metadata["input_size"]
    if benchmark:
        latency = number(benchmark["network_inference"]["mean_ms"], language, 2) + " ms"
        speed = number(benchmark["analysis_throughput_fps"], language, 2) + " FPS"
        latency_label = choose(language, "Inférence réseau CPU local", "Local CPU network inference")
        speed_label = choose(language, "Débit complet CPU local", "Local CPU full throughput")
        timing_file = "cpu-four-models.json" if metadata.get("mode") == "experimental_v4" else "final_benchmark.json"
        timing_source = timing_file + " · " + checkpoint
    else:
        matching = MODEL_COMPARISON.loc[
            (MODEL_COMPARISON["Architecture"] == metadata["architecture"])
            & (MODEL_COMPARISON["Input size"] == size)]
        # Fast and Balanced share n architecture but differ in resolution.
        row = matching.iloc[0] if len(matching) == 1 and metadata.get("mode") in {"fast", "balanced", "detailed"} else None
        latency = number(row["CPU Colab (ms)"], language, 2) + " ms" if row is not None else "—"
        speed = number(row["Inference FPS Colab"], language, 2) + " FPS" if row is not None else "—"
        latency_label = choose(language, "Inférence CPU Colab", "Colab CPU inference")
        speed_label = choose(language, "FPS inférence Colab", "Colab inference FPS")
        timing_source = ((str(row["Version"]) + " · " + choose(language, "Validation Colab", "Colab validation"))
                         if row is not None else choose(language, "Mesure locale indisponible", "Local measurement unavailable"))
    items += [(latency_label, latency, timing_source),
              (tr("model_size", language), number(metadata["size_bytes"] / 1_000_000, language, 2) + " " + tr("size_unit", language),
               checkpoint + " · " + metadata["architecture"]),
              (speed_label, speed, timing_source),
              (choose(language, "Résolution active", "Active input size"), f"{size} × {size}",
               active_model_label(metadata, language))]
    return items


def engine_performance(language):
    v4_active = st.session_state.get('active_model_info', {}).get('mode') == 'experimental_v4'
    section_title(tr("engine_heading", language), choose(language,
        "Référence V4 provisoire sur 28 images et caractéristiques du moteur actif." if v4_active else "Évaluation finale V2 sur le jeu de test, puis caractéristiques du moteur actif.",
        "Provisional V4 reference on 28 images and active engine measurements." if v4_active else "Final V2 test-set evaluation, followed by the active engine's measurements."))
    items = engine_items(language, st.session_state.get("active_model_info"))
    cells = []
    for label, value, source in items:
        cells.append('<div class="sv-engine-stat"><span>' + escape(label) + '</span><strong>' + escape(value) +
                     '</strong><small>' + escape(source) + '</small></div>')
    source = choose(language,
        "Scores test V2 : resultats_finaux_test_V2.csv. Les vitesses Colab sont des références de validation ; "
        "elles ne mesurent pas cet ordinateur. Une mesure locale n’est affichée que si les poids et la résolution correspondent.",
        "V2 test scores: resultats_finaux_test_V2.csv. Colab speeds are validation references, not measurements of this computer. "
        "Local timings appear only when weights and input resolution match.")
    if v4_active:
        source = choose(language,
            'Scores issus des 28 photos revues par IA. Les mesures CPU sont liées aux empreintes du checkpoint et à sa résolution.',
            'Scores come from the 28 AI-reviewed photos. CPU measurements are bound to the checkpoint checksum and resolution.')
    st.html('<div class="sv-engine-summary"><div class="sv-engine-grid">' + ''.join(cells) + '</div><div class="sv-engine-source">' +
            escape(source) + '</div></div>')


def inspection_date(value):
    try:
        return datetime.fromisoformat(value).astimezone(ZoneInfo("Africa/Casablanca")).strftime("%d/%m/%Y · %H:%M")
    except ValueError:
        return value


def recent_inspections(language):
    section_title(tr("recent_heading", language), tr("recent_description", language))
    history = st.session_state.get("session_history", [])
    if not history:
        copy, action = st.columns([4, 1], vertical_alignment="center")
        with copy:
            # Markdown retains compatibility with the original empty-state test.
            st.markdown('<div class="sv-recent-empty">' + icon("folder-open") + '<div><strong>' + tr("first_analysis", language) +
                        '</strong><p>' + tr("first_analysis_description", language) + '</p></div></div>', unsafe_allow_html=True)
        action.button(tr("begin", language), key="recent_start", width="stretch", on_click=select_section, args=(st.session_state, "image"))
        return
    recent = list(reversed(history))[:6]
    for start in range(0, len(recent), 3):
        for col, item in zip(st.columns(3), recent[start:start + 3]):
            kind = item.get("kind", "image")
            key = item.get("result_key", item["analyzed_at"])
            image = ('<img src="' + item["thumbnail"] + '" alt="' + escape(item["source"]) + '"/>') if item.get("thumbnail") else icon(kind)
            details = (tr("recent_video_stats", language).format(analyzed=item["frames_analyzed"], written=item["frames_written"]) if kind == "video"
                       else tr("recent_image_stats", language).format(people=item["people"], review=item["to_review"]))
            provenance = item.get("model_info") or item.get("model")
            model_line = ('<p>' + escape(active_model_label(provenance, language)) + '</p>') if isinstance(provenance, dict) else ""
            with col:
                st.html('<div class="sv-recent-card">' + image + '<div><strong>' + escape(item["source"]) + '</strong><p>' +
                        tr(kind + "_kind", language) + ' · ' + inspection_date(item["analyzed_at"]) + '</p><p>' + details + '</p>' + model_line + '</div></div>')
                available = (key in st.session_state.get("inspection_results", {}) or
                             getattr(st.session_state.get("image_analysis"), "analyzed_at", None) == key) if kind == "image" else (
                             key == st.session_state.get("video_history_key") and bool(st.session_state.get("video_result")))
                if available:
                    st.button(tr("open_results", language), key="recent_" + str(start) + "_" + key, width="stretch",
                              on_click=open_inspection, args=(st.session_state, key, kind))
                else:
                    st.caption(tr("archived_thumbnail", language))


def home(language):
    from src.ui.pages import show_metrics, show_charts, show_details, safety_note
    hero(language)
    inspection_modes(language)
    engine_performance(language)
    recent_inspections(language)
    analysis = st.session_state.get("image_analysis")
    if analysis:
        with st.expander(tr("latest_details", language)):
            show_metrics(analysis, language)
            show_charts(analysis, language)
            show_details(analysis, language)
    safety_note(language)
