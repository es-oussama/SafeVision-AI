"""Analysis workspaces. Rendering options never change detections or PPE decisions."""

import base64
from dataclasses import replace
from html import escape
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.i18n import choose, tr, number
from src.pipeline import analyze_frame
from src.reporting import csv_bytes, json_bytes, pdf_bytes, person_records, summary
from src.utils import ROOT, MAX_VIDEO_BYTES, load_image, png_bytes
from src.visualization import RenderOptions, annotate
from src.video_processor import process_video
from src.ui.components import page_header, section_title, empty_state, note, class_legend, table, error_message
from src.ui.design import BRAND, icon, plot_theme, image_uri
from src.ui.state import record_analysis, select_section, reset_image


def safety_note(language):
    note(tr("warning", language), "warning")


def show_metrics(analysis, language):
    values = summary(analysis) if analysis else None
    history = st.session_state.get("session_history", [])
    timings = [h["inference_ms"] for h in history if h.get("inference_ms") is not None]
    inference = sum(timings) / len(timings) if timings else (values["inference_ms"] if values else None)
    entries = [
        ("people", tr("people", language), values["people"] if values else None),
        ("compliant", tr("compliant", language), values["detected_compliant"] if values else None),
        ("review", tr("review", language), values["to_review"] if values else None),
        ("equipment", tr('ui_equipment_detected_081ced', language), values["hardhats"] + values["vests"] if values else None),
        ("rate", tr("rate", language), number(values['detected_compliance_rate'] * 100, language, 1) + " %" if values and values["detected_compliance_rate"] is not None else None),
        ("inference", tr('ui_mean_inference_fd7a83', language), number(inference, language, 1) + " ms" if inference is not None else None),
    ]
    with st.container(key="primary_kpis"):
        for col, (key, label, value) in zip(st.columns(6), entries):
            with col, st.container(key="kpi_" + key):
                st.metric(label, value if value is not None else "–")
    if analysis:
        with st.container(key="secondary_kpis"):
            for col, label, value in zip(st.columns(4),
                    (tr("hardhats", language), tr("vests", language), tr("unassigned", language), tr("total", language)),
                    (values["hardhats"], values["vests"], values["unassigned_equipment"], number(values['total_ms'], language, 1) + " ms")):
                col.metric(label, value)
        if not analysis.compliance.people:
            st.info(tr("none", language))


def show_charts(analysis, language):
    values = summary(analysis)
    cols = st.columns([1.1, 1, 1.1])
    bar = go.Figure(go.Bar(x=[tr("hardhat_class", language), tr("person_class", language), tr("vest_class", language)],
                          y=[values["hardhats"], values["people"], values["vests"]],
                          marker_color=[BRAND["accent"], BRAND["blue"], "#93B7EE"], width=.45))
    bar.update_yaxes(dtick=1, rangemode="tozero")
    cols[0].plotly_chart(plot_theme(bar, title=tr('ui_class_distribution_5c0779', language)), width="stretch", theme=None, config={"displayModeBar": False})
    if analysis.compliance.people:
        pie = go.Figure(go.Pie(labels=[tr("compliant", language), tr("review", language)],
                              values=[analysis.compliance.compliant_count, analysis.compliance.review_count],
                              hole=.78, sort=False, marker=dict(colors=[BRAND["success"], BRAND["warning"]]),
                              textinfo="none", hovertemplate="%{label}: %{value}<extra></extra>"))
        plot_theme(pie, title=tr('ui_detected_status_d6b01a', language))
        pie.update_layout(annotations=[dict(text=str(len(analysis.compliance.people)), x=.5, y=.5, showarrow=False, font=dict(size=26))])
        cols[1].plotly_chart(pie, width="stretch", theme=None, config={"displayModeBar": False})
    else:
        with cols[1]:
            empty_state(tr("none", language), tr('ui_a_rate_requires_at_least_one_detected_person_5c04c3', language), compact=True)
    timing = go.Figure(go.Bar(
        x=[analysis.inference.inference_ms,
           max(0, analysis.inference.detector_ms - analysis.inference.inference_ms),
           max(0, analysis.total_ms - analysis.inference.detector_ms)],
        y=[tr('ui_network_1c2709', language), tr('ui_preprocess_nms_0faa8e', language), tr('ui_association_drawing_f0cb93', language)],
        orientation="h", marker_color=["#2563EB", "#60A5FA", "#93B7EE"],
        hovertemplate="%{x:.1f} ms<extra></extra>"))
    timing.update_xaxes(title="ms", rangemode="tozero")
    cols[2].plotly_chart(plot_theme(timing, title=tr('ui_processing_time_831afb', language)), width="stretch", theme=None, config={"displayModeBar": False})


def show_details(analysis, language):
    section_title(tr("details", language), tr('ui_one_row_per_person_including_associated_equipment_conf_4a8628', language))
    if analysis.compliance.people:
        frame = pd.DataFrame(person_records(analysis, language))
        formatted = frame.copy()
        for key in ("person_conf", "helmet_conf", "vest_conf"):
            formatted[tr(key, language)] = frame[tr(key, language)].map(lambda value: number(value * 100, language, 1) + " %" if pd.notna(value) else "–")
        for key in ("ambiguous", "partial", "small"):
            formatted[tr(key, language)] = frame[tr(key, language)].map(lambda value: tr("yes", language) if value else tr('ui_no_48a588', language))
        table(formatted, tr("status", language))
        with st.expander(tr('ui_interactive_data_view_3b7f7d', language)):
            table(frame, tr("status", language))
        st.caption(tr('ui_ids_apply_to_this_image_partial_visibility_small_size__776c48', language))
    else:
        st.info(tr("none", language))
    if analysis.compliance.unassigned:
        with st.expander(f"{tr('unassigned', language)} · {len(analysis.compliance.unassigned)}"):
            table(pd.DataFrame([{"ID": d.id, tr("class_header", language): tr("hardhat_class" if d.class_id == 0 else "vest_class", language),
                                 tr('ui_confidence_f5be70', language): number(d.confidence * 100, language, 1) + " %",
                                 tr('ui_ambiguous_a6e1da', language): tr("yes", language) if d.id in analysis.compliance.ambiguous_equipment else "–"}
                                for d in analysis.compliance.unassigned]))


def show_exports(analysis, original, model_info, source_name, language):
    section_title(tr("exports", language), tr("exports_hint", language))
    options = render_options()
    fingerprint = (analysis.analyzed_at, source_name, language, options)
    if st.button(tr('prepare_exports', language), key="prepare_exports"):
        with st.spinner(tr('ui_creating_local_reports_b5385c', language)):
            try:
                st.session_state.image_exports = (fingerprint, {
                    "png": png_bytes(analysis.annotated), "csv": csv_bytes(analysis, language),
                    "json": json_bytes(analysis, model_info, source_name, language),
                    "pdf": pdf_bytes(analysis, original, model_info, source_name, language),
                })
            except Exception as exc:
                error_message(tr('ui_could_not_create_reports_24c644', language), exc, language)
    exports = st.session_state.get("image_exports")
    if exports and exports[0] == fingerprint:
        for col, ext, label, mime in zip(st.columns(4), ("png", "csv", "json", "pdf"),
                                        (tr("annotated", language), "CSV", "JSON", "PDF"),
                                        ("image/png", "text/csv", "application/json", "application/pdf")):
            col.download_button(label, exports[1][ext], file_name=f"safevision-analysis.{ext}", mime=mime, width="stretch", on_click="ignore")


def quick_actions(language):
    actions = [
        ("image", "image", tr('image_action', language), tr('ui_one_photo_documented_results_56fd44', language)),
        ("video", "video", tr('ui_analyze_a_video_dcdf6f', language), tr('ui_review_footage_frame_by_frame_bb1145', language)),
        ("live", "cctv", tr('mode_live', language), tr('ui_connect_your_local_camera_67aec5', language)),
        ("performance", "chart-no-axes-combined", tr('explore_model', language), tr('ui_metrics_and_learning_methodology_089de5', language)),
    ]
    for col, (page, symbol, title, description) in zip(st.columns(4), actions):
        with col, st.container(border=True):
            st.html(f'<div class="sv-action-card">{icon(symbol)}<div><strong>{escape(title)}</strong><p>{escape(description)}</p></div></div>')
            st.button(tr('ui_open_0b21c1', language) + " →", key="quick_" + page,
                      on_click=select_section, args=(st.session_state, page), width="stretch")


def dashboard(language):
    from src.ui.home import home
    home(language)

def render_options():
    return RenderOptions(*(st.session_state.get("display_" + key, True)
                           for key in ("boxes", "labels", "scores", "equipment", "compliance")))


def display_analysis(analysis, rgb, language):
    options = render_options()
    fingerprint = (analysis.analyzed_at, language, options)
    cached = st.session_state.get("image_view")
    if not cached or cached[0] != fingerprint:
        if options == RenderOptions() and language == st.session_state.get("image_language", "fr"):
            rendered = analysis.annotated
        else:
            rendered = annotate(rgb, analysis.compliance, language, options)
        st.session_state.image_view = (fingerprint, rendered)
    return replace(analysis, annotated=st.session_state.image_view[1])


def inspector(rgb, language):
    @st.dialog(tr('ui_image_inspection_721279', language), width="large")
    def show():
        zoom = st.select_slider(tr('zoom', language), [100, 150, 200, 300], value=100, format_func=lambda value: f"{value}%", key="inspection_zoom")
        encoded = base64.b64encode(png_bytes(rgb)).decode("ascii")
        st.html(f'<div class="sv-inspector" style="height:520px;overflow:auto;border:1px solid var(--sv-border);border-radius:8px">'
                f'<img alt="{tr("results", language)}" src="data:image/png;base64,{encoded}" style="width:{zoom}%;max-width:none;display:block"/></div>')
        st.caption(tr('ui_scroll_the_image_to_inspect_details_analyzed_pixels_ar_82b4d3', language))
    show()


def image_page(detector, confidence, iou, language):
    from src.ui.workspace import render_image
    render_image(detector, confidence, iou, language)

def video_page(detector, confidence, iou, language):
    from src.ui.media import render_video
    render_video(detector, confidence, iou, language)

def live_page(detector, confidence, iou, language):
    page_header(tr('nav_live', language), tr('ui_your_local_camera_with_a_clear_view_of_each_detection_8038f0', language), language)
    try:
        from streamlit_webrtc import webrtc_streamer, WebRtcMode
        from src.webcam import WebcamProcessor
        from src.ui.stream_metrics import browser_stream_metrics
        from src.ui.live_state import coherent_live_snapshot, current_result_is_fresh
        from src.ui.temporal import temporal_rows
        feed, side = st.columns([2.1, 1])
        with side, st.container(border=True):
            section_title(tr('ui_connection_settings_2cfadb', language))
            st.caption(tr('ui_local_webrtc_microphone_disabled_fc432f', language))
            st.write(f"{detector.metadata['architecture']} · {detector.metadata['input_size']} × {detector.metadata['input_size']} · CPU")
            st.caption(tr("camera_capture_resolution", language))
            st.caption(tr("cpu_mode_warning", language))
            if detector.metadata['mode'] != 'fast':
                def use_fast():
                    st.session_state.detection_mode = 'fast'
                    st.session_state._detection_mode = 'fast'
                st.button(choose(language, 'Utiliser Fast · priorité fluidité', 'Use Fast · prioritize fluidity'),
                          key='recommend_fast_webcam', on_click=use_fast, width='stretch')
            tracking = st.checkbox(choose(language, 'Suivi des personnes · ByteTrack', 'Person tracking · ByteTrack'),
                                   value=st.session_state.get('_live_tracking', True), key='live_tracking')
            st.session_state._live_tracking = tracking
            st.caption(choose(language,
                'Chaque démarrage crée une session de suivi indépendante. Une piste peut changer après une longue occultation ; son identifiant ne prouve pas l’identité de la personne.',
                'Each start creates an independent tracking session. A long occlusion may change a track ID; an ID does not establish a person’s identity.'))
            st.caption(tr("confidence", language) + " " + number(confidence, language, 2) + " · IoU " + number(iou, language, 2))
            note(tr('ui_allow_camera_access_on_localhost_stop_the_feed_before__b4fbea', language), "info", "camera")
        with feed:
            from src.ui.native import camera_permission_hint
            camera_permission_hint(language)
            stream_key = f"safevision-live-{detector.metadata['mode']}-{detector.metadata['input_size']}-{detector.metadata['sha256'][:12]}-{language}-{confidence:.2f}-{iou:.2f}-{tracking}"
            browser_stream_metrics(stream_key, detector.metadata, language)
            status = st.empty()
            context = webrtc_streamer(
                key=stream_key, mode=WebRtcMode.SENDRECV,
                rtc_configuration={"iceServers": []},
                media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}, "frameRate": {"ideal": 10, "max": 15}}, "audio": False},
                video_processor_factory=lambda: WebcamProcessor(detector, confidence, iou, language,
                                                                background=True, tracking=tracking), async_processing=False,
                translations={"start": tr('ui_start_monitoring_245377', language),
                              "stop": tr('ui_stop_monitoring_1239db', language),
                              "select_device": tr('ui_select_camera_fd0fd5', language),
                              "device_ask_permission": tr('ui_allow_camera_access_1a40a6', language),
                              "device_not_available": tr('ui_no_camera_available_62ae95', language),
                              "device_access_denied": tr('ui_access_denied_allow_the_camera_in_your_browser_1fd3de', language),
                              "media_api_not_available": tr('ui_camera_unavailable_use_localhost_dc548b', language)})
            idle = st.empty()
        @st.fragment(run_every=1.0 if context.state.playing else None)
        def live_metrics():
            processor = context.video_processor if context.state.playing else None
            (latest, fps, error), diagnostic, current_tracking, coherent = coherent_live_snapshot(processor)
            if diagnostic:
                st.html('<script>(()=>{const n=document.getElementById("sv-browser-stream-metrics");if(n)n.dataset.session=' +
                        json.dumps(diagnostic['session_id']) + ';})();</script>', unsafe_allow_javascript=True)
            # LIVE requires a recent successfully analyzed frame, not just an open socket.
            recent = coherent and current_result_is_fresh(latest, diagnostic, error)
            status.markdown('<div class="sv-live-state ' + ('active' if recent else '') + '">' +
                            ('<span class="sv-dot"></span> LIVE' if recent else escape(tr('ui_waiting_offline_140598', language))) + '</div>', unsafe_allow_html=True)
            if recent or (diagnostic and diagnostic.get('frames_received', 0) > 0):
                idle.empty()
            else:
                # Reserve this external slot on every full run as well as fragment runs.
                idle.html('<img class="sv-live-illustration" src="' + image_uri("monitoring") + '" alt="' +
                          tr("mode_live", language) + '"/><p class="sv-live-idle-caption">' +
                          tr('ui_generated_illustration_the_camera_is_waiting_no_real_f_d6bf46', language) + '</p>')
            if error:
                error_message(tr('ui_feed_analysis_failed_3e8ab9', language), error, language)
            if latest is not None and not recent and not error:
                st.caption(choose(language,
                    'Dernier résultat expiré : analyse courante indisponible. Le flux brut peut continuer pendant le calcul.',
                    'Last result expired: current analysis unavailable. The raw feed may continue during processing.'))
            values = summary(latest) if recent else None
            entries = [(tr("people", language), values["people"] if values else "–"),
                       (tr("compliant", language), values["detected_compliant"] if values else "–"),
                       (tr("review", language), values["to_review"] if values else "–"),
                       (tr("hardhats", language), values["hardhats"] if values else "–"),
                       (tr("vests", language), values["vests"] if values else "–"),
                       (choose(language, 'Inférences terminées/s', 'Completed inferences/s'), number(fps, language, 1) if fps else "–")]
            for start in range(0, len(entries), 2):
                for col, (title, value) in zip(st.columns(2, gap="small"), entries[start:start + 2]):
                    col.metric(title, value)
            if diagnostic:
                st.caption(choose(language, 'Réception serveur : ', 'Server arrivals: ') + number(diagnostic['arrival_fps'], language, 1) +
                           choose(language, ' FPS · émission serveur : ', ' FPS · server emissions: ') + number(diagnostic['server_emit_fps'], language, 1) + ' FPS')
                age = diagnostic['latest_result_age_ms']
                if age is not None:
                    st.caption(choose(language, 'Âge de l’image analysée : ', 'Analyzed-image age: ') + number(age, language, 0) + ' ms')
                tracked = diagnostic.get('tracking', {})
                if tracking and tracked.get('enabled', True):
                    table(pd.DataFrame([
                        (choose(language, 'Détections personne cumulées', 'Cumulative person detections'), tracked.get('cumulative_person_detections', 0)),
                        (choose(language, 'Pistes personne distinctes observées', 'Distinct person tracks observed'), tracked.get('observed_track_count', 0)),
                        (choose(language, 'Événements à vérifier', 'Review events'), diagnostic['review_event_count']),
                    ], columns=[choose(language, 'Mesure de session', 'Session measure'), tr('value_header', language)]))
                with st.expander(choose(language, 'Débits, file et diagnostic de session', 'Rates, queue and session diagnostic')):
                    st.caption(choose(language,
                        'La file d’inférence conserve au plus une frame en attente et une en cours. Les frames remplacées sont comptées ; une image annotée complète peut être répétée jusqu’au résultat suivant. Les buffers de transport WebRTC restent gérés par les bibliothèques.',
                        'The inference queue holds at most one pending frame and one in flight. Replaced frames are counted; a complete annotated image can repeat until the next result. WebRTC transport buffers remain library-managed.'))
                    st.json(diagnostic)
                    st.download_button(choose(language, 'Exporter le diagnostic serveur', 'Export server diagnostic'),
                                       json.dumps(diagnostic, ensure_ascii=False, indent=2), 'safevision-webcam-session.json',
                                       'application/json', key='live_diagnostic_download', on_click='ignore')
                if tracking:
                    if recent and current_tracking is not None:
                        with st.expander(choose(language, 'Détection actuelle et suivi temporel', 'Current detection and temporal evidence')):
                            st.caption(choose(language,
                                'Le statut décrit uniquement cette image. Le suivi exige plusieurs observations ; il ne conserve aucun EPI absent. Une association ambiguë reste incertaine.',
                                'Status describes this image only. Temporal evidence requires several observations; it retains no missing PPE. An ambiguous association remains uncertain.'))
                            rows = temporal_rows([observation.as_dict() for observation in current_tracking.tracks], language)
                            if rows:
                                table(pd.DataFrame(rows))
                    events = processor.events_snapshot()
                    with st.expander(choose(language, 'Événements temporels · sans répétition à chaque frame', 'Temporal events · no per-frame repetition')):
                        st.caption(choose(language,
                            'Un événement requiert plusieurs observations sur au moins 0,5 s. Il reste « À vérifier » et ne prouve pas une non-conformité. Une absence de personne ou une détection faible ne crée pas d’alerte.',
                            'An event requires several observations over at least 0.5 s. It remains “To review” and does not prove non-compliance. A missing person or low-confidence recovery does not create an alert.'))
                        st.caption(choose(language,
                            'Une même raison est réarmée après au moins trois observations conformes sur 0,5 s. Les statuts et équipements de chaque frame restent immédiats ; aucun EPI manquant n’est reconstruit par le suivi.',
                            'The same reason is rearmed after at least three compliant observations over 0.5 s. Per-frame status and equipment remain immediate; tracking never reconstructs missing PPE.'))
                        if events:
                            rows = [{'ID': row['session_track_id'], choose(language, 'Temps (s)', 'Time (s)'): number(row['timestamp_seconds'], language, 1),
                                     tr('status', language): tr(row['status'], language)} for row in events[-30:]]
                            table(pd.DataFrame(rows), tr('status', language))
                        else:
                            st.caption(choose(language, 'Aucun événement temporel confirmé.', 'No temporally confirmed review event.'))
            section_title(tr('ui_latest_items_to_review_ab8619', language))
            if recent:
                events = [{"ID": p.person.id, tr("status", language): tr(p.status, language),
                           choose(language, 'Association incertaine', 'Uncertain association'): choose(language, 'Oui', 'Yes') if p.ambiguous else choose(language, 'Non', 'No')}
                          for p in latest.compliance.people if p.status != "detected_compliant" or p.ambiguous]
                if events:
                    table(pd.DataFrame(events), tr("status", language))
                else:
                    st.caption(tr('ui_no_review_items_in_the_latest_analyzed_frame_ea7b68', language))
                st.caption(tr('ui_latest_frame_057650', language) + latest.analyzed_at)
            else:
                st.caption(tr('ui_results_will_appear_after_a_real_frame_is_received_bfd520', language))
        with side:
            live_metrics()
    except ImportError as exc:
        error_message(tr('ui_webcam_module_unavailable_run_scripts_setup_ps1_5be0f5', language), exc, language)
    st.caption(tr('ui_monitoring_requires_a_connected_camera_and_browser_per_fc29a2', language))
    safety_note(language)
