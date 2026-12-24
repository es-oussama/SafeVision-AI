"""Video workspace around the unchanged CPU decoder/detector/encoder."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.i18n import choose, tr, number
from src.utils import ROOT, MAX_VIDEO_BYTES
from src.video_processor import process_video
from src.ui.components import page_header, section_title, note, table, error_message
from src.ui.design import image_uri, plot_theme
from src.ui.state import record_video, thumbnail


def render_video(detector, confidence, iou, language):
    from src.ui.pages import safety_note
    page_header(tr("nav_video", language), tr('ui_review_footage_and_its_detections_frame_by_frame_10a410', language), language)
    player, panel = st.columns([3.2, 1.15], gap="medium")
    with panel:
        section_title(tr('ui_source_and_processing_b71e75', language))
        uploaded = st.file_uploader(tr('ui_upload_an_mp4_e2c00a', language), type=["mp4"], max_upload_size=100,
                                   key=f"video_upload_{st.session_state.get('video_upload_generation', 0)}")
        interval = st.slider(tr('ui_one_frame_every_n_frames_29527c', language), 1, 30, 3, key="video_interval")
        tracking = st.checkbox(choose(language, 'Suivi des personnes · ByteTrack', 'Person tracking · ByteTrack'),
                               value=st.session_state.get('_video_tracking', True), key='video_tracking')
        st.session_state._video_tracking = tracking
        st.caption(choose(language,
            'Toutes les frames sont décodées et conservées. Choisissez N = 1 pour analyser chacune d’elles ; un intervalle plus élevé réduit la charge CPU et la précision temporelle du suivi.',
            'Every frame is decoded and retained. Choose N = 1 to analyze each frame; a higher interval reduces CPU load and tracking time resolution.'))
        st.caption(tr('ui_skipped_frames_remain_in_the_video_with_an_explicit_la_c3de18', language))
        st.caption(tr("confidence", language) + " " + number(confidence, language, 2) + " · IoU " + number(iou, language, 2))
        run = st.button(tr('ui_analyze_video_681807', language), key="run_video", type="primary",
                        width="stretch", disabled=uploaded is None)
        stats_slot = st.container()
    if uploaded is not None:
        signature = hashlib.sha256(uploaded.getbuffer()).hexdigest()
        if st.session_state.get("video_signature") != signature:
            st.session_state.pop("video_result", None)
            st.session_state.video_signature = signature
    with player:
        if uploaded is not None and run:
            if uploaded.size > MAX_VIDEO_BYTES:
                st.error(tr('ui_video_exceeds_100_mb_47d8c6', language))
                return
            bar, label, preview = st.progress(0.0), st.empty(), st.empty()
            started, poster = perf_counter(), []
            def progress(done, expected, bgr, record):
                if expected > 0:
                    bar.progress(min(done / expected, 1.0))
                elapsed = perf_counter() - started
                label.caption(tr("video_progress", language).format(done=done, expected=expected or "?",
                              elapsed=number(elapsed, language, 1), fps=number(done / max(elapsed, .001), language, 1)))
                if not poster:
                    poster.append(thumbnail(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                if done == 1 or done % max(10, interval) == 0:
                    preview.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), width="stretch")
            try:
                temporary = ROOT / ".cache" / "videos"
                temporary.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix="session-", dir=temporary) as directory:
                    source, target = Path(directory) / "input.mp4", Path(directory) / "annotated.mp4"
                    source.write_bytes(uploaded.getbuffer())
                    with st.spinner(tr('ui_processing_and_encoding_locally_2e1f8d', language)):
                        result = process_video(detector, source, target, confidence, iou, interval, language, progress,
                                               tracking=tracking)
                        stats = result.as_dict()
                        st.session_state.video_result = {"video": target.read_bytes(), "csv": result.csv_bytes(), "json": result.json_bytes(),
                                                         "stats": stats, "model_info": dict(detector.metadata),
                                                         "settings": (confidence, iou, interval, language, tracking)}
                        record_video(st.session_state, stats, Path(uploaded.name).name, poster[0] if poster else None)
                bar.progress(1.0)
                label.success(tr('ui_your_annotated_video_is_ready_c745dc', language))
            except Exception as exc:
                error_message(tr('ui_video_not_processed_check_the_file_and_limits_1fb70c', language), exc, language)
            finally:
                preview.empty()
        cached = st.session_state.get("video_result")
        if cached:
            producing = cached.get("model_info") or cached["stats"].get("model")
            if producing:
                st.caption(tr("result_model_line", language).format(**producing))
                if producing["sha256"] != detector.metadata["sha256"]:
                    st.warning(tr("model_changed_message", language))
            if cached["settings"] != (confidence, iou, interval, language, tracking):
                st.warning(tr('ui_settings_changed_run_again_to_update_the_video_108484', language))
            with st.container(key="video_player"):
                st.video(cached["video"])
        else:
            st.html('<div class="sv-video-placeholder"><img src="' + image_uri("video") + '" alt="' + tr("mode_videos", language) + '"/>'
                    '<div><h2>' + tr('ui_your_footage_your_inspection_817bd4', language) + '</h2><p>' +
                    tr('ui_upload_an_mp4_and_run_analysis_to_activate_annotated_p_d9074b', language) + '</p></div></div>')
            st.caption(tr("mode_assets_notice", language))
        note(choose(language,
            'Les détections cumulées comptent les observations de chaque frame analysée. ByteTrack compte des pistes distinctes dans cette vidéo ; une piste n’est pas une identité vérifiée et peut se fragmenter après une occultation.',
            'Cumulative detections count observations in each analyzed frame. ByteTrack counts distinct tracks in this video; a track is not a verified identity and may fragment after occlusion.'), "info", "layers")
    cached = st.session_state.get("video_result")
    if cached:
        stats = cached["stats"]
        with stats_slot:
            for row in [[(tr('ui_analyzed_frames_be5664', language), stats["frames_analyzed"]),
                         (tr('ui_exported_frames_88fe2c', language), stats["frames_written"])],
                        [(tr('ui_measured_throughput_e624f4', language) + " (FPS)", number(stats["processing_fps"], language, 2)),
                         (tr('timing', language), number(stats["elapsed_seconds_including_encoding"], language, 1) + " s")]]:
                for col, (title, value) in zip(st.columns(2, gap="small"), row):
                    col.metric(title, value)
            st.caption(tr("video_throughput", language).format(fps=number(stats["analyzed_frames_per_second"], language, 2)))
            totals, tracked = stats.get('detection_totals', {}), stats.get('tracking', {})
            if totals:
                table(pd.DataFrame([
                    (choose(language, 'Détections personne cumulées', 'Cumulative person detections'), totals.get('person', totals.get('people', 0))),
                    (choose(language, 'Pistes personne distinctes observées', 'Distinct person tracks observed'),
                     tracked.get('observed_person_track_count', tracked.get('observed_track_count')) if tracked.get('enabled') else '—'),
                ], columns=[choose(language, 'Comptage', 'Count'), tr('value_header', language)]))
            durations = stats.get('durations', {})
            if durations:
                st.caption(choose(language, 'Durée vidéo source / export : ', 'Source / export video duration: ') +
                           number(durations['source_video_seconds'], language, 3) + ' / ' +
                           number(durations['output_video_seconds'], language, 3) + ' s')
        for col, field, label, mime in zip(st.columns(3), ("video", "csv", "json"), ("MP4", "CSV", "JSON"),
                                          ("video/mp4", "text/csv", "application/json")):
            col.download_button(label, cached[field], file_name="safevision-video." + ("mp4" if field == "video" else field),
                                mime=mime, width="stretch", on_click="ignore")
        section_title(tr('ui_detection_timeline_be1274', language),
                      tr('ui_click_a_point_to_seek_to_that_frame_in_the_player_2809dd', language))
        frame = pd.DataFrame(stats["frames"])
        figure = go.Figure()
        for field, title, color in (("people", "people", "#2563EB"), ("detected_compliant", "compliant", "#10B981"), ("to_review", "review", "#F59E0B")):
            figure.add_trace(go.Scatter(x=frame.timestamp_seconds, y=frame[field], name=tr(title, language), mode="lines+markers", line=dict(color=color)))
        figure.update_xaxes(title=tr('ui_video_time_s_d08d91', language))
        figure.update_yaxes(title=tr('ui_detections_per_frame_b274d0', language), dtick=1)
        st.plotly_chart(plot_theme(figure, height=280), key="frame_timeline", width="stretch", theme=None, config={"displayModeBar": False})
        st.html('<script>(()=>{const bind=()=>{const p=document.querySelector(".st-key-frame_timeline .js-plotly-plot");'
                'if(!p)return;if(!p.on){if(!window.__svVideoSeekRetry)window.__svVideoSeekRetry=setTimeout(()=>{'
                'window.__svVideoSeekRetry=null;bind();},100);return;}if(!p.dataset.svSeek){'
                'p.on("plotly_click",event=>{const v=document.querySelector(".st-key-video_player video");'
                'if(v&&event.points?.length)v.currentTime=Number(event.points[0].x);});p.dataset.svSeek="true";}};'
                'if(!window.__svVideoSeekObserver){window.__svVideoSeekObserver=new MutationObserver(bind);'
                'window.__svVideoSeekObserver.observe(document.body,{childList:true,subtree:true});}bind();})();</script>', unsafe_allow_javascript=True)
        with st.expander(tr('ui_detailed_per_frame_statistics_e6c922', language)):
            fields = {"frame_index": tr('ui_frame_ce25dd', language), "timestamp_seconds": tr('ui_time_s_ec5303', language),
                      "people": tr("people", language), "hardhats": tr("hardhats", language), "vests": tr("vests", language),
                      "detected_compliant": tr("compliant", language), "to_review": tr("review", language), "total_ms": "Pipeline (ms)"}
            table(frame[list(fields)].rename(columns=fields))
            st.caption(choose(language,
                'Temps du pipeline par frame analysée. Avec suivi, ByteTrack et le rendu final des IDs sont comptés séparément dans les mesures ci-dessous. Décodage et encodage sont exclus.',
                'Pipeline time per analyzed frame. With tracking, ByteTrack and final ID rendering are counted separately in the measurements below. Decode and encoding are excluded.'))
            if stats.get('tracking', {}).get('enabled'):
                from src.ui.temporal import temporal_rows
                st.caption(choose(language,
                    'Les statuts du graphique sont instantanés. Le suivi temporel confirme plusieurs observations sans conserver un EPI disparu ; une association ambiguë reste incertaine.',
                    'Chart statuses are instantaneous. Temporal evidence confirms several observations without retaining missing PPE; an ambiguous association remains uncertain.'))
                selected = st.select_slider(choose(language, 'Frame analysée à inspecter', 'Analyzed frame to inspect'),
                    options=[record['frame_index'] for record in stats['frames']], key='video_temporal_frame')
                record = next(record for record in stats['frames'] if record['frame_index'] == selected)
                rows = temporal_rows(record.get('tracking', {}).get('tracks', []), language)
                if rows:
                    table(pd.DataFrame(rows))
                else:
                    st.caption(choose(language, 'Aucune piste observée sur cette frame.', 'No track observed on this frame.'))
        with st.expander(choose(language, 'Mesures et suivi de cette vidéo', 'Timing and tracking for this video')):
            st.caption(choose(language,
                'Le FPS source décrit la cadence de lecture. Le débit de décodage, les inférences terminées par seconde et le traitement avec encodage mesurent des étapes différentes. L’affichage du lecteur est mesuré séparément dans le navigateur pour la webcam.',
                'Source FPS describes playback cadence. Decode throughput, completed inferences per second and processing with encoding measure different stages. Browser presentation is measured separately for the webcam.'))
            st.json({key: stats.get(key) for key in ('timing_metrics', 'durations', 'detection_totals', 'tracking')})
    st.caption(tr('ui_mp4_up_to_100_mb_up_to_18_000_frames_source_resolution_110202', language))
    safety_note(language)
