"""Image inspection workspace. UI controls never run inference implicitly."""
import base64
from html import escape
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from PIL import Image
import numpy as np
import streamlit as st

from src.i18n import tr, number
from src.pipeline import analyze_frame
from src.reporting import summary
from src.utils import ROOT, load_image, png_bytes
from src.ui.components import page_header, section_title, error_message
from src.ui.design import image_uri
from src.ui.state import record_analysis, reset_image, toggle_display


def result_panel(analysis, language):
    values = summary(analysis)
    rows = [("people", values["people"], ""), ("hardhats", values["hardhats"], ""),
            ("vests", values["vests"], ""), ("compliant", values["detected_compliant"], "success"),
            ("review", values["to_review"], "warning"), ("unassigned", values["unassigned_equipment"], ""),
            ("timing", number(values["total_ms"], language, 1) + " ms", "timing")]
    st.html('<div class="sv-result-panel"><h2>' + tr("results", language) + '</h2><div class="sv-result-list">' + ''.join(
        '<div class="sv-result-row ' + tone + '"><span>' + tr(label, language) + '</span><strong>' + str(value) + '</strong></div>'
        for label, value, tone in rows) + '</div></div>')
    if not analysis.compliance.people:
        st.info(tr("none", language))


def comparison(rgb, annotated, fingerprint, language):
    cached = st.session_state.get("image_comparison")
    if not cached or cached[0] != fingerprint:
        encoded = []
        for pixels in (rgb, annotated):
            preview = Image.fromarray(pixels)
            preview.thumbnail((1600, 1600))
            encoded.append(base64.b64encode(png_bytes(np.asarray(preview))).decode("ascii"))
        cached = (fingerprint, *encoded)
        st.session_state.image_comparison = cached
    identity = "sv-compare-" + uuid4().hex[:12]
    html = f'<div id="{identity}" class="sv-comparison-widget"><div class="sv-compare">' + (
        '<img alt="' + escape(tr("original", language)) + '" src="data:image/png;base64,' + cached[1] + '"/>'
        '<div class="sv-compare-layer"><img alt="' + escape(tr("annotated", language)) + '" src="data:image/png;base64,' + cached[2] + '"/></div>'
        '<div class="sv-compare-line"><span class="sv-compare-handle" aria-hidden="true">↔</span></div></div>'
        '<label class="sv-compare-control"><span>' + tr("compare_annotated", language) + '</span><input type="range" min="0" max="100" value="50" aria-label="' +
        escape(tr("compare_slider", language)) + '"/><span>' + tr("compare_original", language) + '</span></label></div>')
    html += '<script>(()=>{const root=document.getElementById("' + identity + '");if(!root)return;const slider=root.querySelector("input");' + (
        'const positions=window.__svComparisonPositions||(window.__svComparisonPositions={});const key=' + json.dumps(fingerprint[0]) + ';'
        'const paint=()=>{root.querySelector(".sv-compare-layer").style.clipPath=`inset(0 ${100-slider.value}% 0 0)`;'
        'root.querySelector(".sv-compare-line").style.left=slider.value+"%";root.dataset.position=slider.value;};'
        'slider.value=positions[key]??50;paint();slider.addEventListener("input",()=>{positions[key]=Number(slider.value);'
        'if(Object.keys(positions).length>10)delete positions[Object.keys(positions)[0]];paint();});})();</script>')
    st.html(html, unsafe_allow_javascript=True)


def render_image(detector, confidence, iou, language):
    from src.ui.pages import display_analysis, show_details, show_exports, inspector, safety_note
    page_header(tr("nav_image", language), tr("file_limits", language), language)
    source, actions = st.columns([3, 2], gap="medium", vertical_alignment="center")
    with source, st.container(key="inspection_upload"):
        uploaded = st.file_uploader(tr("upload_image", language), type=["jpg", "jpeg", "png"], max_upload_size=20,
                                   key=f"image_upload_{st.session_state.get('upload_generation', 0)}", label_visibility="collapsed")
    with actions, st.container(key="image_actions"):
        run_column, new_column = st.columns(2, gap="small")
        run_slot, new_slot = run_column.empty(), new_column.empty()
        st.caption(tr("confidence", language) + " " + number(confidence, language, 2) + " · IoU " + number(iou, language, 2))
    demo = ROOT / "assets" / "v3" / "inspection.png"
    use_demo = False
    if "image_rgb" not in st.session_state and uploaded is None:
        st.html('<div class="sv-workspace-empty"><img src="' + image_uri("inspection") + '" alt="' + escape(tr("industrial_alt", language)) + '"/>'
                '<div><h2>' + tr("no_image_title", language) + '</h2><p>' + tr("no_image_description", language) + '</p></div></div>')
        use_demo = st.button(tr("try_industrial_demo", language), key="try_demo")
        st.caption(tr("demo_notice", language))
    if uploaded is not None or use_demo:
        data = demo.read_bytes() if use_demo else uploaded.getvalue()
        signature = hashlib.sha256(data).hexdigest()
        if st.session_state.get("image_signature") != signature:
            try:
                rgb = load_image(data)
            except ValueError as exc:
                error_message(tr("invalid_image", language), exc, language)
                return
            for key in ("image_analysis", "image_exports", "image_view", "image_comparison"):
                st.session_state.pop(key, None)
            st.session_state.update({"image_rgb": rgb, "image_signature": signature,
                                     "image_name": tr("demo_name", language) if use_demo else Path(uploaded.name).name})
    rgb = st.session_state.get("image_rgb")
    run = run_slot.button(tr("analyse", language), type="primary", key="run_analysis", disabled=rgb is None, width="stretch")
    new_slot.button(tr("new_image", language), key="new_analysis", on_click=reset_image, args=(st.session_state,),
                   disabled=rgb is None, width="stretch")
    if rgb is None:
        safety_note(language)
        return
    name = st.session_state.image_name
    if run or use_demo:
        with st.spinner(tr("local_processing", language)):
            try:
                analysis = analyze_frame(detector, rgb, confidence, iou, language)
                st.session_state.image_analysis = analysis
                st.session_state.image_language = language
                record_analysis(st.session_state, analysis, name, rgb)
                for key in ("image_exports", "image_view", "image_comparison"):
                    st.session_state.pop(key, None)
            except Exception as exc:
                error_message(tr("analysis_failed", language), exc, language)
    if use_demo and st.session_state.get("image_analysis") is not None:
        # Remove the introductory illustration on the successful demo run.
        # Stored results are reused on this rerun; inference is not repeated.
        st.rerun()
    analysis = st.session_state.get("image_analysis")
    shown = display_analysis(analysis, rgb, language) if analysis else None
    with st.container(key="workspace_toolbar"):
        mode, overlays, scores, zoom = st.columns([1.8, 1, 1, .7], vertical_alignment="center")
        view = mode.radio(tr("view_label", language), ["side_by_side", "wipe"], key="comparison_view", horizontal=True,
                          format_func=lambda value: tr(value, language), label_visibility="collapsed")
        st.session_state._comparison_view = view
        enabled = st.session_state.get("display_boxes", True) or st.session_state.get("display_labels", True)
        overlays.button(tr("overlays_on" if enabled else "overlays_off", language), key="toggle_annotations", width="stretch",
                        disabled=not shown, on_click=toggle_display, args=(st.session_state, "annotations"))
        scores.button(tr("scores_on" if st.session_state.get("display_scores", True) else "scores_off", language), key="toggle_scores",
                      width="stretch", disabled=not shown, on_click=toggle_display, args=(st.session_state, "scores"))
        if zoom.button(tr("zoom", language), key="inspect_image", width="stretch"):
            inspector(shown.annotated if shown else rgb, language)
    viewer, results = st.columns([3.6, 1.25], gap="medium")
    with viewer:
        if view == "wipe" and shown:
            comparison(rgb, shown.annotated, st.session_state.image_view[0], language)
        else:
            original, annotated = st.columns(2, gap="small")
            with original:
                st.html('<div class="sv-view-label">' + tr("original", language) + '</div>')
                st.image(rgb, width="stretch")
            with annotated:
                st.html('<div class="sv-view-label">' + tr("annotated", language) + '</div>')
                if shown:
                    st.image(shown.annotated, width="stretch")
                else:
                    st.info(tr("not_run", language))
        if shown:
            st.html('<div class="sv-annotation-legend">' + ''.join('<span><i style="background:' + color + '"></i>' + tr(label, language) + '</span>'
                    for color, label in (("#047857", "legend_compliant"), ("#B45309", "legend_review"), ("#2563EB", "legend_equipment"))) + '</div>')
        st.caption(tr("fullscreen_hint", language))
    with results:
        if shown:
            result_panel(shown, language)
            producing = getattr(analysis, "model_info", None)
            if producing:
                st.caption(tr("result_model_line", language).format(**producing))
                if producing["sha256"] != detector.metadata["sha256"]:
                    st.warning(tr("model_changed_message", language))
        else:
            st.info(tr("not_run", language))
        st.caption(tr("latest_image", language) + f"{name} · {rgb.shape[1]} × {rgb.shape[0]} px")
    if shown:
        if (analysis.confidence, analysis.iou) != (confidence, iou):
            st.warning(tr("thresholds_changed", language))
        show_details(shown, language)
        with st.container(key="export_bar"):
            show_exports(shown, rgb, getattr(analysis, "model_info", None) or dict(detector.metadata), name, language)
    safety_note(language)
