"""Reusable presentation primitives with escaped content and semantic SVGs."""

from html import escape
from numbers import Number
import re
from uuid import uuid4

import streamlit as st

from src.i18n import choose, tr
from src.ui.design import current_theme, icon, logo_image


def page_header(title, description, language, section="WORKSPACE", ready=True):
    section = tr("group_workspace", language) if section == "WORKSPACE" else "INTELLIGENCE"
    status = tr('ui_model_ready_7ce180', language) if ready else tr('ui_model_unavailable_e68e39', language)
    active = st.session_state.get("active_model_info")
    if ready and active:
        status = tr("mode_" + active["mode"], language) + " · " + active["architecture"] + " · " + str(active["input_size"]) + " × " + str(active["input_size"])
    st.html(f'<header class="sv-page-header"><div><div class="sv-breadcrumb">SafeVision AI <span>/</span> {escape(section)}</div>'
            f'<h1>{escape(title)}</h1><p>{escape(description)}</p></div>'
            f'<div class="sv-model-pill {"ready" if ready else "unavailable"}"><span class="sv-dot"></span>{escape(status)}</div></header>')


def brand(language="fr"):
    st.html(f'<div class="sv-brand">{logo_image()}<div><strong>SafeVision<span> AI</span></strong>'
            '<p>' + tr("slogan", language) + '</p></div></div>')


def section_title(title, description=None, eyebrow=None):
    st.html('<div class="sv-section-title">' + (f'<span class="sv-eyebrow">{escape(eyebrow)}</span>' if eyebrow else '') +
            f'<h2>{escape(title)}</h2>' + (f'<p>{escape(description)}</p>' if description else '') + '</div>')


def empty_state(title, message, icon_name="scan-eye", compact=False):
    st.markdown(f'<div class="sv-empty {"compact" if compact else ""}"><div class="sv-empty-icon">{icon(icon_name)}</div>'
                f'<h3>{escape(title)}</h3><p>{escape(message)}</p></div>', unsafe_allow_html=True)


def note(message, tone="info", icon_name=None):
    selected = icon_name or {"info": "lock-keyhole", "warning": "triangle-alert", "success": "circle-check"}.get(tone, "info")
    st.html(f'<div class="sv-note {tone}">{icon(selected)}<span>{escape(message)}</span></div>')


def error_message(message, detail, language):
    st.error(message.rstrip(": "))
    with st.expander(tr("technical_details", language)):
        st.code(str(detail), language=None)


def class_legend(language):
    items = [("hard-hat", tr("hardhat_class", language), tr('ui_head_protection_e1c4db', language)),
             ("person-standing", tr("person_class", language), tr('ui_detected_workers_2de5f8', language)),
             ("shirt", tr("vest_class", language), tr('ui_torso_visibility_2cc40e', language))]
    st.html('<div class="sv-class-grid">' + ''.join(
        f'<div class="sv-class-item">{icon(name)}<div><strong>{title}</strong><span>{escape(text)}</span></div></div>'
        for name, title, text in items) + '</div>')


def engine_status(metadata, language):
    if metadata:
        label = tr('ui_model_loaded_ddcb9d', language)
        st.html(f'<div class="sv-engine"><div class="sv-engine-title"><span class="sv-dot"></span>{label}</div>'
            f'<div class="sv-engine-row">{icon("cpu")}<strong>{escape(metadata["architecture"])}</strong><span>{tr("cpu_engine", language)}</span></div>'
            '<div class="sv-engine-meta">' + str(metadata["input_size"]) + ' × ' + str(metadata["input_size"]) +
            ' <span>' + escape(metadata["checkpoint"]) + '</span></div></div>')
    else:
        st.html('<div class="sv-engine sv-engine-off">' + icon("triangle-alert") + escape(tr('ui_model_not_loaded_5d32b8', language)) + '</div>')


def pipeline_diagram(language):
    stages = [tr('ui_input_image_387035', language), tr('ui_preprocessing_9b529e', language),
              "CNN Backbone", tr('ui_neck_511d6e', language), tr('ui_detection_head_1510d0', language),
              tr('ui_ppe_association_72b9bd', language), tr('results', language)]
    symbols = ["image", "sliders-horizontal", "layers", "layers", "scan-eye", "shield-check", "file-text"]
    st.html('<div class="sv-pipeline" aria-label="' + tr('ui_inference_pipeline_fa04aa', language) + '">' + ''.join(
        f'<div class="sv-pipeline-step"><span>{i + 1:02d}</span>{icon(symbols[i])}<strong>{escape(text)}</strong></div>'
        for i, text in enumerate(stages)) + '</div>')


def table(frame, status_column=None):
    """Local sortable semantic table, with language owned by the application."""
    language = "fr" if st.session_state.get("ui_language", "Français") == "Français" else "en"
    identity = "sv-table-" + uuid4().hex[:12]
    headers = ''.join('<th scope="col" aria-sort="none"><button type="button" aria-label="' +
                      escape(tr("sort_column", language).format(column=str(c))) + '">' + escape(str(c)) + '</button></th>' for c in frame.columns)
    rows = []
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for column, value in zip(frame.columns, row):
            text = "–" if value is None or str(value) == "nan" else str(value)
            numeric = isinstance(value, Number)
            sort_value = int(value) if isinstance(value, bool) else value
            if isinstance(value, bool):
                text = tr("yes" if value else "boolean_no", language)
            elif isinstance(value, float) and str(value) != "nan":
                text = str(value).replace(".", ",") if language == "fr" else str(value)
            elif isinstance(value, str) and re.fullmatch(r"-?\d+(?:[.,]\d+)?\s*%?", value):
                numeric = True
                sort_value = value.replace("%", "").replace(" ", "").replace(",", ".")
            sort = ' data-sort-value="' + escape(str(sort_value), quote=True) + '" data-sort-number="' + str(numeric).lower() + '"'
            if column == status_column:
                tone = "success" if text in ("Conforme détecté", "Detected compliant") else "warning"
                cells.append(f'<td{sort}><span class="sv-badge {tone}">{escape(text)}</span></td>')
            else:
                cells.append(f'<td{sort}>{escape(text)}</td>')
        rows.append('<tr>' + ''.join(cells) + '</tr>')
    html = f'<div id="{identity}" class="sv-table-wrap" tabindex="0"><table class="sv-table"><thead><tr>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    html += '<script>(()=>{const root=document.getElementById("' + identity + '");if(!root)return;const headers=[...root.querySelectorAll("th")];' + (
        'headers.forEach((header,index)=>header.querySelector("button").addEventListener("click",()=>{const asc=header.getAttribute("aria-sort")!=="ascending";'
        'headers.forEach(h=>h.setAttribute("aria-sort","none"));header.setAttribute("aria-sort",asc?"ascending":"descending");'
        'const body=root.querySelector("tbody");[...body.rows].sort((a,b)=>{const x=a.cells[index],y=b.cells[index];'
        'const result=x.dataset.sortNumber==="true"?Number(x.dataset.sortValue)-Number(y.dataset.sortValue):x.innerText.localeCompare(y.innerText,undefined,{numeric:true});'
        'return asc?result:-result;}).forEach(row=>body.append(row));}));})();</script>')
    st.html(html, unsafe_allow_javascript=True)
