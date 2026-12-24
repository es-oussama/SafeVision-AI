"""SafeVision AI — bilingual industrial vision workspaces."""
import streamlit as st

from src.detector import PPEDetector, ModelValidationError
from src.i18n import choose, tr
from src.utils import ROOT, MODEL_PATH
from src.model_registry import DEFAULT_MODE, PROFILES, get_profile, selectable_profiles
from src.ui.design import apply_design
from src.ui.components import brand, engine_status, page_header, note
from src.ui.state import reset_settings, clear_results, sync_locale
from src.ui.pages import dashboard, image_page, video_page, live_page
from src.ui.education import performance_page, about_page
from src.ui.native import apply_native_locale


@st.cache_resource(show_spinner=False, max_entries=4)
def cached_detector(mode, checkpoint_signature):
    detector = PPEDetector(mode=mode)
    detector.warmup()
    return detector


def sidebar():
    with st.sidebar:
        # Layout slots retain the visual order, while locale is resolved first.
        branding, group, navigation, preferences_title = st.empty(), st.empty(), st.empty(), st.empty()
        with st.container(key="preferences"):
            locale_control, theme_control = st.columns(2, gap="small")
            selected_language = locale_control.selectbox("FR / EN", ["Français", "English"], key="ui_language",
                                                        on_change=sync_locale, args=(st.session_state,))
            language = "fr" if selected_language == "Français" else "en"
            previous_theme = st.session_state.get("ui_theme", st.session_state.get("_ui_theme", "light"))
            theme_control.selectbox(tr("appearance", language), ["light", "dark"], index=1 if previous_theme == "dark" else 0,
                                    key="ui_theme", format_func=lambda value: tr(value, language))
            st.session_state._ui_theme = st.session_state.ui_theme
        installed_profiles = selectable_profiles()
        if "detection_mode" in st.session_state and st.session_state.detection_mode not in installed_profiles:
            st.session_state.detection_mode = DEFAULT_MODE
        mode = st.selectbox(tr("detection_mode", language), list(installed_profiles),
                            index=list(installed_profiles).index(DEFAULT_MODE), key="detection_mode",
                            format_func=lambda value: tr("mode_" + value, language),
                            help=tr("mode_help", language))
        if get_profile(mode).experimental:
            st.caption(tr("experimental_model_notice", language))
        st.session_state._detection_mode = mode
        with branding.container():
            brand(language)
        group.html('<div class="sv-nav-heading">' + tr("group_workspace", language) + '</div>')
        preferences_title.html('<div class="sv-nav-heading">' + tr("group_settings", language) + '</div>')
        sections = ["dashboard", "image", "video", "live", "performance", "about"]
        selected = st.session_state.get("section", st.session_state.get("_section", "dashboard"))
        with navigation.container():
            section = st.radio("Navigation", sections, index=sections.index(selected) if selected in sections else 0,
                               format_func=lambda name: tr("nav_" + name, language), key="section", label_visibility="collapsed")
            st.session_state._section = section
        with st.popover(tr("inspection_settings", language), width="stretch"):
            st.caption(tr("settings_detection", language))
            confidence = st.slider(tr("confidence", language), .05, .95,
                                   st.session_state.get("confidence", st.session_state.get("_confidence", .25)), .05,
                                   key="confidence", help=tr('ui_higher_values_retain_confident_detections_but_may_miss_a87b4b', language))
            iou = st.slider(tr("iou", language), .10, .90,
                            st.session_state.get("iou", st.session_state.get("_iou", .45)), .05, key="iou",
                            help=tr('ui_overlap_tolerated_by_non_maximum_suppression_6a2703', language))
            st.session_state._confidence, st.session_state._iou = confidence, iou
            st.caption(tr("settings_display", language))
            for key in ("boxes", "labels", "scores", "equipment", "compliance"):
                field = "display_" + key
                value = st.checkbox(tr(key, language), value=st.session_state.get(field, st.session_state.get("_" + field, True)),
                                    key=field, help=tr(key + "_help", language))
                st.session_state["_" + field] = value
            st.button(tr("reset_settings", language), key="reset_settings", on_click=reset_settings,
                      args=(st.session_state,), width="stretch")
        st.button(tr("clear_history", language), key="clear_results", type="tertiary",
                  on_click=clear_results, args=(st.session_state,), width="stretch")
        status = st.empty()
    return section, language, confidence, iou, mode, status

def main():
    favicon = str(ROOT / "assets" / "favicon.png")
    st.set_page_config(page_title="SafeVision AI | Industrial Safety Intelligence", page_icon=favicon,
                       layout="wide", initial_sidebar_state=248)
    st.set_option("client.toolbarMode", "minimal")
    section, language, confidence, iou, mode, status = sidebar()
    apply_design()
    try:
        profile = get_profile(mode)
        signature = (str(profile.path), profile.path.stat().st_mtime_ns, profile.path.stat().st_size)
        with st.spinner(tr('ui_initializing_local_ppe_engine_cc01b3', language)):
            detector = cached_detector(mode, signature)
    except (OSError, ModelValidationError) as exc:
        with status.container():
            engine_status(None, language)
        page_header(tr('ui_the_engine_needs_attention_4e740c', language),
                    tr('ui_the_custom_checkpoint_is_required_for_detection_1f9934', language), language, ready=False)
        st.error(tr("model_load_error", language).format(checkpoint=profile.filename))
        note(tr('ui_no_fallback_model_is_downloaded_place_your_trusted_che_70351e', language))
        with st.expander(tr('ui_error_details_0ff3e4', language)):
            st.code(str(exc), language=None)
        st.stop()
    with status.container():
        engine_status(detector.metadata, language)
    st.session_state.active_model_info = dict(detector.metadata)
    if section == "dashboard":
        dashboard(language)
    elif section == "image":
        image_page(detector, confidence, iou, language)
    elif section == "video":
        video_page(detector, confidence, iou, language)
    elif section == "live":
        live_page(detector, confidence, iou, language)
    elif section == "performance":
        performance_page(detector, language)
    else:
        about_page(detector, language)
    st.html('<footer class="sv-footer"><span>SafeVision AI · ' + tr("slogan", language) + '</span><span>' +
            tr('ui_local_inference_human_review_3d985a', language) + '</span></footer>')
    apply_native_locale(language)


if __name__ == "__main__":
    main()
