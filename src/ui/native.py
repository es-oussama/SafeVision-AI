"""Small locale adapter for the pinned Streamlit widgets without a locale API."""
import json
from functools import lru_cache
import streamlit as st

from src.i18n import tr
from src.utils import ROOT
from src.ui.design import current_theme


@lru_cache(maxsize=1)
def adapter_script():
    return (ROOT / "assets" / "native-locale.js").read_text(encoding="utf-8")


def apply_native_locale(language):
    fields = ("browse_files", "drop_file", "remove_file", "expand_sidebar", "collapse_sidebar", "close_dialog", "fullscreen",
              "exit_fullscreen", "file_limit_native", "open_menu", "close_menu",
              "camera_permission_denied", "camera_not_found", "camera_read_error")
    theme = current_theme()
    config = {"language": language, "text": {key: tr(key, language) for key in fields},
              "theme": {key: getattr(theme, key) for key in ("name", "surface", "text", "muted", "border", "blue")}}
    st.html('<script>(' + adapter_script() + ')(' + json.dumps(config, ensure_ascii=False) + ');</script>', unsafe_allow_javascript=True)


def camera_permission_hint(language):
    config = {state: tr("camera_permission_" + label, language) for state, label in
              (("denied", "denied"), ("granted", "granted"), ("prompt", "prompt"))}
    st.html('<p id="sv-camera-permission" class="sv-live-idle-caption"></p><script>(()=>{const previous=window.__svCameraPermission;'
            'if(previous)previous.permission.removeEventListener("change",previous.update);const text=' + json.dumps(config, ensure_ascii=False) + ';'
            'const node=document.getElementById("sv-camera-permission");if(!node||!navigator.permissions)return;'
            'navigator.permissions.query({name:"camera"}).then(permission=>{const update=()=>{if(node.isConnected){node.textContent=text[permission.state]||"";'
            'node.dataset.permission=permission.state;}};update();permission.addEventListener("change",update);'
            'window.__svCameraPermission={permission,update};}).catch(()=>{});})();</script>', unsafe_allow_javascript=True)
