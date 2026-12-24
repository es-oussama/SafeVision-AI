"""Browser-side capture and presentation telemetry, separate from server FPS."""
import json
from functools import lru_cache
from html import escape

import streamlit as st

from src.i18n import choose
from src.utils import ROOT


@lru_cache(maxsize=1)
def _script():
    return (ROOT / 'assets/live-metrics.js').read_text(encoding='utf-8')


def browser_stream_metrics(key, metadata, language, session_id=None):
    config = {'key': key, 'model': dict(metadata), 'language': language}
    labels = [choose(language, 'Capture navigateur (FPS)', 'Browser capture (FPS)'),
              choose(language, 'Affichage navigateur (FPS)', 'Browser presentation (FPS)')]
    st.html('<div id="sv-browser-stream-metrics" class="sv-browser-metrics" data-key="' + escape(key) +
            '" data-session="' + escape(session_id or '') + '">' +
            ''.join('<div><span>' + label + '</span><strong data-sv-' + field + '-fps>—</strong></div>'
                    for label, field in zip(labels, ('capture', 'display'))) +
            '<button type="button">' + choose(language, 'Exporter les FPS navigateur', 'Export browser FPS') +
            '</button></div><script>(' + _script() + ')(' + json.dumps(config, ensure_ascii=False) + ');</script>',
            unsafe_allow_javascript=True)
    st.caption(choose(language,
        'Capture : statistiques WebRTC de la source vidéo. Affichage : frames envoyées au compositeur du navigateur, y compris les images analysées répétées. « — » indique une mesure indisponible. Ces FPS ne mesurent pas la fréquence physique de l’écran ni un délai caméra-écran complet.',
        'Capture: WebRTC video-source statistics. Presentation: frames submitted to the browser compositor, including repeated analyzed images. “—” means unavailable. These FPS do not measure the physical display refresh rate or complete camera-to-screen latency.'))
