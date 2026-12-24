"""Central design tokens and vendored icons, with no runtime network dependency."""

import base64
from dataclasses import dataclass
from functools import lru_cache
from html import escape

import streamlit as st

from src.utils import ROOT

BRAND = {"navy": "#090F1C", "surface_dark": "#141D2D", "blue": "#2563EB",
         "accent": "#60A5FA", "success": "#10B981", "warning": "#F59E0B", "error": "#EF4444"}


@dataclass(frozen=True)
class Theme:
    name: str
    background: str
    surface: str
    raised: str
    text: str
    muted: str
    border: str
    blue: str
    success_text: str
    warning_text: str


THEMES = {
    "light": Theme("light", "#F8FAFC", "#FFFFFF", "#F1F5F9", "#0F172A", "#64748B", "#E2E8F0", "#2563EB", "#047857", "#92400E"),
    "dark": Theme("dark", "#090F1C", "#141D2D", "#1B2940", "#E8EFF9", "#A8B6CB", "#2B3C55", "#60A5FA", "#34D399", "#FBBF24"),
}


def current_theme() -> Theme:
    return THEMES.get(st.session_state.get("ui_theme", "light"), THEMES["light"])


@lru_cache(maxsize=64)
def icon(name: str) -> str:
    """SVG mask keeps currentColor and survives Streamlit's HTML-only sanitizer."""
    uri = icon_uri(name)
    return f'<span class="sv-icon" aria-hidden="true" style="mask-image:url({uri});-webkit-mask-image:url({uri})"></span>'


@lru_cache(maxsize=64)
def icon_uri(name: str) -> str:
    data = (ROOT / "assets" / "icons" / f"{name}.svg").read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(data).decode("ascii")


@lru_cache(maxsize=1)
def logo() -> str:
    return (ROOT / "assets" / "logo.svg").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def logo_image() -> str:
    encoded = base64.b64encode(logo().encode("utf-8")).decode("ascii")
    return f'<img class="sv-logo" src="data:image/svg+xml;base64,{encoded}" alt="SafeVision AI" width="40" height="40"/>'


@lru_cache(maxsize=3)
def image_uri(name):
    data = (ROOT / "assets" / "v3" / (name + ".webp")).read_bytes()
    return "data:image/webp;base64," + base64.b64encode(data).decode("ascii")


@lru_cache(maxsize=1)
def font_face() -> str:
    encoded = base64.b64encode((ROOT / "static" / "fonts" / "InterVariable.woff2").read_bytes()).decode("ascii")
    return "@font-face{font-family:Inter;src:url(data:font/woff2;base64," + encoded + ") format('woff2');font-weight:100 900;font-display:swap;}"


def apply_design():
    theme = current_theme()
    variables = {
        "bg": theme.background, "surface": theme.surface, "raised": theme.raised,
        "text": theme.text, "muted": theme.muted, "border": theme.border, "blue": theme.blue,
        "success-text": theme.success_text, "warning-text": theme.warning_text,
        "primary": BRAND["blue"], "success": BRAND["success"], "warning": BRAND["warning"], "error": BRAND["error"],
    }
    declarations = ";".join(f"--sv-{k}:{v}" for k, v in variables.items())
    native = f"--background-color:{theme.background};--secondary-background-color:{theme.surface};--text-color:{theme.text};--primary-color:#2563EB;"
    rules = f".stApp,:root{{{declarations};{native}color-scheme:{theme.name};}}"
    names = ["layout-dashboard", "image", "video", "cctv", "chart-no-axes-combined", "info"]
    for i, name in enumerate(names, 1):
        rules += f'.st-key-section [role=radiogroup]>div:nth-child({i}) label::before{{mask-image:url("{icon_uri(name)}");-webkit-mask-image:url("{icon_uri(name)}");}}'
    st.html(f"<style>{font_face()}{rules}{(ROOT / 'assets' / 'v2.css').read_text(encoding='utf-8')}{(ROOT / 'assets' / 'v3.css').read_text(encoding='utf-8')}</style>"
            f'<span id="sv-theme-state" data-theme="{theme.name}" hidden></span>')


def plot_theme(figure, height=310, **layout):
    theme = current_theme()
    figure.update_layout(
        template="plotly_dark" if theme.name == "dark" else "plotly_white",
        paper_bgcolor=theme.surface, plot_bgcolor=theme.surface,
        font=dict(family="Inter, sans-serif", color=theme.text, size=13),
        height=height, margin=dict(l=24, r=20, t=48, b=42),
        colorway=["#2563EB", "#60A5FA", "#10B981", "#F59E0B"],
        legend=dict(orientation="h", y=-.22, font=dict(size=12)), **layout)
    figure.update_xaxes(gridcolor=theme.border, zeroline=False)
    figure.update_yaxes(gridcolor=theme.border, zeroline=False)
    return figure
