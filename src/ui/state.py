"""Bounded real inspection history and canonical UI preferences."""

import base64
from datetime import datetime, timezone
from io import BytesIO
from PIL import Image

from src.reporting import summary


def thumbnail(rgb):
    image = Image.fromarray(rgb)
    image.thumbnail((200, 128))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def record_analysis(state, analysis, name, rgb=None):
    history = list(state.get("session_history", []))
    key = analysis.analyzed_at
    item = {"source": name, "analyzed_at": key, "kind": "image", "result_key": key, **summary(analysis)}
    item["model_info"] = dict(getattr(analysis, "model_info", None) or {})
    if rgb is not None:
        item["thumbnail"] = thumbnail(rgb)
        size = rgb.nbytes + analysis.annotated.nbytes
        cache = dict(state.get("inspection_results", {}))
        # Full-resolution results are optional; thumbnails/history remain bounded.
        # Keep at most eight snapshots and 64 MiB, with a 32 MiB individual limit.
        if size <= 32 * 1024**2:
            cache[key] = {"analysis": analysis, "rgb": rgb, "name": name,
                          "language": state.get("image_language", "fr"), "bytes": size}
        while len(cache) > 8 or sum(row["bytes"] for row in cache.values()) > 64 * 1024**2:
            cache.pop(next(iter(cache)))
        state["inspection_results"] = cache
    history.append(item)
    state["session_history"] = history[-50:]


def record_video(state, stats, name, poster=None):
    key = datetime.now(timezone.utc).isoformat()
    item = {"source": name, "analyzed_at": key, "kind": "video", "result_key": key,
            "frames_analyzed": stats["frames_analyzed"], "frames_written": stats["frames_written"],
            "inference_ms": None, "total_ms": stats["elapsed_seconds_including_encoding"] * 1000}
    item["model_info"] = dict(stats.get("model", {}))
    if poster:
        item["thumbnail"] = poster
    state["session_history"] = (list(state.get("session_history", [])) + [item])[-50:]
    state["video_history_key"] = key


def open_inspection(state, key, kind="image"):
    if kind == "video":
        if key == state.get("video_history_key") and state.get("video_result"):
            select_section(state, "video")
        return
    saved = state.get("inspection_results", {}).get(key)
    if saved:
        reset_image(state)
        state.update({"image_analysis": saved["analysis"], "image_rgb": saved["rgb"],
                      "image_name": saved["name"], "image_language": saved["language"]})
        select_section(state, "image")
    elif getattr(state.get("image_analysis"), "analyzed_at", None) == key:
        select_section(state, "image")


def toggle_display(state, field):
    if field == "annotations":
        enabled = not (state.get("display_boxes", True) or state.get("display_labels", True))
        state["display_boxes"] = state["display_labels"] = enabled
    else:
        state["display_" + field] = not state.get("display_" + field, True)


def select_section(state, name):
    state["section"] = name


def sync_locale(state):
    """Resend canonical selections when Streamlit's formatted options change.

    Radio/selectbox values travel to the browser as translated strings. Assigning
    the Python values in the language callback asks Streamlit to replace those
    strings, before the next interaction can submit an obsolete translation.
    """
    for field, default in (("section", "dashboard"), ("ui_theme", "light"), ("comparison_view", "side_by_side"),
                           ("detection_mode", "balanced"), ("live_tracking", True), ("video_tracking", True)):
        state[field] = state.get("_" + field, state.get(field, default))


def reset_image(state):
    for key in list(state):
        if key.startswith("image_") and not key.startswith("image_upload_"):
            del state[key]
    state["upload_generation"] = state.get("upload_generation", 0) + 1


def reset_settings(state):
    state["confidence"] = .25
    state["iou"] = .45
    for key in ("display_boxes", "display_labels", "display_scores", "display_equipment", "display_compliance"):
        state[key] = True


def clear_results(state):
    reset_image(state)
    for key in list(state):
        if key.startswith("video_") and not key.startswith("video_upload_"):
            del state[key]
    state.pop("session_history", None)
    state.pop("inspection_results", None)
    state["video_upload_generation"] = state.get("video_upload_generation", 0) + 1
