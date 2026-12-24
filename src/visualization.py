"""RGB annotation with legible confidence and cautious compliance labels."""

from PIL import Image, ImageDraw, ImageFont
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from src.i18n import choose, tr
from src.schemas import CLASS_NAMES, ComplianceResult

GREEN = "#047857"
ORANGE = "#B45309"
BLUE = "#2563EB"


@dataclass(frozen=True)
class RenderOptions:
    boxes: bool = True
    labels: bool = True
    scores: bool = True
    equipment: bool = True
    compliance: bool = True


@lru_cache(maxsize=16)
def _font(size):
    for name in ("C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=512)
def _label_layout(label: str, font_size: int, max_width: int):
    """Cache only text geometry, never pixels, boxes, people or PPE state."""
    font = _font(font_size)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines, current = [], ""
    for word in label.split():
        candidate = (current + " " + word).strip()
        if measure.textlength(candidate, font=font) > max_width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    lines.append(current)
    wrapped = "\n".join(lines)
    bounds = measure.multiline_textbbox((0, 0), wrapped, font=font, spacing=2)
    return wrapped, bounds[2] + 8, bounds[3] - bounds[1] + 8, bounds[1]


def annotate(rgb: np.ndarray, compliance: ComplianceResult, language="fr", options: RenderOptions | None = None) -> np.ndarray:
    options = options or RenderOptions()
    canvas = Image.fromarray(rgb).copy()
    draw = ImageDraw.Draw(canvas)
    font_size = max(11, min(18, round(canvas.width / 65)))
    font = _font(font_size)
    thickness = max(2, round(canvas.width / 500))
    occupied = []

    def box(detection, label, color, below=False):
        x1, y1, x2, y2 = detection.bbox
        if options.boxes:
            draw.rectangle((x1, y1, x2, y2), outline=color, width=thickness)
        if not options.labels:
            return
        # Wrap long status labels within the image instead of clipping the key message.
        max_width = max(30, min(canvas.width - 12, 380))
        label, tw, th, baseline = _label_layout(label, font_size, max_width)
        # Choose an anchor with the least overlap with already placed labels.
        # The search is bounded (six candidates), without moving detection boxes.
        anchors = [(x1, y2), (x1, y1 - th), (x2 - tw, y2), (x2 - tw, y1 - th),
                   (x1, y1 + thickness), (x1, y2 - th)]
        if not below:
            anchors[0], anchors[1] = anchors[1], anchors[0]
        candidates = []
        for ax, ay in anchors:
            left = max(0, min(ax, canvas.width - tw))
            top = max(0, min(ay, canvas.height - th))
            overlap = sum(max(0, min(left + tw, ox2) - max(left, ox1)) *
                          max(0, min(top + th, oy2) - max(top, oy1))
                          for ox1, oy1, ox2, oy2 in occupied)
            candidates.append((overlap, left, top))
            if overlap == 0:
                break
        _, left, top = min(candidates, key=lambda item: item[0])
        occupied.append((left, top, left + tw, top + th))
        draw.rectangle((left, top, left + tw, top + th), fill=color)
        draw.multiline_text((left + 4, top + 3 - baseline), label, fill="white", font=font, spacing=2)

    def equipment_label(item):
        return CLASS_NAMES[item.class_id] + (f" {item.confidence:.0%}" if options.scores else "")

    if options.equipment:
        for item in compliance.unassigned:
            box(item, equipment_label(item) + " · " + choose(language, "non associé", "unassigned"), BLUE)
    for person in compliance.people:
        if options.equipment:
            for item in (person.hardhat, person.vest):
                if item:
                    box(item, equipment_label(item), BLUE)
        color = (GREEN if person.status == "detected_compliant" else ORANGE) if options.compliance else BLUE
        label = person.person.id + (f" · {person.person.confidence:.0%}" if options.scores else "")
        if options.compliance:
            label += " · " + tr(person.status, language)
        box(person.person, label, color, below=True)
    return np.array(canvas)


def mark_unanalyzed(bgr: np.ndarray, language="fr") -> np.ndarray:
    import cv2
    output = bgr.copy()
    # OpenCV ASCII text avoids unsupported accented glyphs in video overlays.
    label = "Frame non analysee" if language == "fr" else "Frame not analyzed"
    cv2.rectangle(output, (0, 0), (min(output.shape[1], 300), 32), (48, 37, 23), -1)
    cv2.putText(output, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return output
