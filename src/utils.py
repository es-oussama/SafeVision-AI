"""File validation and local-only runtime configuration."""

import hashlib
import io
import os
from pathlib import Path
import struct
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from PIL.JpegImagePlugin import JpegImageFile
from PIL.PngImagePlugin import PngImageFile

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best.pt"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000


def configure_runtime():
    # Prevent telemetry, update checks and implicit model downloads during inference.
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".cache" / "ultralytics")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_VERBOSE"] = "false"
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_image(data: bytes) -> np.ndarray:
    """Validate actual content; return EXIF-corrected RGB uint8 pixels."""
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image must be non-empty and at most 20 MiB.")
    # Use only the two requested decoders. Ultralytics patches Image.open globally
    # and tries a HEIF plugin on invalid input; that behavior must not trigger here.
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        decoder = PngImageFile
    elif data.startswith(b"\xff\xd8\xff"):
        decoder = JpegImageFile
    else:
        raise ValueError("Only JPEG and PNG images are supported.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with decoder(io.BytesIO(data)) as probe:
                if probe.width * probe.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Image exceeds the 24 megapixel limit.")
                probe.verify()
            with decoder(io.BytesIO(data)) as source:
                corrected = ImageOps.exif_transpose(source)
                if "A" in corrected.getbands() or "transparency" in corrected.info:
                    rgba = corrected.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, "white")
                    corrected = Image.alpha_composite(background, rgba)
                return np.array(corrected.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, SyntaxError, struct.error, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("Invalid, corrupted or oversized image.") from exc


def png_bytes(rgb: np.ndarray) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return stream.getvalue()
