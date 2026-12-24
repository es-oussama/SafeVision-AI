import io

import numpy as np
from PIL import Image
import pytest

from src.detector import PPEDetector, ModelValidationError, validate_class_names
from src.schemas import CLASS_NAMES
from src.utils import load_image


def test_missing_model_fails_without_fallback(tmp_path):
    with pytest.raises(ModelValidationError, match="No fallback"):
        PPEDetector(tmp_path / "best.pt")


def test_invalid_checkpoint_fails_explicitly(tmp_path):
    checkpoint = tmp_path / "invalid.pt"
    checkpoint.write_bytes(b"not a PyTorch model")
    with pytest.raises(ModelValidationError, match="Cannot load"):
        PPEDetector(checkpoint)


@pytest.mark.parametrize("names", [{0: "person", 1: "Hardhat", 2: "Safety Vest"},
                                   {0: "Hardhat", 1: "Person", 2: "Safety Vest", 3: "NO-Hardhat"}])
def test_wrong_classes_are_rejected(names):
    with pytest.raises(ModelValidationError, match="mapping mismatch"):
        validate_class_names(names)


@pytest.mark.integration
def test_actual_checkpoint_load_and_class_ids(detector):
    assert detector.metadata["checkpoint"] == "best.pt"
    assert detector.metadata["checkpoint_ultralytics"] == "8.4.219"
    assert detector.model.names == CLASS_NAMES
    assert detector.metadata["device"] == "cpu"
    import torch
    assert torch.version.cuda is None


@pytest.mark.integration
def test_actual_cpu_inference_on_rgb_image(detector):
    pixels = np.random.default_rng(7).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    result = detector.predict(pixels)
    assert result.width == 320 and result.height == 240
    assert result.inference_ms > 0
    assert result.detector_ms >= result.inference_ms
    assert all(d.class_id in CLASS_NAMES for d in result.detections)
    assert detector.model.predictor.args.imgsz == 416
    assert detector.model.predictor.args.device == "cpu"
    assert detector.model.predictor.args.rect is False


def test_invalid_image_bytes_and_disguised_extension():
    with pytest.raises(ValueError):
        load_image(b"not a PNG")
    stream = io.BytesIO()
    Image.new("RGB", (10, 10)).save(stream, format="GIF")
    with pytest.raises(ValueError, match="JPEG and PNG"):
        load_image(stream.getvalue())


@pytest.mark.parametrize("data", [b"\xff\xd8\xffbroken", b"\x89PNG\r\n\x1a\nbroken"])
def test_corrupted_raster_signatures_are_rejected_without_optional_plugins(data):
    with pytest.raises(ValueError, match="Invalid"):
        load_image(data)


def test_rgba_image_is_composited_on_white():
    stream = io.BytesIO()
    Image.new("RGBA", (10, 10), (255, 0, 0, 0)).save(stream, format="PNG")
    pixels = load_image(stream.getvalue())
    assert pixels.shape == (10, 10, 3)
    assert np.all(pixels == 255)


def test_exif_orientation_is_applied():
    stream = io.BytesIO()
    source = Image.new("RGB", (20, 10))
    exif = source.getexif()
    exif[274] = 6
    source.save(stream, "JPEG", exif=exif)
    assert load_image(stream.getvalue()).shape == (20, 10, 3)


@pytest.mark.integration
@pytest.mark.parametrize("pixels", [np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3), np.float32)])
def test_bad_pixel_layout_rejected(detector, pixels):
    with pytest.raises(ValueError, match="RGB uint8"):
        detector.predict(pixels)


@pytest.mark.integration
def test_invalid_threshold_rejected(detector):
    with pytest.raises(ValueError, match="Confidence"):
        detector.predict(np.zeros((10, 10, 3), np.uint8), confidence=0)
