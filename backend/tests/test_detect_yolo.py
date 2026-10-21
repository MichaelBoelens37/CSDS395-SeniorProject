"""Checks the real YOLO detector. Skipped unless requirements-vision.txt is
installed, so CI (which doesn't install PyTorch) skips it.

Uses the YOLO weights from settings (yolo11n.pt, downloaded on first use) and
Ultralytics' bundled sample photo of people next to a bus.
"""

import io

import pytest

pytest.importorskip("ultralytics")

from PIL import Image  # noqa: E402  (installed with ultralytics)
from ultralytics.utils import ASSETS  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.detection import InvalidImageError, YoloPersonDetector  # noqa: E402


@pytest.fixture(scope="module")
def detector():
    settings = get_settings()
    return YoloPersonDetector(settings.yolo_model_path, settings.detection_confidence)


def jpeg_bytes(image: Image.Image, exif: Image.Exif | None = None) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif or Image.Exif())
    return buffer.getvalue()


def test_finds_people_in_sample_photo(detector):
    result = detector.detect((ASSETS / "bus.jpg").read_bytes())

    assert len(result.boxes) >= 2
    assert all(0 < b.confidence <= 1 for b in result.boxes)
    assert all(0 <= b.x1 < b.x2 <= result.image_width for b in result.boxes)
    assert all(0 <= b.y1 < b.y2 <= result.image_height for b in result.boxes)
    confidences = [b.confidence for b in result.boxes]
    assert confidences == sorted(confidences, reverse=True)


def test_finds_nobody_in_blank_image(detector):
    blank = Image.new("RGB", (640, 480), "gray")
    assert detector.detect(jpeg_bytes(blank)).boxes == []


def test_reports_size_after_exif_rotation(detector):
    # Stored as 640x480 with "rotate 90°" in EXIF: viewers show it as 480x640.
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation tag: rotate 90° clockwise
    rotated = jpeg_bytes(Image.new("RGB", (640, 480), "gray"), exif)

    result = detector.detect(rotated)
    assert (result.image_width, result.image_height) == (480, 640)


def test_rejects_bytes_that_are_not_an_image(detector):
    with pytest.raises(InvalidImageError):
        detector.detect(b"definitely not a jpeg")


def test_rejects_corrupt_jpeg(detector):
    blank = jpeg_bytes(Image.new("RGB", (64, 64), "gray"))
    with pytest.raises(InvalidImageError):
        detector.detect(blank[:40])  # valid JPEG header, then cut off


def test_rejects_other_image_formats(detector):
    # The API contract is JPEG or PNG; anything else is refused up front.
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "gray").save(buffer, format="GIF")
    with pytest.raises(InvalidImageError):
        detector.detect(buffer.getvalue())


def test_accepts_png(detector):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), "gray").save(buffer, format="PNG")
    result = detector.detect(buffer.getvalue())
    assert (result.image_width, result.image_height) == (64, 48)
