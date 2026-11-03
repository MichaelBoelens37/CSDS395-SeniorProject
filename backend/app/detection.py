"""Person detection with YOLO.

The API depends on the small `PersonDetector` interface rather than on YOLO
directly, so tests (and CI) can swap in a fake detector without installing
PyTorch. The real detector needs `pip install -r requirements-vision.txt`.
"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol

from app.config import get_settings

# YOLO models trained on COCO use class 0 for "person".
PERSON_CLASS_ID = 0

# File signatures for the formats the API accepts.
_JPEG_SIGNATURE = b"\xff\xd8\xff"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _looks_like_jpeg_or_png(data: bytes) -> bool:
    return data.startswith(_JPEG_SIGNATURE) or data.startswith(_PNG_SIGNATURE)


@dataclass(frozen=True)
class PersonBox:
    """One detected person. Coordinates are pixels in the (upright) image."""

    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class DetectionResult:
    image_width: int
    image_height: int
    boxes: list[PersonBox] = field(default_factory=list)


class InvalidImageError(ValueError):
    """The uploaded bytes are not an image we can decode."""


class DetectorUnavailableError(RuntimeError):
    """The model can't be loaded (missing package or weights)."""


class PersonDetector(Protocol):
    def detect(self, image_bytes: bytes) -> DetectionResult: ...


class YoloPersonDetector:
    """Runs an Ultralytics YOLO model and keeps only person detections."""

    def __init__(self, model_path: str, confidence: float) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise DetectorUnavailableError(
                "Ultralytics is not installed. From backend/, run: "
                "pip install -r requirements-vision.txt"
            ) from error

        from PIL import Image

        try:
            self._model = YOLO(model_path)
            # The first inference is several times slower than later ones while
            # PyTorch initializes. Run it now so the first real photo's
            # inference_ms in the CSV isn't inflated.
            self._model(Image.new("RGB", (640, 640)), verbose=False)
        except Exception as error:  # Ultralytics raises several error types here
            raise DetectorUnavailableError(
                f"Could not load YOLO weights from '{model_path}': {error}"
            ) from error

        self._confidence = confidence
        # One model instance is shared by all requests. FastAPI runs sync routes
        # in a thread pool, and YOLO inference is not documented as thread-safe,
        # so requests take turns.
        self._lock = threading.Lock()

    def detect(self, image_bytes: bytes) -> DetectionResult:
        from PIL import Image, ImageOps

        invalid = "The uploaded data is not a readable JPEG or PNG image."

        # Check the format before Pillow sees the bytes. Ultralytics replaces
        # Image.open, and for an unrecognised file it tries to pip-install a
        # HEIC plugin at runtime; a bad upload must not trigger that.
        if not _looks_like_jpeg_or_png(image_bytes):
            raise InvalidImageError(invalid)

        try:
            source = Image.open(io.BytesIO(image_bytes))
            source.load()
        except Exception as error:  # truncated/corrupt data, decompression bomb, ...
            raise InvalidImageError(invalid) from error

        # Phone photos can be stored sideways with an EXIF "rotate me" tag.
        # Rotating here means box coordinates match the photo as people see it.
        image = ImageOps.exif_transpose(source).convert("RGB")

        with self._lock:
            results = self._model(
                image, conf=self._confidence, classes=[PERSON_CLASS_ID], verbose=False
            )

        boxes: list[PersonBox] = []
        for box in results[0].boxes:
            if int(box.cls[0]) != PERSON_CLASS_ID:
                continue
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0])
            boxes.append(PersonBox(float(box.conf[0]), x1, y1, x2, y2))

        boxes.sort(key=lambda b: b.confidence, reverse=True)
        return DetectionResult(image_width=image.width, image_height=image.height, boxes=boxes)


@lru_cache
def get_detector() -> PersonDetector:
    """Load the model once and reuse it. A failed load is retried on the next call."""
    settings = get_settings()
    return YoloPersonDetector(settings.yolo_model_path, settings.detection_confidence)
