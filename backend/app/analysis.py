"""Pattern analysis for POST /api/analyze.

Runs Ishika's photo pipeline (model/CheckMyPhoto.py and model/photo_pipeline.py)
on one photo:
  1. YOLO's confidence that a person is in the photo
  2. which body regions YOLO relies on (each region is covered, the drop measured)
  3. the photo with each pattern in model/best_patterns/ printed on the clothing,
     and YOLO's confidence for each

Her files in model/ stay the single source of truth; this module only calls them.
The API depends on the small `PatternAnalyzer` interface, so tests can use a
fake without PyTorch. The real one needs `pip install -r requirements-vision.txt`.
"""

from __future__ import annotations

import functools
import importlib
import io
import math
import sys
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from app.config import get_settings
from app.detection import InvalidImageError, _looks_like_jpeg_or_png

BACKEND_DIR = Path(__file__).resolve().parents[1]

# Longest side of the images sent back to the app. Keeps the JSON response small.
MAX_RETURNED_SIDE = 720
RETURNED_JPEG_QUALITY = 80

_INVALID_IMAGE = "The uploaded data is not a readable JPEG or PNG image."

# Memory limits for the pipeline, so it fits a small cloud container.
# Images per YOLO call:
YOLO_BATCH = 2
# Covered copies of the photo held at once while building the heatmap:
OCCLUSION_CHUNK = 8


@dataclass(frozen=True)
class RegionScore:
    region: str
    confidence_when_covered: float
    # Positive = covering this region lowered YOLO's confidence (YOLO relies on it).
    drop: float


@dataclass(frozen=True)
class PatternScore:
    pattern: str
    confidence_after: float
    drop: float
    still_detected: bool
    image_jpeg: bytes


@dataclass(frozen=True)
class AnalysisResult:
    image_width: int
    image_height: int
    # Confidence of the most confident person box, 0 if there is none.
    confidence: float
    threshold: float
    # (x1, y1, x2, y2) of that box, or None if no person was found.
    box: tuple[int, int, int, int] | None
    model_identifier: str
    # Biggest drop first.
    regions: list[RegionScore] = field(default_factory=list)
    # Lowest confidence (most effective pattern) first.
    patterns: list[PatternScore] = field(default_factory=list)
    heatmap_jpeg: bytes | None = None


class AnalyzerUnavailableError(RuntimeError):
    """The pipeline can't run (missing package, model files or patterns)."""


class PatternAnalyzer(Protocol):
    def analyze(self, image_bytes: bytes) -> AnalysisResult: ...


def resolve_path(path: str) -> Path:
    """Relative paths in settings are resolved from backend/."""
    p = Path(path)
    return p if p.is_absolute() else (BACKEND_DIR / p).resolve()


class PipelineAnalyzer:
    """Calls Ishika's pipeline functions, with the models loaded once."""

    def __init__(self, model_dir: Path, patterns_dir: Path) -> None:
        if not (model_dir / "photo_pipeline.py").is_file():
            raise AnalyzerUnavailableError(f"photo_pipeline.py was not found in {model_dir}.")
        if not patterns_dir.is_dir():
            raise AnalyzerUnavailableError(f"The patterns folder {patterns_dir} does not exist.")

        # Her scripts import each other by module name, so model/ must be on the path.
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
        try:
            self._cmp = importlib.import_module("CheckMyPhoto")
            self._pipeline = importlib.import_module("photo_pipeline")
        except ImportError as error:
            raise AnalyzerUnavailableError(
                "The pattern analysis needs packages that aren't installed. From backend/, "
                f"run: pip install -r requirements-vision.txt ({error})"
            ) from error

        self._patterns = self._pipeline.load_patterns(str(patterns_dir), 0, 0)
        if not self._patterns:
            raise AnalyzerUnavailableError(f"No pattern images were found in {patterns_dir}.")

        # Use (and download into) model/, next to her scripts, whatever folder
        # uvicorn was started from.
        for name in ("YOLO_WEIGHTS", "POSE_WEIGHTS"):
            weights = Path(getattr(self._cmp, name))
            if not weights.is_absolute():
                setattr(self._cmp, name, str(model_dir / weights))
        try:
            self._models = self._cmp.Models()
        except Exception as error:  # Ultralytics raises several error types here
            raise AnalyzerUnavailableError(f"Could not load the YOLO models: {error}") from error
        # Her Models.detect sends YOLO 16 images at a time. Smaller batches give the
        # same confidences at the same speed on CPU, with far less memory at the peak
        # (measured on the Kiera photo: 1.9 GB at 16, 1.1 GB at 1).
        self._models.detect = functools.partial(self._models.detect, batch=YOLO_BATCH)

        self._model_identifier = f"{Path(self._cmp.YOLO_WEIGHTS).name} + {Path(self._cmp.POSE_WEIGHTS).name}"
        # One set of models is shared by all requests, which take turns.
        self._lock = threading.Lock()

    def analyze(self, image_bytes: bytes) -> AnalysisResult:
        # Same check as the detector: never hand Ultralytics' patched Image.open an
        # unknown format (it tries to pip-install a HEIC plugin at runtime).
        if not _looks_like_jpeg_or_png(image_bytes):
            raise InvalidImageError(_INVALID_IMAGE)
        try:
            img = self._cmp.load_photo(io.BytesIO(image_bytes))
        except Exception as error:  # truncated/corrupt data, decompression bomb, ...
            raise InvalidImageError(_INVALID_IMAGE) from error

        cmp, pipeline = self._cmp, self._pipeline
        height, width = img.shape[:2]
        threshold = float(cmp.DETECT_THRESHOLD)

        with self._lock:
            base, box = self._models.detect([img])[0]
            if box is None:
                return AnalysisResult(width, height, 0.0, threshold, None, self._model_identifier)

            keypoints = self._models.pose(img, box)
            masks = cmp.region_masks(img.shape[:2], box, keypoints)
            covered = cmp.region_drops(img, masks, self._models)  # {region: confidence when covered}
            heat = _occlusion_map(img, self._models, base)

            clothing = pipeline.clothing_mask(masks, "clothes")
            patterned = [pipeline.apply_pattern(img, clothing, tile) for _, tile in self._patterns]
            pattern_confs = self._models.conf(patterned)

        regions = sorted(
            (
                RegionScore(name, round(float(conf), 4), round(float(base - conf), 4))
                for name, conf in covered.items()
            ),
            key=lambda r: r.drop,
            reverse=True,
        )
        patterns = sorted(
            (
                PatternScore(
                    pattern=name,
                    confidence_after=round(float(conf), 4),
                    drop=round(float(base - conf), 4),
                    still_detected=bool(conf >= threshold),
                    image_jpeg=_encode_jpeg(image),
                )
                for (name, _), image, conf in zip(self._patterns, patterned, pattern_confs)
            ),
            key=lambda p: p.confidence_after,
        )

        x1, y1, x2, y2 = (int(round(v)) for v in box)
        return AnalysisResult(
            image_width=width,
            image_height=height,
            confidence=round(float(base), 4),
            threshold=threshold,
            box=(max(0, x1), max(0, y1), min(width, x2), min(height, y2)),
            model_identifier=self._model_identifier,
            regions=regions,
            patterns=patterns,
            heatmap_jpeg=_encode_jpeg(_heatmap_overlay(img, heat)),
        )


def _occlusion_map(img, models, base, grid=12):
    """Same result as CheckMyPhoto.occlusion_map, but builds the covered copies of
    the photo a few at a time. Hers builds all 121 at once (~450 MB for a 1280px
    photo) before running YOLO on them."""
    import numpy as np

    H, W = img.shape[:2]
    ph, pw = math.ceil(2 * H / grid), math.ceil(2 * W / grid)
    spots = [(round(i * H / grid), round(j * W / grid)) for i in range(grid - 1) for j in range(grid - 1)]
    heat, cnt = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    for start in range(0, len(spots), OCCLUSION_CHUNK):
        chunk = spots[start : start + OCCLUSION_CHUNK]
        variants = []
        for y, x in chunk:
            v = img.copy()
            v[y : y + ph, x : x + pw] = 128
            variants.append(v)
        for (y, x), c in zip(chunk, models.conf(variants)):
            heat[y : y + ph, x : x + pw] += base - c
            cnt[y : y + ph, x : x + pw] += 1
    return heat / np.maximum(cnt, 1)


def _heatmap_overlay(img, heat):
    """The photo with the areas that matter most to YOLO tinted red."""
    import numpy as np

    positive = np.clip(heat, 0, None)
    peak = float(positive.max())
    strength = positive / peak if peak > 0 else positive
    red = np.zeros_like(img)
    red[..., 2] = 255  # BGR
    alpha = (0.65 * strength)[..., None]
    return (img * (1 - alpha) + red * alpha).astype(np.uint8)


def _encode_jpeg(bgr) -> bytes:
    import cv2

    height, width = bgr.shape[:2]
    scale = MAX_RETURNED_SIDE / max(height, width)
    if scale < 1:
        bgr = cv2.resize(bgr, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, RETURNED_JPEG_QUALITY])
    if not ok:
        raise RuntimeError("Could not encode an analysis image as JPEG.")
    return data.tobytes()


@lru_cache
def get_analyzer() -> PatternAnalyzer:
    """Load the models once and reuse them. A failed load is retried on the next call."""
    settings = get_settings()
    return PipelineAnalyzer(
        resolve_path(settings.analysis_model_dir),
        resolve_path(settings.analysis_patterns_dir),
    )
