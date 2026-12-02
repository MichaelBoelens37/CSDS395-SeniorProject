"""Runs Ishika's real pipeline (model/) on a real photo.

Skipped unless the vision packages are installed (pip install -r
requirements-vision.txt) and the model files are present. Slow: ~20s on a laptop,
and the first run downloads the YOLO weights into model/.
"""

from pathlib import Path

import pytest

pytest.importorskip("ultralytics")
pytest.importorskip("pandas")

from app.analysis import PipelineAnalyzer, resolve_path  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.detection import InvalidImageError  # noqa: E402

settings = get_settings()
MODEL_DIR = resolve_path(settings.analysis_model_dir)
PATTERNS_DIR = resolve_path(settings.analysis_patterns_dir)
PHOTO = MODEL_DIR / "kieraright.jpeg"

if not (PHOTO.is_file() and PATTERNS_DIR.is_dir()):
    pytest.skip("model/ test photo or patterns not present", allow_module_level=True)


@pytest.fixture(scope="module")
def analyzer():
    return PipelineAnalyzer(MODEL_DIR, PATTERNS_DIR)


def test_real_photo(analyzer):
    result = analyzer.analyze(PHOTO.read_bytes())

    assert result.confidence > result.threshold
    assert result.box is not None
    x1, y1, x2, y2 = result.box
    assert 0 <= x1 < x2 <= result.image_width and 0 <= y1 < y2 <= result.image_height

    assert result.regions
    assert [r.drop for r in result.regions] == sorted((r.drop for r in result.regions), reverse=True)

    pattern_files = [p for p in PATTERNS_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    assert len(result.patterns) == len(pattern_files)
    confs = [p.confidence_after for p in result.patterns]
    assert confs == sorted(confs)
    for p in result.patterns:
        assert p.image_jpeg.startswith(b"\xff\xd8")
        assert p.drop == pytest.approx(result.confidence - p.confidence_after, abs=1e-3)
    assert result.heatmap_jpeg.startswith(b"\xff\xd8")


def test_rejects_non_image(analyzer):
    with pytest.raises(InvalidImageError):
        analyzer.analyze(b"definitely not an image")
