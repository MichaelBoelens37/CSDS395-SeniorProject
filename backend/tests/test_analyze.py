"""Tests for POST /api/analyze.

These use a fake analyzer and a fake database saver, so they run without PyTorch
and never touch the shared database. test_analyze_pipeline.py runs Ishika's
real pipeline when its packages are installed.
"""

import base64

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.analysis import AnalysisResult, AnalyzerUnavailableError, PatternScore, RegionScore
from app.analysis_store import get_analysis_saver
from app.detection import InvalidImageError
from app.main import app
from app.routers import analyze as analyze_router

client = TestClient(app)

GOOD_IMAGE = b"pretend-jpeg-bytes"
BAD_IMAGE = b"not-an-image"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class FakeAnalyzer:
    def __init__(self, result: AnalysisResult) -> None:
        self.result = result
        self.calls: list[bytes] = []

    def analyze(self, image_bytes: bytes) -> AnalysisResult:
        self.calls.append(image_bytes)
        if image_bytes == BAD_IMAGE:
            raise InvalidImageError("The uploaded data is not a readable JPEG or PNG image.")
        return self.result


class FakeSaver:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, **kwargs) -> None:
        self.calls.append(kwargs)
        if self.error:
            raise self.error


PERSON = AnalysisResult(
    image_width=960,
    image_height=1280,
    confidence=0.859,
    threshold=0.25,
    box=(100, 50, 600, 1200),
    model_identifier="yolov8n.pt + yolov8n-pose.pt",
    regions=[
        RegionScore("legs", 0.846, 0.013),
        RegionScore("arms", 0.866, -0.006),
    ],
    patterns=[
        PatternScore("pattern2", 0.689, 0.170, True, b"jpeg-2"),
        PatternScore("pattern1", 0.702, 0.157, True, b"jpeg-1"),
    ],
    heatmap_jpeg=b"heatmap-jpeg",
)
NOBODY = AnalysisResult(
    image_width=640, image_height=480, confidence=0.0, threshold=0.25, box=None,
    model_identifier="yolov8n.pt + yolov8n-pose.pt",
)


@pytest.fixture
def use():
    """use(result, saver) wires a fake analyzer and database saver into the app."""

    def _use(result: AnalysisResult, saver: FakeSaver | None = None):
        fake = FakeAnalyzer(result)
        saver = saver or FakeSaver()
        app.dependency_overrides[analyze_router.provide_analyzer] = lambda: fake
        app.dependency_overrides[get_analysis_saver] = lambda: saver
        return fake, saver

    yield _use
    app.dependency_overrides.clear()


def post(image: bytes = GOOD_IMAGE, **extra):
    return client.post("/api/analyze", json={"image_base64": b64(image), **extra})


def test_returns_confidence_regions_and_patterns(use):
    fake, saver = use(PERSON)

    res = post()

    assert res.status_code == 200
    body = res.json()
    assert fake.calls == [GOOD_IMAGE]
    assert body["person_detected"] is True
    assert body["confidence"] == 0.859
    assert body["threshold"] == 0.25
    assert body["person"] == {"confidence": 0.859, "x1": 100, "y1": 50, "x2": 600, "y2": 1200}
    assert (body["image_width"], body["image_height"]) == (960, 1280)
    assert body["most_important_region"] == "legs"
    assert [r["region"] for r in body["regions"]] == ["legs", "arms"]
    assert body["regions"][0] == {"region": "legs", "confidence_when_covered": 0.846, "drop": 0.013}
    assert body["best_pattern"] == "pattern2"
    assert body["patterns"][0] == {
        "pattern": "pattern2",
        "confidence_after": 0.689,
        "drop": 0.17,
        "still_detected": True,
        "image_base64": b64(b"jpeg-2"),
    }
    assert body["heatmap_base64"] == b64(b"heatmap-jpeg")
    assert body["model"] == "yolov8n.pt + yolov8n-pose.pt"
    assert body["saved_to_database"] is True
    assert len(body["frame_id"]) == 12


def test_saves_the_analysis_with_session_and_condition(use):
    _, saver = use(PERSON)

    res = post(session_id="demo-1", condition="yellow shirt, outdoors")

    assert res.status_code == 200
    [call] = saver.calls
    assert call["frame_id"] == res.json()["frame_id"]
    assert call["session_id"] == "demo-1"
    assert call["condition"] == "yellow shirt, outdoors"
    assert call["result"] is PERSON
    assert call["inference_ms"] >= 0


def test_no_person_returns_empty_analysis(use):
    use(NOBODY)

    body = post().json()

    assert body["person_detected"] is False
    assert body["person"] is None
    assert body["regions"] == [] and body["patterns"] == []
    assert body["most_important_region"] is None
    assert body["best_pattern"] is None
    assert body["heatmap_base64"] is None


def test_database_failure_still_returns_the_analysis(use):
    use(PERSON, FakeSaver(OperationalError("INSERT", {}, Exception("no such table"))))

    res = post()

    assert res.status_code == 200
    assert res.json()["saved_to_database"] is False
    assert res.json()["best_pattern"] == "pattern2"


def test_rejects_unreadable_image(use):
    _, saver = use(PERSON)

    res = post(BAD_IMAGE)

    assert res.status_code == 422
    assert saver.calls == []


def test_rejects_invalid_base64(use):
    use(PERSON)

    res = client.post("/api/analyze", json={"image_base64": "not base64!!"})

    assert res.status_code == 422


def test_returns_503_when_pipeline_cannot_load(monkeypatch):
    def broken():
        raise AnalyzerUnavailableError("No pattern images were found.")

    monkeypatch.setattr(analyze_router, "get_analyzer", broken)

    res = post()

    assert res.status_code == 503
    assert res.json()["detail"] == "No pattern images were found."
