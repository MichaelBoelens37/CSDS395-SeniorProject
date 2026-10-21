"""Tests for POST /api/detect.

These use a fake detector, so they run without PyTorch (fast, and fine for CI).
test_detect_yolo.py checks the real model when Ultralytics is installed.
"""

import base64
import csv

import pytest
from fastapi.testclient import TestClient

from app.detection import DetectionResult, DetectorUnavailableError, InvalidImageError, PersonBox
from app.detection_log import CSV_COLUMNS, DetectionLog, get_detection_log
from app.main import app
from app.routers import detect as detect_router

client = TestClient(app)

GOOD_IMAGE = b"pretend-jpeg-bytes"
BAD_IMAGE = b"not-an-image"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class FakeDetector:
    """Returns whatever result it was given; rejects BAD_IMAGE like the real one would."""

    def __init__(self, result: DetectionResult) -> None:
        self.result = result
        self.calls: list[bytes] = []

    def detect(self, image_bytes: bytes) -> DetectionResult:
        self.calls.append(image_bytes)
        if image_bytes == BAD_IMAGE:
            raise InvalidImageError("The uploaded data is not a readable JPEG or PNG image.")
        return self.result


TWO_PEOPLE = DetectionResult(
    image_width=960,
    image_height=1280,
    boxes=[PersonBox(0.91, 10, 20, 300, 1200), PersonBox(0.42, 500, 100, 900, 1250)],
)
NOBODY = DetectionResult(image_width=640, image_height=480, boxes=[])


@pytest.fixture
def csv_path(tmp_path):
    return tmp_path / "detections.csv"


@pytest.fixture
def use(csv_path):
    """use(result) wires a fake detector and a temporary CSV into the app."""

    def _use(result: DetectionResult) -> FakeDetector:
        fake = FakeDetector(result)
        app.dependency_overrides[detect_router.provide_detector] = lambda: fake
        app.dependency_overrides[get_detection_log] = lambda: DetectionLog(csv_path)
        return fake

    yield _use
    app.dependency_overrides.clear()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_returns_people_sorted_by_detector(use):
    use(TWO_PEOPLE)
    res = client.post("/api/detect", json={"image_base64": b64(GOOD_IMAGE)})

    assert res.status_code == 200
    body = res.json()
    assert body["person_detected"] is True
    assert body["person_count"] == 2
    assert body["image_width"] == 960
    assert body["image_height"] == 1280
    assert body["detections"][0] == {"confidence": 0.91, "x1": 10, "y1": 20, "x2": 300, "y2": 1200}
    assert body["logged"] is True
    assert len(body["frame_id"]) == 12
    assert body["inference_ms"] >= 0


def test_passes_decoded_bytes_to_detector(use):
    fake = use(NOBODY)
    client.post("/api/detect", json={"image_base64": b64(GOOD_IMAGE)})
    assert fake.calls == [GOOD_IMAGE]


def test_accepts_data_url_prefix(use):
    fake = use(NOBODY)
    res = client.post(
        "/api/detect", json={"image_base64": "data:image/jpeg;base64," + b64(GOOD_IMAGE)}
    )
    assert res.status_code == 200
    assert fake.calls == [GOOD_IMAGE]


def test_writes_one_csv_row_per_person(use, csv_path):
    use(TWO_PEOPLE)
    res = client.post(
        "/api/detect",
        json={"image_base64": b64(GOOD_IMAGE), "session_id": "s-1", "condition": "black hoodie"},
    )
    rows = read_csv(csv_path)

    assert list(rows[0].keys()) == CSV_COLUMNS
    assert len(rows) == 2
    assert {r["frame_id"] for r in rows} == {res.json()["frame_id"]}
    assert [r["box_index"] for r in rows] == ["0", "1"]
    assert rows[0]["session_id"] == "s-1"
    assert rows[0]["condition"] == "black hoodie"
    assert rows[0]["person_detected"] == "True"
    assert rows[0]["person_count"] == "2"
    assert rows[1]["confidence"] == "0.42"


def test_writes_a_row_when_nobody_is_found(use, csv_path):
    use(NOBODY)
    client.post("/api/detect", json={"image_base64": b64(GOOD_IMAGE)})
    rows = read_csv(csv_path)

    assert len(rows) == 1
    assert rows[0]["person_detected"] == "False"
    assert rows[0]["person_count"] == "0"
    assert rows[0]["confidence"] == ""
    assert rows[0]["x1"] == ""


def test_appends_and_writes_header_once(use, csv_path):
    use(NOBODY)
    for _ in range(3):
        client.post("/api/detect", json={"image_base64": b64(GOOD_IMAGE)})

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("timestamp,")
    assert sum(line.startswith("timestamp,") for line in lines) == 1
    assert len(lines) == 4


def test_neutralizes_spreadsheet_formulas_in_condition(use, csv_path):
    use(NOBODY)
    client.post("/api/detect", json={"image_base64": b64(GOOD_IMAGE), "condition": "=1+1"})
    assert read_csv(csv_path)[0]["condition"] == "'=1+1"


def test_still_answers_when_csv_cannot_be_written(use, csv_path):
    use(TWO_PEOPLE)
    csv_path.mkdir()  # a folder where the file should be: opening it fails
    res = client.post("/api/detect", json={"image_base64": b64(GOOD_IMAGE)})

    assert res.status_code == 200
    assert res.json()["logged"] is False
    assert res.json()["person_count"] == 2


def test_rejects_invalid_base64(use):
    use(NOBODY)
    res = client.post("/api/detect", json={"image_base64": "not base64!!"})
    assert res.status_code == 422


def test_rejects_unreadable_image(use, csv_path):
    use(NOBODY)
    res = client.post("/api/detect", json={"image_base64": b64(BAD_IMAGE)})
    assert res.status_code == 422
    assert not csv_path.exists()  # failed requests aren't logged


def test_rejects_missing_image(use):
    use(NOBODY)
    assert client.post("/api/detect", json={}).status_code == 422


@pytest.mark.parametrize("session_id", ["has space", "semi;colon", "x" * 65])
def test_rejects_bad_session_id(use, session_id):
    use(NOBODY)
    res = client.post(
        "/api/detect", json={"image_base64": b64(GOOD_IMAGE), "session_id": session_id}
    )
    assert res.status_code == 422


def test_rejects_oversized_image(use, monkeypatch):
    use(NOBODY)
    settings = detect_router.get_settings()
    monkeypatch.setattr(settings, "max_image_bytes", 5)
    res = client.post("/api/detect", json={"image_base64": b64(GOOD_IMAGE)})
    assert res.status_code == 413


def test_returns_503_when_model_cannot_load(monkeypatch, csv_path):
    def broken():
        raise DetectorUnavailableError("Ultralytics is not installed.")

    monkeypatch.setattr(detect_router, "get_detector", broken)
    app.dependency_overrides[get_detection_log] = lambda: DetectionLog(csv_path)
    try:
        res = client.post("/api/detect", json={"image_base64": b64(GOOD_IMAGE)})
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 503
    assert "Ultralytics" in res.json()["detail"]
