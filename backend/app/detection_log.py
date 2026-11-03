"""Appends every detection request to a CSV file: the experiment log.

One row per detected person, or one row with empty box columns when nobody
was found, so every photo appears in the log. `frame_id` ties together the
rows that came from the same photo.

The lock only coordinates threads inside one server process. Run uvicorn with
a single worker (the default) while this file is the log.
"""

from __future__ import annotations

import csv
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from app.config import get_settings
from app.detection import DetectionResult

CSV_COLUMNS = [
    "timestamp",
    "session_id",
    "frame_id",
    "condition",
    "person_detected",
    "person_count",
    "box_index",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "image_width",
    "image_height",
    "inference_ms",
]

# Spreadsheet apps treat cells starting with these as formulas.
_FORMULA_PREFIXES = ("=", "+", "-", "@")


def _safe_text(value: str | None) -> str:
    text = (value or "").strip()
    return f"'{text}" if text.startswith(_FORMULA_PREFIXES) else text


class DetectionLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def append(
        self,
        *,
        frame_id: str,
        session_id: str | None,
        condition: str | None,
        result: DetectionResult,
        inference_ms: int,
        timestamp: datetime | None = None,
    ) -> None:
        """Write the rows for one photo. Raises OSError if the file can't be written."""
        when = (timestamp or datetime.now().astimezone()).isoformat(timespec="milliseconds")
        shared = {
            "timestamp": when,
            "session_id": _safe_text(session_id),
            "frame_id": frame_id,
            "condition": _safe_text(condition),
            "person_detected": bool(result.boxes),
            "person_count": len(result.boxes),
            "image_width": result.image_width,
            "image_height": result.image_height,
            "inference_ms": inference_ms,
        }

        if result.boxes:
            rows = [
                {
                    **shared,
                    "box_index": index,
                    "confidence": round(box.confidence, 4),
                    "x1": box.x1,
                    "y1": box.y1,
                    "x2": box.x2,
                    "y2": box.y2,
                }
                for index, box in enumerate(result.boxes)
            ]
        else:
            rows = [shared]  # box columns stay empty

        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.path.exists() or self.path.stat().st_size == 0
            with self.path.open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, restval="")
                if write_header:
                    writer.writeheader()
                writer.writerows(rows)


@lru_cache
def get_detection_log() -> DetectionLog:
    # A relative path is resolved from the folder uvicorn is started in (backend/).
    return DetectionLog(Path(get_settings().detections_csv_path))
