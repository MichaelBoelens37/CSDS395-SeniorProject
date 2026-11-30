"""POST /api/detect: run person detection on one photo and log it to the CSV."""

import base64
import binascii
import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.detection_store import save_detection

from app.config import Settings, get_settings
from app.detection import (
    DetectorUnavailableError,
    InvalidImageError,
    PersonDetector,
    get_detector,
)
from app.detection_log import DetectionLog, get_detection_log
from app.schemas import DetectRequest, DetectResponse, PersonDetection

logger = logging.getLogger(__name__)

router = APIRouter()


def provide_detector() -> PersonDetector:
    """FastAPI dependency. Tests override this with a fake detector."""
    try:
        return get_detector()
    except DetectorUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def decode_image(image_base64: str) -> bytes:
    data = image_base64.strip()
    if data.startswith("data:") and "," in data:
        data = data.split(",", 1)[1]
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as error:
        raise HTTPException(status_code=422, detail="image_base64 is not valid base64.") from error


# A plain `def` (not async) so FastAPI runs the model in a worker thread
# instead of blocking the server's event loop.
@router.post("/detect", response_model=DetectResponse)
def detect(
    body: DetectRequest,
    detector: PersonDetector = Depends(provide_detector),
    log: DetectionLog = Depends(get_detection_log),
    settings: Settings = Depends(get_settings),
) -> DetectResponse:
    image_bytes = decode_image(body.image_base64)
    if len(image_bytes) > settings.max_image_bytes:
        raise HTTPException(status_code=413, detail="Image is too large.")

    started = time.perf_counter()
    try:
        result = detector.detect(image_bytes)
    except InvalidImageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    inference_ms = round((time.perf_counter() - started) * 1000)

    frame_id = uuid.uuid4().hex[:12]

    # Save detection data to database
    try:
        save_detection(
            frame_id=frame_id,
            session_id=body.session_id,
            condition=body.condition,
            result=result,
            inference_ms=inference_ms,
            model_identifier=settings.yolo_model_path,
            confidence_threshold=settings.detection_confidence,
        )
        saved_to_database = True
    except SQLAlchemyError:
        logger.exception(
            "Could not save detection %s to the database",
            frame_id,
        )
        saved_to_database = False

    # A logging failure shouldn't throw away a good detection, but the app
    # needs to know the row is missing from the experiment data.
    try:
        log.append(
            frame_id=frame_id,
            session_id=body.session_id,
            condition=body.condition,
            result=result,
            inference_ms=inference_ms,
        )
        logged = True
    except OSError:
        logger.exception("Could not write detection %s to %s", frame_id, log.path)
        logged = False

    return DetectResponse(
        frame_id=frame_id,
        person_detected=bool(result.boxes),
        person_count=len(result.boxes),
        inference_ms=inference_ms,
        image_width=result.image_width,
        image_height=result.image_height,
        detections=[
            PersonDetection(confidence=b.confidence, x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2)
            for b in result.boxes
        ],
        logged=logged,
        saved_to_database=saved_to_database,
    )
