"""POST /api/analyze: one photo in -> YOLO confidence, the body regions YOLO relies
on, and how much each of Ishika's patterns lowers the confidence. Saved to the database."""

import base64
import logging
import time
import uuid
from collections.abc import Callable

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.analysis import AnalyzerUnavailableError, PatternAnalyzer, get_analyzer
from app.analysis_store import get_analysis_saver
from app.config import Settings, get_settings
from app.detection import InvalidImageError
from app.routers.detect import decode_image
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    PatternResult,
    PersonDetection,
    RegionResult,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def provide_analyzer() -> PatternAnalyzer:
    """FastAPI dependency. Tests override this with a fake analyzer."""
    try:
        return get_analyzer()
    except AnalyzerUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# A plain `def` (not async) so FastAPI runs the models in a worker thread
# instead of blocking the server's event loop. Takes ~20s on a laptop CPU.
@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(
    body: AnalyzeRequest,
    analyzer: PatternAnalyzer = Depends(provide_analyzer),
    save: Callable[..., None] = Depends(get_analysis_saver),
    settings: Settings = Depends(get_settings),
) -> AnalyzeResponse:
    image_bytes = decode_image(body.image_base64)
    if len(image_bytes) > settings.max_image_bytes:
        raise HTTPException(status_code=413, detail="Image is too large.")

    started = time.perf_counter()
    try:
        result = analyzer.analyze(image_bytes)
    except InvalidImageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    inference_ms = round((time.perf_counter() - started) * 1000)

    frame_id = uuid.uuid4().hex[:12]
    try:
        save(
            frame_id=frame_id,
            session_id=body.session_id,
            condition=body.condition,
            result=result,
            inference_ms=inference_ms,
        )
        saved_to_database = True
    except SQLAlchemyError:
        logger.exception("Could not save analysis %s to the database", frame_id)
        saved_to_database = False

    person = None
    if result.box is not None:
        x1, y1, x2, y2 = result.box
        person = PersonDetection(confidence=result.confidence, x1=x1, y1=y1, x2=x2, y2=y2)

    return AnalyzeResponse(
        frame_id=frame_id,
        person_detected=result.box is not None and result.confidence >= result.threshold,
        confidence=result.confidence,
        threshold=result.threshold,
        person=person,
        image_width=result.image_width,
        image_height=result.image_height,
        most_important_region=result.regions[0].region if result.regions else None,
        regions=[
            RegionResult(region=r.region, confidence_when_covered=r.confidence_when_covered, drop=r.drop)
            for r in result.regions
        ],
        patterns=[
            PatternResult(
                pattern=p.pattern,
                confidence_after=p.confidence_after,
                drop=p.drop,
                still_detected=p.still_detected,
                image_base64=b64(p.image_jpeg),
            )
            for p in result.patterns
        ],
        best_pattern=result.patterns[0].pattern if result.patterns else None,
        heatmap_base64=b64(result.heatmap_jpeg) if result.heatmap_jpeg else None,
        model=result.model_identifier,
        inference_ms=inference_ms,
        saved_to_database=saved_to_database,
    )
