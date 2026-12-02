"""Saves one pattern analysis to the database: the photo, the run, the person box,
each region's score and each pattern's score."""

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.analysis import AnalysisResult
from app.database import Detection, Image, Job, PatternResult, RegionResult, engine


def save_analysis(
    *,
    frame_id: str,
    session_id: str | None,
    condition: str | None,
    result: AnalysisResult,
    inference_ms: int,
) -> None:
    """All or nothing: if any row fails (e.g. the migration hasn't been applied),
    nothing is saved and the SQLAlchemyError propagates."""
    with Session(engine) as db:
        with db.begin():
            image = Image(
                frame_id=frame_id,
                session_id=session_id,
                condition=condition,
                width=result.image_width,
                height=result.image_height,
            )
            db.add(image)
            db.flush()

            job = Job(
                image_id=image.id,
                status="completed",
                model_identifier=result.model_identifier,
                confidence_threshold=result.threshold,
                inference_ms=inference_ms,
                completed_at=datetime.now(timezone.utc),
            )
            db.add(job)
            db.flush()

            if result.box is not None:
                x1, y1, x2, y2 = result.box
                db.add(Detection(job_id=job.id, box_index=0, confidence=result.confidence,
                                 x1=x1, y1=y1, x2=x2, y2=y2))

            db.add_all(
                RegionResult(
                    job_id=job.id,
                    region=r.region,
                    confidence_when_covered=r.confidence_when_covered,
                    confidence_drop=r.drop,
                )
                for r in result.regions
            )
            db.add_all(
                PatternResult(
                    job_id=job.id,
                    pattern=p.pattern,
                    confidence_after=p.confidence_after,
                    confidence_drop=p.drop,
                    still_detected=p.still_detected,
                )
                for p in result.patterns
            )


def get_analysis_saver():
    """FastAPI dependency. Tests override this so they never touch the shared database."""
    return save_analysis
