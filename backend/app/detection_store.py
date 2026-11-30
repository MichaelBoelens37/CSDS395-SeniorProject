from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.database import engine, Detection, Image, Job
from app.detection import DetectionResult

def save_detection(
    *,
    frame_id: str,
    session_id: str | None,
    condition: str | None,
    result: DetectionResult,
    inference_ms: int,
    model_identifier: str,
    confidence_threshold: float,
) -> None:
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
                model_identifier=model_identifier,
                confidence_threshold=confidence_threshold,
                inference_ms=inference_ms,
                completed_at=datetime.now(timezone.utc),
            )
            db.add(job)
            db.flush()

            db.add_all([
                Detection(
                    job_id=job.id,
                    box_index=index,
                    confidence=box.confidence,
                    x1=box.x1,
                    y1=box.y1,
                    x2=box.x2,
                    y2=box.y2,
                )
                for index, box in enumerate(result.boxes)
            ])