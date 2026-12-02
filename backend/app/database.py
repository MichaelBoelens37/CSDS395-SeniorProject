from sqlalchemy import *
from sqlalchemy.orm import *
from uuid import UUID, uuid4
from datetime import datetime

from app.config import get_settings

settings = get_settings()

url = URL.create(
    drivername="postgresql+psycopg2",
    username=settings.db_user,
    password=settings.db_password,
    host=settings.db_host,
    port=settings.db_port,
    database=settings.db_name
)

engine = create_engine(
    url,
    pool_pre_ping=True,
    pool_size=2,
    max_overflow=0,
    connect_args={
        "sslmode": "require",
        "connect_timeout": 15
    }
)

class Base(DeclarativeBase):
    pass

def get_db():
    with Session(engine) as session:
        yield session


# Database Tables --------------------------------------------------------------

class Image(Base):
    __tablename__ = "images"

    __table_args__ = (
        CheckConstraint(
            "width > 0 AND height > 0",
            name="ck_image_dimensions"
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    frame_id: Mapped[str] = mapped_column(String(12), unique=True)

    session_id: Mapped[str | None] = mapped_column(String(64), index=True)
    condition: Mapped[str | None] = mapped_column(String(100))

    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)

    # for S3 storage
    storage_bucket: Mapped[str | None] = mapped_column(String(255))
    storage_key: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )

class Job(Base):
    __tablename__ = "jobs"

    __table_args__ = (
        CheckConstraint(
            "status IN "
            "('awaiting_upload', 'queued', 'processing', 'completed', 'failed')",
            name="ck_jobs_status",
        ),
        CheckConstraint(
            "confidence_threshold >= 0 AND confidence_threshold <= 1",
            name="ck_jobs_threshold",
        ),
        CheckConstraint(
            "inference_ms >= 0",
            name="ck_jobs_inference_ms",
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)

    image_id: Mapped[UUID] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"),
        index=True,
    )

    status: Mapped[str] = mapped_column(String(30))
    model_identifier: Mapped[str] = mapped_column(Text)
    confidence_threshold: Mapped[float] = mapped_column(Float)

    inference_ms: Mapped[int | None] = mapped_column(Integer)
    error_message: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
    )

class Detection(Base):
    """ Detection table to store metadata for person detections from images. Currently """
    __tablename__ = "detections"

    __table_args__ = (
        UniqueConstraint(
            "job_id", "box_index",
            name="uq_detections_job_box",
        ),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_detections_confidence",
        ),
        CheckConstraint(
            "box_index >= 0",
            name="ck_detections_box_index",
        ),
        CheckConstraint(
            "x1 >= 0 AND y1 >= 0 AND x2 >= x1 AND y2 >= y1",
            name="ck_detections_coordinates",
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)

    job_id: Mapped[UUID] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"),
        index=True,
    )

    box_index: Mapped[int] = mapped_column(Integer)
    confidence: Mapped[float] = mapped_column(Float)

    x1: Mapped[int] = mapped_column(Integer)
    y1: Mapped[int] = mapped_column(Integer)
    x2: Mapped[int] = mapped_column(Integer)
    y2: Mapped[int] = mapped_column(Integer)


class RegionResult(Base):
    """Pattern analysis: how much YOLO's confidence dropped when one body region was covered."""
    __tablename__ = "region_results"

    __table_args__ = (
        UniqueConstraint("job_id", "region", name="uq_region_results_job_region"),
        CheckConstraint(
            "confidence_when_covered >= 0 AND confidence_when_covered <= 1",
            name="ck_region_results_confidence",
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)

    job_id: Mapped[UUID] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"),
        index=True,
    )

    # head, torso / clothing, arms, legs or background
    region: Mapped[str] = mapped_column(String(50))
    confidence_when_covered: Mapped[float] = mapped_column(Float)
    # Original confidence minus confidence_when_covered; positive = YOLO relies on this region.
    confidence_drop: Mapped[float] = mapped_column(Float)


class PatternResult(Base):
    """Pattern analysis: YOLO's confidence with one pattern printed on the clothing."""
    __tablename__ = "pattern_results"

    __table_args__ = (
        UniqueConstraint("job_id", "pattern", name="uq_pattern_results_job_pattern"),
        CheckConstraint(
            "confidence_after >= 0 AND confidence_after <= 1",
            name="ck_pattern_results_confidence",
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)

    job_id: Mapped[UUID] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"),
        index=True,
    )

    # File name (without extension) of the pattern in model/best_patterns/
    pattern: Mapped[str] = mapped_column(String(100))
    confidence_after: Mapped[float] = mapped_column(Float)
    # Original confidence minus confidence_after; positive = the pattern helped hide the person.
    confidence_drop: Mapped[float] = mapped_column(Float)
    still_detected: Mapped[bool] = mapped_column(Boolean)
