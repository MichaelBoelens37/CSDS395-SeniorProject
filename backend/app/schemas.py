"""Request/response models. Keep these in sync with frontend/src/api/types.ts."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app: str


class EchoRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)


class EchoResponse(BaseModel):
    message: str
    length: int


class DetectRequest(BaseModel):
    # JPEG or PNG bytes, base64-encoded. A "data:image/...;base64," prefix is allowed.
    # ~14M characters is ~10 MB of image, the same cap as settings.max_image_bytes.
    image_base64: str = Field(min_length=1, max_length=14_000_000)
    # Groups photos from one app launch or test run. Letters, digits, - and _ only.
    session_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    # Free-text label for the test condition, e.g. "black hoodie, indoor".
    condition: str | None = Field(default=None, max_length=100)


class PersonDetection(BaseModel):
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


class DetectResponse(BaseModel):
    frame_id: str
    person_detected: bool
    person_count: int
    # Server-side model time only; network time is not included.
    inference_ms: int
    # Size of the image the coordinates refer to (after EXIF rotation).
    image_width: int
    image_height: int
    # Sorted by confidence, highest first.
    detections: list[PersonDetection]
    # False if the result could not be written to the CSV (e.g. file open in Excel).
    logged: bool
    # False if the result could not be saved to the database
    saved_to_database: bool


class AnalyzeRequest(DetectRequest):
    """Same fields as DetectRequest: one photo, plus optional session and condition."""


class RegionResult(BaseModel):
    region: str
    confidence_when_covered: float
    # Positive = covering this region lowered YOLO's confidence (YOLO relies on it).
    drop: float


class PatternResult(BaseModel):
    pattern: str
    confidence_after: float
    # Original confidence minus confidence_after; positive = the pattern helped hide the person.
    drop: float
    still_detected: bool
    # The photo with this pattern on the clothing, as a base64 JPEG.
    image_base64: str


class AnalyzeResponse(BaseModel):
    frame_id: str
    person_detected: bool
    # YOLO's confidence for the most confident person, 0 if there is none.
    confidence: float
    # Confidence needed to count as "detected".
    threshold: float
    # The most confident person's box, in image_width x image_height pixels.
    person: PersonDetection | None
    image_width: int
    image_height: int
    # The region whose covering lowered the confidence most.
    most_important_region: str | None
    # Biggest drop first. Empty if no person was found.
    regions: list[RegionResult]
    # Most effective pattern (lowest confidence) first. Empty if no person was found.
    patterns: list[PatternResult]
    best_pattern: str | None
    # The photo with the areas YOLO relies on tinted red, as a base64 JPEG.
    heatmap_base64: str | None
    model: str
    inference_ms: int
    # False if the result could not be saved to the database.
    saved_to_database: bool
