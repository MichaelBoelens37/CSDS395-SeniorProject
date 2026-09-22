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
