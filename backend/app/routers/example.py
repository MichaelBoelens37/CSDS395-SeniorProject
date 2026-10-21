"""Example routes. Copy this file to start a new group of endpoints,
then register the new router in app/main.py."""

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.schemas import EchoRequest, EchoResponse, HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Lets the frontend (and CI) check that the backend is up."""
    return HealthResponse(status="ok", app=settings.app_name)


@router.post("/echo", response_model=EchoResponse)
def echo(body: EchoRequest) -> EchoResponse:
    """Round-trip example: frontend sends JSON, backend validates and replies."""
    return EchoResponse(message=body.message, length=len(body.message))
