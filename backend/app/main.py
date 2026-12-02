"""FastAPI entry point. Run from the backend/ folder with:

    uvicorn app.main:app --reload
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routers import analyze, detect, example

settings = get_settings()

app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Every router is mounted under /api so the frontend has one prefix to proxy.
app.include_router(example.router, prefix="/api", tags=["example"])
app.include_router(detect.router, prefix="/api", tags=["detection"])
app.include_router(analyze.router, prefix="/api", tags=["analysis"])
