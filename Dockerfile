# The backend (FastAPI + YOLO + Ishika's pattern pipeline) as one container, for
# hosting it online so the website and app work without a laptop. We host it on
# Azure Container Apps (.github/workflows/deploy-backend.yml builds and deploys it),
# but it runs the same on any container host. Needs about 1 GB of memory.
#
# Build from the repo root (it needs backend/ and model/):
#   docker build -t capstone-backend .
#   docker run -p 7860:7860 --env-file backend/.env capstone-backend
#
# Settings come from environment variables, the same names as backend/.env:
#   DB_HOST, DB_USER, DB_PASSWORD (required), CORS_ORIGINS (the website's origin,
#   e.g. https://michaelboelens37.github.io). The host provides PORT (default 7860).
FROM python:3.12-slim-bookworm

# OpenCV (pulled in by Ultralytics) needs these system libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    MALLOC_ARENA_MAX=2
# (MALLOC_ARENA_MAX: fewer malloc arenas, so PyTorch's threads hold on to less freed memory.)

WORKDIR /app

# CPU-only PyTorch first: about a quarter of the size of the default (CUDA) build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY backend/requirements.txt backend/requirements-vision.txt backend/
RUN pip install -r backend/requirements.txt -r backend/requirements-vision.txt

COPY backend/ backend/
# Only the parts of model/ the API uses (not Ishika's experiment outputs).
COPY model/CheckMyPhoto.py model/photo_pipeline.py model/patternMake.py model/
COPY model/best_patterns/ model/best_patterns/

# Download the YOLO weights now, so the first request doesn't have to:
# yolo11n for /api/detect (next to the app), yolov8n + pose for /api/analyze (in model/).
RUN cd backend && python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')" \
    && cd ../model && python -c "from ultralytics import YOLO; YOLO('yolov8n.pt'); YOLO('yolov8n-pose.pt')"

# Hugging Face Spaces runs containers as user 1000; other hosts don't mind.
RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

WORKDIR /app/backend
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
