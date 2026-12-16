# Multi-arch Dockerfile (works on x86_64 laptops and ARM64 Raspberry Pi 4B)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install FFmpeg and minimal runtime libs for OpenCV + ONNX Runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY backend/app /app/app
COPY backend/scripts /app/scripts
COPY frontend /app/frontend
COPY config/cameras.example.yaml /app/config/cameras.example.yaml

RUN mkdir -p /app/data/recordings /app/data/clips /app/data/snapshots /app/data/faces /app/data/hls /app/models

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/api/system/health || exit 1

CMD ["sh", "-c", "python /app/scripts/download_models.py --non-fatal && uvicorn app.main:app --host 0.0.0.0 --port 8080"]
