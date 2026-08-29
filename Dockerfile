# CPU-only image — no GPU/CUDA dependencies anywhere.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# FFmpeg is required by opencv-headless RTSP capture; curl for weight fetch.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir . \
    && chmod +x scripts/fetch_weights.sh

# Weights are fetched at deploy time (never baked into git or the image
# build context): docker run ... -v weights:/app/weights, or run
# scripts/fetch_weights.sh /app/weights inside the container first.
RUN useradd --create-home --uid 10001 cvservice
USER cvservice

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD curl -fsS http://localhost:8080/healthz || exit 1

ENTRYPOINT ["python", "-m", "cvservice.main"]
