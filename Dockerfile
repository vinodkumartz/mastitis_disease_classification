# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/app/.cache/torch \
    HF_HOME=/app/.cache/huggingface \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    PORT=8000

WORKDIR /app

# System dependencies for OpenCV, Ultralytics, and PyTorch on Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheels first to keep image size small for Render,
# then install the remaining backend dependencies.
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install -r backend/requirements.txt

# Copy backend code and trained model weights
COPY backend ./backend

# Pre-cache DINO ViT-S/16 backbone so startup on Render is fast (non-fatal if offline)
RUN mkdir -p /app/.cache/torch /app/.cache/huggingface && \
    python -c "import torch; torch.hub.load('facebookresearch/dino:main', 'dino_vits16')" || true

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-8000}"]
