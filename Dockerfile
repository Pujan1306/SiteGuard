# Stage 1: build the frontend (Vite + Rolldown)
FROM node:24-alpine AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python backend + FastAPI, serving the built frontend
FROM python:3.12-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

# Runtime libraries needed by OpenCV and PyTorch
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch works on any machine (no GPU required in Docker)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install "ultralytics>=8.4.236" "fastapi>=0.168.3" "uvicorn>=0.58.0" "python-multipart>=0.0.37"

COPY src ./src
COPY models/siteguard_yolo26n_best.pt ./models/siteguard_yolo26n_best.pt
COPY --from=frontend /app/frontend/dist ./frontend/dist

EXPOSE 8000

CMD ["uvicorn", "computer_vision.app:app", "--host", "0.0.0.0", "--port", "8000"]
