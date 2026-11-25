FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

# Required Linux system libraries for OpenCV, ONNX Runtime, PostgreSQL client, and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch and Torchvision first to avoid pulling multi-GB CUDA wheels
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.13.0 \
    torchvision==0.28.0

# Install remaining Python application dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY . .

# Create non-root user and persistent mount directories
RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/voices /app/local_models /app/.cache/huggingface \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8001

# Single Uvicorn worker without reload to keep ML models loaded once in RAM
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
