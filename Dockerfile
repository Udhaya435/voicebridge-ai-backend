FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install system dependencies for Piper TTS & audio
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    tar \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python backend dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Download standalone Piper Linux x64 binary + English ONNX voice model
RUN mkdir -p /app/piper /app/voices \
    && curl -sSL "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz" \
       | tar -xz -C /app/piper \
    && curl -sSL "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx" \
       -o /app/voices/en_US-lessac-medium.onnx \
    && curl -sSL "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" \
       -o /app/voices/en_US-lessac-medium.onnx.json

ENV PIPER_EXECUTABLE=/app/piper/piper/piper \
    PIPER_ENGLISH_MODEL_PATH=/app/voices/en_US-lessac-medium.onnx

# Copy application code & migrations
COPY . .

EXPOSE 8000

# Run Alembic migrations against PostgreSQL (Neon), then start FastAPI
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
