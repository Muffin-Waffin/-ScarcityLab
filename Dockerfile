# Stage 1: Build React + TypeScript production bundle
FROM node:22-slim AS frontend-builder
WORKDIR /app/web
COPY web/package.json web/package-lock.json* ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Stage 2: Python 3.12 runtime serving Starlette + Uvicorn + ML pipeline
FROM python:3.12-slim
WORKDIR /app

# libgomp1 is required by XGBoost; curl for container healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY backend/ ./backend/
COPY experiments/ ./experiments/
COPY --from=frontend-builder /app/web/dist ./web/dist

RUN mkdir -p /app/data/raw /app/data/processed /app/results && \
    useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app

USER appuser
ENV MPLCONFIGDIR=/tmp/matplotlib \
    SCARCITYLAB_HOST=0.0.0.0 \
    SCARCITYLAB_PORT=8000 \
    SCARCITYLAB_REQUIRE_AUTH=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

# Keep --workers 1 so in-process ThreadPoolExecutor and SQLite WAL stay consistent
CMD ["uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
