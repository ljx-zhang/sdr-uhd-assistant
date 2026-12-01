FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SDR_CHUNKS_PATH=/app/artifacts/chunks.jsonl

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
COPY data ./data

RUN python -m pip install --no-cache-dir ".[api]" \
    && mkdir -p /app/artifacts \
    && sdr-assistant verify \
    && sdr-assistant build --output /app/artifacts/chunks.jsonl \
    && useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3)"

CMD ["sdr-assistant", "serve", "--host", "0.0.0.0", "--port", "8001"]
