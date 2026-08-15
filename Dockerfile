FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/artifacts /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser

COPY pyproject.toml README.md LICENSE ./
COPY app ./app
COPY training ./training

RUN pip install --upgrade pip \
    && pip install ".[ml]"

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
