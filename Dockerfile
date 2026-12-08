ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ARG SKIP_DEPENDENCY_INSTALL=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/huggingface \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements-api.txt .
RUN if [ "$SKIP_DEPENDENCY_INSTALL" = "1" ]; then \
        echo "Skipping dependency installation because the base image already contains the runtime"; \
    else \
        pip install --no-cache-dir -r requirements-api.txt; \
    fi

RUN id -u appuser >/dev/null 2>&1 || useradd --create-home --uid 10001 appuser

COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser models ./models
COPY --chown=appuser:appuser README.md .

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready')"

CMD ["uvicorn", "eg_bert_sentiment.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

