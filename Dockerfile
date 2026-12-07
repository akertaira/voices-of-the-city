# Routing API image: CPU-only PyTorch, pinned encoder baked in, runs as a non-root user.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    PYTHONPATH=/app/src \
    VOICES_MODELS_DIR=/app/models

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && pip install -r requirements-api.txt

# Download the encoder at build time (pinned revision) so the container starts offline.
RUN python -c "from sentence_transformers import SentenceTransformer as S; \
S('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42')"

COPY src/ src/
COPY models/ models/

RUN useradd --create-home --uid 1000 app && chown -R app /app /opt/hf
USER app
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "voices.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
