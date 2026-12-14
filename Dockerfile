FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EMBEDDING_PROVIDER=openai \
    USE_RERANKER=false \
    OPENAI_REASONING_EFFORT=none \
    QDRANT_URL=/tmp/qdrant-data \
    PORT=7860

WORKDIR /app

COPY requirements.prod.txt .
RUN pip install --no-cache-dir -r requirements.prod.txt

COPY app ./app
COPY data ./data

RUN mkdir -p /tmp/qdrant-data && chmod -R 777 /tmp/qdrant-data

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
