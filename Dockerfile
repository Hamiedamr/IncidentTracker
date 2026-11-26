FROM python:3.12.13-slim AS builder

# Must match EMBEDDING_MODEL_NAME at runtime; the container loads models from the local cache only.
ARG EMBEDDING_MODEL_NAME

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_DIR=/opt/fastembed_cache

WORKDIR /build

COPY requirements.txt .

RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt \
    && python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

# Dense model from the build arg, sparse BM25 model fixed in knowledge_base.py.
RUN test -n "${EMBEDDING_MODEL_NAME}" || { echo "Build arg EMBEDDING_MODEL_NAME is required" >&2; exit 1; } \
    && /opt/venv/bin/python -c "import os; from fastembed import SparseTextEmbedding, TextEmbedding; c = os.environ['FASTEMBED_CACHE_DIR']; TextEmbedding(os.environ['EMBEDDING_MODEL_NAME'], cache_dir=c); SparseTextEmbedding('Qdrant/bm25', cache_dir=c)"

FROM python:3.12.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    FASTEMBED_CACHE_DIR=/opt/fastembed_cache \
    FASTEMBED_LOCAL_FILES_ONLY=true \
    LANGGRAPH_STRICT_MSGPACK=true

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder --chown=10001:10001 /opt/venv /opt/venv
COPY --from=builder --chown=10001:10001 /opt/fastembed_cache /opt/fastembed_cache

COPY --chown=10001:10001 schema.sql config.py state_store.py knowledge_base.py middleware.py tools.py agent.py main.py index.html ./

USER 10001:10001

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
