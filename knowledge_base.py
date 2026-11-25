from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any
from urllib.parse import urljoin

import httpx
from neo4j import AsyncDriver, AsyncGraphDatabase
from qdrant_client import AsyncQdrantClient, models

from config import Settings

logger = logging.getLogger(__name__)

_POSTMORTEM_NAMESPACE = uuid.UUID("7f3c8b20-5c11-4d8e-9a4a-8d2f4e1c09a1")
_BM25_MODEL_NAME = "qdrant/bm25"

POSTMORTEM_FIXTURES: tuple[dict[str, Any], ...] = (
    {
        "incident_id": "INC-2025-104",
        "title": "Payment gateway connection pool exhaustion after PgBouncer idle timeout change",
        "service_name": "payment-gateway",
        "severity": "SEV-1",
        "occurred_at": "2025-09-14T03:18:00Z",
        "symptoms": "HTTP 503 spikes, HikariPool/psycopg connection acquisition timeout after 30s, p99 latency > 12s on 10.24.8.15.",
        "root_cause": "PgBouncer server_idle_timeout was lowered to 15s while payment-gateway held prepared statements open on stale backend sockets, exhausting the pool.",
        "remediation": "Disable server-side prepared statements (prepare_threshold=0), align pool max_lifetime below PgBouncer idle timeout, and restore pool size to 30.",
        "tags": ["postgres", "connection-pool", "timeout", "503"],
    },
    {
        "incident_id": "INC-2025-119",
        "title": "Checkout API OOMKilled burst caused by unbounded retry buffer during upstream 429s",
        "service_name": "checkout-api",
        "severity": "SEV-1",
        "occurred_at": "2025-10-02T17:42:00Z",
        "symptoms": "Pod OOMKilled (exit 137), heap usage climbed to 2Gi limit, upstream payment-gateway returning HTTP 429.",
        "root_cause": "Retry middleware buffered full request bodies in memory without exponential backoff jitter or bounded queue size during rate-limiting.",
        "remediation": "Cap in-flight retry buffer to 64 items, enforce exponential backoff with jitter on 429/5xx only, and fail fast with circuit breaker.",
        "tags": ["oom", "429", "retry-storm", "memory"],
    },
    {
        "incident_id": "INC-2025-128",
        "title": "Auth service JWKS cache stampede on key rotation",
        "service_name": "auth-service",
        "severity": "SEV-2",
        "occurred_at": "2025-10-21T11:05:00Z",
        "symptoms": "JWT signature verification latency > 4s, elevated 401 errors across edge-ingress and checkout-api.",
        "root_cause": "Simultaneous JWKS cache expiration triggered thousands of concurrent upstream fetches without single-flight locking or stale-while-revalidate.",
        "remediation": "Add single-flight mutex around JWKS refresh, enable stale-while-revalidate for 5 minutes, and pre-warm new kid keys before rotation.",
        "tags": ["jwt", "jwks", "cache-stampede", "401"],
    },
    {
        "incident_id": "INC-2025-141",
        "title": "Order worker consumer lag and duplicate processing after Kafka rebalance storm",
        "service_name": "order-worker",
        "severity": "SEV-2",
        "occurred_at": "2025-11-08T21:30:00Z",
        "symptoms": "Consumer lag > 150k messages, max.poll.interval.ms exceeded, repeated partition revocations.",
        "root_cause": "Slow synchronous PDF invoice generation inside the consumer loop exceeded max.poll.interval.ms (300s), triggering continuous group rebalances.",
        "remediation": "Reduce max.poll.records from 500 to 50, offload invoice rendering to bounded async workers, and enforce idempotency keys on order writes.",
        "tags": ["kafka", "rebalance", "consumer-lag", "timeout"],
    },
    {
        "incident_id": "INC-2025-153",
        "title": "PostgreSQL primary WAL disk saturation from orphaned replication slot",
        "service_name": "postgres-primary",
        "severity": "SEV-1",
        "occurred_at": "2025-12-01T06:55:00Z",
        "symptoms": "Disk utilization > 95% on pg_wal volume, checkpoint sync errors, read-only fallback triggered.",
        "root_cause": "Decommissioned analytics replica left an inactive physical replication slot retaining 420GB of unrecycled WAL segments.",
        "remediation": "Drop the inactive replication slot, configure max_slot_wal_keep_size=20GB, and alert on inactive slots older than 15 minutes.",
        "tags": ["postgres", "wal", "disk-full", "replication"],
    },
    {
        "incident_id": "INC-2026-007",
        "title": "Edge ingress TLS handshake failures and 502s after CoreDNS ndots misconfiguration",
        "service_name": "edge-ingress",
        "severity": "SEV-2",
        "occurred_at": "2026-01-19T14:12:00Z",
        "symptoms": "DNS lookup timeouts > 5s, intermittent 502 Bad Gateway from edge-ingress to payment-gateway and auth-service.",
        "root_cause": "Default ndots:5 caused 4x DNS search path amplification per external upstream lookup, saturating CoreDNS UDP conntrack table.",
        "remediation": "Set ndots:2 in pod dnsConfig, use FQDN trailing dots for external endpoints, and enable NodeLocal DNSCache.",
        "tags": ["dns", "coredns", "502", "conntrack"],
    },
)

_STATIC_SERVICE_TOPOLOGY: dict[str, dict[str, list[str]]] = {
    "edge-ingress": {
        "upstream": [],
        "downstream": ["checkout-api", "auth-service", "payment-gateway"],
        "datastores": ["redis-edge-cache"],
    },
    "checkout-api": {
        "upstream": ["edge-ingress"],
        "downstream": ["payment-gateway", "auth-service", "order-worker"],
        "datastores": ["postgres-primary"],
    },
    "payment-gateway": {
        "upstream": ["edge-ingress", "checkout-api"],
        "downstream": ["auth-service"],
        "datastores": ["postgres-primary"],
    },
    "auth-service": {
        "upstream": ["edge-ingress", "checkout-api", "payment-gateway"],
        "downstream": [],
        "datastores": ["postgres-primary", "redis-session"],
    },
    "order-worker": {
        "upstream": ["checkout-api"],
        "downstream": ["payment-gateway"],
        "datastores": ["postgres-primary"],
    },
    "postgres-primary": {
        "upstream": ["checkout-api", "payment-gateway", "auth-service", "order-worker"],
        "downstream": [],
        "datastores": [],
    },
}


class EmbeddingDimensionError(ValueError):
    """Raised when an embedding vector length does not match EMBEDDING_DIMENSIONS."""


class CollectionSchemaError(RuntimeError):
    """Raised when an existing Qdrant collection does not match expected vector schema."""


class OpenAICompatibleEmbeddingClient:
    """Async OpenAI-compatible embeddings client with retry/backoff and dimension checks."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        model_name: str,
        expected_dimensions: int,
        max_retries: int = 3,
        timeout_seconds: float = 30.0,
    ) -> None:
        normalized_base = base_url.rstrip("/") + "/"
        self._endpoint = urljoin(normalized_base, "embeddings")
        self._api_key = api_key
        self._model_name = model_name
        self._expected_dimensions = expected_dimensions
        self._max_retries = max_retries
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=10.0)
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, sorting by returned index and validating dimensions."""
        if not texts:
            return []

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "model": self._model_name,
            "input": texts,
        }

        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.post(
                    self._endpoint,
                    headers=headers,
                    json=payload,
                )
            except httpx.TransportError as exc:
                last_error = exc
                if attempt >= self._max_retries:
                    raise
                await asyncio.sleep(0.5 * (2**attempt))
                continue

            if response.status_code == 429 or 500 <= response.status_code < 600:
                last_error = httpx.HTTPStatusError(
                    f"Embedding endpoint returned HTTP {response.status_code}",
                    request=response.request,
                    response=response,
                )
                if attempt >= self._max_retries:
                    raise last_error
                await asyncio.sleep(0.5 * (2**attempt))
                continue

            response.raise_for_status()
            body = response.json()
            data = body.get("data")
            if not isinstance(data, list) or len(data) != len(texts):
                raise RuntimeError(
                    "Embedding response data count did not match input batch length."
                )

            sorted_items = sorted(data, key=lambda item: int(item["index"]))
            vectors: list[list[float]] = []
            for item in sorted_items:
                raw_vec = item.get("embedding")
                if not isinstance(raw_vec, list):
                    raise RuntimeError("Embedding item missing vector list.")
                vec = [float(x) for x in raw_vec]
                if len(vec) != self._expected_dimensions:
                    raise EmbeddingDimensionError(
                        f"Embedding dimension mismatch: expected {self._expected_dimensions}, got {len(vec)}."
                    )
                vectors.append(vec)
            return vectors

        if last_error is not None:
            raise last_error
        raise RuntimeError("Embedding request failed without a response.")


def _postmortem_to_text(item: dict[str, Any]) -> str:
    tags = ", ".join(str(t) for t in item.get("tags", []))
    return (
        f"{item['incident_id']} | {item['service_name']} | {item['severity']} | "
        f"{item['title']}\nSymptoms: {item['symptoms']}\n"
        f"Root Cause: {item['root_cause']}\nRemediation: {item['remediation']}\n"
        f"Tags: {tags}"
    )


class KnowledgeBase:
    """Manages Qdrant hybrid RAG (dense + server-side BM25 RRF) and optional Neo4j graph RAG."""

    def __init__(self, app_settings: Settings) -> None:
        self._settings = app_settings
        self._collection_name = app_settings.QDRANT_COLLECTION_NAME
        qdrant_api_key = (
            app_settings.QDRANT_API_KEY.get_secret_value()
            if app_settings.QDRANT_API_KEY is not None
            else None
        )
        self._qdrant = AsyncQdrantClient(
            url=app_settings.QDRANT_URL,
            api_key=qdrant_api_key,
            timeout=30,
        )
        embedding_key = (
            app_settings.effective_embedding_api_key.get_secret_value()
            if app_settings.effective_embedding_api_key is not None
            else None
        )
        self._embeddings = OpenAICompatibleEmbeddingClient(
            base_url=app_settings.effective_embedding_base_url,
            api_key=embedding_key,
            model_name=app_settings.EMBEDDING_MODEL_NAME,
            expected_dimensions=app_settings.EMBEDDING_DIMENSIONS,
        )
        self._neo4j_driver: AsyncDriver | None = None
        if app_settings.GRAPH_RAG_ENABLED:
            assert app_settings.NEO4J_URI is not None
            assert app_settings.NEO4J_USER is not None
            assert app_settings.NEO4J_PASSWORD is not None
            self._neo4j_driver = AsyncGraphDatabase.driver(
                app_settings.NEO4J_URI,
                auth=(
                    app_settings.NEO4J_USER,
                    app_settings.NEO4J_PASSWORD.get_secret_value(),
                ),
            )

    @property
    def embedding_client(self) -> OpenAICompatibleEmbeddingClient:
        return self._embeddings

    async def initialize(self) -> None:
        """Validate or create Qdrant collection, seed post-mortems, and optionally seed Neo4j."""
        await self._ensure_collection()
        await self._seed_postmortems()
        if self._neo4j_driver is not None:
            await self._seed_neo4j_topology()

    async def close(self) -> None:
        await self._embeddings.close()
        await self._qdrant.close()
        if self._neo4j_driver is not None:
            await self._neo4j_driver.close()

    async def healthcheck(self) -> None:
        """Verify Qdrant collection exists and optional Neo4j responds."""
        exists = await self._qdrant.collection_exists(self._collection_name)
        if not exists:
            raise RuntimeError(
                f"Qdrant collection '{self._collection_name}' does not exist."
            )
        if self._neo4j_driver is not None:
            await self._neo4j_driver.verify_connectivity()

    async def get_point_count(self) -> int:
        info = await self._qdrant.get_collection(self._collection_name)
        return int(info.points_count or 0)

    async def _ensure_collection(self) -> None:
        exists = await self._qdrant.collection_exists(self._collection_name)
        if exists:
            info = await self._qdrant.get_collection(self._collection_name)
            vectors_cfg = info.config.params.vectors
            if not isinstance(vectors_cfg, dict) or "dense" not in vectors_cfg:
                raise CollectionSchemaError(
                    f"Existing Qdrant collection '{self._collection_name}' is missing named 'dense' vector."
                )
            dense_cfg = vectors_cfg["dense"]
            if dense_cfg.size != self._settings.EMBEDDING_DIMENSIONS:
                raise CollectionSchemaError(
                    f"Collection 'dense' size {dense_cfg.size} does not match EMBEDDING_DIMENSIONS={self._settings.EMBEDDING_DIMENSIONS}."
                )
            if dense_cfg.distance != models.Distance.COSINE:
                raise CollectionSchemaError(
                    f"Collection 'dense' distance {dense_cfg.distance} does not match COSINE."
                )
            sparse_cfg = info.config.params.sparse_vectors
            if not isinstance(sparse_cfg, dict) or "sparse" not in sparse_cfg:
                raise CollectionSchemaError(
                    f"Existing Qdrant collection '{self._collection_name}' is missing named 'sparse' vector."
                )
            if sparse_cfg["sparse"].modifier != models.Modifier.IDF:
                raise CollectionSchemaError(
                    "Collection 'sparse' vector must use Modifier.IDF."
                )
            logger.info(
                "qdrant_collection_validated event=collection_validated collection=%s",
                self._collection_name,
            )
            return

        await self._qdrant.create_collection(
            collection_name=self._collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self._settings.EMBEDDING_DIMENSIONS,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        await self._qdrant.create_payload_index(
            collection_name=self._collection_name,
            field_name="service_name",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        await self._qdrant.create_payload_index(
            collection_name=self._collection_name,
            field_name="severity",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        logger.info(
            "qdrant_collection_created event=collection_created collection=%s dimensions=%d",
            self._collection_name,
            self._settings.EMBEDDING_DIMENSIONS,
        )

    async def _seed_postmortems(self) -> None:
        docs_text = [_postmortem_to_text(item) for item in POSTMORTEM_FIXTURES]
        dense_vectors = await self._embeddings.embed_texts(docs_text)

        points: list[models.PointStruct] = []
        for item, doc_text, dense_vec in zip(
            POSTMORTEM_FIXTURES, docs_text, dense_vectors, strict=True
        ):
            point_id = str(uuid.uuid5(_POSTMORTEM_NAMESPACE, item["incident_id"]))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense_vec,
                        "sparse": models.Document(
                            text=doc_text,
                            model=_BM25_MODEL_NAME,
                        ),
                    },
                    payload=dict(item),
                )
            )

        await self._qdrant.upsert(
            collection_name=self._collection_name,
            points=points,
            wait=True,
        )
        logger.info(
            "qdrant_seed_complete event=postmortems_seeded collection=%s count=%d",
            self._collection_name,
            len(points),
        )

    async def search_postmortems(
        self,
        *,
        query: str,
        service_name: str | None = None,
        severity: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Run hybrid dense + server-side BM25 search fused with RRF."""
        dense_query = (await self._embeddings.embed_texts([query]))[0]

        conditions: list[models.Condition] = []
        if service_name:
            conditions.append(
                models.FieldCondition(
                    key="service_name",
                    match=models.MatchValue(value=service_name),
                )
            )
        if severity:
            conditions.append(
                models.FieldCondition(
                    key="severity",
                    match=models.MatchValue(value=severity),
                )
            )
        typed_filter = models.Filter(must=conditions) if conditions else None

        prefetch_limit = max(limit * 4, 15)
        response = await self._qdrant.query_points(
            collection_name=self._collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using="dense",
                    filter=typed_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=models.Document(
                        text=query,
                        model=_BM25_MODEL_NAME,
                    ),
                    using="sparse",
                    filter=typed_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

        matches: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            matches.append(
                {
                    "incident_id": str(payload.get("incident_id", "")),
                    "title": str(payload.get("title", "")),
                    "service_name": str(payload.get("service_name", "")),
                    "severity": str(payload.get("severity", "")),
                    "occurred_at": str(payload.get("occurred_at", "")),
                    "rrf_score": round(float(point.score), 6),
                    "root_cause": str(payload.get("root_cause", "")),
                    "remediation": str(payload.get("remediation", "")),
                }
            )
        return matches

    async def _seed_neo4j_topology(self) -> None:
        assert self._neo4j_driver is not None
        async with self._neo4j_driver.session() as session:
            for svc, relations in _STATIC_SERVICE_TOPOLOGY.items():
                await session.run(
                    "MERGE (s:Service {name: $name})",
                    name=svc,
                )
                for downstream in relations["downstream"]:
                    await session.run(
                        "MERGE (a:Service {name: $src}) "
                        "MERGE (b:Service {name: $dst}) "
                        "MERGE (a)-[:CALLS]->(b)",
                        src=svc,
                        dst=downstream,
                    )
                for datastore in relations["datastores"]:
                    await session.run(
                        "MERGE (a:Service {name: $src}) "
                        "MERGE (d:Datastore {name: $ds}) "
                        "MERGE (a)-[:USES_DATASTORE]->(d)",
                        src=svc,
                        ds=datastore,
                    )
        logger.info("neo4j_seed_complete event=service_topology_seeded")

    async def get_service_dependencies(self, service_name: str) -> dict[str, Any]:
        """Return upstream, downstream, and datastore dependencies for a service."""
        if self._neo4j_driver is not None:
            async with self._neo4j_driver.session() as session:
                up_res = await session.run(
                    "MATCH (u:Service)-[:CALLS]->(s:Service {name: $name}) RETURN u.name AS name",
                    name=service_name,
                )
                upstream = [record["name"] async for record in up_res]
                down_res = await session.run(
                    "MATCH (s:Service {name: $name})-[:CALLS]->(d:Service) RETURN d.name AS name",
                    name=service_name,
                )
                downstream = [record["name"] async for record in down_res]
                ds_res = await session.run(
                    "MATCH (s:Service {name: $name})-[:USES_DATASTORE]->(ds:Datastore) RETURN ds.name AS name",
                    name=service_name,
                )
                datastores = [record["name"] async for record in ds_res]
            return {
                "service_name": service_name,
                "source": "neo4j",
                "upstream": sorted(upstream),
                "downstream": sorted(downstream),
                "datastores": sorted(datastores),
            }

        entry = _STATIC_SERVICE_TOPOLOGY.get(
            service_name,
            {"upstream": [], "downstream": [], "datastores": []},
        )
        return {
            "service_name": service_name,
            "source": "static_topology",
            "upstream": list(entry["upstream"]),
            "downstream": list(entry["downstream"]),
            "datastores": list(entry["datastores"]),
        }
