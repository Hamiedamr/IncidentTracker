import logging
from pathlib import Path
from typing import Any, Literal
import uuid

import orjson
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.base import BaseStore
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from config import Settings

logger = logging.getLogger(__name__)

type AuditStage = Literal["ingress", "tool_output", "summary", "memory_write"]

# Long-term memory layout in AsyncPostgresStore: ("incident_findings", <service_name>).
# Store namespace labels must not contain '.', so service names are validated upstream.
SERVICE_NAME_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"
_FINDINGS_NAMESPACE_ROOT = "incident_findings"
_FINDING_KEY_NAMESPACE = uuid.UUID("3b6f0f5e-2a3c-4e0b-9a51-6c1f2d8e7a40")


def findings_namespace(service_name: str) -> tuple[str, str]:
    return (_FINDINGS_NAMESPACE_ROOT, service_name)


def finding_key(thread_id: str, service_name: str) -> str:
    """One finding per (thread, service): re-recording overwrites, so writes are idempotent."""
    return str(uuid.uuid5(_FINDING_KEY_NAMESPACE, f"{thread_id}:{service_name}"))


async def put_service_finding(
    store: BaseStore, *, thread_id: str, service_name: str, value: dict[str, Any]
) -> str:
    key = finding_key(thread_id, service_name)
    await store.aput(findings_namespace(service_name), key, value)
    return key


async def search_service_findings(
    store: BaseStore, service_name: str, *, limit: int
) -> list[dict[str, Any]]:
    """Return recorded findings for a service, most recently updated first."""
    items = await store.asearch(findings_namespace(service_name), limit=limit)
    return [
        {
            **item.value,
            "key": item.key,
            "created_at": item.created_at.isoformat(),
            "updated_at": item.updated_at.isoformat(),
        }
        for item in items
    ]


def _message_identity(msg: BaseMessage | dict[str, Any]) -> str:
    """Stable identity for diffing checkpoints: the message id, else type + content."""
    if isinstance(msg, dict):
        msg_id = msg.get("id")
        role = msg.get("type") or msg.get("role")
        content = msg.get("content", "")
    else:
        msg_id = getattr(msg, "id", None)
        role = getattr(msg, "type", None)
        content = getattr(msg, "content", "")
    if msg_id:
        return f"id:{msg_id}"
    return f"content:{role}:{orjson.dumps(content, default=str).decode()}"


def _summarize_message(msg: BaseMessage | dict[str, Any]) -> dict[str, Any]:
    match msg:
        case dict():
            role = str(msg.get("type") or msg.get("role") or "unknown")
            content = msg.get("content", "")
            tool_calls = msg.get("tool_calls") or []
            name = msg.get("name")
        case _:
            role = str(getattr(msg, "type", "unknown"))
            content = getattr(msg, "content", "")
            tool_calls = getattr(msg, "tool_calls", None) or []
            name = getattr(msg, "name", None)

    content_text = (
        content
        if isinstance(content, str)
        else orjson.dumps(content, default=str).decode()
    )
    preview = content_text[:400] + ("..." if len(content_text) > 400 else "")
    summary: dict[str, Any] = {
        "role": role,
        "content_preview": preview,
        "content_length": len(content_text),
    }
    if name:
        summary["name"] = str(name)
    if tool_calls:
        summary["tool_call_names"] = [
            str(tc.get("name", "")) for tc in tool_calls if isinstance(tc, dict)
        ]
    return summary


class StateStore:
    """Manages PostgreSQL connection pooling, LangGraph persistence, and audit logging."""

    def __init__(self, app_settings: Settings) -> None:
        self._settings = app_settings
        self._pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            conninfo=app_settings.POSTGRES_DSN.get_secret_value(),
            min_size=2,
            max_size=10,
            open=False,
            kwargs={
                "autocommit": True,
                "row_factory": dict_row,
                "prepare_threshold": 0,
            },
        )
        # Default JsonPlusSerializer honors LANGGRAPH_STRICT_MSGPACK=true.
        self.checkpointer: AsyncPostgresSaver = AsyncPostgresSaver(self._pool)
        # Long-term memory (cross-thread findings). Initialized without an index
        # configuration: recall is by namespace, so no pgvector dependency.
        self.store: AsyncPostgresStore = AsyncPostgresStore(self._pool)

    async def initialize(self) -> None:
        """Open the connection pool, provision LangGraph tables, and apply schema.sql."""
        await self._pool.open(wait=True)
        await self.checkpointer.setup()
        await self.store.setup()
        schema_sql = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        statements = [stmt.strip() for stmt in schema_sql.split(";") if stmt.strip()]
        async with self._pool.connection() as conn:
            for stmt in statements:
                await conn.execute(stmt)
        logger.info("state_store_initialized event=postgres_setup_complete")

    async def close(self) -> None:
        """Close the PostgreSQL connection pool gracefully."""
        await self._pool.close()
        logger.info("state_store_closed event=postgres_pool_closed")

    async def healthcheck(self) -> None:
        """Verify PostgreSQL pool responsiveness."""
        async with self._pool.connection() as conn:
            await conn.execute("SELECT 1")

    async def record_redaction_audit(
        self,
        *,
        thread_id: str,
        stage: AuditStage,
        tool_name: str | None,
        redaction_counts: dict[str, int],
        truncated: bool,
        original_length: int,
        final_length: int,
    ) -> None:
        """Persist a secret-free redaction/truncation audit record; raises on failure."""
        query = (
            "INSERT INTO redaction_audit_log "
            "(thread_id, stage, tool_name, redaction_counts, truncated, original_length, final_length) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)"
        )
        async with self._pool.connection() as conn:
            await conn.execute(
                query,
                (
                    thread_id,
                    stage,
                    tool_name,
                    Jsonb(redaction_counts),
                    truncated,
                    original_length,
                    final_length,
                ),
            )

    async def get_thread_history(
        self, thread_id: str, *, scope: Literal["latest", "all"] = "latest"
    ) -> dict[str, Any] | None:
        """Return oldest-to-newest checkpoint deltas for thread_id, or None if unknown.

        Each checkpoint stores the full cumulative message list, so only messages
        not present in the previous checkpoint are returned, and checkpoints that
        add nothing are skipped. A new run starts at every "input" checkpoint;
        scope="latest" keeps only the most recent run.
        """
        # checkpoint_ns="" pins the query to the root graph, excluding subgraph checkpoints.
        config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
        checkpoints = [
            cp_tuple async for cp_tuple in self.checkpointer.alist(config)
        ]
        if not checkpoints:
            return None

        # Checkpointer alist returns newest-first; reverse for chronological order.
        checkpoints.reverse()
        turns: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        run_index = -1
        for cp_tuple in checkpoints:
            checkpoint = cp_tuple.checkpoint
            metadata = cp_tuple.metadata or {}
            source = str(metadata.get("source", ""))
            if source == "input" or run_index < 0:
                run_index += 1

            raw_messages = checkpoint.get("channel_values", {}).get("messages", [])
            current_ids = [_message_identity(msg) for msg in raw_messages]
            new_messages = [
                _summarize_message(msg)
                for msg, msg_id in zip(raw_messages, current_ids)
                if msg_id not in seen_ids
            ]
            # Track the current list only, so summarization (which removes messages) is respected.
            seen_ids = set(current_ids)
            if not new_messages:
                continue
            turns.append(
                {
                    "checkpoint_id": str(checkpoint.get("id", "")),
                    "timestamp": str(checkpoint.get("ts", "")),
                    "source": source,
                    "step": metadata.get("step"),
                    "run": run_index,
                    "messages": new_messages,
                }
            )

        run_count = run_index + 1
        if scope == "latest":
            turns = [turn for turn in turns if turn["run"] == run_index]
        return {"run_count": run_count, "scope": scope, "turns": turns}
