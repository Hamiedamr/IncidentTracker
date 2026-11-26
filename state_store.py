import logging
from pathlib import Path
from typing import Any, Literal

import orjson
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from config import Settings

logger = logging.getLogger(__name__)

type AuditStage = Literal["ingress", "tool_output"]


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
        # Intentionally initialized without an index configuration (no pgvector dependency).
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

    async def get_thread_history(self, thread_id: str) -> list[dict[str, Any]] | None:
        """Return oldest-to-newest checkpoint summaries for thread_id, or None if unknown."""
        config = {"configurable": {"thread_id": thread_id}}
        checkpoints = [
            cp_tuple async for cp_tuple in self.checkpointer.alist(config)
        ]
        if not checkpoints:
            return None

        # Checkpointer alist returns newest-first; reverse for chronological order.
        checkpoints.reverse()
        turns: list[dict[str, Any]] = []
        for cp_tuple in checkpoints:
            checkpoint = cp_tuple.checkpoint
            metadata = cp_tuple.metadata or {}
            raw_messages = checkpoint.get("channel_values", {}).get("messages", [])
            turns.append(
                {
                    "checkpoint_id": str(checkpoint.get("id", "")),
                    "timestamp": str(checkpoint.get("ts", "")),
                    "source": str(metadata.get("source", "")),
                    "step": metadata.get("step"),
                    "messages": [_summarize_message(msg) for msg in raw_messages],
                }
            )
        return turns
