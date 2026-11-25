from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from agent import build_triage_agent
from config import settings
from knowledge_base import KnowledgeBase
from middleware import (
    redact_and_budget,
    redact_structured,
    redact_text,
    verify_redaction_canaries,
)
from state_store import StateStore
from tools import parse_citations_from_tool_output

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_INDEX_PATH = Path(__file__).with_name("index.html")


class TriageStreamRequest(BaseModel):
    thread_id: str
    alert_text: str


def _validate_thread_id(thread_id: str) -> str:
    if not _THREAD_ID_RE.fullmatch(thread_id):
        raise HTTPException(
            status_code=422,
            detail="thread_id must match ^[A-Za-z0-9_-]{1,64}$.",
        )
    return thread_id


def _sse_payload(event_name: str, data: dict[str, Any]) -> dict[str, str]:
    return {
        "event": event_name,
        "data": json.dumps(data, ensure_ascii=True, separators=(",", ":")),
    }


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text_val = block.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return ""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    verify_redaction_canaries()
    state_store = StateStore(settings)
    knowledge_base = KnowledgeBase(settings)

    async with AsyncExitStack() as stack:
        await state_store.initialize()
        stack.push_async_callback(state_store.close)
        stack.push_async_callback(knowledge_base.close)
        await knowledge_base.initialize()

        compiled_agent = build_triage_agent(
            app_settings=settings,
            state_store=state_store,
            knowledge_base=knowledge_base,
        )

        app.state.state_store = state_store
        app.state.knowledge_base = knowledge_base
        app.state.agent = compiled_agent
        app.state.active_threads = set()
        app.state.active_threads_lock = asyncio.Lock()
        logger.info("application_started event=lifespan_ready")

        yield
        logger.info("application_stopped event=lifespan_shutdown")


app = FastAPI(
    title="Incident Triage and Log Forensics Agent",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_model=None)
async def serve_console() -> FileResponse:
    return FileResponse(_INDEX_PATH, media_type="text/html; charset=utf-8")


@app.get("/healthz")
async def healthz(request: Request) -> JSONResponse:
    state_store: StateStore = request.app.state.state_store
    knowledge_base: KnowledgeBase = request.app.state.knowledge_base
    try:
        await state_store.healthcheck()
        await knowledge_base.healthcheck()
    except Exception as exc:
        logger.warning(
            "healthcheck_failed event=healthz_unhealthy error_type=%s",
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "reason": f"Dependency check failed: {type(exc).__name__}",
            },
        )
    return JSONResponse(status_code=200, content={"status": "ok"})


@app.get("/api/v1/threads/{thread_id}/history")
async def get_thread_history(thread_id: str, request: Request) -> dict[str, Any]:
    _validate_thread_id(thread_id)
    state_store: StateStore = request.app.state.state_store
    turns = await state_store.get_thread_history(thread_id)
    if turns is None:
        raise HTTPException(status_code=404, detail="Thread not found.")
    return {"thread_id": thread_id, "turns": turns}


@app.post("/api/v1/triage/stream")
async def stream_triage(
    payload: TriageStreamRequest, request: Request
) -> EventSourceResponse:
    thread_id = _validate_thread_id(payload.thread_id)
    if not payload.alert_text.strip():
        raise HTTPException(status_code=422, detail="alert_text must not be empty.")
    if len(payload.alert_text) > settings.MAX_ALERT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"alert_text exceeds MAX_ALERT_CHARS ({settings.MAX_ALERT_CHARS}).",
        )

    active_threads: set[str] = request.app.state.active_threads
    active_lock: asyncio.Lock = request.app.state.active_threads_lock

    async with active_lock:
        if thread_id in active_threads:
            raise HTTPException(
                status_code=409,
                detail="A triage stream is already running for this thread_id.",
            )
        active_threads.add(thread_id)

    state_store: StateStore = request.app.state.state_store
    try:
        ingress_result = redact_and_budget(
            payload.alert_text, max_chars=settings.MAX_ALERT_CHARS
        )
        if ingress_result.changed:
            # Persist ingress audit BEFORE entering graph; fail closed on any error.
            await state_store.record_redaction_audit(
                thread_id=thread_id,
                stage="ingress",
                tool_name=None,
                redaction_counts=ingress_result.redaction_counts,
                truncated=ingress_result.truncated,
                original_length=ingress_result.original_length,
                final_length=ingress_result.final_length,
            )
            logger.info(
                "ingress_redacted thread_id=%s event=governance_redaction original_length=%d final_length=%d counts=%s",
                thread_id,
                ingress_result.original_length,
                ingress_result.final_length,
                json.dumps(ingress_result.redaction_counts, sort_keys=True),
            )
    except Exception:
        async with active_lock:
            active_threads.discard(thread_id)
        raise

    agent = request.app.state.agent
    recursion_limit = max(
        150,
        (settings.MODEL_CALL_RUN_LIMIT + settings.TOOL_CALL_RUN_LIMIT) * 6 + 30,
    )
    run_config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        started_tool_calls: set[str] = set()
        terminal_emitted = False
        try:
            if ingress_result.changed:
                yield _sse_payload(
                    "governance_redaction",
                    {
                        "type": "governance_redaction",
                        "stage": "ingress",
                        "tool_name": None,
                        "redaction_counts": ingress_result.redaction_counts,
                        "truncated": ingress_result.truncated,
                    },
                )

            async with aclosing(
                agent.astream(
                    {"messages": [{"role": "user", "content": ingress_result.text}]},
                    config=run_config,
                    stream_mode=["messages", "updates", "custom"],
                )
            ) as stream_iter:
                async for raw_chunk in stream_iter:
                    if await request.is_disconnected():
                        logger.info(
                            "client_disconnected thread_id=%s event=stream_cancelled",
                            thread_id,
                        )
                        return

                    if isinstance(raw_chunk, tuple) and len(raw_chunk) == 2:
                        mode, data = raw_chunk
                    elif isinstance(raw_chunk, dict) and "type" in raw_chunk:
                        mode = raw_chunk["type"]
                        data = raw_chunk.get("data")
                    else:
                        continue

                    if mode == "messages":
                        if not isinstance(data, tuple) or len(data) < 1:
                            continue
                        msg_chunk = data[0]
                        if isinstance(msg_chunk, (AIMessageChunk, AIMessage)):
                            raw_text = _extract_message_text(msg_chunk.content)
                            if raw_text:
                                clean_text, _ = redact_text(raw_text)
                                yield _sse_payload("token", {"text": clean_text})

                    elif mode == "updates" and isinstance(data, dict):
                        for node_payload in data.values():
                            if not isinstance(node_payload, dict):
                                continue
                            messages = node_payload.get("messages")
                            if not isinstance(messages, list):
                                continue
                            for msg in messages:
                                if isinstance(msg, AIMessage) and msg.tool_calls:
                                    for tc in msg.tool_calls:
                                        tc_id = str(tc.get("id") or "")
                                        tc_name = str(tc.get("name") or "unknown")
                                        tc_args = redact_structured(tc.get("args") or {})
                                        if tc_id not in started_tool_calls:
                                            started_tool_calls.add(tc_id)
                                            yield _sse_payload(
                                                "tool_start",
                                                {
                                                    "tool_call_id": tc_id,
                                                    "tool_name": tc_name,
                                                    "args": tc_args,
                                                },
                                            )
                                elif isinstance(msg, ToolMessage):
                                    tc_id = str(msg.tool_call_id or "")
                                    tc_name = str(msg.name or "unknown")
                                    if tc_id not in started_tool_calls:
                                        started_tool_calls.add(tc_id)
                                        yield _sse_payload(
                                            "tool_start",
                                            {
                                                "tool_call_id": tc_id,
                                                "tool_name": tc_name,
                                                "args": {},
                                            },
                                        )
                                    content_text = (
                                        msg.content
                                        if isinstance(msg.content, str)
                                        else json.dumps(msg.content, ensure_ascii=True, default=str)
                                    )
                                    preview_res = redact_and_budget(content_text, max_chars=500)
                                    yield _sse_payload(
                                        "tool_end",
                                        {
                                            "tool_call_id": tc_id,
                                            "tool_name": tc_name,
                                            "output_preview": preview_res.text,
                                        },
                                    )
                                    citations = parse_citations_from_tool_output(
                                        tc_name, content_text
                                    )
                                    if citations:
                                        yield _sse_payload(
                                            "citations", {"matches": citations}
                                        )

                    elif mode == "custom" and isinstance(data, dict):
                        if data.get("type") == "governance_redaction":
                            yield _sse_payload(
                                "governance_redaction",
                                {
                                    "type": "governance_redaction",
                                    "stage": str(data.get("stage", "tool_output")),
                                    "tool_name": data.get("tool_name"),
                                    "redaction_counts": data.get("redaction_counts", {}),
                                    "truncated": bool(data.get("truncated", False)),
                                },
                            )

            yield _sse_payload("done", {"thread_id": thread_id})
            terminal_emitted = True
            logger.info("triage_stream_complete thread_id=%s event=done", thread_id)

        except asyncio.CancelledError:
            logger.info("triage_stream_cancelled thread_id=%s event=cancelled", thread_id)
            raise
        except Exception as exc:
            logger.error(
                "triage_stream_error thread_id=%s event=error error_type=%s",
                thread_id,
                type(exc).__name__,
            )
            if not terminal_emitted:
                safe_msg, _ = redact_text(
                    f"Triage execution failed ({type(exc).__name__})."
                )
                yield _sse_payload("error", {"message": safe_msg})
        finally:
            async with active_lock:
                active_threads.discard(thread_id)

    return EventSourceResponse(event_generator())
