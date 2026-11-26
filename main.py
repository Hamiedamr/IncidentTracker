import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
import logging
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import orjson
from fastapi import FastAPI, HTTPException, Path as FastAPIPath, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse, ServerSentEvent

from agent import build_triage_agent
from config import settings
from knowledge_base import KnowledgeBase
from middleware import (
    redact_and_budget,
    redact_structured,
    redact_text,
    verify_redaction_canaries,
)
from state_store import SERVICE_NAME_PATTERN, StateStore, search_service_findings
from tools import parse_citations_from_tool_output

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

_THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
_INDEX_PATH = Path(__file__).with_name("index.html")

type ThreadId = Annotated[str, Field(pattern=_THREAD_ID_PATTERN)]


class AppState(TypedDict):
    state_store: StateStore
    knowledge_base: KnowledgeBase
    agent: CompiledStateGraph[Any, Any, Any, Any]
    active_threads: set[str]


class TriageStreamRequest(BaseModel):
    thread_id: ThreadId
    alert_text: str


def _sse_event(event_name: str, data: dict[str, Any]) -> ServerSentEvent:
    return ServerSentEvent(
        event=event_name,
        data=orjson.dumps(data).decode(),
    )


def _extract_message_text(content: Any) -> str:
    match content:
        case str():
            return content
        case list():
            parts: list[str] = []
            for block in content:
                match block:
                    case str():
                        parts.append(block)
                    case {"type": "text", "text": str() as text_val}:
                        parts.append(text_val)
            return "".join(parts)
        case _:
            return ""


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[AppState]:
    verify_redaction_canaries()
    state_store = StateStore(settings)
    knowledge_base = KnowledgeBase(settings)

    async with AsyncExitStack() as stack:
        stack.callback(logger.info, "application_stopped event=lifespan_shutdown")
        await state_store.initialize()
        stack.push_async_callback(state_store.close)
        stack.push_async_callback(knowledge_base.close)
        await knowledge_base.initialize()

        compiled_agent = build_triage_agent(
            app_settings=settings,
            state_store=state_store,
            knowledge_base=knowledge_base,
        )
        logger.info("application_started event=lifespan_ready")

        yield {
            "state_store": state_store,
            "knowledge_base": knowledge_base,
            "agent": compiled_agent,
            "active_threads": set(),
        }


app = FastAPI(
    title="Incident Triage and Log Forensics Agent",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_model=None)
async def serve_console() -> FileResponse:
    # no-cache makes the browser revalidate (ETag) on every load, so UI changes show up after a deploy.
    return FileResponse(
        _INDEX_PATH,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/healthz")
async def healthz(request: Request) -> JSONResponse:
    state_store: StateStore = request.state.state_store
    knowledge_base: KnowledgeBase = request.state.knowledge_base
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
async def get_thread_history(
    thread_id: Annotated[str, FastAPIPath(pattern=_THREAD_ID_PATTERN)],
    request: Request,
    scope: Literal["latest", "all"] = "latest",
) -> dict[str, Any]:
    state_store: StateStore = request.state.state_store
    history = await state_store.get_thread_history(thread_id, scope=scope)
    if history is None:
        raise HTTPException(status_code=404, detail="Thread not found.")
    return {"thread_id": thread_id, **history}


@app.get("/api/v1/services/{service_name}/findings")
async def get_service_findings(
    service_name: Annotated[str, FastAPIPath(pattern=SERVICE_NAME_PATTERN)],
    request: Request,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> dict[str, Any]:
    state_store: StateStore = request.state.state_store
    findings = await search_service_findings(state_store.store, service_name, limit=limit)
    return {"service_name": service_name, "findings": findings}


@app.post("/api/v1/triage/stream")
async def stream_triage(
    payload: TriageStreamRequest, request: Request
) -> EventSourceResponse:
    thread_id = payload.thread_id
    if not payload.alert_text.strip():
        raise HTTPException(status_code=422, detail="alert_text must not be empty.")
    if len(payload.alert_text) > settings.MAX_ALERT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"alert_text exceeds MAX_ALERT_CHARS ({settings.MAX_ALERT_CHARS}).",
        )

    active_threads: set[str] = request.state.active_threads
    if thread_id in active_threads:
        raise HTTPException(
            status_code=409,
            detail="A triage stream is already running for this thread_id.",
        )
    active_threads.add(thread_id)

    state_store: StateStore = request.state.state_store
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
                orjson.dumps(
                    ingress_result.redaction_counts, option=orjson.OPT_SORT_KEYS
                ).decode(),
            )
    except Exception:
        active_threads.discard(thread_id)
        raise

    agent: CompiledStateGraph[Any, Any, Any, Any] = request.state.agent
    recursion_limit = max(
        150,
        (settings.MODEL_CALL_RUN_LIMIT + settings.TOOL_CALL_RUN_LIMIT) * 6 + 30,
    )
    run_config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }

    async def event_generator() -> AsyncIterator[ServerSentEvent]:
        started_tool_calls: set[str] = set()
        # Summarization re-emits kept messages in its state update; report each tool once.
        ended_tool_calls: set[str] = set()
        terminal_emitted = False
        try:
            if ingress_result.changed:
                yield _sse_event(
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
                    version="v2",
                )
            ) as stream_iter:
                async for part in stream_iter:
                    if await request.is_disconnected():
                        logger.info(
                            "client_disconnected thread_id=%s event=stream_cancelled",
                            thread_id,
                        )
                        return

                    match part:
                        case {"type": "messages", "data": (msg_chunk, _metadata)} if isinstance(
                            msg_chunk, (AIMessageChunk, AIMessage)
                        ):
                            raw_text = _extract_message_text(msg_chunk.content)
                            if raw_text:
                                clean_text, _ = redact_text(raw_text)
                                yield _sse_event("token", {"text": clean_text})

                        case {"type": "updates", "data": dict() as node_updates}:
                            for node_name, node_payload in node_updates.items():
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
                                                yield _sse_event(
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
                                        if tc_id in ended_tool_calls:
                                            continue
                                        ended_tool_calls.add(tc_id)
                                        if tc_id not in started_tool_calls:
                                            started_tool_calls.add(tc_id)
                                            yield _sse_event(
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
                                            else orjson.dumps(msg.content, default=str).decode()
                                        )
                                        preview_res = redact_and_budget(
                                            content_text, max_chars=500
                                        )
                                        yield _sse_event(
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
                                            yield _sse_event(
                                                "citations", {"matches": citations}
                                            )

                        case {
                            "type": "custom",
                            "data": {"type": "governance_redaction"} as custom_data,
                        }:
                            yield _sse_event(
                                "governance_redaction",
                                {
                                    "type": "governance_redaction",
                                    "stage": str(custom_data.get("stage", "tool_output")),
                                    "tool_name": custom_data.get("tool_name"),
                                    "redaction_counts": custom_data.get(
                                        "redaction_counts", {}
                                    ),
                                    "truncated": bool(custom_data.get("truncated", False)),
                                },
                            )

                        case {
                            "type": "custom",
                            "data": {"type": "context_summarized"} as custom_data,
                        }:
                            yield _sse_event(
                                "context_summarized",
                                {
                                    "summarized_messages": int(
                                        custom_data.get("summarized_messages", 0)
                                    ),
                                    "kept_messages": int(custom_data.get("kept_messages", 0)),
                                },
                            )

            yield _sse_event("done", {"thread_id": thread_id})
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
                yield _sse_event("error", {"message": safe_msg})
        finally:
            active_threads.discard(thread_id)

    return EventSourceResponse(event_generator())
