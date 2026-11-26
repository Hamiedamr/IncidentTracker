from collections import Counter
from typing import Annotated, Any

import orjson
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool
from langgraph.store.base import BaseStore
from pydantic import Field

from knowledge_base import KnowledgeBase
from middleware import emit_custom_event, redact_and_budget, resolve_thread_id
from state_store import (
    SERVICE_NAME_PATTERN,
    StateStore,
    put_service_finding,
    search_service_findings,
)

_DETERMINISTIC_LOGS: dict[str, list[dict[str, str]]] = {
    "payment-gateway": [
        {
            "ts": "2026-11-25T23:40:12Z",
            "level": "WARN",
            "host": "10.24.8.15",
            "pod": "payment-gateway-7d9c4b-x2k9p",
            "msg": "Pool acquire latency 28400ms approaching timeout against db host 172.18.0.5:5432",
        },
        {
            "ts": "2026-11-25T23:41:03Z",
            "level": "ERROR",
            "host": "10.24.8.15",
            "pod": "payment-gateway-7d9c4b-x2k9p",
            "msg": "HTTP 503 upstream timeout calling db=postgresql://svc_user:canaryDbPass99@172.18.0.5:5432/payments from client_ip=203.0.113.10",
        },
        {
            "ts": "2026-11-25T23:41:45Z",
            "level": "ERROR",
            "host": "10.24.8.16",
            "pod": "payment-gateway-7d9c4b-m8n4q",
            "msg": "Auth header rejected: Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ0cmlhZ2UtY2FuYXJ5In0.dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk actor=oncall-canary@example.com",
        },
    ],
    "checkout-api": [
        {
            "ts": "2026-11-25T23:39:50Z",
            "level": "WARN",
            "host": "10.24.9.22",
            "pod": "checkout-api-6b8f5c-p4r1z",
            "msg": "payment-gateway returned HTTP 503; retry_attempt=2 backoff_ms=400",
        },
        {
            "ts": "2026-11-25T23:41:10Z",
            "level": "ERROR",
            "host": "10.24.9.22",
            "pod": "checkout-api-6b8f5c-p4r1z",
            "msg": "Checkout request failed due to payment-gateway connection pool timeout on 10.24.8.15",
        },
    ],
    "auth-service": [
        {
            "ts": "2026-11-25T23:38:00Z",
            "level": "INFO",
            "host": "10.24.10.11",
            "pod": "auth-service-5c7d9b-k9l2w",
            "msg": "JWKS cache hit ratio 99.8%; token validation p99=11ms",
        },
    ],
    "order-worker": [
        {
            "ts": "2026-11-25T23:40:00Z",
            "level": "INFO",
            "host": "10.24.11.7",
            "pod": "order-worker-8a4c2d-v3t7n",
            "msg": "Kafka consumer lag steady at 140 messages across 12 partitions",
        },
    ],
    "postgres-primary": [
        {
            "ts": "2026-11-25T23:40:30Z",
            "level": "WARN",
            "host": "172.18.0.5",
            "pod": "postgres-primary-0",
            "msg": "Active client connections reached 196/200; idle_in_transaction=42 from 10.24.8.15",
        },
    ],
    "edge-ingress": [
        {
            "ts": "2026-11-25T23:41:05Z",
            "level": "ERROR",
            "host": "10.24.1.4",
            "pod": "edge-ingress-9f2a1b-z6w8c",
            "msg": "upstream prematurely closed connection while reading response header from payment-gateway (10.24.8.15)",
        },
    ],
}

_DETERMINISTIC_METRICS: dict[str, dict[str, Any]] = {
    "payment-gateway": {
        "cpu_utilization_pct": 62.4,
        "memory_utilization_pct": 71.8,
        "rps": 1420.0,
        "error_rate_5xx_pct": 18.6,
        "latency_ms": {"p50": 48.0, "p95": 4200.0, "p99": 12400.0},
        "db_pool_active": 30,
        "db_pool_max": 30,
        "db_pool_waiting": 84,
    },
    "checkout-api": {
        "cpu_utilization_pct": 49.1,
        "memory_utilization_pct": 68.3,
        "rps": 980.0,
        "error_rate_5xx_pct": 9.4,
        "latency_ms": {"p50": 62.0, "p95": 3100.0, "p99": 9800.0},
        "db_pool_active": 12,
        "db_pool_max": 40,
        "db_pool_waiting": 0,
    },
    "auth-service": {
        "cpu_utilization_pct": 24.0,
        "memory_utilization_pct": 41.2,
        "rps": 2150.0,
        "error_rate_5xx_pct": 0.02,
        "latency_ms": {"p50": 4.0, "p95": 9.0, "p99": 14.0},
        "db_pool_active": 5,
        "db_pool_max": 30,
        "db_pool_waiting": 0,
    },
    "postgres-primary": {
        "cpu_utilization_pct": 78.5,
        "memory_utilization_pct": 81.0,
        "rps": 4120.0,
        "error_rate_5xx_pct": 0.4,
        "latency_ms": {"p50": 2.1, "p95": 18.4, "p99": 95.0},
        "db_pool_active": 196,
        "db_pool_max": 200,
        "db_pool_waiting": 0,
    },
}

_DETERMINISTIC_DEPLOYMENTS: dict[str, list[dict[str, str]]] = {
    "payment-gateway": [
        {
            "revision": "rev-482",
            "version": "1.2.3.4.5",
            "commit_sha": "a91f4c2d",
            "deployed_at": "2026-11-25T23:15:00Z",
            "author_team": "payments-platform",
            "change_summary": "Enabled prepared statement cache; lowered PgBouncer server_idle_timeout from 300s to 15s.",
        },
        {
            "revision": "rev-481",
            "version": "1.2.3.4.4",
            "commit_sha": "7c2e901b",
            "deployed_at": "2026-11-23T16:40:00Z",
            "author_team": "payments-platform",
            "change_summary": "Added structured pool saturation histogram metrics.",
        },
    ],
    "checkout-api": [
        {
            "revision": "rev-319",
            "version": "2.8.1",
            "commit_sha": "5b12d84a",
            "deployed_at": "2026-11-24T19:05:00Z",
            "author_team": "checkout-core",
            "change_summary": "Updated retry jitter policy for upstream 503 responses.",
        },
    ],
}


def parse_citations_from_tool_output(tool_name: str, content: str) -> list[dict[str, Any]]:
    """Extract structured post-mortem citations from search_incident_postmortems output."""
    if tool_name != "search_incident_postmortems":
        return []
    try:
        parsed = orjson.loads(content)
    except (orjson.JSONDecodeError, TypeError):
        return []

    raw_matches = parsed.get("matches") if isinstance(parsed, dict) else None
    if not isinstance(raw_matches, list):
        return []

    return [
        {
            "incident_id": str(item.get("incident_id", "")),
            "severity": str(item.get("severity", "")),
            "rrf_score": float(item.get("rrf_score", 0.0)),
            "root_cause": str(item.get("root_cause", "")),
            "remediation": str(item.get("remediation", "")),
        }
        for item in raw_matches
        if isinstance(item, dict)
    ]


def _require_store(runtime: ToolRuntime) -> BaseStore:
    if runtime.store is None:
        raise RuntimeError("Long-term memory store is not attached to the agent.")
    return runtime.store


def build_forensic_tools(
    kb: KnowledgeBase, *, state_store: StateStore, max_finding_chars: int
) -> list[BaseTool]:
    """Create the forensic tool suite: read-only probes plus the agent's own findings memory."""

    @tool("search_incident_postmortems")
    async def search_incident_postmortems(
        query: Annotated[
            str,
            Field(min_length=1, description="Incident symptoms, error string, or root cause query."),
        ],
        service_name: Annotated[
            str | None,
            Field(description="Optional exact service name filter."),
        ] = None,
        severity: Annotated[
            str | None,
            Field(description="Optional exact severity filter (e.g., SEV-1)."),
        ] = None,
        limit: Annotated[
            int,
            Field(ge=1, le=10, description="Maximum number of ranked matches to return."),
        ] = 5,
    ) -> str:
        """Search historical incident post-mortems via hybrid dense + BM25 RRF retrieval."""
        matches = await kb.search_postmortems(
            query=query,
            service_name=service_name,
            severity=severity,
            limit=limit,
        )
        return orjson.dumps(
            {
                "query": query,
                "filters": {"service_name": service_name, "severity": severity},
                "ranking_note": "RRF scores reflect within-query rank fusion order only, not cross-query confidence.",
                "matches": matches,
            }
        ).decode()

    @tool("query_service_logs")
    async def query_service_logs(
        service_name: Annotated[
            str,
            Field(min_length=1, description="Target service name to inspect read-only logs for."),
        ],
        keyword: Annotated[
            str | None,
            Field(description="Optional case-insensitive substring filter."),
        ] = None,
        limit: Annotated[
            int,
            Field(ge=1, le=100, description="Maximum log lines to return."),
        ] = 20,
        include_verbose_dump: Annotated[
            bool,
            Field(description="Set true to include full diagnostic stack/trace dump for deep forensics."),
        ] = False,
    ) -> str:
        """Query deterministic read-only service logs for forensic investigation."""
        entries = list(_DETERMINISTIC_LOGS.get(service_name, []))
        if keyword:
            needle = keyword.lower()
            entries = [
                e for e in entries if needle in e["msg"].lower() or needle in e["level"].lower()
            ]
        entries = entries[:limit]

        payload: dict[str, Any] = {
            "service_name": service_name,
            "keyword": keyword,
            "count": len(entries),
            "logs": entries,
        }
        if include_verbose_dump:
            # Deterministic 16k+ char diagnostic dump for exercising output-budget truncation.
            lines = [
                f"frame={i:04d} pod={service_name}-0 host=172.18.0.5 state=WAIT_POOL_ACQUIRE elapsed_ms={100 + i}"
                for i in range(180)
            ]
            payload["verbose_dump"] = "\n".join(lines)

        return orjson.dumps(payload).decode()

    @tool("get_service_metrics")
    async def get_service_metrics(
        service_name: Annotated[
            str,
            Field(min_length=1, description="Target service name to read metrics for."),
        ],
        window_minutes: Annotated[
            int,
            Field(ge=5, le=1440, description="Lookback window in minutes."),
        ] = 30,
    ) -> str:
        """Read deterministic service health metrics (CPU, memory, latency, pool saturation)."""
        metrics = _DETERMINISTIC_METRICS.get(
            service_name,
            {
                "cpu_utilization_pct": 18.0,
                "memory_utilization_pct": 35.0,
                "rps": 120.0,
                "error_rate_5xx_pct": 0.0,
                "latency_ms": {"p50": 8.0, "p95": 19.0, "p99": 32.0},
                "db_pool_active": 2,
                "db_pool_max": 20,
                "db_pool_waiting": 0,
            },
        )
        return orjson.dumps(
            {
                "service_name": service_name,
                "window_minutes": window_minutes,
                "metrics": metrics,
            }
        ).decode()

    @tool("inspect_recent_deployments")
    async def inspect_recent_deployments(
        service_name: Annotated[
            str,
            Field(min_length=1, description="Target service name to inspect recent deployments for."),
        ],
        limit: Annotated[
            int,
            Field(ge=1, le=20, description="Maximum number of revisions to return."),
        ] = 5,
    ) -> str:
        """Inspect recent read-only deployment revisions and config rollouts for a service."""
        revisions = list(_DETERMINISTIC_DEPLOYMENTS.get(service_name, []))[:limit]
        return orjson.dumps(
            {
                "service_name": service_name,
                "deployments": revisions,
            }
        ).decode()

    @tool("get_service_dependencies")
    async def get_service_dependencies(
        service_name: Annotated[
            str,
            Field(min_length=1, description="Target service name to query dependency topology for."),
        ],
    ) -> str:
        """Look up upstream callers, downstream callees, and datastores for a service."""
        deps = await kb.get_service_dependencies(service_name)
        return orjson.dumps(deps).decode()

    @tool("recall_service_findings")
    async def recall_service_findings(
        service_name: Annotated[
            str,
            Field(pattern=SERVICE_NAME_PATTERN, description="Service to recall earlier triage findings for."),
        ],
        runtime: ToolRuntime,
        limit: Annotated[
            int,
            Field(ge=1, le=10, description="Maximum number of findings to return."),
        ] = 5,
    ) -> str:
        """Recall root-cause hypotheses recorded by earlier investigations of a service, newest first."""
        findings = await search_service_findings(
            _require_store(runtime), service_name, limit=limit
        )
        return orjson.dumps(
            {
                "service_name": service_name,
                "memory_note": "Findings are earlier agent hypotheses, not human-verified facts.",
                "count": len(findings),
                "findings": findings,
            }
        ).decode()

    @tool("record_incident_finding")
    async def record_incident_finding(
        service_name: Annotated[
            str,
            Field(pattern=SERVICE_NAME_PATTERN, description="Service the finding is about."),
        ],
        root_cause_hypothesis: Annotated[
            str,
            Field(min_length=1, description="One-paragraph root cause hypothesis from this investigation."),
        ],
        evidence: Annotated[
            list[str],
            Field(min_length=1, max_length=10, description="Short evidence bullets (metric values, log lines, revisions)."),
        ],
        runtime: ToolRuntime,
        related_incident_ids: Annotated[
            list[str] | None,
            Field(max_length=10, description="Historical incident IDs that matched, e.g. INC-2025-104."),
        ] = None,
    ) -> str:
        """Save this investigation's finding for a service so later threads can recall it.

        Writes only to the agent's own memory store, never to target systems.
        Recording again for the same thread and service overwrites the earlier entry.
        """
        thread_id = resolve_thread_id(runtime)
        counts: Counter[str] = Counter()
        truncated = False
        original_length = 0
        final_length = 0

        def _clean(text: str) -> str:
            nonlocal truncated, original_length, final_length
            result = redact_and_budget(text, max_chars=max_finding_chars)
            counts.update(result.redaction_counts)
            truncated = truncated or result.truncated
            original_length += result.original_length
            final_length += result.final_length
            return result.text

        value = {
            "service_name": service_name,
            "thread_id": thread_id,
            "status": "unverified_hypothesis",
            "root_cause_hypothesis": _clean(root_cause_hypothesis),
            "evidence": [_clean(item) for item in evidence],
            "related_incident_ids": [_clean(i) for i in (related_incident_ids or [])],
        }
        redaction_counts = dict(sorted(counts.items()))

        if redaction_counts or truncated:
            # Fail closed: no audit row, no memory write.
            await state_store.record_redaction_audit(
                thread_id=thread_id,
                stage="memory_write",
                tool_name="record_incident_finding",
                redaction_counts=redaction_counts,
                truncated=truncated,
                original_length=original_length,
                final_length=final_length,
            )
            emit_custom_event(
                {
                    "type": "governance_redaction",
                    "stage": "memory_write",
                    "tool_name": "record_incident_finding",
                    "redaction_counts": redaction_counts,
                    "truncated": truncated,
                },
                runtime,
                thread_id,
            )

        key = await put_service_finding(
            _require_store(runtime),
            thread_id=thread_id,
            service_name=service_name,
            value=value,
        )
        return orjson.dumps(
            {
                "stored": True,
                "service_name": service_name,
                "key": key,
                "redaction_counts": redaction_counts,
                "truncated": truncated,
            }
        ).decode()

    return [
        search_incident_postmortems,
        query_service_logs,
        get_service_metrics,
        inspect_recent_deployments,
        get_service_dependencies,
        recall_service_findings,
        record_incident_finding,
    ]
