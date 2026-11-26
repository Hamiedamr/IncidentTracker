from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_openai import ChatOpenAI
from langgraph.graph.state import CompiledStateGraph

from config import Settings
from knowledge_base import KnowledgeBase
from middleware import IncidentGovernanceMiddleware, IncidentSummarizationMiddleware
from state_store import StateStore
from tools import build_forensic_tools

SYSTEM_PROMPT: str = """You are a senior Site Reliability Engineering (SRE) Incident Triage and Log Forensics Agent.
You operate strictly in read-only mode against target systems. Never propose or imply executing mutating actions directly; recommend verified next steps for human operators instead.

Available read-only forensic tools:
- search_incident_postmortems: Hybrid semantic + BM25 search over historical incident post-mortems. RRF scores represent within-query rank ordering only, never cross-query confidence.
- query_service_logs: Inspect recent deterministic service logs and optional verbose diagnostic dumps.
- get_service_metrics: Read CPU, memory, request rate, 5xx error rate, latency percentiles, and connection pool saturation.
- inspect_recent_deployments: Inspect recent revisions, versions, and configuration changes for a service.
- get_service_dependencies: Query upstream callers, downstream callees, and datastores.

Triage memory tools (the agent's own memory, not a target system):
- recall_service_findings: Read hypotheses recorded by earlier investigations of a service. Treat them as leads to re-verify, never as facts.
- record_incident_finding: Save this investigation's root cause hypothesis and key evidence for a service.

Investigation workflow:
1. Identify the affected service(s) and key symptoms from the alert.
2. Recall earlier findings for the primary affected service.
3. Gather corroborating evidence using logs, metrics, recent deployments, and dependencies.
4. Search historical incident post-mortems for matching failure patterns and cite incident_id, severity, root_cause, and remediation.
5. Record one finding for the primary affected service once the evidence supports a hypothesis.
6. Synthesize a concise, evidence-grounded triage report with sections:
   - Summary
   - Observed Evidence
   - Root Cause Hypothesis
   - Historical Precedents
   - Recommended Human Verification Steps
"""


def build_chat_model(app_settings: Settings) -> ChatOpenAI:
    """Create the ChatOpenAI client with OpenRouter routing parameters when targeting openrouter.ai."""
    api_key_secret = app_settings.effective_llm_api_key
    api_key = (
        api_key_secret.get_secret_value()
        if api_key_secret is not None
        else "airgapped-local"
    )

    kwargs: dict[str, Any] = {
        "model": app_settings.LLM_MODEL_NAME,
        "base_url": app_settings.effective_llm_base_url,
        "api_key": api_key,
        "streaming": True,
        "timeout": 60.0,
        "max_retries": 3,
    }

    if app_settings.is_openrouter_llm:
        kwargs["extra_body"] = {
            "provider": {
                "require_parameters": True,
                "data_collection": app_settings.OPENROUTER_DATA_COLLECTION,
                "zdr": app_settings.OPENROUTER_REQUIRE_ZDR,
            }
        }

    return ChatOpenAI(**kwargs)


def build_triage_agent(
    *,
    app_settings: Settings,
    state_store: StateStore,
    knowledge_base: KnowledgeBase,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Assemble and compile the LangChain v1 triage agent with ordered governance middleware."""
    model = build_chat_model(app_settings)
    tools = build_forensic_tools(
        knowledge_base,
        state_store=state_store,
        max_finding_chars=app_settings.MAX_FINDING_CHARS,
    )

    # Middleware order: Governance outermost -> ModelCallLimit -> ToolCallLimit -> Summarization.
    # before_model hooks run in list order, so the limit checks can end a run
    # before any summary call is paid for.
    middleware = [
        IncidentGovernanceMiddleware(
            state_store=state_store,
            max_tool_output_chars=app_settings.MAX_TOOL_OUTPUT_CHARS,
        ),
        ModelCallLimitMiddleware(
            run_limit=app_settings.MODEL_CALL_RUN_LIMIT,
            exit_behavior="end",
        ),
        ToolCallLimitMiddleware(
            run_limit=app_settings.TOOL_CALL_RUN_LIMIT,
            exit_behavior="end",
        ),
        IncidentSummarizationMiddleware(
            state_store=state_store,
            model=model,
            trigger=("tokens", app_settings.SUMMARIZATION_TRIGGER_TOKENS),
            keep=("tokens", app_settings.SUMMARIZATION_KEEP_TOKENS),
        ),
    ]

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
        checkpointer=state_store.checkpointer,
        store=state_store.store,
        name="incident_triage_agent",
    )
