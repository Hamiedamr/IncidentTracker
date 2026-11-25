from __future__ import annotations

import ipaddress
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.config import get_config, get_stream_writer
from langgraph.runtime import Runtime
from langgraph.types import Command

from state_store import StateStore

logger = logging.getLogger(__name__)

_PRESERVED_IPV4_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
    ipaddress.IPv4Network("127.0.0.0/8"),
    ipaddress.IPv4Network("169.254.0.0/16"),
)

_PRESERVED_IPV6_NETWORKS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("::1/128"),
    ipaddress.IPv6Network("fe80::/10"),
    ipaddress.IPv6Network("fc00::/7"),
)

_PEM_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.MULTILINE,
)

_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{6,}\.eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b"
)

_AUTH_HEADER_RE = re.compile(
    r"\b(Bearer|Basic)\s+(?!\[REDACTED:)(?:[A-Za-z0-9._~+/=-]{8,})",
    re.IGNORECASE,
)

_URI_PASSWORD_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:\s/@]+:)(?!\[REDACTED:)([^\s/@]+)(@)"
)

_AWS_ACCESS_KEY_RE = re.compile(
    r"\b(?:AKIA|ASIA|AROA|AIDA|ANPA|ANVA|APKA)[A-Z0-9]{16}\b"
)

_AWS_SECRET_KEY_RE = re.compile(
    r"(?i)(\baws_secret_access_key\b\s*[:=]\s*['\"]?)(?!\[REDACTED:)([A-Za-z0-9/+=]{40})(['\"]?)"
)

_API_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-or-v1-[A-Za-z0-9_-]{12,}|sk-or-[A-Za-z0-9_-]{10,}|sk-(?:proj-|svcacct-|live-|test-)?[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_-]{16,}|xox[baprs]-[A-Za-z0-9-]{12,})\b"
)

_GENERIC_SECRET_KV_RE = re.compile(
    r"(?i)(\b(?:password|passwd|pwd|api_key|apikey|secret_key|client_secret|access_token|refresh_token|auth_token|private_key|token|secret)\b\s*[:=]\s*)(?!\[REDACTED:)(?:\"([^\"\r\n]{4,})\"|'([^'\r\n]{4,})'|([^\s,;\"'&]{4,}))"
)

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

_IPV4_CANDIDATE_RE = re.compile(
    r"(?<![0-9.])\d{1,3}(?:\.\d{1,3}){3}(?![0-9.])"
)

# Matches IPv6 literals (with :: compression or 8 hextets, optional zone id) while avoiding HH:MM:SS timestamps.
_IPV6_CANDIDATE_RE = re.compile(
    r"(?<![A-Fa-f0-9:])(?:(?:[A-Fa-f0-9]{1,4}:){7}[A-Fa-f0-9]{1,4}|(?:[A-Fa-f0-9]{1,4}:){1,7}:|(?:[A-Fa-f0-9]{1,4}:){1,6}:[A-Fa-f0-9]{1,4}|(?:[A-Fa-f0-9]{1,4}:){1,5}(?::[A-Fa-f0-9]{1,4}){1,2}|(?:[A-Fa-f0-9]{1,4}:){1,4}(?::[A-Fa-f0-9]{1,4}){1,3}|(?:[A-Fa-f0-9]{1,4}:){1,3}(?::[A-Fa-f0-9]{1,4}){1,4}|(?:[A-Fa-f0-9]{1,4}:){1,2}(?::[A-Fa-f0-9]{1,4}){1,5}|[A-Fa-f0-9]{1,4}:(?::[A-Fa-f0-9]{1,4}){1,6}|:(?::[A-Fa-f0-9]{1,4}){1,7}|::)(?:%[A-Za-z0-9._-]+)?(?![A-Fa-f0-9:])"
)


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Result of redacting and optionally truncating text."""

    text: str
    redaction_counts: dict[str, int]
    truncated: bool
    original_length: int
    final_length: int

    @property
    def changed(self) -> bool:
        return bool(self.redaction_counts) or self.truncated


def _is_preserved_ip(raw_candidate: str) -> bool | None:
    """Return True if candidate is a preserved internal IP, False if public IP, None if invalid."""
    normalized = raw_candidate.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(normalized)
    except ValueError:
        return None

    if isinstance(addr, ipaddress.IPv4Address):
        return any(addr in net for net in _PRESERVED_IPV4_NETWORKS)
    return any(addr in net for net in _PRESERVED_IPV6_NETWORKS)


def redact_text(raw_text: str) -> tuple[str, dict[str, int]]:
    """Redact all sensitive credentials, PII, and public IPs while preserving internal IPs."""
    if not raw_text:
        return raw_text, {}

    counts: Counter[str] = Counter()
    text = raw_text

    def _sub(pattern: re.Pattern[str], repl: Any, category: str) -> None:
        nonlocal text
        text, n = pattern.subn(repl, text)
        if n > 0:
            counts[category] += n

    _sub(_PEM_KEY_RE, "[REDACTED:PEM_KEY]", "pem_key")
    _sub(_JWT_RE, "[REDACTED:JWT]", "jwt")
    _sub(_AUTH_HEADER_RE, lambda m: f"{m.group(1)} [REDACTED:AUTH_TOKEN]", "auth_header")
    _sub(_URI_PASSWORD_RE, r"\1[REDACTED:URI_PASSWORD]\3", "uri_password")
    _sub(_AWS_ACCESS_KEY_RE, "[REDACTED:AWS_ACCESS_KEY]", "aws_access_key")
    _sub(_AWS_SECRET_KEY_RE, r"\1[REDACTED:AWS_SECRET_KEY]\3", "aws_secret_key")
    _sub(_API_KEY_PREFIX_RE, "[REDACTED:API_KEY]", "api_key")
    _sub(_GENERIC_SECRET_KV_RE, r"\1[REDACTED:SECRET]", "generic_secret")
    _sub(_EMAIL_RE, "[REDACTED:EMAIL]", "email")

    def _replace_ip(match: re.Match[str]) -> str:
        candidate = match.group(0)
        preserved = _is_preserved_ip(candidate)
        if preserved is None or preserved:
            return candidate
        counts["public_ip"] += 1
        return "[REDACTED:PUBLIC_IP]"

    text = _IPV4_CANDIDATE_RE.sub(_replace_ip, text)
    text = _IPV6_CANDIDATE_RE.sub(_replace_ip, text)

    return text, dict(sorted(counts.items()))


def truncate_head_tail(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate text above max_chars into head + tail joined by [TRUNCATED: N chars]."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False

    if max_chars < 64:
        omitted = len(text) - max_chars
        marker = f"[TRUNCATED: {omitted} chars]"
        return marker[:max_chars], True

    # Iteratively converge on exact omitted char count so marker matches dropped slice length.
    omitted_guess = len(text) - max_chars + 32
    head_len = 0
    tail_len = 0
    marker = ""
    for _ in range(4):
        marker = f"\n[TRUNCATED: {omitted_guess} chars]\n"
        budget = max(0, max_chars - len(marker))
        head_len = budget // 2
        tail_len = budget - head_len
        actual_omitted = len(text) - (head_len + tail_len)
        if actual_omitted == omitted_guess:
            break
        omitted_guess = actual_omitted

    marker = f"\n[TRUNCATED: {len(text) - (head_len + tail_len)} chars]\n"
    head = text[:head_len]
    tail = text[len(text) - tail_len :] if tail_len > 0 else ""
    truncated_text = f"{head}{marker}{tail}"
    return truncated_text, True


def redact_and_budget(raw_text: str, max_chars: int | None = None) -> RedactionResult:
    """Redact sensitive data first, then enforce character budget via head/tail truncation."""
    original_length = len(raw_text)
    redacted_text, counts = redact_text(raw_text)
    truncated = False
    final_text = redacted_text
    if max_chars is not None:
        final_text, truncated = truncate_head_tail(redacted_text, max_chars)

    return RedactionResult(
        text=final_text,
        redaction_counts=counts,
        truncated=truncated,
        original_length=original_length,
        final_length=len(final_text),
    )


def redact_structured(value: Any) -> Any:
    """Recursively redact string fields in nested JSON-like structures."""
    if isinstance(value, str):
        redacted, _ = redact_text(value)
        return redacted
    if isinstance(value, list):
        return [redact_structured(item) for item in value]
    if isinstance(value, tuple):
        return [redact_structured(item) for item in value]
    if isinstance(value, dict):
        return {str(k): redact_structured(v) for k, v in value.items()}
    return value


CANARY_FIXTURES: dict[str, str] = {
    "jwt": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ0cmlhZ2UtY2FuYXJ5In0.dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk",
    "openrouter_key": "sk-or-v1-canary0123456789abcdef0123456789abcdef",
    "email": "oncall-canary@example.com",
    "public_ipv4": "203.0.113.10",
    "public_ipv6": "2001:4860:4860::8888",
    "internal_ipv4": "172.18.0.5",
    "loopback_ipv4": "127.0.0.1",
    "link_local_ipv4": "169.254.169.254",
    "ula_ipv6": "fd12:3456:789a::1",
    "version_string": "1.2.3.4.5",
    "uri_password": "postgresql://svc_user:canaryDbPass99@db.internal:5432/prod",
    "aws_access_key": "AKIAIOSFODNN7CANARY1",
    "bearer": "Bearer canaryBearerTokenValue123456",
    "pem_key": "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQCcanary\n-----END PRIVATE KEY-----",
}


def verify_redaction_canaries() -> None:
    """Self-test canary redaction, preservation rules, truncation, and idempotency."""
    sample = (
        f"jwt={CANARY_FIXTURES['jwt']} key={CANARY_FIXTURES['openrouter_key']} "
        f"email={CANARY_FIXTURES['email']} pub4={CANARY_FIXTURES['public_ipv4']} "
        f"pub6={CANARY_FIXTURES['public_ipv6']} priv={CANARY_FIXTURES['internal_ipv4']} "
        f"lo={CANARY_FIXTURES['loopback_ipv4']} ll={CANARY_FIXTURES['link_local_ipv4']} "
        f"ula={CANARY_FIXTURES['ula_ipv6']} ver={CANARY_FIXTURES['version_string']} "
        f"uri={CANARY_FIXTURES['uri_password']} aws={CANARY_FIXTURES['aws_access_key']} "
        f"auth={CANARY_FIXTURES['bearer']} pem={CANARY_FIXTURES['pem_key']}"
    )
    first = redact_and_budget(sample, max_chars=20000)
    for forbidden_key in (
        "jwt",
        "openrouter_key",
        "email",
        "public_ipv4",
        "public_ipv6",
        "aws_access_key",
        "pem_key",
    ):
        assert CANARY_FIXTURES[forbidden_key] not in first.text, f"Leaked {forbidden_key}"
    assert "canaryDbPass99" not in first.text, "Leaked uri password"
    assert "canaryBearerTokenValue123456" not in first.text, "Leaked bearer token"

    for preserved_key in (
        "internal_ipv4",
        "loopback_ipv4",
        "link_local_ipv4",
        "ula_ipv6",
        "version_string",
    ):
        assert CANARY_FIXTURES[preserved_key] in first.text, f"Dropped {preserved_key}"

    second = redact_and_budget(first.text, max_chars=20000)
    assert second.text == first.text, "Redaction is not idempotent"
    assert not second.redaction_counts, "Second pass recorded unexpected redactions"


def _tool_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=True, default=str)


def _get_current_thread_id() -> str:
    try:
        cfg = get_config()
        configurable = cfg.get("configurable", {})
        thread_id = configurable.get("thread_id")
        if isinstance(thread_id, str) and thread_id:
            return thread_id
    except RuntimeError:
        pass
    return "unknown"


class IncidentGovernanceMiddleware(AgentMiddleware):
    """Outermost middleware enforcing tool-output redaction, budgeting, and fail-closed auditing."""

    def __init__(self, state_store: StateStore, max_tool_output_chars: int) -> None:
        super().__init__()
        self._state_store = state_store
        self._max_tool_output_chars = max_tool_output_chars

    async def abefore_model(
        self, state: Any, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        thread_id = _get_current_thread_id()
        messages = state.get("messages", []) if isinstance(state, dict) else []
        logger.info(
            "agent_before_model thread_id=%s event=before_model message_count=%d",
            thread_id,
            len(messages),
        )
        return None

    async def _sanitize_tool_message(
        self, message: ToolMessage, thread_id: str, fallback_tool_name: str
    ) -> ToolMessage:
        tool_name = str(message.name or fallback_tool_name)
        raw_text = _tool_content_to_text(message.content)
        result = redact_and_budget(raw_text, max_chars=self._max_tool_output_chars)

        if result.changed:
            # Fail closed: let audit persistence errors propagate and abort the run.
            await self._state_store.record_redaction_audit(
                thread_id=thread_id,
                stage="tool_output",
                tool_name=tool_name,
                redaction_counts=result.redaction_counts,
                truncated=result.truncated,
                original_length=result.original_length,
                final_length=result.final_length,
            )
            try:
                writer = get_stream_writer()
                writer(
                    {
                        "type": "governance_redaction",
                        "stage": "tool_output",
                        "tool_name": tool_name,
                        "redaction_counts": result.redaction_counts,
                        "truncated": result.truncated,
                    }
                )
            except RuntimeError:
                logger.warning(
                    "stream_writer_unavailable thread_id=%s event=governance_redaction tool_name=%s",
                    thread_id,
                    tool_name,
                )

            logger.info(
                "tool_output_sanitized thread_id=%s event=governance_redaction tool_name=%s original_length=%d final_length=%d truncated=%s counts=%s",
                thread_id,
                tool_name,
                result.original_length,
                result.final_length,
                result.truncated,
                json.dumps(result.redaction_counts, sort_keys=True),
            )
            return message.model_copy(update={"content": result.text})

        return message

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name", "unknown"))
        thread_id = _get_current_thread_id()

        outcome = await handler(request)

        if isinstance(outcome, ToolMessage):
            return await self._sanitize_tool_message(outcome, thread_id, tool_name)

        if isinstance(outcome, Command) and isinstance(outcome.update, dict):
            update_copy = dict(outcome.update)
            messages = update_copy.get("messages")
            if isinstance(messages, list):
                sanitized_messages: list[Any] = []
                for item in messages:
                    if isinstance(item, ToolMessage):
                        sanitized_messages.append(
                            await self._sanitize_tool_message(item, thread_id, tool_name)
                        )
                    else:
                        sanitized_messages.append(item)
                update_copy["messages"] = sanitized_messages
                return Command(
                    graph=outcome.graph,
                    update=update_copy,
                    resume=outcome.resume,
                    goto=outcome.goto,
                )

        return outcome
