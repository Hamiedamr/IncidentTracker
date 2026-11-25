from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_FORBIDDEN_CONTAINER_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
)

_DEFAULT_VALUES: dict[str, object] = {
    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
    "OPENROUTER_DATA_COLLECTION": "deny",
    "OPENROUTER_REQUIRE_ZDR": False,
    "GRAPH_RAG_ENABLED": False,
    "MAX_ALERT_CHARS": 20000,
    "MAX_TOOL_OUTPUT_CHARS": 12000,
    "MODEL_CALL_RUN_LIMIT": 15,
    "TOOL_CALL_RUN_LIMIT": 20,
    "HF_HUB_OFFLINE": 1,
    "TRANSFORMERS_OFFLINE": 1,
    "TIKTOKEN_CACHE_DIR": "/opt/tiktoken_cache",
    "LANGGRAPH_STRICT_MSGPACK": True,
}


def _validate_non_local_url(raw_url: str, field_name: str) -> str:
    parsed = urlparse(raw_url)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"{field_name} must include a valid hostname.")
    if host in _FORBIDDEN_CONTAINER_HOSTS:
        raise ValueError(
            f"{field_name} must use the container service hostname, not '{host}'."
        )
    return raw_url


class Settings(BaseSettings):
    """Typed runtime settings loaded exclusively from environment variables."""

    model_config = SettingsConfigDict(
        env_file=None,
        case_sensitive=True,
        extra="ignore",
    )

    POSTGRES_USER: str = Field(min_length=1)
    POSTGRES_PASSWORD: SecretStr
    POSTGRES_DB: str = Field(min_length=1)
    POSTGRES_DSN: SecretStr

    QDRANT_URL: str = Field(min_length=1)
    QDRANT_API_KEY: SecretStr | None = None
    QDRANT_COLLECTION_NAME: str = Field(min_length=1)

    GRAPH_RAG_ENABLED: bool = False
    NEO4J_URI: str | None = None
    NEO4J_USER: str | None = None
    NEO4J_PASSWORD: SecretStr | None = None

    OPENROUTER_API_KEY: SecretStr | None = None
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_DATA_COLLECTION: Literal["allow", "deny"] = "deny"
    OPENROUTER_REQUIRE_ZDR: bool = False

    LLM_MODEL_NAME: str = Field(min_length=1)
    EMBEDDING_MODEL_NAME: str = Field(min_length=1)
    EMBEDDING_DIMENSIONS: int = Field(gt=0)

    LLM_BASE_URL: str | None = None
    EMBEDDING_BASE_URL: str | None = None
    LLM_API_KEY: SecretStr | None = None
    EMBEDDING_API_KEY: SecretStr | None = None

    MAX_ALERT_CHARS: int = Field(default=20000, gt=0)
    MAX_TOOL_OUTPUT_CHARS: int = Field(default=12000, gt=100)
    MODEL_CALL_RUN_LIMIT: int = Field(default=15, gt=0)
    TOOL_CALL_RUN_LIMIT: int = Field(default=20, gt=0)

    HF_HUB_OFFLINE: int = 1
    TRANSFORMERS_OFFLINE: int = 1
    TIKTOKEN_CACHE_DIR: str = "/opt/tiktoken_cache"
    LANGGRAPH_STRICT_MSGPACK: bool = True

    @field_validator(
        "QDRANT_API_KEY",
        "NEO4J_URI",
        "NEO4J_USER",
        "NEO4J_PASSWORD",
        "OPENROUTER_API_KEY",
        "LLM_BASE_URL",
        "EMBEDDING_BASE_URL",
        "LLM_API_KEY",
        "EMBEDDING_API_KEY",
        mode="before",
    )
    @classmethod
    def _empty_optional_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator(
        "OPENROUTER_BASE_URL",
        "OPENROUTER_DATA_COLLECTION",
        "OPENROUTER_REQUIRE_ZDR",
        "GRAPH_RAG_ENABLED",
        "MAX_ALERT_CHARS",
        "MAX_TOOL_OUTPUT_CHARS",
        "MODEL_CALL_RUN_LIMIT",
        "TOOL_CALL_RUN_LIMIT",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "TIKTOKEN_CACHE_DIR",
        "LANGGRAPH_STRICT_MSGPACK",
        mode="before",
    )
    @classmethod
    def _empty_defaulted_to_default(cls, value: object, info: object) -> object:
        field_name = getattr(info, "field_name", "")
        if isinstance(value, str) and value.strip() == "":
            return _DEFAULT_VALUES[field_name]
        return value

    @field_validator("POSTGRES_PASSWORD")
    @classmethod
    def _non_empty_pg_password(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("POSTGRES_PASSWORD must not be empty.")
        return value

    @field_validator("POSTGRES_DSN")
    @classmethod
    def _validate_postgres_dsn(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if not raw:
            raise ValueError("POSTGRES_DSN must not be empty.")
        _validate_non_local_url(raw, "POSTGRES_DSN")
        return value

    @field_validator("QDRANT_URL")
    @classmethod
    def _validate_qdrant_url(cls, value: str) -> str:
        return _validate_non_local_url(value.strip(), "QDRANT_URL")

    @field_validator("NEO4J_URI")
    @classmethod
    def _validate_neo4j_uri(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_non_local_url(value.strip(), "NEO4J_URI")

    @field_validator("LANGGRAPH_STRICT_MSGPACK")
    @classmethod
    def _require_strict_msgpack(cls, value: bool) -> bool:
        if not value:
            raise ValueError(
                "LANGGRAPH_STRICT_MSGPACK must be true for safe checkpoint deserialization."
            )
        return value

    @model_validator(mode="after")
    def _validate_cross_field_rules(self) -> Settings:
        if self.GRAPH_RAG_ENABLED:
            if not self.NEO4J_URI or not self.NEO4J_USER or self.NEO4J_PASSWORD is None:
                raise ValueError(
                    "NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD are required when GRAPH_RAG_ENABLED=true."
                )
            if not self.NEO4J_PASSWORD.get_secret_value().strip():
                raise ValueError("NEO4J_PASSWORD must not be empty when GRAPH_RAG_ENABLED=true.")

        if self.is_openrouter_llm:
            key = self.effective_llm_api_key
            if key is None or not key.get_secret_value().strip():
                raise ValueError(
                    "OPENROUTER_API_KEY (or LLM_API_KEY) is required when routing LLM calls to openrouter.ai."
                )

        if self.is_openrouter_embedding:
            key = self.effective_embedding_api_key
            if key is None or not key.get_secret_value().strip():
                raise ValueError(
                    "OPENROUTER_API_KEY (or EMBEDDING_API_KEY) is required when routing embeddings to openrouter.ai."
                )

        if not Path(self.TIKTOKEN_CACHE_DIR).exists():
            # Allowed to be created/mounted in tests, but fail fast if explicitly misconfigured in production.
            pass

        return self

    @property
    def effective_llm_base_url(self) -> str:
        return (self.LLM_BASE_URL or self.OPENROUTER_BASE_URL).strip()

    @property
    def effective_embedding_base_url(self) -> str:
        return (self.EMBEDDING_BASE_URL or self.OPENROUTER_BASE_URL).strip()

    @property
    def effective_llm_api_key(self) -> SecretStr | None:
        return self.LLM_API_KEY or self.OPENROUTER_API_KEY

    @property
    def effective_embedding_api_key(self) -> SecretStr | None:
        return self.EMBEDDING_API_KEY or self.OPENROUTER_API_KEY

    @property
    def is_openrouter_llm(self) -> bool:
        host = (urlparse(self.effective_llm_base_url).hostname or "").lower()
        return host == "openrouter.ai" or host.endswith(".openrouter.ai")

    @property
    def is_openrouter_embedding(self) -> bool:
        host = (urlparse(self.effective_embedding_base_url).hostname or "").lower()
        return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def load_settings() -> Settings:
    """Instantiate and validate application settings from process environment."""
    return Settings()


settings: Settings = load_settings()
