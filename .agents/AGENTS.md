# AGENTS.md

Module 1: Incident Triage and Log Forensics Agent

## 0. How to Use This File

- **Precedence:** Section 4 (Invariants) and Section 8 (Prohibitions) override task instructions. If a task cannot be completed without violating one, stop and report the conflict. Do not work around it.
- **Read before editing:** Before modifying a file, read it and every file listed for it in the Change Coupling Matrix (Section 2.1).
- **Verify APIs, never recall them:** LangChain, LangGraph, Qdrant, OpenRouter, and sse-starlette APIs change frequently. Check every call against the version pinned in `requirements.txt` (official docs or installed package source) before writing it.
- **Minimal diffs:** Make the smallest change that satisfies the task. Do not reformat, rename, or reorganize unrelated code.
- **Completion:** A task is complete only when the Definition of Done (Section 9) is satisfied.

---

## 1. Purpose and Scope

- **Objective:** Maintain a production-grade, read-only incident triage agent built with FastAPI, LangChain v1, PostgreSQL 17, Qdrant (optional Neo4j graph RAG), and a single-file SSE console, orchestrated with Docker Compose.
- **Inference:** OpenRouter for chat completion by default; switchable to air-gapped OpenAI-compatible servers (vLLM, llama.cpp) through configuration only, with no code changes. Embeddings (dense and BM25 sparse) run locally with FastEmbed ONNX models baked into the image.
- **In scope:** Alert ingestion, redaction, read-only forensic tooling, hybrid RAG over historical post-mortems, streamed investigation output, checkpointed thread history, context summarization, cross-thread findings memory, governance auditing.
- **Out of scope:** Any mutating infrastructure action (database DDL/DML against target systems, container/pod restarts, Git rollbacks, PR merges), multi-agent orchestration, and frontend build pipelines.

---

## 2. Repository Map

Flat-file layout. One responsibility per file. Do not add directories or new top-level files without explicit approval.

| File | Responsibility | Allowed Modifications |
| :--- | :--- | :--- |
| `docker-compose.yml` | Orchestration of `agent`, `postgres`, `qdrant`, optional `neo4j` (profile `graph-rag`); health checks, networks, named volumes. | Service wiring, resource limits, health check tuning, air-gapped overlay profiles. |
| `Dockerfile` | Reproducible agent image, non-root user, baked FastEmbed model cache. | Dependency install hygiene, build stages, hardening. |
| `.dockerignore` | Excludes `.env`, caches, `.git`, temporary artifacts from build context. | Additional exclusions. |
| `.env.example` | Every variable from Section 3.2 with safe placeholders. | Keep synchronized with `config.py`. |
| `requirements.txt` | Exact-pinned dependencies for deterministic and offline builds. | Version bumps, audits. |
| `schema.sql` | Application-owned DDL: `redaction_audit_log` and its indexes. LangGraph tables are created by `setup()`, never here. | Audit table evolution, indexes. |
| `config.py` | Typed settings (single reader of environment variables), validation, budget ceilings. | New flags, validation rules. |
| `state_store.py` | Async PostgreSQL pool, `AsyncPostgresSaver`, `AsyncPostgresStore` findings-memory helpers, audit log writer. | Pool tuning, checkpoint/store helpers, audit writers. |
| `knowledge_base.py` | Local FastEmbed dense and BM25 embedding, Qdrant collection bootstrap and validation, idempotent seeding, hybrid RRF retrieval, optional Neo4j lookups. | Retrieval tuning, payload indexes, Neo4j adapters. |
| `middleware.py` | Redaction engine, IP classification, head/tail budgeting, `IncidentGovernanceMiddleware`, `IncidentSummarizationMiddleware`, governance stream events. | Redaction patterns, budget rules, governance events. |
| `tools.py` | Read-only forensic tools over `knowledge_base.py` and offline deterministic fixtures, plus findings-memory tools over the agent's own store. | New read-only adapters (Loki, ClickHouse, GitLab). |
| `agent.py` | Chat model wiring, system prompt, middleware stack order, checkpointer/store attachment, compiled graph. | Prompt refinement, middleware ordering, limits. |
| `main.py` | FastAPI lifespan, ingress redaction call, SSE endpoint, history and findings endpoints, static UI. | Endpoint hardening, SSE mapping, observability. |
| `index.html` | Self-contained split-pane Triage Console consuming the POST SSE stream. | UI ergonomics, trace inspection, governance badges. |

### 2.1 Change Coupling Matrix

| If you change | You must also update |
| :--- | :--- |
| A setting in `config.py` | `.env.example`, `docker-compose.yml` environment mapping, Section 3.2 |
| An SSE event name or field | `main.py`, `middleware.py`, `index.html` parser and renderer, Section 5.3 |
| A redaction pattern or IP rule | `middleware.py` canary fixtures, Section 4.3, Gate 4 |
| `schema.sql` | `state_store.py` writers, Gate 2 expected table list |
| Qdrant collection schema or embedding model | `knowledge_base.py` bootstrap validation, Dockerfile model pre-download step, Gate 5; a model with a different vector size needs a new `QDRANT_COLLECTION_NAME`, `docker compose down -v`, or a documented migration |
| A tool in `tools.py` | Read-only review (Section 4.6), tool limits in `agent.py`, system prompt tool descriptions, `citations` parser if output shape changes |
| `requirements.txt` | `Dockerfile` offline wheel cache step; re-verify APIs used by changed packages |

---

## 3. Docker Compose Topology and Configuration

### 3.1 Services

All images use pinned tags. Never use `latest`.

- **`postgres`:** `postgres:17` (no pgvector image). Named volume. Health check: `pg_isready -U $POSTGRES_USER -d $POSTGRES_DB`.
- **`qdrant`:** `qdrant/qdrant`, pinned tag. REST `6333`, gRPC `6334`, internal network only. Named volume on `/qdrant/storage`. The image has no `curl` or `wget`; probe `/readyz` with bash TCP redirection:
  ```yaml
  healthcheck:
    test: ["CMD", "bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/6333 && printf 'GET /readyz HTTP/1.1\\r\\nHost: localhost\\r\\nConnection: close\\r\\n\\r\\n' >&3 && grep -q '200 OK' <&3"]
  ```
  When `QDRANT_API_KEY` is set, pass the same value to the service as `QDRANT__SERVICE__API_KEY`.
- **`neo4j` (profile `graph-rag`):** Official `neo4j` image, pinned tag, named data and logs volumes, Bolt/HTTP readiness check. Started only with `--profile graph-rag`.
- **`agent`:** Built from `Dockerfile`, port `8080`. `depends_on` `postgres` and `qdrant` with `condition: service_healthy`; `neo4j` with `condition: service_healthy` and `required: false`. Health check uses Python (no `curl` dependency): `python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"`, with a `start_period` long enough to cover table setup and seeding.

### 3.2 Environment Variables

| Variable | Required | Default / Example | Notes |
| :--- | :--- | :--- | :--- |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | Yes | placeholders | Configure the `postgres` container only; the agent reads `POSTGRES_DSN`. |
| `POSTGRES_DSN` | Yes | `postgresql://USER:PASS@postgres:5432/DB` | Host must be `postgres`, never `localhost`. |
| `QDRANT_URL` | Yes | `http://qdrant:6333` | Host must be `qdrant`. |
| `QDRANT_API_KEY` | No | unset | `SecretStr`. |
| `QDRANT_COLLECTION_NAME` | Yes | `incident_postmortems` | |
| `GRAPH_RAG_ENABLED` | No | `false` | When `true`, Neo4j variables become required and startup fails without them. |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | When graph RAG enabled | `bolt://neo4j:7687` | Password is `SecretStr`. |
| `OPENROUTER_API_KEY` | Yes in OpenRouter mode | none | `SecretStr`. Runtime injection only; never in image layers. |
| `OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api/v1` | |
| `OPENROUTER_DATA_COLLECTION` | No | `deny` | Sent as `provider.data_collection`. |
| `OPENROUTER_REQUIRE_ZDR` | No | `false` | Sent as `provider.zdr`; `true` in strict enterprise environments. |
| `LLM_MODEL_NAME` | Yes | `qwen/qwen3-32b` | Must support tool calling. |
| `EMBEDDING_MODEL_NAME` | Yes | `BAAI/bge-small-en-v1.5` | FastEmbed dense model. Also the Docker build arg; build and runtime values must match. Vector size is derived from the model. |
| `FASTEMBED_CACHE_DIR` | No | `/opt/fastembed_cache` | Set in the Dockerfile; baked model cache. |
| `FASTEMBED_LOCAL_FILES_ONLY` | No | `true` | Load models from the cache only; startup fails if the model was not baked. |
| `LLM_BASE_URL` | No | unset | Air-gapped chat override (vLLM, llama.cpp). |
| `LLM_API_KEY` | No | unset | Key for an air-gapped server; falls back to `OPENROUTER_API_KEY` when unset. `SecretStr`. |
| `MAX_ALERT_CHARS` | No | `20000` | Ingress size ceiling; larger requests return `413`. |
| `MAX_TOOL_OUTPUT_CHARS` | No | `12000` | Head/tail truncation threshold per tool output. |
| `MODEL_CALL_RUN_LIMIT` | No | `15` | `ModelCallLimitMiddleware` run limit. |
| `TOOL_CALL_RUN_LIMIT` | No | `20` | `ToolCallLimitMiddleware` run limit. |
| `SUMMARIZATION_TRIGGER_TOKENS` | No | `16000` | Approximate thread size that triggers summarization. |
| `SUMMARIZATION_KEEP_TOKENS` | No | `6000` | Approximate recent context kept verbatim; must be lower than the trigger. |
| `MAX_FINDING_CHARS` | No | `2000` | Per-field budget for findings written to memory. |
| `LANGGRAPH_STRICT_MSGPACK` | Yes | `true` | Restricts checkpoint deserialization to safe types. Custom state types must be registered explicitly via `allowed_msgpack_modules`. |

### 3.3 Configuration Rules

- `config.py` is the only module that reads environment variables. All other modules import the settings object.
- Never hardcode credentials, URLs, or model slugs in source files, the Dockerfile, or `docker-compose.yml`.
- **Base URL precedence:** effective LLM URL is `LLM_BASE_URL` if set, otherwise `OPENROUTER_BASE_URL`. OpenRouter-specific request fields (`provider` object) are sent only when the effective host is `openrouter.ai`.
- **Fail fast at startup** with a clear, secret-free error on: missing required variables, `localhost` hosts in container DSNs/URLs, or Neo4j variables missing while `GRAPH_RAG_ENABLED=true`.
- `SecretStr` values must never appear in logs, `repr`, exception messages, or SSE payloads.

---

## 4. Non-Negotiable Invariants

Violating any invariant is a defect and must be rejected during self-review.

### 4.1 Storage Boundary

- **PostgreSQL** holds only: LangGraph checkpoint tables (`AsyncPostgresSaver`), store tables (`AsyncPostgresStore`, long-term findings memory under namespace `("incident_findings", <service_name>)`), and `redaction_audit_log`.
- Initialize `AsyncPostgresStore` **without an `index` configuration**. Index configuration enables semantic store search, which requires pgvector and violates this boundary.
- **Qdrant / Neo4j** hold only RAG knowledge: post-mortem vectors and payloads, and service-dependency/entity graphs.
- Never store checkpoints, raw transcripts, chat history, or audit records in Qdrant or Neo4j. Never store RAG corpora in PostgreSQL.
- Connection pool for LangGraph: `psycopg_pool.AsyncConnectionPool` with `autocommit=True`, `row_factory=dict_row`, and `prepare_threshold=0`, opened in the FastAPI lifespan and closed on shutdown. Call `setup()` on both saver and store at startup.

### 4.2 Agent Runtime (LangChain v1)

- Build the agent only with `create_agent` from `langchain.agents`. Enforce runtime policy only through `AgentMiddleware` subclasses or `langchain.agents.middleware` decorators. `AgentExecutor` and `create_react_agent` are prohibited.
- The agent runs via `astream`; every custom middleware hook must be async (`abefore_model`, `awrap_tool_call`, and so on).
- **Middleware order** in `agent.py`: `IncidentGovernanceMiddleware` first (outermost `wrap_tool_call`, so every executed tool output passes through redaction; the limit-exceeded messages `ToolCallLimitMiddleware` injects are fixed library text), then `ModelCallLimitMiddleware(run_limit=MODEL_CALL_RUN_LIMIT)`, then `ToolCallLimitMiddleware(run_limit=TOOL_CALL_RUN_LIMIT)`, then `IncidentSummarizationMiddleware` last, so limit checks can end a run before a summary call is made.
- **Summarization:** the summary replaces older messages in state; it is redacted and audited before it enters state, and the summary model call is never streamed as tokens.
- Pass an explicit `recursion_limit` in the run config as a backstop.
- Middleware must not mutate instance attributes across invocations; per-run counters live in graph state.

### 4.3 Governance and Redaction

Governance is enforced in application code only. System prompts may shape investigation format, never security behavior.

- **Single engine:** All redaction logic lives in `middleware.py`. `main.py` calls the same redaction function on `alert_text` **before** invoking the graph, because LangGraph checkpoints the run input before any middleware executes. Tool outputs are redacted in `awrap_tool_call` before the `ToolMessage` enters state.
- **Must redact:** PEM private keys, JWTs, `Bearer` and `Basic` authorization values, passwords in connection URIs, AWS access keys and secret keys, API keys with known prefixes (for example `sk-or-`, `sk-`, `ghp_`, `glpat-`), generic secret key-value pairs (`password=`, `token=`, `api_key=`, `secret=`), email addresses, and public IPv4/IPv6 addresses.
- **Must preserve:** RFC1918 (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), loopback (`127.0.0.0/8`, `::1`), link-local (`169.254.0.0/16`, `fe80::/10`), and IPv6 ULA (`fc00::/7`). This keeps Docker bridge and internal service topology traceable.
- **IP classification** uses Python's `ipaddress` module on regex candidates, not regex-encoded ranges. Invalid candidates (for example version strings like `1.2.3.4.5`) are left unchanged.
- **Placeholders** are typed (`[REDACTED:JWT]`, `[REDACTED:EMAIL]`, `[REDACTED:PUBLIC_IP]`) and must not themselves match any pattern. Redaction is idempotent.
- **Order:** redact first, then truncate. Truncating first can split a secret and defeat pattern matching.
- **Truncation:** outputs above `MAX_TOOL_OUTPUT_CHARS` keep a head and tail slice joined by `[TRUNCATED: N chars]`.
- **Audit:** every redaction or truncation event is written to `redaction_audit_log` (thread ID, stage `ingress`, `tool_output`, `summary`, or `memory_write`, tool name, per-type counts, truncated flag, original and final lengths, timestamp) and emitted as a `governance_redaction` SSE event via the LangGraph custom stream writer. Never persist or emit raw matched values or reversible hashes of them.
- **Fail closed:** if an audit write fails, abort the run and emit an `error` event. Never continue silently.

### 4.4 Knowledge Base and Retrieval

- Collection `incident_postmortems` defines a named `dense` vector (`Distance.COSINE`, size of the `EMBEDDING_MODEL_NAME` model) and a named `sparse` vector with `modifier=IDF`, plus keyword payload indexes on `service_name` and `severity`.
- **Embeddings** are computed locally with FastEmbed, off the event loop (`asyncio.to_thread`): the dense model from `EMBEDDING_MODEL_NAME` and the sparse `Qdrant/bm25` model, at both upsert and query time. Models are baked into the image at build time and loaded with `local_files_only`. BM25 uses English stemming and stopwords.
- **Bootstrap:** if the collection exists, validate its vector config against settings and fail fast on mismatch. Never delete or recreate a collection automatically.
- **Seeding:** point IDs are `uuid5` of a fixed namespace and `incident_id`, so restarts upsert in place and never duplicate.
- **Retrieval:** Universal Query API with `prefetch` over the dense and sparse legs fused by `Fusion.RRF`. When a `service_name` or `severity` filter is supplied, apply the same typed `Filter` to every prefetch leg.
- RRF scores are rank-derived and not comparable across queries. Present them as ordering only, never as confidence.
- **Dimension check:** raise an explicit error when any embedding length differs from the model's declared size. Never pad or truncate.

### 4.5 Model Routing

- OpenRouter LLM requests include `provider: {require_parameters: true, data_collection: OPENROUTER_DATA_COLLECTION, zdr: OPENROUTER_REQUIRE_ZDR}` so tool-calling requests never route to providers that ignore tool parameters.
- LLM HTTP calls use the client's bounded retries and an explicit timeout.

### 4.6 Tool Surface

- Every forensic tool in `tools.py` is read-only and idempotent: same inputs, same outputs, no side effects on any external system.
- The findings-memory tools write only to the agent's own `AsyncPostgresStore`. `record_incident_finding` is idempotent per (thread, service): it overwrites one deterministic key. Values are redacted and budgeted, and any redaction is audited (stage `memory_write`) before the write. Recalled findings are labelled as unverified hypotheses.
- Tools accept typed, validated arguments (Pydantic or typed signatures) and return structured, serializable output.
- Any capability that could mutate external state belongs in a separate module behind human-in-the-loop approval, and requires explicit approval to add.

### 4.7 Frontend

- `index.html` makes zero external requests: no CDN scripts, stylesheets, fonts, or images.
- Browser `EventSource` cannot send POST requests. The console consumes the stream with `fetch` and a `ReadableStream` SSE parser that handles events split across chunks.
- All event data is inserted as text (`textContent`), never as `innerHTML`.

### 4.8 Container Hygiene

- The `agent` process runs as a non-root user with a fixed UID.
- PostgreSQL, Qdrant, and Neo4j data live on named volumes.
- Container startup never installs packages or downloads models. All dependencies and caches are resolved at build time.
- `.env` is never copied into the image; secrets arrive at runtime through `env_file` or Compose secrets.

---

## 5. API and Streaming Contracts

Any backend change to endpoints or events must keep `index.html` synchronized in the same change.

### 5.1 Endpoints

- **GET `/`:** Serves `index.html`.
- **GET `/healthz`:** Returns `200` only when the PostgreSQL pool answers a query, Qdrant is reachable, and the collection exists (plus Neo4j when graph RAG is enabled). Otherwise `503` with a secret-free reason.
- **POST `/api/v1/triage/stream`:** Body `{thread_id, alert_text}`. `thread_id` must match `^[A-Za-z0-9_-]{1,64}$` (`422` otherwise); `alert_text` above `MAX_ALERT_CHARS` returns `413`. A second concurrent run on the same `thread_id` returns `409`. Returns an sse-starlette `EventSourceResponse`. On client disconnect, cancel the agent run; leave no orphaned tasks.
- **GET `/api/v1/threads/{thread_id}/history`:** Reads checkpoints from PostgreSQL and returns turn summaries ordered oldest to newest. Unknown thread returns `404`.
- **GET `/api/v1/services/{service_name}/findings`:** Returns stored findings for a service, newest first. `service_name` must match `^[a-z0-9][a-z0-9-]{0,63}$` (`422` otherwise); `limit` 1-50.

### 5.2 Wire Format

- Each message sets the SSE `event:` field to the event name and `data:` to a single-line JSON object.
- All payloads are post-redaction. This includes `tool_start.args` and `tool_end.output_preview`.
- Fields may be added; existing fields may not be renamed or removed without updating `index.html` in the same change.
- Exactly one terminal event (`done` or `error`) is emitted, and it is the last event. Every `tool_end` follows the `tool_start` with the same `tool_call_id`.

### 5.3 Event Schema

| Event | Source | Required Fields |
| :--- | :--- | :--- |
| `token` | `messages` stream mode | `text` |
| `tool_start` | `updates` stream mode (AI message tool calls) | `tool_call_id`, `tool_name`, `args` |
| `tool_end` | `updates` stream mode (tool messages) | `tool_call_id`, `tool_name`, `output_preview` |
| `citations` | Post-mortem tool output parser | `matches[]`: `incident_id`, `severity`, `rrf_score`, `root_cause`, `remediation` |
| `governance_redaction` | `custom` stream mode (middleware and memory-tool writer) | `type`, `stage` (`ingress`, `tool_output`, `summary`, `memory_write`), `tool_name`, `redaction_counts`, `truncated` |
| `context_summarized` | `custom` stream mode (summarization middleware) | `summarized_messages`, `kept_messages` |
| `done` | Stream terminator | `thread_id` |
| `error` | Exception handler | `message` (generic and redacted; no stack traces) |

---

## 6. Engineering and Style Standards

- **Typing:** Explicit Python 3.12+ annotations on every function, parameter, and return value. `Any` only where a framework base signature requires it.
- **Async purity:** Async clients throughout (`psycopg` async pool, `AsyncQdrantClient`, async Neo4j driver, `httpx.AsyncClient`). No blocking I/O in routes, middleware, or tools. Shared clients are created once in the lifespan and closed on shutdown.
- **Query security:** Parameterized placeholders for all SQL and Cypher. Typed Qdrant `Filter` / `FieldCondition` models for metadata filtering. Never interpolate user or tool input into query strings.
- **Logging:** Structured logs with thread ID and event type. Never log raw alert text, raw tool output, or secrets; log lengths and redaction counts instead.
- **Completeness:** No placeholder comments, stubbed handlers, `TODO`s, or omitted error paths.
- **Formatting:** No emojis in code, logs, UI text, comments, or documentation.

---

## 7. Verification Gates

Run every gate inside the Docker Compose lifecycle before declaring a change complete. Use canary values (a fake JWT, a fake `sk-or-` key, a fake email, a public IP such as `203.0.113.10`, and an internal IP such as `172.18.0.5`) in test alerts and fixtures so leaks are searchable.

1. **Cold start:** `docker compose down -v && docker compose up --build -d`. `docker compose ps` shows `postgres` and `qdrant` healthy before `agent` starts. Agent logs show table setup, collection creation, and seeding. `curl -fsS http://localhost:8080/healthz` returns `200`.
2. **Storage separation:** `\dt` in `postgres` lists only `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`, `store`, `store_migrations`, and `redaction_audit_log`. `SELECT extname FROM pg_extension;` returns only `plpgsql`. The Qdrant point count for `incident_postmortems` equals the number of seed fixtures.
3. **Persistence:** Run a triage request, then `docker compose restart agent`. The history endpoint returns the same checkpoints, and the Qdrant point count is unchanged.
4. **Redaction boundary:** Send an alert containing all canaries. Public canaries are masked in the SSE stream, in checkpoints (`pg_dump` grep returns nothing), and in tool outputs; the internal IP remains intact. A tool output above `MAX_TOOL_OUTPUT_CHARS` shows the truncation marker. `redaction_audit_log` contains matching rows with counts and no raw values.
5. **Hybrid retrieval:** RRF queries return ranked matches with and without a `service_name` filter. A filtered query returns only matching services. An embedding of the wrong length raises the dimension error.
6. **Guardrail limits:** A run forced past `MODEL_CALL_RUN_LIMIT` or `TOOL_CALL_RUN_LIMIT` stops cleanly with a terminal event and no unhandled exception.
7. **Streaming parity:** Every event type in Section 5.3 renders in `index.html` with no console errors, no JSON parse errors, and no external network requests (check the browser network panel).
8. **Secret and log hygiene:** `docker history --no-trunc` on the agent image and `docker compose logs` contain no canary values, no `OPENROUTER_API_KEY` value, and no database passwords. `docker run --rm --entrypoint id <agent-image>` reports a non-zero UID.

---

## 8. Explicit Prohibitions

Quick-scan list; each item is defined in the section noted.

- No pgvector, no `AsyncPostgresStore` index config, no RAG data in PostgreSQL (4.1).
- No checkpoints, transcripts, or audit logs in Qdrant or Neo4j (4.1).
- No `AgentExecutor` or `create_react_agent` (4.2).
- No removal, bypass, or downgrade of `IncidentGovernanceMiddleware`, `ModelCallLimitMiddleware`, or `ToolCallLimitMiddleware` (4.2).
- No security enforcement through prompts (4.3).
- No automatic deletion or recreation of the Qdrant collection (4.4).
- No mutating tools or write access to target systems (4.6).
- No external CDN, font, or script references in `index.html` (4.7).
- No root process, no runtime package installs or model downloads, no `.env` in the image (4.8).
- No `localhost` in `POSTGRES_DSN`, `QDRANT_URL`, or `NEO4J_URI` for the `agent` service (3.3).
- No real keys in `.env.example` or `docker-compose.yml` (3.3).
- No directory hierarchy or new top-level files without explicit approval (2).

---

## 9. Definition of Done

A change is complete only when all of the following hold:

1. Every file in the Change Coupling Matrix row for the change is updated.
2. All eight gates in Section 7 pass, or any gate that could not be run (for example, Docker unavailable) is named explicitly with the reason. Never report an unrun gate as passed.
3. Self-review confirms no invariant in Section 4 is violated.
4. The completion report lists: files changed, gates run with results, any new configuration variables, and any library API verified against documentation during the change.