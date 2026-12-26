# Agent Service — Statistiloto

Python LangGraph agent worker with hierarchical multi-agent orchestration (Option C).

## Architecture

- **Supervisor graph** routes by tier + intent to three worker subgraphs:
  - `nl_assistant` — NL lottery assistant (free/paid/admin)
  - `analyst` — multi-step analysis with tool calling + HITL on write tools (paid/admin)
  - `admin_ops` — admin operations with HITL on write tools (admin only)
- **Single global LLM** for all tiers — Ollama in dev, configurable at runtime by admin
- **Admin is the owner/developer super-user**, NOT a paid tier — no budget limit, sees all users' data
- **RAG** with pgvector — role-scoped corpora, per-tenant `user_data` filtering (admin bypasses user_sub filter)
- **HITL** triggers automatically on ANY write tool call (save_numbers, trigger_scraper, edit_file) — not configurable per tier, not based on confidence
- **Token metering** — every LLM call logged to `agent.token_usage`; only admin can read token consumption
- **Recursion limit** — per-tier cap on graph super-steps (free=6, paid=25, admin=50) wired into `graph.invoke()`
- **gRPC** to Go lottery-stats-server via generated stubs from `proto/lottery.proto`
- **Chat sessions** — `app/sessions.py` indexes conversations in `agent.chat_sessions` (title, preview, timestamps) and reconstructs full history from the LangGraph checkpointer. Tier-based retention: free=1, paid=15, admin=unlimited; oldest sessions pruned automatically. Sessions can be soft-archived via `POST /sessions/archive` (sets `archived_at`, deletes checkpointer state) — archived sessions disappear from the active list but remain for admin audit via `GET /sessions/archived`.
- **UI context** — the supervisor accepts an optional structured `context` dict (page, selected numbers, groupSize, etc.) from the BFF `/chat` request, forwarded to workers for grounding.
- **Shared prompts** — `app/prompt_builder.py` centralizes domain-knowledge and language-rule constants used by all three worker subgraphs.
- **Docs RAG ingestion** — `app/rag/ingest.py` loads markdown from `app/rag/docs_source/` into the `docs` corpus with content-hash dedup; triggered by `POST /reindex` (admin).
- **Redis streaming** — `POST /chat/stream` appends events to the Redis Stream `agent:stream:{thread_id}:{run_id}` (replayable via `XREAD`) and returns `{thread_id, channel}`; falls back to inline SSE when Redis is unavailable. Event names are `progress`, `token`, `heartbeat`, `paused`, `done`, `error`; every run ends with exactly one terminal event. `/approve/stream` streams the resumed HITL run over the same contract.
- **Multi-request detection** — `app/graphs/supervisor.py` splits messages on EN/HE conjunctions; when multiple operations are detected it asks the user to pick one. Generate-then-save is exempted.
- **Save origin** — `app/save_origin.py` defines the wallet's three category keys and decides a save's category from where its numbers came from (generated form, statistics/analysis group, or the user's own). The conversation state keeps the last number results shown, so "save the second form" resolves without the LLM; `tool_executor` refuses any other category.
- **Language-neutral message inheritance** — `app/normalizer.py` detects language-neutral messages (only digits/whitespace/punctuation, e.g. a bare "1" answering a clarification) and inherits the language from the prior conversation turn when available, so downstream prompts/responses stay consistent. Provenance is set to `"conversation"` when inherited, `"message"` otherwise.
- **Domain registry** — `app/domain_registry.py` provides deterministic explanations for domain terms (hot/cold, group sizes, `probability`, `lucky_numbers`, `saved_numbers`, `luck`). The supervisor's `direct_domain` route serves these without an LLM call for `domain_explanation` and question-form `ambiguous` messages.
- **Tool error propagation** — `app/tools/__init__.py` defines `ToolError` for clean exception typing from tools.
- **Admin command keyword map** — `app/rag/admin_commands.yaml` maps keyword phrases to admin tools (`read_token_usage`, `query_audit_log`, `search_web`, `list_db_tables`, `query_db`, etc.) for the `admin_ops` guard.

## Auth (FastAPI dependencies)

All endpoints use FastAPI `Depends()` for JWT validation — no manual try/except boilerplate.

- `get_current_user(authorization: str = Header(...)) -> TokenClaims` — validates JWT, returns claims. Raises `HTTPException(401)` on invalid/expired token.
- `require_admin_user(claims: TokenClaims = Depends(get_current_user)) -> TokenClaims` — wraps `get_current_user`, raises `HTTPException(403)` when `tier != "admin"`.
- User endpoints: `claims: TokenClaims = Depends(get_current_user)` — 401 on bad token.
- Admin endpoints: `claims: TokenClaims = Depends(require_admin_user)` — 401 on bad token, 403 on non-admin tier.
- Both helpers are in `app/security.py`. Endpoint signatures in `app/main.py` declare the dependency; FastAPI handles the rest.

## Tool classification (HITL gating)

Write tools (require human approval before executing):

- `save_numbers` — POST to Java BFF, writes saved numbers to DB
- `trigger_scraper` — triggers Go scraper, writes lottery draw data

Read-only tools (execute without HITL):

- `generate_form` — Go gRPC, computes forms
- `get_statistics` — Go gRPC, reads statistics
- `analyze` — Go gRPC, reads historical matches
- `get_latest_draw` — Go gRPC, reads the newest draw
- `list_saved_numbers` — Java BFF GET, reads saved numbers
- `query_audit_log` — DB SELECT, reads audit log
- `read_token_usage` — DB SELECT, reads token stats
- `search_web` — DuckDuckGo web search (admin only)
- `read_code` — read a file from the agent's own source tree (admin only)
- `list_files` — list files under a directory (admin only)
- `list_db_tables` — list tables and columns in a DB schema (admin only)
- `query_db` — read-only SQL SELECT against any schema (admin only)

Classification is in `app/tools/registry.py` — `WRITE_TOOLS` and `READ_TOOLS` frozensets. Admin-specific tool dispatch is additionally driven by keyword mappings in `app/rag/admin_commands.yaml`.

## Tier capabilities

| Capability | Free | Paid | Admin (owner) |
|---|---|---|---|
| Workers | nl_assistant only | nl_assistant, analyst | all three |
| RAG corpora | docs | docs, lottery_history | docs, lottery_history, user_data (all users), ops_logs |
| Write tools | none | save_numbers | save_numbers, trigger_scraper, edit_file |
| Read tools | generate_form, get_statistics, analyze, get_latest_draw | + list_saved_numbers | + query_audit_log, read_token_usage, search_web, read_code, list_files, list_db_tables, query_db |
| HITL | never (no write tools) | on save_numbers | on save_numbers, trigger_scraper, edit_file |
| Daily budget | $0 (no limit) | $5.00 | $0 (no limit — owner) |
| Recursion limit | 6 | 25 | 50 |

## Development

### Prerequisites

- Python 3.12+ (use `uv` for venv management)
- Docker + Docker Compose (for pgvector DB)

### Setup

```bash
make install          # create venv + install deps
make proto            # generate gRPC stubs from shared proto
```

### Run dev stack

```bash
make dev              # docker-compose-dev.yml: pgvector DB + Ollama + agent
```

### Tests

Integration tests use a real pgvector PostgreSQL (from docker-compose-dev.yml)
with a mock LLM (FakeListChatModel), mock embeddings, and mock tool clients.
The DB must be running:

```bash
docker compose -f docker-compose-dev.yml up -d db
make test             # all tests (unit + integration)
make test-unit        # unit tests only (no DB needed)
make test-integration # integration tests only (needs DB)
```

### Key environment variables

- `LLM_PROVIDER` — ollama | gemini (default: ollama)
- `LLM_MOCK` — true to use FakeListChatModel for tests
- `OLLAMA_BASE_URL` — Ollama API URL
- `OLLAMA_MODEL` — Ollama model name
- `DB_URI` — PostgreSQL connection string
- `JWT_VERIFY` — false to skip JWT signature verification (dev/test)
- `LOTTERY_GRPC_HOST` — Go lottery service host (empty = tools return empty)
- `BFF_BASE_URL` — Java BFF base URL (empty = saved_numbers tools return empty)
- `REDIS_URL` — Optional Redis URL; enables the Redis Streams relay for `/chat/stream` (falls back to inline SSE if unset)
- `ALLOWED_ISSUERS` — Optional comma-separated list of trusted JWT `iss` values (empty = issuer not checked; signature + audience always verified)
- `AGENT_CODE_ROOT` — Root for `read_code`/`list_files`/`edit_file` (default `/app`). Edits only persist when the code root is a mounted volume — the dev compose mounts `./app:/app/app`; the prod image has no mount, so `edit_file` changes are ephemeral there.

### Test conventions

- Unit tests: `tests/unit/` — no DB, no external services
- Integration tests: `tests/integration/` — real pgvector DB, mock LLM + mock tools
- Mock LLM is injected via `set_llm_store()` in conftest.py
- Mock embeddings injected via `set_embeddings_model()` in conftest.py
- Mock tool clients (lottery gRPC + saved_numbers) injected via `set_mock_client()` in conftest.py
- JWT tokens created via `create_test_jwt(sub=..., tier=...)` in `app/security.py`
