# Requirements — Statistiloto Agent

## Functional Requirements

### Chat (SSE)

- **FR-1**: The agent shall expose `POST /chat` accepting `{session_id, message, intent, context, config_id, lang}` and returning either a `{response, thread_id}` JSON body or a `{paused: true, thread_id}` body when HITL is triggered. `config_id` optionally overrides the active LLM with a stored config for this request only. `lang` optionally hints the response language (`he`/`en`). `POST /chat` does NOT stream; it returns a single JSON response.
- **FR-1a**: The agent shall expose `POST /chat/stream` with the same request shape. When Redis is available it shall return a JSON body `{thread_id, channel}` where `channel` is `agent:stream:{thread_id}`, and publish incremental events to that channel. When Redis is unavailable it shall fall back to inline SSE (`text/event-stream`). Event names shall be `progress`, `paused`, `done`, and `error`, and each event payload shall use the JSON field `event` (not `type`) to carry the event name.
- **FR-2**: Every chat request shall be authenticated via a JWT Bearer token in the `Authorization` header.
- **FR-3**: The agent shall persist conversation state per `thread_id` (`{user_sub}:{session_id}`) using a PostgresSaver checkpointer, enabling multi-turn memory within a session.
- **FR-4**: The agent shall apply a per-tier recursion limit to `graph.invoke()` to cap graph super-steps and prevent infinite loops.

### Human-in-the-Loop (HITL)

- **FR-10**: The agent shall automatically interrupt (`interrupt()`) when ANY write tool is called, regardless of tier or confidence.
- **FR-11**: On interrupt, the agent shall return `{paused: true, thread_id}` (HTTP 200) so the UI can present an approval dialog.
- **FR-12**: The agent shall expose `POST /approve` accepting `{session_id, approved, edited}` to resume a paused thread via `Command(resume={approved, edited})`. `edited` replaces the arguments of the paused tool, so only an admin may send it: a non-empty `edited` from any other caller is refused with 403 on `/approve` and `/approve/stream`, by the tier in the verified token, before the graph resumes, and the action stays paused. An edit never executes the tool: JSON arguments are taken as they are, and words are sent to the LLM word for word with the pending tool and its arguments (one metered call) to get new arguments for the same tool. The thread then pauses again with the new arguments, and `/approve` answers `{paused: true, action}` like `/chat`. Only the arguments can change. When the edit cannot be applied or fails a check (1-37, wallet category), the arguments stay and the action carries a `note` that says why, in the user's language. When the numbers of a save change, its category is set again from where the numbers came from.
- **FR-13**: HITL is NOT configurable per tier — it always triggers on write tools. Free tier never sees HITL because free tier has no write tools.

### Multi-request detection

- **FR-14**: If a single user message contains multiple distinct operations (detected by splitting on English and Hebrew conjunctions), the supervisor shall respond with `direct_multi_request` asking the user to choose one operation, and shall not proceed with tool execution or LLM planning.
- **FR-15**: The multi-request detection shall exempt the generate-then-save workflow (messages containing both a generate/form request and a save request), treating it as a single operation.

### RAG (Retrieval-Augmented Generation)

- **FR-20**: The agent shall use pgvector for vector similarity search (cosine distance `<=>`) over the `agent.embeddings` table.
- **FR-21**: RAG retrieval shall be role-scoped — only corpora allowed for the user's tier are searched.
- **FR-22**: The `user_data` corpus shall ALWAYS be filtered by `user_sub` from the JWT — never trusted to the LLM to self-scope.
- **FR-23**: Admin (owner) shall bypass the `user_sub` filter on `user_data` and see all users' data for support/debugging.
- **FR-24**: Embeddings shall use Ollama `nomic-embed-text` by default, with an injection point for mock embeddings in tests.

### Admin Operations

- **FR-30**: Admin shall be able to read the current global LLM config via `GET /llm-config` (any authenticated user can read).
- **FR-31**: Admin shall be able to update the global LLM config via `PUT /llm-config` (admin only) — provider, model, base_url, api_key, request_timeout_seconds.
- **FR-32**: LLM config updates shall be hot-reloaded — no restart needed. The config store poller refreshes every ~10s, and `PUT /llm-config` forces an immediate refresh.
- **FR-33**: Admin shall be able to trigger the Go scraper (`trigger_scraper` write tool, requires HITL).
- **FR-34**: Admin shall be able to read the audit log via `GET /audit-log` (optional `limit` query param, default 50).
- **FR-35**: Admin shall be able to read token usage stats via `GET /token-usage`.
- **FR-36**: The agent shall expose `GET /sessions` (any authenticated user) to list the caller's chat sessions (newest first) with the tier's session limit, `GET /sessions/{session_id}` to load a session's full message history from the checkpointer, `DELETE /sessions/{session_id}` to delete one session, and `DELETE /sessions` to delete all of the caller's sessions.
- **FR-37**: Chat sessions shall be indexed in `agent.chat_sessions` (title, preview, timestamps); full message history is reconstructed from the LangGraph checkpointer state — messages are never duplicated in `chat_sessions`.
- **FR-38**: Tier-based session retention limits shall be enforced: free=1, paid=15, admin=unlimited. When a user exceeds their limit, the oldest sessions (by `updated_at`) are pruned automatically — both the `chat_sessions` row and the checkpointer state for that thread are deleted.
- **FR-39**: The agent shall expose `GET /llm-configs` (admin only) to list all stored LLM configurations and `POST /llm-configs` (admin only) to create a new stored configuration.
- **FR-40**: The agent shall expose `PUT /llm-configs/{config_id}/activate` (admin only) to activate a stored configuration, `POST /llm-configs/{config_id}/test` (admin only) to smoke-test a stored configuration, and `DELETE /llm-configs/{config_id}` (admin only) to delete a stored configuration.
- **FR-41**: The agent shall expose `GET /llm-models?provider=...` (admin only) to list models available from a given provider. Ollama is queried live via its `/api/tags` endpoint; Anthropic is queried live via its `GET /v1/models` endpoint with a stored Anthropic API key, and returns a static list when no key is stored or the call fails; Gemini and OpenAI return static model lists.
- **FR-42**: The agent shall expose `POST /reindex` (admin only) to rebuild the `docs` RAG corpus by ingesting markdown from `app/rag/docs_source/` into `agent.embeddings` with content-hash dedup (unchanged chunks are skipped).
- **FR-43**: The supervisor shall accept an optional structured `context` dict (page, selected numbers, groupSize, etc.) from the `/chat` request and forward it to worker subgraphs for grounding.
- **FR-44**: The agent shall expose `PUT /llm-configs/{config_id}` (admin only) to update a stored LLM configuration (name, provider, model, base_url, api_key, request_timeout_seconds).
- **FR-45**: The agent shall expose `GET /free-llm` (admin only) to read the free-tier LLM toggle (whether free-tier users receive LLM responses or a canned response) and `PUT /free-llm` (admin only) to set the toggle (`{ "enabled": true }`). The toggle defaults to disabled (free users get canned responses) and can be overridden at boot via the `FREE_LLM_ENABLED` env var.
- **FR-46**: The `GET /llm-models` endpoint shall accept an optional `base_url` query param to list models from a non-default provider endpoint (e.g., a remote Ollama instance).
- **FR-47**: The `/chat` endpoint shall accept an optional `config_id` to override the active LLM with a stored configuration for that request only (admin testing), and an optional `lang` hint (`he`/`en`) forwarded to worker subgraphs.
- **FR-48**: The agent shall expose `POST /sessions/archive` (any authenticated user) to soft-archive all of the caller's chat sessions. This sets `archived_at = now()` on all matching `agent.chat_sessions` rows and deletes the LangGraph checkpointer state for each thread. Archived sessions disappear from the active session list but remain for admin audit. Returns the count of archived sessions. Used on account deletion.
- **FR-49**: The agent shall expose `GET /sessions/archived` (admin only) to list archived chat sessions across all users, ordered newest first by `archived_at`. Used for admin audit of soft-archived accounts.
- **FR-50**: The `agent.chat_sessions` table shall have an `archived_at` TIMESTAMPTZ column (nullable). Active session listing (`GET /sessions`) SHALL exclude rows where `archived_at IS NOT NULL`.
- **FR-51**: Language-neutral messages (only digits, whitespace, or punctuation — e.g. a bare "1" answering a clarification) shall inherit the language from the prior conversation turn when available, so downstream prompts and responses stay consistent. Provenance is set to `"conversation"` when inherited, `"message"` otherwise. Detected via `LATIN_LETTER_RE` and `_is_language_neutral` in `app/normalizer.py`.

## Tier Requirements

### Free Tier

- Workers: `nl_assistant` only
- RAG corpora: `docs`
- Write tools: none
- Read tools: `generate_form`, `get_statistics`, `analyze`, `get_latest_draw`
- HITL: never (no write tools available)
- Daily budget: $0 (no limit)
- Recursion limit: 6 super-steps

### Paid Tier

- Workers: `nl_assistant`, `analyst`
- RAG corpora: `docs`, `lottery_history`
- Write tools: `save_numbers` (requires HITL)
- Read tools: `generate_form`, `get_statistics`, `analyze`, `get_latest_draw`, `list_saved_numbers`
- HITL: on `save_numbers`
- Daily budget: $5.00
- Recursion limit: 25 super-steps

### Admin Tier (Owner/Developer)

- Workers: all three (`nl_assistant`, `analyst`, `admin_ops`)
- RAG corpora: `docs`, `lottery_history`, `user_data` (all users), `ops_logs`
- Write tools: `save_numbers`, `trigger_scraper`, `edit_file` (all require HITL)
- Read tools: all read tools including `query_audit_log`, `read_token_usage`, `search_web`, `read_code`, `list_files`, `list_db_tables`, `query_db`
- HITL: on `save_numbers`, `trigger_scraper`, `edit_file`
- Daily budget: $0 (no limit — owner)
- Recursion limit: 50 super-steps
- Saved sessions: unlimited
- Admin bypasses `user_data` RAG filter — sees all users' data

## Tool Requirements

- **TR-1**: All tools shall be classified as either `WRITE_TOOLS` or `READ_TOOLS` in `app/tools/registry.py` (frozensets).
- **TR-1a**: Tools shall raise `ToolError` (defined in `app/tools/__init__.py`) for clean exception typing; the supervisor and workers may catch it separately from auth or system errors.
- **TR-2**: `WRITE_TOOLS` (`save_numbers`, `trigger_scraper`, `edit_file`) shall require HITL approval before executing — the graph interrupts automatically.
- **TR-2a**: `save_numbers` shall save only in the wallet's three categories (`lucky`, `user-generated`, `group-calculated`), defined once in `app/save_origin.py`. The category is set by code from where the numbers came from, never by the LLM: numbers of a form the chat generated are `user-generated` and keep the form's strong number as `willBe`; a group from statistics or analysis is `group-calculated`; anything else is `lucky`, and the user calling them lucky numbers wins. Any other category is refused before the server is called.
- **TR-2b**: The conversation state shall remember the last 3 number results the chat showed (generated forms, statistics groups, analysis groups). A save request may point at them ("the second form", "the first pair", "these", "it"); when several fit and the user did not say which, the agent asks which one. A save whose numbers and category are known is planned without an LLM call; approval before the save is unchanged.
- **TR-2c**: A save whose numbers are outside 1-37 shall be refused with a clear sentence before the approval step. When a save request names several shown results ("the forms", "3 pairs", "the first and the third"), the agent shall ask which one; a count next to such a word is never saved as a lottery number. The approval request and the rejection reply for `save_numbers` shall be in the user's language and shall not name the tool.
- **TR-3**: `READ_TOOLS` (`generate_form`, `get_statistics`, `analyze`, `get_latest_draw`, `list_saved_numbers`, `query_audit_log`, `read_token_usage`, `search_web`, `read_code`, `list_files`, `list_db_tables`, `query_db`) shall execute without HITL.
- **TR-4**: Tool availability shall be gated by tier — the supervisor downgrades disallowed intents to `nl_assistant`.
- **TR-4a**: Admin tools in `admin_ops` shall be dispatched using keyword → tool mappings loaded from `app/rag/admin_commands.yaml`.
- **TR-5**: Tools shall gracefully degrade when backend services are unavailable (empty `LOTTERY_GRPC_HOST` → tools return empty; empty `BFF_BASE_URL` → saved_numbers tools return empty).

## LLM Requirements

- **LR-1**: There shall be a single global LLM for all tiers — no per-tier model selection.
- **LR-2**: Default provider shall be Ollama (`qwen3:8b`) for local development.
- **LR-3**: The LLM shall be configurable at runtime by admin via `PUT /llm-config` — provider, model, base_url, api_key, timeout.
- **LR-4**: LLM config changes shall hot-reload without restart via a poller (every ~10s) and immediate `force_refresh()` on update.
- **LR-5**: Supported providers: `ollama`, `gemini`, `mock` (for tests).
- **LR-6**: `LLM_MOCK=true` shall use `FakeListChatModel` for testing without a real LLM.
- **LR-7**: LLM request timeout shall be configurable via `LLM_REQUEST_TIMEOUT_SECONDS` (default 300s).
- **LR-8**: A free-tier LLM toggle (admin-controlled via `GET/PUT /free-llm`) shall gate whether free-tier users receive LLM responses or a canned response. When disabled (default), free-tier `/chat` requests return a canned message without calling the LLM. Boot default overridable via `FREE_LLM_ENABLED` env var.
- **LR-9**: A per-request LLM override (`config_id` on `/chat`) shall allow admin to test a stored configuration for a single request without changing the active config.

## RAG Requirements

- **RR-1**: The agent shall use pgvector (PostgreSQL extension) for vector storage and cosine similarity search.
- **RR-2**: Embeddings shall be stored in `agent.embeddings` table with columns: `content`, `metadata` (JSONB), `embedding` (vector), `corpus`.
- **RR-3**: Retrieval shall be role-scoped — only corpora allowed for the user's tier are searched.
- **RR-4**: Per-tenant `user_data` filtering: `metadata->>'user_sub' = JWT user_sub` — ALWAYS enforced for non-admin users.
- **RR-5**: Admin bypasses the `user_sub` filter on `user_data` — sees all users' data.
- **RR-6**: Default embedding model: `nomic-embed-text` (Ollama).
- **RR-7**: Default `top_k`: 6 results.

## Security Requirements

- **SR-1**: All endpoints (except `/healthz`) shall require a JWT Bearer token in the `Authorization` header.
- **SR-2**: JWT validation shall verify the signature against Keycloak JWKS (`RS256` algorithm) when `JWT_VERIFY=true`.
- **SR-3**: In dev/test mode (`JWT_VERIFY=false`), the agent shall decode the JWT without signature verification but still extract claims.
- **SR-4**: Tier shall be extracted from JWT claims with priority: explicit `tier` claim > group membership (`/admins`, `/paid`, `/users`) > realm roles > `free`.
- **SR-5**: Admin-only endpoints (`PUT /llm-config`, `GET /llm-configs`, `POST /llm-configs`, `PUT /llm-configs/{config_id}` (update), `PUT /llm-configs/{config_id}/activate`, `POST /llm-configs/{config_id}/test`, `DELETE /llm-configs/{config_id}`, `GET /llm-models`, `GET /free-llm`, `PUT /free-llm`, `GET /token-usage`, `GET /audit-log`, `POST /reindex`, `GET /sessions/archived`) shall require admin — `require_admin()` raises `JWTError` for non-admin tiers.
- **SR-6**: The raw JWT token shall be passed through to tools (e.g., `save_numbers` forwards it to the Java BFF for backend authorization).
- **SR-7**: An API key written to `agent.llm_config` shall never be stored in plain text. Plaintext keys are encrypted with AES-256-GCM (`enc:v1:` prefix) using `LLM_KEY_ENCRYPTION_KEY` from the environment; `env:VAR_NAME` references are stored as-is. Without `LLM_KEY_ENCRYPTION_KEY`, a write that carries a new plaintext key is rejected with HTTP 400. Keys stored in plain text before this rule are encrypted at startup once the variable is set. Read endpoints return only the mask `********`.

## Metering Requirements

- **MR-1**: Every LLM call shall be logged to `agent.token_usage` table with: `thread_id`, `user_sub`, `tier`, `provider`, `model`, `prompt_tokens`, `completion_tokens`, `cost_usd`, `ts`.
- **MR-2**: Token counts shall be extracted from LangChain `usage_metadata` (primary) or raw provider `response_metadata` (fallback: Ollama `prompt_eval_count`/`eval_count`).
- **MR-3**: Cost shall be estimated per provider: Ollama = $0 (local/free), Gemini ≈ $0.000075/1K prompt + $0.0003/1K completion.
- **MR-4**: Daily budget shall be enforced per user — `check_daily_budget()` sums `cost_usd` over the last 24 hours and compares to the tier's `daily_budget_usd`.
- **MR-4a**: `cost_usd` shall be computed from list prices: Anthropic models are priced per model (`_ANTHROPIC_PER_MTOK` in `app/metering.py`, from Anthropic's pricing page; Claude Haiku 5.5 uses its higher price for a prompt over 100,000 tokens). A model with no known price shall be recorded with `cost_usd = NULL` and reported as `null` by `GET /token-usage`, never as zero, with a log warning; such usage does not count toward the daily budget. `cost_usd` is stored as `NUMERIC(16,8)`. At startup the agent widens an older column and prices rows that were recorded as zero before a price existed.
- **MR-4b**: When the analyst runs a tool that has a fixed template (`save_numbers`, `list_saved_numbers`, `get_statistics`, `generate_form`, `analyze`, `simulate`, `get_latest_draw`), the answer shall be built from that template without an LLM call. The template names what the numbers are and puts each number group on its own line, which the chat UI draws as balls.
- **MR-4c**: Every route that retrieves documents shall pass them to the LLM as KNOWLEDGE: the NL assistant, the analyst planner and the admin planner. Every LLM prompt shall ask for plain text without Markdown and without internal names (tools, parameters, files). The `docs` corpus is written in the user's terms, without code names, and includes `what-statistiloto-does.md`, which describes the app's pages.
- **MR-5**: Budget check shall fail open (allow the request) if the DB query fails.
- **MR-6**: Only admin shall be able to read token consumption (`GET /token-usage`).

## Recursion Limits

| Tier | Recursion Limit | Rationale |
|---|---|---|
| Free | 6 | Simple NL assistant — minimal tool chaining |
| Paid | 25 | Multi-step analysis with RAG + tool calls |
| Admin | 50 | Full admin operations with complex workflows |

The recursion limit is wired into `graph.invoke()` via `config["recursion_limit"]` and caps the number of graph super-steps to prevent infinite loops.

## Testing Requirements

- **TR-1**: The test suite shall contain 70 tests total.
- **TR-2**: 34 unit tests (`tests/unit/`) shall run without a DB or any external services.
- **TR-3**: 36 integration tests (`tests/integration/`) shall run against a real pgvector PostgreSQL (from `docker-compose-dev.yml`).
- **TR-4**: Integration tests shall use a mock LLM (`FakeListChatModel`), mock embeddings, and mock tool clients — no real LLM or external service calls.
- **TR-5**: Mock LLM shall be injected via `set_llm_store()` in `conftest.py`.
- **TR-6**: Mock embeddings shall be injected via `set_embeddings_model()` in `conftest.py`.
- **TR-7**: Mock tool clients (lottery gRPC + saved_numbers) shall be injected via `set_mock_client()` in `conftest.py`.
- **TR-8**: Test JWT tokens shall be created via `create_test_jwt(sub=..., tier=...)` in `app/security.py` (HS256, not for production).
- **TR-9**: `make test` runs all tests; `make test-unit` runs unit only; `make test-integration` runs integration only (needs DB).
