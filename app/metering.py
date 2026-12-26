"""Token metering — wraps every LLM call and logs to agent.token_usage.

Also enforces per-user daily budgets.
"""

from __future__ import annotations

import functools
import logging
import re
import time

from app.config.settings import get_settings, get_tier_config
from app.llm.config_store import get_llm_store
from app.rag.store import get_pool

log = logging.getLogger(__name__)

# Cost per 1K tokens (USD) for providers priced per provider. Ollama is local/free.
# Gemini is one approximate flat rate (gemini-2.0-flash list price) for every
# Gemini model, charged whatever plan the API key is on.
_COST_PER_1K = {
    "ollama": {"prompt": 0.0, "completion": 0.0},
    "gemini": {"prompt": 0.000075, "completion": 0.0003},  # gemini-2.0-flash approx
    "mock": {"prompt": 0.0, "completion": 0.0},
}

# Anthropic list prices per million tokens (USD): (input, output).
# Source: https://platform.claude.com/docs/en/about-claude/pricing (read 2026-12-26).
# The agent does not use prompt caching, the Batch API, fast mode or US-only
# inference, so only the base input and output prices apply.
_ANTHROPIC_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-mythos-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-mythos-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-mythos-5": (10.0, 50.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-opus-4-5": (5.0, 25.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
}
# Claude Haiku 5.5 costs more for a request whose prompt is over 100,000 tokens.
_HAIKU_5_5_LONG_PROMPT_TOKENS = 100_000
_HAIKU_5_5_LONG_PER_MTOK = (0.50, 2.50)

_DATE_SUFFIX = re.compile(r"-\d{8}$")


def _anthropic_rates(model: str, prompt_tokens: int) -> tuple[float, float] | None:
    """Per-million-token (input, output) price of a Claude model, or None if unknown."""
    name = _DATE_SUFFIX.sub("", model or "")
    if name == "claude-haiku-5-5" and prompt_tokens > _HAIKU_5_5_LONG_PROMPT_TOKENS:
        return _HAIKU_5_5_LONG_PER_MTOK
    return _ANTHROPIC_PER_MTOK.get(name)


def _cost_usd(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """Cost of one LLM call in USD, or None when the model has no known price.

    None is stored as NULL: an unknown price must not look like a zero cost.
    """
    if provider == "anthropic":
        rates = _anthropic_rates(model, prompt_tokens)
        if rates is None:
            return None
        return (prompt_tokens * rates[0] + completion_tokens * rates[1]) / 1_000_000.0
    rates = _COST_PER_1K.get(provider)
    if rates is None:
        return None
    return (prompt_tokens / 1000.0 * rates["prompt"]) + (completion_tokens / 1000.0 * rates["completion"])


def ensure_cost_precision_and_reprice(pool) -> int:
    """Make ``agent.token_usage.cost_usd`` exact, and price rows recorded without a price.

    Run once at startup; safe to repeat. The column held 4 decimals, which
    rounds a small call to zero, and could not hold "unknown". Rows of a
    provider that had no price list were recorded as 0: they are repriced
    from their token counts, or set to NULL when the model has no known price.
    Returns the number of rows changed.
    """
    changed = 0
    with pool.connection() as conn:
        conn.execute("ALTER TABLE agent.token_usage ALTER COLUMN cost_usd TYPE NUMERIC(16,8)")
        conn.execute("ALTER TABLE agent.token_usage ALTER COLUMN cost_usd DROP NOT NULL")
        conn.execute("ALTER TABLE agent.token_usage ALTER COLUMN cost_usd DROP DEFAULT")
        rows = conn.execute(
            "SELECT id, provider, model, prompt_tokens, completion_tokens FROM agent.token_usage "
            "WHERE cost_usd = 0 AND (prompt_tokens > 0 OR completion_tokens > 0) "
            "AND provider NOT IN ('ollama', 'mock')"
        ).fetchall()
        for row_id, provider, model, prompt_tokens, completion_tokens in rows:
            cost = _cost_usd(provider, model, prompt_tokens, completion_tokens)
            if cost == 0:
                continue
            conn.execute("UPDATE agent.token_usage SET cost_usd = %s WHERE id = %s", (cost, row_id))
            changed += 1
    if changed:
        log.info("Repriced %d token usage row(s) that were recorded without a price", changed)
    return changed


def meter_llm(fn):
    """Decorator: wrap an LLM-calling node function to log token usage.

    The wrapped node function should include '_usage' (LangChain UsageMetadata
    dict with input_tokens/output_tokens) and optionally '_response_metadata'
    (raw provider metadata, e.g. Ollama's prompt_eval_count/eval_count) in
    its return dict so the decorator can extract token counts.
    """
    @functools.wraps(fn)
    def wrapper(state, *a, **kw):
        result = fn(state, *a, **kw)

        # Extract token usage from the node's return dict.
        # Node functions return a dict (LangGraph state update), not the
        # raw AIMessage, so we look for _usage / _response_metadata keys
        # that the node function populates from the LLM response.
        prompt_tokens = 0
        completion_tokens = 0

        if isinstance(result, dict):
            # Primary: LangChain normalized usage_metadata
            um = result.get("_usage")
            if um:
                prompt_tokens = um.get("input_tokens", 0)
                completion_tokens = um.get("output_tokens", 0)
            else:
                # Fallback: raw provider response_metadata
                # Ollama: prompt_eval_count (input), eval_count (output)
                rm = result.get("_response_metadata")
                if rm:
                    prompt_tokens = rm.get("prompt_eval_count", 0) or rm.get("input_tokens", 0)
                    completion_tokens = rm.get("eval_count", 0) or rm.get("output_tokens", 0)
        elif hasattr(result, "usage_metadata") and result.usage_metadata:
            # Direct AIMessage (not currently used, but kept for safety)
            prompt_tokens = result.usage_metadata.get("input_tokens", 0)
            completion_tokens = result.usage_metadata.get("output_tokens", 0)

        # Get provider/model from the global config store.
        cfg = get_llm_store().get_config()
        cost = _cost_usd(cfg.provider, cfg.model, prompt_tokens, completion_tokens)
        if cost is None and (prompt_tokens or completion_tokens):
            log.warning("No price is known for provider=%s model=%s: cost recorded as unknown, "
                        "and it does not count toward the daily budget", cfg.provider, cfg.model)

        user_sub = state.get("user_sub", "unknown")
        tier = state.get("tier", "free")
        session_id = state.get("session_id", "")
        thread_id = f"{user_sub}:{session_id}"

        try:
            pool = get_pool()
            with pool.connection() as conn:
                conn.execute(
                    """INSERT INTO agent.token_usage
                       (thread_id, user_sub, tier, provider, model,
                        prompt_tokens, completion_tokens, cost_usd, ts)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    (thread_id, user_sub, tier, cfg.provider, cfg.model,
                     prompt_tokens, completion_tokens, cost, time.time()),
                )
        except Exception as e:
            log.warning("Failed to log token usage: %s", e)

        # Strip the temporary metadata keys so they don't pollute LangGraph state.
        if isinstance(result, dict):
            result.pop("_usage", None)
            result.pop("_response_metadata", None)

        return result

    return wrapper


def check_daily_budget(user_sub: str, tier: str) -> bool:
    """Check if the user is within their daily token budget. Returns True if OK."""
    cfg = get_tier_config(tier)
    if cfg.daily_budget_usd <= 0:
        return True

    try:
        pool = get_pool()
        with pool.connection() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM agent.token_usage "
                "WHERE user_sub = %s AND ts > extract(epoch from now() - interval '24 hours')",
                (user_sub,),
            ).fetchone()
        spent = float(row[0]) if row else 0.0
        return spent < cfg.daily_budget_usd
    except Exception as e:
        log.warning("Failed to check daily budget: %s", e)
        return True  # fail open
