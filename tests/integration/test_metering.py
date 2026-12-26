"""Integration test: token metering and budget enforcement.

Tests that meter_llm decorator logs to agent.token_usage and that
check_daily_budget works correctly.
"""
import time
import pytest
from unittest.mock import MagicMock

pytestmark = pytest.mark.integration


class TestMetering:
    def test_meter_llm_logs_token_usage(self, db_pool):
        """meter_llm decorator writes a row to agent.token_usage."""
        from app.metering import meter_llm
        from app.llm.config_store import LLMConfigStore, set_llm_store

        store = LLMConfigStore(poll_seconds=999, pg_pool=db_pool,
                               mock_responses=["test"])
        set_llm_store(store)

        @meter_llm
        def fake_llm_call(state):
            # Simulate an LLM response with usage_metadata.
            mock_resp = MagicMock()
            mock_resp.content = "test response"
            mock_resp.usage_metadata = {"input_tokens": 100, "output_tokens": 50}
            return mock_resp

        state = {"user_sub": "meter-user", "tier": "paid", "session_id": "s1"}
        fake_llm_call(state)

        with db_pool.connection() as conn:
            row = conn.execute(
                "SELECT user_sub, tier, prompt_tokens, completion_tokens "
                "FROM agent.token_usage WHERE user_sub = 'meter-user'"
            ).fetchone()
        assert row is not None
        assert row[0] == "meter-user"
        assert row[1] == "paid"
        assert row[2] == 100
        assert row[3] == 50

        store.stop_poller()

    def test_check_daily_budget_within_limit(self, db_pool):
        """check_daily_budget returns True when under budget."""
        from app.metering import check_daily_budget

        # No usage yet → should be within budget.
        assert check_daily_budget("no-usage-user", "paid") is True

    def test_check_daily_budget_exceeded(self, db_pool):
        """check_daily_budget returns False when over budget."""
        from app.metering import check_daily_budget

        # Insert enough usage to exceed the free tier budget (0.0).
        # Free tier has daily_budget_usd=0.0, which means always True (no limit).
        # So test with paid tier (budget=5.0) and insert > 5.0 cost.
        with db_pool.connection() as conn:
            conn.execute(
                "INSERT INTO agent.token_usage "
                "(thread_id, user_sub, tier, provider, model, prompt_tokens, "
                " completion_tokens, cost_usd, ts) "
                "VALUES ('budget-user:s1', 'budget-user', 'paid', 'gemini', "
                "        'gemini-2.0-flash', 100000, 50000, 10.0, %s)",
                (time.time(),),
            )

        # Budget is 5.0, spent 10.0 → should be False.
        assert check_daily_budget("budget-user", "paid") is False

    def test_free_tier_no_budget_limit(self, db_pool):
        """Free tier has daily_budget_usd=0.0 → always within budget."""
        from app.metering import check_daily_budget

        with db_pool.connection() as conn:
            conn.execute(
                "INSERT INTO agent.token_usage "
                "(thread_id, user_sub, tier, provider, model, prompt_tokens, "
                " completion_tokens, cost_usd, ts) "
                "VALUES ('free-budget:s1', 'free-budget', 'free', 'ollama', "
                "        'llama3.1:8b', 1000, 500, 0.0, %s)",
                (time.time(),),
            )

        assert check_daily_budget("free-budget", "free") is True


class TestExactCostAndRepricing:
    """Costs are stored exactly, and usage recorded as 0 is priced afterwards."""

    def _insert(self, conn, provider, model, prompt, completion, cost=0):
        import time
        conn.execute(
            "INSERT INTO agent.token_usage (thread_id, user_sub, tier, provider, model, "
            "prompt_tokens, completion_tokens, cost_usd, ts) VALUES ('t', 'reprice-user', 'admin', %s, %s, %s, %s, %s, %s)",
            (provider, model, prompt, completion, cost, time.time()),
        )

    def _costs(self, conn):
        return {r[0]: r[1] for r in conn.execute(
            "SELECT model, cost_usd FROM agent.token_usage WHERE user_sub = 'reprice-user'").fetchall()}

    def test_rows_recorded_as_zero_are_repriced(self, db_pool):
        from decimal import Decimal
        from app.metering import ensure_cost_precision_and_reprice
        with db_pool.connection() as conn:
            self._insert(conn, "anthropic", "claude-sonnet-5-6", 2883, 182)
            self._insert(conn, "anthropic", "claude-future-9", 100, 100)
            self._insert(conn, "ollama", "llama3.1:8b", 100, 100)
            self._insert(conn, "anthropic", "claude-opus-5-6", 0, 0)
        assert ensure_cost_precision_and_reprice(db_pool) == 2
        assert ensure_cost_precision_and_reprice(db_pool) == 0
        with db_pool.connection() as conn:
            costs = self._costs(conn)
        assert costs["claude-sonnet-5-6"] == Decimal("0.00758600")
        assert costs["claude-future-9"] is None
        assert costs["llama3.1:8b"] == 0
        assert costs["claude-opus-5-6"] == 0

    def test_small_cost_is_not_rounded_to_zero(self, db_pool):
        from decimal import Decimal
        from app.metering import ensure_cost_precision_and_reprice
        ensure_cost_precision_and_reprice(db_pool)
        with db_pool.connection() as conn:
            self._insert(conn, "anthropic", "claude-haiku-5-5", 120, 40, cost=0.000032)
            assert self._costs(conn)["claude-haiku-5-5"] == Decimal("0.00003200")

    def test_token_usage_reports_unknown_price_as_none(self, db_pool):
        from app.metering import ensure_cost_precision_and_reprice
        from app.security import TokenClaims
        from app.tools.admin_ops import read_token_usage
        with db_pool.connection() as conn:
            self._insert(conn, "anthropic", "claude-sonnet-5-6", 1000, 1000)
            self._insert(conn, "anthropic", "claude-future-9", 1000, 1000)
        ensure_cost_precision_and_reprice(db_pool)
        claims = TokenClaims(sub="admin", tier="admin", roles=["admin"], raw_token="x")
        rows = {r["model"]: r for r in read_token_usage(claims) if r["user_sub"] == "reprice-user"}
        assert rows["claude-sonnet-5-6"]["cost_usd"] == 0.012
        assert rows["claude-future-9"]["cost_usd"] is None
        assert rows["claude-future-9"]["prompt_tokens"] == 1000

    def test_unknown_price_stays_unknown_next_to_a_zero_row(self, db_pool):
        """A row with no tokens is a real 0; it must not turn the model's unknown cost into 0."""
        from app.metering import ensure_cost_precision_and_reprice
        from app.security import TokenClaims
        from app.tools.admin_ops import read_token_usage
        with db_pool.connection() as conn:
            self._insert(conn, "anthropic", "claude-future-9", 1000, 1000)
            self._insert(conn, "anthropic", "claude-future-9", 0, 0)
        ensure_cost_precision_and_reprice(db_pool)
        claims = TokenClaims(sub="admin", tier="admin", roles=["admin"], raw_token="x")
        rows = [r for r in read_token_usage(claims) if r["user_sub"] == "reprice-user"]
        assert len(rows) == 1 and rows[0]["calls"] == 2
        assert rows[0]["cost_usd"] is None

    def test_claude_usage_counts_toward_the_daily_budget(self, db_pool):
        from app.config.settings import get_tier_config
        from app.metering import _cost_usd, check_daily_budget, ensure_cost_precision_and_reprice
        ensure_cost_precision_and_reprice(db_pool)
        budget = get_tier_config("paid").daily_budget_usd
        assert budget > 0
        tokens = int(budget / 10.0 * 1_000_000) + 1000  # output tokens on Sonnet 5.6 that pass the budget
        with db_pool.connection() as conn:
            self._insert(conn, "anthropic", "claude-sonnet-5-6", 0, tokens,
                         cost=_cost_usd("anthropic", "claude-sonnet-5-6", 0, tokens))
        assert check_daily_budget("reprice-user", "paid") is False
