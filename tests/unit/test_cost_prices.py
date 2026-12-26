"""Cost of an LLM call: exact list prices, and never a silent zero."""

import os

os.environ["JWT_VERIFY"] = "false"
os.environ["LLM_MOCK"] = "true"

import pytest

from app.metering import _ANTHROPIC_PER_MTOK, _cost_usd


class TestAnthropicPrices:
    def test_sonnet_5_6_is_2_in_10_out_per_million(self):
        assert _cost_usd("anthropic", "claude-sonnet-5-6", 1_000_000, 0) == pytest.approx(2.0)
        assert _cost_usd("anthropic", "claude-sonnet-5-6", 0, 1_000_000) == pytest.approx(10.0)

    def test_a_real_demo_call(self):
        # 2,883 input + 182 output tokens on Sonnet 5.6.
        assert _cost_usd("anthropic", "claude-sonnet-5-6", 2883, 182) == pytest.approx(0.007586)

    @pytest.mark.parametrize("model,inp,out", [
        ("claude-opus-5-6", 4.0, 20.0), ("claude-opus-5-5", 4.0, 20.0), ("claude-opus-5", 5.0, 25.0),
        ("claude-opus-4-8", 5.0, 25.0), ("claude-opus-4-7", 5.0, 25.0), ("claude-opus-4-6", 5.0, 25.0),
        ("claude-fable-5-2", 8.0, 40.0), ("claude-fable-5-1", 10.0, 50.0), ("claude-fable-5", 10.0, 50.0),
        ("claude-sonnet-5-5", 2.0, 10.0), ("claude-sonnet-5", 2.0, 10.0), ("claude-sonnet-4-6", 3.0, 15.0),
        ("claude-haiku-5-5", 0.10, 0.50), ("claude-haiku-4-5", 1.0, 5.0),
    ])
    def test_list_price_per_model(self, model, inp, out):
        assert _cost_usd("anthropic", model, 1000, 0) == pytest.approx(inp / 1000)
        assert _cost_usd("anthropic", model, 0, 1000) == pytest.approx(out / 1000)

    def test_dated_model_id_uses_the_same_price(self):
        assert _cost_usd("anthropic", "claude-haiku-4-5-20251001", 1_000_000, 0) == pytest.approx(1.0)

    def test_haiku_5_5_costs_more_over_100k_prompt_tokens(self):
        assert _cost_usd("anthropic", "claude-haiku-5-5", 100_000, 1000) == pytest.approx(0.0105)
        assert _cost_usd("anthropic", "claude-haiku-5-5", 100_001, 1000) == pytest.approx(0.0525005)

    def test_every_model_of_the_live_list_seen_in_the_demo_has_a_price(self):
        live = ["claude-sonnet-5-6", "claude-opus-5-6", "claude-fable-5-2", "claude-haiku-5-5",
                "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-1", "claude-opus-5",
                "claude-sonnet-5", "claude-fable-5", "claude-opus-4-8", "claude-opus-4-7",
                "claude-sonnet-4-6", "claude-opus-4-6", "claude-haiku-4-5-20251001"]
        assert all(_cost_usd("anthropic", m, 1, 1) is not None for m in live)
        assert all(p[0] > 0 and p[1] > 0 for p in _ANTHROPIC_PER_MTOK.values())


class TestUnknownPriceIsNotZero:
    def test_unknown_claude_model(self):
        assert _cost_usd("anthropic", "claude-future-9", 1000, 1000) is None

    def test_provider_without_a_price_list(self):
        assert _cost_usd("openai", "gpt-4o", 1000, 1000) is None

    def test_free_providers_are_a_real_zero(self):
        assert _cost_usd("ollama", "llama3.1:8b", 1000, 1000) == 0
        assert _cost_usd("mock", "fake-list", 1000, 1000) == 0

    def test_gemini_keeps_its_flat_rate(self):
        assert _cost_usd("gemini", "gemini-2.5-pro", 1000, 1000) == pytest.approx(0.000375)
