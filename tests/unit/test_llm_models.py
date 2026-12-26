"""Unit tests for the /llm-models response shaping — no DB / no Ollama needed."""

import os

os.environ["JWT_VERIFY"] = "false"
os.environ["LLM_MOCK"] = "true"

from app.main import _parse_ollama_tags, _GEMINI_MODELS, _OPENAI_MODELS, _ANTHROPIC_MODELS


class TestParseOllamaTags:
    def test_extracts_name_size_and_capabilities(self):
        data = {
            "models": [
                {"name": "llama3.1:8b", "size": 4661214619, "capabilities": ["completion", "tools"]},
                {"name": "nomic-embed-text", "size": 273268736, "capabilities": ["embedding"]},
                {"model": "llava:7b", "size": 4768200800, "capabilities": ["completion", "vision"]},
            ]
        }
        result = _parse_ollama_tags(data)
        assert result == [
            {"name": "llama3.1:8b", "size": 4661214619, "capabilities": ["completion", "tools"]},
            {"name": "nomic-embed-text", "size": 273268736, "capabilities": ["embedding"]},
            {"name": "llava:7b", "size": 4768200800, "capabilities": ["completion", "vision"]},
        ]

    def test_thinking_capability_preserved(self):
        data = {"models": [{"name": "deepseek-r1:8b", "size": 1, "capabilities": ["completion", "thinking"]}]}
        result = _parse_ollama_tags(data)
        assert result == [{"name": "deepseek-r1:8b", "size": 1, "capabilities": ["completion", "thinking"]}]

    def test_missing_capabilities_defaults_to_empty(self):
        """Older Ollama servers omit the capabilities field."""
        data = {"models": [{"name": "llama3.1:8b", "size": 100}]}
        result = _parse_ollama_tags(data)
        assert result == [{"name": "llama3.1:8b", "size": 100, "capabilities": []}]

    def test_missing_size_defaults_to_zero(self):
        data = {"models": [{"name": "llama3.1:8b", "capabilities": ["completion"]}]}
        result = _parse_ollama_tags(data)
        assert result == [{"name": "llama3.1:8b", "size": 0, "capabilities": ["completion"]}]

    def test_non_int_size_defaults_to_zero(self):
        data = {"models": [{"name": "x:1b", "size": "oops", "capabilities": []}]}
        result = _parse_ollama_tags(data)
        assert result == [{"name": "x:1b", "size": 0, "capabilities": []}]

    def test_non_list_capabilities_defaults_to_empty(self):
        data = {"models": [{"name": "x:1b", "size": 1, "capabilities": "oops"}]}
        result = _parse_ollama_tags(data)
        assert result == [{"name": "x:1b", "size": 1, "capabilities": []}]

    def test_skips_models_without_name(self):
        data = {"models": [{"size": 1, "capabilities": ["completion"]}, {"name": "", "size": 1, "capabilities": []}]}
        assert _parse_ollama_tags(data) == []

    def test_empty_response(self):
        assert _parse_ollama_tags({}) == []
        assert _parse_ollama_tags({"models": []}) == []

    def test_capabilities_coerced_to_strings(self):
        data = {"models": [{"name": "m:1b", "size": 1, "capabilities": ["tools", 1, True]}]}
        result = _parse_ollama_tags(data)
        assert result == [{"name": "m:1b", "size": 1, "capabilities": ["tools", "1", "True"]}]


class TestStaticProviderLists:
    """Sanity: the static lists used for non-Ollama providers are non-empty."""

    def test_gemini_models(self):
        assert len(_GEMINI_MODELS) > 0

    def test_openai_models(self):
        assert len(_OPENAI_MODELS) > 0

    def test_anthropic_models(self):
        assert len(_ANTHROPIC_MODELS) > 0

    def test_anthropic_models_include_current_sonnet(self):
        assert "claude-sonnet-5-6" in _ANTHROPIC_MODELS


class TestAnthropicLiveModels:
    """The Claude model list comes from Anthropic when a stored key allows it."""

    def test_parse_keeps_claude_ids_in_api_order(self):
        from app.main import _parse_anthropic_models
        data = {"data": [
            {"type": "model", "id": "claude-sonnet-5-6", "display_name": "Claude Sonnet 5.6"},
            {"type": "model", "id": "claude-haiku-5-5"},
            {"type": "model", "id": ""},
            {"type": "model"},
            "junk",
        ]}
        assert _parse_anthropic_models(data) == [
            {"name": "claude-sonnet-5-6", "size": 0, "capabilities": []},
            {"name": "claude-haiku-5-5", "size": 0, "capabilities": []},
        ]

    def test_parse_tolerates_an_unexpected_body(self):
        from app.main import _parse_anthropic_models
        assert _parse_anthropic_models({}) == []
        assert _parse_anthropic_models({"data": None}) == []

    def _run(self, monkeypatch, stored, handler):
        import asyncio
        import httpx
        import app.main as main

        monkeypatch.setattr(main, "_stored_anthropic_key", lambda: stored)
        real_client = httpx.AsyncClient
        monkeypatch.setattr(
            httpx, "AsyncClient",
            lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
        )
        return asyncio.run(main._list_anthropic_models())

    def test_live_list_is_used_with_a_stored_key(self, monkeypatch):
        import httpx
        seen = {}

        def handler(request):
            seen["url"] = str(request.url)
            seen["key"] = request.headers.get("x-api-key")
            seen["version"] = request.headers.get("anthropic-version")
            return httpx.Response(200, json={"data": [{"id": "claude-new-model-9"}, {"id": "claude-sonnet-5-6"}]})

        models = self._run(monkeypatch, ("test-key", ""), handler)
        assert [m["name"] for m in models] == ["claude-new-model-9", "claude-sonnet-5-6"]
        assert seen["url"].startswith("https://api.anthropic.com/v1/models")
        assert seen["key"] == "test-key"
        assert seen["version"] == "2023-06-01"

    def test_fixed_list_without_a_stored_key(self, monkeypatch):
        def handler(request):
            raise AssertionError("no request without a key")

        models = self._run(monkeypatch, ("", ""), handler)
        assert [m["name"] for m in models] == _ANTHROPIC_MODELS

    def test_fixed_list_when_anthropic_refuses(self, monkeypatch):
        import httpx
        models = self._run(monkeypatch, ("bad-key", ""), lambda r: httpx.Response(401, json={"error": {}}))
        assert [m["name"] for m in models] == _ANTHROPIC_MODELS

    def test_fixed_list_when_the_live_list_is_empty(self, monkeypatch):
        import httpx
        models = self._run(monkeypatch, ("test-key", ""), lambda r: httpx.Response(200, json={"data": []}))
        assert [m["name"] for m in models] == _ANTHROPIC_MODELS

    def test_a_failure_never_logs_the_key(self, monkeypatch, caplog):
        import httpx
        import logging

        def handler(request):
            raise httpx.ConnectError("boom")

        with caplog.at_level(logging.DEBUG):
            self._run(monkeypatch, ("very-secret-key", ""), handler)
        assert "very-secret-key" not in caplog.text
