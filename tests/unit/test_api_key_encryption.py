"""Unit tests for API key encryption at rest (protect_api_key / resolve_api_key)."""

import base64
import os

import pytest

from app.llm.config_store import (
    ENCRYPTED_PREFIX,
    ENCRYPTION_KEY_ENV,
    ApiKeyEncryptionError,
    LLMConfig,
    check_connection,
    protect_api_key,
    resolve_api_key,
)


@pytest.fixture
def master_key(monkeypatch):
    key = base64.b64encode(os.urandom(32)).decode()
    monkeypatch.setenv(ENCRYPTION_KEY_ENV, key)
    return key


class TestProtectApiKey:
    def test_plain_key_is_encrypted_and_resolves_back(self, master_key):
        stored = protect_api_key("sk-ant-test-123")
        assert stored.startswith(ENCRYPTED_PREFIX)
        assert "sk-ant-test-123" not in stored
        assert resolve_api_key(stored) == "sk-ant-test-123"

    def test_same_key_encrypts_differently_each_time(self, master_key):
        assert protect_api_key("sk-ant-test-123") != protect_api_key("sk-ant-test-123")

    def test_env_reference_is_stored_as_is(self, master_key, monkeypatch):
        monkeypatch.setenv("MY_TEST_KEY", "from-env")
        assert protect_api_key("env:MY_TEST_KEY") == "env:MY_TEST_KEY"
        assert resolve_api_key("env:MY_TEST_KEY") == "from-env"

    def test_encryption_key_cannot_be_used_as_an_api_key(self, master_key):
        assert resolve_api_key("env:" + ENCRYPTION_KEY_ENV) == ""

    def test_empty_key_stays_empty(self, master_key):
        assert protect_api_key("") == ""
        assert protect_api_key(None) == ""

    def test_already_encrypted_value_is_not_encrypted_twice(self, master_key):
        stored = protect_api_key("sk-ant-test-123")
        assert protect_api_key(stored) == stored

    def test_refuses_to_store_without_encryption_key(self, monkeypatch):
        monkeypatch.delenv(ENCRYPTION_KEY_ENV, raising=False)
        with pytest.raises(ApiKeyEncryptionError) as err:
            protect_api_key("sk-ant-test-123")
        assert ENCRYPTION_KEY_ENV in str(err.value)
        assert "sk-ant-test-123" not in str(err.value)

    def test_env_reference_works_without_encryption_key(self, monkeypatch):
        monkeypatch.delenv(ENCRYPTION_KEY_ENV, raising=False)
        assert protect_api_key("env:MY_TEST_KEY") == "env:MY_TEST_KEY"

    def test_rejects_malformed_encryption_key(self, monkeypatch):
        monkeypatch.setenv(ENCRYPTION_KEY_ENV, "too-short")
        with pytest.raises(ApiKeyEncryptionError):
            protect_api_key("sk-ant-test-123")


class TestResolveEncryptedKey:
    def test_wrong_encryption_key_fails_clearly(self, master_key, monkeypatch):
        stored = protect_api_key("sk-ant-test-123")
        monkeypatch.setenv(ENCRYPTION_KEY_ENV, base64.b64encode(os.urandom(32)).decode())
        with pytest.raises(ApiKeyEncryptionError):
            resolve_api_key(stored)

    def test_missing_encryption_key_fails_clearly(self, master_key, monkeypatch):
        stored = protect_api_key("sk-ant-test-123")
        monkeypatch.delenv(ENCRYPTION_KEY_ENV)
        with pytest.raises(ApiKeyEncryptionError):
            resolve_api_key(stored)

    def test_legacy_plain_value_still_resolves(self):
        assert resolve_api_key("legacy-plain-key") == "legacy-plain-key"

    @pytest.mark.asyncio
    async def test_check_connection_reports_undecryptable_key(self, master_key, monkeypatch):
        stored = protect_api_key("sk-ant-test-123")
        monkeypatch.delenv(ENCRYPTION_KEY_ENV)
        ok, detail = await check_connection(LLMConfig(provider="anthropic", model="claude-sonnet-5-6", api_key=stored))
        assert ok is False
        assert ENCRYPTION_KEY_ENV in detail
