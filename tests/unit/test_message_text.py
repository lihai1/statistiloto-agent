"""Unit tests for message_text() and the worker nodes that rely on it.

Claude (langchain-anthropic) returns ``AIMessage.content`` as a list of
content blocks whenever the reply holds more than one block (a thinking
block before the text, or text next to a tool call). Ollama returns a plain
string. The worker nodes must end up with plain text in both cases.
"""

import os

os.environ["JWT_VERIFY"] = "false"
os.environ["LLM_MOCK"] = "true"

from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk

from app.graphs.common import message_text

THINKING = {"type": "thinking", "thinking": "", "signature": "sig"}


def _blocks(text: str) -> list:
    """A Claude-shaped reply: a thinking block followed by a text block."""
    return [THINKING, {"type": "text", "text": text}]


def _state(**extra) -> dict:
    state = {
        "user_sub": "u1", "tier": "admin", "session_id": "s1",
        "message": "Which balls usually come out together?",
        "jwt_token": "", "chunks": [], "history": [], "lang": "en",
    }
    state.update(extra)
    return state


class TestMessageText:
    def test_plain_string_is_returned_unchanged(self):
        assert message_text(AIMessage(content="TOOL: none\nhello")) == "TOOL: none\nhello"

    def test_text_blocks_are_joined(self):
        msg = AIMessage(content=[{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}])
        assert message_text(msg) == "Hello world"

    def test_thinking_and_tool_use_blocks_are_skipped(self):
        msg = AIMessage(content=[
            THINKING,
            {"type": "text", "text": "Saving."},
            {"type": "tool_use", "id": "t1", "name": "save_numbers", "input": {"numbers": [1, 2]}},
        ])
        assert message_text(msg) == "Saving."

    def test_only_tool_use_gives_empty_text(self):
        msg = AIMessage(content=[{"type": "tool_use", "id": "t1", "name": "get_statistics", "input": {}}])
        assert message_text(msg) == ""

    def test_hebrew_text_blocks(self):
        assert message_text(AIMessage(content=_blocks("המספרים 7 ו-12 יוצאים יחד"))) == "המספרים 7 ו-12 יוצאים יחד"

    def test_accumulated_stream_chunks(self):
        acc = AIMessageChunk(content=[{"type": "text", "text": "Hel", "index": 0}])
        acc = acc + AIMessageChunk(content=[{"type": "text", "text": "lo", "index": 0}])
        assert message_text(acc) == "Hello"

    def test_object_without_content_falls_back_to_str(self):
        assert message_text("raw reply") == "raw reply"


class TestWorkerNodesWithClaudeBlocks:
    """Each node that reads an LLM reply must cope with list content."""

    def test_analyst_draft(self):
        from app.graphs import analyst
        reply = AIMessage(content=_blocks("Numbers 7 and 12 often come out together."))
        with patch.object(analyst, "get_llm", return_value=object()), \
             patch("app.llm.config_store.get_llm_with_tools", side_effect=lambda llm, defs: llm), \
             patch.object(analyst, "llm_invoke", return_value=reply):
            out = analyst.draft_analysis.__wrapped__(_state())
        assert out["draft"] == "Numbers 7 and 12 often come out together."
        assert out["planned_tool"] is None

    def test_analyst_finalize(self):
        from app.graphs import analyst
        reply = AIMessage(content=_blocks("Here are the statistics."))
        state = _state(draft="", planned_tool="search_web", tool_result={"results": [{"title": "t"}]})
        with patch.object(analyst, "get_llm", return_value=object()), \
             patch.object(analyst, "llm_stream_invoke", return_value=reply):
            out = analyst.finalize.__wrapped__(state)
        assert out["response"] == "Here are the statistics."
        assert out["history"][-1]["content"] == "Here are the statistics."

    def test_admin_ops_plan_then_finalize_without_tool(self):
        from app.graphs import admin_ops
        reply = AIMessage(content=_blocks("Nothing to run for that."))
        with patch.object(admin_ops, "get_llm", return_value=object()), \
             patch("app.llm.config_store.get_llm_with_tools", side_effect=lambda llm, defs: llm), \
             patch.object(admin_ops, "llm_invoke", return_value=reply):
            planned = admin_ops.plan_action.__wrapped__(_state(message="hello there"))
        assert planned["draft"] == "Nothing to run for that."
        assert planned["tool_result"] == {"planned_action": "Nothing to run for that."}
        out = admin_ops.finalize.__wrapped__(_state(message="hello there", **planned))
        assert out["response"] == "Nothing to run for that."

    def test_admin_ops_finalize_with_tool_result(self):
        from app.graphs import admin_ops
        reply = AIMessage(content=_blocks("12,000 tokens were used this week."))
        state = _state(planned_tool="read_token_usage", tool_result={"entries": [{"tokens": 12000}]})
        with patch.object(admin_ops, "get_llm", return_value=object()), \
             patch.object(admin_ops, "llm_stream_invoke", return_value=reply):
            out = admin_ops.finalize.__wrapped__(state)
        assert out["response"] == "12,000 tokens were used this week."

    def test_nl_assistant_generate(self):
        from app.graphs import nl_assistant
        reply = AIMessage(content=_blocks("שלום, אפשר לשאול על סטטיסטיקות."))
        with patch.object(nl_assistant, "get_llm", return_value=object()), \
             patch.object(nl_assistant, "llm_stream_invoke", return_value=reply):
            out = nl_assistant.generate_response.__wrapped__(_state(lang="he"))
        assert out["response"] == "שלום, אפשר לשאול על סטטיסטיקות."
        assert out["history"][-1]["content"] == "שלום, אפשר לשאול על סטטיסטיקות."
