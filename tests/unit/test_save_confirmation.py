"""After an approved save the chat must confirm it, without asking the LLM."""

from unittest.mock import patch

from app.graphs import analyst
from app.renderer import render_structured_result, render_tool_error

SAVED = {"id": 7, "category": "default", "numbers": [3, 11, 19, 24, 30, 36], "willBe": []}


def _state(**overrides):
    state = {
        "message": "save 3 11 19 24 30 36", "tier": "paid", "user_sub": "u1",
        "session_id": "s1", "lang": "en", "history": [], "draft": "",
        "planned_tool": "save_numbers", "tool_result": SAVED,
    }
    state.update(overrides)
    return state


class TestRenderSaveNumbers:
    def test_english_names_the_saved_numbers(self):
        text = render_structured_result("save_numbers", SAVED, "en")
        assert "saved" in text
        assert "3 + 11 + 19 + 24 + 30 + 36" in text

    def test_hebrew_names_the_saved_numbers(self):
        text = render_structured_result("save_numbers", SAVED, "he")
        assert "נשמרו" in text
        assert "3 + 11 + 19 + 24 + 30 + 36" in text

    def test_numbers_are_on_a_line_of_their_own(self):
        """The chat UI turns a line that holds only numbers into balls."""
        for lang in ("en", "he"):
            lines = render_structured_result("save_numbers", SAVED, lang).split("\n")
            assert lines[1:] == ["3 + 11 + 19 + 24 + 30 + 36"]
        text = render_structured_result("save_numbers", {**SAVED, "category": "birthdays"}, "en")
        assert text.split("\n")[1] == "3 + 11 + 19 + 24 + 30 + 36 (birthdays)"

    def test_category_is_named_when_not_default(self):
        text = render_structured_result("save_numbers", {**SAVED, "category": "birthdays"}, "en")
        assert "(birthdays)" in text

    def test_failed_save_is_reported_as_an_error(self):
        assert render_structured_result("save_numbers", {"error": "BFF down"}, "en") == render_tool_error("en")


class TestAnalystFinalizeAfterSave:
    def test_confirms_the_save_without_calling_the_llm(self):
        with patch.object(analyst, "get_llm", side_effect=AssertionError("LLM must not be called")), \
             patch.object(analyst, "llm_stream_invoke", side_effect=AssertionError("LLM must not be called")):
            out = analyst.finalize.__wrapped__(_state())
        assert out["response"] == render_structured_result("save_numbers", SAVED, "en")
        assert out["history"][-1]["content"] == out["response"]
        assert out["_usage"] is None

    def test_hebrew_conversation_gets_a_hebrew_confirmation(self):
        with patch.object(analyst, "get_llm", side_effect=AssertionError("LLM must not be called")):
            out = analyst.finalize.__wrapped__(_state(lang="he"))
        assert "נשמרו" in out["response"]

    def test_failed_save_is_not_reported_as_saved(self):
        with patch.object(analyst, "get_llm", side_effect=AssertionError("LLM must not be called")):
            out = analyst.finalize.__wrapped__(_state(tool_result={"error": "BFF down"}))
        assert out["response"] == render_tool_error("en")
