"""Analyst answers that carry lottery numbers use the fixed templates.

The chat UI draws a line that holds only a number group as balls, so the
answer must come from the template and not from LLM wording.
"""

import re
from unittest.mock import patch

import pytest

from app.graphs import analyst
from app.renderer import render_statistics_result, render_tool_error

# The rule ui-fable's parseContent uses for a "balls" line (chat-segments.ts).
BALLS_LINE = re.compile(
    r"^(?:\d+\.\s+|\s+)?((?:\d{1,2}(?:\s*[+,]\s*))*\d{1,2})"
    r"(?:\s*\|\s*(?:Strong|חזק):\s*(\d{1,2}))?((?:\s*—\s*[^\n]+|\s*\([^)]*\))?)$",
    re.M,
)


def _finalize(tool, result, args=None, lang="he"):
    state = {
        "message": "q", "tier": "paid", "user_sub": "u1", "session_id": "s1", "lang": lang,
        "history": [], "draft": "", "planned_tool": tool, "tool_args": args or {}, "tool_result": result,
    }
    with patch.object(analyst, "get_llm", side_effect=AssertionError("LLM must not be called")), \
         patch.object(analyst, "llm_stream_invoke", side_effect=AssertionError("LLM must not be called")):
        return analyst.finalize.__wrapped__(state)


def _ball_groups(text):
    return [[int(n) for n in re.findall(r"\d{1,2}", m.group(1))] for m in BALLS_LINE.finditer(text)]


class TestAnalystUsesTemplates:
    def test_statistics_groups_are_ball_lines_and_counts_stay_text(self):
        result = {"groups": [{"numbers": [7, 12], "count": 18}, {"numbers": [3, 30], "count": 17}]}
        out = _finalize("get_statistics", result, {"group_size": 2, "strength": "hot"})
        assert _ball_groups(out["response"]) == [[7, 12], [3, 30]]
        assert "הופיע 18 פעמים" in out["response"]
        assert out["_usage"] is None

    def test_statistics_heading_says_what_the_numbers_are(self):
        result = {"groups": [{"numbers": [1, 2, 3], "count": 4}]}
        out = _finalize("get_statistics", result, {"group_size": 3, "strength": "cold"})
        assert out["response"].split("\n")[0] == "ה-1 שלשות הקרים:"
        out = _finalize("get_statistics", result, {"group_size": 3, "strength": "cold"}, lang="en")
        assert "cold triples" in out["response"].split("\n")[0]

    def test_generated_forms_are_ball_lines_with_the_strong_number(self):
        result = {"forms": [{"numbers": [4, 9, 16, 23, 28, 35], "strong": 5}]}
        out = _finalize("generate_form", result)
        assert out["response"].split("\n")[0] == "הטפסים שנוצרו (1):"
        match = BALLS_LINE.search(out["response"])
        assert match.group(1) == "4 + 9 + 16 + 23 + 28 + 35" and match.group(2) == "5"

    def test_saved_numbers_list_is_ball_lines(self):
        result = [{"numbers": [2, 7, 13, 21, 30, 36], "category": "default"}]
        out = _finalize("list_saved_numbers", result)
        assert out["response"].split("\n")[0] == "המספרים השמורים שלך (1):"
        assert _ball_groups(out["response"]) == [[2, 7, 13, 21, 30, 36]]

    def test_empty_saved_list_is_answered_without_the_llm(self):
        out = _finalize("list_saved_numbers", [])
        assert out["response"] == "אין מספרים שמורים בארנק שלך עדיין."

    def test_analysis_groups_are_ball_lines(self):
        result = {"archive_size": 1500, "frequency_groups": [
            {"size": 2, "entries": [{"numbers": [7, 12], "count": 18}]}]}
        out = _finalize("analyze", result)
        assert "מתוך 1500 הגרלות" in out["response"]
        assert _ball_groups(out["response"]) == [[7, 12]]

    def test_failed_tool_is_reported_as_an_error(self):
        out = _finalize("get_statistics", {"error": "gRPC down"})
        assert out["response"] == render_tool_error("he")

    def test_other_tools_are_still_worded_by_the_llm(self):
        from langchain_core.messages import AIMessage
        state = {
            "message": "q", "tier": "admin", "user_sub": "u1", "session_id": "s1", "lang": "en",
            "history": [], "draft": "", "planned_tool": "search_web", "tool_args": {},
            "tool_result": {"results": [{"title": "t"}]},
        }
        with patch.object(analyst, "get_llm", return_value=object()), \
             patch.object(analyst, "llm_stream_invoke", return_value=AIMessage(content="LLM words")):
            out = analyst.finalize.__wrapped__(state)
        assert out["response"] == "LLM words"


class TestHebrewStatisticsHeading:
    @pytest.mark.parametrize("strength,word", [("hot", "החמים"), ("cold", "הקרים"), (2, "החמים"), (1, "הקרים")])
    def test_hot_and_cold_are_written_in_hebrew(self, strength, word):
        text = render_statistics_result([{"numbers": [7, 12], "count": 18}], 10, 2, strength, "he")
        assert text.split("\n")[0] == f"ה-1 זוגות {word}:"
