"""General answers: retrieved documents reach the LLM, in the user's words.

A general question such as "what does the app do" is answered from the docs
corpus. Every route that retrieves documents must pass them to the LLM, and
the answer must not carry Markdown signs or internal code names.
"""

import re
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from app.graphs import admin_ops, analyst
from app.prompt_builder import build_prompt
from app.rag.ingest import DOCS_DIR, _chunk_text
from app.security import create_test_jwt

CHUNK = "Statistiloto is a statistics and exploration tool for the Israeli Lotto."


def _state(tier="paid"):
    return {
        "user_sub": "u1", "tier": tier, "session_id": "s1", "message": "מה האפליקציה עושה?",
        "jwt_token": create_test_jwt(sub="u1", tier=tier), "history": [], "context": None, "lang": "he",
        "chunks": [{"text": CHUNK}],
    }


def _prompt_sent(module, node, state):
    sent = {}

    def fake_invoke(llm, prompt):
        sent["prompt"] = prompt
        return AIMessage(content="תשובה")

    with patch.object(module, "get_llm", return_value=object()), \
         patch("app.llm.config_store.get_llm_with_tools", return_value=object()), \
         patch.object(module, "llm_invoke", side_effect=fake_invoke):
        node.__wrapped__(state)
    return sent["prompt"]


class TestRetrievedDocumentsReachTheLlm:
    def test_planner_prompt_carries_knowledge(self):
        prompt = build_prompt(route="ambiguous_planner", user_message="q", knowledge=CHUNK)
        assert f"KNOWLEDGE:\n{CHUNK}" in prompt

    def test_planner_prompt_without_documents_has_no_knowledge_block(self):
        assert "KNOWLEDGE:" not in build_prompt(route="ambiguous_planner", user_message="q")

    def test_analyst_passes_the_documents(self):
        assert CHUNK in _prompt_sent(analyst, analyst.draft_analysis, _state())

    def test_admin_ops_passes_the_documents(self):
        assert CHUNK in _prompt_sent(admin_ops, admin_ops.plan_action, _state("admin"))


class TestAnswersAreInTheUsersWords:
    @pytest.mark.parametrize("route", ["nl_general", "domain_explanation", "ambiguous_planner",
                                       "statistics_finalizer", "admin_finalizer"])
    def test_every_llm_route_asks_for_plain_text_and_no_internal_names(self, route):
        prompt = build_prompt(route=route, user_message="q")
        assert "Plain text only, no Markdown." in prompt
        assert "Never mention internal names (tools, parameters, files)." in prompt


class TestDocsCorpus:
    def test_a_document_describes_the_app(self):
        text = (DOCS_DIR / "what-statistiloto-does.md").read_text(encoding="utf-8")
        for word in ("Statistics", "Analyze", "Simulate", "Number Wallet", "ארנק המספרים", "העוזר"):
            assert word in text
        assert any("מה האפליקציה עושה" in c or "סטטיסטילוטו היא" in c for c in _chunk_text(text))

    @pytest.mark.parametrize("path", sorted(p for p in DOCS_DIR.glob("*.md") if p.name != "terminology.md"),
                             ids=lambda p: p.name)
    def test_user_facing_documents_do_not_teach_code_names(self, path):
        text = Path(path).read_text(encoding="utf-8")
        assert not re.search(r"how_many|group_size|form_type|will_be|strength=|DateWindow|`", text)


class TestSaveRange:
    @pytest.mark.parametrize("message", ["שמור 1, 2, 99", "save 1 2 3 4 5 38"])
    def test_a_number_above_37_is_refused_before_approval(self, message):
        from app.normalizer import normalize
        from app.tool_resolver import resolve
        res = resolve(normalize(message))
        assert not res.execution_ready
        assert "37" in res.missing_hint

    def test_37_is_saved(self):
        from app.normalizer import normalize
        from app.tool_resolver import resolve
        assert resolve(normalize("שמור 1, 2, 37")).execution_ready


class TestApprovalTextsAreInTheUsersWords:
    def test_hebrew_save_approval_names_the_numbers_not_the_tool(self):
        from app.graphs.common import _approval_prompt
        text = _approval_prompt("save_numbers", {"numbers": [1, 8, 15], "category": "user-generated", "will_be": [2]}, "he")
        assert text == "לשמור בארנק את המספרים 1, 8, 15 עם המספר החזק 2?"
        assert "save_numbers" not in _approval_prompt("save_numbers", {"numbers": [1, 8, 15]}, "en")

    @pytest.mark.parametrize("tool", ["save_numbers", "trigger_scraper"])
    def test_hebrew_rejection_has_no_english_or_tool_name(self, tool):
        from app.graphs.common import _rejection_text
        text = _rejection_text(tool, "he")
        assert tool not in text and not re.search(r"[A-Za-z]", text)

