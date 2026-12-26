"""Saving from the chat: the wallet category and the numbers come from the code.

The category follows from where the numbers came from (a generated form, a
statistics or analysis group, or the user's own numbers), and "the second
form", "the first pair" or "these" point at the results the chat showed.
"""

from unittest.mock import patch

import pytest

from app.graphs import analyst
from app.graphs.supervisor import route, direct_tool, direct_clarify
from app.normalizer import ConversationState, normalize
from app.save_origin import CATEGORY_KEYS, GROUP_CALCULATED, LUCKY, USER_GENERATED, remember
from app.tool_resolver import resolve
from app.tools import lottery_grpc, saved_numbers
from app.security import create_test_jwt

FORMS = {"forms": [
    {"numbers": [4, 9, 16, 23, 28, 35], "strong": 5},
    {"numbers": [1, 8, 15, 22, 29, 36], "strong": 2},
    {"numbers": [3, 10, 17, 24, 31, 37], "strong": 7},
]}
PAIRS = {"groups": [{"numbers": [7, 12], "count": 18}, {"numbers": [3, 30], "count": 17}]}
TRIPLES = {"groups": [{"numbers": [3, 14, 21], "count": 6}]}


def _conv(*shown):
    recent = []
    for tool, result in shown:
        recent = remember(recent, tool, result)
    return ConversationState(recent_results=recent)


def _save(message, conv=None):
    req = normalize(message, conversation=conv)
    return req, resolve(req)


class TestSaveIsRecognized:
    @pytest.mark.parametrize("message", [
        "שמור 7 8 9 10 11 12",
        "תשמור לי 7, 8, 9, 10, 11, 12 כמספרי מזל",
        "שמור את מספרי המזל שלי 5, 10, 17",
        "שמור את השלשה 3, 14, 21 מהסטטיסטיקה",
        "save 7 8 9 10 11 12",
    ])
    def test_save_with_numbers_needs_no_word_numbers(self, message):
        req, res = _save(message)
        assert req.operation == "save_numbers"
        assert res.execution_ready and res.args["category"] == LUCKY

    @pytest.mark.parametrize("message", [
        "שמור את הזוג החם ביותר", "תשמור את הזוג הראשון", "שמור את הטופס השני",
        "שמור את המספרים האלה", "save the second form", "save it",
    ])
    def test_a_save_word_wins_over_statistics_words(self, message):
        assert normalize(message).operation == "save_numbers"

    def test_saved_as_an_adjective_is_still_a_list_request(self):
        assert normalize("הצג את המספרים השמורים שלי").operation == "list_saved_numbers"

    def test_a_statistics_request_is_not_a_save(self):
        assert normalize("מה הזוגות החמים?").operation == "group_frequency"


class TestOriginDecidesTheCategory:
    def test_only_the_three_wallet_categories_exist(self):
        assert set(CATEGORY_KEYS) == {"lucky", "user-generated", "group-calculated"}

    def test_typed_numbers_are_lucky(self):
        _, res = _save("שמור 7 8 9 10 11 12", _conv(("generate_form", FORMS)))
        assert res.args == {"numbers": [7, 8, 9, 10, 11, 12], "category": LUCKY}

    def test_as_favorites_is_not_a_category(self):
        _, res = _save("save numbers 7, 11, 17, 24, 31, 36 as favorites")
        assert res.args["category"] == LUCKY

    def test_numbers_of_a_generated_form_keep_its_category_and_strong(self):
        _, res = _save("שמור 1, 8, 15, 22, 29, 36", _conv(("generate_form", FORMS)))
        assert res.args == {"numbers": [1, 8, 15, 22, 29, 36], "category": USER_GENERATED, "will_be": [2]}

    def test_numbers_of_a_statistics_group_are_group_calculated(self):
        _, res = _save("שמור את השלשה 3, 14, 21 מהסטטיסטיקה", _conv(("get_statistics", TRIPLES)))
        assert res.args == {"numbers": [3, 14, 21], "category": GROUP_CALCULATED}

    def test_calling_them_lucky_numbers_wins(self):
        _, res = _save("שמור 1, 8, 15, 22, 29, 36 כמספרי מזל", _conv(("generate_form", FORMS)))
        assert res.args == {"numbers": [1, 8, 15, 22, 29, 36], "category": LUCKY}

    def test_a_question_in_between_does_not_lose_the_forms(self):
        conv = _conv(("generate_form", FORMS), ("get_statistics", PAIRS))
        _, res = _save("שמור את הטופס השלישי", conv)
        assert res.args == {"numbers": [3, 10, 17, 24, 31, 37], "category": USER_GENERATED, "will_be": [7]}


class TestReferencesToShownResults:
    @pytest.mark.parametrize("message,numbers,strong", [
        ("שמור את הטופס השני", [1, 8, 15, 22, 29, 36], 2),
        ("save the second form", [1, 8, 15, 22, 29, 36], 2),
        ("שמור את טופס 3", [3, 10, 17, 24, 31, 37], 7),
        ("שמור את הטופס האחרון", [3, 10, 17, 24, 31, 37], 7),
    ])
    def test_a_form_by_position(self, message, numbers, strong):
        _, res = _save(message, _conv(("generate_form", FORMS)))
        assert res.execution_ready
        assert res.args == {"numbers": numbers, "category": USER_GENERATED, "will_be": [strong]}

    @pytest.mark.parametrize("message", ["תשמור את הזוג הראשון", "שמור את הזוג החם ביותר", "save the first pair"])
    def test_a_pair_from_statistics(self, message):
        _, res = _save(message, _conv(("get_statistics", PAIRS)))
        assert res.args == {"numbers": [7, 12], "category": GROUP_CALCULATED}

    def test_these_with_one_shown_result_saves_it(self):
        _, res = _save("שמור את המספרים האלה", _conv(("get_statistics", TRIPLES)))
        assert res.args == {"numbers": [3, 14, 21], "category": GROUP_CALCULATED}

    @pytest.mark.parametrize("message", ["שמור את המספרים האלה", "שמור את הטופס", "save it"])
    def test_several_fit_so_it_asks_which(self, message):
        req, res = _save(message, _conv(("generate_form", FORMS)))
        assert not res.execution_ready
        assert "3" in res.missing_hint and res.missing_hint == req.missing_hint

    @pytest.mark.parametrize("answer", ["השני", "2", "הטופס השני"])
    def test_the_answer_to_which_one_is_a_position(self, answer):
        conv = _conv(("generate_form", FORMS))
        conv.last_request = normalize("שמור את המספרים האלה", conversation=conv)
        _, res = _save(answer, conv)
        assert res.args == {"numbers": [1, 8, 15, 22, 29, 36], "category": USER_GENERATED, "will_be": [2]}

    def test_nothing_shown_so_it_asks_for_numbers(self):
        _, res = _save("שמור את הטופס השני")
        assert not res.execution_ready and res.missing_hint == "אילו מספרים תרצה לשמור?"

    def test_numbers_answer_the_question_which_numbers(self):
        conv = ConversationState()
        conv.last_request = normalize("שמור את הטופס השני")
        _, res = _save("7 8 9 10 11 12", conv)
        assert res.args == {"numbers": [7, 8, 9, 10, 11, 12], "category": LUCKY}


def _state(message, prev=None, tier="paid"):
    return {
        "user_sub": "u1", "tier": tier, "session_id": "s1", "message": message, "intent": None,
        "jwt_token": create_test_jwt(sub="u1", tier=tier), "history": [], "context": None, "lang": "he",
        "client_intent_hint": None, "prev_conversation_state": prev,
    }


class TestTheGraphRemembersAndPlans:
    def setup_method(self):
        lottery_grpc.set_mock_client({"generate_form": lambda **kw: FORMS})

    def teardown_method(self):
        lottery_grpc.reset_mock_client()
        saved_numbers.reset_mock_client()

    def _after_generate(self):
        out = direct_tool(_state("צור 3 טפסים"))
        return out["conversation_state"]

    def test_a_shown_result_is_remembered(self):
        recent = self._after_generate()["recent_results"]
        assert recent[0]["kind"] == "forms" and len(recent[0]["items"]) == 3

    def test_the_save_is_planned_by_code_without_the_llm(self):
        state = _state("שמור את הטופס השני", self._after_generate())
        assert route(state) == "analyst"
        with patch.object(analyst, "get_llm", side_effect=AssertionError("LLM must not be called")):
            out = analyst.draft_analysis.__wrapped__(state)
        assert out["planned_tool"] == "save_numbers"
        assert out["tool_args"] == {"numbers": [1, 8, 15, 22, 29, 36], "category": USER_GENERATED, "will_be": [2]}
        assert out["conversation_state"]["recent_results"]

    def test_which_one_goes_to_a_clarification_and_keeps_the_results(self):
        state = _state("שמור את המספרים האלה", self._after_generate())
        assert route(state) == "direct_clarify"
        out = direct_clarify(state)
        assert "3" in out["response"]
        assert out["conversation_state"]["recent_results"]

    def test_a_category_the_llm_chose_is_replaced_by_the_origin(self):
        from langchain_core.messages import AIMessage
        state = _state("please put 4 9 16 23 28 35 in my wallet", self._after_generate())
        reply = AIMessage(content='TOOL: save_numbers ARGS: {"category": "favorites", "numbers": [4, 9, 16, 23, 28, 35]}')
        with patch.object(analyst, "get_llm", return_value=object()), \
             patch("app.llm.config_store.get_llm_with_tools", return_value=object()), \
             patch.object(analyst, "llm_invoke", return_value=reply):
            out = analyst.draft_analysis.__wrapped__(state)
        assert out["tool_args"] == {"numbers": [4, 9, 16, 23, 28, 35], "category": USER_GENERATED, "will_be": [5]}

    def test_the_strong_number_reaches_the_server_as_will_be(self):
        from app.tool_executor import execute_tool
        sent = {}
        saved_numbers.set_mock_client({"save_numbers": lambda **kw: sent.update(kw) or {"id": 1}})
        execute_tool("save_numbers", {"numbers": [1, 8, 15, 22, 29, 36], "category": USER_GENERATED, "will_be": [2]},
                     create_test_jwt(sub="u1", tier="paid"))
        assert sent["category"] == USER_GENERATED and sent["will_be"] == [2]

    @pytest.mark.parametrize("category", ["default", "favorites"])
    def test_an_unknown_category_never_reaches_the_server(self, category):
        from app.tool_executor import execute_tool
        saved_numbers.set_mock_client({"save_numbers": lambda **kw: pytest.fail("the server must not be called")})
        result = execute_tool("save_numbers", {"numbers": [1, 2, 3], "category": category},
                              create_test_jwt(sub="u1", tier="paid"))
        assert "error" in result

    def test_a_save_with_no_category_is_lucky(self):
        from app.tool_executor import execute_tool
        sent = {}
        saved_numbers.set_mock_client({"save_numbers": lambda **kw: sent.update(kw) or {"id": 1}})
        execute_tool("save_numbers", {"numbers": [1, 2, 3]}, create_test_jwt(sub="u1", tier="paid"))
        assert sent["category"] == LUCKY


class TestTheChatShowsNoRawCategoryKey:
    @pytest.mark.parametrize("category", CATEGORY_KEYS)
    def test_save_confirmation_and_saved_list(self, category):
        from app.renderer import render_structured_result
        saved = {"id": 1, "category": category, "numbers": [1, 8, 15, 22, 29, 36]}
        for text in (render_structured_result("save_numbers", saved, "he"),
                     render_structured_result("list_saved_numbers", [saved], "he")):
            assert category not in text
            assert text.split("\n")[-1].endswith("1 + 8 + 15 + 22 + 29 + 36")


class TestACountIsNotALotteryNumber:
    @pytest.mark.parametrize("message", [
        "שמור את 3 הזוגות החמים", "שמור את הזוגות", "save 2 pairs", "save pairs 1 and 2",
        "שמור את הזוג הראשון והשני",
    ])
    def test_several_results_named_so_it_asks_which_one(self, message):
        req, res = _save(message, _conv(("get_statistics", PAIRS)))
        assert req.operation == "save_numbers"
        assert not res.execution_ready and "2" in res.missing_hint
        assert req.numbers is None

    @pytest.mark.parametrize("message", ["save forms 1 and 3", "שמור את טפסים 1 ו-3", "שמור את שלושת הטפסים",
                                         "שמור את הטופס הראשון והשלישי"])
    def test_several_forms_named_so_it_asks_which_one(self, message):
        req, res = _save(message, _conv(("generate_form", FORMS)))
        assert not res.execution_ready and "3" in res.missing_hint

    def test_a_count_with_nothing_shown_asks_for_numbers(self):
        _, res = _save("save 2 forms")
        assert not res.execution_ready and res.missing_hint == "Which numbers would you like to save?"

    def test_the_last_one(self):
        _, res = _save("save the last one", _conv(("generate_form", FORMS)))
        assert res.args == {"numbers": [3, 10, 17, 24, 31, 37], "category": USER_GENERATED, "will_be": [7]}

    def test_a_question_about_saving_money_is_not_a_save(self):
        assert normalize("how much would I save if I buy 3 tickets?").operation != "save_numbers"

    @pytest.mark.parametrize("message", ["תשמור לי 5 מספרים", "save 5 numbers"])
    def test_a_count_of_numbers_asks_for_the_numbers(self, message):
        req, res = _save(message)
        assert req.operation == "save_numbers" and req.numbers is None
        assert not res.execution_ready and res.missing_hint

    def test_numbers_after_the_word_numbers_are_still_saved(self):
        _, res = _save("save numbers 1,2,3,4,5,6")
        assert res.args == {"numbers": [1, 2, 3, 4, 5, 6], "category": LUCKY}


class TestASaveQuestionDoesNotSwallowTheNextRequest:
    def _asked(self):
        conv = _conv(("generate_form", FORMS))
        conv.last_request = normalize("שמור את זה", conversation=conv)
        assert conv.last_request.missing_hint
        return conv

    @pytest.mark.parametrize("message,operation", [
        ("הצג זוגות חמים", "group_frequency"), ("צור טופס", "generate_form"), ("צור 3 טפסים", "generate_form"),
        ("תודה", None), ("בטל", None), ("show hot pairs", "group_frequency"), ("hello", None),
    ])
    def test_a_new_request_is_not_an_answer(self, message, operation):
        req = normalize(message, conversation=self._asked())
        assert req.operation == operation and not req.is_followup

    @pytest.mark.parametrize("message", ["2", "השני", "הטופס השני", "the second", "טופס 2"])
    def test_a_position_still_answers(self, message):
        _, res = _save(message, self._asked())
        assert res.args["numbers"] == [1, 8, 15, 22, 29, 36]

    @pytest.mark.parametrize("message", ["7 8 9", "7, 8, 9, 10, 11, 12"])
    def test_numbers_still_answer(self, message):
        req, res = _save(message, self._asked())
        assert req.operation == "save_numbers" and res.args["category"] == LUCKY
