"""Only an admin may edit the arguments of a paused write tool.

`edited` on /approve replaces the tool arguments, so the role comes from the
verified token. A refused edit leaves the action paused.
"""

import json

from unittest.mock import patch

import pytest

from app.tools import saved_numbers

SAVE = {"message": "save 1 2 3 4 5 6"}
EDITED = json.dumps({"numbers": [7, 8, 9, 10, 11, 12], "category": "lucky"})


def _pause(client, headers, session_id):
    paused = client.post("/chat", json={"session_id": session_id, **SAVE}, headers=headers).json()
    assert paused.get("paused") is True


@pytest.fixture
def sent():
    calls = []
    saved_numbers.set_mock_client({
        "save_numbers": lambda **kw: calls.append(kw) or {"id": 1, "category": kw["category"], "numbers": kw["numbers"]},
    })
    return calls


class TestEditIsAdminOnly:
    @pytest.mark.parametrize("path", ["/approve", "/approve/stream"])
    def test_paid_user_edit_is_refused_and_nothing_is_saved(self, client, paid_headers, sent, path):
        session = f"edit-paid{path.replace('/', '-')}"
        _pause(client, paid_headers, session)
        resp = client.post(path, json={"session_id": session, "approved": True, "edited": EDITED}, headers=paid_headers)
        assert resp.status_code == 403
        assert "admin" in resp.json()["detail"].lower()
        assert sent == []

    def test_the_action_stays_paused_after_a_refused_edit(self, client, paid_headers, sent):
        _pause(client, paid_headers, "edit-paid-then-approve")
        client.post("/approve", json={"session_id": "edit-paid-then-approve", "approved": True, "edited": EDITED},
                    headers=paid_headers)
        done = client.post("/approve", json={"session_id": "edit-paid-then-approve", "approved": True},
                           headers=paid_headers)
        assert done.status_code == 200
        assert [c["numbers"] for c in sent] == [[1, 2, 3, 4, 5, 6]]

    @pytest.mark.parametrize("edited", [None, "", "   "])
    def test_no_edit_works_for_a_paid_user(self, client, paid_headers, sent, edited):
        session = f"edit-none-{len(str(edited))}-{edited is None}"
        _pause(client, paid_headers, session)
        resp = client.post("/approve", json={"session_id": session, "approved": True, "edited": edited},
                           headers=paid_headers)
        assert resp.status_code == 200
        assert [c["numbers"] for c in sent] == [[1, 2, 3, 4, 5, 6]]

    def test_admin_edit_shows_a_new_card_and_saves_only_after_a_plain_approve(self, client, admin_headers, sent):
        _pause(client, admin_headers, "edit-admin")
        again = client.post("/approve", json={"session_id": "edit-admin", "approved": True, "edited": EDITED},
                            headers=admin_headers).json()
        assert again.get("paused") is True
        assert again["action"]["tool"] == "save_numbers"
        assert again["action"]["args"] == {"numbers": [7, 8, 9, 10, 11, 12], "category": "lucky"}
        assert not again["action"].get("note")
        assert sent == []

        done = client.post("/approve", json={"session_id": "edit-admin", "approved": True}, headers=admin_headers)
        assert done.status_code == 200
        assert [c["numbers"] for c in sent] == [[7, 8, 9, 10, 11, 12]]

    @pytest.mark.parametrize("bad", [
        {"numbers": [1, 2, 99], "category": "lucky"},
        {"numbers": [1, 2, 3], "category": "favorites"},
    ])
    def test_a_failed_check_keeps_the_previous_action_with_a_note(self, client, admin_headers, sent, bad):
        session = f"edit-admin-bad-{bad['category']}"
        _pause(client, admin_headers, session)
        again = client.post("/approve", json={"session_id": session, "approved": True, "edited": json.dumps(bad),
                                              "lang": "he"}, headers=admin_headers).json()
        assert again.get("paused") is True
        assert again["action"]["args"] == {"numbers": [1, 2, 3, 4, 5, 6], "category": "lucky"}
        assert again["action"]["note"]
        assert sent == []


class TestAdminInstructionInWords:
    def test_the_words_reach_the_model_and_the_new_card_has_its_arguments(self, client, admin_headers, sent, mock_llm_store):
        from app.graphs import common
        _pause(client, admin_headers, "edit-words")
        seen = {}
        real = common.llm_invoke

        def spy(llm, prompt):
            seen["prompt"] = prompt
            return real(llm, prompt)

        mock_llm_store.get_llm().responses = ['{"numbers": [1, 2, 3, 4, 5, 7], "category": "lucky"}']
        mock_llm_store.get_llm().i = 0
        instruction = "תחליף את 6 ב-7"
        with patch.object(common, "llm_invoke", side_effect=spy):
            again = client.post("/approve", json={"session_id": "edit-words", "approved": True, "edited": instruction},
                                headers=admin_headers).json()
        assert instruction in seen["prompt"]
        assert '"numbers": [1, 2, 3, 4, 5, 6]' in seen["prompt"] and "save_numbers" in seen["prompt"]
        assert again.get("paused") is True
        assert again["action"]["args"] == {"numbers": [1, 2, 3, 4, 5, 7], "category": "lucky"}
        assert sent == []

        client.post("/approve", json={"session_id": "edit-words", "approved": True}, headers=admin_headers)
        assert [c["numbers"] for c in sent] == [[1, 2, 3, 4, 5, 7]]

    @pytest.mark.parametrize("reply", [
        '{"cannot_apply": "זו לא עריכה של המספרים"}',
        "אני לא יכול לעשות את זה",
        'TOOL: trigger_scraper ARGS: {}',
        '{"numbers": [1, 2, 3, 4, 5, 77], "category": "lucky"}',
    ])
    def test_an_instruction_that_cannot_be_applied_keeps_the_action(self, client, admin_headers, sent, mock_llm_store, reply):
        session = f"edit-cannot-{abs(hash(reply)) % 10000}"
        _pause(client, admin_headers, session)
        mock_llm_store.get_llm().responses = [reply]
        mock_llm_store.get_llm().i = 0
        again = client.post("/approve", json={"session_id": session, "approved": True, "edited": "תריץ את הסקרייפר"},
                            headers=admin_headers).json()
        assert again.get("paused") is True
        assert again["action"]["tool"] == "save_numbers"
        assert again["action"]["args"] == {"numbers": [1, 2, 3, 4, 5, 6], "category": "lucky"}
        assert again["action"]["note"]
        assert sent == []

    def test_changed_numbers_get_the_category_of_their_origin(self, client, admin_headers, sent, mock_llm_store):
        client.post("/chat", json={"session_id": "edit-origin", "message": "generate 1 form"}, headers=admin_headers)
        paused = client.post("/chat", json={"session_id": "edit-origin", "message": "save it"}, headers=admin_headers).json()
        assert paused["action"]["args"]["category"] == "user-generated"
        mock_llm_store.get_llm().responses = ['{"numbers": [9, 10, 11, 12, 13, 14], "category": "user-generated", "will_be": [7]}']
        mock_llm_store.get_llm().i = 0
        again = client.post("/approve", json={"session_id": "edit-origin", "approved": True, "edited": "שמור 9 עד 14"},
                            headers=admin_headers).json()
        assert again["action"]["args"] == {"numbers": [9, 10, 11, 12, 13, 14], "category": "lucky"}

    def test_the_stream_endpoint_also_ends_with_a_new_paused_card(self, client, admin_headers, sent):
        _pause(client, admin_headers, "edit-stream")
        resp = client.post("/approve/stream", json={"session_id": "edit-stream", "approved": True, "edited": EDITED},
                           headers={**admin_headers, "Accept": "text/event-stream"})
        assert resp.status_code == 200
        assert "event: paused" in resp.text and "[7, 8, 9, 10, 11, 12]" in resp.text
        assert "event: done" not in resp.text
        assert sent == []


class TestStrongNumberInAnEdit:
    def _edit(self, client, admin_headers, session, edited):
        _pause(client, admin_headers, session)
        return client.post("/approve", json={"session_id": session, "approved": True, "edited": json.dumps(edited)},
                           headers=admin_headers).json()

    def test_a_single_strong_number_is_accepted_and_saved(self, client, admin_headers, sent):
        again = self._edit(client, admin_headers, "strong-int",
                           {"numbers": [1, 2, 3, 4, 5, 6], "category": "lucky", "will_be": 5})
        assert again["action"]["args"] == {"numbers": [1, 2, 3, 4, 5, 6], "category": "lucky", "will_be": [5]}
        assert "5" in again["action"]["prompt"] and not again["action"]["note"]
        done = client.post("/approve", json={"session_id": "strong-int", "approved": True}, headers=admin_headers)
        assert done.status_code == 200 and sent[0]["will_be"] == [5]

    @pytest.mark.parametrize("will_be", [[99], 0, [1, 2], "5", [True]])
    def test_a_bad_strong_number_keeps_the_action_with_a_note(self, client, admin_headers, sent, will_be):
        again = self._edit(client, admin_headers, f"strong-bad-{abs(hash(str(will_be))) % 10000}",
                           {"numbers": [1, 2, 3, 4, 5, 6], "category": "lucky", "will_be": will_be})
        assert again["action"]["args"] == {"numbers": [1, 2, 3, 4, 5, 6], "category": "lucky"}
        assert "7" in again["action"]["note"] and sent == []

    def test_new_numbers_with_a_new_strong_number_keep_it(self, client, admin_headers, sent):
        again = self._edit(client, admin_headers, "strong-both",
                           {"numbers": [7, 8, 9, 10, 11, 12], "will_be": [3]})
        assert again["action"]["args"] == {"numbers": [7, 8, 9, 10, 11, 12], "category": "lucky", "will_be": [3]}
