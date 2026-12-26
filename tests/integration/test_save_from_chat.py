"""Saving a shown result from the chat, through the real graph."""

from app.tools import saved_numbers


class TestSaveAShownForm:
    def test_generate_then_save_it_keeps_category_and_strong(self, client, paid_headers, mock_llm_store):
        mock_llm_store.get_llm().responses = ["the LLM must not plan this save"]
        sent = {}
        saved_numbers.set_mock_client({
            "save_numbers": lambda **kw: sent.update(kw) or {"id": 1, "category": kw["category"], "numbers": kw["numbers"]},
        })

        first = client.post("/chat", json={"session_id": "save-chat-1", "message": "generate 1 form"},
                            headers=paid_headers).json()
        assert "1 + 2 + 3 + 4 + 5 + 6 | Strong: 7" in first["response"]

        paused = client.post("/chat", json={"session_id": "save-chat-1", "message": "save it"},
                             headers=paid_headers).json()
        assert paused.get("paused") is True
        assert paused["action"]["tool"] == "save_numbers"
        assert paused["action"]["args"] == {
            "numbers": [1, 2, 3, 4, 5, 6], "category": "user-generated", "will_be": [7],
        }
        assert sent == {}

        done = client.post("/approve", json={"session_id": "save-chat-1", "approved": True},
                           headers=paid_headers).json()
        assert sent["category"] == "user-generated" and sent["will_be"] == [7]
        assert "1 + 2 + 3 + 4 + 5 + 6" in done["response"]

    def test_typed_numbers_after_a_form_are_lucky(self, client, paid_headers, mock_llm_store):
        client.post("/chat", json={"session_id": "save-chat-2", "message": "generate 1 form"}, headers=paid_headers)
        paused = client.post("/chat", json={"session_id": "save-chat-2", "message": "save 7 8 9 10 11 12"},
                             headers=paid_headers).json()
        assert paused["action"]["args"] == {"numbers": [7, 8, 9, 10, 11, 12], "category": "lucky"}
