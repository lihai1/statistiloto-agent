"""Only an admin may edit the arguments of a paused write tool.

`edited` on /approve replaces the tool arguments, so the role comes from the
verified token. A refused edit leaves the action paused.
"""

import json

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

    def test_admin_edit_replaces_the_arguments(self, client, admin_headers, sent):
        _pause(client, admin_headers, "edit-admin")
        resp = client.post("/approve", json={"session_id": "edit-admin", "approved": True, "edited": EDITED},
                           headers=admin_headers)
        assert resp.status_code == 200
        assert [c["numbers"] for c in sent] == [[7, 8, 9, 10, 11, 12]]

    @pytest.mark.parametrize("bad", [
        {"numbers": [1, 2, 99], "category": "lucky"},
        {"numbers": [1, 2, 3], "category": "favorites"},
    ])
    def test_an_admin_edit_still_passes_the_save_checks(self, client, admin_headers, sent, bad):
        session = f"edit-admin-bad-{bad['category']}"
        _pause(client, admin_headers, session)
        resp = client.post("/approve", json={"session_id": session, "approved": True, "edited": json.dumps(bad)},
                           headers=admin_headers)
        assert resp.status_code == 200
        assert sent == []
