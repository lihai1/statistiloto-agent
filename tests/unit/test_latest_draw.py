"""The latest draw: classification, tool, permissions and answer text."""

import os

os.environ["JWT_VERIFY"] = "false"
os.environ["LLM_MOCK"] = "true"

import grpc
import pytest

from app.capability import CapabilityConfig
from app.graphs.supervisor import direct_tool, route
from app.normalizer import normalize
from app.renderer import render_structured_result
from app.security import create_test_jwt
from app.tools import lottery_grpc

DRAW = {"draw_number": 3941, "draw_date": "2026-06-30", "numbers": [3, 8, 14, 21, 29, 35], "strong": 4}


@pytest.fixture
def one_draw():
    lottery_grpc.set_mock_client({"get_latest_draw": lambda: {"draw": DRAW}})
    yield
    lottery_grpc.set_mock_client(None)


@pytest.mark.parametrize("message", [
    "מה היו המספרים בהגרלה האחרונה?",
    "מתי הייתה ההגרלה האחרונה",
    "תוצאות הלוטו האחרונות",
    "What was the last draw?",
    "show me the latest lottery results",
    "latest winning numbers",
])
def test_asks_for_the_latest_draw(message):
    assert normalize(message).request_kind == "latest_draw"


@pytest.mark.parametrize("message", [
    "נתח את המספרים החמים ב-50 הגרלות האחרונות",
    "מספרים חמים מאז ההגרלה האחרונה",
    "hot numbers in the last 100 draws",
    "hot numbers since the last draw",
])
def test_statistics_stay_statistics(message):
    assert normalize(message).request_kind != "latest_draw"


@pytest.mark.parametrize("tier", ["free", "paid", "admin"])
def test_every_tier_may_ask(tier):
    assert "get_latest_draw" in CapabilityConfig.allowed_tools(tier)


@pytest.mark.parametrize("message,expected", [
    ("מה היו המספרים בהגרלה האחרונה?", "3 + 8 + 14 + 21 + 29 + 35 | חזק: 4"),
    ("What was the last draw?", "3 + 8 + 14 + 21 + 29 + 35 | Strong: 4"),
])
def test_answered_without_llm(one_draw, message, expected):
    state = {
        "tier": "free", "user_sub": "u1", "session_id": f"s-{len(message)}", "message": message,
        "jwt_token": create_test_jwt("u1", "free"),
    }
    assert route(state) == "direct_tool"
    lines = direct_tool(state)["response"].split("\n")
    assert expected in lines
    assert "30.06.2026" in lines[0] and "3941" in lines[0]


def test_empty_archive_is_said_plainly():
    assert render_structured_result("get_latest_draw", {"draw": None}, "he") == "עדיין אין הגרלות במערכת."


def test_not_found_means_no_draws(monkeypatch):
    class NotFound(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.NOT_FOUND

    class Stub:
        def GetLatestDraw(self, request, metadata=None):
            raise NotFound()

    monkeypatch.setattr(lottery_grpc, "_get_stub", lambda: Stub())
    assert lottery_grpc.get_latest_draw() == {"draw": None}


def test_reads_the_service_answer(monkeypatch):
    from app.gen import lottery_pb2

    class Stub:
        def GetLatestDraw(self, request, metadata=None):
            resp = lottery_pb2.GetLatestDrawResponse(draw_number=3941, numbers=DRAW["numbers"], strong=4)
            resp.draw_date.FromJsonString("2026-06-30T00:00:00Z")
            return resp

    monkeypatch.setattr(lottery_grpc, "_get_stub", lambda: Stub())
    assert lottery_grpc.get_latest_draw() == {"draw": DRAW}
