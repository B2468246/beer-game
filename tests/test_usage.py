"""The cost limits hold whatever ends a game: every call that reaches the API counts.

Findings SEC-01, SEC-06, SEC-07, SEC-08, V2-03, V3-05 and V3-06 of the verification.
"""

import asyncio
import json
import threading
import time
from contextlib import contextmanager

import httpx2
import pytest

from beergame import game
from beergame.config import default_settings
from beergame.usage import DEFAULT_INPUT_TOKENS_PER_CALL, Limits, UsageMeter
from support import (DUMMY_KEY, ROLES, answer, api_error, create_session, get_state,
                     instructor_post, join_players, owner_tokens, start, start_ai_game,
                     submit_week, wait_for_state)

SERVER_KEY = {"ANTHROPIC_API_KEY": DUMMY_KEY, "BEERGAME_LOCAL": "1"}


def wait_until(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.005)


def api_in_flight(monkeypatch, outcome=None) -> tuple[list, threading.Event]:
    """Every API request waits until the returned event is set (or forever), then
    answers with outcome() if given. Returns (requests sent, event)."""
    sent, release = [], threading.Event()

    async def send(self, request, *args, **kwargs):
        sent.append(json.loads(request.content))
        while not release.is_set():
            await asyncio.sleep(0.01)
        response = outcome()
        response.request = request
        return response

    monkeypatch.setattr(httpx2.AsyncClient, "send", send)
    return sent, release


@contextmanager
def instructor_socket(client, sid):
    with client.websocket_connect(f"/ws?session_id={sid}") as ws:
        ws.send_text(json.dumps({"owner_token": owner_tokens[sid]}))
        assert ws.receive_json()["type"] == "ready"
        yield ws


def receive_until(ws, msg_type, limit=200):
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == msg_type:
            return msg
    raise AssertionError(f"no {msg_type} message")


# ── Calls cut off by End game (SEC-01, V2-03) ────────────────────────────────

def test_calls_cut_off_by_end_game_count_against_the_cap(start_app, monkeypatch):
    client = start_app(**SERVER_KEY, BEERGAME_MAX_AI_CALLS="8")
    sent, _ = api_in_flight(monkeypatch)
    sid = create_session(client, play_mode="ai", rounds=2)
    start_ai_game(client, sid)
    wait_until(lambda: len(sent) == len(ROLES))

    with instructor_socket(client, sid) as ws:
        assert instructor_post(client, sid, "/api/end").status_code == 200
        finished = receive_until(ws, "game_finished")

    usage = get_state(client, sid)["ai_usage"]
    assert usage["server"]["calls"] == usage["session"]["calls"] == 4
    assert usage["limits"]["calls_left"] == 4 and usage["limits"]["calls_reserved"] == 0
    # Nobody knows what the cut-off calls used: they count at the full output budget.
    assert usage["session"]["output_tokens"] == 4 * 2000
    # The results screen gets the figures after the reservation was released.
    assert finished["ai_usage"]["limits"] == usage["limits"]


# ── The games limit survives Remove all players (SEC-08) ─────────────────────

def test_remove_all_players_does_not_reset_the_games_limit(client):
    sid = create_session(client, play_mode="human", rounds=1, total_games=1)
    join_players(client, sid, 4)
    (team,) = start(client, sid)["teams"]
    submit_week(client, sid, team, 1, {(role, 1): 4 for role in ROLES})
    wait_for_state(client, sid, lambda s: s["phase"] == "finished")

    assert instructor_post(client, sid, "/api/kick-all").status_code == 200
    join_players(client, sid, 4, prefix="Again")
    refused = instructor_post(client, sid, "/api/start")

    assert refused.status_code == 409 and "All 1 game" in refused.json()["error"]
    state = get_state(client, sid)
    assert state["phase"] == "lobby" and state["game_num"] == 0
    assert all(p["games_remaining"] == 0 for p in state["players"].values())


# ── Refused calls and the hard stop (SEC-06) ─────────────────────────────────

def test_calls_the_api_refuses_are_not_counted(start_app, fake_anthropic):
    client = start_app(**SERVER_KEY, BEERGAME_MAX_AI_CALLS="8")
    fake_anthropic.responder = lambda body: api_error(401, "authentication_error")
    sid = create_session(client, play_mode="ai", rounds=2)
    start_ai_game(client, sid)

    for _ in range(3):
        wait_for_state(client, sid, lambda s: s["pause"] is not None)
        if len(fake_anthropic.requests) < 12:
            assert instructor_post(client, sid, "/api/resume").status_code == 200
            wait_until(lambda: get_state(client, sid)["pause"] is not None
                       or len(fake_anthropic.requests) >= 12)
    fake_anthropic.responder = lambda body: answer(4)
    instructor_post(client, sid, "/api/resume")
    final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")

    assert len(fake_anthropic.requests) > 8
    usage = final["ai_usage"]
    assert usage["server"]["calls"] == usage["session"]["calls"] == 8
    assert usage["limits"]["calls_left"] == 0


def test_a_call_without_a_reserved_call_must_fit_the_limits():
    meter = UsageMeter(limits=Limits(max_calls=3))

    assert meter.reserve("a", 2) is None
    assert meter.start_call("a") and meter.start_call("a")
    assert meter.start_call("b")              # the last call of the cap
    assert not meter.start_call("a")          # reservation used up and the cap reached
    meter.refund_call("b")                    # the API refused it: not billed
    assert meter.start_call("a")
    assert meter.total_report()["calls"] == 3


def test_a_refused_call_goes_back_to_the_reservation():
    meter = UsageMeter(limits=Limits(max_calls=10))
    meter.reserve("a", 4)

    meter.start_call("a")
    meter.refund_call("a")

    assert meter.limits_report()["calls_reserved"] == 4
    assert meter.session_report("a")["calls"] == 0


# ── The worst case of calls without an answer (R-SEC-01a) ────────────────────

def test_calls_cut_off_before_any_answer_count_the_assumed_input_each():
    meter = UsageMeter(limits=Limits(max_calls=1000, budget_usd=1.0))
    meter.reserve("s", 20)
    for _ in range(20):
        meter.start_call("s")
    for _ in range(20):
        meter.cut_off_call("s")

    assert meter.total.input_tokens == 20 * DEFAULT_INPUT_TOKENS_PER_CALL
    assert meter.total.output_tokens == 20 * 700


def test_calls_in_flight_do_not_dilute_the_average_input():
    meter = UsageMeter(limits=Limits(max_calls=1000, budget_usd=1.0))
    for _ in range(2):                    # two answered calls of 1,000 input tokens
        meter.start_call("s")
        meter.finish_call("s", 1000, 100)
    for _ in range(6):                    # six calls still waiting for their answer
        meter.start_call("s")

    assert meter.projected_cost_usd(1) == pytest.approx((1000 * 1.0 + 700 * 5.0) / 1e6)
    for _ in range(6):
        meter.cut_off_call("s")
    assert meter.total.input_tokens == 2 * 1000 + 6 * 1000
    # The cut-off calls are bookings, not measurements: the average stays at 1,000.
    assert meter.projected_cost_usd(1) == pytest.approx((1000 * 1.0 + 700 * 5.0) / 1e6)


# ── Calls in flight count against the budget (R-SEC-01a-INFLIGHT) ────────────

WORST_CALL_USD = (DEFAULT_INPUT_TOKENS_PER_CALL * 1.0 + 700 * 5.0) / 1e6


def test_calls_in_flight_count_against_the_budget():
    meter = UsageMeter(limits=Limits(max_calls=10_000, budget_usd=round(40 * WORST_CALL_USD, 6)))
    assert meter.reserve("a", 40) is None
    for _ in range(20):
        assert meter.start_call("a")

    # 20 calls in flight and 20 reserved: the budget is used up until they end.
    assert "AI budget" in meter.reserve("b", 20)
    assert meter.limits_report()["budget_left_usd"] == 0
    for _ in range(20):
        meter.cut_off_call("a")
    for _ in range(20):
        assert meter.start_call("a")
        meter.cut_off_call("a")
    meter.release("a")

    # Every call at its worst case still fits the budget.
    booked = meter.prices.cost_usd(meter.total.input_tokens, meter.total.output_tokens)
    assert booked == pytest.approx(40 * WORST_CALL_USD)
    assert booked <= meter.limits.budget_usd + 1e-9


def test_the_budget_left_counts_calls_in_flight_until_they_end():
    meter = UsageMeter(limits=Limits(max_calls=100, budget_usd=1.0))
    assert meter.start_call("s") and meter.start_call("s") and meter.start_call("s")
    assert meter.limits_report()["budget_left_usd"] == pytest.approx(1.0 - 3 * WORST_CALL_USD)

    meter.finish_call("s", 1000, 100)    # answered: its real cost
    meter.refund_call("s")               # an error answer: nothing
    meter.cut_off_call("s")              # no answer: the worst case at the average input

    worst_at_average = (1000 * 1.0 + 700 * 5.0) / 1e6
    assert meter.limits_report()["budget_left_usd"] == pytest.approx(
        1.0 - (1000 * 1.0 + 100 * 5.0) / 1e6 - worst_at_average, abs=1e-4)
    assert meter.check_capacity(1) is None


@pytest.mark.asyncio
async def test_calls_of_the_demo_agent_do_not_stay_in_flight():
    from beergame.agents import AgentRuntime, Seat

    meter = UsageMeter(limits=Limits(max_calls=100, budget_usd=WORST_CALL_USD))
    ai = AgentRuntime(api_key=None, model="m", max_output_tokens=700, fake=True, meter=meter)
    seat = Seat(view={"role": "Retailer", "incoming_order": 4}, history=[], instructions="",
                settings={})

    for _ in range(5):
        await ai.decide(seat, "s")

    assert meter.limits_report()["budget_left_usd"] == pytest.approx(WORST_CALL_USD)
    assert meter.check_capacity(1) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("network_error, kind, attempts, billable", [
    # The request may have reached the API (R-SEC-01a-RETRIES): it is not sent again,
    # and it counts at its worst case.
    (httpx2.ReadTimeout, "timeout", 1, True),
    (httpx2.ReadError, "connection", 1, True),
    (httpx2.RemoteProtocolError, "connection", 1, True),
    # It never left this server (connection refused, a DNS failure): the SDK retries it,
    # and when every attempt fails nothing was billed, so the call is taken back.
    (httpx2.ConnectError, "connection", 4, False),
    (httpx2.ConnectTimeout, "timeout", 4, False),
    (httpx2.PoolTimeout, "timeout", 4, False),
])
async def test_a_call_without_an_answer_counts_its_worst_case(fake_anthropic, network_error,
                                                              kind, attempts, billable):
    from beergame.agents import AgentRuntime, Seat

    def no_answer(body):
        raise network_error("no answer")

    fake_anthropic.responder = no_answer
    meter = UsageMeter(limits=Limits(max_calls=10))
    meter.reserve("s", 2)
    ai = AgentRuntime(api_key=DUMMY_KEY, model="m", max_output_tokens=700, fake=False,
                      meter=meter)
    view = {"week": 5, "role": "Retailer", "incoming_order": 6, "incoming_shipment": 4,
            "on_hand": 3, "backlog": 0, "in_transit": 8, "in_transit_by_week": [4, 4],
            "in_production": 0, "on_order": 8, "inventory_position": 11, "cost_so_far": 6.0}
    seat = Seat(view=view, history=[], instructions="", settings=default_settings())

    decision = await ai.decide(seat, "s")

    assert (decision.ai_fallback, decision.ai_error, decision.order) == (True, kind, 6)
    assert len(fake_anthropic.requests) == attempts
    assert meter.session_report("s") == meter.total_report()
    assert meter.in_flight == {}
    if billable:
        # At most one request may have reached the API and been billed: one call at its
        # worst case.
        assert meter.total_report()["calls"] == 1
        assert meter.total.input_tokens == DEFAULT_INPUT_TOKENS_PER_CALL
        assert meter.total.output_tokens == 700
        assert meter.limits_report()["calls_reserved"] == 1
    else:
        assert (meter.total.calls, meter.total.input_tokens, meter.total.output_tokens) == (0, 0, 0)
        assert meter.limits_report()["calls_reserved"] == 2   # back in the reservation


@pytest.mark.asyncio
async def test_the_game_pauses_when_the_cap_is_reached_mid_game():
    from beergame.agents import AgentRuntime, AgentUnavailableError, Seat

    meter = UsageMeter(limits=Limits(max_calls=1))
    ai = AgentRuntime(api_key=None, model="m", max_output_tokens=700, fake=True, meter=meter)
    seat = Seat(view={"role": "Retailer", "incoming_order": 4}, history=[], instructions="",
                settings={})

    await ai.decide(seat, "s")
    with pytest.raises(AgentUnavailableError) as raised:
        await ai.decide(seat, "s")

    assert raised.value.kind == "limit"
    assert "End the game" in raised.value.detail


# ── An instructor's own key (SEC-07) ─────────────────────────────────────────

def test_games_on_an_instructors_own_key_leave_the_server_limits_alone(start_app, fake_anthropic):
    client = start_app(ANTHROPIC_API_KEY=DUMMY_KEY, BEERGAME_ACCESS_CODE="code",
                       BEERGAME_ALLOW_UI_KEY="1", BEERGAME_MAX_AI_CALLS="8")
    client.headers["X-Access-Code"] = "code"
    fake_anthropic.responder = lambda body: answer(4)
    response = client.post("/api/sessions", json={"api_key": "sk-ant-own-test-key",
                                                  "settings": {"play_mode": "ai", "rounds": 3}})
    own = response.json()["session_id"]
    owner_tokens[own] = response.json()["owner_token"]

    start_ai_game(client, own)
    final = wait_for_state(client, own, lambda s: s["phase"] == "finished")

    assert final["ai_usage"]["session"]["calls"] == 12
    assert final["ai_usage"]["server"]["calls"] == 0
    assert final["ai_usage"]["limits"]["calls_left"] == 8
    server_key = create_session(client, play_mode="ai", rounds=2)
    start_ai_game(client, server_key)
    assert wait_for_state(client, server_key, lambda s: s["phase"] == "finished")


# ── Pause, and shutting down (V3-05, V3-06) ──────────────────────────────────

def test_an_ai_failure_during_an_instructor_pause_is_shown(start_app, monkeypatch):
    client = start_app(**SERVER_KEY)
    sent, release = api_in_flight(monkeypatch, lambda: api_error(401, "authentication_error"))
    sid = create_session(client, play_mode="ai", rounds=2)
    start_ai_game(client, sid)
    wait_until(lambda: len(sent) == 4)

    assert instructor_post(client, sid, "/api/pause").status_code == 200
    since = get_state(client, sid)["pause"]["since"]
    release.set()

    paused = wait_for_state(client, sid, lambda s: s["pause"]["reason"] == "ai_unavailable")
    assert paused["pause"]["kind"] == "authentication"
    assert paused["pause"]["since"] == since
    assert instructor_post(client, sid, "/api/pause").status_code == 409


def test_shutting_down_stops_running_games_before_the_ai_runtime(monkeypatch):
    from fastapi.testclient import TestClient

    from server import app

    monkeypatch.setenv("BEERGAME_FAKE_AI", "1")
    with TestClient(app) as client:
        sid = create_session(client, play_mode="mixed", rounds=3)
        join_players(client, sid, 1)
        start(client, sid)
        wait_for_state(client, sid, lambda s: s["open_week"] is not None)
        assert sid in game.running_games

    assert sid not in game.running_games
