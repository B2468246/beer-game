"""AI games through the HTTP API: pause on fatal errors, fallbacks, fake agent, records."""

import csv
import io

from support import (ROLES, answer, api_error, create_session, get_state, play_ai_game, seat_of,
                     start_ai_game, table_responder, team_records, wait_for_state)

INSTRUCTIONS = {"Retailer": "Order what the customer orders.",
                "Wholesaler": "Keep 4 extra units.", "Distributor": "", "Manufacturer": ""}


def constant_orders(weeks: int, order: int = 4) -> dict:
    return {(role, week): order for role in ROLES for week in range(1, weeks + 1)}


def test_fatal_error_pauses_until_the_instructor_resumes(client, fake_anthropic):
    orders = constant_orders(6)
    broken = {"key": True}

    def respond(body):
        if seat_of(body) == ("Wholesaler", 3) and broken["key"]:
            return api_error(401, "authentication_error")
        return answer(orders[seat_of(body)])

    fake_anthropic.responder = respond
    sid = create_session(client, rounds=6, play_mode="ai")
    start_ai_game(client, sid)

    paused = wait_for_state(client, sid, lambda s: s["pause"] is not None)
    assert paused["phase"] == "playing" and paused["current_round"] == 3
    assert paused["pause"]["kind"] == "authentication"
    assert "Resume" in paused["pause"]["detail"]

    broken["key"] = False
    assert client.post("/api/resume", params={"session_id": sid}).status_code == 200
    final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")

    records = team_records(final)
    assert final["pause"] is None
    assert [week["order"] for week in records["Wholesaler"]] == [4] * 6
    assert not any(week["ai_fallback"] for role in ROLES for week in records[role])
    # 24 decisions plus the one rejected call, which the SDK does not retry.
    assert len(fake_anthropic.requests) == 6 * 4 + 1
    assert client.post("/api/resume", params={"session_id": sid}).status_code == 400


def test_spend_limit_pauses_the_game(client, fake_anthropic):
    fake_anthropic.responder = lambda body: api_error(
        429, "rate_limit_error", "enforced_spend_limit_reached")
    sid = create_session(client, rounds=3, play_mode="ai")
    start_ai_game(client, sid)

    paused = wait_for_state(client, sid, lambda s: s["pause"] is not None)

    assert paused["pause"]["kind"] == "spend_limit"
    assert paused["rounds_data"] and not any(team_records(paused).values())

    fake_anthropic.responder = table_responder(constant_orders(3))
    client.post("/api/resume", params={"session_id": sid})
    assert wait_for_state(client, sid, lambda s: s["phase"] == "finished")


def test_transient_failure_falls_back_to_the_incoming_order(client, fake_anthropic):
    orders = constant_orders(8, order=6)

    def respond(body):
        if seat_of(body) == ("Distributor", 5):
            return api_error(529, "overloaded_error")
        return answer(orders[seat_of(body)])

    fake_anthropic.responder = respond
    final = play_ai_game(client, create_session(client, rounds=8, play_mode="ai"))

    week5 = team_records(final)["Distributor"][4]
    assert week5["ai_fallback"] is True and week5["ai_error"] == "overloaded"
    assert week5["order"] == week5["demand"] == 6
    assert final["pause"] is None
    fallbacks = [(role, w["round"]) for role in ROLES for w in team_records(final)[role]
                 if w["ai_fallback"]]
    assert fallbacks == [("Distributor", 5)]


def test_fake_ai_plays_without_a_key_or_network(start_app, fake_anthropic):
    client = start_app(BEERGAME_FAKE_AI="1")
    response = client.post("/api/sessions", json={"name": "demo",
                                                  "settings": {"rounds": 36, "play_mode": "ai"}})
    assert response.status_code == 200, response.text
    sid = response.json()["session_id"]

    final = play_ai_game(client, sid)

    records = team_records(final)
    assert fake_anthropic.requests == []
    for role in ROLES:
        assert [w["order"] for w in records[role]] == [w["demand"] for w in records[role]]
    assert final["game_meta"]["agent"]["model"] == "fake"
    assert final["ai_usage"]["session"]["calls"] == 36 * 4


def test_game_records_agent_version_instructions_and_usage(start_app, fake_anthropic):
    client = start_app(BEERGAME_PRICE_IN_PER_MTOK="2", BEERGAME_PRICE_OUT_PER_MTOK="10")
    fake_anthropic.responder = table_responder(constant_orders(4))
    sid = create_session(client, rounds=4, play_mode="ai")

    final = play_ai_game(client, sid, INSTRUCTIONS)

    meta = final["game_meta"]
    assert meta["game_num"] == 1 and meta["play_mode"] == "ai"
    assert meta["agent"] == {"model": "claude-haiku-4-5-20251001", "agent_version": "v2",
                             "prompt_version": "v2", "max_output_tokens": 700}
    (team_instructions,) = meta["instructions"].values()
    assert team_instructions == INSTRUCTIONS
    # 16 calls with 100 input and 50 output tokens each (see conftest.FakeAnthropic).
    assert final["ai_usage"]["session"] == {"calls": 16, "input_tokens": 1600,
                                            "output_tokens": 800, "estimated_cost_usd": 0.0112}

    client.post("/api/restart", params={"session_id": sid})
    assert get_state(client, sid)["game_history"][0]["meta"] == meta


def test_students_do_not_get_the_game_meta_or_usage(client, fake_anthropic):
    fake_anthropic.responder = table_responder(constant_orders(2))
    sid = create_session(client, rounds=2, play_mode="ai")
    team = start_ai_game(client, sid, INSTRUCTIONS)
    wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    client.post("/api/restart", params={"session_id": sid})

    student = client.get("/api/state", params={"session_id": sid,
                                               "player_id": team["role_map"]["Retailer"]}).json()

    assert not {"game_meta", "ai_usage", "pause"} & set(student)
    assert student["game_history"][0]["meta"] is None


def test_csv_has_controller_fallback_reasoning_and_prompt(client, fake_anthropic):
    fake_anthropic.responder = lambda body: answer(5, f"Reason for week {seat_of(body)[1]}.")
    sid = create_session(client, rounds=2, play_mode="ai")
    play_ai_game(client, sid, INSTRUCTIONS)

    rows = list(csv.DictReader(io.StringIO(
        client.get("/api/export-csv", params={"session_id": sid}).text)))

    assert len(rows) == 2 * 4
    retailer_week2 = next(r for r in rows if r["Role"] == "Retailer" and r["Round"] == "2")
    assert retailer_week2["Game"] == "1"
    assert retailer_week2["Controller"] == "ai"
    assert retailer_week2["AI Fallback"] == "no"
    assert retailer_week2["Reasoning"] == "Reason for week 2."
    assert retailer_week2["Prompt"] == INSTRUCTIONS["Retailer"]


def test_a_crashing_game_loop_ends_the_game_and_tells_the_instructor(start_app, monkeypatch):
    import beergame.game

    real_place_orders = beergame.game.place_orders

    def place_orders(ts, week, *args):
        if week == 2:
            raise RuntimeError("simulated bug")
        return real_place_orders(ts, week, *args)

    monkeypatch.setattr(beergame.game, "place_orders", place_orders)
    client = start_app(BEERGAME_FAKE_AI="1")
    sid = create_session(client, rounds=4, play_mode="ai")
    start_ai_game(client, sid)

    final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")

    assert "unexpected server error" in final["game_error"]
    assert [w["round"] for w in team_records(final)["Retailer"]] == [1]
