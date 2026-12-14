"""Attacks from the access review (AC-01 to AC-16, M8, M10, UX-03) must now fail.

Adapted from the review scripts attack_ai.py, human_spoof.py and overlap.py. Each test
plays the attacker with plain HTTP calls or a WebSocket, as anyone who finds the site
could, and checks that the server refuses.
"""

import json
from contextlib import contextmanager

import pytest
from starlette.websockets import WebSocketDisconnect

from support import (DUMMY_KEY, ROLES, as_instructor, as_player, create_session, get_state,
                     instructor_post, join_players, owner_tokens, player_post, player_secrets,
                     start, start_ai_game, submit_week, wait_for_state)

INSTRUCTOR_ROUTES = ["/api/settings", "/api/start", "/api/begin", "/api/pause", "/api/resume",
                     "/api/advance", "/api/end", "/api/restart", "/api/new-game", "/api/kick-all"]
XSS_NAME = "<img src=x onerror=alert(document.title)>"


def human_game(client, players=4, **settings):
    """A running human game (week 1 open) and its teams."""
    sid = create_session(client, play_mode="human", **{"rounds": 2, **settings})
    join_players(client, sid, players)
    teams = start(client, sid)["teams"]
    wait_for_state(client, sid, lambda s: s["phase"] == "playing" and s["current_round"] == 1)
    return sid, teams


@contextmanager
def subscribed(client, sid, hello, **kwargs):
    """A WebSocket to the session that has sent `hello` as its first message."""
    with client.websocket_connect(f"/ws?session_id={sid}", **kwargs) as ws:
        ws.send_text(json.dumps(hello))
        yield ws


def receive_until(ws, msg_type, limit=100):
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == msg_type:
            return msg
    raise AssertionError(f"no {msg_type} message")


# ── Recon helpers are off (AC-13) ────────────────────────────────────────────

@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_documentation_is_not_served(client, path):
    assert client.get(path).status_code == 404


# ── Instructor access code (AC-01) ───────────────────────────────────────────

def test_access_code_guards_every_instructor_route(start_app):
    client = start_app(ANTHROPIC_API_KEY=DUMMY_KEY, BEERGAME_ACCESS_CODE="open sesame 42")

    assert client.get("/api/config").json()["access_code_required"] is True
    assert client.post("/api/sessions", json={}).status_code == 401
    assert client.get("/api/sessions").status_code == 401
    assert client.post("/api/login", headers={"X-Access-Code": "wrong"}).status_code == 401
    assert client.post("/api/login", headers={"X-Access-Code": "open sesame 42"}).status_code == 200

    client.headers["X-Access-Code"] = "open sesame 42"
    sid = create_session(client, rounds=2)
    del client.headers["X-Access-Code"]
    # The owner token alone is not enough once the code is required.
    for path in INSTRUCTOR_ROUTES:
        assert instructor_post(client, sid, path).status_code == 401, path
    assert client.get("/api/state", params={"session_id": sid},
                      headers=as_instructor(sid)).status_code == 401


def test_repeated_wrong_codes_are_blocked_per_client(start_app):
    client = start_app(BEERGAME_ACCESS_CODE="right", BEERGAME_TRUST_PROXY="1")

    for _ in range(10):
        assert client.post("/api/login", headers={"X-Access-Code": "guess"}).status_code == 401

    assert client.post("/api/login", headers={"X-Access-Code": "right"}).status_code == 429
    # Behind a trusted proxy the address is the last X-Forwarded-For hop, the one the
    # proxy adds; a hop the client puts in front does not get it unblocked.
    spoofed = {"X-Access-Code": "right", "X-Forwarded-For": "203.0.113.9, testclient"}
    assert client.post("/api/login", headers=spoofed).status_code == 429
    other = {"X-Access-Code": "right", "X-Forwarded-For": "203.0.113.9"}
    assert client.post("/api/login", headers=other).status_code == 200


# ── Server key and AI availability (AC-02, UX-08) ────────────────────────────

def test_the_browser_cannot_set_or_replace_the_key(client):
    sid = create_session(client, rounds=2)

    response = instructor_post(client, sid, "/api/api-key", {"api_key": "sk-ant-attacker-key"})
    assert response.status_code == 403
    response = client.post("/api/sessions", json={"api_key": "sk-ant-attacker-key"})
    assert response.status_code == 403


def test_without_a_key_only_human_mode_is_offered(start_app):
    client = start_app()

    config = client.get("/api/config").json()
    assert config["ai"]["available"] is False
    assert "no Anthropic API key" in config["ai"]["reason"]
    assert client.post("/api/sessions", json={"settings": {"play_mode": "ai"}}).status_code == 422

    sid = create_session(client, rounds=1)
    state = get_state(client, sid)
    assert state["settings"]["play_mode"] == "human"
    assert state["ai"] == {"available": False, "reason": config["ai"]["reason"]}
    response = instructor_post(client, sid, "/api/settings", {"play_mode": "ai"})
    assert response.status_code == 422 and "no Anthropic API key" in response.json()["error"]

    join_players(client, sid, 4)
    (team,) = start(client, sid)["teams"]
    submit_week(client, sid, team, 1, {(role, 1): 4 for role in ROLES})
    assert wait_for_state(client, sid, lambda s: s["phase"] == "finished")


def test_a_server_key_without_an_access_code_is_not_used(start_app, fake_anthropic):
    client = start_app(ANTHROPIC_API_KEY=DUMMY_KEY)

    config = client.get("/api/config").json()
    assert config["access_code_required"] is False
    assert config["ai"]["available"] is False
    assert "no instructor access code" in config["ai"]["reason"]
    sid = create_session(client, rounds=2)
    assert get_state(client, sid)["settings"]["play_mode"] == "human"
    assert fake_anthropic.requests == []


@pytest.mark.parametrize("env", [
    {"ANTHROPIC_API_KEY": DUMMY_KEY, "BEERGAME_ACCESS_CODE": "code"},
    {"ANTHROPIC_API_KEY": DUMMY_KEY, "BEERGAME_LOCAL": "1"},
    {"BEERGAME_FAKE_AI": "1"},
])
def test_ai_is_available_with_a_protected_key_or_the_fake_agent(start_app, env):
    client = start_app(**env)

    assert client.get("/api/config").json()["ai"] == {"available": True, "reason": None}


def test_a_key_from_the_browser_serves_only_that_instructors_sessions(start_app, fake_anthropic):
    client = start_app(BEERGAME_ALLOW_UI_KEY="1")
    fake_anthropic.responder = lambda body: json.dumps({"reasoning": "ok", "order": 4})

    assert client.get("/api/config").json()["ui_key_allowed"] is True
    assert client.post("/api/sessions", json={"api_key": "not a key"}).status_code == 422
    response = client.post("/api/sessions", json={"api_key": "sk-ant-own-test-key",
                                                  "settings": {"play_mode": "ai", "rounds": 1}})
    assert response.status_code == 200
    own = response.json()["session_id"]
    owner_tokens[own] = response.json()["owner_token"]
    other = create_session(client, rounds=1)

    assert get_state(client, own)["ai"]["available"] is True
    assert get_state(client, other)["ai"]["available"] is False
    start_ai_game(client, own)
    wait_for_state(client, own, lambda s: s["phase"] == "finished")
    assert {h["authorization"] for h in fake_anthropic.headers} == {"Bearer sk-ant-own-test-key"}
    assert "sk-ant-own-test-key" not in json.dumps(get_state(client, own))


# ── Owner tokens (AC-08, AC-10) ──────────────────────────────────────────────

def test_the_session_list_shows_only_sessions_this_browser_owns(client):
    mine = create_session(client, rounds=2)
    theirs = create_session(client, rounds=2)

    def listed(*sids):
        tokens = ",".join(owner_tokens[sid] for sid in sids)
        response = client.get("/api/sessions", headers={"X-Owner-Tokens": tokens})
        return [s["session_id"] for s in response.json()["sessions"]]

    assert client.get("/api/sessions").json()["sessions"] == []
    assert listed(mine) == [mine]
    assert sorted(listed(mine, theirs)) == sorted([mine, theirs])


def test_another_instructor_cannot_read_change_or_delete_a_session(client):
    victim = create_session(client, rounds=2)
    attacker = create_session(client, rounds=2)
    foreign = {"X-Owner-Token": owner_tokens[attacker]}
    params = {"session_id": victim}

    for path in INSTRUCTOR_ROUTES:
        assert client.post(path, params=params, json={}, headers=foreign).status_code == 403, path
    assert client.get("/api/state", params=params, headers=foreign).status_code == 403
    assert client.get("/api/export-csv", params=params, headers=foreign).status_code == 403
    assert client.delete(f"/api/sessions/{victim}", headers=foreign).status_code == 403
    assert client.get("/api/state", params=params).status_code == 401
    assert get_state(client, victim)["phase"] == "lobby"


def test_tokens_and_secrets_are_never_sent_back(client):
    sid, _ = human_game(client)

    state = json.dumps(get_state(client, sid))
    sessions = json.dumps(client.get("/api/sessions",
                                     headers={"X-Owner-Tokens": owner_tokens[sid]}).json())

    for text in (state, sessions):
        assert owner_tokens[sid] not in text and "owner_token_hash" not in text
        assert "secret" not in text


# ── Students (AC-09, AC-12, UX-03, AC-15) ────────────────────────────────────

def test_students_cannot_run_the_session(client):
    sid = create_session(client, rounds=2)
    (pid,) = join_players(client, sid, 1)
    params = {"session_id": sid}

    for path in INSTRUCTOR_ROUTES:
        assert client.post(path, params=params, json={}, headers=as_player(pid)).status_code == 403
    assert client.get("/api/export-csv", params=params, headers=as_player(pid)).status_code == 403
    assert get_state(client, sid)["phase"] == "lobby"


def test_student_actions_need_the_player_secret(client):
    sid = create_session(client, play_mode="ai", rounds=2)
    pids = join_players(client, sid, 4)
    start(client, sid)
    params = {"session_id": sid}

    for path in ["/api/lock-in", "/api/unlock", "/api/ready", "/api/submit-order"]:
        assert client.post(path, params=params, json={"player_id": pids[0]}).status_code == 401
        wrong = {"X-Player-Secret": "guessed"}
        assert client.post(path, params=params, json={}, headers=wrong).status_code == 401
    assert get_state(client, sid)["progress"]["locked_in"] == 0


def test_ready_students_do_not_start_the_ai_game(client, fake_anthropic):
    sid = create_session(client, play_mode="ai", rounds=2)
    pids = join_players(client, sid, 4)
    start(client, sid)

    for pid in pids:
        assert player_post(client, sid, pid, "/api/lock-in", {"custom_prompts": {}}).status_code == 200
        assert player_post(client, sid, pid, "/api/ready").status_code == 200

    state = get_state(client, sid)
    assert state["phase"] == "designing" and state["progress"]["ready"] == 4
    assert fake_anthropic.requests == []


def test_a_name_cannot_take_over_another_players_seat(client):
    sid = create_session(client, rounds=2)
    (alice,) = join_players(client, sid, 1, prefix="Alice")
    params = {"session_id": sid}

    taken = client.post("/api/join", params=params, json={"name": "alice 1"})
    assert taken.status_code == 409 and "player_secret" not in taken.text
    again = client.post("/api/join", params=params,
                        json={"name": "Alice 1", "player_secret": player_secrets[alice]})
    assert again.json()["player_id"] == alice and again.json()["rejoined"] is True


@pytest.mark.parametrize("name", [XSS_NAME, "x" * 41, "", "   ", 42, "nul\x00byte"])
def test_bad_names_are_refused(client, name):
    sid = create_session(client, rounds=2)

    response = client.post("/api/join", params={"session_id": sid}, json={"name": name})

    assert response.status_code == 422
    assert get_state(client, sid)["progress"]["players"] == 0


def test_session_names_are_checked(client):
    response = client.post("/api/sessions", json={"name": "<script>alert(1)</script>"})
    assert response.status_code == 422


def test_unknown_or_missing_session_gives_404_not_500(client):
    for path in ["/api/settings", "/api/join", "/api/start", "/api/submit-order"]:
        assert client.post(path, json={}).status_code == 404, path
        assert client.post(path, params={"session_id": "nope"}, json={}).status_code == 404
    assert client.get("/api/state").status_code == 404
    assert client.get("/api/join-info", params={"session_id": "nope"}).status_code == 404


def test_join_info_is_public_and_small(client):
    sid = create_session(client, rounds=2)
    join_players(client, sid, 2)

    info = client.get("/api/join-info", params={"session_id": sid}).json()

    assert info == {"name": "test", "phase": "lobby", "player_count": 2, "joinable": True}


# ── Human orders (M8) ────────────────────────────────────────────────────────

def test_spoofed_human_orders_are_refused(client):
    sid, (team,) = human_game(client)
    retailer = team["role_map"]["Retailer"]
    wholesaler = team["role_map"]["Wholesaler"]

    def order(pid, body):
        return player_post(client, sid, pid, "/api/submit-order", body)

    assert client.post("/api/submit-order", params={"session_id": sid},
                       json={"role": "Retailer", "round": 1, "order": 4}).status_code == 401
    assert order(wholesaler, {"role": "Retailer", "round": 1, "order": 500}).status_code == 403
    assert order(retailer, {"role": "Hacker", "round": 1, "order": 4}).status_code == 403
    assert order(retailer, {"role": ["Retailer"], "round": 1, "order": 4}).status_code == 403
    for bad in ["1e999", 999, 201, -1, 4.5, None, True]:
        assert order(retailer, {"role": "Retailer", "round": 1, "order": bad}).status_code == 422
    assert order(retailer, {"role": "Retailer", "round": 2, "order": 4}).status_code == 409
    assert order(retailer, {"role": "Retailer", "order": 4}).status_code == 409

    accepted = order(retailer, {"role": "Retailer", "round": 1, "order": 200})
    assert accepted.json()["orders_received"] == 1
    assert get_state(client, sid)["current_round"] == 1


# ── Validation and limits (AC-05, AC-06, AC-11) ──────────────────────────────

@pytest.mark.parametrize("update", [
    {"rounds": 1000}, {"rounds": "abc"}, {"rounds": -5}, {"rounds": 2.5}, {"rounds": True},
    {"play_mode": "evil"}, {"holding_cost": "x"}, {"backlog_cost": 11},
    {"demand_type": "chaos"}, {"total_games": 6}, {"show_total_weeks": "yes"},
    {"factory_incoming_placeholder": 4}, {"lead_time": 0}, {"unknown": 1},
    {"demand_type": "step_variance"}, {"warm_up_weeks": -1}, {"demand_seed": 1.5},
    {"individual_prizes": 1}, {"demand_mean": "high"},
])
def test_invalid_settings_are_refused_and_change_nothing(client, update):
    sid = create_session(client, rounds=12)
    before = get_state(client, sid)["settings"]

    response = instructor_post(client, sid, "/api/settings", {"rounds": 20, **update})

    assert response.status_code == 422 and response.json()["error"]
    assert get_state(client, sid)["settings"] == before


def test_settings_bounds_come_from_the_environment(start_app):
    client = start_app(BEERGAME_MAX_ROUNDS="40", BEERGAME_MAX_GAMES_PER_SESSION="2")
    sid = create_session(client)

    assert get_state(client, sid)["settings"]["total_games"] == 2
    assert instructor_post(client, sid, "/api/settings", {"rounds": 40}).status_code == 200
    assert instructor_post(client, sid, "/api/settings", {"rounds": 41}).status_code == 422
    assert client.get("/api/config").json()["limits"]["max_rounds"] == 40


def test_settings_cannot_change_once_teams_are_formed(client):
    sid, _ = human_game(client)

    assert instructor_post(client, sid, "/api/settings", {"rounds": 5}).status_code == 409


def test_long_instructions_are_refused(start_app):
    client = start_app(BEERGAME_FAKE_AI="1", BEERGAME_MAX_PROMPT_CHARS="100")
    sid = create_session(client, play_mode="ai", rounds=2)
    pids = join_players(client, sid, 4)
    team = start(client, sid)["teams"][0]
    role = next(r for r, p in team["role_map"].items() if p == pids[0])

    too_long = {"custom_prompts": {role: "x" * 101}}
    assert player_post(client, sid, pids[0], "/api/lock-in", too_long).status_code == 422
    fits = {"custom_prompts": {role: "x" * 100}}
    assert player_post(client, sid, pids[0], "/api/lock-in", fits).status_code == 200


def test_large_bodies_are_refused(client):
    sid = create_session(client, rounds=2)

    response = client.post("/api/join", params={"session_id": sid}, json={"name": "x" * 70_000})

    assert response.status_code == 413


def test_players_and_sessions_are_capped(start_app):
    client = start_app(BEERGAME_MAX_PLAYERS="2", BEERGAME_MAX_SESSIONS="1")
    sid = create_session(client, rounds=2)
    join_players(client, sid, 2)

    response = client.post("/api/join", params={"session_id": sid}, json={"name": "Third"})
    assert response.status_code == 409
    assert client.post("/api/sessions", json={}).status_code == 409


# ── Overlapping games and repeated games (AC-04, AC-05) ──────────────────────

def test_no_reset_or_second_loop_while_a_game_runs(client):
    sid, _ = human_game(client)

    for path in ["/api/restart", "/api/new-game", "/api/kick-all", "/api/begin", "/api/start"]:
        assert instructor_post(client, sid, path).status_code == 409, path
    assert client.delete(f"/api/sessions/{sid}", headers=as_instructor(sid)).status_code == 409
    state = get_state(client, sid)
    assert state["phase"] == "playing" and state["progress"]["players"] == 4


def test_games_per_session_are_enforced(client):
    sid, (team,) = human_game(client, rounds=1, total_games=1)
    submit_week(client, sid, team, 1, {(role, 1): 4 for role in ROLES})
    wait_for_state(client, sid, lambda s: s["phase"] == "finished")

    for path in ["/api/restart", "/api/new-game"]:
        response = instructor_post(client, sid, path)
        assert response.status_code == 409 and "All 1 game" in response.json()["error"]


# ── AI call reservation and the usage view (LLM-07) ──────────────────────────

def test_a_game_that_would_exceed_the_call_cap_is_refused_kindly(start_app):
    client = start_app(BEERGAME_FAKE_AI="1", BEERGAME_MAX_AI_CALLS="8")
    big = create_session(client, play_mode="ai", rounds=3)
    join_players(client, big, 4)

    refused = instructor_post(client, big, "/api/start")
    assert refused.status_code == 409
    assert "needs up to 12 AI calls, but only 8 of 8 are left" in refused.json()["error"]
    assert "human mode still works" in refused.json()["error"]
    assert get_state(client, big)["phase"] == "lobby"

    small = create_session(client, play_mode="ai", rounds=2)
    start_ai_game(client, small)
    final = wait_for_state(client, small, lambda s: s["phase"] == "finished")
    assert final["ai_usage"]["session"]["calls"] == 8
    assert final["ai_usage"]["limits"]["calls_left"] == 0
    assert final["ai_usage"]["limits"]["calls_reserved"] == 0

    again = create_session(client, play_mode="ai", rounds=1)
    join_players(client, again, 4, prefix="Other")
    assert instructor_post(client, again, "/api/start").status_code == 409


def test_a_reservation_holds_calls_until_the_game_ends():
    from beergame.usage import Limits, UsageMeter

    meter = UsageMeter(limits=Limits(max_calls=12))

    assert meter.reserve("a", 8) is None
    assert "only 4 of 12 are left" in meter.reserve("b", 8)
    for _ in range(3):
        assert meter.start_call("a")
    assert meter.limits_report()["calls_left"] == 4
    meter.release("a")
    assert meter.limits_report()["calls_left"] == 9
    assert meter.reserve("b", 8) is None


def test_the_budget_counts_reserved_calls():
    from beergame.usage import Limits, UsageMeter

    meter = UsageMeter(limits=Limits(budget_usd=0.012), max_output_tokens=700)

    assert meter.reserve("a", 2) is None          # about $0.005 per call at most
    assert "AI budget" in meter.reserve("b", 1)


# ── What each browser receives (AC-08, M10) ──────────────────────────────────

def test_students_get_only_their_own_seat_during_play(client):
    sid, teams = human_game(client, players=8)
    own, other = teams
    me = own["role_map"]["Wholesaler"]

    state = get_state(client, sid, player_id=me)
    assert set(state["players"]) == {me}
    assert [t["id"] for t in state["teams"]] == [own["id"]]
    assert not {"game_meta", "ai_usage", "pause", "ai", "name"} & set(state)

    for team in teams:
        submit_week(client, sid, team, 1, {(role, 1): 4 for role in ROLES})
    wait_for_state(client, sid, lambda s: s["current_round"] == 2)
    state = get_state(client, sid, player_id=me)

    assert list(state["rounds_data"]) == [own["id"]]
    rows = state["rounds_data"][own["id"]]
    assert "demand" in rows["Wholesaler"][0] and "cost" in rows["Wholesaler"][0]
    for role in ["Retailer", "Distributor", "Factory"]:
        assert set(rows[role][0]) == {"round", "pipeline_detail"}, role
    (summary,) = state["teams_summary"]
    assert summary["id"] == own["id"] and "total_cost" not in summary
    retailer = next(r for r in summary["roles"] if r["role"] == "Retailer")
    assert "cost" not in retailer and set(retailer["rounds"][0]) == {"round", "pipeline_detail"}


def test_after_the_game_students_see_their_team_and_other_teams_costs(client):
    sid, teams = human_game(client, players=8, rounds=1)
    own, other = teams
    me = own["role_map"]["Distributor"]
    for team in teams:
        submit_week(client, sid, team, 1, {(role, 1): 4 for role in ROLES})
    wait_for_state(client, sid, lambda s: s["phase"] == "finished")

    state = get_state(client, sid, player_id=me)

    summaries = {t["id"]: t for t in state["teams_summary"]}
    assert set(summaries) == {own["id"], other["id"]}
    assert all("demand" in r["rounds"][0] for r in summaries[own["id"]]["roles"])
    assert all("rounds" not in r for r in summaries[other["id"]]["roles"])
    assert "members" not in summaries[other["id"]]
    assert list(state["rounds_data"]) == [own["id"]]


def test_websocket_needs_a_secret_and_the_same_origin(client):
    sid = create_session(client, rounds=2)
    (pid,) = join_players(client, sid, 1)

    for hello in [{"player_secret": "guessed"}, {"owner_token": "guessed"}, {}]:
        with subscribed(client, sid, hello) as ws:
            assert ws.receive_json() == {"type": "error", "message": "unauthorized"}
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_json()
            assert closed.value.code == 4401

    with pytest.raises(WebSocketDisconnect):
        with subscribed(client, sid, {"player_secret": player_secrets[pid]},
                        headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()

    with subscribed(client, sid, {"player_secret": player_secrets[pid]},
                    headers={"origin": "http://testserver"}) as ws:
        assert ws.receive_json() == {"type": "ready"}


def test_websocket_broadcasts_are_filtered_per_viewer(client):
    sid = create_session(client, play_mode="human", rounds=2)
    pids = join_players(client, sid, 8)
    with subscribed(client, sid, {"player_secret": player_secrets[pids[0]]}) as student, \
            subscribed(client, sid, {"owner_token": owner_tokens[sid]}) as teacher:
        assert student.receive_json()["type"] == teacher.receive_json()["type"] == "ready"

        teams = start(client, sid)["teams"]
        own = next(t for t in teams if pids[0] in t["role_map"].values())

        started = receive_until(student, "game_started")
        assert [t["id"] for t in started["teams"]] == [own["id"]]
        request = receive_until(student, "order_request")
        assert {r["player_id"] for r in request["requests"]} == {pids[0]}
        for team in teams:
            submit_week(client, sid, team, 1, {(role, 1): 4 for role in ROLES})

        week = receive_until(student, "round_complete")
        assert [t["id"] for t in week["teams"]] == [own["id"]] and "ai_usage" not in week
        assert len(receive_until(teacher, "round_complete")["teams"]) == 2
        for team in teams:
            submit_week(client, sid, team, 2, {(role, 2): 4 for role in ROLES})
        receive_until(student, "game_finished")


def test_students_do_not_get_names_or_settings_broadcasts(client):
    sid = create_session(client, rounds=2)
    (first,) = join_players(client, sid, 1)
    with subscribed(client, sid, {"player_secret": player_secrets[first]}) as ws:
        assert ws.receive_json()["type"] == "ready"

        join_players(client, sid, 1, prefix="Second")
        instructor_post(client, sid, "/api/settings", {"rounds": 3})
        join_players(client, sid, 1, prefix="Third")

        assert ws.receive_json() == {"type": "player_joined", "player_count": 2}
        assert ws.receive_json() == {"type": "player_joined", "player_count": 3}


def test_kick_all_tells_students_and_closes_their_sockets(client):
    sid = create_session(client, rounds=2)
    (pid,) = join_players(client, sid, 1)
    with subscribed(client, sid, {"player_secret": player_secrets[pid]}) as ws:
        assert ws.receive_json()["type"] == "ready"

        assert instructor_post(client, sid, "/api/kick-all").status_code == 200

        assert ws.receive_json() == {"type": "kicked_all"}
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert get_state(client, sid)["progress"]["players"] == 0
