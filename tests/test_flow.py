"""Game flow: teams, play again in every mode, rejoining, and the instructor's controls.

Findings M3, M6, M7, AC-04, UX-01, UX-02, UX-09, UX-12 and UX-15 of the review.
"""

import csv
import io
import json
import random
import time

import pytest

from beergame.access import Viewer
from beergame.config import HUMAN_ORDER_TIMEOUT_SECONDS, ROLES
from beergame.store import bound_session, load_all_sessions, make_empty_session, save_state, sessions
from beergame.teams import assign_teams, team_plan_note, team_sizes
from beergame.views import message_for
from support import (answer, as_instructor, create_session, get_state, instructor_post,
                     join_players, player_post, player_secrets, start, start_ai_game, submit_week,
                     team_records, wait_for_state)

# Team sizes for 1..21 players: no team of two where teams of three work.
EXPECTED_SIZES = {
    1: [1], 2: [2], 3: [3], 4: [4], 5: [3, 2], 6: [3, 3], 7: [4, 3], 8: [4, 4],
    9: [3, 3, 3], 10: [4, 3, 3], 11: [4, 4, 3], 12: [4, 4, 4], 13: [4, 3, 3, 3],
    14: [4, 4, 3, 3], 15: [4, 4, 4, 3], 16: [4, 4, 4, 4], 17: [4, 4, 3, 3, 3],
    18: [4, 4, 4, 3, 3], 19: [4, 4, 4, 4, 3], 20: [4] * 5, 21: [4, 4, 4, 3, 3, 3],
}


def human_game(client, players=4, **settings):
    """A human game with week 1 open for orders; returns (sid, teams)."""
    sid = create_session(client, play_mode="human", **{"rounds": 3, **settings})
    join_players(client, sid, players)
    teams = start(client, sid)["teams"]
    wait_for_state(client, sid, lambda s: s["open_week"] is not None)
    return sid, teams


def order(client, sid, team, role, week, units):
    response = player_post(client, sid, team["role_map"][role], "/api/submit-order",
                           {"role": role, "round": week, "order": units})
    assert response.status_code == 200, response.text


def open_week_is(client, sid, week):
    return wait_for_state(client, sid, lambda s: s["open_week"] is not None
                          and s["open_week"]["week"] == week)


def slow_agent(fake_anthropic, seconds=0.01):
    """Every agent call takes a moment, so a game runs long enough to be controlled."""
    def respond(body):
        time.sleep(seconds)
        return answer(4)
    fake_anthropic.responder = respond


def csv_rows(client, sid) -> list[dict]:
    response = client.get("/api/export-csv", params={"session_id": sid},
                          headers=as_instructor(sid))
    assert response.status_code == 200
    return list(csv.DictReader(io.StringIO(response.text)))


# ── Team formation (M6) ──────────────────────────────────────────────────────

@pytest.mark.parametrize("players", range(1, 22))
def test_team_sizes_avoid_needless_teams_of_two(players):
    sizes = team_sizes(players)

    assert sizes == EXPECTED_SIZES[players]
    assert sum(sizes) == players and max(sizes) <= 4
    if players not in (2, 5):
        assert min(sizes) >= min(3, players)


@pytest.mark.parametrize("players", range(1, 22))
def test_small_teams_cover_neighboring_roles(players):
    random.seed(players)
    for _ in range(20):
        roster = {f"p{i}": {"name": f"P{i}"} for i in range(players)}
        for team in assign_teams(roster):
            assert sorted(team["role_map"]) == sorted(ROLES)
            for pid in team["members"]:
                roles = roster[pid]["roles"]
                first = ROLES.index(roles[0])
                assert roles == ROLES[first:first + len(roles)], roles


def test_the_instructor_is_told_about_small_teams_and_a_solo_tester(client):
    assert "all four roles" in team_plan_note([1])
    assert "neighboring roles" in team_plan_note([4, 3, 3])
    assert team_plan_note([4, 4]) == "2 teams of four players."

    sid = create_session(client, play_mode="human")
    join_players(client, sid, 9)
    assert get_state(client, sid)["team_plan"]["sizes"] == [3, 3, 3]


# ── Play again, new game, the design phase (M3, UX-02, UX-15) ────────────────

def test_play_again_in_ai_mode_keeps_each_players_instructions(start_app):
    client = start_app(BEERGAME_FAKE_AI="1")
    sid = create_session(client, rounds=2, play_mode="ai")
    team = start_ai_game(client, sid, {"Retailer": "Order 8.", "Factory": "Brew 4."})
    wait_for_state(client, sid, lambda s: s["phase"] == "finished")

    assert instructor_post(client, sid, "/api/restart").json() == {"status": "designing"}
    retailer = get_state(client, sid, player_id=team["role_map"]["Retailer"])
    me = retailer["players"][team["role_map"]["Retailer"]]
    assert me["custom_prompts"] == {"Retailer": "Order 8."} and me["locked_in"] is False

    # The instructor begins without waiting for anyone to lock in again.
    assert instructor_post(client, sid, "/api/begin").status_code == 200
    final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    assert final["game_num"] == 2
    assert final["game_meta"]["instructions"][team["id"]]["Retailer"] == "Order 8."
    assert final["game_meta"]["instructions"][team["id"]]["Wholesaler"] == ""


def test_the_instructor_can_begin_before_everyone_locked_in(start_app):
    client = start_app(BEERGAME_FAKE_AI="1")
    sid = create_session(client, rounds=2, play_mode="ai")
    first, *_ = join_players(client, sid, 4)
    start(client, sid)
    role = get_state(client, sid, player_id=first)["players"][first]["roles"][0]
    body = {"custom_prompts": {role: "Order 6."}}
    assert player_post(client, sid, first, "/api/lock-in", body).status_code == 200

    assert instructor_post(client, sid, "/api/begin").status_code == 200
    final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    instructions = next(iter(final["game_meta"]["instructions"].values()))
    assert instructions[role] == "Order 6."
    assert sorted(instructions.values()).count("") == 3


def test_play_again_only_after_a_game_and_new_game_from_the_design_phase(client):
    sid = create_session(client, rounds=2, play_mode="ai")
    join_players(client, sid, 4)
    assert instructor_post(client, sid, "/api/restart").status_code == 409   # lobby
    start(client, sid)
    assert instructor_post(client, sid, "/api/restart").status_code == 409   # designing

    assert instructor_post(client, sid, "/api/new-game").json() == {"status": "lobby"}
    join_players(client, sid, 4, prefix="Late")
    teams = start(client, sid)["teams"]
    assert [len(t["members"]) for t in teams] == [4, 4]
    assert get_state(client, sid)["game_history"] == []


# ── End game, no overlapping loops (M3, AC-04) ───────────────────────────────

def test_end_game_keeps_the_weeks_played_and_play_again_starts_clean(client):
    from beergame.game import running_games

    sid, (team,) = human_game(client, rounds=4)
    submit_week(client, sid, team, 1, {(role, 1): 5 for role in ROLES})
    open_week_is(client, sid, 2)

    assert instructor_post(client, sid, "/api/end").json() == {"status": "finished"}
    ended = get_state(client, sid)
    assert ended["phase"] == "finished" and ended["open_week"] is None
    assert ended["game_meta"]["end"] == "ended" and ended["weeks_played"] == 1
    assert [w["round"] for w in team_records(ended)["Retailer"]] == [1]
    assert sid not in running_games
    assert instructor_post(client, sid, "/api/end").status_code == 409

    assert instructor_post(client, sid, "/api/restart").json() == {"status": "running"}
    for week in range(1, 5):
        submit_week(client, sid, team, week, {(role, week): 4 for role in ROLES})
    final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    assert [w["round"] for w in team_records(final)["Retailer"]] == [1, 2, 3, 4]
    assert final["game_meta"]["end"] == "complete"
    assert [g["game_num"] for g in final["game_history"]] == [1]


def test_ending_a_paused_ai_game_leaves_no_loop_behind(client, fake_anthropic):
    """AC-04: end while the loop waits for Resume, then play again: one loop only."""
    slow_agent(fake_anthropic)
    sid = create_session(client, rounds=10, play_mode="ai")
    start_ai_game(client, sid)
    assert instructor_post(client, sid, "/api/pause").status_code == 200
    time.sleep(0.1)
    assert instructor_post(client, sid, "/api/end").status_code == 200
    ended = get_state(client, sid)
    weeks = ended["weeks_played"]
    assert ended["phase"] == "finished" and weeks < 10
    assert [w["round"] for w in team_records(ended)["Factory"]] == list(range(1, weeks + 1))
    calls_after_end = len(fake_anthropic.requests)

    assert instructor_post(client, sid, "/api/restart").status_code == 200
    assert instructor_post(client, sid, "/api/begin").status_code == 200
    final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    time.sleep(0.2)   # an orphaned loop would keep adding weeks and calls

    after = get_state(client, sid)
    assert final["game_num"] == 2
    assert [w["round"] for w in team_records(after)["Factory"]] == list(range(1, 11))
    assert len(fake_anthropic.requests) == calls_after_end + 10 * 4
    assert after["ai_usage"]["limits"]["calls_reserved"] == 0
    assert [g["game_num"] for g in after["game_history"]] == [1]


# ── Missing human orders: advance now, timeout (M7) ──────────────────────────

def test_advance_now_repeats_each_missing_players_last_order(client):
    sid, (team,) = human_game(client)
    for role, units in zip(ROLES[:3], (5, 6, 7)):
        order(client, sid, team, role, 1, units)
    assert instructor_post(client, sid, "/api/advance").json() == {"status": "advancing"}

    open_week_is(client, sid, 2)
    order(client, sid, team, "Retailer", 2, 9)
    assert instructor_post(client, sid, "/api/advance").status_code == 200
    open_week_is(client, sid, 3)

    records = team_records(get_state(client, sid))
    week = {role: {w["round"]: w for w in records[role]} for role in ROLES}
    # Week 1: the Factory had ordered nothing yet, so the initial order slip of 4.
    assert (week["Factory"][1]["order"], week["Factory"][1]["auto_order"]) == (4, True)
    assert (week["Distributor"][1]["order"], week["Distributor"][1]["auto_order"]) == (7, False)
    # Week 2: only the Retailer ordered; the others repeat their week-1 orders.
    assert [week[role][2]["order"] for role in ROLES] == [9, 6, 7, 4]
    assert [week[role][2]["auto_order"] for role in ROLES] == [False, True, True, True]
    assert {week[role][2]["controller"] for role in ROLES} == {"human"}

    rows = csv_rows(client, sid)
    auto = {(r["Role"], r["Week"]): r["Auto Order"] for r in rows}
    assert auto[("Factory", "1")] == "yes" and auto[("Retailer", "2")] == "no"


def test_advance_needs_an_open_week(start_app):
    client = start_app(BEERGAME_FAKE_AI="1")
    sid = create_session(client, rounds=2, play_mode="ai")
    start_ai_game(client, sid)
    wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    assert instructor_post(client, sid, "/api/advance").status_code == 409


def test_a_week_closes_on_its_own_after_the_timeout(client, monkeypatch):
    import beergame.game

    monkeypatch.setattr(beergame.game, "HUMAN_ORDER_TIMEOUT_SECONDS", 0.2)
    sid, (team,) = human_game(client, rounds=1)
    order(client, sid, team, "Retailer", 1, 8)

    final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    records = team_records(final)
    assert [records[role][0]["auto_order"] for role in ROLES] == [False, True, True, True]
    assert [records[role][0]["order"] for role in ROLES] == [8, 4, 4, 4]


# ── Pause and resume (UX-09) ─────────────────────────────────────────────────

def test_a_paused_week_does_not_close_until_resumed(client):
    sid, (team,) = human_game(client, rounds=2)
    assert instructor_post(client, sid, "/api/pause").json() == {"status": "paused"}
    assert instructor_post(client, sid, "/api/pause").status_code == 409
    for role in ROLES:
        order(client, sid, team, role, 1, 4)   # players may still order while paused

    paused = get_state(client, sid)
    time.sleep(0.3)
    still = get_state(client, sid)
    assert still["paused"] and still["pause"]["reason"] == "instructor"
    assert still["open_week"]["week"] == 1 and still["current_round"] == 1
    assert still["live"]["seconds_left"] == paused["live"]["seconds_left"]

    assert instructor_post(client, sid, "/api/resume").status_code == 200
    open_week_is(client, sid, 2)
    assert get_state(client, sid)["pause"] is None


def test_pause_stops_an_ai_game_before_the_next_week(client, fake_anthropic):
    slow_agent(fake_anthropic)
    sid = create_session(client, rounds=20, play_mode="ai")
    start_ai_game(client, sid)
    assert instructor_post(client, sid, "/api/pause").status_code == 200

    time.sleep(0.2)
    weeks = get_state(client, sid)["weeks_played"]
    time.sleep(0.3)
    assert get_state(client, sid)["weeks_played"] == weeks < 20

    assert instructor_post(client, sid, "/api/resume").status_code == 200
    final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    assert final["weeks_played"] == 20


# ── The instructor's live panel (UX-09) ──────────────────────────────────────

def test_the_live_panel_shows_who_has_not_ordered_and_the_countdown(client):
    sid, teams = human_game(client, players=7)
    order(client, sid, teams[0], "Wholesaler", 1, 4)

    live = get_state(client, sid)["live"]
    assert live["open"] and live["week"] == 1
    assert (live["orders_received"], live["orders_expected"]) == (1, 8)
    assert 0 < live["seconds_left"] <= HUMAN_ORDER_TIMEOUT_SECONDS
    first = next(t for t in live["teams"] if t["id"] == teams[0]["id"])
    status = {seat["role"]: seat["order_status"] for seat in first["seats"]}
    assert status == {"Retailer": "waiting", "Wholesaler": "submitted",
                      "Distributor": "waiting", "Factory": "waiting"}
    names = {seat["player_name"] for seat in first["seats"]}
    assert names <= {f"Student {i}" for i in range(1, 8)}

    student = get_state(client, sid, player_id=teams[0]["role_map"]["Retailer"])
    assert "live" not in student and "open_week" not in student


def test_students_do_not_receive_the_live_status(client):
    sid, (team,) = human_game(client)
    with bound_session(sid):
        msg = {"type": "live_status", "live": {"teams": []}}
        assert message_for(msg, Viewer(team["role_map"]["Retailer"])) is None


# ── Rejoining (UX-01) ────────────────────────────────────────────────────────

def test_a_student_rejoins_during_play_with_their_secret(client):
    sid, (team,) = human_game(client)
    retailer = team["role_map"]["Retailer"]
    name = get_state(client, sid)["players"][retailer]["name"]
    params = {"session_id": sid}

    again = client.post("/api/join", params=params,
                        json={"name": name, "player_secret": player_secrets[retailer]})
    assert again.status_code == 200 and again.json()["player_id"] == retailer
    stranger = client.post("/api/join", params=params, json={"name": name})
    assert stranger.status_code == 409

    state = get_state(client, sid, player_id=retailer)
    assert state["phase"] == "playing"
    assert [form["role"] for form in state["open_orders"]] == ["Retailer"]


def test_a_reconnecting_socket_is_told_to_reload_the_state(client):
    sid, (team,) = human_game(client)
    retailer = team["role_map"]["Retailer"]
    with client.websocket_connect(f"/ws?session_id={sid}") as ws:
        ws.send_text(json.dumps({"player_secret": player_secrets[retailer]}))
        assert ws.receive_json() == {"type": "ready"}


# ── After a server restart ───────────────────────────────────────────────────

def test_a_game_cut_off_by_a_server_restart_ends_with_its_weeks():
    snapshot = make_empty_session("restarted1")
    snapshot.update(phase="playing", current_round=3, open_week={"week": 3},
                    game_meta={"game_num": 1, "end": None})
    sessions["restarted1"] = snapshot
    with bound_session("restarted1"):
        save_state()
    sessions.clear()

    load_all_sessions()

    loaded = sessions["restarted1"]
    assert loaded["phase"] == "finished" and loaded["open_week"] is None
    assert "server restarted" in loaded["game_error"]
    assert loaded["game_meta"]["end"] == "server_restart"


# ── CSV export of every game (UX-12) ─────────────────────────────────────────

def test_csv_covers_every_game_of_the_session(client):
    sid, (team,) = human_game(client, rounds=2)
    for week in (1, 2):
        submit_week(client, sid, team, week, {(role, week): 4 + week for role in ROLES})
    wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    assert instructor_post(client, sid, "/api/restart").status_code == 200
    submit_week(client, sid, team, 1, {(role, 1): 9 for role in ROLES})
    open_week_is(client, sid, 2)

    rows = csv_rows(client, sid)

    assert [(r["Game"], r["Week"]) for r in rows if r["Role"] == "Retailer"] == \
        [("1", "1"), ("1", "2"), ("2", "1")]
    assert {r["Session"] for r in rows} == {"test"}
    assert {r["Play Mode"] for r in rows} == {"human"}
    assert {r["Controller"] for r in rows} == {"human"}
    assert {r["Auto Order"] for r in rows} == {"no"}
    game2 = [r for r in rows if r["Game"] == "2"]
    assert {r["Order"] for r in game2} == {"9"}
    assert {r["Model"] for r in rows} == {""}
