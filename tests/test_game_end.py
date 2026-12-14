"""Ending, replaying and ranking games (findings V3-01, V3-02, V2-02, V2-05, V3-03, V4-03).

A game ended before its first week counts nowhere; a refused Play again or Begin
leaves the session as it was or back in the lobby; standings compare players by
their teams' cost per week played and give tied players the same rank.
"""

import re
from pathlib import Path

import pytest

from beergame import game
from beergame.access import Viewer
from beergame.results import player_standings
from beergame.store import bound_session, load_all_sessions, make_empty_session, save_state, sessions
from beergame.views import message_for
from support import (ROLES, create_session, get_state, instructor_post, join_players,
                     player_post, start, start_ai_game, submit_week, wait_for_state)
from test_parity import run_core_js

INDEX_HTML = Path(__file__).resolve().parent.parent / "static" / "index.html"
FAKE = {"BEERGAME_FAKE_AI": "1"}


def human_game(client, **settings):
    sid = create_session(client, play_mode="human", **settings)
    join_players(client, sid, 4)
    (team,) = start(client, sid)["teams"]
    return sid, team


def week_open(client, sid, week):
    return wait_for_state(client, sid, lambda s: s["open_week"] is not None
                          and s["open_week"]["week"] == week)


def end_game(client, sid):
    assert instructor_post(client, sid, "/api/end").status_code == 200
    return wait_for_state(client, sid, lambda s: s["phase"] == "finished")


# ── V3-01: a refused Play again or Begin ─────────────────────────────────────

def test_play_again_refused_by_the_ai_limit_changes_nothing(start_app):
    client = start_app(BEERGAME_MAX_AI_CALLS="3", **FAKE)
    sid = create_session(client, play_mode="mixed", human_roles=["Retailer"], rounds=1)
    (player,) = join_players(client, sid, 1)
    start(client, sid)
    week_open(client, sid, 1)
    player_post(client, sid, player, "/api/submit-order", {"role": "Retailer", "round": 1, "order": 4})
    before = wait_for_state(client, sid, lambda s: s["phase"] == "finished")

    refused = instructor_post(client, sid, "/api/restart")

    assert refused.status_code == 409
    assert "AI calls" in refused.json()["error"]
    after = get_state(client, sid)
    assert after["phase"] == "finished" and after["game_history"] == []
    assert after["teams_summary"] == before["teams_summary"]


def test_play_again_in_the_ai_mode_is_refused_before_the_design_phase(start_app):
    """R-V3-01a: the refusal comes at Play again, not at Begin after students rewrote
    their instructions."""
    client = start_app(BEERGAME_MAX_AI_CALLS="40", **FAKE)
    sid = create_session(client, play_mode="ai", rounds=6)
    start_ai_game(client, sid)
    before = wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    assert before["ai_usage"]["limits"]["calls_left"] == 40 - 4 * 6

    refused = instructor_post(client, sid, "/api/restart")

    assert refused.status_code == 409
    assert "AI calls" in refused.json()["error"]
    after = get_state(client, sid)
    assert after["phase"] == "finished" and after["game_history"] == []
    assert after["teams_summary"] == before["teams_summary"]
    assert after["progress"] == before["progress"]


def test_a_begin_refused_after_start_returns_to_the_lobby(client, monkeypatch):
    sid = create_session(client, play_mode="human", rounds=2)
    join_players(client, sid, 4)

    async def refuse():
        return "The previous game is still finishing. Try again in a moment."
    monkeypatch.setattr(game, "begin_game", refuse)

    refused = instructor_post(client, sid, "/api/start")

    assert refused.status_code == 409
    state = get_state(client, sid)
    assert state["phase"] == "lobby" and state["teams"] == []
    assert all(p["roles"] == [] for p in state["players"].values())


def test_the_design_screen_can_go_back_to_the_lobby_and_export():
    html = INDEX_HTML.read_text()
    design = html.split('id="screen-prof-designing"')[1].split('<div class="screen"')[0]

    assert 'onclick="newGame()"' in design
    assert 'onclick="exportCsv()"' in design


# ── V3-02: games without weeks, and standings per week ───────────────────────

def test_a_game_ended_before_its_first_week_counts_nowhere(client):
    sid, team = human_game(client, rounds=1, total_games=2)
    submit_week(client, sid, team, 1, {(role, 1): 4 for role in ROLES})
    wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    assert instructor_post(client, sid, "/api/restart").status_code == 200
    week_open(client, sid, 1)

    ended = end_game(client, sid)

    assert ended["weeks_played"] == 0 and ended["prizes"] is None
    assert [p["games"] for p in ended["standings"]] == [1, 1, 1, 1]
    assert instructor_post(client, sid, "/api/restart").status_code == 200
    replay = get_state(client, sid)
    assert [g["game_num"] for g in replay["game_history"]] == [1]
    assert replay["game_num"] == 2


def team(tid, members, cost, weeks):
    rounds = [{"round": w + 1} for w in range(weeks)]
    return {"id": tid, "name": tid, "members": members, "total_cost": cost,
            "roles": [{"role": role, "player_id": members[i % len(members)],
                       "player_name": members[i % len(members)], "cost": 0, "rounds": rounds}
                      for i, role in enumerate(ROLES)]}


def standings_of(history: list[list[dict]]) -> list[dict]:
    snapshot = make_empty_session("standings1")
    snapshot["game_history"] = [{"game_num": i + 1, "teams_summary": teams}
                                for i, teams in enumerate(history)]
    sessions["standings1"] = snapshot
    with bound_session("standings1"):
        return player_standings()


def test_standings_compare_cost_per_week_and_tied_players_share_a_rank():
    standings = standings_of([
        [team("A", ["p1", "p2"], 100.0, 10), team("B", ["p3"], 100.0, 10)],
        [team("C", ["p1"], 10.0, 2), team("D", ["p4"], 30.0, 2)],
        [team("E", ["p5"], 0.0, 0)],   # ended before its first week
    ])

    assert [(p["player_id"], p["rank"]) for p in standings] == [
        ("p1", 1), ("p2", 2), ("p3", 2), ("p4", 4)]
    p1 = standings[0]
    assert (p1["games"], p1["weeks"], p1["total_cost"]) == (2, 12, 110.0)
    assert p1["cost_per_week"] == pytest.approx(9.17)


def test_teammates_with_the_same_cost_share_a_rank(client):
    sid, team_ = human_game(client, rounds=1, total_games=2)
    submit_week(client, sid, team_, 1, {(role, 1): 4 for role in ROLES})
    state = wait_for_state(client, sid, lambda s: s["phase"] == "finished")

    assert [p["rank"] for p in state["standings"]] == [1, 1, 1, 1]


def test_the_page_ranks_equal_team_costs_alike():
    assert run_core_js("rankNumbers([10, 10, 12, 15, 15, 20])") == [1, 1, 3, 4, 4, 6]


# ── V2-02: the week shown after a game ended ─────────────────────────────────

def test_an_ended_game_shows_the_last_week_played(client):
    sid, team_ = human_game(client, rounds=3)
    submit_week(client, sid, team_, 1, {(role, 1): 4 for role in ROLES})
    week_open(client, sid, 2)

    ended = end_game(client, sid)

    assert ended["current_round"] == 1 and ended["weeks_played"] == 1
    listed = client.get("/api/sessions", headers={"X-Owner-Tokens": _owner_token(sid)}).json()
    assert [s["current_round"] for s in listed["sessions"]] == [1]


def _owner_token(sid):
    from support import owner_tokens
    return owner_tokens[sid]


def test_a_game_cut_off_by_a_restart_shows_the_last_week_played():
    snapshot = make_empty_session("restarted2")
    records = {role: [{"round": 1}, {"round": 2}] for role in ROLES}
    snapshot.update(phase="playing", current_round=3, open_week={"week": 3},
                    rounds_data={"t1": records}, game_meta={"game_num": 1, "end": None})
    sessions["restarted2"] = snapshot
    with bound_session("restarted2"):
        save_state()
    sessions.clear()

    load_all_sessions()

    assert sessions["restarted2"]["current_round"] == 2


def test_the_end_note_says_that_week_for_one_week():
    results_js = (INDEX_HTML.parent / "js" / "results.js").read_text()
    body = results_js.split("function gameEndText(result)")[1].split("\n}\n")[0]

    assert re.search(r"weeks_played === 1 \? 'that week' : 'those weeks'", body)


# ── V3-03: hidden AI seats do not leak through the order counts ──────────────

@pytest.mark.parametrize("show_ai_roles", [True, False])
def test_order_counts_reach_students_only_when_the_seats_are_shown(start_app, show_ai_roles):
    client = start_app(**FAKE)
    sid = create_session(client, play_mode="mixed", human_roles=["Retailer", "Wholesaler"],
                         rounds=2, show_ai_roles=show_ai_roles)
    retailer, _ = join_players(client, sid, 2)
    (team_,) = start(client, sid)["teams"]
    week_open(client, sid, 1)
    role = next(r for r, pid in team_["role_map"].items() if pid == retailer)

    response = player_post(client, sid, retailer, "/api/submit-order",
                           {"role": role, "round": 1, "order": 4})

    counts = {"orders_received": 1, "orders_expected": 2}
    with bound_session(sid):
        seen = message_for({"type": "order_submitted", **counts}, Viewer(retailer))
    if show_ai_roles:
        assert response.json() == {"status": "ok", **counts}
        assert seen == {"type": "order_submitted", **counts}
    else:
        assert response.json() == {"status": "ok"}
        assert seen == {"type": "order_submitted"}


# ── V4-03: warm-up weeks leave at least one week to decide ───────────────────

def test_warm_up_weeks_must_be_fewer_than_the_weeks(client):
    refused = client.post("/api/sessions", json={"settings": {"rounds": 4, "warm_up_weeks": 4}})
    assert refused.status_code == 422
    assert "Warm-up weeks" in refused.json()["error"]

    sid = create_session(client, rounds=4, warm_up_weeks=3)
    for update in ({"warm_up_weeks": 4}, {"rounds": 3}):
        response = instructor_post(client, sid, "/api/settings", update)
        assert response.status_code == 422, update
    assert instructor_post(client, sid, "/api/settings", {"rounds": 5, "warm_up_weeks": 4}).status_code == 200
