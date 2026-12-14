"""The Humans + AI agents mode ("mixed"): students play the roles the instructor ticks,
AI agents play the others, all on the same engine and the same information.
"""

import csv
import io
import json
import random

import pytest

from beergame.access import Viewer
from beergame.config import DEFAULT_OBJECTIVE
from beergame.store import bound_session, load_all_sessions, make_empty_session, save_state, sessions
from beergame.teams import assign_teams, seat_controllers, team_plan_note, team_sizes
from beergame.views import message_for
from support import (ROLES, as_instructor, create_session, fixed_order_table, get_state,
                     instructor_post, join_players, player_post, start, team_records,
                     wait_for_state)

FAKE = {"BEERGAME_FAKE_AI": "1"}


@pytest.fixture
def fake_ai(start_app):
    """The app with the deterministic fake agent (no key, no network)."""
    return start_app(**FAKE)


def mixed_session(client, human_roles, **settings) -> str:
    return create_session(client, play_mode="mixed", human_roles=human_roles,
                          **{"rounds": 4, **settings})


def week_open(client, sid, week) -> dict:
    return wait_for_state(client, sid, lambda s: s["open_week"] is not None
                          and s["open_week"]["week"] == week)


def order(client, sid, player_id, role, week, units):
    response = player_post(client, sid, player_id, "/api/submit-order",
                           {"role": role, "round": week, "order": units})
    assert response.status_code == 200, response.text


def play_weeks(client, sid, teams, weeks, choose=lambda role, week, view: 4, first=1) -> dict:
    """Every human seat orders choose(role, week, view) in weeks `first` to `weeks`,
    reading its order form from /api/state like a browser after a reload. Returns the
    final state."""
    for week in range(first, weeks + 1):
        week_open(client, sid, week)
        for team in teams:
            for role, player_id in team["role_map"].items():
                forms = get_state(client, sid, player_id=player_id)["open_orders"]
                (form,) = [f for f in forms if f["role"] == role]
                assert form["view"]["week"] == week
                order(client, sid, player_id, role, week, choose(role, week, form["view"]))
    return wait_for_state(client, sid, lambda s: s["phase"] == "finished")


def csv_rows(client, sid) -> list[dict]:
    response = client.get("/api/export-csv", params={"session_id": sid},
                          headers=as_instructor(sid))
    assert response.status_code == 200
    return list(csv.DictReader(io.StringIO(response.text)))


def controllers_by_team(state) -> dict:
    return {t["id"]: t["controllers"] for t in state["teams"]}


# ── Settings ─────────────────────────────────────────────────────────────────

def test_the_mixed_settings_default_to_a_human_retailer_and_the_default_goal(fake_ai):
    sid = create_session(fake_ai)
    settings = get_state(fake_ai, sid)["settings"]
    assert settings["human_roles"] == ["Retailer"]
    assert settings["show_ai_roles"] is True
    assert settings["ai_instructions"] == DEFAULT_OBJECTIVE


@pytest.mark.parametrize("roles", [[], ROLES, ["Retailer", "Retailer"], ["Brewer"],
                                   "Retailer", [1], None])
def test_students_play_one_to_three_distinct_roles(fake_ai, roles):
    sid = create_session(fake_ai)
    response = instructor_post(fake_ai, sid, "/api/settings", {"human_roles": roles})
    assert response.status_code == 422
    assert get_state(fake_ai, sid)["settings"]["human_roles"] == ["Retailer"]


def test_human_roles_are_kept_in_chain_order_and_the_lobby_plan_follows(fake_ai):
    sid = create_session(fake_ai)
    join_players(fake_ai, sid, 5)
    response = instructor_post(fake_ai, sid, "/api/settings",
                               {"play_mode": "mixed", "human_roles": ["Factory", "Retailer"]})
    assert response.status_code == 200
    assert response.json()["settings"]["human_roles"] == ["Retailer", "Factory"]
    plan = response.json()["team_plan"]
    assert plan["sizes"] == [2, 2, 1]
    assert "Students play the Retailer and the Factory" in plan["note"]
    assert "the Factory there is played by AI as well" in plan["note"]
    assert get_state(fake_ai, sid)["team_plan"] == plan


def test_instructions_for_the_ai_agents_are_bounded_text(start_app):
    client = start_app(BEERGAME_MAX_PROMPT_CHARS="20", **FAKE)
    sid = create_session(client)
    long = instructor_post(client, sid, "/api/settings", {"ai_instructions": "x" * 21})
    assert long.status_code == 422 and "at most 20 characters" in long.json()["error"]
    assert instructor_post(client, sid, "/api/settings", {"ai_instructions": 7}).status_code == 422
    ok = instructor_post(client, sid, "/api/settings", {"ai_instructions": "  Keep 8 on hand. "})
    assert ok.json()["settings"]["ai_instructions"] == "Keep 8 on hand."


def test_the_mixed_mode_needs_ai_like_the_ai_mode(start_app):
    client = start_app()   # no key, no fake agent
    assert client.post("/api/sessions", json={"settings": {"play_mode": "mixed"}}).status_code == 422
    sid = create_session(client)
    response = instructor_post(client, sid, "/api/settings", {"play_mode": "mixed"})
    assert response.status_code == 422 and "no Anthropic API key" in response.json()["error"]


def test_sessions_saved_before_the_mixed_mode_load_with_its_defaults():
    snapshot = make_empty_session("oldformat")
    for key in ("human_roles", "show_ai_roles", "ai_instructions"):
        del snapshot["settings"][key]
    sessions["oldformat"] = snapshot
    with bound_session("oldformat"):
        save_state()
    sessions.clear()

    load_all_sessions()

    settings = sessions["oldformat"]["settings"]
    assert (settings["human_roles"], settings["show_ai_roles"]) == (["Retailer"], True)


# ── Teams ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("players, human_roles, sizes", [
    (1, ["Retailer"], [1]),
    (3, ["Retailer"], [1, 1, 1]),
    (4, ["Retailer", "Distributor"], [2, 2]),
    (5, ["Retailer", "Distributor"], [2, 2, 1]),
    (4, ["Retailer", "Wholesaler", "Factory"], [3, 1]),
    (2, ["Retailer", "Wholesaler", "Factory"], [2]),
])
def test_teams_get_one_student_per_human_role_and_the_last_may_be_short(players, human_roles,
                                                                        sizes):
    assert team_sizes(players, human_roles) == sizes
    random.seed(players)
    roster = {f"p{i}": {"name": f"P{i}"} for i in range(players)}
    teams = assign_teams(roster, human_roles)

    assert [len(t["members"]) for t in teams] == sizes
    settings = {"play_mode": "mixed", "human_roles": human_roles}
    for team, size in zip(teams, sizes):
        # A short team fills the first human roles; every other role is an AI agent.
        assert list(team["role_map"]) == human_roles[:size]
        assert all(roster[pid]["roles"] == [role] for role, pid in team["role_map"].items())
        controllers = seat_controllers(team, settings)
        assert [r for r in ROLES if controllers[r] == "human"] == human_roles[:size]


def test_the_plan_note_names_the_ai_roles_and_the_short_team():
    note = team_plan_note([2, 2], ["Retailer", "Distributor"])
    assert note == ("2 teams. Students play the Retailer and the Distributor; "
                    "AI agents play the Wholesaler and the Factory.")
    short = team_plan_note([3, 1], ["Retailer", "Wholesaler", "Distributor"])
    assert short.endswith("The last team has only 1 student, so the Wholesaler and the "
                          "Distributor there are played by AI as well.")
    assert team_plan_note([], ["Retailer"]) == "Teams are formed when you start."


# ── Playing ──────────────────────────────────────────────────────────────────

def test_a_mixed_game_with_one_human_role_runs_to_the_end(fake_ai):
    sid = mixed_session(fake_ai, ["Retailer"], rounds=6, ai_instructions="Keep 10 on hand.")
    join_players(fake_ai, sid, 2)
    teams = start(fake_ai, sid)["teams"]
    assert all(list(t["role_map"]) == ["Retailer"] for t in teams)

    final = play_weeks(fake_ai, sid, teams, 6, lambda role, week, view: 5 + week)

    assert final["game_meta"]["play_mode"] == "mixed"
    for team in teams:
        records = final["rounds_data"][team["id"]]
        assert [w["order"] for w in records["Retailer"]] == [6, 7, 8, 9, 10, 11]
        assert {w["controller"] for w in records["Retailer"]} == {"human"}
        for role in ROLES[1:]:
            assert {w["controller"] for w in records[role]} == {"ai"}
            # The fake agent orders the incoming order of the week.
            assert [w["order"] for w in records[role]] == [w["demand"] for w in records[role]]
        assert final["game_meta"]["instructions"][team["id"]] == {
            role: "Keep 10 on hand." for role in ROLES[1:]}
    assert final["ai_usage"]["session"]["calls"] == 2 * 3 * 6
    assert controllers_by_team(final) == {
        t["id"]: {"Retailer": "human", "Wholesaler": "ai", "Distributor": "ai", "Factory": "ai"}
        for t in teams}


def test_a_mixed_game_plays_on_the_same_engine_as_a_human_game(fake_ai):
    """A human game whose players order what the fake agent orders (the incoming order)
    gives the same weeks, shipments and costs as the mixed game."""
    weeks = 12
    table = fixed_order_table(weeks)

    def choose(role, week, view):
        return table[(role, week)] if role == "Retailer" else view["incoming_order"]

    mixed = mixed_session(fake_ai, ["Retailer"], rounds=weeks)
    join_players(fake_ai, mixed, 1)
    mixed_final = play_weeks(fake_ai, mixed, start(fake_ai, mixed)["teams"], weeks, choose)
    human = create_session(fake_ai, play_mode="human", rounds=weeks)
    join_players(fake_ai, human, 4)
    human_final = play_weeks(fake_ai, human, start(fake_ai, human)["teams"], weeks, choose)

    fields = ("demand", "incoming_shipment", "shipped", "inventory", "backlog", "pipeline",
              "in_production", "outstanding", "order", "cost", "cumulative_cost")
    mixed_records, human_records = team_records(mixed_final), team_records(human_final)
    for role in ROLES:
        assert [[w[f] for f in fields] for w in mixed_records[role]] == \
            [[w[f] for f in fields] for w in human_records[role]], role
    assert mixed_final["teams_summary"][0]["total_cost"] == human_final["teams_summary"][0]["total_cost"]


def test_two_human_roles_with_a_short_team_and_advance_now(fake_ai):
    sid = mixed_session(fake_ai, ["Retailer", "Distributor"], rounds=3)
    join_players(fake_ai, sid, 3)
    full, short = start(fake_ai, sid)["teams"]
    assert list(full["role_map"]) == ["Retailer", "Distributor"]
    assert list(short["role_map"]) == ["Retailer"]

    live = week_open(fake_ai, sid, 1)["live"]
    assert (live["orders_received"], live["orders_expected"]) == (0, 3)
    short_seats = {s["role"]: s for s in next(t for t in live["teams"]
                                              if t["id"] == short["id"])["seats"]}
    assert short_seats["Distributor"]["controller"] == "ai"
    assert short_seats["Distributor"]["player_name"] is None
    assert short_seats["Retailer"]["order_status"] == "waiting"

    # Week 1: only the full team's Retailer orders; the instructor advances.
    order(fake_ai, sid, full["role_map"]["Retailer"], "Retailer", 1, 9)
    assert instructor_post(fake_ai, sid, "/api/advance").status_code == 200
    week_open(fake_ai, sid, 2)
    for week in (2, 3):
        week_open(fake_ai, sid, week)
        for team in (full, short):
            for role, pid in team["role_map"].items():
                order(fake_ai, sid, pid, role, week, 6)
    final = wait_for_state(fake_ai, sid, lambda s: s["phase"] == "finished")

    full_records = final["rounds_data"][full["id"]]
    short_records = final["rounds_data"][short["id"]]
    assert [(w["order"], w["auto_order"]) for w in full_records["Retailer"]] == \
        [(9, False), (6, False), (6, False)]
    assert [(w["order"], w["auto_order"]) for w in full_records["Distributor"]] == \
        [(4, True), (6, False), (6, False)]
    assert [w["controller"] for w in short_records["Distributor"]] == ["ai"] * 3
    assert final["ai_usage"]["session"]["calls"] == (2 + 3) * 3

    rows = csv_rows(fake_ai, sid)
    by_seat = {(r["Team"], r["Role"], r["Week"]): r for r in rows}
    short_name, full_name = short["name"], full["name"]
    assert by_seat[(short_name, "Distributor", "1")]["Controller"] == "ai"
    assert by_seat[(short_name, "Distributor", "1")]["Player"] == "AI agent"
    assert by_seat[(short_name, "Distributor", "1")]["Model"] == "fake"
    assert by_seat[(short_name, "Distributor", "1")]["Prompt"] == DEFAULT_OBJECTIVE
    assert by_seat[(full_name, "Distributor", "1")]["Controller"] == "human"
    assert by_seat[(full_name, "Distributor", "1")]["Auto Order"] == "yes"
    assert by_seat[(full_name, "Distributor", "1")]["Model"] == ""
    assert by_seat[(full_name, "Retailer", "2")]["Controller"] == "human"
    assert {r["Play Mode"] for r in rows} == {"mixed"}


def test_the_agents_get_the_ai_mode_prompt_with_the_instructors_instructions(client,
                                                                             fake_anthropic):
    fake_anthropic.responder = lambda body: json.dumps({"reasoning": "Steady.", "order": 4})
    sid = mixed_session(client, ["Wholesaler"], rounds=2, ai_instructions="Order 4 every week.")
    join_players(client, sid, 1)
    teams = start(client, sid)["teams"]
    play_weeks(client, sid, teams, 2)

    asked = sorted(body["messages"][0]["content"].split("You are the ")[1].split(".")[0]
                   for body in fake_anthropic.requests)
    assert asked == sorted(["Retailer", "Distributor", "Factory"] * 2)
    assert all("<instructions>\nOrder 4 every week.\n</instructions>" in body["system"]
               for body in fake_anthropic.requests)


# ── What students see: partners, disclosed or not ───────────────────────────

def started_mixed_game(client, show_ai_roles):
    sid = mixed_session(client, ["Retailer", "Wholesaler"], rounds=2, show_ai_roles=show_ai_roles)
    join_players(client, sid, 2)
    (team,) = start(client, sid)["teams"]
    week_open(client, sid, 1)
    return sid, team


def play_to_the_end(client, sid, team, first=1, weeks=2):
    for week in range(first, weeks + 1):
        week_open(client, sid, week)
        for role, pid in team["role_map"].items():
            order(client, sid, pid, role, week, 4)
    return wait_for_state(client, sid, lambda s: s["phase"] == "finished")


def partner_view(state, team) -> dict:
    (summary,) = state["teams_summary"]
    return {seat["role"]: seat for seat in summary["roles"]}


def test_students_are_told_which_roles_are_ai_agents_by_default(fake_ai):
    sid, team = started_mixed_game(fake_ai, show_ai_roles=True)
    order(fake_ai, sid, team["role_map"]["Retailer"], "Retailer", 1, 4)
    order(fake_ai, sid, team["role_map"]["Wholesaler"], "Wholesaler", 1, 4)
    week_open(fake_ai, sid, 2)
    me = team["role_map"]["Retailer"]
    state = get_state(fake_ai, sid, player_id=me)

    (overview,) = state["teams"]
    assert overview["controllers"] == {"Retailer": "human", "Wholesaler": "human",
                                       "Distributor": "ai", "Factory": "ai"}
    seats = partner_view(state, team)
    assert (seats["Factory"]["player_name"], seats["Factory"]["controller"]) == ("AI agent", "ai")
    assert seats["Wholesaler"]["controller"] == "human"
    assert seats["Wholesaler"]["player_name"] == get_state(fake_ai, sid)["players"][
        team["role_map"]["Wholesaler"]]["name"]
    # Teammates' weeks show only the trucks on the road, whoever plays them.
    assert set(seats["Factory"]["rounds"][0]) == {"round", "pipeline_detail"}


def test_with_disclosure_off_students_see_only_role_names_until_the_game_ends(fake_ai):
    sid, team = started_mixed_game(fake_ai, show_ai_roles=False)
    me = team["role_map"]["Retailer"]
    order(fake_ai, sid, me, "Retailer", 1, 4)
    order(fake_ai, sid, team["role_map"]["Wholesaler"], "Wholesaler", 1, 4)
    week_open(fake_ai, sid, 2)
    state = get_state(fake_ai, sid, player_id=me)

    (overview,) = state["teams"]
    assert overview["role_map"] == {"Retailer": me}
    assert [m["id"] for m in overview["members"]] == [me]
    assert "controllers" not in overview
    seats = partner_view(state, team)
    for role in ("Wholesaler", "Distributor", "Factory"):
        assert seats[role]["player_name"] == "" and "controller" not in seats[role]
    (summary,) = state["teams_summary"]
    assert summary["members"] == [me]
    # Broadcasts are filtered the same way.
    overview = get_state(fake_ai, sid)["teams"]
    with bound_session(sid):
        started = message_for({"type": "game_started", "teams": overview}, Viewer(me))
    assert started["teams"][0]["role_map"] == {"Retailer": me}

    final = play_to_the_end(fake_ai, sid, team, first=2)
    revealed = partner_view(get_state(fake_ai, sid, player_id=me), team)
    assert (revealed["Factory"]["player_name"], revealed["Factory"]["controller"]) == \
        ("AI agent", "ai")
    assert final["phase"] == "finished"


def test_the_instructor_always_sees_who_plays_each_seat(fake_ai):
    sid, team = started_mixed_game(fake_ai, show_ai_roles=False)
    final = play_to_the_end(fake_ai, sid, team)
    seats = {seat["role"]: seat for seat in final["teams_summary"][0]["roles"]}
    assert [seats[role]["controller"] for role in ROLES] == ["human", "human", "ai", "ai"]
    assert [seats[role]["player_id"] is None for role in ROLES] == [False, False, True, True]
    assert seats["Factory"]["player_name"] == "AI agent"


# ── Results ──────────────────────────────────────────────────────────────────

def test_ai_seats_win_no_prizes_and_are_not_ranked_as_players(fake_ai):
    sid = mixed_session(fake_ai, ["Retailer"], rounds=2, individual_prizes=True)
    players = join_players(fake_ai, sid, 2)
    teams = start(fake_ai, sid)["teams"]
    final = play_weeks(fake_ai, sid, teams, 2, lambda role, week, view: 4 if week == 1 else 20)

    prizes = final["prizes"]
    assert set(prizes["best_per_role"]) == {"Retailer"}
    assert all(t["player_names"] and "AI agent" not in t["player_names"]
               for t in prizes["best_teams"])
    assert {s["player_id"] for s in final["standings"]} == set(players)


# ── Cost reservation (spec: reserve the projected AI calls) ─────────────────

def test_the_reservation_counts_only_the_ai_seats(start_app):
    """3 students with 2 human roles: teams of 2 and 1, so 2 + 3 AI seats; 2 weeks."""
    client = start_app(BEERGAME_MAX_AI_CALLS="9", **FAKE)
    sid = mixed_session(client, ["Retailer", "Wholesaler"], rounds=2)
    join_players(client, sid, 3)
    refused = instructor_post(client, sid, "/api/start")
    assert refused.status_code == 409
    assert "needs up to 10 AI calls, but only 9 of 9 are left" in refused.json()["error"]
    assert get_state(client, sid)["phase"] == "lobby"

    # One human role fewer per team means more AI seats; warm-up weeks need no calls.
    assert instructor_post(client, sid, "/api/settings",
                           {"human_roles": ["Retailer", "Wholesaler", "Distributor"],
                            "rounds": 3, "warm_up_weeks": 1}).status_code == 200
    teams = start(client, sid)["teams"]   # one team of 3: 1 AI seat x 2 decision weeks
    usage = get_state(client, sid)["ai_usage"]
    assert usage["limits"]["calls_reserved"] + usage["session"]["calls"] == 2
    final = play_weeks(client, sid, teams, 3, first=2)
    assert final["ai_usage"]["session"]["calls"] == 2
    assert final["ai_usage"]["limits"]["calls_reserved"] == 0


# ── Play again ───────────────────────────────────────────────────────────────

def test_play_again_keeps_the_mixed_teams_and_begins_at_once(fake_ai):
    sid = mixed_session(fake_ai, ["Retailer", "Factory"], rounds=1)
    join_players(fake_ai, sid, 3)
    teams = start(fake_ai, sid)["teams"]
    play_weeks(fake_ai, sid, teams, 1)

    assert instructor_post(fake_ai, sid, "/api/restart").json() == {"status": "running"}
    final = play_weeks(fake_ai, sid, teams, 1)
    assert final["game_num"] == 2
    assert controllers_by_team(final) == {
        teams[0]["id"]: {"Retailer": "human", "Wholesaler": "ai", "Distributor": "ai",
                         "Factory": "human"},
        teams[1]["id"]: {"Retailer": "human", "Wholesaler": "ai", "Distributor": "ai",
                         "Factory": "ai"}}
    assert [g["game_num"] for g in final["game_history"]] == [1]
