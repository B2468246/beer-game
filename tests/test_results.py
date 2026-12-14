"""Results: ranking per game by team cost, standings across games by player, prizes."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from beergame.config import ROLES
from beergame.results import compute_prizes, player_standings
from beergame.store import bound_session, make_empty_session, sessions
from support import (create_session, get_state, instructor_post, join_players, start,
                     submit_week, wait_for_state)

STATIC_JS = Path(__file__).resolve().parent.parent / "static" / "js"


def play_human_weeks(client, sid, weeks, order=4):
    """Start and play every team of a human game with constant orders to the end."""
    teams = start(client, sid)["teams"]
    for week in range(1, weeks + 1):
        for team in teams:
            submit_week(client, sid, team, week, {(role, week): order for role in ROLES})
    return wait_for_state(client, sid, lambda s: s["phase"] == "finished"), teams


def test_results_report_bullwhip_per_stage_against_customer_demand(client):
    sid = create_session(client, rounds=6, play_mode="human")   # demand 4 x4, then 8
    join_players(client, sid, 4)
    final, _ = play_human_weeks(client, sid, 6, order=6)

    (team,) = final["teams_summary"]
    # Orders are constant, customer demand is not: no amplification at any stage.
    assert {r["role"]: r["bullwhip"] for r in team["roles"]} == {role: 0.0 for role in ROLES}


def test_bullwhip_is_not_available_when_customer_demand_is_constant(client):
    sid = create_session(client, rounds=3, play_mode="human", step_demand_after=4)
    join_players(client, sid, 4)
    final, _ = play_human_weeks(client, sid, 3)

    (team,) = final["teams_summary"]
    assert {r["role"]: r["bullwhip"] for r in team["roles"]} == {role: None for role in ROLES}


def test_standings_follow_players_not_team_labels_across_reshuffles(client):
    """M5: game 1 has 4 players, game 2 adds 4 more and reshuffles into two teams."""
    sid = create_session(client, rounds=1, play_mode="human")
    first = join_players(client, sid, 4, prefix="First")
    play_human_weeks(client, sid, 1)
    assert instructor_post(client, sid, "/api/new-game").status_code == 200
    later = join_players(client, sid, 4, prefix="Later")
    final, _ = play_human_weeks(client, sid, 1)

    standings = {s["player_id"]: s for s in final["standings"]}
    assert set(standings) == set(first + later)
    team_cost = 4 * 6.0   # week 1: 12 on hand at $0.50 at every stage
    for pid in first:
        assert (standings[pid]["games"], standings[pid]["total_cost"]) == (2, 2 * team_cost)
    for pid in later:
        assert (standings[pid]["games"], standings[pid]["total_cost"]) == (1, team_cost)
    # Game 1 had one team and game 2 two teams with the same cost: all average.
    assert {s["relative_cost"] for s in final["standings"]} == {1.0}
    assert {s["rank"] for s in final["standings"]} == {1}


def test_play_again_in_human_mode_begins_the_next_game_with_the_same_teams(client):
    sid = create_session(client, rounds=1, play_mode="human")
    join_players(client, sid, 4)
    _, (team,) = play_human_weeks(client, sid, 1)

    response = instructor_post(client, sid, "/api/restart")
    assert response.json() == {"status": "running"}
    submit_week(client, sid, team, 1, {(role, 1): 4 for role in ROLES})
    final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")

    assert final["game_num"] == 2
    assert {s["games"] for s in final["standings"]} == {2}


def test_students_see_standings_and_prizes_only_after_the_game(client):
    sid = create_session(client, rounds=1, play_mode="human")
    (me, *_) = join_players(client, sid, 4)
    teams = start(client, sid)["teams"]
    wait_for_state(client, sid, lambda s: s["open_week"] is not None)

    playing = get_state(client, sid, player_id=me)
    assert playing["standings"] == [] and playing["prizes"] is None

    submit_week(client, sid, teams[0], 1, {(role, 1): 4 for role in ROLES})
    wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    finished = get_state(client, sid, player_id=me)
    assert len(finished["standings"]) == 4
    assert [t["team_id"] for t in finished["prizes"]["best_teams"]] == [teams[0]["id"]]


# ── Unit tests on a session built by hand ────────────────────────────────────

def summary(team_id: str, members: dict, role_costs: dict, weeks: int = 10) -> dict:
    """A team summary as results.team_summary builds it. members: {player_id: name}."""
    names = list(members.items())
    roles = [{"role": role, "player_id": names[i % len(names)][0],
              "player_name": names[i % len(names)][1], "cost": role_costs[role],
              "bullwhip": None, "rounds": [{"round": w} for w in range(1, weeks + 1)]}
             for i, role in enumerate(ROLES)]
    return {"id": team_id, "name": team_id.replace("_", " ").title(), "members": list(members),
            "total_cost": sum(role_costs.values()), "roles": roles}


@pytest.fixture
def hand_made_session():
    """A bound session with players a-h and the given archived games."""
    def make(games: list[list[dict]], individual_prizes: bool = False):
        snap = make_empty_session("handmade")
        snap["players"] = {pid: {"name": pid.upper()} for pid in "abcdefgh"}
        snap["settings"]["individual_prizes"] = individual_prizes
        snap["game_history"] = [{"game_num": i + 1, "teams_summary": g, "rounds_data": {}}
                                for i, g in enumerate(games)]
        sessions["handmade"] = snap
        return bound_session("handmade")
    return make


def costs(retailer, wholesaler, distributor, factory) -> dict:
    return dict(zip(ROLES, (retailer, wholesaler, distributor, factory)))


GAME_1 = [summary("team_1", {"a": "A", "b": "B"}, costs(10, 10, 10, 10)),     # 40
          summary("team_2", {"c": "C", "d": "D"}, costs(30, 30, 30, 30))]     # 120
GAME_2 = [summary("team_1", {"c": "C", "e": "E"}, costs(5, 5, 5, 5)),         # 20
          summary("team_2", {"a": "A", "d": "D"}, costs(50, 50, 50, 50))]     # 200


def test_standings_rank_players_by_team_cost_against_the_average_team(hand_made_session):
    with hand_made_session([GAME_1, GAME_2]):
        standings = player_standings()

    # Game 1: 40 and 120, average 80 -> 0.5 and 1.5. Game 2: 20 and 200, average 110
    # -> 0.1818 and 1.8182. A player's result is the mean over their games.
    assert [(s["name"], s["games"], s["weeks"], s["total_cost"], s["relative_cost"], s["rank"])
            for s in standings] == [
        ("E", 1, 10, 20, 0.1818, 1), ("B", 1, 10, 40, 0.5, 2), ("C", 2, 20, 140, 0.8409, 3),
        ("A", 2, 20, 240, 1.1591, 4), ("D", 2, 20, 320, 1.6591, 5)]


def test_prizes_name_the_winning_team_and_no_individuals_by_default(hand_made_session):
    with hand_made_session([]):
        prizes = compute_prizes(GAME_2, individual=False)

    assert prizes["best_teams"] == [{"team_id": "team_1", "team_name": "Team 1",
                                     "total_cost": 20, "player_names": ["C", "E"]}]
    assert prizes["best_per_role"] == {}


def test_individual_prizes_need_the_setting_and_two_teams(hand_made_session):
    with hand_made_session([]):
        with_two = compute_prizes(GAME_1, individual=True)
        with_one = compute_prizes(GAME_1[:1], individual=True)

    assert {role: [p["team_name"] for p in seats]
            for role, seats in with_two["best_per_role"].items()} == {
        role: ["Team 1"] for role in ROLES}
    assert with_one["best_per_role"] == {}


# ── Ties (PRIZE-TIE-01) ──────────────────────────────────────────────────────

GAME_TIED = [summary("team_1", {"a": "A", "b": "B"}, costs(10, 10, 10, 10)),    # 40
             summary("team_2", {"c": "C", "d": "D"}, costs(5, 15, 10, 10)),     # 40
             summary("team_3", {"e": "E", "f": "F"}, costs(5, 20, 20, 20))]     # 65


def test_tied_teams_share_the_win_and_tied_seats_a_role_prize(hand_made_session):
    with hand_made_session([]):
        prizes = compute_prizes(GAME_TIED, individual=True)

    # Team 1 and Team 2 share rank 1 in the ranking, so they share the win.
    assert [(t["team_name"], t["total_cost"]) for t in prizes["best_teams"]] == [
        ("Team 1", 40), ("Team 2", 40)]
    assert {role: [(p["player_name"], p["team_name"], p["cost"]) for p in seats]
            for role, seats in prizes["best_per_role"].items()} == {
        "Retailer": [("C", "Team 2", 5), ("E", "Team 3", 5)],
        "Wholesaler": [("B", "Team 1", 10)],
        "Distributor": [("A", "Team 1", 10), ("C", "Team 2", 10)],
        "Factory": [("B", "Team 1", 10), ("D", "Team 2", 10)]}


def test_teams_that_play_alike_all_win_for_the_instructor_and_students(client):
    sid = create_session(client, rounds=1, play_mode="human", individual_prizes=True)
    join_players(client, sid, 8)
    final, _ = play_human_weeks(client, sid, 1)
    team_ids = [t["id"] for t in final["teams_summary"]]

    # Both teams ordered alike, so they tie, and every seat ties with its counterpart.
    assert [t["team_id"] for t in final["prizes"]["best_teams"]] == team_ids
    assert {role: len(seats) for role, seats in final["prizes"]["best_per_role"].items()} == {
        role: 2 for role in ROLES}
    student = final["teams_summary"][1]["members"][0]
    seen = get_state(client, sid, player_id=student)["prizes"]
    assert [t["team_id"] for t in seen["best_teams"]] == team_ids


def render_prizes(prizes: dict) -> str:
    """The prizes card as renderPrizes (static/js/results.js) fills it."""
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    script = r"""
const vm = require('vm'), fs = require('fs');
const elements = {};
const ctx = { document: { getElementById: id => (elements[id] = elements[id] || { style: {} }),
                          querySelectorAll: () => [] } };
vm.createContext(ctx);
for (const file of process.argv.slice(2)) vm.runInContext(fs.readFileSync(file, 'utf8'), ctx);
vm.runInContext(`renderPrizes(${process.argv[1]}, 'prizes', 'card')`, ctx);
console.log(JSON.stringify(elements.prizes.innerHTML));
"""
    out = subprocess.run(["node", "-e", script, json.dumps(prizes),
                          str(STATIC_JS / "core.js"), str(STATIC_JS / "results.js")],
                         capture_output=True, text=True, check=True, timeout=30)
    return re.sub(r"\s+", " ", json.loads(out.stdout))


def test_the_page_names_every_winning_team_of_a_tie(hand_made_session):
    with hand_made_session([]):
        tied = compute_prizes(GAME_TIED, individual=True)
        single = compute_prizes(GAME_2, individual=False)

    shown = render_prizes(tied)
    assert shown.count("Winning team (tie)") == 2
    assert "Team 1" in shown and "Team 2" in shown and "Team 3" in shown
    assert shown.count('class="role-winner-card"') == 7
    shown = render_prizes(single)
    assert shown.count("Winning team") == 1 and "(tie)" not in shown
