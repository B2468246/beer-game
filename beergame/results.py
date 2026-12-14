"""Results: team ranking per game, standings across games by player, prizes, the archive.

The Beer Game is scored by team: a team's cost is the sum of its four stages' costs,
and the cheapest team wins the game. Across games, players are ranked by their teams'
costs per week played, because teams can be formed again between games and a game
can end early. A game ended before its first week counts nowhere.

In the Humans + AI agents mode a seat without a player is an AI agent: its player_id
is None and its player_name AI_SEAT_NAME. AI seats are not players, so they appear in
no standings and win no prizes.

All functions read the currently bound session through `state`.
"""

from typing import Optional

from .config import ROLES
from .engine import bullwhip
from .store import state, weeks_recorded
from .teams import seat_controllers

AI_SEAT_NAME = "AI agent"


def seat_player_name(team: dict, role: str) -> Optional[str]:
    """The name of the player in this seat, or None for an AI seat without a player."""
    player_id = team["role_map"].get(role)
    return state["players"][player_id]["name"] if player_id else None


def teams_overview() -> list[dict]:
    """Teams with their members' names and roles and who decides each seat, as sent
    to the browser."""
    overview = []
    for team in state["teams"]:
        members = []
        for pid in team["members"]:
            p = state["players"][pid]
            members.append({"id": pid, "name": p["name"], "roles": p["roles"]})
        overview.append({"id": team["id"], "name": team["name"], "members": members,
                         "role_map": team["role_map"],
                         "controllers": seat_controllers(team, state["settings"])})
    return overview


def team_summary(team: dict, records: dict) -> dict:
    """One team in one game: who played each role (human or AI), its cost and bullwhip
    ratio, and the weekly records."""
    rows = {role: records.get(role, []) for role in ROLES}
    ratios = bullwhip(rows)
    controllers = team["controllers"]   # set when the game began
    roles = []
    total_cost = 0.0
    for role in ROLES:
        cost = rows[role][-1]["cumulative_cost"] if rows[role] else 0.0
        total_cost += cost
        roles.append({
            "role": role,
            "player_id": team["role_map"].get(role),
            "player_name": seat_player_name(team, role) or AI_SEAT_NAME,
            "controller": controllers[role],
            "cost": round(cost, 2),
            "bullwhip": ratios[role],
            "rounds": rows[role],
        })
    return {"id": team["id"], "name": team["name"], "members": team["members"],
            "total_cost": round(total_cost, 2), "roles": roles}


def get_teams_summary() -> list[dict]:
    """The current game's teams, cheapest first (the ranking of this game)."""
    summaries = [team_summary(team, state["rounds_data"].get(team["id"], {}))
                 for team in state["teams"]]
    summaries.sort(key=lambda t: t["total_cost"])
    return summaries


def summary_weeks(summaries: list[dict]) -> int:
    """Weeks played in a game, from its team summaries."""
    return max((len(r["rounds"]) for team in summaries for r in team["roles"]), default=0)


def completed_games() -> list[list[dict]]:
    """The team summaries of every finished game with at least one week played in this
    session, oldest first."""
    games = [entry["teams_summary"] for entry in state.get("game_history", [])]
    if state["phase"] == "finished" and weeks_recorded(state["rounds_data"]):
        games.append(get_teams_summary())
    return [summaries for summaries in games if summary_weeks(summaries)]


def player_standings() -> list[dict]:
    """Every player's team costs over the finished games, lowest cost per week first.

    A player's result in a game is their team's total cost. Dividing by the weeks played
    keeps players comparable who played a different number of games (late joiners) or
    games of different length (ended early). Equal costs share a rank (1, 1, 3).
    """
    totals: dict[str, dict] = {}
    for summaries in completed_games():
        weeks = summary_weeks(summaries)
        for team in summaries:
            names = {r["player_id"]: r["player_name"] for r in team["roles"]}
            for pid in team["members"]:
                entry = totals.setdefault(pid, {"player_id": pid, "name": names.get(pid, ""),
                                                "games": 0, "weeks": 0, "total_cost": 0.0})
                entry["games"] += 1
                entry["weeks"] += weeks
                entry["total_cost"] += team["total_cost"]
    standings = [{**entry, "total_cost": round(entry["total_cost"], 2),
                  "cost_per_week": round(entry["total_cost"] / entry["weeks"], 2)}
                 for entry in totals.values()]
    standings.sort(key=lambda e: (e["cost_per_week"], e["name"].lower()))
    for i, entry in enumerate(standings):
        tied = i and entry["cost_per_week"] == standings[i - 1]["cost_per_week"]
        entry["rank"] = standings[i - 1]["rank"] if tied else i + 1
    return standings


def archive_current_game():
    """Snapshot the current game's results into game_history before resetting. A game
    ended before its first week is dropped."""
    if not weeks_recorded(state["rounds_data"]):
        return
    if "game_history" not in state:
        state["game_history"] = []
    game_num = len(state["game_history"]) + 1
    state["game_history"].append({
        "game_num": game_num,
        "rounds_data": state["rounds_data"],
        "teams_summary": get_teams_summary(),
        "total_rounds": state["settings"]["rounds"],
        "meta": state.get("game_meta"),
    })


def compute_prizes(summaries: list[dict], individual: bool) -> dict:
    """The winning team of one game and, if `individual`, the cheapest stage per role.

    Per-role prizes need at least two teams; with one team every player would win one.
    Only players win them: a role that AI agents play in every team has no prize.
    """
    prizes = {"best_team": None, "best_per_role": {}}
    if not summaries:
        return prizes
    best = summaries[0]
    prizes["best_team"] = {
        "team_id": best["id"],
        "team_name": best["name"],
        "total_cost": best["total_cost"],
        # The players in role order, as the ranking lists them.
        "player_names": list(dict.fromkeys(r["player_name"] for r in best["roles"]
                                           if r["player_id"])),
    }
    if not individual or len(summaries) < 2:
        return prizes
    for role in ROLES:
        seats = [(r, team) for team in summaries for r in team["roles"]
                 if r["role"] == role and r["player_id"]]
        if not seats:
            continue
        r, team = min(seats, key=lambda seat: seat[0]["cost"])
        prizes["best_per_role"][role] = {"role": role, "player_id": r["player_id"],
                                         "player_name": r["player_name"],
                                         "team_name": team["name"], "cost": r["cost"]}
    return prizes
