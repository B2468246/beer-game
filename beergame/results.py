"""Results: team ranking per game, standings across games by player, prizes, the archive.

The Beer Game is scored by team: a team's cost is the sum of its four stages' costs,
and the cheapest team wins the game. Across games, players are ranked by how their
team did against the other teams of the same game (its cost divided by the average
team cost of that game), because teams can be formed again between games, and games
differ in length and weekly costs rise over a game, so costs of different games do
not compare. A game ended before its first week counts nowhere.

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


def relative_team_costs(summaries: list[dict]) -> dict[str, float]:
    """Each team's cost in one game divided by the average team cost of that game: 1.0
    is average, below 1.0 cheaper. A game of one team (or of teams without cost) gives
    1.0 to every team."""
    average = sum(team["total_cost"] for team in summaries) / len(summaries)
    return {team["id"]: team["total_cost"] / average if average > 0 else 1.0
            for team in summaries}


def player_standings() -> list[dict]:
    """Every player over the finished games, the best result against the average team first.

    In each game, a player's result is their team's cost relative to the average team of
    that game (relative_team_costs), so every comparison is over the same weeks. Their
    `relative_cost` is the mean of these over the games they played; lower is better,
    and equal values (to 4 decimals) share a rank (1, 1, 3). The games, weeks and total
    team cost are for information.
    """
    totals: dict[str, dict] = {}
    for summaries in completed_games():
        weeks = summary_weeks(summaries)
        relative = relative_team_costs(summaries)
        for team in summaries:
            names = {r["player_id"]: r["player_name"] for r in team["roles"]}
            for pid in team["members"]:
                entry = totals.setdefault(pid, {"player_id": pid, "name": names.get(pid, ""),
                                                "games": 0, "weeks": 0, "total_cost": 0.0,
                                                "relative_sum": 0.0})
                entry["games"] += 1
                entry["weeks"] += weeks
                entry["total_cost"] += team["total_cost"]
                entry["relative_sum"] += relative[team["id"]]
    standings = [{"player_id": e["player_id"], "name": e["name"], "games": e["games"],
                  "weeks": e["weeks"], "total_cost": round(e["total_cost"], 2),
                  "relative_cost": round(e["relative_sum"] / e["games"], 4)}
                 for e in totals.values()]
    standings.sort(key=lambda e: (e["relative_cost"], e["name"].lower()))
    for i, entry in enumerate(standings):
        tied = i and entry["relative_cost"] == standings[i - 1]["relative_cost"]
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
    """The winning teams of one game (`best_teams`) and, if `individual`, the cheapest
    seats per role (`best_per_role`, a list per role).

    Teams with the same lowest cost share the win, as they share rank 1 in the ranking,
    and seats with the same lowest cost share their role's prize (costs are compared as
    shown, in cents). Per-role prizes need at least two teams; with one team every
    player would win one. Only players win them: a role that AI agents play in every
    team has no prize.
    """
    prizes = {"best_teams": [], "best_per_role": {}}
    if not summaries:
        return prizes
    lowest = min(team["total_cost"] for team in summaries)
    prizes["best_teams"] = [{
        "team_id": team["id"],
        "team_name": team["name"],
        "total_cost": team["total_cost"],
        # The players in role order, as the ranking lists them.
        "player_names": list(dict.fromkeys(r["player_name"] for r in team["roles"]
                                           if r["player_id"])),
    } for team in summaries if team["total_cost"] == lowest]
    if not individual or len(summaries) < 2:
        return prizes
    for role in ROLES:
        seats = [(r, team) for team in summaries for r in team["roles"]
                 if r["role"] == role and r["player_id"]]
        if not seats:
            continue
        lowest = min(r["cost"] for r, _ in seats)
        prizes["best_per_role"][role] = [
            {"role": role, "player_id": r["player_id"], "player_name": r["player_name"],
             "team_name": team["name"], "cost": r["cost"]}
            for r, team in seats if r["cost"] == lowest]
    return prizes
