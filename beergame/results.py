"""Team summaries, leaderboards across games, prizes and the game archive.

All functions read the currently bound session through `state`.
"""

from .config import ROLES
from .store import state


def teams_overview() -> list[dict]:
    """Teams with their members' names and roles, as sent to the browser."""
    overview = []
    for team in state["teams"]:
        members = []
        for pid in team["members"]:
            p = state["players"][pid]
            members.append({"id": pid, "name": p["name"], "roles": p["roles"]})
        overview.append({"id": team["id"], "name": team["name"], "members": members,
                         "role_map": team["role_map"]})
    return overview


def get_teams_summary() -> list[dict]:
    """Summary of all teams for the current game, cheapest first."""
    summaries = []
    for team in state["teams"]:
        roles_info = []
        total_cost = 0.0
        for role in ROLES:
            rd_list = state["rounds_data"].get(team["id"], {}).get(role, [])
            cost = rd_list[-1]["cumulative_cost"] if rd_list else 0.0
            total_cost += cost
            player_id = team["role_map"][role]
            player = state["players"][player_id]
            strat = player["strategies"].get(role, "rational")
            roles_info.append({
                "role": role,
                "player_id": player_id,
                "player_name": player["name"],
                "strategy": strat,
                "cost": round(cost, 2),
                "scored_cost": round(cost, 2),
                "rounds": rd_list,
            })
        summaries.append({
            "id": team["id"],
            "name": team["name"],
            "members": team["members"],
            "total_cost": round(total_cost, 2),
            "scored_cost": round(total_cost, 2),
            "roles": roles_info,
        })
    summaries.sort(key=lambda t: t["scored_cost"])
    return summaries


def _add_costs(totals: dict, role_totals: dict, team_summaries: list[dict]) -> None:
    for ts in team_summaries:
        tid = ts["id"]
        totals[tid] = totals.get(tid, 0.0) + ts["total_cost"]
        roles = role_totals.setdefault(tid, {})
        for r in ts.get("roles", []):
            roles[r["role"]] = roles.get(r["role"], 0.0) + r["cost"]


def get_cumulative_teams_summary() -> list[dict]:
    """Leaderboard with costs summed across all games (archived and current)."""
    team_cumulative: dict[str, float] = {}       # team_id -> total cost
    team_role_cumulative: dict[str, dict] = {}   # team_id -> {role -> cost}
    for entry in state.get("game_history", []):
        _add_costs(team_cumulative, team_role_cumulative, entry.get("teams_summary", []))
    current = get_teams_summary()
    _add_costs(team_cumulative, team_role_cumulative, current)

    cumulative = []
    for ts in current:
        tid = ts["id"]
        cum_roles = []
        for r in ts["roles"]:
            cum_cost = round(team_role_cumulative.get(tid, {}).get(r["role"], r["cost"]), 2)
            cum_roles.append({**r, "cost": cum_cost, "scored_cost": cum_cost})
        cum_total = round(team_cumulative.get(tid, ts["total_cost"]), 2)
        cumulative.append({**ts, "total_cost": cum_total, "scored_cost": cum_total, "roles": cum_roles})
    cumulative.sort(key=lambda t: t["scored_cost"])
    return cumulative


def archive_current_game():
    """Snapshot the current game's results into game_history before resetting."""
    if not state["rounds_data"]:
        return
    if "game_history" not in state:
        state["game_history"] = []
    game_num = len(state["game_history"]) + 1
    summaries = get_teams_summary()
    state["game_history"].append({
        "game_num": game_num,
        "rounds_data": state["rounds_data"],
        "teams_summary": summaries,
        "total_rounds": state["settings"]["rounds"],
        "meta": state.get("game_meta"),
    })


def compute_prizes(summaries: list[dict]) -> dict:
    """Winners: best team and best individual player per role."""
    prizes = {"best_team": None, "best_per_role": {}}
    if not summaries:
        return prizes
    best = summaries[0]
    prizes["best_team"] = {
        "team_id": best["id"],
        "team_name": best["name"],
        "scored_cost": best["scored_cost"],
        "player_names": [state["players"][pid]["name"] for pid in best["members"] if pid in state["players"]],
    }
    for role in ROLES:
        best_entry = None
        for team in summaries:
            for r in team["roles"]:
                if r["role"] != role:
                    continue
                if best_entry is None or r["scored_cost"] < best_entry["scored_cost"]:
                    best_entry = {
                        "role": role,
                        "player_id": r["player_id"],
                        "player_name": r["player_name"],
                        "team_name": team["name"],
                        "scored_cost": r["scored_cost"],
                    }
        if best_entry:
            prizes["best_per_role"][role] = best_entry
    return prizes
