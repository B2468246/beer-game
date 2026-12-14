"""What each viewer may see: the instructor sees the whole session, a student only their part.

A student gets their own team only. While a game runs, their teammates' seats show
only the shipments on their way to them (the trucks on the board), with no demand,
stock, orders or costs, so only the Retailer learns customer demand. When the game is
over, the student sees the whole own team and every team's cost, but no other team's
weekly rows. Broadcasts are filtered the same way (`message_for`); message types not
listed in STUDENT_MESSAGES go to the instructor only.

All functions read the currently bound session through `state`.
"""

from typing import Callable, Optional

from . import access, agents
from .access import Viewer
from .results import (compute_prizes, get_cumulative_teams_summary, get_teams_summary,
                      teams_overview)
from .store import state


# ── Building blocks ──────────────────────────────────────────────────────────

def progress_counts() -> dict:
    players = state["players"].values()
    return {"players": len(state["players"]),
            "locked_in": sum(1 for p in players if p["locked_in"]),
            "ready": sum(1 for p in players if p.get("ready_to_start"))}


def games_played() -> int:
    """Games begun in this session, the current one included."""
    return len(state.get("game_history", [])) + (1 if state["rounds_data"] else 0)


def player_info(player: dict) -> dict:
    return {"name": player["name"],
            "roles": player["roles"],
            "locked_in": player["locked_in"],
            "ready_to_start": player.get("ready_to_start", False),
            "strategies": player["strategies"],
            "games_played": player.get("games_played", 0),
            "games_remaining": max(0, state["settings"]["total_games"] - games_played())}


def ai_status() -> dict:
    """Whether this session can use AI agents, and why not."""
    if agents.runtime().available_for(state["session_id"]):
        return {"available": True, "reason": None}
    return {"available": False, "reason": access.policy().ai_unavailable_reason()}


def ai_usage() -> dict:
    meter = agents.runtime().meter
    return {"session": meter.session_report(state["session_id"]),
            "server": meter.total_report(),
            "limits": meter.limits_report()}


def _revealed() -> bool:
    return state["phase"] == "finished"


def _team_with(teams: list[dict], player_id: str) -> Optional[dict]:
    """The team (from state["teams"] or a summary list) whose members include the player."""
    return next((t for t in teams if player_id in t["members"]), None)


def _public_row(row: dict) -> dict:
    """What a teammate sees of a seat's week during play: the trucks on the road."""
    return {"round": row["round"], "pipeline_detail": row.get("pipeline_detail", [])}


def own_records(records: dict, player_id: str, reveal: bool) -> dict:
    """A team's weekly records by role, as the given player may see them."""
    if reveal:
        return records
    roles = state["players"][player_id]["roles"]
    return {role: rows if role in roles else [_public_row(r) for r in rows]
            for role, rows in records.items()}


def _own_team_summary(team: dict, player_id: str, reveal: bool) -> dict:
    if reveal:
        return team
    roles = state["players"][player_id]["roles"]
    return {"id": team["id"], "name": team["name"], "members": team["members"],
            "roles": [r if r["role"] in roles else
                      {"role": r["role"], "player_name": r["player_name"],
                       "rounds": [_public_row(row) for row in r.get("rounds", [])]}
                      for r in team["roles"]]}


def _other_team_summary(team: dict) -> dict:
    return {"id": team["id"], "name": team["name"],
            "total_cost": team["total_cost"], "scored_cost": team["scored_cost"],
            "roles": [{"role": r["role"], "player_name": r["player_name"],
                       "cost": r["cost"], "scored_cost": r["scored_cost"]}
                      for r in team["roles"]]}


def student_summaries(summaries: list[dict], player_id: str, reveal: bool) -> list[dict]:
    """The own team as the player may see it; other teams' costs once the game is over."""
    visible = []
    for team in summaries:
        if player_id in team["members"]:
            visible.append(_own_team_summary(team, player_id, reveal))
        elif reveal:
            visible.append(_other_team_summary(team))
    return visible


def _student_history_entry(entry: dict, player_id: str) -> dict:
    own = _team_with(entry.get("teams_summary", []), player_id)
    own_id = own["id"] if own else None
    return {"game_num": entry.get("game_num"), "total_rounds": entry.get("total_rounds"),
            "meta": None, "own_team_id": own_id,
            "rounds_data": {own_id: entry["rounds_data"].get(own_id, {})} if own_id else {},
            "teams_summary": student_summaries(entry.get("teams_summary", []), player_id, True)}


# ── /api/state ───────────────────────────────────────────────────────────────

def state_for(viewer: Viewer) -> dict:
    summaries = get_teams_summary() if state["rounds_data"] else []
    cumulative = get_cumulative_teams_summary() if state["rounds_data"] else []
    finished = state["phase"] == "finished"
    common = {
        "phase": state["phase"],
        "session_id": state["session_id"],
        "settings": state["settings"],
        "current_round": state["current_round"],
        "total_rounds": state["settings"]["rounds"],
        "game_num": games_played(),
        "paused": bool(state.get("pause")),
        "progress": progress_counts(),
    }
    if viewer.is_instructor:
        return {
            **common,
            "name": state["name"],
            "players": {pid: player_info(p) for pid, p in state["players"].items()},
            "teams": teams_overview(),
            "rounds_data": state["rounds_data"],
            "game_history": state.get("game_history", []),
            "teams_summary": summaries,
            "cumulative_teams": cumulative,
            "prizes": compute_prizes(cumulative) if finished else None,
            "pause": state.get("pause"),
            "game_meta": state.get("game_meta"),
            "game_error": state.get("game_error"),
            "ai": ai_status(),
            "ai_usage": ai_usage(),
        }

    pid = viewer.player_id
    reveal = _revealed()
    own = _team_with(state["teams"], pid)
    rounds_data = {}
    if own and own["id"] in state["rounds_data"]:
        rounds_data = {own["id"]: own_records(state["rounds_data"][own["id"]], pid, reveal)}
    return {
        **common,
        "players": {pid: player_info(state["players"][pid])},
        "teams": _own_overview(teams_overview(), pid),
        "rounds_data": rounds_data,
        "game_history": [_student_history_entry(e, pid) for e in state.get("game_history", [])],
        "teams_summary": student_summaries(summaries, pid, reveal),
        "cumulative_teams": student_summaries(cumulative, pid, reveal),
        "prizes": compute_prizes(cumulative) if finished else None,
    }


# ── Broadcasts ───────────────────────────────────────────────────────────────

def _own_overview(overview: list[dict], player_id: str) -> list[dict]:
    """The player's team from results.teams_overview(), whose members are dicts."""
    return [t for t in overview if any(m["id"] == player_id for m in t["members"])]


def _game_started(msg: dict, pid: str) -> dict:
    return {**msg, "teams": _own_overview(msg["teams"], pid)}


def _counts(*keys: str) -> Callable[[dict, str], dict]:
    def only(msg, pid):
        return {"type": msg["type"], **{k: msg[k] for k in keys if k in msg}}
    return only


def _order_request(msg: dict, pid: str) -> dict:
    return {**msg, "requests": [r for r in msg["requests"] if r["player_id"] == pid]}


def _round_complete(msg: dict, pid: str) -> dict:
    return {"type": msg["type"], "round": msg["round"], "total_rounds": msg["total_rounds"],
            "teams": student_summaries(msg["teams"], pid, _revealed())}


def _game_finished(msg: dict, pid: str) -> dict:
    own = _team_with(msg["teams"], pid)
    bullwhip = msg.get("bullwhip") or {}
    return {"type": msg["type"], "game_num": msg["game_num"], "prizes": msg["prizes"],
            "teams": student_summaries(msg["teams"], pid, True),
            "cumulative_teams": student_summaries(msg["cumulative_teams"], pid, True),
            "bullwhip": {own["id"]: bullwhip[own["id"]]} if own and own["id"] in bullwhip else {}}


def _unchanged(msg: dict, pid: str) -> dict:
    return msg


STUDENT_MESSAGES: dict[str, Callable[[dict, str], dict]] = {
    "player_joined": _counts("player_count"),
    "game_started": _game_started,
    "game_restarted": _game_started,
    "player_locked_in": _unchanged,
    "player_unlocked": _unchanged,
    "player_ready": _unchanged,
    "game_begin": _unchanged,
    "round_processing": _unchanged,
    "order_request": _order_request,
    "order_submitted": _unchanged,
    "round_complete": _round_complete,
    "game_finished": _game_finished,
    "game_paused": _counts(),
    "game_resumed": _unchanged,
    "new_game": _unchanged,
    "kicked_all": _unchanged,
}


def message_for(msg: dict, viewer: Viewer) -> Optional[dict]:
    """The broadcast `msg` as `viewer` may see it, or None if it is not for them."""
    if viewer.is_instructor:
        return msg
    if viewer.player_id not in state["players"]:
        return None
    build = STUDENT_MESSAGES.get(msg["type"])
    return build(msg, viewer.player_id) if build else None
