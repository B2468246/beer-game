"""What each viewer may see: the instructor sees the whole session, a student only their part.

A student gets their own team only. While a game runs, their teammates' seats show
only the trucks on their way to them on the board, without loads, demand, stock,
orders or costs, so only the Retailer learns customer demand and a student knows no
more than an AI agent in the same seat. When the game is
over, the student sees the whole own team, every team's cost and the standings by
player, but no other team's weekly rows. Students are told the number of weeks only if
the setting show_total_weeks is on. In the Humans + AI agents mode with the setting
show_ai_roles off, a student sees nothing about the other seats of their team but their
role names until the game is over (`partners_hidden`). Broadcasts are filtered the same
way (`message_for`); message types not listed in STUDENT_MESSAGES go to the instructor only.

All functions read the currently bound session through `state`.
"""

import time
from typing import Callable, Optional

from . import access, agents
from .access import Viewer
from .config import ROLES
from .guide import student_guide
from .results import (compute_prizes, get_teams_summary, player_standings, seat_player_name,
                      teams_overview)
from .store import state, weeks_recorded
from .teams import mixed_human_roles, team_plan_note, team_sizes


# ── Building blocks ──────────────────────────────────────────────────────────

def progress_counts() -> dict:
    players = state["players"].values()
    return {"players": len(state["players"]),
            "locked_in": sum(1 for p in players if p["locked_in"]),
            "ready": sum(1 for p in players if p.get("ready_to_start"))}


def game_number() -> int:
    """The number of the current or last game, counted in the session's history."""
    return len(state.get("game_history", [])) + (1 if state["rounds_data"] else 0)


def games_played() -> int:
    """Games played in this session for the games limit: the archived ones, the
    current one if it runs or has a week played, and those removed with "Remove all
    players". A game ended before its first week does not count."""
    current = state["phase"] == "playing" or weeks_played() > 0
    return state.get("games_cleared", 0) + len(state.get("game_history", [])) + int(current)


def weeks_played() -> int:
    """Weeks of the current game whose orders are placed (all teams play in step)."""
    return weeks_recorded(state["rounds_data"])


def player_info(player: dict) -> dict:
    """A player as the instructor sees them, and as a student sees themself. The
    instructions are the last ones the player locked in, kept to edit for the next game."""
    return {"name": player["name"],
            "roles": player["roles"],
            "locked_in": player["locked_in"],
            "ready_to_start": player.get("ready_to_start", False),
            "custom_prompts": player.get("custom_prompts", {}),
            "games_remaining": max(0, state["settings"]["total_games"] - games_played())}


def team_plan() -> dict:
    """The team sizes a start would form now, with a note for the instructor."""
    human_roles = mixed_human_roles(state["settings"])
    sizes = team_sizes(len(state["players"]), human_roles)
    return {"sizes": sizes, "note": team_plan_note(sizes, human_roles)}


# ── The open week and the instructor's live panel ────────────────────────────

def orders_received(week: dict) -> int:
    return sum(len(roles) for roles in week["orders"].values())


def order_seconds_left(week: dict) -> float:
    """Seconds until the open week closes on its own; the clock stops while paused."""
    pause = state.get("pause")
    now = pause["since"] if pause else time.time()
    return max(0.0, week["deadline"] - now)


def live_status() -> Optional[dict]:
    """The running week for the instructor: every seat of every team (player_name None
    for an AI seat without a player), and for human seats of an open week whether the
    order is in. None when no game is running."""
    if state["phase"] != "playing":
        return None
    week = state.get("open_week")
    asked = {(r["team_id"], r["role"]) for r in week["requests"]} if week else set()
    orders = week["orders"] if week else {}
    teams = []
    for team in state["teams"]:
        seats = []
        for role in ROLES:
            status = None
            if (team["id"], role) in asked:
                status = "submitted" if role in orders.get(team["id"], {}) else "waiting"
            seats.append({"role": role,
                          "player_name": seat_player_name(team, role),
                          "controller": team.get("controllers", {}).get(role),
                          "order_status": status})
        teams.append({"id": team["id"], "name": team["name"], "seats": seats})
    return {
        "week": state["current_round"],
        "open": bool(week),
        "orders_received": orders_received(week) if week else 0,
        "orders_expected": len(week["requests"]) if week else 0,
        "seconds_left": round(order_seconds_left(week)) if week else None,
        "advancing": bool(week and week["advance"]),
        "teams": teams,
    }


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


def _horizon_shown() -> bool:
    return bool(state["settings"].get("show_total_weeks"))


def partners_hidden() -> bool:
    """Mixed mode with "Tell players which roles are AI agents" off, until the game is
    over: a student sees only the role names of the other seats, not who plays them."""
    settings = state["settings"]
    return settings["play_mode"] == "mixed" and not settings["show_ai_roles"] and not _revealed()


# The settings a student's screens need. The number of weeks only if it is shown.
STUDENT_SETTINGS = ("play_mode", "total_games", "show_total_weeks", "warm_up_weeks",
                    "initial_pipeline", "lead_time", "holding_cost", "backlog_cost")


def student_settings() -> dict:
    settings = state["settings"]
    visible = {key: settings[key] for key in STUDENT_SETTINGS}
    if _horizon_shown():
        visible["rounds"] = settings["rounds"]
    return visible


def prizes() -> Optional[dict]:
    """The prizes of the finished game, or None while it runs or if no week was played."""
    if not _revealed() or not weeks_played():
        return None
    return compute_prizes(get_teams_summary(), state["settings"]["individual_prizes"])


def _team_with(teams: list[dict], player_id: str) -> Optional[dict]:
    """The team (from state["teams"] or a summary list) whose members include the player."""
    return next((t for t in teams if player_id in t["members"]), None)


def _public_row(row: dict) -> dict:
    """What a teammate sees of a seat's week during play: the trucks on the road, without
    their loads (an AI agent is not told them either)."""
    return {"round": row["round"], "pipeline_detail": [None] * len(row.get("pipeline_detail", []))}


def own_records(records: dict, player_id: str, reveal: bool) -> dict:
    """A team's weekly records by role, as the given player may see them."""
    if reveal:
        return records
    roles = state["players"][player_id]["roles"]
    return {role: rows if role in roles else [_public_row(r) for r in rows]
            for role, rows in records.items()}


def _partner_seat(seat: dict, hidden: bool) -> dict:
    """A teammate's seat during play: the trucks on their way to it, and who plays it
    (a name or "AI agent") unless that is hidden."""
    visible = {"role": seat["role"],
               "rounds": [_public_row(row) for row in seat.get("rounds", [])]}
    if hidden:
        return {**visible, "player_name": ""}
    return {**visible, "player_name": seat["player_name"], "controller": seat["controller"]}


def _own_team_summary(team: dict, player_id: str, reveal: bool) -> dict:
    """During play: the own seats without the bullwhip ratio (it would reveal the
    variance of customer demand) and the teammates' trucks only."""
    if reveal:
        return team
    roles = state["players"][player_id]["roles"]
    hidden = partners_hidden()
    return {"id": team["id"], "name": team["name"],
            "members": [player_id] if hidden else team["members"],
            "roles": [{k: v for k, v in r.items() if k != "bullwhip"} if r["role"] in roles
                      else _partner_seat(r, hidden) for r in team["roles"]]}


def _other_team_summary(team: dict) -> dict:
    return {"id": team["id"], "name": team["name"], "total_cost": team["total_cost"],
            "roles": [{"role": r["role"], "player_name": r["player_name"], "cost": r["cost"]}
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


def open_orders(player_id: str) -> list[dict]:
    """The player's order forms for the open week, with the order already submitted."""
    week = state.get("open_week")
    if not week:
        return []
    orders = week["orders"]
    return [{**r, "submitted": orders.get(r["team_id"], {}).get(r["role"])}
            for r in week["requests"] if r["player_id"] == player_id]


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
    common = {
        "phase": state["phase"],
        "session_id": state["session_id"],
        "current_round": state["current_round"],
        "game_num": game_number(),
        "paused": bool(state.get("pause")),
        "progress": progress_counts(),
        "prizes": prizes(),
        # The students' guide for the current settings (the instructor can preview it).
        "guide": student_guide(state["settings"]),
    }
    if viewer.is_instructor:
        return {
            **common,
            "name": state["name"],
            "settings": state["settings"],
            "total_rounds": state["settings"]["rounds"],
            "players": {pid: player_info(p) for pid, p in state["players"].items()},
            "teams": teams_overview(),
            "rounds_data": state["rounds_data"],
            "game_history": state.get("game_history", []),
            "teams_summary": summaries,
            "standings": player_standings(),
            "open_week": state.get("open_week"),
            "live": live_status(),
            "team_plan": team_plan(),
            "weeks_played": weeks_played(),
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
        "settings": student_settings(),
        "total_rounds": state["settings"]["rounds"] if _horizon_shown() else None,
        "players": {pid: player_info(state["players"][pid])},
        "teams": _own_overview(teams_overview(), pid),
        "rounds_data": rounds_data,
        "game_history": [_student_history_entry(e, pid) for e in state.get("game_history", [])],
        "teams_summary": student_summaries(summaries, pid, reveal),
        "standings": player_standings() if reveal else [],
        "open_orders": open_orders(pid),
    }


# ── Broadcasts ───────────────────────────────────────────────────────────────

def _own_overview(overview: list[dict], player_id: str) -> list[dict]:
    """The player's team from results.teams_overview(), whose members are dicts. Only
    the player's own seats if the other seats are hidden (partners_hidden)."""
    own = [t for t in overview if any(m["id"] == player_id for m in t["members"])]
    if not partners_hidden():
        return own
    return [{"id": t["id"], "name": t["name"],
             "members": [m for m in t["members"] if m["id"] == player_id],
             "role_map": {role: pid for role, pid in t["role_map"].items() if pid == player_id}}
            for t in own]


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
    return {"type": msg["type"], "game_num": msg["game_num"], "prizes": msg["prizes"],
            "teams": student_summaries(msg["teams"], pid, True), "standings": msg["standings"]}


def _unchanged(msg: dict, pid: str) -> dict:
    return msg


def order_counts(counts: dict) -> dict:
    """How many orders of the open week are in, for a student: nothing while the other
    seats are hidden, since the counts would tell how many students play."""
    if partners_hidden():
        return {k: v for k, v in counts.items() if k not in ("orders_received", "orders_expected")}
    return counts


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
    "order_submitted": lambda msg, pid: order_counts(msg),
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
    if not build:
        return None
    built = build(msg, viewer.player_id)
    if "total_rounds" in built and not _horizon_shown():
        built = {k: v for k, v in built.items() if k != "total_rounds"}
    return built
