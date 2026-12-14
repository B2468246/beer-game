"""The game loop: one week step for every play mode.

Every week, every team first receives and ships (engine steps 1 and 2). Then every
seat decides on the same post-shipping view (engine.seat_view): a human seat through
the order form, an AI seat through its agent, both at the same time. During warm-up
weeks every order is fixed. Then the orders are placed and costs booked (steps 4, 5).

Who decides a seat is stored per team in team["controllers"] ({role: "human" | "ai"}).

All functions work on the currently bound session (see store.state).
"""

import asyncio
import logging
import time
from typing import Optional

from . import access, agents, views
from .agents import AgentUnavailableError, Seat
from .config import HUMAN_ORDER_TIMEOUT_SECONDS, ROLES, WEEK_PAUSE_SECONDS
from .engine import (generate_demand_sequence, new_team_state, place_orders, seat_view,
                     stage_demands, start_week)
from .results import compute_prizes, get_teams_summary, player_standings
from .store import bound_session, current_session_id, save_state, state
from .teams import team_sizes
from .ws import broadcast

log = logging.getLogger("beergame.game")

HUMAN = "human"
AI = "ai"
WARM_UP = "warm_up"   # the controller recorded for fixed warm-up orders

GAME_CRASHED_DETAIL = ("The game stopped because of an unexpected server error. "
                       "The weeks played so far are kept.")
GAME_STILL_RUNNING = "The previous game is still finishing. Try again in a moment."

# Fires once every human seat has submitted its order for the open week, per session.
# The open week itself (requests and orders so far) is state["open_week"].
human_orders_ready: dict[str, asyncio.Event] = {}

# The running week loop per session, and the event that ends a pause.
running_games: dict[str, asyncio.Task] = {}
resume_events: dict[str, asyncio.Event] = {}


# ── Seats and starting a game ────────────────────────────────────────────────

def seat_controllers() -> dict[str, str]:
    """Who decides each role's order in a full team under the session's play mode."""
    source = HUMAN if state["settings"]["play_mode"] == "human" else AI
    return {role: source for role in ROLES}


def decision_weeks() -> int:
    """Weeks in which the seats decide (the warm-up weeks have fixed orders)."""
    settings = state["settings"]
    return max(0, settings["rounds"] - settings["warm_up_weeks"])


def projected_ai_calls(team_count: int) -> int:
    """AI calls a game needs at most: one per AI seat and decision week."""
    ai_seats = sum(1 for source in seat_controllers().values() if source == AI)
    return team_count * ai_seats * decision_weeks()


def no_more_games() -> Optional[str]:
    """Why no further game can begin in this session, or None."""
    total = state["settings"]["total_games"]
    if views.games_played() >= total:
        return (f"All {total} game{'s' if total != 1 else ''} of this session have been played. "
                "Create a new session to play more.")
    return None


def cannot_start(player_count: int) -> Optional[str]:
    """Why a game with `player_count` players cannot start now, or None (no state change)."""
    calls = projected_ai_calls(len(team_sizes(player_count)))
    if not calls:
        return no_more_games()
    if not agents.runtime().available_for(current_session_id.get()):
        return access.policy().ai_unavailable_reason()
    return no_more_games() or agents.runtime().meter.check_capacity(calls)


async def begin_game() -> Optional[str]:
    """Move from designing to playing and start the week loop in the background.

    Returns why the game cannot begin, or None. A game with AI seats first reserves
    its projected AI calls; the loop releases what is left when it ends.
    """
    sid = current_session_id.get()
    if state["phase"] != "designing":
        return "The game can begin only after the design phase."
    task = running_games.get(sid)
    if task is not None and not task.done():
        return GAME_STILL_RUNNING
    refusal = cannot_start(len(state["players"]))
    calls = projected_ai_calls(len(state["teams"]))
    if refusal is None and calls:
        refusal = agents.runtime().meter.reserve(sid, calls)
    if refusal:
        return refusal

    state["phase"] = "playing"
    state["pause"] = None
    state["game_error"] = None
    state["open_week"] = None
    state["demand_sequence"] = generate_demand_sequence(state["settings"])
    for team in state["teams"]:
        team["controllers"] = seat_controllers()
    state["game_meta"] = _game_meta()

    for player in state["players"].values():
        player["games_played"] = player.get("games_played", 0) + 1
    save_state()

    await broadcast({"type": "game_begin", "total_rounds": state["settings"]["rounds"],
                     "play_mode": state["settings"]["play_mode"]})

    running_games[sid] = asyncio.create_task(_run_in_session(sid))
    return None


def _instructions(team: dict, role: str) -> str:
    """The instructions the player of `role` wrote for their agent."""
    player = state["players"][team["role_map"][role]]
    return player.get("custom_prompts", {}).get(role, "")


def _ai_roles(team: dict) -> list[str]:
    return [role for role in ROLES if team["controllers"][role] == AI]


def _game_meta() -> dict:
    """Who plays this game: the agent version and the instructions per team and AI seat."""
    meta = {"game_num": len(state.get("game_history", [])) + 1,
            "play_mode": state["settings"]["play_mode"],
            "agent": None, "instructions": {}}
    if any(_ai_roles(team) for team in state["teams"]):
        meta["agent"] = agents.runtime().game_meta()
        meta["instructions"] = {team["id"]: {role: _instructions(team, role)
                                             for role in _ai_roles(team)}
                                for team in state["teams"]}
    return meta


async def _run_in_session(sid: str):
    """Run the week loop bound to `sid`; a crash ends the game and tells the instructor."""
    with bound_session(sid):
        try:
            await run_game()
        except Exception:
            log.exception("Game loop crashed in session %s", sid)
            state["phase"] = "finished"
            state["open_week"] = None
            state["game_error"] = GAME_CRASHED_DETAIL
            save_state()
            await broadcast({"type": "error", "message": "game_crashed",
                             "detail": GAME_CRASHED_DETAIL})
        finally:
            agents.runtime().meter.release(sid)
            if running_games.get(sid) is asyncio.current_task():
                del running_games[sid]


# ── Pause and resume ─────────────────────────────────────────────────────────

async def pause_until_resumed(info: dict) -> None:
    """Pause the bound session's game and wait until the instructor resumes it."""
    sid = current_session_id.get()
    event = resume_events.setdefault(sid, asyncio.Event())
    if not state.get("pause"):
        event.clear()
        state["pause"] = {**info, "since": time.time()}
        save_state()
        await broadcast({"type": "game_paused", "pause": state["pause"]})
    await event.wait()


async def resume_game() -> bool:
    """End the bound session's pause. False if the game was not paused."""
    if not state.get("pause"):
        return False
    state["pause"] = None
    save_state()
    resume_events.setdefault(current_session_id.get(), asyncio.Event()).set()
    await broadcast({"type": "game_resumed"})
    return True


# ── The weeks ────────────────────────────────────────────────────────────────

async def run_game():
    """Play every week for every team, then announce the results."""
    settings = state["settings"]
    n_rounds = settings["rounds"]

    team_states = {}
    for team in state["teams"]:
        team_states[team["id"]] = new_team_state(settings)
        state["rounds_data"][team["id"]] = {role: [] for role in ROLES}

    for week in range(1, n_rounds + 1):
        state["current_round"] = week
        await play_week(team_states, week, state["demand_sequence"][week - 1], settings)
        state["ai_usage"] = agents.runtime().meter.session_report(current_session_id.get())
        save_state()
        await broadcast({
            "type": "round_complete",
            "round": week,
            "total_rounds": n_rounds,
            "teams": get_teams_summary(),
            "ai_usage": views.ai_usage(),
        })
        await asyncio.sleep(WEEK_PAUSE_SECONDS)

    await _finish_game()


async def play_week(team_states: dict, week: int, customer_demand: int, settings: dict):
    """One week for every team: receive and ship, decide, place orders and book costs."""
    week_views, shipped = {}, {}
    for team in state["teams"]:
        tid = team["id"]
        ts = team_states[tid]
        demands = stage_demands(customer_demand, state["rounds_data"][tid], settings)
        incoming, shipped[tid] = start_week(ts, demands)
        week_views[tid] = {role: seat_view(ts, role, week, demands, incoming, settings)
                           for role in ROLES}

    warm_up = week <= settings["warm_up_weeks"]
    await broadcast({"type": "round_processing", "round": week, "total_rounds": settings["rounds"],
                     "warm_up_order": settings["initial_pipeline"] if warm_up else None})
    if warm_up:
        decisions = {tid: {role: _warm_up_decision(settings) for role in ROLES}
                     for tid in week_views}
    else:
        decisions = await _decide(week, week_views, settings)

    for team in state["teams"]:
        tid = team["id"]
        orders = {role: order for role, (order, _) in decisions[tid].items()}
        notes = {role: note for role, (_, note) in decisions[tid].items()}
        records = place_orders(team_states[tid], week, week_views[tid], shipped[tid],
                               orders, notes, settings)
        for role in ROLES:
            state["rounds_data"][tid][role].append(records[role])


def _warm_up_decision(settings: dict) -> tuple[int, dict]:
    return settings["initial_pipeline"], {"reasoning": "", "controller": WARM_UP,
                                          "ai_fallback": False, "ai_error": None}


async def _decide(week: int, week_views: dict, settings: dict) -> dict:
    """Every seat's (order, record notes), {team_id: {role: ...}}.

    The AI seats of all teams and the human seats decide at the same time.
    """
    decisions = {team["id"]: {} for team in state["teams"]}
    human_seats = [(team, role) for team in state["teams"] for role in ROLES
                   if team["controllers"][role] == HUMAN]
    ai_teams = [team for team in state["teams"] if _ai_roles(team)]

    async def ai_seats():
        results = await asyncio.gather(*(_ai_decisions(team, week_views[team["id"]], settings)
                                         for team in ai_teams))
        for team, team_decisions in zip(ai_teams, results):
            decisions[team["id"]].update(team_decisions)

    async def humans():
        for tid, team_decisions in (await _human_decisions(week, week_views, human_seats)).items():
            decisions[tid].update(team_decisions)

    # A TaskGroup cancels the other half if one half fails.
    async with asyncio.TaskGroup() as group:
        if ai_teams:
            group.create_task(ai_seats())
        if human_seats:
            group.create_task(humans())
    return decisions


async def _finish_game():
    state["phase"] = "finished"
    save_state()
    summaries = get_teams_summary()
    await broadcast({
        "type": "game_finished",
        "teams": summaries,
        "standings": player_standings(),
        "game_num": views.games_played(),
        "prizes": compute_prizes(summaries, state["settings"]["individual_prizes"]),
    })


# ── AI seats ─────────────────────────────────────────────────────────────────

async def _ai_decisions(team: dict, team_views: dict, settings: dict) -> dict:
    """The AI seats of one team decide concurrently. {role: (order, record notes)}.

    A fatal API error pauses the game; after Resume only the failed seats are asked again.
    """
    sid = current_session_id.get()
    records = state["rounds_data"][team["id"]]
    seats = {role: Seat(view=team_views[role], history=records[role],
                        instructions=_instructions(team, role), settings=settings)
             for role in _ai_roles(team)}
    decisions = {}
    pending = list(seats)
    while pending:
        results = await asyncio.gather(
            *(agents.runtime().decide(seats[role], sid) for role in pending),
            return_exceptions=True)
        failed, fatal = [], None
        for role, result in zip(pending, results):
            if isinstance(result, AgentUnavailableError):
                failed.append(role)
                fatal = result
            elif isinstance(result, BaseException):
                raise result
            else:
                decisions[role] = result
        if fatal:
            await pause_until_resumed(fatal.pause_info())
        pending = failed
    return {role: (decision.order, decision.record_fields())
            for role, decision in decisions.items()}


# ── Human seats ──────────────────────────────────────────────────────────────

def _order_request(team: dict, role: str, view: dict) -> dict:
    """The order form of one human seat: its view and the order it placed last week."""
    history = state["rounds_data"][team["id"]][role]
    return {"player_id": team["role_map"][role], "team_id": team["id"],
            "team_name": team["name"], "role": role, "view": view,
            "last_order": history[-1]["order"] if history else None}


async def _human_decisions(week: int, week_views: dict, seats: list) -> dict:
    """Open the week for the human seats, wait for their orders, close it again.

    After HUMAN_ORDER_TIMEOUT_SECONDS a missing order is the seat's incoming order.
    """
    sid = current_session_id.get()
    requests = [_order_request(team, role, week_views[team["id"]][role]) for team, role in seats]
    state["open_week"] = {"week": week, "requests": requests, "orders": {}}
    event = human_orders_ready[sid] = asyncio.Event()
    save_state()
    await broadcast({"type": "order_request", "round": week,
                     "total_rounds": state["settings"]["rounds"], "requests": requests})
    try:
        await asyncio.wait_for(event.wait(), timeout=HUMAN_ORDER_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        log.info("Week %s closed after the timeout in session %s", week, sid)
    finally:
        human_orders_ready.pop(sid, None)
    submitted = state["open_week"]["orders"]
    state["open_week"] = None

    decisions: dict[str, dict] = {}
    for team, role in seats:
        order = submitted.get(team["id"], {}).get(role)
        if order is None:
            order = week_views[team["id"]][role]["incoming_order"]
        decisions.setdefault(team["id"], {})[role] = (order, {
            "reasoning": "", "controller": HUMAN, "ai_fallback": False, "ai_error": None})
    return decisions


def open_week() -> Optional[int]:
    """The week whose human orders are being collected, or None."""
    week = state.get("open_week")
    return week["week"] if week else None


def awaits_order(team_id: str, role: str) -> bool:
    """True if the open week has an order form for this seat."""
    week = state.get("open_week")
    return bool(week) and any(r["team_id"] == team_id and r["role"] == role
                              for r in week["requests"])


async def submit_human_order(team_id: str, role: str, order: int) -> dict:
    """Store a checked human order for the open week (see api.submit_order).

    A seat may change its order until the week closes; it is counted once.
    """
    week = state["open_week"]
    week["orders"].setdefault(team_id, {})[role] = order
    expected = len(week["requests"])
    received = sum(len(roles) for roles in week["orders"].values())
    save_state()

    await broadcast({
        "type": "order_submitted",
        "orders_received": received,
        "orders_expected": expected,
    })

    if received >= expected:
        event = human_orders_ready.get(current_session_id.get())
        if event:
            event.set()

    return {"orders_received": received, "orders_expected": expected}
