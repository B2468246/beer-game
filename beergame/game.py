"""The game loop: one week step for every play mode, and the instructor's controls.

Every week, every team first receives and ships (engine steps 1 and 2). Then every
seat decides on the same post-shipping view (engine.seat_view): a human seat through
the order form, an AI seat through its agent, both at the same time. During warm-up
weeks every order is fixed. Then the orders are placed and costs booked (steps 4, 5).

Who decides a seat is stored per team in team["controllers"] ({role: "human" | "ai"},
see teams.seat_controllers): every seat in the Humans mode, none in the AI agents mode,
and in the Humans + AI agents mode ("mixed") the seats that have a student.

One week loop runs per session at most (`running_games` keeps its task). While it runs
the instructor can pause and resume it, close the open week at once ("Advance now") or
end the game; routes that reset the session refuse while a game is playing and stop a
loop that is still finishing (`stop_loop`). Waiting steps (paused, collecting human
orders) re-check their condition whenever the session is woken (`wake`).

All functions work on the currently bound session (see store.state).
"""

import asyncio
import logging
import time
from typing import Callable, Optional

from . import access, agents, views
from .agents import AgentUnavailableError, Seat
from .config import HUMAN_ORDER_TIMEOUT_SECONDS, ROLES, WEEK_PAUSE_SECONDS
from .engine import (generate_demand_sequence, new_team_state, place_orders, seat_view,
                     stage_demands, start_week)
from .results import compute_prizes, get_teams_summary, player_standings
from .store import bound_session, current_session_id, save_state, state
from .teams import AI, HUMAN, ai_seat_count, mixed_human_roles, seat_controllers, team_sizes
from .ws import broadcast

log = logging.getLogger("beergame.game")

WARM_UP = "warm_up"   # the controller recorded for fixed warm-up orders

# How a game ended (game_meta["end"]).
END_COMPLETE = "complete"
END_BY_INSTRUCTOR = "ended"
END_CRASHED = "crashed"

GAME_CRASHED_DETAIL = ("The game stopped because of an unexpected server error. "
                       "The weeks played so far are kept.")
GAME_STILL_RUNNING = "The previous game is still finishing. Try again in a moment."
INSTRUCTOR_PAUSE = {"reason": "instructor",
                    "detail": ("You paused the game. Players can still submit orders; "
                               "the week closes only after you resume.")}

# How long a reset waits for a finishing week loop before cancelling it.
FINISH_GRACE_SECONDS = 5.0

# The running week loop per session, and the event that wakes its waiting steps.
running_games: dict[str, asyncio.Task] = {}
wake_events: dict[str, asyncio.Event] = {}


# ── Seats and starting a game ────────────────────────────────────────────────

def needs_design_phase() -> bool:
    """True if students write instructions for their agents before a game begins."""
    return state["settings"]["play_mode"] == "ai"


def decision_weeks() -> int:
    """Weeks in which the seats decide (the warm-up weeks have fixed orders)."""
    settings = state["settings"]
    return max(0, settings["rounds"] - settings["warm_up_weeks"])


def planned_team_sizes() -> list[int]:
    """Players per team if the instructor started now."""
    return team_sizes(len(state["players"]), mixed_human_roles(state["settings"]))


def formed_team_sizes() -> list[int]:
    return [len(team["members"]) for team in state["teams"]]


def projected_ai_calls(sizes: list[int]) -> int:
    """AI calls a game of teams with these sizes needs at most: one per AI seat and
    decision week."""
    return ai_seat_count(sizes, state["settings"]) * decision_weeks()


def no_more_games() -> Optional[str]:
    """Why no further game can begin in this session, or None."""
    total = state["settings"]["total_games"]
    if views.games_played() >= total:
        return (f"All {total} game{'s' if total != 1 else ''} of this session have been played. "
                "Create a new session to play more.")
    return None


def cannot_start(sizes: list[int]) -> Optional[str]:
    """Why a game of teams with these sizes cannot start now, or None (no state change)."""
    calls = projected_ai_calls(sizes)
    if not calls:
        return no_more_games()
    sid = current_session_id.get()
    if not agents.runtime().available_for(sid):
        return access.policy().ai_unavailable_reason()
    return no_more_games() or agents.runtime().meter.capacity_refusal(sid, calls)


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
    sizes = formed_team_sizes()
    refusal = cannot_start(sizes)
    calls = projected_ai_calls(sizes)
    if refusal is None and calls:
        refusal = agents.runtime().meter.reserve(sid, calls)
    if refusal:
        return refusal

    state["phase"] = "playing"
    state["pause"] = None
    state["game_error"] = None
    state["open_week"] = None
    state["current_round"] = 0
    state["demand_sequence"] = generate_demand_sequence(state["settings"])
    state["rounds_data"] = {team["id"]: {role: [] for role in ROLES} for team in state["teams"]}
    for team in state["teams"]:
        team["controllers"] = seat_controllers(team, state["settings"])
    state["game_meta"] = _game_meta()
    save_state()

    await broadcast({"type": "game_begin", "total_rounds": state["settings"]["rounds"],
                     "play_mode": state["settings"]["play_mode"]})

    running_games[sid] = asyncio.create_task(_run_in_session(sid))
    return None


def _instructions(team: dict, role: str) -> str:
    """The instructions of the agent in an AI seat; empty means the default objective.

    AI agents mode: the last ones the player of `role` locked in. Humans + AI agents
    mode: the instructor's instructions for every AI agent.
    """
    settings = state["settings"]
    if settings["play_mode"] == "mixed":
        return settings["ai_instructions"]
    player = state["players"][team["role_map"][role]]
    return player.get("custom_prompts", {}).get(role, "")


def _ai_roles(team: dict) -> list[str]:
    return [role for role in ROLES if team["controllers"][role] == AI]


def _game_meta() -> dict:
    """Who plays this game: the agent version and the instructions per team and AI seat."""
    meta = {"game_num": len(state.get("game_history", [])) + 1,
            "play_mode": state["settings"]["play_mode"],
            "agent": None, "instructions": {}, "end": None}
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
            state["game_error"] = GAME_CRASHED_DETAIL
            try:
                await _finish_game(END_CRASHED)
            except Exception:
                log.exception("Could not report the crash in session %s", sid)
                state["phase"] = "finished"
                save_state()
        finally:
            agents.runtime().meter.release(sid)
            if running_games.get(sid) is asyncio.current_task():
                del running_games[sid]


async def stop_all_loops() -> None:
    """Server shutdown: end every week loop while the AI runtime still exists. The
    games stay "playing" on disk and end with the weeks played at the next start."""
    for sid in list(running_games):
        await stop_loop(sid, grace=0)


async def stop_loop(sid: str, grace: float = FINISH_GRACE_SECONDS) -> None:
    """Make sure no week loop of `sid` runs: wait up to `grace` seconds for it to end
    on its own (it may be announcing the results), then cancel it."""
    task = running_games.get(sid)
    if task is None or task.done():
        return
    if grace:
        await asyncio.wait({task}, timeout=grace)
    if not task.done():
        task.cancel()
        await asyncio.wait({task})


def forget_session(sid: str) -> None:
    wake_events.pop(sid, None)


# ── Waiting, pause, advance, end ─────────────────────────────────────────────

def wake() -> None:
    """Let every waiting step of the bound session check its condition again."""
    event = wake_events.get(current_session_id.get())
    if event is not None:
        event.set()


async def _wait_until(done: Callable[[], bool],
                      seconds_left: Callable[[], Optional[float]] = lambda: None) -> None:
    """Wait until done() is true. Checked again on every wake() and, if seconds_left()
    gives a number, when that time has passed."""
    event = wake_events.setdefault(current_session_id.get(), asyncio.Event())
    while not done():
        event.clear()
        try:
            await asyncio.wait_for(event.wait(), seconds_left())
        except asyncio.TimeoutError:
            pass


async def pause_game(info: dict) -> bool:
    """Pause the bound session's game. False if it is already paused.

    An AI failure during the instructor's pause replaces its reason (the pause keeps
    its start), so the instructor sees why the agents stopped.
    """
    current = state.get("pause")
    if current and info["reason"] == INSTRUCTOR_PAUSE["reason"]:
        return False
    state["pause"] = {**info, "since": current["since"] if current else time.time()}
    save_state()
    await broadcast({"type": "game_paused", "pause": state["pause"]})
    await broadcast_live()
    wake()
    return True


async def resume_game() -> bool:
    """End the bound session's pause. False if the game was not paused.

    The open week's automatic close moves back by the time the game was paused.
    """
    pause = state.get("pause")
    if not pause:
        return False
    week = state.get("open_week")
    if week:
        week["deadline"] += time.time() - pause["since"]
    state["pause"] = None
    save_state()
    await broadcast({"type": "game_resumed"})
    await broadcast_live()
    wake()
    return True


async def wait_while_paused() -> None:
    await _wait_until(lambda: not state.get("pause"))


async def advance_week() -> bool:
    """Close the open week now; missing human orders become automatic orders.

    False if no week is waiting for human orders.
    """
    week = state.get("open_week")
    if not week:
        return False
    week["advance"] = True
    save_state()
    wake()
    return True


async def end_game() -> Optional[str]:
    """Stop the running game now and show the results of the weeks played. Or why not."""
    if state["phase"] != "playing":
        return "No game is running."
    await stop_loop(current_session_id.get(), grace=0)
    if state["phase"] == "playing":   # the loop had not finished on its own
        await _finish_game(END_BY_INSTRUCTOR)
    return None


async def broadcast_live() -> None:
    """Send the instructor the live status of the running week (views.live_status)."""
    await broadcast({"type": "live_status", "live": views.live_status()})


# ── The weeks ────────────────────────────────────────────────────────────────

async def run_game():
    """Play every week for every team, then announce the results."""
    settings = state["settings"]
    n_rounds = settings["rounds"]
    team_states = {team["id"]: new_team_state(settings) for team in state["teams"]}

    for week in range(1, n_rounds + 1):
        await wait_while_paused()
        state["current_round"] = week
        await broadcast_live()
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
        await broadcast_live()
        await asyncio.sleep(WEEK_PAUSE_SECONDS)

    await _finish_game(END_COMPLETE)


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


def _notes(controller: str, reasoning: str = "", auto_order: bool = False) -> dict:
    """Who decided a seat's order, stored with the week's record."""
    return {"reasoning": reasoning, "controller": controller, "auto_order": auto_order,
            "ai_fallback": False, "ai_error": None}


def _warm_up_decision(settings: dict) -> tuple[int, dict]:
    return settings["initial_pipeline"], _notes(WARM_UP)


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


async def _finish_game(end: str):
    """The game is over (played to the end, ended by the instructor, or crashed).

    The unused AI calls go back to the server first, so the results show what is left.
    """
    sid = current_session_id.get()
    meter = agents.runtime().meter
    meter.release(sid)
    state["ai_usage"] = meter.session_report(sid)
    state["phase"] = "finished"
    state["open_week"] = None
    state["pause"] = None
    meta = state.get("game_meta") or {}
    meta["end"] = end
    state["game_meta"] = meta
    save_state()
    summaries = get_teams_summary()
    await broadcast({
        "type": "game_finished",
        "teams": summaries,
        "standings": player_standings(),
        "game_num": views.game_number(),
        "prizes": compute_prizes(summaries, state["settings"]["individual_prizes"]),
        "end": end,
        "weeks_played": views.weeks_played(),
        "game_error": state.get("game_error"),
        "ai_usage": views.ai_usage(),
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
            await pause_game(fatal.pause_info())
            await wait_while_paused()
        pending = failed
    return {role: (decision.order, decision.record_fields()) for role, decision in decisions.items()}


# ── Human seats ──────────────────────────────────────────────────────────────

def _order_request(team: dict, role: str, view: dict) -> dict:
    """The order form of one human seat: its view and the order it placed last week."""
    history = state["rounds_data"][team["id"]][role]
    return {"player_id": team["role_map"][role], "team_id": team["id"],
            "team_name": team["name"], "role": role, "view": view,
            "last_order": history[-1]["order"] if history else None}


def _week_closes(week: dict) -> bool:
    """The instructor advanced, or (not paused) every order is in or the time is up."""
    if week["advance"]:
        return True
    if state.get("pause"):
        return False
    return views.orders_received(week) >= len(week["requests"]) or views.order_seconds_left(week) <= 0


def _countdown(week: dict) -> Optional[float]:
    return None if state.get("pause") else views.order_seconds_left(week)


async def _human_decisions(week: int, week_views: dict, seats: list) -> dict:
    """Open the week for the human seats, wait for their orders, close it again.

    A missing order (the instructor advanced, or HUMAN_ORDER_TIMEOUT_SECONDS passed)
    repeats the seat's last order, in week 1 the initial order slip, and is recorded
    with auto_order=True.
    """
    requests = [_order_request(team, role, week_views[team["id"]][role]) for team, role in seats]
    open_week = {"week": week, "requests": requests, "orders": {}, "advance": False,
                 "deadline": time.time() + HUMAN_ORDER_TIMEOUT_SECONDS}
    state["open_week"] = open_week
    save_state()
    await broadcast({"type": "order_request", "round": week,
                     "total_rounds": state["settings"]["rounds"], "requests": requests})
    await broadcast_live()
    await _wait_until(lambda: _week_closes(open_week), lambda: _countdown(open_week))
    state["open_week"] = None

    decisions: dict[str, dict] = {}
    for request in requests:
        order = open_week["orders"].get(request["team_id"], {}).get(request["role"])
        missing = order is None
        if missing:
            order = _missing_order(request)
        decisions.setdefault(request["team_id"], {})[request["role"]] = (
            order, _notes(HUMAN, auto_order=missing))
    return decisions


def _missing_order(request: dict) -> int:
    last = request["last_order"]
    return last if last is not None else state["settings"]["initial_pipeline"]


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
    counts = {"orders_received": views.orders_received(week),
              "orders_expected": len(week["requests"])}
    save_state()
    await broadcast({"type": "order_submitted", **counts})
    await broadcast_live()
    wake()
    return counts
