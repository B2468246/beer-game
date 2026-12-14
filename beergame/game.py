"""The game loop: runs every team week by week and collects AI or human orders.

All functions work on the currently bound session (see store.state).
"""

import asyncio
import logging
import time
from typing import Optional

from . import access, agents, views
from .agents import AgentUnavailableError, Seat
from .config import HUMAN_ORDER_TIMEOUT_SECONDS, ROLES, WEEK_PAUSE_SECONDS
from .engine import (bullwhip, displayed_incoming, generate_demand_sequence, new_team_state,
                     place_orders, seat_view, stage_demands, start_week)
from .results import compute_prizes, get_cumulative_teams_summary, get_teams_summary
from .store import bound_session, current_session_id, save_state, state
from .teams import team_sizes
from .ws import broadcast

log = logging.getLogger("beergame.game")

GAME_CRASHED_DETAIL = ("The game stopped because of an unexpected server error. "
                       "The weeks played so far are kept.")
GAME_STILL_RUNNING = "The previous game is still finishing. Try again in a moment."

# Human mode: orders submitted for the open week, {session_id: {team_id: {role: order}}},
# and the event that fires once every role of every team has submitted.
pending_human_orders: dict[str, dict] = {}
human_orders_ready: dict[str, asyncio.Event] = {}

# The running week loop per session, and the event that ends a pause.
running_games: dict[str, asyncio.Task] = {}
resume_events: dict[str, asyncio.Event] = {}


def is_human_game() -> bool:
    return state["settings"]["play_mode"] == "human"


def projected_ai_calls(team_count: int) -> int:
    """AI calls a game needs at most: one per AI seat and week."""
    return 0 if is_human_game() else team_count * len(ROLES) * state["settings"]["rounds"]


def no_more_games() -> Optional[str]:
    """Why no further game can begin in this session, or None."""
    total = state["settings"]["total_games"]
    if views.games_played() >= total:
        return (f"All {total} game{'s' if total != 1 else ''} of this session have been played. "
                "Create a new session to play more.")
    return None


def cannot_start(player_count: int) -> Optional[str]:
    """Why a game with `player_count` players cannot start now, or None (no state change)."""
    if is_human_game():
        return no_more_games()
    if not agents.runtime().available_for(current_session_id.get()):
        return access.policy().ai_unavailable_reason()
    calls = projected_ai_calls(len(team_sizes(player_count)))
    return no_more_games() or agents.runtime().meter.check_capacity(calls)


async def begin_game() -> Optional[str]:
    """Move from designing to playing and start the week loop in the background.

    Returns why the game cannot begin, or None. An AI game first reserves its projected
    AI calls; the loop releases what is left when it ends.
    """
    sid = current_session_id.get()
    if state["phase"] != "designing":
        return "The game can begin only after the design phase."
    task = running_games.get(sid)
    if task is not None and not task.done():
        return GAME_STILL_RUNNING
    refusal = cannot_start(len(state["players"]))
    if refusal is None and not is_human_game():
        refusal = agents.runtime().meter.reserve(sid, projected_ai_calls(len(state["teams"])))
    if refusal:
        return refusal

    is_human = is_human_game()
    state["phase"] = "playing"
    state["pause"] = None
    state["game_error"] = None
    state["demand_sequence"] = generate_demand_sequence(state["settings"])
    state["game_meta"] = _game_meta(is_human)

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


def _game_meta(is_human: bool) -> dict:
    """Who plays this game: the agent version and the instructions per team and role."""
    meta = {"game_num": len(state.get("game_history", [])) + 1,
            "play_mode": "human" if is_human else "ai",
            "agent": None, "instructions": {}}
    if not is_human:
        meta["agent"] = agents.runtime().game_meta()
        meta["instructions"] = {team["id"]: {role: _instructions(team, role) for role in ROLES}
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


async def run_game():
    """Play every week for every team, then announce the results."""
    settings = state["settings"]
    n_rounds = settings["rounds"]
    demand_seq = state["demand_sequence"]

    team_states = {}
    for team in state["teams"]:
        team_states[team["id"]] = new_team_state(settings)
        state["rounds_data"][team["id"]] = {role: [] for role in ROLES}

    is_human = is_human_game()

    for week in range(1, n_rounds + 1):
        state["current_round"] = week
        customer_demand = demand_seq[week - 1]

        if is_human:
            await _play_week_human(team_states, week, customer_demand, settings)
        else:
            await _play_week_ai(team_states, week, customer_demand, settings)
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

    await _finish_game(team_states)


async def _finish_game(team_states: dict):
    state["phase"] = "finished"
    save_state()
    summaries = get_teams_summary()
    cumulative = get_cumulative_teams_summary()
    await broadcast({
        "type": "game_finished",
        "teams": summaries,
        "cumulative_teams": cumulative,
        "game_num": len(state.get("game_history", [])) + 1,
        "bullwhip": {team["id"]: bullwhip(team_states[team["id"]]) for team in state["teams"]},
        "prizes": compute_prizes(cumulative),
    })


async def play_team_week(team: dict, ts: dict, week: int, customer_demand: int,
                         settings: dict, decide) -> None:
    """One week for one team. `decide` returns ({role: order}, {role: record notes})."""
    records = state["rounds_data"][team["id"]]
    demands = stage_demands(customer_demand, records, settings)
    incoming, shipped = start_week(ts, demands)
    orders, notes = await decide(team, ts, week, demands, incoming)
    week_records = place_orders(ts, week, demands, incoming, shipped, orders, notes, settings)
    for role in ROLES:
        records[role].append(week_records[role])


# ── AI mode ──────────────────────────────────────────────────────────────────

async def _play_week_ai(team_states: dict, week: int, customer_demand: int, settings: dict):
    await broadcast({
        "type": "round_processing",
        "round": week,
        "total_rounds": settings["rounds"],
    })

    async def decide(team, ts, week, demands, incoming):
        return await _ai_decisions(team, ts, week, demands, incoming, settings)

    await asyncio.gather(*[
        play_team_week(team, team_states[team["id"]], week, customer_demand, settings, decide)
        for team in state["teams"]
    ])


async def _ai_decisions(team: dict, ts: dict, week: int, demands: dict, incoming: dict,
                        settings: dict) -> tuple[dict, dict]:
    """Ask the four agents of one team concurrently, all on the post-shipping state.

    A fatal API error pauses the game; after Resume only the failed seats are asked again.
    """
    sid = current_session_id.get()
    shown_incoming = displayed_incoming(incoming, settings)
    seats = {role: Seat(view=seat_view(ts, role, week, demands, shown_incoming, settings),
                        history=state["rounds_data"][team["id"]][role],
                        instructions=_instructions(team, role), settings=settings)
             for role in ROLES}
    decisions = {}
    pending = list(ROLES)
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
    orders = {role: decision.order for role, decision in decisions.items()}
    notes = {role: decision.record_fields() for role, decision in decisions.items()}
    return orders, notes


# ── Human mode ───────────────────────────────────────────────────────────────

async def _play_week_human(team_states: dict, week: int, customer_demand: int, settings: dict):
    sid = current_session_id.get()
    demands = {
        team["id"]: stage_demands(customer_demand, state["rounds_data"][team["id"]], settings)
        for team in state["teams"]
    }

    pending_human_orders[sid] = {}
    event = asyncio.Event()
    human_orders_ready[sid] = event

    await broadcast({
        "type": "order_request",
        "round": week,
        "total_rounds": settings["rounds"],
        "requests": _order_requests(team_states, demands, settings),
    })
    await broadcast({
        "type": "round_processing",
        "round": week,
        "total_rounds": settings["rounds"],
        "waiting_for_orders": True,
    })

    try:
        await asyncio.wait_for(event.wait(), timeout=HUMAN_ORDER_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        _fill_missing_orders(sid, demands)

    collected = pending_human_orders.pop(sid, {})
    human_orders_ready.pop(sid, None)

    for team in state["teams"]:
        submitted = collected.get(team["id"], {})

        async def decide(team, ts, week, demands, incoming, submitted=submitted):
            return _human_decisions(submitted, demands)

        await play_team_week(team, team_states[team["id"]], week, customer_demand, settings, decide)


def _order_requests(team_states: dict, demands: dict, settings: dict) -> list[dict]:
    """What each human sees before this week's shipments are processed."""
    requests = []
    for team in state["teams"]:
        ts = team_states[team["id"]]
        for role in ROLES:
            rs = ts[role]
            incoming = rs["pipeline"][0] if rs["pipeline"] else 0
            requests.append({
                "player_id": team["role_map"][role],
                "role": role,
                "team_id": team["id"],
                "team_name": team["name"],
                "demand": demands[team["id"]][role],
                "inventory": rs["inventory"] + incoming,
                "backlog": rs["backlog"],
                "pipeline": sum(rs["pipeline"][1:]),  # excludes the incoming shipment
                "outstanding": rs["outstanding"],
                "incoming_shipment": incoming,
                "cumulative_cost": rs["cumulative_cost"],
                "holding_cost": settings["holding_cost"],
                "backlog_cost": settings["backlog_cost"],
            })
    return requests


def _fill_missing_orders(sid: str, demands: dict) -> None:
    """After the timeout, a missing order equals the demand that stage received."""
    pending = pending_human_orders.setdefault(sid, {})
    for team in state["teams"]:
        team_orders = pending.setdefault(team["id"], {})
        for role in ROLES:
            team_orders.setdefault(role, demands[team["id"]][role])


def _human_decisions(submitted: dict, demands: dict) -> tuple[dict, dict]:
    orders = {role: submitted.get(role, demands[role]) for role in ROLES}
    notes = {role: {"reasoning": f"[Human] Ordered {orders[role]} units", "controller": "human",
                    "ai_fallback": False, "ai_error": None}
             for role in ROLES}
    return orders, notes


def open_week() -> Optional[int]:
    """The week whose human orders are being collected, or None."""
    if current_session_id.get() not in pending_human_orders:
        return None
    return state["current_round"]


async def submit_human_order(team_id: str, role: str, order: int) -> dict:
    """Store a checked human order for the open week (see api.submit_order).

    A seat may change its order until the week closes; it is counted once.
    """
    sid = current_session_id.get()
    pending_human_orders[sid].setdefault(team_id, {})[role] = order
    expected = len(state["teams"]) * len(ROLES)
    received = sum(len(roles) for roles in pending_human_orders[sid].values())

    await broadcast({
        "type": "order_submitted",
        "orders_received": received,
        "orders_expected": expected,
    })

    if received >= expected:
        event = human_orders_ready.get(sid)
        if event:
            event.set()

    return {"orders_received": received, "orders_expected": expected}
