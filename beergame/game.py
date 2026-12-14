"""The game loop: runs every team week by week and collects AI or human orders.

All functions work on the currently bound session (see store.state).
"""

import asyncio
from typing import Optional

from .agents import (agent_view, build_system_prompt, build_user_message, call_claude,
                     get_api_key)
from .config import HUMAN_ORDER_TIMEOUT_SECONDS, ROLES, WEEK_PAUSE_SECONDS
from .engine import (bullwhip, displayed_incoming, generate_demand_sequence, new_team_state,
                     place_orders, stage_demands, start_week)
from .results import compute_prizes, get_cumulative_teams_summary, get_teams_summary
from .store import bound_session, current_session_id, save_state, state
from .ws import broadcast

# Human mode: orders submitted for the open week, {session_id: {team_id: {role: order}}},
# and the event that fires once every role of every team has submitted.
pending_human_orders: dict[str, dict] = {}
human_orders_ready: dict[str, asyncio.Event] = {}


async def begin_game():
    """Move from designing to playing and start the week loop in the background."""
    if state["phase"] != "designing":
        return
    is_human = state["settings"].get("play_mode") == "human"
    if not is_human and not get_api_key():
        await broadcast({"type": "error", "message": "no_api_key",
                         "detail": "No Anthropic API key set. The professor must enter an API key before the game can start."})
        return
    state["phase"] = "playing"
    state["demand_sequence"] = generate_demand_sequence(state["settings"])

    for player in state["players"].values():
        player["games_played"] = player.get("games_played", 0) + 1
    save_state()

    await broadcast({"type": "game_begin", "total_rounds": state["settings"]["rounds"],
                     "play_mode": state["settings"].get("play_mode", "ai")})

    sid = current_session_id.get()

    async def run_in_session():
        with bound_session(sid):
            await run_game()

    asyncio.create_task(run_in_session())


async def run_game():
    """Play every week for every team, then announce the results."""
    settings = state["settings"]
    n_rounds = settings["rounds"]
    demand_seq = state["demand_sequence"]

    team_states = {}
    for team in state["teams"]:
        team_states[team["id"]] = new_team_state(settings)
        state["rounds_data"][team["id"]] = {role: [] for role in ROLES}

    is_human = settings.get("play_mode") == "human"

    for week in range(1, n_rounds + 1):
        state["current_round"] = week
        customer_demand = demand_seq[week - 1]

        if is_human:
            await _play_week_human(team_states, week, customer_demand, settings)
        else:
            await _play_week_ai(team_states, week, customer_demand, settings)

        save_state()
        await broadcast({
            "type": "round_complete",
            "round": week,
            "total_rounds": n_rounds,
            "teams": get_teams_summary(),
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
    """One week for one team. `decide` returns ({role: order}, {role: reasoning})."""
    records = state["rounds_data"][team["id"]]
    demands = stage_demands(customer_demand, records, settings)
    incoming, shipped = start_week(ts, demands)
    orders, reasoning = await decide(team, ts, week, demands, incoming)
    week_records = place_orders(ts, week, demands, incoming, shipped, orders, reasoning, settings)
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
    """Ask the four agents of one team concurrently, all on the post-shipping state."""
    shown_incoming = displayed_incoming(incoming, settings)
    calls = []
    for role in ROLES:
        view = agent_view(ts[role], week, demands[role], shown_incoming[role], settings)
        player = state["players"][team["role_map"][role]]
        custom_prompt = player.get("custom_prompts", {}).get(role, "")
        history = state["rounds_data"][team["id"]][role]
        calls.append(call_claude(
            get_api_key() or "",
            build_system_prompt(settings, custom_prompt),
            build_user_message(role, week, view, history),
        ))
    replies = await asyncio.gather(*calls)
    orders = {role: order for role, (order, _) in zip(ROLES, replies)}
    reasoning = {role: text for role, (_, text) in zip(ROLES, replies)}
    return orders, reasoning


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
    reasoning = {role: f"[Human] Ordered {orders[role]} units" for role in ROLES}
    return orders, reasoning


async def submit_human_order(player_id: str, team_id: str, role: str,
                             order: int) -> Optional[dict]:
    """Store a human order for the open week. Returns None if no week is open."""
    sid = current_session_id.get()
    if sid not in pending_human_orders:
        return None

    pending_human_orders[sid].setdefault(team_id, {})[role] = order
    expected = len(state["teams"]) * len(ROLES)
    received = sum(len(roles) for roles in pending_human_orders[sid].values())

    await broadcast({
        "type": "order_submitted",
        "player_id": player_id,
        "role": role,
        "orders_received": received,
        "orders_expected": expected,
    })

    if received >= expected:
        event = human_orders_ready.get(sid)
        if event:
            event.set()

    return {"orders_received": received, "orders_expected": expected}
