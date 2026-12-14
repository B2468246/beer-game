"""Beer Game mechanics for one team's supply chain, one week at a time.

These functions only touch the team state and settings they are given. A week:
  1. every stage receives the shipment due this week;
  2. every stage ships to its downstream customer (new demand plus backlog);
  3. every seat decides on an order (human or AI, outside this module), all on
     the same post-shipping view (seat_view);
  4. orders are placed and the week's costs are booked (place_orders);
  5. the factory's batch produced this week (last week's order) enters shipping.

An order placed in week t arrives in week t + lead_time + 1 at every stage: one week
until the supplier ships it (for the factory: one week of production), then lead_time
weeks in transit. Step 5 comes after the decision so that the factory sees the batch
it is producing as "in production"; the state at the start of every week, and so every
shipment and cost, is the same as if the batch entered shipping before step 2.
"""

import random

from .config import FACTORY, FACTORY_PRODUCTION_WEEKS, RETAILER, ROLES


def generate_demand_sequence(settings: dict) -> list[int]:
    """Customer demand for every week of a game."""
    n = settings["rounds"]
    if settings["demand_type"] == "normal":
        rng = random.Random(settings["demand_seed"])
        mean, std = settings["demand_mean"], settings["demand_std"]
        return [max(0, round(rng.gauss(mean, std))) for _ in range(n)]

    before = settings["step_demand_before"]
    after = settings["step_demand_after"]
    switch = settings["step_round"] - 1  # 0-indexed
    return [before if i < switch else after for i in range(n)]


def new_team_state(settings: dict) -> dict:
    """Start-of-game state for the four stages of one team, in equilibrium.

    Every shipping slot and the factory's production slot hold `initial_pipeline`
    units, and every stage below the factory has an order of that size with its
    supplier (the initial order slip), which the supplier ships in week 1.
    """
    flow = settings["initial_pipeline"]
    team_state = {}
    for role in ROLES:
        team_state[role] = {
            "inventory": settings["initial_inventory"],
            "backlog": 0,
            "pipeline": [flow] * settings["lead_time"],  # pipeline[0] arrives next week
            # Ordered from the supplier but not yet shipped: the supplier's backlog
            # for this stage plus the order still in the mail.
            "outstanding": 0 if role == FACTORY else flow,
            "cumulative_cost": 0.0,
        }
    # The factory's orders wait here before they join its shipping pipeline.
    team_state[FACTORY]["production_queue"] = [flow] * FACTORY_PRODUCTION_WEEKS
    return team_state


def stage_demands(customer_demand: int, records: dict, settings: dict) -> dict:
    """The order every stage receives this week.

    The Retailer gets the customer demand; every other stage gets the order its
    downstream stage placed last week (`records` holds the team's weekly records),
    in week 1 the initial order slip.
    """
    demands = {}
    for i, role in enumerate(ROLES):
        if i == 0:
            demands[role] = customer_demand
            continue
        downstream_records = records[ROLES[i - 1]]
        if downstream_records:
            demands[role] = downstream_records[-1]["order"]
        else:
            demands[role] = settings["initial_pipeline"]
    return demands


def receive_shipments(ts: dict) -> dict:
    """Step 1: every stage takes the front of its pipeline into inventory."""
    incoming = {}
    for role in ROLES:
        rs = ts[role]
        arriving = rs["pipeline"].pop(0) if rs["pipeline"] else 0
        rs["inventory"] += arriving
        incoming[role] = arriving
    return incoming


def finish_production(ts: dict) -> None:
    """Step 5: the factory's oldest production batch enters its shipping pipeline."""
    factory = ts[FACTORY]
    factory["pipeline"].append(factory["production_queue"].pop(0))


def ship_downstream(ts: dict, demands: dict) -> dict:
    """Step 2: every stage ships new demand plus backlog, as far as stock allows."""
    shipped = {}
    for i, role in enumerate(ROLES):
        rs = ts[role]
        total_demand = demands[role] + rs["backlog"]
        sent = min(rs["inventory"], total_demand)
        rs["inventory"] -= sent
        rs["backlog"] = total_demand - sent
        shipped[role] = sent

        # What we ship enters the downstream stage's pipeline and settles its open order.
        if i > 0:
            customer = ts[ROLES[i - 1]]
            customer["pipeline"].append(sent)
            customer["outstanding"] -= sent
    return shipped


def start_week(ts: dict, demands: dict) -> tuple[dict, dict]:
    """Steps 1 and 2. Returns (incoming, shipped) per role."""
    incoming = receive_shipments(ts)
    shipped = ship_downstream(ts, demands)
    return incoming, shipped


def week_cost(rs: dict, settings: dict) -> float:
    return settings["holding_cost"] * rs["inventory"] + settings["backlog_cost"] * rs["backlog"]


def seat_view(ts: dict, role: str, week: int, demands: dict, incoming: dict,
              settings: dict) -> dict:
    """What the seat of `role` sees when it decides this week's order (after step 2).

    Humans and AI agents get these numbers. `demands` is this week's incoming order per
    role (customer demand for the Retailer) and `incoming` the shipment received per
    role. `in_transit_by_week` holds the loads of the trucks on the road to the seat,
    the next week's first, as a student's board shows them.
    """
    rs = ts[role]
    in_transit = sum(rs["pipeline"])
    in_production = sum(rs.get("production_queue", []))  # the factory only
    return {
        "week": week,
        "role": role,
        "incoming_order": demands[role],
        "incoming_shipment": incoming[role],
        "on_hand": rs["inventory"],
        "backlog": rs["backlog"],
        "in_transit": in_transit,
        "in_transit_by_week": list(rs["pipeline"]),
        "in_production": in_production,
        "on_order": rs["outstanding"],
        "inventory_position": (rs["inventory"] + in_transit + in_production
                               + rs["outstanding"] - rs["backlog"]),
        # Includes this week's holding and backlog cost, which is booked right after.
        "cost_so_far": rs["cumulative_cost"] + week_cost(rs, settings),
    }


def place_orders(ts: dict, week: int, views: dict, shipped: dict, orders: dict,
                 notes: dict, settings: dict) -> dict:
    """Steps 4 and 5: place every stage's order, book costs, return the week's records.

    A record holds the numbers the seat decided on (`views`, see seat_view) and the
    order. `notes[role]` holds who decided and why (controller, reasoning, ...).
    """
    records = {}
    for role in ROLES:
        rs = ts[role]
        view = views[role]
        order = orders[role]
        if role == FACTORY:
            rs["production_queue"].append(order)   # produced during next week
        else:
            rs["outstanding"] += order              # the supplier fills it from next week

        cost = week_cost(rs, settings)
        rs["cumulative_cost"] += cost

        records[role] = {
            "round": week,
            "demand": view["incoming_order"],
            "incoming_shipment": view["incoming_shipment"],
            "shipped": shipped[role],
            "inventory": view["on_hand"],
            "backlog": view["backlog"],
            "pipeline": view["in_transit"],
            "pipeline_detail": list(rs["pipeline"]),
            "in_production": view["in_production"],
            "outstanding": view["on_order"],
            "inventory_position": view["inventory_position"],
            "order": order,
            "cost": cost,
            "cumulative_cost": rs["cumulative_cost"],
            **notes[role],
        }
    finish_production(ts)
    return records


def bullwhip(records: dict) -> dict:
    """Per stage: variance of its orders / variance of customer demand over the game.

    None when the ratio is undefined (fewer than two weeks, or constant demand).
    """
    customer_variance = _variance([r["demand"] for r in records[RETAILER]])
    ratios = {}
    for role in ROLES:
        orders = [r["order"] for r in records[role]]
        defined = len(orders) > 1 and customer_variance > 0
        ratios[role] = round(_variance(orders) / customer_variance, 2) if defined else None
    return ratios


def _variance(values: list) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)
