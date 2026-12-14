"""Beer Game mechanics for one team's supply chain, one week at a time.

These functions only touch the team state and settings they are given. A week:
  1. every stage receives the shipment due this week;
  2. the factory's finished production enters its shipping pipeline;
  3. every stage ships to its downstream customer (new demand plus backlog);
  4. every stage decides on an order (human or AI, outside this module), all on
     the same post-shipping view (seat_view);
  5. orders are placed and the week's costs are booked.
"""

import random

from .config import ROLES

FACTORY = "Manufacturer"


def generate_demand_sequence(settings: dict) -> list[int]:
    n = settings["rounds"]

    if settings["demand_type"] == "step_variance":
        mean = settings["step_demand_before"]
        std = settings.get("demand_std", 2)
        return [max(0, round(mean + random.gauss(0, std))) for _ in range(n)]

    before = settings["step_demand_before"]
    after = settings["step_demand_after"]
    switch = settings["step_round"] - 1  # 0-indexed
    return [before if i < switch else after for i in range(n)]


def new_team_state(settings: dict) -> dict:
    """Start-of-game state for the four stages of one team."""
    lead_time = settings["lead_time"]
    init_inv = settings["initial_inventory"]
    init_pipe = settings["initial_pipeline"]

    team_state = {}
    for role in ROLES:
        team_state[role] = {
            "inventory": init_inv,
            "backlog": 0,
            "pipeline": [init_pipe] * lead_time,  # pipeline[0] arrives next week
            "outstanding": 0,            # units ordered from upstream but not yet shipped
            "cumulative_cost": 0.0,
            "orders_placed": [],         # for the bullwhip ratio
            "demands_received": [],
            "pending_from_downstream": 0,
        }

    # The factory's orders first wait in a production queue and join the shipping
    # pipeline factory_production_delay weeks later (finish_production), so its goods
    # take lead_time + delay weeks in total. The queue is emptied into the pipeline
    # before each decision, so the shown inventory position counts production once.
    prod_delay = settings.get("factory_production_delay", 1)
    if prod_delay:
        team_state[FACTORY]["production_queue"] = [init_pipe] * prod_delay
    return team_state


def stage_demands(customer_demand: int, records: dict, settings: dict) -> dict:
    """Demand per stage this week.

    The Retailer gets the customer demand; every other stage gets the order its
    downstream stage placed last week (`records` holds the team's weekly records).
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
            demands[role] = settings.get("step_demand_before", 4)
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
    """Step 2: the factory's oldest production batch enters its shipping pipeline."""
    factory = ts[FACTORY]
    if factory.get("production_queue"):
        factory["pipeline"].append(factory["production_queue"].pop(0))


def ship_downstream(ts: dict, demands: dict) -> dict:
    """Step 3: every stage ships new demand plus backlog, as far as stock allows."""
    shipped = {}
    for i, role in enumerate(ROLES):
        rs = ts[role]
        demand = demands[role]
        rs["demands_received"].append(demand)

        total_demand = demand + rs["backlog"]
        sent = min(rs["inventory"], total_demand)
        rs["inventory"] -= sent
        rs["backlog"] = total_demand - sent
        shipped[role] = sent

        # What we ship enters the downstream stage's pipeline and settles its open order.
        if i > 0:
            customer = ts[ROLES[i - 1]]
            customer["pipeline"].append(sent)
            customer["outstanding"] = max(0, customer["outstanding"] - sent)
    return shipped


def start_week(ts: dict, demands: dict) -> tuple[dict, dict]:
    """Steps 1 to 3. Returns (incoming, shipped) per role."""
    incoming = receive_shipments(ts)
    finish_production(ts)
    shipped = ship_downstream(ts, demands)
    return incoming, shipped


def displayed_incoming(incoming: dict, settings: dict) -> dict:
    """Incoming shipments as shown and recorded (see factory_incoming_placeholder)."""
    shown = dict(incoming)
    placeholder = settings.get("factory_incoming_placeholder")
    if placeholder is not None:
        shown[FACTORY] = placeholder
    return shown


def week_cost(rs: dict, settings: dict) -> float:
    return settings["holding_cost"] * rs["inventory"] + settings["backlog_cost"] * rs["backlog"]


def seat_view(ts: dict, role: str, week: int, demands: dict, shown_incoming: dict,
              settings: dict) -> dict:
    """What the player of `role` sees when deciding this week's order (after step 3).

    `demands` is this week's incoming order per role (customer demand for the
    Retailer) and `shown_incoming` the shipment received per role.
    """
    rs = ts[role]
    in_transit = sum(rs["pipeline"])
    in_production = sum(rs.get("production_queue", []))
    return {
        "week": week,
        "role": role,
        "incoming_order": demands[role],
        "incoming_shipment": shown_incoming[role],
        "on_hand": rs["inventory"],
        "backlog": rs["backlog"],
        "in_transit": in_transit,
        "in_production": in_production,
        "on_order": rs["outstanding"],
        "inventory_position": (rs["inventory"] + in_transit + in_production
                               + rs["outstanding"] - rs["backlog"]),
        # Includes this week's holding and backlog cost, which is booked right after.
        "cost_so_far": rs["cumulative_cost"] + week_cost(rs, settings),
    }


def place_orders(ts: dict, week: int, demands: dict, incoming: dict, shipped: dict,
                 orders: dict, notes: dict, settings: dict) -> dict:
    """Step 5: place every stage's order, book costs, return the week's records.

    `notes[role]` holds extra fields for the record, such as the reasoning and
    who decided the order.
    """
    shown_incoming = displayed_incoming(incoming, settings)
    records = {}
    for role in ROLES:
        rs = ts[role]
        order = orders[role]
        rs["orders_placed"].append(order)

        if role == FACTORY:
            queue = rs.get("production_queue")
            if queue is not None:
                queue.append(order)          # starts production now
            else:
                rs["pipeline"].append(order)  # no production delay configured
        else:
            rs["outstanding"] += order       # the upstream stage fills it from next week

        cost = week_cost(rs, settings)
        rs["cumulative_cost"] += cost

        records[role] = {
            "round": week,
            "demand": demands[role],
            "inventory": rs["inventory"],
            "backlog": rs["backlog"],
            "pipeline": sum(rs["pipeline"]),
            "pipeline_detail": list(rs["pipeline"]),
            "shipped": shipped[role],
            "outstanding": rs["outstanding"],
            "order": order,
            "cost": cost,
            "cumulative_cost": rs["cumulative_cost"],
            "incoming_shipment": shown_incoming[role],
            **notes[role],
        }
    return records


def bullwhip(ts: dict) -> dict:
    """Per role: variance of orders placed / variance of demand received."""
    ratios = {}
    for role in ROLES:
        orders = ts[role]["orders_placed"]
        demands = ts[role]["demands_received"]
        if len(demands) > 1 and len(orders) > 1:
            var_orders = _variance(orders)
            var_demands = _variance(demands)
            ratios[role] = round(var_orders / var_demands, 2) if var_demands > 0 else 0.0
        else:
            ratios[role] = 0.0
    return ratios


def _variance(values: list) -> float:
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)
