"""The engine on its own: the supply line every seat sees, the factory, demand, bullwhip."""

import pytest

from beergame.config import FACTORY, RETAILER, ROLES, default_settings
from beergame.engine import (bullwhip, generate_demand_sequence, new_team_state, place_orders,
                             seat_view, stage_demands, start_week)
from support import fixed_order_table

NOTES = {role: {} for role in ROLES}


def run(settings, orders, weeks, before_week=None):
    """Play `weeks` weeks of one team with orders[(role, week)].

    Returns (views, shipped, records): views[week][role] is what the seat decided on.
    `before_week(ts)` may change the team state at the start of every week.
    """
    demand = generate_demand_sequence({**settings, "rounds": weeks})
    ts = new_team_state(settings)
    records = {role: [] for role in ROLES}
    views, shipped = {}, {}
    for week in range(1, weeks + 1):
        if before_week:
            before_week(ts)
        demands = stage_demands(demand[week - 1], records, settings)
        incoming, shipped[week] = start_week(ts, demands)
        views[week] = {role: seat_view(ts, role, week, demands, incoming, settings)
                       for role in ROLES}
        week_orders = {role: orders[(role, week)] for role in ROLES}
        for role, record in place_orders(ts, week, views[week], shipped[week], week_orders,
                                         NOTES, settings).items():
            records[role].append(record)
    return views, shipped, records


def shortage_settings():
    """Little stock and a large step, so suppliers run short and backlogs build up."""
    return {**default_settings(), "initial_inventory": 0, "step_demand_after": 14}


def test_every_stage_starts_with_the_initial_order_slip():
    ts = new_team_state(default_settings())

    assert {role: ts[role]["outstanding"] for role in ROLES} == {
        "Retailer": 4, "Wholesaler": 4, "Distributor": 4, "Factory": 0}
    assert ts[FACTORY]["production_queue"] == [4]


@pytest.mark.parametrize("settings", [default_settings(), shortage_settings()])
def test_on_order_is_the_suppliers_backlog_when_the_seat_decides(settings):
    """Sterman's supply line: ordered, not yet shipped = the supplier's backlog for us.

    At decision time last week's order has already reached the supplier, so nothing
    is still in the mail. Holds from week 1, where the initial order slip is shipped.
    """
    views, _, _ = run(settings, fixed_order_table(36), 36)

    for week, seats in views.items():
        for i, role in enumerate(ROLES[:-1]):
            supplier = seats[ROLES[i + 1]]
            assert seats[role]["on_order"] == supplier["backlog"], (week, role)
        assert seats[FACTORY]["on_order"] == 0


@pytest.mark.parametrize("settings", [default_settings(), shortage_settings()])
def test_inventory_position_moves_by_order_minus_incoming_order(settings):
    orders = fixed_order_table(36)
    views, _, _ = run(settings, orders, 36)

    for week in range(2, 37):
        for role in ROLES:
            before, now = views[week - 1][role], views[week][role]
            expected = (before["inventory_position"] + orders[(role, week - 1)]
                        - now["incoming_order"])
            assert now["inventory_position"] == expected, (week, role)


@pytest.mark.parametrize("settings", [default_settings(), shortage_settings()])
def test_on_order_is_only_displayed_never_used_for_shipping(settings):
    """Shipments, stock, backlog and costs do not depend on the on-order bookkeeping,
    so counting the initial order slip changes no shipment and no cost."""
    orders = fixed_order_table(36)

    def scramble(ts):
        for role in ROLES:
            ts[role]["outstanding"] += 1000

    _, shipped, records = run(settings, orders, 36)
    _, shipped_scrambled, records_scrambled = run(settings, orders, 36, before_week=scramble)

    unaffected = ("demand", "incoming_shipment", "shipped", "inventory", "backlog",
                  "pipeline", "in_production", "order", "cost", "cumulative_cost")
    assert shipped == shipped_scrambled
    for role in ROLES:
        assert ([{k: r[k] for k in unaffected} for r in records[role]]
                == [{k: r[k] for k in unaffected} for r in records_scrambled[role]])


def test_the_factory_sees_last_weeks_order_in_production():
    orders = fixed_order_table(12)
    views, _, _ = run(default_settings(), orders, 12)

    assert views[1][FACTORY]["in_production"] == 4  # the starting production slot
    for week in range(2, 13):
        assert views[week][FACTORY]["in_production"] == orders[(FACTORY, week - 1)]
        assert views[week][FACTORY]["in_transit"] == (orders[(FACTORY, week - 2)] if week > 2
                                                      else 4)


@pytest.mark.parametrize("role", ROLES)
def test_week_1_view_is_in_equilibrium(role):
    views, _, _ = run(default_settings(), fixed_order_table(1), 1)

    assert views[1][role] == {
        "week": 1, "role": role, "incoming_order": 4, "incoming_shipment": 4, "on_hand": 12,
        "backlog": 0, "in_transit": 4 if role == FACTORY else 8,
        "in_transit_by_week": [4] if role == FACTORY else [4, 4],
        "in_production": 4 if role == FACTORY else 0, "on_order": 0,
        "inventory_position": 20, "cost_so_far": 6.0}


# ── Demand ───────────────────────────────────────────────────────────────────

def normal_demand(**overrides):
    return {**default_settings(), "demand_type": "normal", **overrides}


def test_random_normal_demand_repeats_with_the_same_seed():
    first = generate_demand_sequence(normal_demand(demand_seed=7))

    assert first == generate_demand_sequence(normal_demand(demand_seed=7))
    assert first != generate_demand_sequence(normal_demand(demand_seed=8))
    assert len(first) == 36 and len(set(first)) > 1


def test_random_normal_demand_is_never_negative_and_centred_on_the_mean():
    demand = generate_demand_sequence(normal_demand(rounds=60, demand_mean=3, demand_std=4))

    assert min(demand) == 0
    assert 2 <= sum(demand) / len(demand) <= 5


def test_random_demand_with_no_spread_is_the_mean():
    demand = generate_demand_sequence(normal_demand(demand_mean=6, demand_std=0))

    assert demand == [6] * 36


# ── Bullwhip ─────────────────────────────────────────────────────────────────

def records_with(customer: list, orders: dict) -> dict:
    """Weekly records with the given customer demand and orders per role."""
    return {role: [{"demand": customer[i] if role == RETAILER else None, "order": o}
                   for i, o in enumerate(orders[role])]
            for role in ROLES}


def test_bullwhip_divides_each_stages_order_variance_by_customer_demand_variance():
    customer = [4, 4, 8, 8]                  # variance 4
    orders = {"Retailer": [4, 4, 8, 8],      # variance 4
              "Wholesaler": [2, 2, 10, 10],  # variance 16
              "Distributor": [0, 0, 12, 12],  # variance 36
              "Factory": [6, 6, 6, 6]}        # variance 0

    assert bullwhip(records_with(customer, orders)) == {
        "Retailer": 1.0, "Wholesaler": 4.0, "Distributor": 9.0, "Factory": 0.0}


@pytest.mark.parametrize("customer, orders", [
    ([4, 4, 4], [1, 9, 4]),   # constant customer demand
    ([8], [3]),               # a single week
    ([], []),                 # no week played
])
def test_bullwhip_is_undefined_not_zero(customer, orders):
    ratios = bullwhip(records_with(customer, {role: orders for role in ROLES}))

    assert ratios == {role: None for role in ROLES}
