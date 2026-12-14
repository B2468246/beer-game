"""Pin the game mechanics: demand timing, the 3-week delay and cost bookkeeping."""

import pytest

from support import (
    ROLES,
    create_session,
    fixed_order_table,
    play_ai_game,
    play_human_game,
    table_responder,
    team_records,
)

# Recorded from the code before the module split (commit 2596778) with
# fixed_order_table(36) and default settings. The validated research engine
# gives the same per-role costs for this order table.
RECORDED_COSTS = {
    "Retailer": 288.5,
    "Wholesaler": 710.0,
    "Distributor": 466.5,
    "Factory": 1157.5,
}
RECORDED_CHAIN_COST = 2622.5


def test_customer_demand_is_4_until_week_4_then_8(client):
    sid = create_session(client, rounds=36, play_mode="human")
    records = team_records(play_human_game(client, sid, fixed_order_table(36)))

    demand = [week["demand"] for week in records["Retailer"]]

    assert demand == [4] * 4 + [8] * 32


@pytest.mark.parametrize("role", ROLES)
def test_order_placed_in_week_2_arrives_in_week_5(client, role):
    orders = {(r, week): 4 for r in ROLES for week in range(1, 9)}
    orders[(role, 2)] = 9
    sid = create_session(client, rounds=8, play_mode="human")
    records = team_records(play_human_game(client, sid, orders))

    incoming = [week["incoming_shipment"] for week in records[role]]

    assert incoming == [4, 4, 4, 4, 9, 4, 4, 4]


def test_fixed_order_table_reproduces_recorded_costs(client):
    sid = create_session(client, rounds=36, play_mode="human")
    records = team_records(play_human_game(client, sid, fixed_order_table(36)))

    costs = {role: records[role][-1]["cumulative_cost"] for role in ROLES}

    assert costs == RECORDED_COSTS
    assert sum(costs.values()) == RECORDED_CHAIN_COST


def test_ai_and_human_paths_record_identical_state(client, fake_anthropic):
    orders = fixed_order_table(36)
    fake_anthropic.responder = table_responder(orders)

    ai = team_records(play_ai_game(client, create_session(client, rounds=36, play_mode="ai")))
    human = team_records(
        play_human_game(client, create_session(client, rounds=36, play_mode="human"), orders)
    )

    decision_fields = {"reasoning", "controller", "auto_order", "ai_fallback", "ai_error"}

    def mechanics_only(records):
        return {
            role: [{k: v for k, v in week.items() if k not in decision_fields}
                   for week in records[role]]
            for role in ROLES
        }

    assert len(fake_anthropic.requests) == 36 * len(ROLES)
    assert mechanics_only(ai) == mechanics_only(human)
    assert {week["controller"] for role in ROLES for week in ai[role]} == {"ai"}
    assert {week["controller"] for role in ROLES for week in human[role]} == {"human"}
