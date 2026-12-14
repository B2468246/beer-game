"""Humans and AI agents get the same information (findings V2-01, V4-01, V4-07, V2-08).

The order form's figures come from seatFields in static/js/core.js; the agent's weekly
message must carry each of them, the Factory's two supply-line figures separately, and
the loads of the trucks on the road to the seat, which a student sees on the board.
A teammate's trucks show no loads during play, for students and agents alike.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from beergame.prompts import week_message
from support import ROLES, create_session, get_state, join_players, start, submit_week, wait_for_state

CORE_JS = Path(__file__).resolve().parent.parent / "static" / "js" / "core.js"

# A view whose figures are all different, so each can be found in the message.
VIEW = {"week": 6, "incoming_shipment": 101, "incoming_order": 102, "on_hand": 103,
        "backlog": 104, "in_transit": 105, "in_transit_by_week": [50, 55],
        "in_production": 106, "on_order": 107, "inventory_position": 108,
        "cost_so_far": 109.5}
SHOWN = {"cost_so_far": "$109.50"}


def form_figures() -> set[str]:
    body = CORE_JS.read_text().split("function seatFields(role)")[1].split("\n}\n")[0]
    return set(re.findall(r"\['(\w+)', '", body))


def run_core_js(expression: str):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    script = ("const vm = require('vm'), fs = require('fs'); const ctx = {}; "
              "vm.createContext(ctx); vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), ctx); "
              f"console.log(JSON.stringify(vm.runInContext({json.dumps(expression)}, ctx)));")
    out = subprocess.run(["node", "-e", script, str(CORE_JS)], capture_output=True, text=True,
                         check=True)
    return json.loads(out.stdout)


@pytest.mark.parametrize("role", ROLES)
def test_every_figure_of_the_order_form_is_in_the_agents_message(role):
    figures = form_figures()
    assert figures == {"incoming_shipment", "incoming_order", "on_hand", "backlog",
                       "in_transit", "in_production", "on_order", "inventory_position",
                       "cost_so_far"}
    not_on_form = "on_order" if role == "Factory" else "in_production"

    message = week_message({**VIEW, "role": role}, [])

    for key in figures - {not_on_form}:
        assert SHOWN.get(key, f": {VIEW[key]} units") in message, (role, key)


def test_the_factory_agent_gets_in_transit_and_in_production_apart():
    message = week_message({**VIEW, "role": "Factory"}, [])

    assert "In transit to you: 105 units" in message
    assert "In production: 106 units" in message
    assert str(105 + 106) not in message


@pytest.mark.parametrize("role", ROLES[:3])
def test_the_agent_gets_the_loads_of_the_trucks_on_the_road_to_it(role):
    message = week_message({**VIEW, "role": role}, [])

    assert "In transit to you: 105 units (arriving next week: 50, in 2 weeks: 55)" in message


def test_the_seat_view_carries_the_trucks_on_the_road_to_the_seat(client):
    sid = create_session(client, rounds=3, play_mode="human", lead_time=2)
    join_players(client, sid, 4)
    (team,) = start(client, sid)["teams"]
    retailer = team["role_map"]["Retailer"]
    wait_for_state(client, sid, lambda s: s["open_week"] is not None)

    (form,) = get_state(client, sid, player_id=retailer)["open_orders"]

    assert form["view"]["in_transit_by_week"] == [4, 4]
    assert sum(form["view"]["in_transit_by_week"]) == form["view"]["in_transit"]


def test_teammates_trucks_show_no_loads_during_play(client):
    sid = create_session(client, rounds=3, play_mode="human", lead_time=2)
    join_players(client, sid, 4)
    (team,) = start(client, sid)["teams"]
    submit_week(client, sid, team, 1, {(role, 1): 6 for role in ROLES})
    wait_for_state(client, sid, lambda s: s["current_round"] == 2)
    wholesaler = team["role_map"]["Wholesaler"]

    state = get_state(client, sid, player_id=wholesaler)

    rows = state["rounds_data"][team["id"]]
    assert all(isinstance(units, int) for units in rows["Wholesaler"][0]["pipeline_detail"])
    (summary,) = state["teams_summary"]
    for role in ["Retailer", "Distributor", "Factory"]:
        seat = next(r for r in summary["roles"] if r["role"] == role)
        for row in (rows[role][0], seat["rounds"][0]):
            assert row["pipeline_detail"] and set(row["pipeline_detail"]) == {None}, role
    assert rows["Retailer"][0]["pipeline_detail"] == [None, None]


def test_the_factory_is_told_where_its_shipments_come_from():
    fields = run_core_js("seatFields('Factory')")
    shipment = next(f for f in fields if f[0] == "incoming_shipment")
    assert "own production" in shipment[2]

    figures = dict(run_core_js("guideFigures()"))
    assert "At the Factory" in figures["Shipment received"]
    assert "own production" in figures["Shipment received"]


@pytest.mark.asyncio
async def test_the_demo_agent_does_not_name_server_settings():
    from beergame.agents import Seat, fake_decision
    from beergame.config import default_settings

    seat = Seat(view={**VIEW, "role": "Retailer"}, history=[], instructions="",
                settings=default_settings())

    reasoning = fake_decision(seat).reasoning

    assert "BEERGAME" not in reasoning and "Fake" not in reasoning
    assert reasoning == "Demo agent: ordered the incoming order of 102 units."
