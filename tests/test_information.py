"""Information: humans and agents decide on the same numbers, and nobody sees more.

Humans get their order form from /api/state (open_orders), as a browser does after a
reload, and from the order_request broadcast, which carries the same requests.
"""

from beergame.prompts import week_message
from support import (ROLES, create_session, fixed_order_table, get_state, join_players,
                     play_ai_game, player_post, start, table_responder, team_records,
                     wait_for_state)

WEEKS = 12

# Record field -> view field: the history row shows the numbers the seat decided on.
RECORD_AS_VIEW = {"round": "week", "demand": "incoming_order",
                  "incoming_shipment": "incoming_shipment", "inventory": "on_hand",
                  "backlog": "backlog", "pipeline": "in_transit", "in_production": "in_production",
                  "outstanding": "on_order", "inventory_position": "inventory_position",
                  "cumulative_cost": "cost_so_far"}


def open_form(client, sid, team, role, week) -> dict:
    """The order form a seat's browser shows for `week` (after waiting for it to open)."""
    player = team["role_map"][role]
    state = wait_for_state(client, sid, lambda s: s["current_round"] == week
                           and s["open_week"] is not None)
    assert state["open_week"]["week"] == week
    (form,) = get_state(client, sid, player_id=player)["open_orders"]
    assert form["role"] == role and form["view"]["week"] == week
    return form


def play_human_game_reading_forms(client, sid, orders) -> tuple[dict, dict]:
    """Play a one-team human game; return (forms[(role, week)], final state)."""
    join_players(client, sid, 4)
    (team,) = start(client, sid)["teams"]
    forms = {}
    for week in range(1, WEEKS + 1):
        for role in ROLES:
            forms[(role, week)] = open_form(client, sid, team, role, week)
            response = player_post(client, sid, team["role_map"][role], "/api/submit-order",
                                   {"role": role, "round": week, "order": orders[(role, week)]})
            assert response.status_code == 200, response.text
    return forms, wait_for_state(client, sid, lambda s: s["phase"] == "finished")


def test_humans_see_exactly_what_the_agents_are_told(client, fake_anthropic):
    orders = fixed_order_table(WEEKS)
    fake_anthropic.responder = table_responder(orders)
    forms, human_final = play_human_game_reading_forms(
        client, create_session(client, rounds=WEEKS, play_mode="human"), orders)
    play_ai_game(client, create_session(client, rounds=WEEKS, play_mode="ai"))

    told = {}
    for body in fake_anthropic.requests:
        text = body["messages"][0]["content"]
        week, role = text.split(".")[0].split()[1], text.split("You are the ")[1].split(".")[0]
        told[(role, int(week))] = text
    history = team_records(human_final)
    for (role, week), form in forms.items():
        assert week_message(form["view"], history[role][:week - 1]) == told[(role, week)]


def test_order_form_history_and_records_show_the_same_numbers(client):
    orders = fixed_order_table(WEEKS)
    forms, final = play_human_game_reading_forms(
        client, create_session(client, rounds=WEEKS, play_mode="human"), orders)

    records = team_records(final)
    for (role, week), form in forms.items():
        record = records[role][week - 1]
        assert {view: record[field] for field, view in RECORD_AS_VIEW.items()} == \
            {view: form["view"][view] for view in RECORD_AS_VIEW.values()}, (role, week)
        assert record["order"] == orders[(role, week)]


def test_order_form_offers_the_last_own_order_never_the_incoming_order(client):
    orders = fixed_order_table(WEEKS)
    forms, _ = play_human_game_reading_forms(
        client, create_session(client, rounds=WEEKS, play_mode="human"), orders)

    for (role, week), form in forms.items():
        assert form["last_order"] == (orders[(role, week - 1)] if week > 1 else None)
        assert "order" not in form["view"]


def test_only_the_retailer_is_shown_customer_demand(client):
    sid = create_session(client, rounds=8, play_mode="human", step_round=2, step_demand_after=9)
    join_players(client, sid, 4)
    (team,) = start(client, sid)["teams"]
    for role in ROLES:
        open_form(client, sid, team, role, 1)
        player_post(client, sid, team["role_map"][role], "/api/submit-order",
                    {"role": role, "round": 1, "order": 5})

    retailer = open_form(client, sid, team, "Retailer", 2)
    assert retailer["view"]["incoming_order"] == 9
    for role in ROLES[1:]:
        player = team["role_map"][role]
        state = get_state(client, sid, player_id=player)
        (form,) = state["open_orders"]
        assert form["view"]["incoming_order"] == 5, role   # the order from downstream
        assert not {"step_demand_before", "step_demand_after", "demand_mean"} & set(state["settings"])
        assert "demand_sequence" not in state
        own_rows = state["rounds_data"][team["id"]]
        assert set(own_rows["Retailer"][0]) == {"round", "pipeline_detail"}
        (summary,) = state["teams_summary"]
        assert all("bullwhip" not in r for r in summary["roles"])


def test_students_are_not_told_the_number_of_weeks_unless_it_is_shown(client):
    hidden = create_session(client, rounds=7, play_mode="human")
    shown = create_session(client, rounds=7, play_mode="human", show_total_weeks=True)
    for sid in (hidden, shown):
        join_players(client, sid, 4, prefix=sid)
        start(client, sid)

    for sid, expected in ((hidden, None), (shown, 7)):
        player = next(iter(get_state(client, sid)["players"]))
        student = get_state(client, sid, player_id=player)
        assert student["total_rounds"] == expected
        assert student["settings"].get("rounds") == expected
        assert get_state(client, sid)["total_rounds"] == 7   # the instructor always knows


def test_an_open_order_form_survives_a_reload(client):
    sid = create_session(client, rounds=2, play_mode="human")
    join_players(client, sid, 4)
    (team,) = start(client, sid)["teams"]
    retailer = team["role_map"]["Retailer"]

    form = open_form(client, sid, team, "Retailer", 1)
    assert form["submitted"] is None

    player_post(client, sid, retailer, "/api/submit-order",
                {"role": "Retailer", "round": 1, "order": 7})
    (form,) = get_state(client, sid, player_id=retailer)["open_orders"]
    assert form["submitted"] == 7

    for role in ROLES[1:]:
        player_post(client, sid, team["role_map"][role], "/api/submit-order",
                    {"role": role, "round": 1, "order": 4})
    open_form(client, sid, team, "Retailer", 2)
    assert get_state(client, sid, player_id=retailer)["open_orders"][0]["submitted"] is None


# ── Warm-up ──────────────────────────────────────────────────────────────────

def test_warm_up_weeks_fix_every_order_without_asking_anyone(client):
    sid = create_session(client, rounds=4, play_mode="human", warm_up_weeks=2)
    join_players(client, sid, 4)
    (team,) = start(client, sid)["teams"]

    form = open_form(client, sid, team, "Factory", 3)   # weeks 1 and 2 ran on their own
    assert form["last_order"] == 4
    records = team_records(get_state(client, sid))
    for role in ROLES:
        assert [(w["order"], w["controller"]) for w in records[role]] == [(4, "warm_up")] * 2


def test_warm_up_weeks_need_no_ai_calls(start_app, fake_anthropic):
    client = start_app(BEERGAME_FAKE_AI="1")
    sid = create_session(client, rounds=5, play_mode="ai", warm_up_weeks=3)

    final = play_ai_game(client, sid)

    records = team_records(final)
    assert final["ai_usage"]["session"]["calls"] == 2 * len(ROLES)
    for role in ROLES:
        assert [w["controller"] for w in records[role]] == ["warm_up"] * 3 + ["ai"] * 2


def test_a_new_session_has_the_classroom_defaults(client):
    settings = get_state(client, create_session(client))["settings"]

    assert {k: settings[k] for k in ("rounds", "total_games", "show_total_weeks",
                                     "warm_up_weeks", "individual_prizes", "demand_type")} == {
        "rounds": 36, "total_games": 3, "show_total_weeks": False, "warm_up_weeks": 0,
        "individual_prizes": False, "demand_type": "step"}
    assert "factory_incoming_placeholder" not in settings


def test_random_demand_is_the_same_in_every_game_with_the_same_seed(client):
    demand = []
    for _ in range(2):
        sid = create_session(client, rounds=10, play_mode="human", demand_type="normal",
                             demand_mean=8, demand_std=3, demand_seed=42)
        join_players(client, sid, 4, prefix=sid)
        (team,) = start(client, sid)["teams"]
        for week in range(1, 11):
            for role in ROLES:
                open_form(client, sid, team, role, week)
                player_post(client, sid, team["role_map"][role], "/api/submit-order",
                            {"role": role, "round": week, "order": 8})
        final = wait_for_state(client, sid, lambda s: s["phase"] == "finished")
        demand.append([w["demand"] for w in team_records(final)["Retailer"]])

    assert demand[0] == demand[1] and len(set(demand[0])) > 1
