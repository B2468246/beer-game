"""Helpers that drive the app through its HTTP API, like a browser would."""

import re
import time

ROLES = ["Retailer", "Wholesaler", "Distributor", "Manufacturer"]
DUMMY_KEY = "sk-ant-dummy-local-test"


def fixed_order_table(weeks: int) -> dict:
    """Deterministic orders per (role, week): 4 for weeks 1-4, then 0..18."""
    return {
        (role, week): 4 if week <= 4 else (week * 37 + stage * 11) % 19
        for week in range(1, weeks + 1)
        for stage, role in enumerate(ROLES)
    }


def create_session(client, **settings) -> str:
    response = client.post(
        "/api/sessions",
        json={"api_key": DUMMY_KEY, "name": "test", "settings": settings},
    )
    assert response.status_code == 200, response.text
    return response.json()["session_id"]


def join_players(client, sid: str, count: int) -> list[str]:
    player_ids = []
    for i in range(count):
        response = client.post(
            "/api/join", params={"session_id": sid}, json={"name": f"Student {i + 1}"}
        )
        assert response.status_code == 200, response.text
        player_ids.append(response.json()["player_id"])
    return player_ids


def get_state(client, sid: str) -> dict:
    response = client.get("/api/state", params={"session_id": sid})
    assert response.status_code == 200, response.text
    return response.json()


def wait_for_state(client, sid: str, predicate, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        state = get_state(client, sid)
        if predicate(state):
            return state
        if time.monotonic() > deadline:
            raise AssertionError(
                f"timed out: phase={state['phase']} week={state['current_round']}"
            )
        time.sleep(0.005)


def start(client, sid: str) -> dict:
    response = client.post("/api/start", params={"session_id": sid}, json={})
    assert response.status_code == 200, response.text
    return response.json()


def play_human_game(client, sid: str, orders: dict) -> dict:
    """Start a one-team human game and submit `orders[(role, week)]` every week."""
    join_players(client, sid, 4)
    team = start(client, sid)["teams"][0]
    weeks = get_state(client, sid)["total_rounds"]
    for week in range(1, weeks + 1):
        submit_week(client, sid, team, week, orders)
    return wait_for_state(client, sid, lambda s: s["phase"] == "finished")


def submit_week(client, sid: str, team: dict, week: int, orders: dict) -> None:
    """Wait until `week` is open for orders, then submit every role's order."""
    wait_for_state(client, sid, lambda s: s["phase"] == "playing" and s["current_round"] == week)
    for role in ROLES:
        response = client.post(
            "/api/submit-order",
            params={"session_id": sid},
            json={
                "player_id": team["role_map"][role],
                "team_id": team["id"],
                "role": role,
                "order": orders[(role, week)],
            },
        )
        assert response.status_code == 200, response.text


def play_ai_game(client, sid: str) -> dict:
    """Join four players, lock in empty prompts, press Ready and wait for the end."""
    player_ids = join_players(client, sid, 4)
    start(client, sid)
    for pid in player_ids:
        params = {"session_id": sid}
        assert client.post("/api/lock-in", params=params, json={"player_id": pid}).status_code == 200
        assert client.post("/api/ready", params=params, json={"player_id": pid}).status_code == 200
    return wait_for_state(client, sid, lambda s: s["phase"] == "finished")


def table_responder(orders: dict):
    """Fake agent reply: the order from `orders` for the week and role in the prompt."""

    def respond(body: dict) -> str:
        user_message = body["messages"][0]["content"]
        week, role = re.match(r"Round (\d+) \| Role: (\w+)", user_message).groups()
        return f"ORDER: {orders[(role, int(week))]}\nFixed order from the test table."

    return respond


def team_records(state: dict) -> dict:
    """Per-role list of weekly records for the only team in the game."""
    (records,) = state["rounds_data"].values()
    return records
