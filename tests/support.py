"""Helpers that drive the app through its HTTP API, like a browser would."""

import json
import re
import time

import httpx2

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


def start_ai_game(client, sid: str, instructions: dict = None) -> dict:
    """Join four players, lock in their instructions ({role: text}), press Ready.

    Returns the one team; the game then runs in the background.
    """
    instructions = instructions or {}
    player_ids = join_players(client, sid, 4)
    team = start(client, sid)["teams"][0]
    role_of = {pid: role for role, pid in team["role_map"].items()}
    params = {"session_id": sid}
    for pid in player_ids:
        role = role_of[pid]
        body = {"player_id": pid, "custom_prompts": {role: instructions.get(role, "")}}
        assert client.post("/api/lock-in", params=params, json=body).status_code == 200
        assert client.post("/api/ready", params=params, json={"player_id": pid}).status_code == 200
    return team


def play_ai_game(client, sid: str, instructions: dict = None) -> dict:
    """Play a one-team AI game to the end and return the final state."""
    start_ai_game(client, sid, instructions)
    return wait_for_state(client, sid, lambda s: s["phase"] == "finished")


def seat_of(body: dict) -> tuple[str, int]:
    """(role, week) of an agent request, read from its weekly message."""
    message = body["messages"][0]["content"]
    week, role = re.match(r"Week (\d+)\. You are the (\w+)\.", message).groups()
    return ("Manufacturer" if role == "Factory" else role), int(week)


def answer(order, reasoning: str = "Test answer.") -> str:
    """An agent's structured answer as the API returns it in the text block."""
    return json.dumps({"reasoning": reasoning, "order": order})


def table_responder(orders: dict):
    """Fake agent reply: the order from `orders` for the week and role in the prompt."""

    def respond(body: dict) -> str:
        return answer(orders[seat_of(body)], "Fixed order from the test table.")

    return respond


def api_error(status: int, error_type: str, error_code: str = None) -> httpx2.Response:
    """An API error response. retry-after-ms keeps the SDK's retries fast."""
    error = {"type": error_type, "message": "test error"}
    if error_code:
        error["details"] = {"error_code": error_code}
    return httpx2.Response(status, json={"type": "error", "error": error},
                           headers={"retry-after-ms": "1", "request-id": "req_test"})


def team_records(state: dict) -> dict:
    """Per-role list of weekly records for the only team in the game."""
    (records,) = state["rounds_data"].values()
    return records
