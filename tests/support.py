"""Helpers that drive the app through its HTTP API, like a browser would.

The helpers remember the owner token of every session they create and the secret of
every player they join, and send them like the browser does.
"""

import json
import re
import time

import httpx2

ROLES = ["Retailer", "Wholesaler", "Distributor", "Manufacturer"]
DUMMY_KEY = "sk-ant-dummy-local-test"

owner_tokens: dict[str, str] = {}    # session id -> owner token
player_secrets: dict[str, str] = {}  # player id -> player secret


def as_instructor(sid: str) -> dict:
    return {"X-Owner-Token": owner_tokens[sid]}


def as_player(player_id: str) -> dict:
    return {"X-Player-Secret": player_secrets[player_id]}


def instructor_post(client, sid: str, path: str, body: dict = None):
    return client.post(path, params={"session_id": sid}, json=body or {},
                       headers=as_instructor(sid))


def player_post(client, sid: str, player_id: str, path: str, body: dict = None):
    return client.post(path, params={"session_id": sid}, json=body or {},
                       headers=as_player(player_id))


def fixed_order_table(weeks: int) -> dict:
    """Deterministic orders per (role, week): 4 for weeks 1-4, then 0..18."""
    return {
        (role, week): 4 if week <= 4 else (week * 37 + stage * 11) % 19
        for week in range(1, weeks + 1)
        for stage, role in enumerate(ROLES)
    }


def create_session(client, **settings) -> str:
    response = client.post("/api/sessions", json={"name": "test", "settings": settings})
    assert response.status_code == 200, response.text
    sid = response.json()["session_id"]
    owner_tokens[sid] = response.json()["owner_token"]
    return sid


def join_players(client, sid: str, count: int, prefix: str = "Student") -> list[str]:
    player_ids = []
    for i in range(count):
        response = client.post(
            "/api/join", params={"session_id": sid}, json={"name": f"{prefix} {i + 1}"}
        )
        assert response.status_code == 200, response.text
        player_ids.append(response.json()["player_id"])
        player_secrets[player_ids[-1]] = response.json()["player_secret"]
    return player_ids


def get_state(client, sid: str, player_id: str = None) -> dict:
    headers = as_player(player_id) if player_id else as_instructor(sid)
    response = client.get("/api/state", params={"session_id": sid}, headers=headers)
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
    response = instructor_post(client, sid, "/api/start")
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
        response = player_post(client, sid, team["role_map"][role], "/api/submit-order",
                               {"role": role, "round": week, "order": orders[(role, week)]})
        assert response.status_code == 200, response.text


def start_ai_game(client, sid: str, instructions: dict = None) -> dict:
    """Join four players, lock in their instructions ({role: text}), press Ready, begin.

    Returns the one team; the game then runs in the background.
    """
    instructions = instructions or {}
    player_ids = join_players(client, sid, 4)
    team = start(client, sid)["teams"][0]
    role_of = {pid: role for role, pid in team["role_map"].items()}
    for pid in player_ids:
        role = role_of[pid]
        body = {"custom_prompts": {role: instructions.get(role, "")}}
        assert player_post(client, sid, pid, "/api/lock-in", body).status_code == 200
        assert player_post(client, sid, pid, "/api/ready").status_code == 200
    response = instructor_post(client, sid, "/api/begin")
    assert response.status_code == 200, response.text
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
