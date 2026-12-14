"""Attacks from the verification of the rebuild must fail.

Findings SEC-02, SEC-03, SEC-04, SEC-09, SEC-10, SEC-11 (V3-08) and SEC-12.
"""

import json
import time

import pytest
from starlette.websockets import WebSocketDisconnect

from beergame.access import MAX_FAILED_LOGINS, LoginLimiter
from beergame.store import sessions
from support import (DUMMY_KEY, as_instructor, create_session, get_state, join_players,
                     owner_tokens, start)

CODE = "right code"


def wrong_logins(client, count=MAX_FAILED_LOGINS, **headers):
    for _ in range(count):
        response = client.post("/api/login", headers={"X-Access-Code": "guess", **headers})
        assert response.status_code in (401, 429)


def as_owner(sid, code=CODE) -> dict:
    return {**as_instructor(sid), "X-Access-Code": code}


# ── Wrong codes from a shared classroom address (SEC-02) ─────────────────────

def test_wrong_codes_from_the_classroom_do_not_lock_out_the_instructor(start_app):
    client = start_app(BEERGAME_ACCESS_CODE=CODE)
    client.headers["X-Access-Code"] = CODE
    sid = create_session(client, play_mode="human", rounds=3)
    join_players(client, sid, 4)
    start(client, sid)
    del client.headers["X-Access-Code"]

    wrong_logins(client)   # a student on the same network guesses

    assert client.post("/api/login", headers={"X-Access-Code": CODE}).status_code == 429
    params = {"session_id": sid}
    assert client.get("/api/state", params=params, headers=as_owner(sid)).status_code == 200
    for path in ["/api/pause", "/api/resume", "/api/end"]:
        assert client.post(path, params=params, json={}, headers=as_owner(sid)).status_code == 200
    with client.websocket_connect(f"/ws?session_id={sid}") as ws:
        ws.send_text(json.dumps({"owner_token": owner_tokens[sid], "access_code": CODE}))
        assert ws.receive_json() == {"type": "ready"}


def test_an_owner_who_guesses_codes_is_blocked_too(start_app):
    client = start_app(BEERGAME_ACCESS_CODE=CODE)
    client.headers["X-Access-Code"] = CODE
    sid = create_session(client, rounds=2)
    del client.headers["X-Access-Code"]
    params = {"session_id": sid}

    for _ in range(MAX_FAILED_LOGINS):
        response = client.get("/api/state", params=params, headers=as_owner(sid, "guess"))
        assert response.status_code == 401
    blocked = client.get("/api/state", params=params, headers=as_owner(sid))

    assert blocked.status_code == 429
    assert client.post("/api/login", headers={"X-Access-Code": CODE}).status_code == 200


def test_the_websocket_says_why_it_refuses_a_code(start_app):
    client = start_app(BEERGAME_ACCESS_CODE=CODE)
    client.headers["X-Access-Code"] = CODE
    sid = create_session(client, rounds=2)

    with client.websocket_connect(f"/ws?session_id={sid}") as ws:
        ws.send_text(json.dumps({"owner_token": owner_tokens[sid], "access_code": "guess"}))
        assert ws.receive_json() == {"type": "error",
                                     "message": "The instructor access code is missing or wrong."}
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 4401


# ── Forwarded addresses (SEC-03) ─────────────────────────────────────────────

def test_forwarded_addresses_are_ignored_without_a_trusted_proxy(start_app):
    client = start_app(BEERGAME_ACCESS_CODE=CODE)

    for i in range(MAX_FAILED_LOGINS):
        response = client.post("/api/login", headers={"X-Access-Code": "guess",
                                                      "X-Forwarded-For": f"1.2.3.4, 9.9.9.{i}"})
        assert response.status_code == 401
    spoofed = {"X-Access-Code": CODE, "X-Forwarded-For": "203.0.113.7"}

    assert client.post("/api/login", headers=spoofed).status_code == 429


@pytest.mark.parametrize("env", [{"BEERGAME_TRUST_PROXY": "1"}, {"RENDER": "true"}])
def test_behind_a_trusted_proxy_the_last_forwarded_hop_is_the_client(start_app, env):
    client = start_app(BEERGAME_ACCESS_CODE=CODE, **env)

    wrong_logins(client, **{"X-Forwarded-For": "198.51.100.1, 203.0.113.7"})

    assert client.post("/api/login", headers={"X-Access-Code": CODE,
                                              "X-Forwarded-For": "203.0.113.7"}).status_code == 429
    other = {"X-Access-Code": CODE, "X-Forwarded-For": "203.0.113.8"}
    assert client.post("/api/login", headers=other).status_code == 200


def test_the_wrong_code_counter_forgets_addresses_that_do_not_return():
    limiter = LoginLimiter()

    for i in range(20_000):
        limiter.failed(f"10.0.{i // 256}.{i % 256}")

    assert len(limiter._failures) <= LoginLimiter.MAX_TRACKED_CLIENTS


# ── WebSocket messages (SEC-04, SEC-10) ──────────────────────────────────────

def test_the_server_limits_websocket_messages_and_ignores_uvicorns_proxy_rule(monkeypatch):
    import server

    seen = {}
    monkeypatch.setattr(server.uvicorn, "run", lambda app, **options: seen.update(options))
    server.main()

    assert 0 < seen["ws_max_size"] <= 64 * 1024
    assert seen["proxy_headers"] is False


def test_an_oversized_or_binary_hello_is_refused(client):
    sid = create_session(client, rounds=2)
    (pid,) = join_players(client, sid, 1)

    for send in [lambda ws: ws.send_bytes(b"\x00\x01binary-hello"),
                 lambda ws: ws.send_text(json.dumps({"player_secret": "x" * 20_000}))]:
        with client.websocket_connect(f"/ws?session_id={sid}") as ws:
            send(ws)
            assert ws.receive_json() == {"type": "error", "message": "unauthorized"}
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_json()
            assert closed.value.code == 4401


def test_a_socket_that_leaves_early_or_sends_binary_frames_is_handled(client):
    from support import player_secrets

    sid = create_session(client, rounds=2)
    (pid,) = join_players(client, sid, 1)

    with client.websocket_connect(f"/ws?session_id={sid}"):
        pass   # gone before the first message
    with client.websocket_connect(f"/ws?session_id={sid}") as ws:
        ws.send_text(json.dumps({"player_secret": player_secrets[pid]}))
        assert ws.receive_json() == {"type": "ready"}
        ws.send_bytes(b"\x00")
        join_players(client, sid, 1, prefix="Second")
        assert ws.receive_json() == {"type": "player_joined", "player_count": 2}


# ── Local runs bind to this computer (SEC-09) ────────────────────────────────

@pytest.mark.parametrize("env, host", [
    ({}, "0.0.0.0"),
    ({"BEERGAME_LOCAL": "1"}, "0.0.0.0"),
    ({"BEERGAME_LOCAL": "1", "ANTHROPIC_API_KEY": DUMMY_KEY}, "127.0.0.1"),
    ({"BEERGAME_LOCAL": "1", "ANTHROPIC_API_KEY": DUMMY_KEY, "BEERGAME_ACCESS_CODE": CODE},
     "0.0.0.0"),
    ({"BEERGAME_LOCAL": "1", "ANTHROPIC_API_KEY": DUMMY_KEY, "BEERGAME_HOST": "0.0.0.0"},
     "0.0.0.0"),
    ({"BEERGAME_HOST": "127.0.0.1"}, "127.0.0.1"),
])
def test_a_local_key_without_an_access_code_is_served_to_this_computer_only(monkeypatch, env,
                                                                            host):
    import server

    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert server.bind_host() == host


# ── Old sessions (SEC-11, V3-08) ─────────────────────────────────────────────

def test_idle_sessions_expire_and_free_the_session_cap(start_app):
    client = start_app(BEERGAME_MAX_SESSIONS="2", BEERGAME_SESSION_EXPIRY_DAYS="14")
    old = create_session(client, rounds=2)
    recent = create_session(client, rounds=2)

    refused = client.post("/api/sessions", json={})
    assert refused.status_code == 409
    assert "14 days" in refused.json()["error"]

    sessions[old]["updated_at"] = time.time() - 15 * 86400
    new = create_session(client, rounds=2)

    assert old not in sessions and {recent, new} <= set(sessions)
    assert client.get("/api/state", params={"session_id": old},
                      headers=as_instructor(old)).status_code == 404


def test_a_running_game_never_expires(start_app):
    client = start_app(BEERGAME_MAX_SESSIONS="1")
    sid = create_session(client, play_mode="human", rounds=2)
    join_players(client, sid, 4)
    start(client, sid)
    sessions[sid]["updated_at"] = time.time() - 400 * 86400

    assert client.post("/api/sessions", json={}).status_code == 409
    assert get_state(client, sid)["phase"] == "playing"


# ── Security headers (SEC-12) ────────────────────────────────────────────────

@pytest.mark.parametrize("path", ["/", "/api/config", "/static/js/core.js"])
def test_pages_cannot_be_framed_or_sniffed(client, path):
    headers = client.get(path).headers

    assert headers["X-Frame-Options"] == "DENY"
    assert headers["Content-Security-Policy"] == "frame-ancestors 'none'"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Referrer-Policy"] == "same-origin"
