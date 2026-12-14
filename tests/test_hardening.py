"""Attacks from the verification of the rebuild must fail.

Findings SEC-02 (and R-SEC-02a), SEC-03, SEC-04, SEC-09, SEC-10, SEC-11 (V3-08)
and SEC-12.
"""

import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from starlette.websockets import WebSocketDisconnect

from beergame import access
from beergame.access import MAX_FAILED_LOGINS, LoginLimiter
from beergame.store import sessions
from support import (DUMMY_KEY, as_instructor, create_session, get_state, join_players,
                     owner_tokens, start)

CODE = "right code"
STATIC_JS = Path(__file__).resolve().parent.parent / "static" / "js"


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


def a_browser_that_owns_a_session(start_app) -> tuple:
    """The instructor created a session in this browser (its token is kept), then a
    classroom on the same address guessed codes. Returns (client, owner token)."""
    client = start_app(BEERGAME_ACCESS_CODE=CODE)
    client.headers["X-Access-Code"] = CODE
    sid = create_session(client, play_mode="human", rounds=3)
    del client.headers["X-Access-Code"]
    wrong_logins(client)
    return client, owner_tokens[sid]


def test_the_classroom_does_not_block_sign_in_in_a_browser_that_owns_a_session(start_app):
    """R-SEC-02a: a new tab has the owner tokens but must sign in again."""
    client, token = a_browser_that_owns_a_session(start_app)
    tokens = {"X-Owner-Tokens": f"not-a-token, {token}"}

    assert client.post("/api/login", headers={"X-Access-Code": CODE, **tokens}).status_code == 200
    created = client.post("/api/sessions", json={"name": "Next class"},
                          headers={"X-Access-Code": CODE, **tokens})
    assert created.status_code == 200
    assert client.get("/api/sessions", headers={"X-Access-Code": CODE, **tokens}).status_code == 200


def test_forged_owner_tokens_get_no_way_around_the_block(start_app):
    client, _ = a_browser_that_owns_a_session(start_app)

    for forged in ["", "forged-token", "a" * 32 + ",b"]:
        headers = {"X-Access-Code": CODE, "X-Owner-Tokens": forged}
        assert client.post("/api/login", headers=headers).status_code == 429
        assert client.post("/api/sessions", json={}, headers=headers).status_code == 429


def test_a_blocked_address_without_owner_tokens_waits_even_with_the_right_code(start_app):
    client, _ = a_browser_that_owns_a_session(start_app)

    assert client.post("/api/login", headers={"X-Access-Code": CODE}).status_code == 429
    assert client.post("/api/sessions", json={"name": "x"},
                       headers={"X-Access-Code": CODE}).status_code == 429


def test_wrong_codes_with_an_owner_token_count_for_that_owner(start_app):
    client = start_app(BEERGAME_ACCESS_CODE=CODE)
    client.headers["X-Access-Code"] = CODE
    sid = create_session(client, rounds=2)
    del client.headers["X-Access-Code"]
    tokens = {"X-Owner-Tokens": owner_tokens[sid]}

    wrong_logins(client, **tokens)

    assert client.post("/api/login", headers={"X-Access-Code": CODE, **tokens}).status_code == 429
    assert client.post("/api/sessions", json={},
                       headers={"X-Access-Code": CODE, **tokens}).status_code == 429
    # The address itself is not blocked: the guesses counted for that owner.
    assert client.post("/api/login", headers={"X-Access-Code": CODE}).status_code == 200


def test_the_page_sends_its_owner_tokens_to_sign_in_and_create_a_session():
    """Sign-in and New session send every owner token this browser keeps."""
    sent = run_instructor_js("""
        localStorage.setItem('beer_owner_tokens', JSON.stringify({s1: 'tok1', s2: 'tok2'}));
        APP.config = {access_code_required: true, ui_key_allowed: false,
                      ai: {available: true}, limits: {}};
        // The stand-in page has no screens to show afterwards: those errors do not matter.
        await submitSignIn().catch(() => {});
        await confirmCreateSession().catch(() => {});
    """)

    login = next(r for r in sent if r["url"] == "/api/login")
    create = next(r for r in sent if r["url"] == "/api/sessions" and r["method"] == "POST")
    for request in (login, create):
        assert request["headers"]["X-Owner-Tokens"] == "tok2,tok1"   # the newest first
        assert request["headers"]["X-Access-Code"] == "right code"


# ── Many owner tokens in one request (R-SEC-02a-DOS) ─────────────────────────

def test_a_flood_of_made_up_owner_tokens_costs_no_more_than_a_browsers_own(start_app,
                                                                         monkeypatch):
    client = start_app(BEERGAME_ACCESS_CODE=CODE, BEERGAME_MAX_SESSIONS="5")
    client.headers["X-Access-Code"] = CODE
    for _ in range(5):
        create_session(client, rounds=2)
    del client.headers["X-Access-Code"]
    hashed = []
    real_hash = access.secret_hash
    monkeypatch.setattr(access, "secret_hash", lambda secret: hashed.append(secret)
                        or real_hash(secret))

    for flood in [",".join(["x"] * 200_000), "y" * 1_000_000, ",".join(["z" * 65] * 50)]:
        hashed.clear()
        for method, path in [("GET", "/api/sessions"), ("POST", "/api/login"),
                             ("POST", "/api/sessions")]:
            response = client.request(method, path, headers={"X-Owner-Tokens": flood},
                                      json={} if method == "POST" else None)
            assert response.status_code == 401   # no access code: refused, and cheaply
        # Each request reads at most max_owner_tokens tokens (two per session the server
        # keeps) and hashes each once; tokens longer than any owner token are skipped.
        assert len(hashed) <= 3 * 2 * 5
        assert all(len(secret) <= access.MAX_SECRET_CHARS for secret in hashed)


def test_the_server_reads_as_many_owner_tokens_as_it_tells_the_page(start_app):
    client = start_app(BEERGAME_MAX_SESSIONS="3")
    sid = create_session(client, rounds=2)
    token = owner_tokens[sid]

    def listed(*tokens):
        response = client.get("/api/sessions", headers={"X-Owner-Tokens": ",".join(tokens)})
        return [s["session_id"] for s in response.json()["sessions"]]

    most = client.get("/api/config").json()["limits"]["max_owner_tokens"]
    assert most == 2 * 3
    assert listed(*["made-up"] * (most - 1), token) == [sid]
    assert listed(*["made-up"] * most, token) == []
    assert listed(token, token) == [sid]
    # The list says how many it read, so a page loaded under another limit forgets no
    # token the server did not see.
    response = client.get("/api/sessions", headers={"X-Owner-Tokens": token})
    assert response.json()["max_owner_tokens"] == most


def test_the_page_sends_its_newest_owner_tokens_and_forgets_only_those_it_sent():
    """The server reads max_owner_tokens tokens; the list must not forget the others."""
    sent = run_instructor_js("""
        localStorage.setItem('beer_owner_tokens',
                             JSON.stringify({s1: 'tok1', s2: 'tok2', s3: 'tok3'}));
        APP.config = {access_code_required: false, ui_key_allowed: false,
                      ai: {available: true}, limits: {max_owner_tokens: 2}};
        reply = {sessions: [], max_owner_tokens: 2};    // the server lists none of them
        await refreshSessionsList().catch(() => {});
        await fetch('kept', {method: 'GET', headers: {
            kept: localStorage.getItem('beer_owner_tokens')}});
    """)

    listing = next(r for r in sent if r["url"] == "/api/sessions")
    assert listing["headers"]["X-Owner-Tokens"] == "tok3,tok2"
    kept = next(r for r in sent if r["url"] == "kept")
    assert json.loads(kept["headers"]["kept"]) == {"s1": "tok1"}


def test_the_page_keeps_the_tokens_the_server_did_not_read():
    """The server's limit can drop while a tab is open (a restart with a lower session
    cap): the list forgets only tokens within what the server says it read."""
    sent = run_instructor_js("""
        localStorage.setItem('beer_owner_tokens', JSON.stringify(
            {s1: 'tok1', s2: 'tok2', s3: 'tok3', s4: 'tok4'}));
        APP.config = {access_code_required: false, ui_key_allowed: false,
                      ai: {available: true}, limits: {max_owner_tokens: 6}};
        // The server now reads 3 tokens: s4 and s2 exist, s3 is gone, s1 was not read.
        reply = {sessions: [{session_id: 's4'}, {session_id: 's2'}], max_owner_tokens: 3};
        await refreshSessionsList().catch(() => {});
        await fetch('kept', {method: 'GET', headers: {
            kept: localStorage.getItem('beer_owner_tokens')}});
    """)

    listing = next(r for r in sent if r["url"] == "/api/sessions")
    assert listing["headers"]["X-Owner-Tokens"] == "tok4,tok3,tok2,tok1"
    kept = next(r for r in sent if r["url"] == "kept")
    assert json.loads(kept["headers"]["kept"]) == {"s1": "tok1", "s2": "tok2", "s4": "tok4"}


def run_instructor_js(body: str) -> list[dict]:
    """Run the instructor's scripts in node with a stand-in page; returns the requests
    sent with fetch as {url, method, headers}. Every request gets the global `reply`
    as its JSON answer if the body sets one."""
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    files = [str(STATIC_JS / name) for name in ("core.js", "ws.js", "sessions.js", "main.js")]
    script = r"""
const vm = require('vm'), fs = require('fs');
const sent = [];
function storage() {
    const items = new Map();
    return { getItem: k => items.has(k) ? items.get(k) : null,
             setItem: (k, v) => items.set(k, String(v)), removeItem: k => items.delete(k) };
}
// Every element is a stand-in whose text fields read 'right code'.
function element() {
    return new Proxy(function () {}, {
        get: (target, key) => key === 'then' || typeof key === 'symbol' ? undefined
            : key === 'value' ? 'right code' : key === 'style' ? {} : element(),
        set: () => true,
        apply: () => element(),
    });
}
const ctx = {
    console, setTimeout, clearTimeout, setInterval, clearInterval, URLSearchParams,
    localStorage: storage(), sessionStorage: storage(), document: element(),
    location: { search: '', origin: 'http://localhost' }, alert: () => {}, prompt: () => null,
    fetch: async (url, opts) => {
        sent.push({ url, method: opts.method, headers: opts.headers });
        // A body can set the global `reply` to answer with something else.
        const body = ctx.reply || { session_id: 'new', owner_token: 'tok3', sessions: [] };
        return { ok: true, status: 200, json: async () => body };
    },
};
ctx.window = ctx;
vm.createContext(ctx);
for (const file of process.argv.slice(1)) vm.runInContext(fs.readFileSync(file, 'utf8'), ctx);
vm.runInContext('(async () => {' + BODY + '})()', ctx)
    .catch(() => {})
    .then(() => console.log(JSON.stringify(sent)));
""".replace("BODY", json.dumps(body))
    out = subprocess.run(["node", "-e", script, *files], capture_output=True, text=True,
                         check=True, timeout=30)
    return json.loads(out.stdout)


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
