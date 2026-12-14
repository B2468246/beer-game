"""FastAPI app: HTTP routes for the instructor and students, static files, WebSocket.

Access (see access.py): instructor routes need the access code when one is set, and
session routes need the session's owner token. Student routes need the player secret.
Every value a browser sends is validated (limits.py) before anything changes.
"""

import os
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from . import access, agents, game, limits, views, ws
from .access import (ACCESS_CODE_HEADER, OWNER_TOKEN_HEADER, OWNER_TOKENS_HEADER,
                     PLAYER_SECRET_HEADER, AccessDenied, Viewer)
from .config import STATIC_DIR
from .engine import generate_demand_sequence
from .export import results_csv
from .limits import MAX_BODY_BYTES, MAX_SESSION_NAME_CHARS, InvalidInput
from .results import archive_current_game, teams_overview
from .store import (bound_session, current_session_id, delete_session_file, idle_sessions,
                    load_all_sessions, make_empty_session, new_session_id, save_state, sessions,
                    state)
from .teams import assign_teams, mixed_human_roles
from .ws import broadcast


@asynccontextmanager
async def lifespan(app: FastAPI):
    policy = access.AccessPolicy.from_env()
    access.configure(policy)
    limits.configure(limits.AppLimits.from_env())
    load_all_sessions()
    server_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    ai = agents.start_runtime(server_key if policy.server_key_usable else None)
    for sid, snap in sessions.items():
        ai.meter.restore_session(sid, snap.get("ai_usage"))
    await _expire_idle_sessions()
    yield
    await game.stop_all_loops()
    await agents.stop_runtime()


# No /docs, /redoc or /openapi.json: the API is not public.
app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(ws.router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def bind_session_middleware(request: Request, call_next):
    """Bind the session named by ?session_id= so `state[...]` targets it."""
    sid = request.query_params.get("session_id")
    if sid and sid in sessions:
        with bound_session(sid):
            return await call_next(request)
    return await call_next(request)


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    """Refuse large bodies before they are read (the free server has little memory)."""
    if "chunked" in request.headers.get("transfer-encoding", "").lower():
        return JSONResponse({"error": "Send the request with a Content-Length."}, status_code=411)
    length = request.headers.get("content-length", "0")
    if not length.isdigit() or int(length) > MAX_BODY_BYTES:
        return JSONResponse({"error": "The request is too large."}, status_code=413)
    return await call_next(request)


# No other site may show the page in a frame, and browsers must not guess content types.
SECURITY_HEADERS = {
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
}


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Added last, so it wraps every response, the refusals of the other middleware too."""
    response = await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    return response


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def malformed_request(request: Request, exc: RequestValidationError):
    return JSONResponse({"error": "The request body must be a JSON object."}, status_code=422)


@app.exception_handler(InvalidInput)
async def invalid_input(request: Request, exc: InvalidInput):
    return JSONResponse({"error": str(exc)}, status_code=422)


@app.exception_handler(AccessDenied)
async def access_denied(request: Request, exc: AccessDenied):
    return JSONResponse({"error": exc.message}, status_code=exc.status)


def conflict(message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=409)


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/healthz")
async def healthz():
    """For the hosting platform's health check (render.yaml). Public, reveals nothing."""
    return {"ok": True}


# ── Who is asking ────────────────────────────────────────────────────────────

def _client(request: Request) -> str:
    return access.client_address(request.headers, request.client.host if request.client else None)


def bound_session_id() -> str:
    sid = current_session_id.get()
    if sid is None:
        raise HTTPException(404, "This session no longer exists. Ask your instructor for a new link.")
    return sid


def owned_sessions(request: Request) -> list[tuple[dict, str]]:
    """(session, owner token) for the tokens in X-Owner-Tokens (comma-separated, the
    browser's newest first) that own a session, in the order sent.

    This runs before the access code is checked, so it reads at most max_owner_tokens
    tokens, skips longer ones than any owner token and hashes each once: a header full
    of made-up tokens costs no more than a browser's own."""
    most = limits.limits().max_owner_tokens
    header = request.headers.get(OWNER_TOKENS_HEADER, "")[:most * (access.MAX_SECRET_CHARS + 1)]
    by_hash = {s["owner_token_hash"]: s for s in sessions.values() if s.get("owner_token_hash")}
    owned: dict[str, tuple[dict, str]] = {}
    for token in header.split(",", most)[:most]:
        token = token.strip()
        if not token or len(token) > access.MAX_SECRET_CHARS:
            continue
        session = by_hash.get(access.secret_hash(token))
        if session is not None:
            owned.setdefault(session["session_id"], (session, token))
    return list(owned.values())


def instructor_access(request: Request) -> list[tuple[dict, str]]:
    """The access code, when one is set, for the routes without a session (sign-in, the
    sessions list, a new session). Wrong codes count per address, or per owner if the
    browser sends a valid owner token, so a classroom guessing codes on the same address
    cannot block an instructor whose browser already has a session. Returns the sessions
    the browser owns."""
    owned = owned_sessions(request)
    check_access_code(request, owned[0][1] if owned else None)
    return owned


def check_access_code(request: Request, valid_owner_token: Optional[str]) -> None:
    """The access code, when one is set. Wrong codes count per address, or per owner
    token if the request carries a valid one (see access.py)."""
    client = (access.owner_client(valid_owner_token) if valid_owner_token
              else _client(request))
    access.verify_access_code(request.headers.get(ACCESS_CODE_HEADER), client)


def require_owner(request: Request, sid: str) -> None:
    token = request.headers.get(OWNER_TOKEN_HEADER)
    owner = access.owns(sessions[sid], token)
    check_access_code(request, token if owner else None)
    if not owner:
        raise HTTPException(403, "Only the instructor who created this session can do this.")


def instructor(request: Request, sid: str = Depends(bound_session_id)) -> str:
    """The bound session, if the caller is its instructor."""
    require_owner(request, sid)
    return sid


def player(request: Request, sid: str = Depends(bound_session_id)) -> str:
    """The id of the bound session's player holding the player secret."""
    player_id = access.player_for_secret(sessions[sid], request.headers.get(PLAYER_SECRET_HEADER))
    if player_id is None:
        raise HTTPException(401, "You are not a player in this session. Please join again.")
    return player_id


def viewer(request: Request, sid: str = Depends(bound_session_id)) -> Viewer:
    if request.headers.get(OWNER_TOKEN_HEADER):
        require_owner(request, sid)
        return access.INSTRUCTOR
    return Viewer(player(request, sid))


# ── Server configuration and instructor sign-in ──────────────────────────────

@app.get("/api/config")
async def get_config():
    """What the sign-in screen and the forms need to know. Public."""
    policy = access.policy()
    available = agents.runtime().available
    return {"access_code_required": policy.code_required,
            "ui_key_allowed": policy.allow_ui_key,
            "ai": {"available": available,
                   "reason": None if available else policy.ai_unavailable_reason()},
            "limits": limits.limits().public()}


@app.post("/api/login", dependencies=[Depends(instructor_access)])
async def login():
    """Check the instructor access code."""
    return {"ok": True}


# ── Instructor: sessions ─────────────────────────────────────────────────────

def _session_summary(snap: dict) -> dict:
    return {
        "session_id": snap.get("session_id"),
        "name": snap.get("name") or f"Session {snap.get('session_id')}",
        "phase": snap.get("phase"),
        "player_count": len(snap.get("players") or {}),
        "team_count": len(snap.get("teams") or []),
        "current_round": snap.get("current_round", 0),
        "total_rounds": (snap.get("settings") or {}).get("rounds", 0),
        "created_at": snap.get("created_at"),
        "updated_at": snap.get("updated_at"),
    }


@app.get("/api/sessions")
async def list_sessions(request: Request):
    """The sessions whose owner tokens this browser holds (X-Owner-Tokens, comma-separated),
    and how many of the tokens sent were read (max_owner_tokens): the browser may forget
    only tokens among those whose sessions are not listed."""
    owned = instructor_access(request)
    items = [_session_summary(s) for s, _ in owned]
    items.sort(key=lambda s: s.get("updated_at") or 0, reverse=True)
    return {"sessions": items, "max_owner_tokens": limits.limits().max_owner_tokens}


def _check_ui_key(key: object) -> str:
    if not access.policy().allow_ui_key:
        raise HTTPException(403, "This server does not accept API keys from the browser.")
    if not isinstance(key, str) or not key.startswith("sk-ant-") or len(key) > 300 \
            or any(c.isspace() for c in key):
        raise InvalidInput("That does not look like an Anthropic API key (sk-ant-...).")
    return key


def _session_cap_message() -> str:
    cap = limits.limits()
    text = (f"This server already has {cap.max_sessions} sessions, the most it keeps. "
            "Delete one of your sessions from the list")
    if cap.session_expiry_days:
        return (text + f", or try again later: sessions without changes for "
                f"{cap.session_expiry_days} days are deleted automatically.")
    return text + ", or ask whoever runs the server to delete old sessions."


@app.post("/api/sessions", dependencies=[Depends(instructor_access)])
async def create_session(body: dict):
    """Create a session; the response carries its owner token (shown only once)."""
    await _expire_idle_sessions()
    if len(sessions) >= limits.limits().max_sessions:
        return conflict(_session_cap_message())
    name = limits.clean_name(body.get("name"), "Session name", MAX_SESSION_NAME_CHARS,
                             required=False)
    settings = limits.validate_settings(body.get("settings") or {})
    api_key = _check_ui_key(body["api_key"]) if body.get("api_key") else None

    sid = new_session_id()
    owner_token = access.new_secret()
    snap = make_empty_session(sid, name=name, owner_token_hash=access.secret_hash(owner_token))
    limits.fit_defaults(snap["settings"])
    snap["settings"].update(settings)
    limits.check_settings_together(snap["settings"])
    if not (agents.runtime().available or api_key):
        # Without AI the session starts in human mode; asking for AI is an error.
        if settings.get("play_mode", "human") != "human":
            raise InvalidInput(access.policy().ai_unavailable_reason())
        snap["settings"]["play_mode"] = "human"
    snap["demand_sequence"] = generate_demand_sequence(snap["settings"])

    sessions[sid] = snap
    if api_key:
        await agents.runtime().set_session_key(sid, api_key)
    with bound_session(sid):
        save_state()
    return {"session_id": sid, "owner_token": owner_token, "name": snap["name"],
            "settings": snap["settings"]}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, request: Request):
    if session_id not in sessions:
        return JSONResponse({"error": "This session no longer exists."}, status_code=404)
    require_owner(request, session_id)
    if sessions[session_id]["phase"] == "playing":
        return conflict("You cannot delete a session while a game is running.")
    await _remove_session(session_id)
    return {"ok": True}


async def _remove_session(sid: str) -> None:
    await game.stop_loop(sid)
    game.forget_session(sid)
    await ws.close_session_clients(sid)
    await agents.runtime().forget_session(sid)
    sessions.pop(sid, None)
    delete_session_file(sid)


async def _expire_idle_sessions() -> None:
    """Delete sessions without changes for BEERGAME_SESSION_EXPIRY_DAYS (not while a game
    runs), so sessions nobody can open any more do not fill the server's session cap."""
    days = limits.limits().session_expiry_days
    if days:
        for sid in idle_sessions(days * 86400):
            await _remove_session(sid)


@app.post("/api/api-key")
async def set_session_api_key(body: dict, sid: str = Depends(instructor)):
    """Self-hosting only (BEERGAME_ALLOW_UI_KEY=1): this session's own key, in memory."""
    await agents.runtime().set_session_key(sid, _check_ui_key(body.get("api_key")))
    return {"ok": True, "ai": views.ai_status()}


@app.post("/api/settings", dependencies=[Depends(instructor)])
async def update_settings(body: dict):
    """The instructor changes game settings (lobby only)."""
    if state["phase"] != "lobby":
        return conflict("Settings can only be changed in the lobby.")
    update = limits.validate_settings(body)
    limits.check_settings_together({**state["settings"], **update})
    if update.get("play_mode", "human") != "human" and not views.ai_status()["available"]:
        raise InvalidInput(access.policy().ai_unavailable_reason())
    state["settings"].update(update)
    state["demand_sequence"] = generate_demand_sequence(state["settings"])
    save_state()
    changed = {"settings": state["settings"], "team_plan": views.team_plan()}
    await broadcast({"type": "settings_updated", **changed})
    return changed


# ── Lobby and design phase ───────────────────────────────────────────────────

@app.get("/api/join-info", dependencies=[Depends(bound_session_id)])
async def join_info():
    """Public: whether the join link works and the lobby is open."""
    return {"name": state["name"], "phase": state["phase"],
            "player_count": len(state["players"]),
            "joinable": state["phase"] == "lobby"
            and len(state["players"]) < limits.limits().max_players}


def _player_with_name(name: str) -> Optional[str]:
    return next((pid for pid, p in state["players"].items()
                 if p["name"].lower() == name.lower()), None)


@app.post("/api/join")
async def join_game(body: dict, sid: str = Depends(bound_session_id)):
    """A student joins. The response carries the player secret (shown only once).

    The same name joins again only with that player's secret (after a reload the
    browser sends it), so nobody can take over another student's seat.
    """
    name = limits.clean_name(body.get("name"))
    existing = _player_with_name(name)
    if existing:
        secret = body.get("player_secret")
        if access.player_for_secret(sessions[sid], secret) == existing:
            return {"player_id": existing, "name": state["players"][existing]["name"],
                    "player_secret": secret, "rejoined": True}
        return conflict("This name is already taken in this session. Please use another name.")
    if state["phase"] != "lobby":
        return conflict("The game has already started. Ask your instructor.")
    if len(state["players"]) >= limits.limits().max_players:
        return conflict("This session is full.")

    player_id = str(uuid.uuid4())[:8]
    secret = access.new_secret()
    state["players"][player_id] = {
        "name": name,
        "secret_hash": access.secret_hash(secret),
        "roles": [],
        "custom_prompts": {},
        "locked_in": False,
        "ready_to_start": False,
    }
    save_state()
    await broadcast({
        "type": "player_joined",
        "name": name,
        "player_count": len(state["players"]),
        "players": {pid: {"name": p["name"]} for pid, p in state["players"].items()},
        "team_plan": views.team_plan(),
    })
    return {"player_id": player_id, "name": name, "player_secret": secret}


@app.post("/api/start", dependencies=[Depends(instructor)])
async def start_game():
    """Form the teams. The AI agents mode opens the design phase; otherwise play begins."""
    if state["phase"] != "lobby":
        return conflict("The game can only be started from the lobby.")
    if not state["players"]:
        return conflict("No players have joined yet.")
    refusal = game.cannot_start(game.planned_team_sizes())
    if refusal:
        return conflict(refusal)

    state["teams"] = assign_teams(state["players"], mixed_human_roles(state["settings"]))
    teams_info = teams_overview()
    play_mode = state["settings"]["play_mode"]
    state["phase"] = "designing"
    save_state()
    await broadcast({"type": "game_started", "teams": teams_info, "play_mode": play_mode})
    if not game.needs_design_phase():
        refusal = await game.begin_game()
        if refusal:
            await _back_to_lobby()
            return conflict(refusal)
    return {"teams": teams_info}


async def _broadcast_progress(msg_type: str) -> dict:
    progress = views.progress_counts()
    counts = {"locked": progress["locked_in"], "ready": progress["ready"],
              "total": progress["players"]}
    await broadcast({"type": msg_type, "locked_count": counts["locked"],
                     "ready_count": counts["ready"], "total_count": counts["total"]})
    return counts


@app.post("/api/lock-in")
async def lock_in(body: dict, player_id: str = Depends(player)):
    """A player locks in the instructions for their agents."""
    if state["phase"] != "designing":
        return conflict("Instructions can only be locked in during the design phase.")
    player_state = state["players"][player_id]
    instructions = limits.clean_instructions(body.get("custom_prompts"), player_state["roles"])
    player_state["custom_prompts"].update(instructions)
    player_state["locked_in"] = True
    save_state()
    return await _broadcast_progress("player_locked_in")


@app.post("/api/unlock")
async def unlock(player_id: str = Depends(player)):
    """A player goes back to edit their instructions before the game starts."""
    if state["phase"] != "designing":
        return conflict("The game is already running.")
    state["players"][player_id]["locked_in"] = False
    state["players"][player_id]["ready_to_start"] = False
    save_state()
    return await _broadcast_progress("player_unlocked")


@app.post("/api/ready")
async def player_ready(player_id: str = Depends(player)):
    """A locked-in player is ready. The instructor sees the count and begins the game."""
    if state["phase"] != "designing":
        return conflict("Not in the design phase.")
    if not state["players"][player_id].get("locked_in"):
        return conflict("Lock in your instructions first.")
    state["players"][player_id]["ready_to_start"] = True
    save_state()
    return await _broadcast_progress("player_ready")


@app.post("/api/begin", dependencies=[Depends(instructor)])
async def begin_game():
    """The instructor begins the game after the design phase, whenever they choose.

    A player who has not locked in plays with the instructions they locked in last time
    (or the default objective).
    """
    refusal = await game.begin_game()
    if refusal:
        return conflict(refusal)
    return {"status": "running"}


# ── The instructor's controls while a game runs ──────────────────────────────

def _require_playing() -> Optional[JSONResponse]:
    return None if state["phase"] == "playing" else conflict("No game is running.")


@app.post("/api/pause", dependencies=[Depends(instructor)])
async def pause_game():
    """Pause the game: no week closes until the instructor resumes."""
    refusal = _require_playing()
    if refusal:
        return refusal
    if not await game.pause_game(game.INSTRUCTOR_PAUSE):
        return conflict("The game is already paused.")
    return {"status": "paused"}


@app.post("/api/resume", dependencies=[Depends(instructor)])
async def resume_game():
    """Resume a game paused by the instructor or by an AI error."""
    if not await game.resume_game():
        return conflict("The game is not paused.")
    return {"status": "running"}


@app.post("/api/advance", dependencies=[Depends(instructor)])
async def advance_week():
    """Close the open week now. Missing orders repeat each player's last order (auto)."""
    refusal = _require_playing()
    if refusal:
        return refusal
    if not await game.advance_week():
        return conflict("No week is waiting for orders right now.")
    return {"status": "advancing"}


@app.post("/api/end", dependencies=[Depends(instructor)])
async def end_game():
    """End the running game now; the weeks played so far are the result."""
    refusal = await game.end_game()
    if refusal:
        return conflict(refusal)
    return {"status": "finished"}


# ── Playing ──────────────────────────────────────────────────────────────────

def _team_for_seat(player_id: str, role: object) -> dict:
    """The team in which the player plays `role`; 403 if they do not."""
    if isinstance(role, str):
        for team in state["teams"]:
            if team["role_map"].get(role) == player_id:
                return team
    raise HTTPException(403, "You do not play this role.")


@app.post("/api/submit-order")
async def submit_order(body: dict, player_id: str = Depends(player)):
    """A human player submits their order for the open week: {role, round, order}."""
    week = game.open_week()
    if week is None:
        return conflict("No week is open for orders right now.")
    team = _team_for_seat(player_id, body.get("role"))
    if not game.awaits_order(team["id"], body["role"]):
        return conflict("This seat does not take an order this week.")
    order = limits.parse_order(body.get("order"))
    submitted_week = body.get("round")
    if isinstance(submitted_week, bool) or submitted_week != week:
        return conflict(f"This order is for another week; the open week is week {week}.")
    counts = await game.submit_human_order(team["id"], body["role"], order)
    return {"status": "ok", **views.order_counts(counts)}


# ── After a game ─────────────────────────────────────────────────────────────

async def _clear_for_next_game() -> None:
    """Archive the finished game and make sure its week loop has ended."""
    await game.stop_loop(current_session_id.get())
    archive_current_game()
    state["current_round"] = 0
    state["rounds_data"] = {}
    state["game_error"] = None
    for p in state["players"].values():
        p["locked_in"] = False
        p["ready_to_start"] = False


@app.post("/api/restart", dependencies=[Depends(instructor)])
async def restart_game():
    """Same teams again: back to the design phase (AI mode) or straight into play.

    Players keep the instructions they locked in last time, to edit them.
    """
    if state["phase"] != "finished":
        return conflict("You can play again once the game has finished.")
    # Check the same limits as a start now, before the finished game is archived, so a
    # refusal leaves the results on screen; in the AI agents mode it comes before the
    # students rewrite their instructions. Begin checks again: other games may have used
    # up the AI calls in the meantime.
    refusal = game.cannot_start(game.formed_team_sizes())
    if refusal:
        return conflict(refusal)
    await _clear_for_next_game()
    state["phase"] = "designing"
    save_state()
    await broadcast({"type": "game_restarted", "teams": teams_overview()})
    if not game.needs_design_phase():
        refusal = await game.begin_game()
        if refusal:
            await _back_to_lobby()
            return conflict(refusal)
        return {"status": "running"}
    return {"status": "designing"}


@app.post("/api/new-game", dependencies=[Depends(instructor)])
async def new_game():
    """Back to the lobby; teams are formed again on the next start."""
    if state["phase"] not in ("designing", "finished"):
        return conflict("You can go back to the lobby before a game begins or after it has finished.")
    no_more = game.no_more_games()
    if no_more:
        return conflict(no_more)
    await _clear_for_next_game()
    await _back_to_lobby()
    return {"status": "lobby"}


async def _back_to_lobby() -> None:
    """The lobby with every player and no teams; the next start forms new teams."""
    state["phase"] = "lobby"
    state["teams"] = []
    for p in state["players"].values():
        p["roles"] = []
        p["custom_prompts"] = {}
    save_state()
    await broadcast({"type": "new_game", "player_count": len(state["players"])})


@app.post("/api/kick-all")
async def kick_all_players(sid: str = Depends(instructor)):
    """Remove all players, teams and game data; back to an empty lobby."""
    if state["phase"] == "playing":
        return conflict("You cannot remove the players while a game is running.")
    await game.stop_loop(sid)
    kicked_count = len(state["players"])
    await broadcast({"type": "kicked_all"})
    await ws.close_session_clients(sid, students_only=True)
    # The removed games still count against the session's number of games.
    state["games_cleared"] = views.games_played()
    state["players"] = {}
    state["teams"] = []
    state["rounds_data"] = {}
    state["game_history"] = []
    state["game_meta"] = None
    state["game_error"] = None
    state["current_round"] = 0
    state["phase"] = "lobby"
    save_state()
    return {"status": "lobby", "kicked": kicked_count}


@app.get("/api/export-csv", dependencies=[Depends(instructor)])
async def export_csv():
    """Every game of the session as CSV, one row per team, role and week."""
    return Response(
        content=results_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=beer_game_results.csv"},
    )


# ── State for (re)connecting browsers ────────────────────────────────────────

@app.get("/api/state")
async def get_state(who: Viewer = Depends(viewer)):
    """The instructor gets the whole session, a student only what views.state_for allows."""
    return views.state_for(who)
