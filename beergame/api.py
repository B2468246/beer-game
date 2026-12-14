"""FastAPI app: HTTP routes for the instructor and students, static files, WebSocket."""

import os
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import agents, game, ws
from .config import STATIC_DIR, default_settings
from .engine import generate_demand_sequence
from .export import results_csv
from .results import (archive_current_game, compute_prizes, get_cumulative_teams_summary,
                      get_teams_summary, teams_overview)
from .store import (bound_session, current_session_id, delete_session_file, load_all_sessions,
                    make_empty_session, new_session_id, save_state, sessions, state)
from .teams import assign_teams
from .ws import broadcast


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_all_sessions()
    ai = agents.start_runtime()
    for sid, snap in sessions.items():
        ai.meter.restore_session(sid, snap.get("ai_usage"))
    yield
    await agents.stop_runtime()


app = FastAPI(lifespan=lifespan)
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


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


# ── Instructor: API key and sessions ─────────────────────────────────────────

@app.post("/api/api-key")
async def post_api_key(body: dict):
    """The instructor sets the shared Anthropic API key (in memory only)."""
    key = (body.get("api_key") or "").strip()
    if not key:
        return JSONResponse({"error": "API key required"}, status_code=400)
    agents.runtime().set_api_key(key)
    return {"ok": True}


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
async def list_sessions():
    """Every session the instructor can resume or inspect, newest first."""
    items = [_session_summary(s) for s in sessions.values()]
    items.sort(key=lambda s: s.get("updated_at") or 0, reverse=True)
    return {"sessions": items, "api_key_set": agents.runtime().available}


@app.post("/api/sessions")
async def create_session(body: dict):
    """Create a session. The API key may be set here or earlier via /api/api-key."""
    api_key = (body.get("api_key") or "").strip()
    if api_key:
        agents.runtime().set_api_key(api_key)
    if not agents.runtime().available:
        return JSONResponse({"error": "API key required"}, status_code=400)

    name = (body.get("name") or "").strip()
    sid = new_session_id()
    snap = make_empty_session(sid, name=name)

    for k, v in (body.get("settings") or {}).items():
        if k in snap["settings"]:
            snap["settings"][k] = v
    snap["demand_sequence"] = generate_demand_sequence(snap["settings"])

    sessions[sid] = snap
    ws.session_ws_clients.setdefault(sid, [])
    with bound_session(sid):
        save_state()

    return {"session_id": sid, "name": snap["name"], "settings": snap["settings"]}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    if session_id not in sessions:
        return JSONResponse({"error": "session not found"}, status_code=404)
    await ws.close_session_clients(session_id)
    sessions.pop(session_id, None)
    delete_session_file(session_id)
    return {"ok": True}


@app.post("/api/settings")
async def update_settings(body: dict):
    """The instructor changes game settings (lobby only)."""
    if state["phase"] not in ("lobby", "setup"):
        return JSONResponse({"error": "Can only change settings before starting"}, status_code=400)
    valid_keys = set(default_settings().keys())
    for k, v in body.items():
        if k in state["settings"] or k in valid_keys:
            state["settings"][k] = v
    state["demand_sequence"] = generate_demand_sequence(state["settings"])
    save_state()
    await broadcast({"type": "settings_updated", "settings": state["settings"]})
    return {"settings": state["settings"]}


# ── Lobby and design phase ───────────────────────────────────────────────────

@app.post("/api/join")
async def join_game(body: dict):
    name = body.get("name", "").strip()
    if not name:
        return JSONResponse({"error": "Name required"}, status_code=400)
    if state["phase"] != "lobby":
        return JSONResponse({"error": "Game not in lobby phase"}, status_code=400)

    # Joining again with the same name returns the existing player.
    for pid, p in state["players"].items():
        if p["name"].lower() == name.lower():
            return {"player_id": pid, "name": p["name"], "rejoined": True}

    player_id = str(uuid.uuid4())[:8]
    state["players"][player_id] = {
        "name": name,
        "roles": [],
        "strategies": {},
        "custom_prompts": {},
        "locked_in": False,
        "ready_to_start": False,
        "games_played": 0,
    }
    save_state()
    await broadcast({
        "type": "player_joined",
        "player_id": player_id,
        "name": name,
        "player_count": len(state["players"]),
        "players": {pid: {"name": p["name"]} for pid, p in state["players"].items()},
    })
    return {"player_id": player_id, "name": name}


@app.post("/api/start")
async def start_game():
    """Assign teams and roles. Human mode starts playing; AI mode opens the design phase."""
    if state["phase"] != "lobby":
        return JSONResponse({"error": "Not in lobby"}, status_code=400)
    if not state["players"]:
        return JSONResponse({"error": "No players"}, status_code=400)

    state["teams"] = assign_teams(state["players"])
    teams_info = teams_overview()

    play_mode = "human" if state["settings"].get("play_mode") == "human" else "ai"
    state["phase"] = "designing"
    save_state()
    await broadcast({"type": "game_started", "teams": teams_info, "play_mode": play_mode})
    if play_mode == "human":
        await game.begin_game()

    return {"teams": teams_info}


def _player_or_none(body: dict) -> Optional[dict]:
    player_id = body.get("player_id")
    if not player_id or player_id not in state["players"]:
        return None
    return state["players"][player_id]


def _progress_counts() -> tuple[int, int, int]:
    """(locked in, ready, total) over all players."""
    players = state["players"].values()
    locked = sum(1 for p in players if p["locked_in"])
    ready = sum(1 for p in players if p.get("ready_to_start"))
    return locked, ready, len(state["players"])


@app.post("/api/lock-in")
async def lock_in(body: dict):
    player = _player_or_none(body)
    if player is None:
        return JSONResponse({"error": "Invalid player"}, status_code=400)
    if state["phase"] != "designing":
        return JSONResponse({"error": "Not in design phase"}, status_code=400)

    custom_prompts = body.get("custom_prompts", {})
    for role in player["roles"]:
        player["strategies"][role] = "custom"
        player["custom_prompts"][role] = custom_prompts.get(role, "")
    player["locked_in"] = True
    save_state()

    locked, _, total = _progress_counts()
    await broadcast({
        "type": "player_locked_in",
        "player_id": body["player_id"],
        "locked_count": locked,
        "total_count": total,
    })
    return {"locked": locked, "total": total}


@app.post("/api/unlock")
async def unlock(body: dict):
    """A player goes back to edit their instructions before the game starts."""
    player = _player_or_none(body)
    if player is None:
        return JSONResponse({"error": "Invalid player"}, status_code=400)
    if state["phase"] != "designing":
        return JSONResponse({"error": "Game already running"}, status_code=400)
    player["locked_in"] = False
    player["ready_to_start"] = False
    save_state()

    locked, ready, total = _progress_counts()
    await broadcast({
        "type": "player_unlocked",
        "player_id": body["player_id"],
        "locked_count": locked,
        "ready_count": ready,
        "total_count": total,
    })
    return {"locked": locked, "ready": ready, "total": total}


@app.post("/api/ready")
async def player_ready(body: dict):
    """A locked-in player presses Ready. The game begins when all players are ready."""
    player = _player_or_none(body)
    if player is None:
        return JSONResponse({"error": "Invalid player"}, status_code=400)
    if state["phase"] != "designing":
        return JSONResponse({"error": "Not in design phase"}, status_code=400)
    if not player.get("locked_in"):
        return JSONResponse({"error": "Must lock in strategies first"}, status_code=400)

    player["ready_to_start"] = True
    save_state()

    _, ready, total = _progress_counts()
    await broadcast({
        "type": "player_ready",
        "player_id": body["player_id"],
        "ready_count": ready,
        "total_count": total,
    })
    if ready >= total and total > 0:
        await game.begin_game()

    return {"ready": ready, "total": total}


@app.post("/api/begin")
async def begin_game():
    """The instructor begins the game after the design phase."""
    if state["phase"] != "designing":
        return JSONResponse({"error": "Not in design phase"}, status_code=400)
    await game.begin_game()
    return {"status": "running"}


@app.post("/api/resume")
async def resume_game():
    """The instructor resumes a game paused by an AI error."""
    if not await game.resume_game():
        return JSONResponse({"error": "The game is not paused"}, status_code=400)
    return {"status": "running"}


# ── Playing ──────────────────────────────────────────────────────────────────

@app.post("/api/submit-order")
async def submit_order(body: dict):
    """A human player submits their order for the open week."""
    player_id = body.get("player_id")
    team_id = body.get("team_id")
    role = body.get("role")
    order = body.get("order")
    if not all([player_id, team_id, role]) or order is None:
        return JSONResponse({"error": "Missing fields"}, status_code=400)

    counts = await game.submit_human_order(player_id, team_id, role, max(0, int(order)))
    if counts is None:
        return JSONResponse({"error": "No round in progress"}, status_code=400)
    return {"status": "ok", **counts}


# ── After a game ─────────────────────────────────────────────────────────────

def _reset_player_strategies(player: dict) -> None:
    player["strategies"] = {}
    player["custom_prompts"] = {}
    player["locked_in"] = False
    player["ready_to_start"] = False


@app.post("/api/restart")
async def restart_game():
    """Same teams, back to the design phase."""
    archive_current_game()
    state["phase"] = "designing"
    state["current_round"] = 0
    state["rounds_data"] = {}
    for p in state["players"].values():
        _reset_player_strategies(p)
    save_state()
    await broadcast({"type": "game_restarted", "teams": teams_overview()})
    return {"status": "designing"}


@app.post("/api/new-game")
async def new_game():
    """Back to the lobby; teams are formed again on the next start."""
    archive_current_game()
    state["phase"] = "lobby"
    state["teams"] = []
    state["rounds_data"] = {}
    state["current_round"] = 0
    for p in state["players"].values():
        p["roles"] = []
        _reset_player_strategies(p)
    save_state()
    await broadcast({"type": "new_game", "player_count": len(state["players"])})
    return {"status": "lobby"}


@app.post("/api/kick-all")
async def kick_all_players():
    """Remove all players, teams and game data; back to an empty lobby."""
    kicked_count = len(state["players"])
    state["players"] = {}
    state["teams"] = []
    state["rounds_data"] = {}
    state["game_history"] = []
    state["current_round"] = 0
    state["phase"] = "lobby"
    save_state()
    await broadcast({"type": "kicked_all"})
    return {"status": "lobby", "kicked": kicked_count}


@app.get("/api/export-csv")
async def export_csv():
    """Results of the current game as CSV."""
    return Response(
        content=results_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=beer_game_results.csv"},
    )


# ── State for (re)connecting browsers ────────────────────────────────────────

def _team_id_for_player(player_id: str) -> Optional[str]:
    if not player_id:
        return None
    for team in state.get("teams", []):
        if player_id in team.get("members", []):
            return team["id"]
    return None


def _players_info() -> dict:
    max_games = state["settings"].get("total_games", state["settings"].get("max_games_per_player", 3))
    return {pid: {
        "name": p["name"],
        "roles": p["roles"],
        "locked_in": p["locked_in"],
        "ready_to_start": p.get("ready_to_start", False),
        "strategies": p["strategies"],
        "games_played": p.get("games_played", 0),
        "games_remaining": max(0, max_games - p.get("games_played", 0)),
    } for pid, p in state["players"].items()}


def _visible_game_data(player_id: Optional[str]) -> tuple[dict, list]:
    """Students only get their own team's weekly data; the instructor gets everything.

    The game meta (agent version, every team's instructions) is for the instructor only.
    """
    if not player_id:
        return state["rounds_data"], state.get("game_history", [])
    own_team_id = _team_id_for_player(player_id)
    if not own_team_id:
        return {}, [{**entry, "meta": None, "rounds_data": {}}
                    for entry in state.get("game_history", [])]
    rounds_data = {own_team_id: state["rounds_data"].get(own_team_id, {})}
    history = [{**entry, "meta": None,
                "rounds_data": {own_team_id: entry["rounds_data"].get(own_team_id, {})}}
               for entry in state.get("game_history", [])]
    return rounds_data, history


@app.get("/api/state")
async def get_state(player_id: Optional[str] = None):
    if current_session_id.get() is None:
        return JSONResponse({"error": "unknown_session"}, status_code=404)

    summaries = get_teams_summary() if state["rounds_data"] else []
    cumulative = get_cumulative_teams_summary() if state["rounds_data"] else []
    game_num = len(state.get("game_history", [])) + (1 if state["rounds_data"] else 0)
    rounds_data_out, history_out = _visible_game_data(player_id)
    instructor_only = {} if player_id else {
        "pause": state.get("pause"),
        "game_meta": state.get("game_meta"),
        "game_error": state.get("game_error"),
        "ai_usage": {"session": agents.runtime().meter.session_report(state["session_id"]),
                     "server": agents.runtime().meter.total_report()},
    }

    return {
        "phase": state["phase"],
        "session_id": state["session_id"],
        "settings": state["settings"],
        "players": _players_info(),
        "teams": teams_overview(),
        "current_round": state["current_round"],
        "total_rounds": state["settings"]["rounds"],
        "rounds_data": rounds_data_out,
        "game_history": history_out,
        "game_num": game_num,
        "teams_summary": summaries,
        "cumulative_teams": cumulative,
        "prizes": compute_prizes(cumulative) if state["phase"] == "finished" else None,
        "paused": bool(state.get("pause")),
        **instructor_only,
    }
