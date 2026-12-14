"""In-memory sessions, the per-request session binding, and JSON persistence.

One state dict per session lives in `sessions`. A ContextVar binds the session
of the current request or game task, and `state` routes `state["x"]` access to
that bound session, so game and API code can read and write it directly.
"""

import json
import os
import re
import secrets
import string
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional

from .config import SESSIONS_DIR, default_settings

sessions: dict[str, dict] = {}

# Raised when the saved session layout changes (format 2: the role "Factory", weekly
# records with the decision view). Files of another format are not loaded.
SESSION_FORMAT = 2

current_session_id: ContextVar[Optional[str]] = ContextVar("current_session_id", default=None)


class StateProxy:
    """Dict-like view onto sessions[current_session_id]."""

    def _bound(self) -> dict:
        sid = current_session_id.get()
        if sid is None or sid not in sessions:
            raise KeyError("No session bound to this request/task")
        return sessions[sid]

    def __getitem__(self, key):
        return self._bound()[key]

    def __setitem__(self, key, value):
        d = self._bound()
        d[key] = value
        d["updated_at"] = time.time()

    def __contains__(self, key):
        try:
            return key in self._bound()
        except KeyError:
            return False

    def get(self, key, default=None):
        try:
            return self._bound().get(key, default)
        except KeyError:
            return default

    def setdefault(self, key, default):
        return self._bound().setdefault(key, default)


state = StateProxy()


@contextmanager
def bound_session(sid: str):
    """Bind `sid` as the current session for the duration of the block."""
    token = current_session_id.set(sid)
    try:
        yield
    finally:
        current_session_id.reset(token)


def make_empty_session(session_id: str, name: str = "", owner_token_hash: str = "") -> dict:
    return {
        "format": SESSION_FORMAT,
        "session_id": session_id,
        "name": name or f"Session {session_id}",
        # Only the browser holding the owner token may see or change the session.
        "owner_token_hash": owner_token_hash,
        "phase": "lobby",  # lobby | designing | playing | finished
        "settings": default_settings(),
        "players": {},
        "teams": [],
        "rounds_data": {},
        "game_history": [],  # list of completed game snapshots
        "games_cleared": 0,  # games removed by "Remove all players" (they still count)
        "current_round": 0,
        "demand_sequence": [],
        "created_at": time.time(),
        "updated_at": time.time(),
    }


def new_session_id() -> str:
    alphabet = string.ascii_lowercase + string.digits
    while True:
        sid = "".join(secrets.choice(alphabet) for _ in range(10))
        if sid not in sessions:
            return sid


def _session_file(session_id: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_\-]", "", session_id)
    return os.path.join(SESSIONS_DIR, f"{safe}.json")


def save_state() -> None:
    """Persist the currently bound session to disk."""
    sid = current_session_id.get()
    if sid is None or sid not in sessions:
        return
    try:
        os.makedirs(SESSIONS_DIR, exist_ok=True)
        with open(_session_file(sid), "w") as f:
            json.dump(sessions[sid], f)
    except Exception as e:
        print(f"[persist] save failed for {sid}: {e}")


def weeks_recorded(rounds_data: dict) -> int:
    """Weeks whose orders are placed in a game's records ({team: {role: [record]}}); all
    teams play in step."""
    return max((len(rows) for records in rounds_data.values() for rows in records.values()),
               default=0)


SERVER_RESTART_DETAIL = ("The server restarted during this game. "
                         "The weeks played so far are kept.")


def _end_interrupted_game(snapshot: dict) -> None:
    """A game that was running when the server stopped cannot go on (its week loop is
    gone): it ends with the weeks played, and the instructor sees why."""
    snapshot["phase"] = "finished"
    snapshot["pause"] = None
    snapshot["open_week"] = None
    snapshot["current_round"] = weeks_recorded(snapshot.get("rounds_data") or {})
    snapshot["game_error"] = SERVER_RESTART_DETAIL
    if snapshot.get("game_meta"):
        snapshot["game_meta"]["end"] = "server_restart"


def load_all_sessions() -> None:
    """Load every saved session from disk into memory."""
    if not os.path.isdir(SESSIONS_DIR):
        return
    loaded = 0
    for fname in os.listdir(SESSIONS_DIR):
        if not fname.endswith(".json"):
            continue
        try:
            with open(os.path.join(SESSIONS_DIR, fname)) as f:
                snapshot = json.load(f)
            sid = snapshot.get("session_id") or fname.replace(".json", "")
            if snapshot.get("format") != SESSION_FORMAT:
                print(f"[persist] skipped {fname}: saved by an older version")
                continue
            # Settings added since the file was saved get their defaults.
            snapshot["settings"] = {**default_settings(), **snapshot.get("settings", {})}
            if snapshot.get("phase") == "playing":
                _end_interrupted_game(snapshot)
            sessions[sid] = snapshot
            loaded += 1
        except Exception as e:
            print(f"[persist] failed to load {fname}: {e}")
    if loaded:
        print(f"[persist] restored {loaded} session(s) from {SESSIONS_DIR}")


def idle_sessions(max_idle_seconds: float) -> list[str]:
    """Sessions without a change for longer than `max_idle_seconds`, except those whose
    game is running."""
    cutoff = time.time() - max_idle_seconds
    return [sid for sid, snapshot in sessions.items()
            if snapshot.get("phase") != "playing" and (snapshot.get("updated_at") or 0) < cutoff]


def delete_session_file(session_id: str) -> None:
    path = _session_file(session_id)
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception as e:
        print(f"[persist] delete failed for {session_id}: {e}")
