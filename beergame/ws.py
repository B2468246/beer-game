"""WebSocket clients per session and broadcasting to them, filtered per viewer.

A browser cannot send headers on a WebSocket, so the first message identifies it:
{"owner_token": ..., "access_code": ...} for the instructor or {"player_secret": ...}
for a student. Only then does the socket receive broadcasts, each one filtered by
views.message_for. The browser sends nothing else; later messages are ignored.

The server accepts WebSocket messages of at most MAX_MESSAGE_BYTES (server.py passes it
to uvicorn), so a large first message cannot fill the memory before anyone is checked.
"""

import asyncio
import json
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from . import access
from .access import AccessDenied, Viewer
from .store import current_session_id, sessions
from .views import message_for

router = APIRouter()

AUTH_TIMEOUT_SECONDS = 10
CLOSE_UNKNOWN_SESSION = 1008
CLOSE_UNAUTHORIZED = 4401
# The first message holds a few short credentials; nothing longer is read.
MAX_MESSAGE_BYTES = 16 * 1024


@dataclass(eq=False)
class Client:
    socket: WebSocket
    viewer: Viewer


session_ws_clients: dict[str, list[Client]] = {}


async def broadcast(msg: dict):
    """Send `msg` to every client of the bound session, as each viewer may see it."""
    sid = current_session_id.get()
    if sid is None:
        return
    dead = []
    for client in list(session_ws_clients.get(sid, [])):
        visible = message_for(msg, client.viewer)
        if visible is None:
            continue
        try:
            await client.socket.send_text(json.dumps(visible))
        except Exception:
            dead.append(client)
    clients = session_ws_clients.get(sid, [])
    for client in dead:
        if client in clients:
            clients.remove(client)


async def close_session_clients(sid: str, students_only: bool = False) -> None:
    """Close and forget the WebSockets of `sid` (only the students' if asked)."""
    clients = session_ws_clients.get(sid, [])
    for client in list(clients):
        if students_only and client.viewer.is_instructor:
            continue
        clients.remove(client)
        try:
            await client.socket.close(code=1000)
        except Exception:
            pass
    if not clients:
        session_ws_clients.pop(sid, None)


def _same_origin(ws: WebSocket) -> bool:
    """Browsers send Origin; a page from another site must not open our socket."""
    origin = ws.headers.get("origin")
    if not origin:
        return True
    return urlsplit(origin).netloc.lower() == ws.headers.get("host", "").lower()


def identify(sid: str, hello: dict, client_address: str) -> Optional[Viewer]:
    """The viewer named by the first message, or None. Raises AccessDenied for a bad code."""
    snapshot = sessions[sid]
    token = hello.get("owner_token")
    if token:
        owner = access.owns(snapshot, token)
        client = access.owner_client(token) if owner else client_address
        access.verify_access_code(hello.get("access_code"), client)
        return access.INSTRUCTOR if owner else None
    player_id = access.player_for_secret(snapshot, hello.get("player_secret"))
    return Viewer(player_id) if player_id else None


async def _first_message(ws: WebSocket) -> dict:
    """The first message as an object, or {} if none comes in time, the browser left, or
    it is binary, too long or not a JSON object."""
    try:
        message = await asyncio.wait_for(ws.receive(), AUTH_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        return {}
    text = message.get("text")
    if not isinstance(text, str) or len(text) > MAX_MESSAGE_BYTES:
        return {}
    try:
        hello = json.loads(text)
    except ValueError:
        return {}
    return hello if isinstance(hello, dict) else {}


async def _refuse(ws: WebSocket, message: str, code: int) -> None:
    """Tell the browser why, then close. It may be gone already (a page reload)."""
    try:
        await ws.send_text(json.dumps({"type": "error", "message": message}))
        await ws.close(code=code)
    except Exception:
        pass


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    sid = ws.query_params.get("session_id")
    if not _same_origin(ws):
        await ws.close(code=CLOSE_UNKNOWN_SESSION)
        return
    await ws.accept()
    if not sid or sid not in sessions:
        await _refuse(ws, "unknown_session", CLOSE_UNKNOWN_SESSION)
        return
    address = access.client_address(ws.headers, ws.client.host if ws.client else None)
    hello = await _first_message(ws)
    try:
        viewer = identify(sid, hello, address) if sid in sessions else None
    except AccessDenied as denied:
        await _refuse(ws, denied.message, CLOSE_UNAUTHORIZED)
        return
    if viewer is None:
        await _refuse(ws, "unauthorized", CLOSE_UNAUTHORIZED)
        return

    client = Client(ws, viewer)
    clients = session_ws_clients.setdefault(sid, [])
    clients.append(client)
    try:
        # Tells the browser it is subscribed; it then loads the full state once.
        await ws.send_text(json.dumps({"type": "ready"}))
        while (await ws.receive())["type"] != "websocket.disconnect":
            pass
    except WebSocketDisconnect:
        pass
    finally:
        if client in clients:
            clients.remove(client)
