"""WebSocket clients per session and broadcasting to them."""

import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .store import current_session_id, sessions

router = APIRouter()

session_ws_clients: dict[str, list[WebSocket]] = {}


async def broadcast(msg: dict):
    """Send to every WebSocket client subscribed to the currently bound session."""
    sid = current_session_id.get()
    if sid is None:
        return
    text = json.dumps(msg)
    dead = []
    for ws in session_ws_clients.get(sid, []):
        try:
            await ws.send_text(text)
        except Exception:
            dead.append(ws)
    if dead:
        clients = session_ws_clients.get(sid, [])
        for ws in dead:
            if ws in clients:
                clients.remove(ws)


async def close_session_clients(sid: str) -> None:
    """Close and forget every WebSocket subscribed to `sid`."""
    for ws in list(session_ws_clients.get(sid, [])):
        try:
            await ws.close(code=1000)
        except Exception:
            pass
    session_ws_clients.pop(sid, None)


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    sid = ws.query_params.get("session_id")
    await ws.accept()
    if not sid or sid not in sessions:
        try:
            await ws.send_text(json.dumps({"type": "error", "message": "unknown_session"}))
        finally:
            await ws.close(code=1008)
        return
    clients = session_ws_clients.setdefault(sid, [])
    clients.append(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        if ws in clients:
            clients.remove(ws)
