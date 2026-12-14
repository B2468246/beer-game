#!/usr/bin/env python3
"""Start the Beer Game classroom app: python server.py (port from $PORT, default 8000)."""

import os
import socket

import uvicorn

from beergame.access import AccessPolicy
from beergame.api import app
from beergame.ws import MAX_MESSAGE_BYTES


def local_ip() -> str:
    """This machine's address on the local network, for the student join link."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"


def bind_host() -> str:
    """Where the server listens: every network interface, except on a local run whose
    Anthropic key needs no access code. Then only this computer can reach it, so nobody
    else on the network can spend the key. BEERGAME_HOST overrides both."""
    explicit = os.environ.get("BEERGAME_HOST", "").strip()
    if explicit:
        return explicit
    return "127.0.0.1" if AccessPolicy.from_env().key_open_to_network else "0.0.0.0"


def main() -> None:
    port = int(os.environ.get("PORT") or 8000)
    host = bind_host()
    class_url = f"http://{local_ip()}:{port}"
    print(f"\n{'='*64}")
    print("  Beer Game")
    print(f"  Instructor, on this computer:  http://localhost:{port}")
    if host in ("127.0.0.1", "localhost", "::1"):
        print("  Only this computer can open the app.")
        if AccessPolicy.from_env().key_open_to_network:
            print("  Your Anthropic key has no access code. To run a class, set")
            print("  BEERGAME_ACCESS_CODE.")
    else:
        print(f"  Instructor, for a class:       {class_url}")
        print("  Students: the join link in your session's lobby, for example")
        print(f"            {class_url}/?join=true&s=<session code>")
        print("  Open the app at the class address so the join link works on")
        print("  students' devices in the same network.")
    print(f"{'='*64}\n")
    # proxy_headers=False: the app alone decides whether X-Forwarded-For is trusted
    # (BEERGAME_TRUST_PROXY, see beergame/access.py); uvicorn would trust it from 127.0.0.1.
    uvicorn.run(app, host=host, port=port, log_level="warning", proxy_headers=False,
                ws_max_size=MAX_MESSAGE_BYTES)


if __name__ == "__main__":
    main()
