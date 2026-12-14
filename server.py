#!/usr/bin/env python3
"""Start the Beer Game classroom app: python server.py (port from $PORT, default 8000)."""

import os
import socket

import uvicorn

from beergame.api import app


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


def main() -> None:
    port = int(os.environ.get("PORT", 8000))
    print(f"\n{'='*60}")
    print("  Beer Game")
    print(f"  On this computer:  http://localhost:{port}")
    print(f"  Network address:   http://{local_ip()}:{port}")
    print("  Students join with the link in the session's lobby. Open the app")
    print("  at the network address so that link works on their devices.")
    print(f"{'='*60}\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


if __name__ == "__main__":
    main()
