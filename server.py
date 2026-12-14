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
    port = int(os.environ.get("PORT") or 8000)
    class_url = f"http://{local_ip()}:{port}"
    print(f"\n{'='*64}")
    print("  Beer Game")
    print(f"  Instructor, on this computer:  http://localhost:{port}")
    print(f"  Instructor, for a class:       {class_url}")
    print("  Students: the join link in your session's lobby, for example")
    print(f"            {class_url}/?join=true&s=<session code>")
    print("  Open the app at the class address so the join link works on")
    print("  students' devices in the same network.")
    print(f"{'='*64}\n")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


if __name__ == "__main__":
    main()
