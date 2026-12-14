"""Shared test setup: isolated session storage, fast weeks, no real network calls."""

import asyncio
import json
import os
import shutil
import tempfile
from contextlib import ExitStack

import httpx2
import pytest

_SESSIONS_DIR = tempfile.mkdtemp(prefix="beergame-test-sessions-")


def pytest_configure(config):
    # The sessions folder is read at import time, so set it before any test module
    # imports the app. Clear every other app and SDK setting so local shell variables
    # cannot leak into the tests.
    os.environ["BEERGAME_SESSIONS_DIR"] = _SESSIONS_DIR
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_") or (name.startswith("BEERGAME_")
                                             and name != "BEERGAME_SESSIONS_DIR"):
            del os.environ[name]


def pytest_unconfigure(config):
    shutil.rmtree(_SESSIONS_DIR, ignore_errors=True)


@pytest.fixture
def start_app(monkeypatch):
    """Start the app with environment variables: start_app(BEERGAME_FAKE_AI="1").

    The access and AI settings are read when the app starts, so they must be set before.
    """
    from fastapi.testclient import TestClient

    from server import app

    with ExitStack() as stack:
        def start(**env):
            for name, value in env.items():
                monkeypatch.setenv(name, value)
            return stack.enter_context(TestClient(app))

        yield start


@pytest.fixture
def client(start_app):
    """The app as run locally with a key (scripts/run-local.sh). The key is a dummy:
    every request the SDK sends lands in FakeAnthropic."""
    from support import DUMMY_KEY

    return start_app(ANTHROPIC_API_KEY=DUMMY_KEY, BEERGAME_LOCAL="1")


@pytest.fixture(autouse=True)
def fresh_sessions():
    """Every test starts with no sessions, in memory or on disk (the server caps their number)."""
    from beergame.store import sessions

    sessions.clear()
    for name in os.listdir(_SESSIONS_DIR):
        os.remove(os.path.join(_SESSIONS_DIR, name))
    yield
    sessions.clear()


@pytest.fixture(autouse=True)
def fast_weeks(monkeypatch):
    """Drop the pause between weeks so a 36-week game finishes in about a second."""
    real_sleep = asyncio.sleep

    async def short_sleep(delay, *args, **kwargs):
        return await real_sleep(0 if delay >= 1 else delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", short_sleep)


class FakeAnthropic:
    """In-process stand-in for the Messages API.

    The anthropic SDK sends through httpx2, and every httpx2 request in the
    tests lands here, so a test can never reach the real API. `responder` maps
    the request body (dict) to the reply: a str is the answer text of a normal
    message, an httpx2.Response is returned as is (see support.api_error).
    """

    def __init__(self):
        self.responder = None
        self.requests = []
        self.headers = []

    def reply(self, request: httpx2.Request) -> httpx2.Response:
        if self.responder is None:
            raise RuntimeError("Tests must not call the real Anthropic API")
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(dict(request.headers))
        result = self.responder(body)
        if isinstance(result, httpx2.Response):
            return result
        message = {
            "id": "msg_fake",
            "type": "message",
            "role": "assistant",
            "model": body.get("model", "fake"),
            "content": [{"type": "text", "text": result}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 50},
        }
        return httpx2.Response(200, json=message)


@pytest.fixture(autouse=True)
def fake_anthropic(monkeypatch):
    fake = FakeAnthropic()

    async def send(self, request, *args, **kwargs):
        response = fake.reply(request)
        response.request = request
        return response

    monkeypatch.setattr(httpx2.AsyncClient, "send", send)
    return fake
