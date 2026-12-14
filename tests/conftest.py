"""Shared test setup: isolated session storage, fast weeks, no real network calls."""

import asyncio
import json
import os
import shutil
import tempfile

import httpx
import pytest

_SESSIONS_DIR = tempfile.mkdtemp(prefix="beergame-test-sessions-")


def pytest_configure(config):
    # The app reads these at import time, so set them before any test module imports it.
    os.environ["BEERGAME_SESSIONS_DIR"] = _SESSIONS_DIR
    os.environ.pop("ANTHROPIC_API_KEY", None)


def pytest_unconfigure(config):
    shutil.rmtree(_SESSIONS_DIR, ignore_errors=True)


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from server import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def fast_weeks(monkeypatch):
    """Drop the pause between weeks so a 36-week game finishes in about a second."""
    real_sleep = asyncio.sleep

    async def short_sleep(delay, *args, **kwargs):
        return await real_sleep(0 if delay >= 1 else delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", short_sleep)


class FakeAnthropic:
    """In-process stand-in for the Messages API.

    `responder` maps the request body (dict) to the reply text. Without a
    responder every request to api.anthropic.com is refused, so a test can
    never reach the real API.
    """

    def __init__(self):
        self.responder = None
        self.requests = []

    def reply(self, request: httpx.Request) -> httpx.Response:
        if self.responder is None:
            raise RuntimeError("Tests must not call the real Anthropic API")
        body = json.loads(request.content)
        self.requests.append(body)
        message = {
            "id": "msg_fake",
            "type": "message",
            "role": "assistant",
            "model": body.get("model", "fake"),
            "content": [{"type": "text", "text": self.responder(body)}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        return httpx.Response(200, json=message, request=request)


@pytest.fixture(autouse=True)
def fake_anthropic(monkeypatch):
    fake = FakeAnthropic()
    real_send = httpx.AsyncClient.send

    async def send(self, request, *args, **kwargs):
        if request.url.host == "api.anthropic.com":
            return fake.reply(request)
        return await real_send(self, request, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return fake
