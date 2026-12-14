"""AI agents: one Claude call per seat and week, error handling, metering and a fake agent.

How the request stays valid (anthropic==2.20.0, default model claude-haiku-5-5):
- SDK 2.x sends API version 2026-10-21, which rejects `temperature`, `top_p` and
  `top_k` on every model. The request sends none of them, so the model samples at
  its default temperature (1.0). The first agent ran at temperature 0; keeping that
  would need an API-version override, which the SDK docs advise against. Agent v2
  is a new agent version anyway (new prompt, structured answer).
- Claude Haiku 5.5 thinks by default (adaptive thinking), and its thinking counts toward
  `max_tokens`. The request leaves `thinking` unset and sends `output_config.effort`
  "medium" (the model's default, set explicitly so the agent does not change if the
  default does), with room for the thinking in `max_tokens` (4000). Text is read by block type, so leading thinking blocks parse.
  Claude Haiku 4.5 (BEERGAME_MODEL=claude-haiku-4-5-20251001) has no `effort`
  parameter, so none is sent for it; see MODEL_PROFILES. BEERGAME_EFFORT overrides
  the effort ("none" sends none).
- The answer {"reasoning": str, "order": int} comes through structured outputs
  (`output_config.format`); the order is clamped to 0..MAX_ORDER in code.
- The SDK retries error answers (408, 409, 429, 5xx, 529) and connection failures
  before the request left this server, with backoff. It retries a spend-limit 429 too,
  unless the answer says `x-should-retry: false`; none of these is billed, and the
  game pauses once the retries are used up. A timeout or a connection lost after the
  request was sent is not retried (`no_retry_once_sent`, SDK middleware): the API may
  bill that request, so a call sends at most one request that may be billed. What
  still fails is sorted by status and error class, never by message text:
  fatal (401, 402, 403, spend limit, other 4xx) -> AgentUnavailableError, which the
  game loop turns into a pause; anything else -> a fallback order for this call only.
  A 200 answer that is not a Message (a proxy's or block page, a gateway's own JSON;
  the SDK does not validate answers) gives a fallback order too ("unexpected_response").
- Every call is metered when it is sent (see usage.py): an error answer and a call
  that never left this server (connection refused, a DNS failure) are taken back, a
  call cut off by End game or left without an answer (timeout, lost connection, a 200
  answer that is not a Message) stays counted at its worst case. A call that the
  server's limits no longer allow is not sent; the game pauses with kind "limit".
"""

import asyncio
import json
import logging
import math
import os
from dataclasses import dataclass
from typing import Optional

import anthropic
import httpx2

from .config import MAX_ORDER, env_flag, env_int
from .prompts import ANSWER_SCHEMA, PROMPT_VERSION, system_prompt, week_message
from .usage import Limits, Prices, UsageMeter

log = logging.getLogger("beergame.agents")

AGENT_VERSION = "v2"
FAKE_AGENT_VERSION = "fake-v1"
DEFAULT_MODEL = "claude-haiku-5-5"


@dataclass(frozen=True)
class ModelProfile:
    """Defaults that depend on the model: effort (None = not sent), answer budget and
    list prices in US dollars per million tokens (prompts of 100K tokens or fewer)."""
    effort: Optional[str]
    max_output_tokens: int
    price_in_per_mtok: float
    price_out_per_mtok: float


# Matched by prefix, so dated ids such as claude-haiku-4-5-20251001 find their profile.
MODEL_PROFILES = {
    "claude-haiku-5-5": ModelProfile("medium", 4000, 0.10, 0.50),
    "claude-haiku-4-5": ModelProfile(None, 700, 1.0, 5.0),
}
UNKNOWN_MODEL_PROFILE = ModelProfile(None, 4000, 1.0, 5.0)
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


def model_profile(model: str) -> ModelProfile:
    for prefix, profile in MODEL_PROFILES.items():
        if model.startswith(prefix):
            return profile
    return UNKNOWN_MODEL_PROFILE


def effort_from_env(profile: ModelProfile) -> Optional[str]:
    """BEERGAME_EFFORT if set ("none" or "off" sends no effort), else the model's."""
    value = os.environ.get("BEERGAME_EFFORT", "").strip().lower()
    if not value:
        return profile.effort
    if value in ("none", "off"):
        return None
    if value not in EFFORT_LEVELS:
        raise ValueError(f"BEERGAME_EFFORT must be one of {', '.join(EFFORT_LEVELS)} or none, "
                         f"not {value!r}")
    return value

MAX_RETRIES = 3
REQUEST_TIMEOUT_SECONDS = 60.0
MAX_CONCURRENT_CALLS = 20

SPEND_LIMIT_ERRORS = (anthropic.EnforcedSpendLimitReachedError,
                      anthropic.ContractSpendLimitReachedError)

# What the instructor reads when the game pauses. {model} and {status} are filled in.
FATAL_DETAILS = {
    "no_key": "No Anthropic API key is set, so the AI agents cannot decide.",
    "authentication": "The Anthropic API key was rejected (401). Check the key, then press Resume.",
    "billing": ("The Anthropic account behind the API key has a billing problem (402). "
                "Fix billing or add credit, then press Resume."),
    "permission": "The API key is not allowed to use the model {model} (403).",
    "spend_limit": ("The spending limit of the Anthropic API key has been reached. Raise the "
                    "limit or wait until it resets, then press Resume."),
    "invalid_request": ("The Anthropic API rejected the AI request as invalid ({status}). This is "
                        "usually a configuration problem, for example an unknown model name "
                        "in BEERGAME_MODEL (now {model})."),
    "limit": ("This server's limit on AI calls or its AI budget is used up, so the AI agents "
              "cannot decide. End the game to see the results of the weeks played."),
}

# Shown in the week's record when one call falls back to the incoming order.
FALLBACK_REASONS = {
    "rate_limit": "the API rate limit was still exceeded after retries",
    "overloaded": "the API was overloaded",
    "server_error": "the API had a server error",
    "timeout": "the request timed out",
    "connection": "the API could not be reached",
    "unexpected_response": "the API sent an unexpected response",
    "refusal": "the model declined to answer",
    "max_tokens": "the answer was cut off",
    "invalid_output": "the answer could not be read",
}


@dataclass
class Seat:
    """What one AI seat is asked to decide in one week."""
    view: dict             # engine.seat_view
    history: list[dict]    # the seat's earlier weekly records, oldest first
    instructions: str      # the student's or instructor's instructions, may be empty
    settings: dict


@dataclass
class AgentDecision:
    order: int
    reasoning: str
    ai_fallback: bool = False
    ai_error: Optional[str] = None

    def record_fields(self) -> dict:
        """Fields stored with the week's record next to the mechanics."""
        return {"reasoning": self.reasoning, "controller": "ai", "auto_order": False,
                "ai_fallback": self.ai_fallback, "ai_error": self.ai_error}


class SentWithoutAnswer(Exception):
    """A request that may have reached the API got no answer (a timeout, or the
    connection was lost after sending). `error` is the SDK's error."""

    def __init__(self, error: anthropic.APIConnectionError):
        super().__init__(str(error))
        self.error = error


# Transport errors before the request left this server: the API never saw it.
NOT_SENT_ERRORS = (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.PoolTimeout)


async def no_retry_once_sent(request, call_next):
    """SDK middleware, run for every attempt. An attempt that may have reached the API
    and got no answer may be billed, so the SDK must not send it again: it is raised as
    SentWithoutAnswer, which the SDK does not retry (it retries only its own connection
    and status errors, also through __cause__, hence `from None`)."""
    try:
        return await call_next(request)
    except anthropic.APIConnectionError as error:
        if isinstance(error.__cause__, NOT_SENT_ERRORS):
            raise
        raise SentWithoutAnswer(error) from None


class AgentUnavailableError(Exception):
    """No AI call can succeed until the instructor fixes the cause (key, billing, limit)."""

    def __init__(self, kind: str, detail: str, request_id: Optional[str] = None):
        super().__init__(detail)
        self.kind = kind
        self.detail = detail
        self.request_id = request_id

    def pause_info(self) -> dict:
        return {"reason": "ai_unavailable", "kind": self.kind, "detail": self.detail,
                "request_id": self.request_id}


def clamp_order(value: float) -> int:
    return max(0, min(MAX_ORDER, round(value)))


def fallback_decision(seat: Seat, kind: str) -> AgentDecision:
    """The order when one call fails: the order this seat received this week."""
    order = seat.view["incoming_order"]
    return AgentDecision(
        order=order,
        reasoning=(f"No AI decision this week ({FALLBACK_REASONS[kind]}). "
                   f"Fallback: ordered the incoming order of {order} units."),
        ai_fallback=True, ai_error=kind)


def fake_decision(seat: Seat) -> AgentDecision:
    """BEERGAME_FAKE_AI: a deterministic stand-in that orders what it received. Students
    read the reasoning, so it names no server setting."""
    order = seat.view["incoming_order"]
    return AgentDecision(order=order,
                         reasoning=f"Demo agent: ordered the incoming order of {order} units.")


def answer_tokens(response: object) -> Optional[tuple[int, int]]:
    """(input, output) tokens of a 200 answer that is a Message, otherwise None.

    A proxy, a block page or a misconfigured gateway can answer 200 with something else:
    the SDK then returns the text of an answer that is not JSON, or a Message without its
    fields for JSON of another shape (it does not validate answers)."""
    if not isinstance(response, anthropic.types.Message) \
            or not isinstance(getattr(response, "content", None), list):
        return None
    usage = getattr(response, "usage", None)
    tokens = (getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None))
    return tokens if all(isinstance(n, int) for n in tokens) else None


def decision_from_response(response: anthropic.types.Message, seat: Seat) -> AgentDecision:
    if response.stop_reason in ("refusal", "max_tokens"):
        return fallback_decision(seat, response.stop_reason)
    try:
        text = "".join(block.text for block in response.content if block.type == "text")
        answer = json.loads(text)
        order, reasoning = answer["order"], answer["reasoning"]
    except (AttributeError, ValueError, KeyError, TypeError):
        return fallback_decision(seat, "invalid_output")
    if isinstance(order, bool) or not isinstance(order, (int, float)) or not isinstance(reasoning, str):
        return fallback_decision(seat, "invalid_output")
    if isinstance(order, float) and not math.isfinite(order):  # NaN, Infinity, 1e400
        return fallback_decision(seat, "invalid_output")
    return AgentDecision(order=clamp_order(order), reasoning=reasoning.strip())


def failure_kind(error: anthropic.APIError) -> tuple[str, bool]:
    """(kind, fatal) for an error the SDK gave up on."""
    if isinstance(error, SPEND_LIMIT_ERRORS):
        return "spend_limit", True
    if isinstance(error, anthropic.APITimeoutError):
        return "timeout", False
    if isinstance(error, anthropic.APIConnectionError):
        return "connection", False
    if not isinstance(error, anthropic.APIStatusError):
        return "unexpected_response", False
    status = error.status_code
    if status == 401:
        return "authentication", True
    if status == 402 or error.type == "billing_error":
        return "billing", True
    if status == 403:
        return "permission", True
    if status == 429:
        return "rate_limit", False
    if status == 529:
        return "overloaded", False
    if status >= 500 or status in (408, 409):
        return "server_error", False
    return "invalid_request", True


class AgentRuntime:
    """The Claude clients, the call semaphore and the usage meter of one server process.

    Created in the app lifespan, so the semaphore belongs to the running event loop.
    `api_key` is the server's key, given only if the access policy allows spending it.
    Sessions may have their own key (BEERGAME_ALLOW_UI_KEY), held in memory only.
    """

    def __init__(self, *, api_key: Optional[str], model: str, max_output_tokens: int,
                 fake: bool, meter: UsageMeter, effort: Optional[str] = None):
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.effort = effort
        self.fake = fake
        self.meter = meter
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT_CALLS)
        self._client: Optional[anthropic.AsyncAnthropic] = _new_client(api_key) if api_key else None
        self._session_clients: dict[str, anthropic.AsyncAnthropic] = {}

    @classmethod
    def from_env(cls, api_key: Optional[str] = None) -> "AgentRuntime":
        model = os.environ.get("BEERGAME_MODEL") or DEFAULT_MODEL
        profile = model_profile(model)
        max_output_tokens = env_int("BEERGAME_MAX_OUTPUT_TOKENS", profile.max_output_tokens)
        prices = Prices.from_env(profile.price_in_per_mtok, profile.price_out_per_mtok)
        return cls(api_key=api_key,
                   model=model,
                   max_output_tokens=max_output_tokens,
                   effort=effort_from_env(profile),
                   fake=env_flag("BEERGAME_FAKE_AI"),
                   meter=UsageMeter(prices=prices, limits=Limits.from_env(),
                                    max_output_tokens=max_output_tokens))

    @property
    def available(self) -> bool:
        """True when AI seats of any session can play: fake mode, or the server key."""
        return self.fake or self._client is not None

    def available_for(self, session_id: str) -> bool:
        return self.available or session_id in self._session_clients

    async def set_session_key(self, session_id: str, api_key: str) -> None:
        """Use `api_key` for this session's AI seats (kept in memory, never saved). Its
        calls do not count against the server's limits."""
        await self.forget_session(session_id)
        self._session_clients[session_id] = _new_client(api_key)
        self.meter.own_key.add(session_id)

    async def forget_session(self, session_id: str) -> None:
        self.meter.own_key.discard(session_id)
        client = self._session_clients.pop(session_id, None)
        if client is not None:
            await client.close()

    def game_meta(self) -> dict:
        """Which agent plays a game, stored with the game."""
        return {"model": "fake" if self.fake else self.model,
                "agent_version": FAKE_AGENT_VERSION if self.fake else AGENT_VERSION,
                "prompt_version": PROMPT_VERSION,
                "max_output_tokens": self.max_output_tokens,
                "effort": None if self.fake else self.effort}

    def output_config(self) -> dict:
        config = {"format": {"type": "json_schema", "schema": ANSWER_SCHEMA}}
        if self.effort:
            config["effort"] = self.effort
        return config

    def _start_call(self, session_id: str) -> None:
        if not self.meter.start_call(session_id):
            raise AgentUnavailableError("limit", FATAL_DETAILS["limit"])

    async def decide(self, seat: Seat, session_id: str) -> AgentDecision:
        """One seat's order for one week. Raises AgentUnavailableError on fatal errors."""
        if self.fake:
            self._start_call(session_id)
            self.meter.finish_call(session_id, 0, 0)
            return fake_decision(seat)
        client = self._session_clients.get(session_id) or self._client
        if client is None:
            raise AgentUnavailableError("no_key", FATAL_DETAILS["no_key"])
        role = seat.view["role"]
        system = system_prompt(role, seat.settings, seat.instructions)
        messages = [{"role": "user", "content": week_message(seat.view, seat.history)}]
        async with self.semaphore:
            self._start_call(session_id)
            try:
                response = await client.messages.create(
                    model=self.model,
                    max_tokens=self.max_output_tokens,
                    system=system,
                    messages=messages,
                    output_config=self.output_config(),
                )
            except anthropic.APIStatusError as error:
                self.meter.refund_call(session_id)   # an error answer is not billed
                return self._failed(error, seat)
            except SentWithoutAnswer as unanswered:  # it may have been billed
                self.meter.cut_off_call(session_id)
                return self._failed(unanswered.error, seat)
            except anthropic.APIConnectionError as error:
                # After the SDK's retries. An attempt that may have reached the API raises
                # SentWithoutAnswer and is not retried, so if this one never left this
                # server, no attempt was billed.
                if isinstance(error.__cause__, NOT_SENT_ERRORS):
                    self.meter.refund_call(session_id)
                else:
                    self.meter.cut_off_call(session_id)
                return self._failed(error, seat)
            except anthropic.APIError as error:      # no usable answer: counted the same
                self.meter.cut_off_call(session_id)
                return self._failed(error, seat)
            except ValueError as error:              # a 200 answer that is not JSON
                self.meter.cut_off_call(session_id)
                return self._not_a_message(seat, type(error).__name__)
            except asyncio.CancelledError:           # cut off by End game or shutdown
                self.meter.cut_off_call(session_id)
                raise
        tokens = answer_tokens(response)
        if tokens is None:                           # a 200 answer that is no Message
            self.meter.cut_off_call(session_id)
            return self._not_a_message(seat, type(response).__name__)
        self.meter.finish_call(session_id, *tokens)
        decision = decision_from_response(response, seat)
        if decision.ai_fallback:
            log.warning("AI answer unusable (%s) for %s, request %s",
                        decision.ai_error, role, response._request_id)
        return decision

    def _failed(self, error: anthropic.APIError, seat: Seat) -> AgentDecision:
        kind, fatal = failure_kind(error)
        status = getattr(error, "status_code", None)
        request_id = getattr(error, "request_id", None)
        log.warning("AI call failed for %s: %s (status %s, request %s)",
                    seat.view["role"], kind, status, request_id)
        if fatal:
            detail = FATAL_DETAILS[kind].format(model=self.model, status=status)
            raise AgentUnavailableError(kind, detail, request_id) from error
        return fallback_decision(seat, kind)

    def _not_a_message(self, seat: Seat, what: str) -> AgentDecision:
        log.warning("AI call for %s got a 200 answer that is not a message (%s)",
                    seat.view["role"], what)
        return fallback_decision(seat, "unexpected_response")

    async def aclose(self) -> None:
        for client in [self._client, *self._session_clients.values()]:
            if client is not None:
                await client.close()
        self._session_clients.clear()


def _new_client(api_key: str) -> anthropic.AsyncAnthropic:
    # The key is passed explicitly, so the SDK reads no credentials from the environment.
    return anthropic.AsyncAnthropic(api_key=api_key, max_retries=MAX_RETRIES,
                                    timeout=REQUEST_TIMEOUT_SECONDS,
                                    middleware=[no_retry_once_sent])


_runtime: Optional[AgentRuntime] = None


def start_runtime(api_key: Optional[str]) -> AgentRuntime:
    """Create the runtime for this process; `api_key` is the server key if it may be used."""
    global _runtime
    _runtime = AgentRuntime.from_env(api_key)
    return _runtime


async def stop_runtime() -> None:
    global _runtime
    if _runtime is not None:
        await _runtime.aclose()
        _runtime = None


def runtime() -> AgentRuntime:
    if _runtime is None:
        raise RuntimeError("The AI runtime is started in the app lifespan")
    return _runtime
