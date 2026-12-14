"""Metering of AI calls: tokens and estimated cost per session and for the whole process.

Token counts come from the `usage` field of each API response. The cost is an
estimate from the model's list prices (agents.MODEL_PROFILES), which
BEERGAME_PRICE_IN_PER_MTOK and BEERGAME_PRICE_OUT_PER_MTOK (US dollars per million
tokens) override.

Before an AI game starts, its projected calls are reserved against the limits
(BEERGAME_MAX_AI_CALLS, optional BEERGAME_AI_BUDGET_USD), so games running at the same
time cannot together exceed them. What is left is released when the game ends.

A call is one request for one seat's decision. The SDK's retries are part of it; it
retries only error answers and requests that never left this server, none of them
billed (agents.no_retry_once_sent). It counts when it is sent and uses up one reserved
call:
- the API answers: its tokens are added;
- the API answers with an error status, or the call never left this server (connection
  refused, a DNS failure, after the SDK's retries): nothing was billed, so the call is
  taken back and returns to the reservation (a game paused by such an error can resume);
- the call is cut off (End game, shutdown) or gets no answer (a timeout, a lost
  connection, a 200 answer that is not a Message): the API may still bill it, so it
  stays counted at its worst case (the average input of the answered calls, full
  output budget);
- a call without a reserved call left must fit the limits like a new game, otherwise
  it is not sent. The limits are therefore a hard stop.
Until it ends, a call is in flight and counts against the budget at its worst case, as
reserved calls do.

Sessions that use an instructor's own key (BEERGAME_ALLOW_UI_KEY) are metered per
session but do not count against the server's limits, which protect the server's key.
"""

from dataclasses import asdict, dataclass, field
from typing import Optional

from .config import env_float, env_int

# Assumed input size of one call when no call has been answered yet (system prompt,
# week view and history are well below this).
DEFAULT_INPUT_TOKENS_PER_CALL = 1500


@dataclass(frozen=True)
class Prices:
    in_per_mtok: float = 1.0
    out_per_mtok: float = 5.0

    @classmethod
    def from_env(cls, in_per_mtok: float = 1.0, out_per_mtok: float = 5.0) -> "Prices":
        """The given model prices, unless BEERGAME_PRICE_IN/OUT_PER_MTOK override them."""
        return cls(in_per_mtok=env_float("BEERGAME_PRICE_IN_PER_MTOK", in_per_mtok),
                   out_per_mtok=env_float("BEERGAME_PRICE_OUT_PER_MTOK", out_per_mtok))

    def cost_usd(self, input_tokens: float, output_tokens: float) -> float:
        return (input_tokens * self.in_per_mtok + output_tokens * self.out_per_mtok) / 1_000_000


@dataclass(frozen=True)
class Limits:
    max_calls: int = 5000                 # per server process
    budget_usd: Optional[float] = None    # per server process, off when None

    @classmethod
    def from_env(cls) -> "Limits":
        return cls(max_calls=env_int("BEERGAME_MAX_AI_CALLS", 5000),
                   budget_usd=env_float("BEERGAME_AI_BUDGET_USD", None))


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, calls: int, input_tokens: int, output_tokens: int) -> None:
        self.calls += calls
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


@dataclass
class UsageMeter:
    """Counts AI calls and tokens per session and for the whole process."""

    prices: Prices = field(default_factory=Prices)
    limits: Limits = field(default_factory=Limits)
    max_output_tokens: int = 700
    total: Usage = field(default_factory=Usage)
    sessions: dict[str, Usage] = field(default_factory=dict)
    reserved: dict[str, int] = field(default_factory=dict)  # calls held per session
    in_flight: dict[str, int] = field(default_factory=dict)  # sent, not ended, per session
    own_key: set[str] = field(default_factory=set)          # sessions on their own key
    # The measured input of the answered calls on the server key. The average input per
    # call comes from these alone: calls still waiting for their answer and the worst
    # cases booked for unanswered calls are no measurements.
    answered: Usage = field(default_factory=Usage)

    def uses_server_key(self, session_id: str) -> bool:
        return session_id not in self.own_key

    def _add(self, session_id: str, calls: int, input_tokens: int = 0,
             output_tokens: int = 0) -> None:
        self.sessions.setdefault(session_id, Usage()).add(calls, input_tokens, output_tokens)
        if self.uses_server_key(session_id):
            self.total.add(calls, input_tokens, output_tokens)

    def start_call(self, session_id: str) -> bool:
        """Count one call as it is sent. False (nothing counted) if it may not be sent:
        the session has no reserved call left and the limits are reached."""
        if self.uses_server_key(session_id):
            if self.reserved.get(session_id, 0) > 0:
                self.reserved[session_id] -= 1
            elif self.check_capacity(1) is not None:
                return False
            self.in_flight[session_id] = self.in_flight.get(session_id, 0) + 1
        self._add(session_id, 1)
        return True

    def finish_call(self, session_id: str, input_tokens: int, output_tokens: int) -> None:
        """Add the tokens of an answered call."""
        self._end_call(session_id)
        self._add(session_id, 0, input_tokens, output_tokens)
        if self.uses_server_key(session_id):
            self.answered.add(1, input_tokens, output_tokens)

    def refund_call(self, session_id: str) -> None:
        """The API answered with an error, so nothing was billed: take the call back."""
        self._end_call(session_id)
        self._add(session_id, -1)
        if self.uses_server_key(session_id) and session_id in self.reserved:
            self.reserved[session_id] += 1

    def cut_off_call(self, session_id: str) -> None:
        """A call cut off before its answer, or one that got none (timeout, lost
        connection), may still be billed: count its worst case."""
        self._end_call(session_id)
        self._add(session_id, 0, round(self._input_tokens_per_call()), self.max_output_tokens)

    def _end_call(self, session_id: str) -> None:
        """A call of start_call is no longer in flight."""
        left = self.in_flight.get(session_id, 0) - 1
        if left > 0:
            self.in_flight[session_id] = left
        else:
            self.in_flight.pop(session_id, None)

    def capacity_refusal(self, session_id: str, calls: int) -> Optional[str]:
        """Why `calls` more calls of this session do not fit the limits, or None."""
        return self.check_capacity(calls) if self.uses_server_key(session_id) else None

    def reserve(self, session_id: str, calls: int) -> Optional[str]:
        """Hold `calls` for a game about to start. Returns the reason if they do not fit."""
        refusal = self.capacity_refusal(session_id, calls)
        if refusal is None and self.uses_server_key(session_id):
            self.reserved[session_id] = self.reserved.get(session_id, 0) + calls
        return refusal

    def release(self, session_id: str) -> None:
        """Give back what a finished or stopped game did not use."""
        self.reserved.pop(session_id, None)

    def restore_session(self, session_id: str, saved: Optional[dict]) -> None:
        """Take over a session's saved totals after a restart (the process totals stay at 0)."""
        if saved:
            self.sessions[session_id] = Usage(**{k: int(saved.get(k, 0)) for k in asdict(Usage())})

    def session_report(self, session_id: str) -> dict:
        return self._report(self.sessions.get(session_id, Usage()))

    def total_report(self) -> dict:
        return self._report(self.total)

    def limits_report(self) -> dict:
        """The server's limits and what is left of them, for the instructor. Like the
        calls left, the budget left is what a new game could use."""
        budget = self.limits.budget_usd
        return {"max_calls": self.limits.max_calls,
                "calls_reserved": self._reserved_calls(),
                "calls_left": max(0, self.limits.max_calls - self.total.calls
                                  - self._reserved_calls()),
                "budget_usd": budget,
                "budget_left_usd": None if budget is None
                else round(max(0.0, budget - self._committed_usd()), 4)}

    def _reserved_calls(self) -> int:
        return sum(self.reserved.values())

    def _committed_usd(self) -> float:
        """The cost booked so far plus the worst case of the calls in flight and of the
        calls reserved by running games."""
        open_calls = sum(self.in_flight.values()) + self._reserved_calls()
        return (self.prices.cost_usd(self.total.input_tokens, self.total.output_tokens)
                + self.projected_cost_usd(open_calls))

    def _report(self, usage: Usage) -> dict:
        return {**asdict(usage),
                "estimated_cost_usd": round(self.prices.cost_usd(usage.input_tokens,
                                                                 usage.output_tokens), 4)}

    def _input_tokens_per_call(self) -> float:
        """The average input of the answered calls, or an assumed size before the first."""
        if self.answered.calls > 0 and self.answered.input_tokens:
            return self.answered.input_tokens / self.answered.calls
        return DEFAULT_INPUT_TOKENS_PER_CALL

    def projected_cost_usd(self, calls: int) -> float:
        """Worst-case cost of `calls` more calls: average input of the answered calls,
        full output budget."""
        return self.prices.cost_usd(calls * self._input_tokens_per_call(),
                                    calls * self.max_output_tokens)

    def check_capacity(self, projected_calls: int) -> Optional[str]:
        """None if `projected_calls` more calls fit the limits, otherwise the reason why not.

        Calls reserved by games that are still running count as used, and so do calls in
        flight (at their worst case: total.calls already holds them, their tokens not).
        """
        held = self._reserved_calls()
        if self.total.calls + held + projected_calls > self.limits.max_calls:
            left = max(0, self.limits.max_calls - self.total.calls - held)
            return (f"This game needs up to {projected_calls} AI calls, but only {left} of "
                    f"{self.limits.max_calls} are left on this server. The human mode still "
                    f"works; fewer weeks or teams need fewer calls.")
        budget = self.limits.budget_usd
        if budget is not None:
            spent = self._committed_usd()
            if spent + self.projected_cost_usd(projected_calls) > budget:
                return (f"This game could cost up to ${self.projected_cost_usd(projected_calls):.2f}, "
                        f"but only ${max(0.0, budget - spent):.2f} of the ${budget:.2f} "
                        f"AI budget is left on this server. The human mode still works.")
        return None
