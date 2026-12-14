"""Metering of AI calls: tokens and estimated cost per session and for the whole process.

Token counts come from the `usage` field of each API response. The cost is an
estimate from the prices in BEERGAME_PRICE_IN_PER_MTOK and
BEERGAME_PRICE_OUT_PER_MTOK (US dollars per million tokens).

Before an AI game starts, its projected calls are reserved against the limits
(BEERGAME_MAX_AI_CALLS, optional BEERGAME_AI_BUDGET_USD), so games running at the same
time cannot together exceed them. Each call uses up one reserved call; what is left is
released when the game ends.
"""

from dataclasses import asdict, dataclass, field
from typing import Optional

from .config import env_float, env_int

# Assumed input size of one call when no call has been made yet (system prompt,
# week view and history are well below this).
DEFAULT_INPUT_TOKENS_PER_CALL = 1500


@dataclass(frozen=True)
class Prices:
    in_per_mtok: float = 1.0
    out_per_mtok: float = 5.0

    @classmethod
    def from_env(cls) -> "Prices":
        return cls(in_per_mtok=env_float("BEERGAME_PRICE_IN_PER_MTOK", 1.0),
                   out_per_mtok=env_float("BEERGAME_PRICE_OUT_PER_MTOK", 5.0))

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

    def record(self, session_id: str, input_tokens: int = 0, output_tokens: int = 0) -> None:
        """Count one call. Calls that failed before a response count with 0 tokens."""
        self.total.add(1, input_tokens, output_tokens)
        self.sessions.setdefault(session_id, Usage()).add(1, input_tokens, output_tokens)
        if self.reserved.get(session_id):
            self.reserved[session_id] -= 1

    def reserve(self, session_id: str, calls: int) -> Optional[str]:
        """Hold `calls` for a game about to start. Returns the reason if they do not fit."""
        refusal = self.check_capacity(calls)
        if refusal is None:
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
        """The server's limits and what is left of them, for the instructor."""
        budget = self.limits.budget_usd
        spent = self.prices.cost_usd(self.total.input_tokens, self.total.output_tokens)
        return {"max_calls": self.limits.max_calls,
                "calls_reserved": self._reserved_calls(),
                "calls_left": max(0, self.limits.max_calls - self.total.calls
                                  - self._reserved_calls()),
                "budget_usd": budget,
                "budget_left_usd": None if budget is None else round(max(0.0, budget - spent), 4)}

    def _reserved_calls(self) -> int:
        return sum(self.reserved.values())

    def _report(self, usage: Usage) -> dict:
        return {**asdict(usage),
                "estimated_cost_usd": round(self.prices.cost_usd(usage.input_tokens,
                                                                 usage.output_tokens), 4)}

    def projected_cost_usd(self, calls: int) -> float:
        """Worst-case cost of `calls` more calls: average input so far, full output budget."""
        if self.total.calls and self.total.input_tokens:
            input_per_call = self.total.input_tokens / self.total.calls
        else:
            input_per_call = DEFAULT_INPUT_TOKENS_PER_CALL
        return self.prices.cost_usd(calls * input_per_call, calls * self.max_output_tokens)

    def check_capacity(self, projected_calls: int) -> Optional[str]:
        """None if `projected_calls` more calls fit the limits, otherwise the reason why not.

        Calls reserved by games that are still running count as used.
        """
        held = self._reserved_calls()
        if self.total.calls + held + projected_calls > self.limits.max_calls:
            left = max(0, self.limits.max_calls - self.total.calls - held)
            return (f"This game needs up to {projected_calls} AI calls, but only {left} of "
                    f"{self.limits.max_calls} are left on this server. The human mode still "
                    f"works; fewer weeks or teams need fewer calls.")
        budget = self.limits.budget_usd
        if budget is not None:
            spent = (self.prices.cost_usd(self.total.input_tokens, self.total.output_tokens)
                     + self.projected_cost_usd(held))
            if spent + self.projected_cost_usd(projected_calls) > budget:
                return (f"This game could cost up to ${self.projected_cost_usd(projected_calls):.2f}, "
                        f"but only ${max(0.0, budget - spent):.2f} of the ${budget:.2f} "
                        f"AI budget is left on this server. The human mode still works.")
        return None
