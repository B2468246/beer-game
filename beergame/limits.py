"""Server-side limits and the validation of everything a browser sends.

The limits come from environment variables read at startup (see `configure`).
Invalid input raises `InvalidInput`, whose message is shown to the user as is.
"""

import math
import re
from dataclasses import dataclass
from typing import Callable

from .config import MAX_ORDER, ROLES, env_int

# Longest player name and session name, in characters.
MAX_NAME_CHARS = 40
MAX_SESSION_NAME_CHARS = 80
# Largest request body. Four instructions of BEERGAME_MAX_PROMPT_CHARS fit easily.
MAX_BODY_BYTES = 64 * 1024

PLAY_MODES = ("human", "ai", "mixed")

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class InvalidInput(ValueError):
    """A request value is missing, malformed or out of bounds. The message is user-facing."""


@dataclass(frozen=True)
class AppLimits:
    max_rounds: int = 60
    max_players: int = 60
    max_sessions: int = 20
    max_games_per_session: int = 5
    max_prompt_chars: int = 1500
    # Sessions without any change for this many days are deleted (0: never).
    session_expiry_days: int = 14

    @classmethod
    def from_env(cls) -> "AppLimits":
        return cls(max_rounds=env_int("BEERGAME_MAX_ROUNDS", cls.max_rounds),
                   max_players=env_int("BEERGAME_MAX_PLAYERS", cls.max_players),
                   max_sessions=env_int("BEERGAME_MAX_SESSIONS", cls.max_sessions),
                   max_games_per_session=env_int("BEERGAME_MAX_GAMES_PER_SESSION",
                                                 cls.max_games_per_session),
                   max_prompt_chars=env_int("BEERGAME_MAX_PROMPT_CHARS", cls.max_prompt_chars),
                   session_expiry_days=env_int("BEERGAME_SESSION_EXPIRY_DAYS",
                                               cls.session_expiry_days))

    @property
    def max_owner_tokens(self) -> int:
        """Owner tokens read from one request's X-Owner-Tokens. A browser owns at most
        max_sessions sessions here; the rest is room for tokens of sessions gone since
        its last sessions list, which forgets them."""
        return 2 * self.max_sessions

    def public(self) -> dict:
        """The limits the browser needs to label its inputs and to send owner tokens."""
        return {"max_rounds": self.max_rounds, "max_players": self.max_players,
                "max_games_per_session": self.max_games_per_session,
                "max_prompt_chars": self.max_prompt_chars, "max_name_chars": MAX_NAME_CHARS,
                "max_order": MAX_ORDER, "max_owner_tokens": self.max_owner_tokens}


_limits = AppLimits()


def configure(limits: AppLimits) -> None:
    global _limits
    _limits = limits


def limits() -> AppLimits:
    return _limits


# ── Settings ─────────────────────────────────────────────────────────────────

Check = Callable[[str, object], object]

LABELS = {
    "rounds": "Weeks per game",
    "total_games": "Games per session",
    "play_mode": "Play mode",
    "show_total_weeks": "Show the number of weeks",
    "warm_up_weeks": "Warm-up weeks",
    "lead_time": "Shipping delay",
    "initial_pipeline": "Starting flow",
    "initial_inventory": "Starting inventory",
    "holding_cost": "Holding cost",
    "backlog_cost": "Backlog cost",
    "demand_type": "Demand pattern",
    "step_demand_before": "Demand before the step",
    "step_demand_after": "Demand after the step",
    "step_round": "Week of the demand step",
    "demand_mean": "Mean demand",
    "demand_std": "Demand standard deviation",
    "demand_seed": "Random seed",
    "individual_prizes": "Individual prizes",
    "human_roles": "Roles played by students",
    "show_ai_roles": "Tell players which roles are AI agents",
    "ai_instructions": "Instructions for the AI agents",
}

DEMAND_TYPES = ("step", "normal")


def _whole_number(lo: int, hi: int) -> Check:
    def check(key, value):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidInput(f"{LABELS[key]} must be a whole number.")
        if not lo <= value <= hi:
            raise InvalidInput(f"{LABELS[key]} must be between {lo} and {hi}.")
        return value
    return check


def _number(lo: float, hi: float) -> Check:
    def check(key, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise InvalidInput(f"{LABELS[key]} must be a number.")
        if not lo <= value <= hi:
            raise InvalidInput(f"{LABELS[key]} must be between {lo:g} and {hi:g}.")
        return float(value)
    return check


def _one_of(*choices: str) -> Check:
    def check(key, value):
        if value not in choices:
            raise InvalidInput(f"{LABELS[key]} must be one of: {', '.join(choices)}.")
        return value
    return check


def _flag(key, value):
    if not isinstance(value, bool):
        raise InvalidInput(f"{LABELS[key]} must be true or false.")
    return value


def _human_roles(key, value):
    """1 to 3 distinct role names, returned in chain order."""
    if not isinstance(value, list) or not all(isinstance(role, str) for role in value):
        raise InvalidInput(f"{LABELS[key]} must be a list of roles.")
    roles = [role for role in ROLES if role in value]
    if len(roles) != len(value):
        raise InvalidInput(f"{LABELS[key]} must be different roles from: {', '.join(ROLES)}.")
    if not 1 <= len(roles) < len(ROLES):
        raise InvalidInput(f"Students must play at least 1 and at most {len(ROLES) - 1} roles.")
    return roles


def _text(max_chars: int) -> Check:
    def check(key, value):
        if not isinstance(value, str):
            raise InvalidInput(f"{LABELS[key]} must be text.")
        text = value.strip()
        if len(text) > max_chars:
            raise InvalidInput(f"{LABELS[key]} can have at most {max_chars} characters.")
        return text
    return check


def setting_checks(app_limits: AppLimits) -> dict[str, Check]:
    """Every setting an instructor may change, with its type and bounds."""
    return {
        "rounds": _whole_number(1, app_limits.max_rounds),
        "total_games": _whole_number(1, app_limits.max_games_per_session),
        "play_mode": _one_of(*PLAY_MODES),
        "show_total_weeks": _flag,
        "warm_up_weeks": _whole_number(0, app_limits.max_rounds),
        "lead_time": _whole_number(1, 4),
        "initial_pipeline": _whole_number(0, 50),
        "initial_inventory": _whole_number(0, 100),
        "holding_cost": _number(0, 10),
        "backlog_cost": _number(0, 10),
        "demand_type": _one_of(*DEMAND_TYPES),
        "step_demand_before": _whole_number(0, 100),
        "step_demand_after": _whole_number(0, 100),
        "step_round": _whole_number(1, app_limits.max_rounds),
        "demand_mean": _number(0, 100),
        "demand_std": _number(0, 20),
        "demand_seed": _whole_number(0, 999_999),
        "individual_prizes": _flag,
        "human_roles": _human_roles,
        "show_ai_roles": _flag,
        "ai_instructions": _text(app_limits.max_prompt_chars),
    }


def validate_settings(update: object) -> dict:
    """The validated settings update. Nothing is applied if any value is invalid."""
    if not isinstance(update, dict):
        raise InvalidInput("Settings must be sent as an object.")
    checks = setting_checks(_limits)
    unknown = sorted(set(update) - set(checks))
    if unknown:
        raise InvalidInput(f"Unknown setting: {', '.join(map(str, unknown))}.")
    return {key: checks[key](key, value) for key, value in update.items()}


def check_settings_together(settings: dict) -> None:
    """Rules between settings, checked on the settings as they would be after an update."""
    if settings["warm_up_weeks"] >= settings["rounds"]:
        raise InvalidInput(f"{LABELS['warm_up_weeks']} must be fewer than the weeks per game "
                           f"({settings['rounds']}), so that players decide at least one week.")


def fit_defaults(settings: dict) -> None:
    """Lower default settings that exceed the configured limits (new sessions only)."""
    settings["rounds"] = min(settings["rounds"], _limits.max_rounds)
    settings["total_games"] = min(settings["total_games"], _limits.max_games_per_session)


# ── Names, instructions, orders ──────────────────────────────────────────────

def clean_name(value: object, what: str = "Name", max_chars: int = MAX_NAME_CHARS,
               required: bool = True) -> str:
    """A display name: trimmed, single spaces, no control characters or angle brackets."""
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise InvalidInput(f"{what} must be text.")
    name = " ".join(value.split())
    if required and not name:
        raise InvalidInput(f"{what} is required.")
    if len(name) > max_chars:
        raise InvalidInput(f"{what} can have at most {max_chars} characters.")
    if _CONTROL_CHARS.search(name) or "<" in name or ">" in name:
        raise InvalidInput(f"{what} cannot contain < or > or control characters.")
    return name


def clean_instructions(value: object, roles: list[str]) -> dict[str, str]:
    """A player's instructions for their agents, one text per role they play."""
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise InvalidInput("Instructions must be sent as an object with one text per role.")
    max_chars = _limits.max_prompt_chars
    cleaned = {}
    for role in roles:
        text = value.get(role) or ""
        if not isinstance(text, str):
            raise InvalidInput("Instructions must be text.")
        text = text.strip()
        if len(text) > max_chars:
            raise InvalidInput(f"Instructions can have at most {max_chars} characters "
                               f"({len(text)} for the {role}).")
        cleaned[role] = text
    return cleaned


def parse_order(value: object) -> int:
    """A human order: a whole number from 0 to MAX_ORDER."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidInput("The order must be a whole number.")
    if not 0 <= value <= MAX_ORDER:
        raise InvalidInput(f"The order must be between 0 and {MAX_ORDER}.")
    return value
