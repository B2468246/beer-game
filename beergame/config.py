"""Roles, default settings, timing constants and file locations."""

import os

ROLES = ["Retailer", "Wholesaler", "Distributor", "Manufacturer"]

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(ROOT_DIR, "static")

# One JSON file per session. Render's free tier has ephemeral storage: sessions
# survive WebSocket drops and browser reloads within the container lifetime, and
# survive deploys only if a persistent disk is mounted here.
SESSIONS_DIR = os.environ.get("BEERGAME_SESSIONS_DIR", os.path.join(ROOT_DIR, "sessions"))

# Pause after each week so players can follow the board animation.
WEEK_PAUSE_SECONDS = 3
# Human mode: how long a week waits for missing orders before filling them in.
HUMAN_ORDER_TIMEOUT_SECONDS = 300

# Largest order a player or agent can place in one week.
MAX_ORDER = 200


def env_flag(name: str) -> bool:
    """True when the environment variable is set to 1, true or yes."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def env_float(name: str, default: float | None) -> float | None:
    value = os.environ.get(name, "").strip()
    return float(value) if value else default


def default_settings() -> dict:
    return {
        "rounds": 10,
        "lead_time": 2,
        # The Manufacturer's orders spend this many extra weeks in PRODUCTION before they
        # enter the (lead_time-week) shipping pipeline, so the factory's goods take
        # lead_time + factory_production_delay weeks total. =1 matches the canonical Beer
        # Game; =0 treats the factory like a normal stage, which makes that role
        # systematically too cheap.
        "factory_production_delay": 1,
        # None = show the factory's real incoming shipment. A number replaces only the
        # displayed and recorded value; the mechanics always use the real value.
        "factory_incoming_placeholder": None,
        "initial_inventory": 12,
        "initial_pipeline": 4,
        "holding_cost": 0.50,
        "backlog_cost": 1.00,
        "demand_type": "step",       # "step" or "step_variance"
        "step_demand_before": 4,
        "step_demand_after": 8,
        "step_round": 5,
        "demand_std": 2,
        "total_games": 3,
        "play_mode": "ai",           # "ai" or "human"
        # Players and agents are told the number of weeks only if this is on.
        "show_total_weeks": False,
    }
