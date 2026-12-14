"""Roles, default settings, timing constants and file locations."""

import os

ROLES = ["Retailer", "Wholesaler", "Distributor", "Factory"]
RETAILER = ROLES[0]
FACTORY = ROLES[-1]

# The factory's orders spend this many weeks in production before they enter the
# shipping pipeline, so a factory order arrives lead_time + 1 weeks later, like
# every other stage's order (1 week until the supplier ships, then lead_time weeks).
FACTORY_PRODUCTION_WEEKS = 1

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(ROOT_DIR, "static")

# One JSON file per session, reloaded when the server starts. On Render's free plan
# the disk is ephemeral: the files are lost when the service sleeps, restarts or
# redeploys. A paid instance with a persistent disk mounted here keeps them.
SESSIONS_DIR = (os.environ.get("BEERGAME_SESSIONS_DIR", "").strip()
                or os.path.join(ROOT_DIR, "sessions"))

# Pause after each week so players can follow the board animation.
WEEK_PAUSE_SECONDS = 3
# Human mode: how long a week waits for missing orders before filling them in.
HUMAN_ORDER_TIMEOUT_SECONDS = 300

# Largest order a player or agent can place in one week.
MAX_ORDER = 200

# The goal of an AI agent without instructions, and the prefilled instructions for the
# AI agents in the Humans + AI agents mode.
DEFAULT_OBJECTIVE = "Minimize the total cost of the whole team (all four stages) over the game."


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
        "rounds": 36,
        "total_games": 3,
        "play_mode": "ai",           # "human", "ai" or "mixed" (humans + AI agents)
        # Mixed mode: the roles students play (1 to 3, in chain order); AI agents play
        # the others. Players are told which roles are AI agents only if show_ai_roles
        # is on, and every AI agent gets ai_instructions.
        "human_roles": [RETAILER],
        "show_ai_roles": True,
        "ai_instructions": DEFAULT_OBJECTIVE,
        # Players and agents are told the number of weeks only if this is on.
        "show_total_weeks": False,
        # Weeks at the start in which every stage orders initial_pipeline units.
        "warm_up_weeks": 0,
        "lead_time": 2,
        # Every shipping slot starts with this many units; it is also the first order
        # every stage has placed (the initial order slip) and the warm-up order.
        "initial_pipeline": 4,
        "initial_inventory": 12,
        "holding_cost": 0.50,
        "backlog_cost": 1.00,
        "demand_type": "step",       # "step" or "normal"
        "step_demand_before": 4,
        "step_demand_after": 8,
        "step_round": 5,
        # "normal": every week's demand is drawn from a normal distribution, rounded and
        # never negative. The same seed gives the same demand in every game.
        "demand_mean": 4,
        "demand_std": 2,
        "demand_seed": 1,
        # Prizes for the cheapest stage per role across teams (the game is scored by team).
        "individual_prizes": False,
    }
