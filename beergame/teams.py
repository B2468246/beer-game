"""Split the joined players into teams, give every player their role(s), and say who
decides each seat.

Humans and AI agents modes: a person stands behind every role (in AI mode the person
writes the instructions for that role's agent). Teams have four players where possible
and three otherwise; a team of two happens only with 2 or 5 players in total. In a team
with fewer than four players, a player covers neighboring roles of the chain (for
example Retailer and Wholesaler), never two stages that are apart. A single player
plays all four roles, which is fine for trying the app.

Humans + AI agents mode ("mixed"): the instructor picks the roles students play
(settings["human_roles"], 1 to 3 roles). Every team gets one student per picked role,
and every other role is an AI agent. If the last team is short, its picked roles
without a student are AI agents as well.
"""

import math
import random
from typing import Optional

from .config import ROLES

# Who decides a seat's order (team["controllers"]).
HUMAN = "human"
AI = "ai"
# The controller recorded for the fixed orders of warm-up weeks.
WARM_UP = "warm_up"


def mixed_human_roles(settings: dict) -> Optional[list[str]]:
    """The roles students play in mixed mode; None when a person stands behind every role."""
    return settings["human_roles"] if settings["play_mode"] == "mixed" else None


def team_sizes(n: int, human_roles: Optional[list[str]] = None) -> list[int]:
    """Players per team.

    A person behind every role: as few teams as possible (at most four players each),
    sizes as even as possible; 9 players give 3, 3, 3 and 13 give 4, 3, 3, 3.
    Mixed mode (`human_roles`): one player per human role; the last team may be short.
    """
    if n <= 0:
        return []
    if human_roles:
        per_team = len(human_roles)
        full, rest = divmod(n, per_team)
        return [per_team] * full + ([rest] if rest else [])
    count = math.ceil(n / len(ROLES))
    base, extra = divmod(n, count)
    return [base + 1] * extra + [base] * (count - extra)


def ai_seat_count(sizes: list[int], settings: dict) -> int:
    """AI seats in teams with these numbers of players under the session's play mode."""
    mode = settings["play_mode"]
    if mode == "human":
        return 0
    if mode == "ai":
        return len(ROLES) * len(sizes)
    return sum(len(ROLES) - size for size in sizes)   # mixed: every role without a student


def seat_controllers(team: dict, settings: dict) -> dict[str, str]:
    """{role: "human" | "ai"}: who decides each seat's order in this team."""
    mode = settings["play_mode"]
    if mode == "mixed":
        return {role: HUMAN if role in team["role_map"] else AI for role in ROLES}
    return {role: HUMAN if mode == "human" else AI for role in ROLES}


def role_blocks(size: int) -> list[list[str]]:
    """The chain split into `size` blocks of neighboring roles, block lengths in random order."""
    base, extra = divmod(len(ROLES), size)
    lengths = [base + 1] * extra + [base] * (size - extra)
    random.shuffle(lengths)
    blocks, start = [], 0
    for length in lengths:
        blocks.append(ROLES[start:start + length])
        start += length
    return blocks


def the_roles(roles: list[str]) -> str:
    """'the Retailer', 'the Retailer and the Factory', 'the Retailer, the ... and the Factory'."""
    named = [f"the {role}" for role in roles]
    return named[0] if len(named) == 1 else f"{', '.join(named[:-1])} and {named[-1]}"


def _teams(count: int) -> str:
    return f"{count} team{'s' if count != 1 else ''}"


def _mixed_plan_note(sizes: list[int], human_roles: list[str]) -> str:
    ai_roles = [role for role in ROLES if role not in human_roles]
    note = f"{_teams(len(sizes))}. Students play {the_roles(human_roles)}; AI agents play {the_roles(ai_roles)}."
    short = sizes[-1]
    if short < len(human_roles):
        filled_by_ai = human_roles[short:]
        verb = "is" if len(filled_by_ai) == 1 else "are"
        note += (f" The last team has only {short} student{'s' if short != 1 else ''}, so "
                 f"{the_roles(filled_by_ai)} there {verb} played by AI as well.")
    return note


def team_plan_note(sizes: list[int], human_roles: Optional[list[str]] = None) -> str:
    """What the instructor should know about the teams that would be formed now."""
    if not sizes:
        return "Teams are formed when you start."
    if human_roles:
        return _mixed_plan_note(sizes, human_roles)
    plan = " + ".join(str(size) for size in sizes)
    if sizes == [1]:
        return ("Only one player: they will play all four roles. That is fine for trying the "
                "app, but in class every role should be a different person.")
    if min(sizes) < len(ROLES):
        return (f"{_teams(len(sizes))} ({plan} players). In a team of fewer than four, a player "
                "covers two neighboring roles.")
    return f"{_teams(len(sizes))} of four players."


def assign_teams(players: dict, human_roles: Optional[list[str]] = None) -> list[dict]:
    """Shuffle players into teams; set each player's "roles" and return the teams.

    In mixed mode (`human_roles`) role_map holds only the roles students play.
    """
    ids = list(players.keys())
    random.shuffle(ids)

    teams = []
    start = 0
    for i, size in enumerate(team_sizes(len(ids), human_roles)):
        member_ids = ids[start:start + size]
        start += size
        blocks = [[role] for role in human_roles[:size]] if human_roles else role_blocks(size)
        role_map = {}
        for pid, block in zip(member_ids, blocks):
            players[pid]["roles"] = block
            for role in block:
                role_map[role] = pid
        teams.append({
            "id": f"team_{i + 1}",
            "name": f"Team {i + 1}",
            "members": member_ids,
            "role_map": role_map,
        })
    return teams
