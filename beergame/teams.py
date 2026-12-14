"""Split the joined players into teams and give every player their role(s).

Teams have four players where possible and three otherwise; a team of two happens only
with 2 or 5 players in total. In a team with fewer than four players, a player covers
neighboring roles of the chain (for example Retailer and Wholesaler), never two stages
that are apart. A single player plays all four roles, which is fine for trying the app.
"""

import math
import random

from .config import ROLES


def team_sizes(n: int) -> list[int]:
    """As few teams as possible (at most four players each), sizes as even as possible.

    9 players give 3, 3, 3 and 13 give 4, 3, 3, 3.
    """
    if n <= 0:
        return []
    count = math.ceil(n / len(ROLES))
    base, extra = divmod(n, count)
    return [base + 1] * extra + [base] * (count - extra)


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


def team_plan_note(sizes: list[int]) -> str:
    """What the instructor should know about the teams that would be formed now."""
    if not sizes:
        return "Teams are formed when you start."
    plan = " + ".join(str(size) for size in sizes)
    teams = f"{len(sizes)} team{'s' if len(sizes) != 1 else ''}"
    if sizes == [1]:
        return ("Only one player: they will play all four roles. That is fine for trying the "
                "app, but in class every role should be a different person.")
    if min(sizes) < len(ROLES):
        return (f"{teams} ({plan} players). In a team of fewer than four, a player covers "
                "two neighboring roles.")
    return f"{teams} of four players."


def assign_teams(players: dict) -> list[dict]:
    """Shuffle players into teams; set each player's "roles" and return the teams."""
    ids = list(players.keys())
    random.shuffle(ids)

    teams = []
    start = 0
    for i, size in enumerate(team_sizes(len(ids))):
        member_ids = ids[start:start + size]
        start += size
        role_map = {}
        for pid, block in zip(member_ids, role_blocks(size)):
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
