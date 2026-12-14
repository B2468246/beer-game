"""Split the joined players into teams and give every player their role(s)."""

import random

from .config import ROLES


def team_sizes(n: int) -> list[int]:
    """Mostly teams of 4, topped up with teams of 3 (and one of 2 when n % 4 == 1)."""
    if n <= 2:
        return [n] if n else []
    fours, rest = divmod(n, 4)
    if rest == 0:
        return [4] * fours
    if rest == 1:
        return [4] * (fours - 1) + [3, 2]
    if rest == 2:
        return [4] * (fours - 1) + [3, 3]
    return [4] * fours + [3]


def assign_teams(players: dict) -> list[dict]:
    """Shuffle players into teams; set each player's "roles" and return the teams."""
    ids = list(players.keys())
    random.shuffle(ids)

    teams = []
    idx = 0
    for i, size in enumerate(team_sizes(len(ids))):
        member_ids = ids[idx:idx + size]
        idx += size

        roles_shuffled = ROLES[:]
        random.shuffle(roles_shuffled)
        role_map = {}
        for j, pid in enumerate(member_ids):
            assigned = [roles_shuffled[j]] + _extra_roles(roles_shuffled, size, j)
            players[pid]["roles"] = assigned
            for r in assigned:
                role_map[r] = pid

        teams.append({
            "id": f"team_{i+1}",
            "name": f"Team {i+1}",
            "members": member_ids,
            "role_map": role_map,
        })

    return teams


def _extra_roles(roles_shuffled: list[str], size: int, member: int) -> list[str]:
    """In teams smaller than 4, share the roles nobody drew among the members."""
    if size >= 4:
        return []
    drawn = roles_shuffled[:size]
    extra = [r for r in ROLES if r not in drawn]
    per_member = len(extra) // size
    leftover = len(extra) % size
    start = member * per_member + min(member, leftover)
    end = start + per_member + (1 if member < leftover else 0)
    return extra[start:end]
