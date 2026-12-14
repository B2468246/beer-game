"""CSV export of the current game for the instructor."""

import csv
import io

from .config import ROLES
from .store import state

CSV_HEADER = ["Game", "Team", "Role", "Player", "Round", "Demand", "Order",
              "Inventory", "Backlog", "Pipeline", "Outstanding",
              "Incoming Shipment", "Shipped",
              "Round Cost", "Cumulative Cost",
              "Controller", "AI Fallback", "Reasoning", "Prompt"]


def results_csv() -> str:
    """One row per team, role and week of the current game."""
    meta = state.get("game_meta") or {}
    game_num = meta.get("game_num", len(state.get("game_history", [])) + 1)
    instructions = meta.get("instructions") or {}
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(CSV_HEADER)
    for team in state.get("teams", []):
        role_map = team.get("role_map", {})
        rd = state.get("rounds_data", {}).get(team["id"], {})
        for role in ROLES:
            pid = role_map.get(role, "")
            player_name = state["players"].get(pid, {}).get("name", pid) if pid else ""
            prompt = instructions.get(team["id"], {}).get(role, "")
            for entry in rd.get(role, []):
                writer.writerow([
                    game_num, team["name"], role, player_name,
                    entry.get("round", ""),
                    entry.get("demand", ""),
                    entry.get("order", ""),
                    entry.get("inventory", ""),
                    entry.get("backlog", ""),
                    entry.get("pipeline", ""),
                    entry.get("outstanding", ""),
                    entry.get("incoming_shipment", ""),
                    entry.get("shipped", ""),
                    f"{entry.get('cost', 0):.2f}",
                    f"{entry.get('cumulative_cost', 0):.2f}",
                    entry.get("controller", ""),
                    "yes" if entry.get("ai_fallback") else "no",
                    entry.get("reasoning", ""),
                    prompt,
                ])
    return output.getvalue()
