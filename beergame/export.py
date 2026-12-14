"""CSV export of every game of a session for the instructor.

Names, instructions and AI reasoning come from users and agents. A text cell that
starts like a formula (=, +, -, @, tab, carriage return) would run when the file is
opened in Excel, Sheets or LibreOffice, so it gets a leading apostrophe, which makes
it plain text (OWASP: CSV injection). Numbers are written as numbers.
"""

import csv
import io

from .config import ROLES
from .results import get_teams_summary
from .store import state
from .teams import WARM_UP

# Column title and the weekly record field it shows, named as on the order form. The
# numbers are the ones the seat decided on (after this week's shipments), then the
# order and the week's cost.
RECORD_COLUMNS = [
    ("Week", "round"),
    ("Shipment Received", "incoming_shipment"),
    ("Incoming Order (Customer Demand at the Retailer)", "demand"),
    ("Shipped", "shipped"),
    ("On Hand", "inventory"),
    ("Backlog", "backlog"),
    ("In Transit", "pipeline"),
    ("In Production", "in_production"),
    ("On Order", "outstanding"),
    ("Inventory Position", "inventory_position"),
    ("Order", "order"),
]

# "Controller" says who played the seat in that game (human or ai). The flags say which
# orders nobody chose: fixed warm-up orders, automatic orders for a player who did not
# order in time, and AI fallbacks.
CSV_HEADER = (["Session", "Game", "Play Mode", "Team", "Role", "Player", "Controller"]
              + [title for title, _ in RECORD_COLUMNS]
              + ["Week Cost", "Cost So Far", "Warm-up", "Auto Order", "AI Fallback",
                 "AI Error", "Reasoning", "Prompt", "Model", "Agent Version", "Prompt Version"])

FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def spreadsheet_safe(value):
    """Text a spreadsheet would run as a formula, as plain text. Numbers unchanged."""
    if isinstance(value, str) and value.startswith(FORMULA_STARTS):
        return "'" + value
    return value


def _yes_no(value) -> str:
    return "yes" if value else "no"


def session_games() -> list[dict]:
    """Every game of the session, oldest first: {game_num, meta, rounds_data, teams}.

    The archived games and the current one (once it has begun).
    """
    games = [{"game_num": entry.get("game_num", i + 1), "meta": entry.get("meta") or {},
              "rounds_data": entry["rounds_data"], "teams": entry.get("teams_summary", [])}
             for i, entry in enumerate(state.get("game_history", []))]
    if state["rounds_data"]:
        meta = state.get("game_meta") or {}
        games.append({"game_num": meta.get("game_num", len(games) + 1), "meta": meta,
                      "rounds_data": state["rounds_data"], "teams": get_teams_summary()})
    return games


def _team_number(team: dict) -> int:
    """Teams in the order they were formed (team_1, team_2, ...), not by ranking."""
    suffix = team["id"].rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdigit() else 0


def results_csv() -> str:
    """One row per game, team, role and week."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(CSV_HEADER)

    def write(row: list) -> None:
        writer.writerow([spreadsheet_safe(cell) for cell in row])

    for played in session_games():
        meta = played["meta"]
        agent = meta.get("agent") or {}
        instructions = meta.get("instructions") or {}
        for team in sorted(played["teams"], key=_team_number):
            names = {r["role"]: r["player_name"] for r in team["roles"]}
            seats = {r["role"]: r.get("controller", "") for r in team["roles"]}
            records = played["rounds_data"].get(team["id"], {})
            for role in ROLES:
                prompt = instructions.get(team["id"], {}).get(role, "")
                for entry in records.get(role, []):
                    is_ai = entry.get("controller") == "ai"
                    write(
                        [state["name"], played["game_num"], meta.get("play_mode", ""),
                         team["name"], role, names.get(role, ""), seats.get(role, "")]
                        + [entry.get(field, "") for _, field in RECORD_COLUMNS]
                        + [f"{entry.get('cost', 0):.2f}",
                           f"{entry.get('cumulative_cost', 0):.2f}",
                           _yes_no(entry.get("controller") == WARM_UP),
                           _yes_no(entry.get("auto_order")),
                           _yes_no(entry.get("ai_fallback")),
                           entry.get("ai_error") or "",
                           entry.get("reasoning", ""),
                           prompt,
                           agent.get("model", "") if is_ai else "",
                           agent.get("agent_version", "") if is_ai else "",
                           agent.get("prompt_version", "") if is_ai else ""])
    return output.getvalue()
