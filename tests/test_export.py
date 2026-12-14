"""The CSV export: safe to open in a spreadsheet, and in the interface's vocabulary.

Findings SEC-05 (V2-04, V3-04) and V2-06 of the verification.
"""

import csv
import io

from support import (ROLES, answer, as_instructor, get_state, instructor_post, owner_tokens,
                     player_post, player_secrets, start, wait_for_state)

FORMULAS = ["=1+2", "+1+2", "-1+2", "@SUM(1)", "\tTab", "\rReturn"]


def export(client, sid) -> list[list[str]]:
    response = client.get("/api/export-csv", params={"session_id": sid},
                          headers=as_instructor(sid))
    assert response.status_code == 200
    return list(csv.reader(io.StringIO(response.text)))


def ai_game_with_formulas(client, fake_anthropic) -> str:
    """A finished one-week AI game whose session, names, instructions and reasoning
    all start like spreadsheet formulas."""
    fake_anthropic.responder = lambda body: answer(4, '=HYPERLINK("http://example.invalid")')
    response = client.post("/api/sessions", json={"name": "=SUM(A1)",
                                                  "settings": {"play_mode": "ai", "rounds": 1}})
    sid = response.json()["session_id"]
    owner_tokens[sid] = response.json()["owner_token"]
    for name in FORMULAS[:4]:
        joined = client.post("/api/join", params={"session_id": sid}, json={"name": name})
        assert joined.status_code == 200
        player_secrets[joined.json()["player_id"]] = joined.json()["player_secret"]
    (team,) = start(client, sid)["teams"]
    for role, pid in team["role_map"].items():
        player_post(client, sid, pid, "/api/lock-in", {"custom_prompts": {role: "-2+3 units"}})
    assert instructor_post(client, sid, "/api/begin").status_code == 200
    wait_for_state(client, sid, lambda s: s["phase"] == "finished")
    return sid


def test_text_cells_that_look_like_formulas_are_neutralised(client, fake_anthropic):
    sid = ai_game_with_formulas(client, fake_anthropic)

    header, *rows = export(client, sid)
    columns = {title: i for i, title in enumerate(header)}
    assert len(rows) == len(ROLES)
    for row in rows:
        for title in ["Session", "Player", "Reasoning", "Prompt"]:
            assert row[columns[title]].startswith("'"), (title, row[columns[title]])
        assert row[columns["Session"]] == "'=SUM(A1)"
        assert row[columns["Prompt"]] == "'-2+3 units"
    names = {row[columns["Player"]] for row in rows}
    assert names == {"'" + name for name in FORMULAS[:4]}


def test_only_text_is_changed():
    from beergame.export import spreadsheet_safe

    assert [spreadsheet_safe(text) for text in FORMULAS] == ["'" + text for text in FORMULAS]
    assert spreadsheet_safe(-3) == -3 and spreadsheet_safe(2.5) == 2.5
    assert spreadsheet_safe("Team 1") == "Team 1" and spreadsheet_safe("") == ""


def test_csv_columns_use_the_interfaces_names(client, fake_anthropic):
    sid = ai_game_with_formulas(client, fake_anthropic)

    header, *rows = export(client, sid)

    for title in ["Shipment Received", "Incoming Order (Customer Demand at the Retailer)",
                  "On Hand", "Backlog", "In Transit", "In Production", "On Order",
                  "Inventory Position", "Order", "Week Cost", "Cost So Far", "Controller",
                  "Warm-up", "Auto Order", "AI Fallback"]:
        assert title in header, title
    for old in ["Incoming Shipment", "Cumulative Cost", "Seat Controller"]:
        assert old not in header, old
    assert header.count("Controller") == 1
    columns = {title: i for i, title in enumerate(header)}
    assert {row[columns["Controller"]] for row in rows} == {"ai"}
    assert {row[columns["Warm-up"]] for row in rows} == {"no"}
