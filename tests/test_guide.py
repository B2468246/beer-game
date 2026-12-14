"""The students' guide: written from the live settings, true for them, and no coaching."""

import re

from beergame.config import default_settings
from beergame.guide import student_guide
from support import (ROLES, create_session, get_state, instructor_post, join_players,
                     play_human_game, team_records)


def guide_text(**changes) -> str:
    settings = {**default_settings(), **changes}
    guide = student_guide(settings)
    parts = [guide["title"]]
    for section in guide["sections"]:
        parts += [section["heading"], *section["paragraphs"], *section["items"]]
    return "\n".join(parts)


def test_guide_states_the_default_rules():
    text = guide_text(play_mode="human")
    assert text.startswith("How the game works\n")
    for fact in ["reaches your stock 3 weeks later", "an order placed in week 2 arrives in week 5",
                 "12 units on hand", "a shipment of 4 units arrives", "$0.50 per week",
                 "$1.00 per week", "The length of the game is not announced.",
                 "from 0 to 200", "after 5 minutes", "(in week 1: 4 units)"]:
        assert fact in text, fact
    assert "Warm-up" not in text
    assert "prize for the stage" not in text


def test_guide_follows_changed_settings():
    text = guide_text(play_mode="human", lead_time=3, show_total_weeks=True, rounds=20,
                      warm_up_weeks=2, initial_inventory=15, initial_pipeline=6,
                      holding_cost=1, backlog_cost=3, individual_prizes=True)
    for fact in ["reaches your stock 4 weeks later", "an order placed in week 2 arrives in week 6",
                 "1 week in production and then 3 weeks in transit",
                 "In each of the first 3 weeks, a shipment of 6 units", "15 units on hand",
                 "The game lasts 20 weeks.",
                 "in the first 2 weeks every order is fixed at 6 units",
                 "The orders of the players count from week 3.",
                 "$1.00 per week", "$3.00 per week", "3 times as much as stock",
                 "prize for the stage with the lowest cost", "(in week 1: 6 units)"]:
        assert fact in text, fact


def test_guide_says_who_plays_in_each_mode():
    assert "Each stage is played by one student." in guide_text(play_mode="human")

    ai = guide_text(play_mode="ai")
    assert ai.startswith("How the game works: AI agents\n")
    assert "An AI agent plays every stage." in ai
    assert "its last 5 weeks" in ai
    assert "Instructions for your agent" in ai
    assert "Placing your order" not in ai

    shown = guide_text(play_mode="mixed", human_roles=["Retailer", "Wholesaler"],
                       show_ai_roles=True)
    assert ("Students play the Retailer and the Wholesaler; AI agents play the Distributor "
            "and the Factory.") in shown
    assert "The AI agents decide at the same time." in shown


def test_guide_hides_the_ai_roles_when_they_are_hidden():
    texts = {guide_text(play_mode="mixed", human_roles=roles, show_ai_roles=False)
             for roles in (["Retailer"], ["Wholesaler", "Distributor"], ["Factory"])}
    assert len(texts) == 1
    (text,) = texts
    assert "You learn who played each stage after the game." in text
    assert "AI agents play the" not in text


def test_guide_gives_no_advice_on_how_to_order():
    for mode in ("human", "ai", "mixed"):
        for show in (True, False):
            text = guide_text(play_mode=mode, show_ai_roles=show).lower()
            for word in ["bullwhip", "should", "strategy", "tip", "avoid", "try to",
                         "recommend", "safety stock", "best"]:
                assert not re.search(rf"\b{word}\b", text), (mode, word)


def test_state_carries_the_guide_for_the_current_settings(client):
    sid = create_session(client, play_mode="human")
    (player,) = join_players(client, sid, 1)
    student = get_state(client, sid, player_id=player)["guide"]
    assert student == get_state(client, sid)["guide"]
    assert student["title"] == "How the game works"
    assert "lasts" not in str(student)

    response = instructor_post(client, sid, "/api/settings", {"lead_time": 3, "play_mode": "ai"})
    assert response.status_code == 200, response.text
    student = get_state(client, sid, player_id=player)["guide"]
    assert student["title"] == "How the game works: AI agents"
    assert "reaches your stock 4 weeks later" in str(student)


def test_guide_example_and_start_match_the_game(client):
    """The delay example and the starting shipments are what the game does."""
    settings = {"play_mode": "human", "rounds": 8, "lead_time": 3, "initial_inventory": 30,
                "initial_pipeline": 4}
    example = re.search(r"an order placed in week 2 arrives in week (\d+)", guide_text(**settings))
    arrival = int(example.group(1))

    sid = create_session(client, **settings)
    orders = {(role, week): 4 for role in ROLES for week in range(1, 9)}
    orders[("Retailer", 2)] = 17
    records = team_records(play_human_game(client, sid, orders))

    shipments = {role: [r["incoming_shipment"] for r in records[role]] for role in ROLES}
    assert shipments["Retailer"][arrival - 1] == 17
    for role in ROLES:
        # The first lead_time weeks and the initial order slip (or production): 4 each.
        assert shipments[role][:settings["lead_time"] + 1] == [4] * 4, role
