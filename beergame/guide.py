"""The students' guide, written from the session's live settings.

Every statement must be true for the settings it is built from: the delays, the
costs, the starting position, who plays which stage, what a player sees and whether
the number of weeks is announced. The rules use the same sentences the AI agents are
given (prompts.delay_text, cost_text, horizon_text). The guide explains the rules
only: it gives no advice on how to order, and it does not mention the bullwhip effect,
which is explained with the results after the game.

The guide is plain text (headings, paragraphs and list items); the browser inserts it
as text. In the section flagged "figures", the browser adds the list of the figures on
the order form after the first paragraph, with the labels used everywhere in the
interface.
"""

from .config import FACTORY_PRODUCTION_WEEKS, HUMAN_ORDER_TIMEOUT_SECONDS, MAX_ORDER, ROLES
from .prompts import HISTORY_WEEKS, cost_text, delay_text, horizon_text
from .teams import the_roles

TITLES = {
    "human": "How the game works",
    "ai": "How the game works: AI agents",
    "mixed": "How the game works: Humans + AI agents",
}


def _weeks(n: int) -> str:
    return f"{n} week" if n == 1 else f"{n} weeks"


def _duration(seconds: int) -> str:
    if seconds % 60 == 0:
        minutes = seconds // 60
        return f"{minutes} minute" if minutes == 1 else f"{minutes} minutes"
    return f"{seconds} seconds"


def _section(heading: str, paragraphs: list[str], items: list[str] = (),
             figures: bool = False) -> dict:
    return {"heading": heading, "paragraphs": list(paragraphs), "items": list(items),
            "figures": figures}


def _players(settings: dict) -> list[str]:
    """Who plays the four stages in this mode."""
    mode = settings["play_mode"]
    if mode == "ai":
        return ["An AI agent plays every stage. Each student writes the instructions for the "
                "agent of their own stage (or stages, in a team with fewer than four students)."]
    if mode == "human":
        return ["Each stage is played by one student. In a team with fewer than four students, "
                "a student plays two or more neighboring stages."]
    same_view = ("The AI agents follow the same rules as you and, each week, see the same "
                 "figures as a student in their stage. Your instructor wrote their instructions.")
    if not settings["show_ai_roles"]:
        return ["Some stages are played by students and the others by AI agents. You learn "
                "who played each stage after the game.", same_view]
    human_roles = settings["human_roles"]
    ai_roles = [role for role in ROLES if role not in human_roles]
    return [f"Students play {the_roles(human_roles)}; AI agents play {the_roles(ai_roles)}. "
            "If your team has fewer students, AI agents also play the stages without a "
            "student. Your screen shows which stages of your team are AI agents.", same_view]


def _chain(settings: dict) -> dict:
    return _section("The supply chain", [
        "Your team runs a beer supply chain with four stages: Retailer, Wholesaler, "
        "Distributor and Factory. Beer moves down the chain from the Factory to the Retailer, "
        "who sells it to the customers. Orders move up the chain from the Retailer to the "
        "Factory.",
        *_players(settings),
    ])


def _deciding(mode: str) -> str:
    if mode == "ai":
        return ("Every agent decides how many units its stage orders from its supplier; the "
                "Factory's agent decides how many units to brew.")
    text = ("You decide how many units to order from your supplier. At the Factory you decide "
            "how many units to brew.")
    return text + (" The AI agents decide at the same time." if mode == "mixed" else "")


def _week(settings: dict) -> dict:
    return _section("Each week", [], items=[
        "Every stage receives the shipment that is due this week.",
        "Every stage receives its customer's order and ships it, plus any backlog, as far as "
        "its stock allows. What it cannot ship becomes backlog and is shipped later.",
        _deciding(settings["play_mode"]),
        "The week's costs are counted.",
    ])


def _delays(settings: dict) -> dict:
    lead = settings["lead_time"]
    arrival = 2 + 1 + lead
    return _section("Delays", [
        delay_text(ROLES[0], settings),
        f"For example, an order placed in week 2 arrives in week {arrival}.",
        f"The Factory brews its own beer. {delay_text(ROLES[-1], settings)}",
    ])


def _start(settings: dict) -> dict:
    flow = settings["initial_pipeline"]
    lead = settings["lead_time"]
    paragraphs = [
        f"Every stage starts with {settings['initial_inventory']} units on hand and no backlog. "
        f"In each of the first {_weeks(lead)}, a shipment of {flow} units arrives at every "
        f"stage. Every stage except the Factory has already ordered {flow} units, which its "
        f"supplier receives in week 1; the Factory has {flow} units in production "
        f"({_weeks(FACTORY_PRODUCTION_WEEKS)} of production)."
    ]
    warm_up = settings["warm_up_weeks"]
    if warm_up:
        who = "the agents" if settings["play_mode"] == "ai" else "the players"
        paragraphs.append(
            f"Warm-up: in the first {_weeks(warm_up)} every order is fixed at {flow} units. "
            f"The orders of {who} count from week {warm_up + 1}.")
    return _section("At the start", paragraphs)


def _information(settings: dict) -> dict:
    if settings["play_mode"] == "ai":
        intro = ("Each week your agent gets the figures of its stage, the same figures a "
                 f"student in that stage would see, and its last {_weeks(HISTORY_WEEKS)}. It "
                 "answers with a short reasoning and its order. After each week you can read "
                 "the reasoning in your history.")
    else:
        intro = ("Each week your order form shows the figures of your stage. The board and "
                 "your history use the same figures and names.")
    return _section("What you see", [
        intro,
        "Only the Retailer sees the customers' demand. Every other stage sees only the orders "
        "its own customer places.",
        "During the game you see the figures of your own stage only. The board also shows "
        "the trucks on their way through your team's chain, with their loads only on the "
        "road to your own stage. Your teammates' figures and the other teams' costs are "
        "shown after the game.",
        horizon_text(settings),
    ], figures=True)


def _costs(settings: dict) -> dict:
    paragraphs = [
        cost_text(settings),
        "Costs are counted at the end of each week, on the units on hand and in backlog after "
        "shipping. The team with the lowest total cost ranks first.",
    ]
    if settings["individual_prizes"]:
        paragraphs.append("There is also a prize for the stage with the lowest cost in each role.")
    return _section("Costs and scoring", paragraphs)


RECONNECT = ("If you lose the connection, open the join link again in the same browser. "
             "You get your place back.")


def _orders(settings: dict) -> dict:
    return _section("Placing your order", [
        f"Enter a whole number from 0 to {MAX_ORDER} and submit it. A very large order asks "
        "you to confirm it first.",
        "The week ends when every student in the class has placed an order, when your "
        f"instructor ends it, or after {_duration(HUMAN_ORDER_TIMEOUT_SECONDS)}. If you have not "
        "ordered by then, your last order is repeated (in week 1: "
        f"{settings['initial_pipeline']} units) and marked as automatic.",
        RECONNECT,
    ])


def _agent_instructions(settings: dict) -> dict:
    return _section("Instructions for your agent", [
        "Before the game you write instructions for the AI agent of your stage. The agent is "
        "given them as part of its task; they cannot change the rules or the figures it sees. "
        "If you leave them empty, the agent aims for the lowest total cost of the team.",
        f"Each agent orders a whole number of units from 0 to {MAX_ORDER}.",
        "When your instructions are locked in, press I'm ready. Your instructor begins the "
        "game, and you follow it on your screen.",
        RECONNECT,
    ])


def student_guide(settings: dict) -> dict:
    """The guide for the session's play mode: {title, sections}."""
    last = (_agent_instructions(settings) if settings["play_mode"] == "ai"
            else _orders(settings))
    return {"title": TITLES[settings["play_mode"]],
            "sections": [_chain(settings), _week(settings), _delays(settings),
                         _start(settings), _information(settings), _costs(settings), last]}
