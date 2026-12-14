"""AI agents: the prompt, the Claude call and parsing the order from the reply."""

import asyncio
import os
import re
from typing import Optional

import httpx

from .engine import week_cost

# One key shared by all sessions, held in memory only and never persisted.
_api_key: Optional[str] = os.environ.get("ANTHROPIC_API_KEY") or None

semaphore = asyncio.Semaphore(20)

SYSTEM_PROMPT_TEMPLATE = """You are one stage in a four-stage supply chain (Beer Distribution Game, {rounds} rounds):
Manufacturer -> Distributor -> Wholesaler -> Retailer -> End Customer.
Only the Retailer sees actual customer demand. All other stages see only the order from their immediate downstream stage.

Gameplay per week:
1. You receive goods from your supplier (shipped by your supplier {lead_time} rounds ago). Note: your supplier can only ship what it has in stock — you may receive LESS than you ordered if your supplier was short.
2. Your customer places demand. You deliver from inventory. Unfilled demand = backlog (carried to next round).
3. You place your order with your supplier. Your supplier will try to fulfill it next round from their own inventory.

Key concepts:
- Lead time: {lead_time} weeks (time for shipped goods to reach you)
- Pipeline: goods already shipped by your supplier, currently in transit. These WILL arrive.
- Outstanding: you ordered these but your supplier hasn't shipped them yet (supplier was short on stock). They will be shipped as soon as your supplier has inventory — do NOT re-order these.
- Backlog: demand from your customer that you couldn't fulfill yet. You must fill this from future inventory.

{objective}

Parameters:
- Holding cost: {holding_cost:.2f} EUR per unit in inventory per round
- Backlog cost: {backlog_cost:.2f} EUR per unit per round (twice as expensive as holding)
- Effective inventory position = Inventory + Pipeline + Outstanding - Backlog

IMPORTANT OUTPUT FORMAT:
- The VERY FIRST line of your reply MUST be exactly: ORDER: <integer>
- After that line, explain your reasoning in as much detail as you want.
- Never omit the ORDER line — it is parsed automatically."""

DEFAULT_OBJECTIVE = "Objective: Minimize your cumulative costs by balancing inventory holding costs and backlog penalty costs. Use the student's custom instructions below to guide your ordering strategy."


def get_api_key() -> Optional[str]:
    return _api_key


def set_api_key(key: str) -> None:
    global _api_key
    _api_key = key


def build_system_prompt(settings: dict, custom_prompt: str) -> str:
    if custom_prompt:
        objective = f"Objective (custom instructions from student): {custom_prompt}"
    else:
        objective = DEFAULT_OBJECTIVE
    return SYSTEM_PROMPT_TEMPLATE.format(
        rounds=settings["rounds"],
        lead_time=settings["lead_time"],
        holding_cost=settings["holding_cost"],
        backlog_cost=settings["backlog_cost"],
        objective=objective,
    )


def agent_view(rs: dict, week: int, demand: int, incoming: int, settings: dict) -> dict:
    """What an agent is told about its stage after this week's shipping."""
    return {
        "round": week,
        "demand": demand,
        "inventory": rs["inventory"],
        "backlog": rs["backlog"],
        "pipeline": sum(rs["pipeline"]),
        "outstanding": rs["outstanding"],
        "incoming_shipment": incoming,
        # Includes this week's holding and backlog cost, which is booked right after.
        "cumulative_cost": rs["cumulative_cost"] + week_cost(rs, settings),
    }


def build_user_message(role: str, round_num: int, rd: dict, history: list[dict]) -> str:
    lines = [
        f"Round {round_num} | Role: {role}",
        f"Inventory: {rd['inventory']} units",
        f"Pipeline (in transit): {rd['pipeline']} units",
        f"Outstanding (ordered, not shipped): {rd['outstanding']} units",
        f"Backlog: {rd['backlog']} units",
        f"Already available: {rd['inventory'] + rd['pipeline'] + rd['outstanding'] - rd['backlog']} units",
        f"Demand (this round): {rd['demand']} units",
        f"Incoming shipment (this round): {rd['incoming_shipment']} units",
        f"Cost so far: {rd['cumulative_cost']:.2f} EUR",
        "",
    ]
    if history:
        lines.append(f"Last {min(5, len(history))} rounds (oldest first):")
        for h in history[-5:]:
            lines.append(
                f"  Round {h['round']}: Demand={h['demand']}, Ordered={h['order']}, "
                f"Stock={h['inventory']}, Backlog={h['backlog']}, Pipeline={h['pipeline']}"
            )
        lines.append("")
    lines.append("How many units do you order? Write ORDER: <number>")
    return "\n".join(lines)


async def call_claude(api_key: str, system_prompt: str, user_message: str) -> tuple[int, str]:
    """Call Claude and return (order_quantity, full_reasoning)."""
    async with semaphore:
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body = {
            "model": "claude-haiku-4-5-20251001",
            "max_tokens": 2048,
            "temperature": 0.0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_message}],
        }
        async with httpx.AsyncClient(timeout=60) as client:
            try:
                resp = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers=headers,
                    json=body,
                )
                resp.raise_for_status()
                data = resp.json()
                text = data["content"][0]["text"]
                return parse_order(text), text
            except Exception as e:
                return 4, f"[AI Error: {e}] Defaulting to order 4."


def parse_order(text: str) -> int:
    """Extract the order quantity from the model's reply.

    Priority:
      1. `ORDER: <n>` (case-insensitive, anywhere in the text)
      2. `order <n>` / `order of <n>` / `ordering <n>` near the start
      3. Any standalone integer on the first line
      4. Default: 4 (safe baseline demand)
    """
    if not text:
        return 4
    m = re.search(r"ORDER\s*[:=]\s*(\d+)", text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    head = text[:400]
    m = re.search(r"order(?:ing)?(?:\s+of)?\s+(\d+)", head, re.IGNORECASE)
    if m:
        return int(m.group(1))
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    m = re.search(r"\b(\d+)\b", first_line)
    if m:
        return int(m.group(1))
    return 4
