#!/usr/bin/env python3
"""One real AI decision through the Beer Game app's own code path. At most ONE request.

Run it from the repository folder, with your key set in your own shell (it reads only
ANTHROPIC_API_KEY from the environment, never a file, and never prints it):

    export ANTHROPIC_API_KEY=...
    .venv/bin/python scripts/real_key_smoke.py

Optional: a role as the argument (Retailer, Wholesaler, Distributor, Factory; default
Retailer). BEERGAME_MODEL and BEERGAME_MAX_OUTPUT_TOKENS apply as in a game.

What it does:
- builds the week-1 view of one seat with the app's engine (default settings),
- calls the app's AgentRuntime.decide (same prompt, model, max_tokens, structured output,
  client, middleware and error handling as in a game),
- with the SDK retries switched off (agents.MAX_RETRIES = 0), the server limit set to one
  call (BEERGAME_MAX_AI_CALLS=1) and a guard on the HTTP transport that refuses a second
  request, so it sends exactly one request (a Claude Haiku 5.5 call costs well under 1 cent),
- prints the order, the reasoning, stop_reason, request id and token usage.

Exit code: 0 an AI decision, 1 a fallback (the game would use the incoming order),
2 a fatal error (the game would pause), 3 not run.
"""

import asyncio
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    repo = REPO
    role = sys.argv[1] if len(sys.argv) > 1 else "Retailer"
    if not os.path.isfile(os.path.join(repo, "beergame", "agents.py")):
        print(f"Not the Beer Game repo: {repo}")
        return 3
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        print("ANTHROPIC_API_KEY is not set in this shell. Nothing was sent.")
        return 3
    if os.environ.pop("BEERGAME_FAKE_AI", None):
        print("Note: BEERGAME_FAKE_AI was set; ignored for this run (a real call is the point).")
    os.environ["BEERGAME_MAX_AI_CALLS"] = "1"     # the app's own limit: one call
    sys.path.insert(0, repo)

    import anthropic
    import httpx2
    from beergame import agents, engine
    from beergame.agents import AgentRuntime, AgentUnavailableError, Seat
    from beergame.config import ROLES, default_settings

    if role not in ROLES:
        print(f"Unknown role {role!r}; use one of {ROLES}.")
        return 3

    # Guard 1: no SDK retries for this run. Guard 2: the transport refuses a second request.
    agents.MAX_RETRIES = 0
    sent = {"n": 0}
    original_send = httpx2.AsyncHTTPTransport.handle_async_request

    async def at_most_one(self, request):
        sent["n"] += 1
        if sent["n"] > 1:
            raise RuntimeError("smoke test guard: a second request was refused")
        return await original_send(self, request)

    httpx2.AsyncHTTPTransport.handle_async_request = at_most_one

    # The week-1 view of one seat, built by the app's engine like play_week does.
    settings = default_settings()
    demand = engine.generate_demand_sequence(settings)[0]
    team_state = engine.new_team_state(settings)
    demands = engine.stage_demands(demand, {r: [] for r in ROLES}, settings)
    incoming, _ = engine.start_week(team_state, demands)
    view = engine.seat_view(team_state, role, 1, demands, incoming, settings)
    seat = Seat(view=view, history=[], instructions="", settings=settings)

    runtime = AgentRuntime.from_env(api_key=key)
    del key
    client = runtime._client
    captured = {}
    messages = client.messages
    original_create = messages.create

    async def create_and_keep(**params):
        captured["params"] = params
        response = await original_create(**params)
        captured["response"] = response
        return response

    messages.create = create_and_keep

    print(f"anthropic SDK {anthropic.__version__}, API version {anthropic._constants.ANTHROPIC_API_VERSION}")
    print(f"base URL {client.base_url}   (should be https://api.anthropic.com/ unless you set ANTHROPIC_BASE_URL)")
    print(f"model {runtime.model}, max_tokens {runtime.max_output_tokens}, max_retries {client.max_retries}")
    print(f"seat {role}, week 1, incoming order {view['incoming_order']}")
    print("sending one request ...")

    async def run():
        try:
            return await runtime.decide(seat, "smoke-test")
        finally:
            await runtime.aclose()

    code = 0
    try:
        decision = asyncio.run(run())
    except AgentUnavailableError as error:
        print(f"FATAL (the game would pause): kind={error.kind}, request_id={error.request_id}")
        print(f"  {error.detail}")
        code = 2
        decision = None

    response = captured.get("response")
    params = captured.get("params", {})
    if params:
        sent_keys = sorted(k for k in params if k not in ("system", "messages"))
        print(f"request fields: {sent_keys} (no temperature/top_p/top_k expected)")
    if response is not None:
        usage = response.usage
        print(f"request_id   {response._request_id}")
        print(f"model        {response.model}")
        print(f"stop_reason  {response.stop_reason}")
        print(f"usage        input_tokens={usage.input_tokens}, output_tokens={usage.output_tokens}, "
              f"cache_read={getattr(usage, 'cache_read_input_tokens', None)}, "
              f"cache_write={getattr(usage, 'cache_creation_input_tokens', None)}")
    if decision is not None:
        print(f"order        {decision.order}")
        print(f"reasoning    {decision.reasoning}")
        print(f"ai_fallback  {decision.ai_fallback}  ai_error={decision.ai_error}")
        if decision.ai_fallback:
            code = 1
    report = runtime.meter.session_report("smoke-test")
    print(f"metered      calls={report['calls']}, estimated cost ${report['estimated_cost_usd']:.4f}")
    print(f"HTTP requests sent: {sent['n']}")
    return code


if __name__ == "__main__":
    sys.exit(main())
