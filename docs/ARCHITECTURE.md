# Architecture

A FastAPI server with a vanilla JavaScript front end. `python server.py` starts it.

## Modules

| File | Purpose |
|---|---|
| `server.py` | Entry point: runs `beergame.api.app` with uvicorn on `$PORT` (default 8000). |
| `beergame/config.py` | Roles, default settings, timing constants, `MAX_ORDER`, small helpers for environment variables. |
| `beergame/store.py` | Sessions in memory, the session bound to the current request or game task, JSON files in `sessions/`. |
| `beergame/engine.py` | Game mechanics for one team, week by week, and `seat_view`: what a seat sees when it decides. |
| `beergame/game.py` | The week loop for all teams, AI and human decisions, pause and resume, crash handling. |
| `beergame/prompts.py` | Prompt v2 for the AI agents and the answer schema. |
| `beergame/agents.py` | The Claude call per seat and week, error handling, the fake agent, `AgentRuntime`. |
| `beergame/usage.py` | Metering of AI calls: tokens and estimated cost per session and per server process, capacity check. |
| `beergame/api.py` | HTTP routes and the app lifespan. |
| `beergame/ws.py` | WebSocket clients per session and broadcasting. |
| `beergame/results.py`, `export.py`, `teams.py` | Summaries and the game archive, CSV export, team formation. |
| `static/` | The single-page front end (`index.html`, `js/`, `css/`) and the in-app guides. |

## A week

1. Every stage receives the shipment due this week.
2. The factory's finished production enters its shipping pipeline.
3. Every stage ships its customer's order plus backlog, as far as stock allows.
4. Every seat decides on the same post-shipping view (`engine.seat_view`).
5. Orders are placed and the week's costs are booked (`engine.place_orders`).

An order placed in week t arrives in week t+3 for every role. Each weekly record stores
the mechanics plus who decided: `controller` (`ai` or `human`), `reasoning`,
`ai_fallback` and `ai_error`.

## AI agents

### The request

One call to the Messages API per AI seat and week, through the official `anthropic`
Python SDK, pinned to `anthropic==2.20.0` in `requirements.txt`. The default model is
`claude-haiku-4-5-20251001` (`BEERGAME_MODEL` changes it).

How the request stays valid with this SDK and model (decided from the Claude API docs):

- SDK 2.x sends API version `2026-10-21`. On that version any `temperature`, `top_p` or
  `top_k` returns a 400 on every model, so the request sends none of them and the model
  samples at its default temperature (1.0). The first agent ran at temperature 0;
  keeping that would need an API-version override, which the SDK docs advise against.
  Agent v2 is a new agent version anyway, so its results are not pooled with v1.
- Claude Haiku 4.5 has no `effort` parameter and runs without extended thinking when
  `thinking` is omitted, so neither is sent. Text is read by content-block type, so a
  model that returns thinking blocks still parses.
- The answer `{"reasoning": str, "order": int}` comes through structured outputs
  (`output_config.format` with a JSON schema). The schema cannot bound integers, so the
  order is clamped to 0..200 in code. A `refusal` or `max_tokens` stop, or an answer that
  does not parse, counts as a failed call.
- `max_tokens` is `BEERGAME_MAX_OUTPUT_TOKENS` (default 700); the prompt asks for at
  most about 120 words of reasoning.

### Prompt v2

`beergame/prompts.py`. Role-specific system prompt: the chain, the role's customer and
supplier, the week's steps, the 3-week delay (1 week until the supplier ships plus 2
weeks in transit; for the factory 1 week of production plus 2 weeks in transit, always
in full, unlimited capacity), costs in $ with the backlog-to-holding ratio computed from
the settings, the team objective, and the game length only if the setting
`show_total_weeks` is on. Student (or instructor) instructions go between
`<instructions>` tags as data; without instructions the agent gets the default
objective (minimize the total cost of the whole team). The weekly message has the same
numbers a human sees in that seat and the last 5 weeks. Only the Retailer is told
customer demand. Changing the text means raising `PROMPT_VERSION`.

### Errors

The SDK retries transient errors (3 retries with backoff): 429 without a spend-limit
code, 5xx, 529, timeouts and connection errors. What still fails is sorted by status and
SDK error class, never by message text (`agents.failure_kind`):

- Fatal (401, 402 billing, 403, the spend-limit 429s, other 4xx such as an unknown model):
  `AgentUnavailableError`. The game loop pauses the session (`state["pause"]`,
  broadcast `game_paused`), the instructor sees a banner with the reason and a Resume
  button (`POST /api/resume`), and after Resume only the failed seats are asked again.
  The week's shipments are already done and its orders not yet placed, so nothing is
  lost or counted twice.
- Anything else, after retries: that seat orders its incoming order of the week, and the
  record gets `ai_fallback=true` and `ai_error` (for example `overloaded`). The
  instructor's leaderboard and session overview show a badge.

Failures are logged with the request id, never with the key. If the week loop itself
crashes, the game ends, the weeks played are kept, and the instructor is told.

### Fake agent

`BEERGAME_FAKE_AI=1` replaces Claude with a deterministic agent that orders the
incoming order of the week and makes no network call. AI games then run without a key,
for tests and local demos. It is never on by default.

### Runtime, metering and records

`AgentRuntime` holds the SDK client, a semaphore (at most 20 calls at once) and the
`UsageMeter`. It is created in the app lifespan, so the semaphore belongs to the running
event loop. `usage.UsageMeter` counts calls and tokens (from each response's `usage`)
per session and for the process, and estimates cost from `BEERGAME_PRICE_IN_PER_MTOK`
(default 1) and `BEERGAME_PRICE_OUT_PER_MTOK` (default 5) US dollars per million tokens.
`check_capacity(projected_calls)` compares a planned game with `BEERGAME_MAX_AI_CALLS`
(default 5000 per process) and the optional `BEERGAME_AI_BUDGET_USD`.

Each game stores `game_meta`: game number, play mode, model, `agent_version`,
`prompt_version`, `max_output_tokens` and every team's instructions per role. The
archive keeps it, the instructor's `/api/state` returns it with the usage, students never
get it. The CSV has the columns Game, Controller, AI Fallback, Reasoning and Prompt.

## Tests

`.venv/bin/pytest -q`. The tests drive the app through its HTTP API with FastAPI's
`TestClient`. Every request the SDK sends goes through `httpx2` and lands in the
in-process fake in `tests/conftest.py`, so no test can reach the real API.
