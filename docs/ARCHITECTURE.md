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
| `beergame/usage.py` | Metering of AI calls: tokens and estimated cost per session and per server process, reservations, capacity check. |
| `beergame/access.py` | Who may do what: access code, owner tokens, player secrets, the sign-in rate limit, when the server key may be used. |
| `beergame/limits.py` | Validation of everything a browser sends: settings with bounds, names, instructions, orders; the size and count limits. |
| `beergame/views.py` | What each viewer gets: the full state for the instructor, a filtered state and filtered broadcasts for each student. |
| `beergame/api.py` | HTTP routes, the app lifespan, the body size limit and error responses. |
| `beergame/ws.py` | WebSocket clients per session, their sign-in message, and broadcasting through `views`. |
| `beergame/results.py`, `export.py`, `teams.py` | Summaries and the game archive, CSV export, team formation. |
| `static/` | The single-page front end (`index.html`, `js/`, `css/`) and the in-app guides. |

## Access and limits

### Who is who

- **Instructor.** If `BEERGAME_ACCESS_CODE` is set, every instructor route needs it in
  the `X-Access-Code` header (`POST /api/login` checks it for the sign-in screen). Ten
  wrong codes within 10 minutes from one address block further tries with a 429. The
  address is the peer, or the last `X-Forwarded-For` hop behind a proxy.
- **Owner token.** Creating a session returns an owner token once; the server stores
  only its SHA-256 hash. Every route that reads or changes the session as instructor
  needs it in `X-Owner-Token`. `GET /api/sessions` lists only the sessions whose tokens
  the browser sends in `X-Owner-Tokens` (comma separated). The browser keeps the tokens
  in `localStorage`, so a session is visible in the browser that created it.
- **Player secret.** Joining returns a player secret (hash stored). Every student action
  sends it in `X-Player-Secret`; the player id comes from the secret, never from the
  request body. Joining again under the same name works only with that secret.
- **WebSocket.** A browser cannot set headers on a WebSocket, so the first message is
  `{"owner_token", "access_code"}` or `{"player_secret"}`. The server checks the Origin
  against the Host, answers `{"type": "ready"}`, and closes with 4401 on bad credentials
  or 1008 for an unknown session.

### What a student sees

`views.state_for(viewer)` builds `/api/state` for each viewer. A student gets their own
player, their own team, and during play only their teammates' shipments in transit (no
stock, orders or costs of other seats, no other teams). After the game the student sees
their team in full and the other teams' costs. `views.message_for` filters every
broadcast the same way; message types not listed in `STUDENT_MESSAGES` (for example
settings) never reach students. Game metadata, AI usage and pause reasons are for the
instructor only.

### The API key

The key comes only from `ANTHROPIC_API_KEY` in the environment, and the server uses it
only when `BEERGAME_ACCESS_CODE` is set or `BEERGAME_LOCAL=1` (a machine of one's own).
A server with a key but no access code keeps AI off and says why, so a public
deployment never spends the key for anonymous visitors. For self-hosting,
`BEERGAME_ALLOW_UI_KEY=1` lets an instructor enter their own key at sign-in; it is held
in memory for their sessions only and never saved or returned. `BEERGAME_FAKE_AI=1`
needs no key. `GET /api/config` tells the front end whether AI is available and why
not; without AI the human mode still works and the AI mode is greyed out.

### Validation and limits

`limits.validate_settings` accepts only known settings, each with type and bounds
(rounds 1..`BEERGAME_MAX_ROUNDS`, lead time 1..4, costs 0..10 and so on); one bad value
rejects the whole update with a 422. Settings change only in the lobby. Names are at
most 40 characters without `<`, `>` or control characters; instructions at most
`BEERGAME_MAX_PROMPT_CHARS` per role; orders whole numbers 0..200 for the open week.
Request bodies over 64 KB get a 413. Counts: `BEERGAME_MAX_SESSIONS` (20),
`BEERGAME_MAX_PLAYERS` per session (60), `BEERGAME_MAX_GAMES_PER_SESSION` (5). Routes
that would wipe a running game answer 409. `/docs` and `/openapi.json` are off.

Errors come back as `{"error": "<sentence for the user>"}` with the status code.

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
Before an AI game begins, `game.begin_game` reserves its projected calls (weeks times
seats) with `UsageMeter.reserve`. The reservation fails with a message for the
instructor if the calls used plus all reservations would exceed `BEERGAME_MAX_AI_CALLS`
(default 5000 per process) or the projected cost would exceed the optional
`BEERGAME_AI_BUDGET_USD`. Each recorded call uses up one reserved call; the rest is
released when the game ends. The instructor sees calls, tokens and the estimated cost of
the session and what is left on the server (`views.ai_usage`).

Each game stores `game_meta`: game number, play mode, model, `agent_version`,
`prompt_version`, `max_output_tokens` and every team's instructions per role. The
archive keeps it, the instructor's `/api/state` returns it with the usage, students never
get it. The CSV has the columns Game, Controller, AI Fallback, Reasoning and Prompt.

## Tests

`.venv/bin/pytest -q`. The tests drive the app through its HTTP API with FastAPI's
`TestClient`. Every request the SDK sends goes through `httpx2` and lands in the
in-process fake in `tests/conftest.py`, so no test can reach the real API.
