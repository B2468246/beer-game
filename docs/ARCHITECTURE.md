# Architecture

A FastAPI server with a vanilla JavaScript front end. `python server.py` starts it.
Everything a session holds lives in the memory of one server process and is saved as
a JSON file per session.

## Play modes

The setting `play_mode` picks one of three modes. All of them run on the same engine
and the same week loop; they differ only in who decides each seat's order.

| `play_mode` | Shown as | Who decides |
|---|---|---|
| `human` | Humans | A student in every seat, through the order form. |
| `ai` | AI agents | An AI agent in every seat. Each student writes the instructions for the agents of their own roles in a design phase before the game. |
| `mixed` | Humans + AI agents | Students in the roles the instructor ticks (`human_roles`, 1 to 3, default the Retailer), AI agents in every other role. Every AI agent gets the instructor's `ai_instructions` (prefilled with the default objective). With `show_ai_roles` off, players see only role names for their teammates until the game is over. There is no design phase. |

## Modules

| File | Purpose |
|---|---|
| `server.py` | Entry point: prints the instructor and student addresses and runs `beergame.api.app` with uvicorn on `$PORT` (default 8000). |
| `beergame/config.py` | Roles, default settings, timing constants, `MAX_ORDER`, the sessions folder, small helpers for environment variables. |
| `beergame/store.py` | Sessions in memory, the session bound to the current request or game task, JSON files in `sessions/`. |
| `beergame/engine.py` | Game mechanics for one team, week by week: `start_week`, `seat_view` (what a seat sees when it decides), `place_orders`, and the bullwhip ratio. No I/O. |
| `beergame/game.py` | One week loop for every mode: each seat's order comes from its controller (human or AI); warm-up weeks, the instructor's controls (pause, resume, advance now, end), the loop's task per session, crash handling. |
| `beergame/prompts.py` | Prompt v3 for the AI agents and the answer schema. |
| `beergame/agents.py` | The Claude call per seat and week, error handling, the fake agent, `AgentRuntime`. |
| `beergame/usage.py` | Metering of AI calls: tokens and estimated cost per session and per server process, reservations, capacity check. |
| `beergame/access.py` | Who may do what: access code, owner tokens, player secrets, the sign-in rate limit, when the server key may be used. |
| `beergame/limits.py` | Validation of everything a browser sends: settings with bounds, names, instructions, orders; the size and count limits. |
| `beergame/views.py` | What each viewer gets: the full state for the instructor, a filtered state and filtered broadcasts for each student. |
| `beergame/api.py` | HTTP routes, the app lifespan, the body size limit and error responses. |
| `beergame/ws.py` | WebSocket clients per session, their sign-in message, and broadcasting through `views`. |
| `beergame/results.py` | Team summaries per game (cost and bullwhip per role), standings of players across games, prizes, the game archive. |
| `beergame/export.py` | CSV export of every game of the session, with the same figures as the order form. |
| `beergame/teams.py` | Team sizes and roles (teams of four or three with neighboring roles; in the mixed mode one student per human role, the last team possibly short) and who decides each seat (`seat_controllers`). |
| `beergame/guide.py` | The students' guide, written from the session's settings and play mode (`student_guide`). |
| `static/` | The single-page front end (`index.html`, `js/`, `css/`). Classic scripts with global functions; every user or AI string is inserted as text or escaped. |
| `tests/` | Tests through the HTTP API and of the engine, prompts, agents and docs. |
| `scripts/run-local.sh` | Local run: creates `.venv`, installs the requirements, loads `.env`, sets `BEERGAME_LOCAL=1`, starts `server.py`. |
| `render.yaml` | Render Blueprint: build and start command, health check, environment variables. |
| `requirements.txt`, `requirements-dev.txt` | Pinned runtime dependencies; test dependencies on top. |
| `.env.example` | Every environment variable with its default and a one-line explanation. |

## Settings

`config.default_settings()` gives a new session the classroom defaults: 36 weeks per
game, 3 games, the number of weeks hidden from players and agents (`show_total_weeks`),
no warm-up weeks, a shipping delay of 2 weeks, a starting flow of 4 units in every
shipping and production slot, 12 units in stock, $0.50 holding and $1.00 backlog cost
per unit and week, the classic step demand (4 until week 4, then 8), and no individual
prizes. `demand_type: "normal"` draws customer demand from a normal distribution with
`demand_mean`, `demand_std` and `demand_seed` (rounded, never below 0); the same seed
gives the same demand in every game. For the mixed mode: `human_roles` (`["Retailer"]`;
1 to 3 distinct roles, stored in chain order), `show_ai_roles` (on) and
`ai_instructions` (the default objective; at most `BEERGAME_MAX_PROMPT_CHARS`).
A new session starts in the AI agents mode, or in the human mode when no AI is
available.

## A week

`engine.py` plays one team; `game.play_week` runs every team through the same steps.

1. Every stage receives the shipment due this week (`receive_shipments`).
2. Every stage ships its customer's order plus backlog, as far as stock allows
   (`ship_downstream`).
3. Every seat decides on the same post-shipping view (`seat_view`, see below). A human
   sees it in the order form, an AI agent gets it in its weekly message.
4. Orders are placed and the week's costs are booked (`place_orders`).
5. The Factory's order of this week starts production; last week's batch enters its
   shipping pipeline (`finish_production`).

An order placed in week t arrives in week t+3 for every role: 1 week until the supplier
ships, then `lead_time` (2) weeks in transit; the Factory's order spends
`FACTORY_PRODUCTION_WEEKS` (1) in production and then 2 weeks in transit, always in
full. Shipping is constrained: a supplier ships only what it has, and the rest of its
customer's order stays as backlog. `tests/test_mechanics.py` pins the demand step, the
t+3 arrival for every role and the recorded per-role costs of a fixed 36-week order
table.

Each seat's order comes from its controller (`team["controllers"]`, set when the game
begins by `teams.seat_controllers(team, settings)`: every seat human in the human mode,
every seat AI in the AI mode, and in the mixed mode human exactly where the team has a
student). In the first `warm_up_weeks` every order is fixed at the starting flow and
nobody is asked. AI seats are asked in parallel; human seats get an order form through
`state["open_week"]` (`order_request` broadcast, `POST /api/submit-order`). All teams
play the same week; the week closes when every human order is in, when the instructor
presses Advance now, or after `HUMAN_ORDER_TIMEOUT_SECONDS` (300; the clock stops while
the game is paused). A missing human order repeats that player's last order (in week 1
the initial order slip) and is recorded with `auto_order=true`.

Each weekly record stores the decision-time figures (`demand`, `incoming_shipment`,
`shipped`, `inventory`, `backlog`, `pipeline` = in transit, `in_production`,
`outstanding` = on order before this week's order, `inventory_position`), the `order`,
`cost` and `cumulative_cost`, plus who decided: `controller` (`ai`, `human` or
`warm_up`), `auto_order`, `reasoning`, `ai_fallback` and `ai_error`. The CSV export uses
the same labels as the order form.

## Information model

### What a seat sees when it decides

`engine.seat_view` is the one view for humans and agents: the shipment received this
week, the incoming order (customer demand for the Retailer, the downstream stage's
order for the others), on hand, backlog, in transit, on order (Factory: in production),
inventory position and cost so far, plus `in_transit_by_week`, the loads of the trucks
on the road to the seat (next week's first). A student sees those loads on the board;
the agent's message lists them (not for the Factory, whose own road the board does not
draw). The agent's message shows its last 5 weeks (`prompts.HISTORY_WEEKS`), a
student's history table every week; that is the one difference. "On order" is what the supplier still owes
(Sterman's supply line): each stage except the Factory starts with an order slip of
one week's flow, which the supplier always ships in week 1, so on order equals the
supplier's backlog toward the stage. Inventory position is on hand + in transit + on
order − backlog. These figures are for display and decisions only; they never change
shipments or costs (pinned in `tests/test_engine.py`). `tests/test_information.py`
checks, for every seat and week, that the message an agent receives equals the one
built from a human's order form in the same position, and `tests/test_parity.py` that
every figure of the order form (`seatFields` in `static/js/core.js`) is in the message.

### What each browser receives

`views.state_for(viewer)` builds `/api/state` for each viewer. The instructor gets the
whole session. A student gets their own player, their own team, and during play only
the trucks on their teammates' roads, without loads (`pipeline_detail` of `null`s; no
stock, orders or costs of other seats, no other teams). After the game the student sees their team in full, the other teams'
costs, the standings and the prizes. Students get only the settings in
`views.STUDENT_SETTINGS`: no demand pattern, and the number of weeks only when
`show_total_weeks` is on. Only the Retailer's records and order form carry customer
demand; the bullwhip ratios appear after the game. An open order form comes back on
reload (`open_orders`, with the order already submitted).

In the mixed mode a student's team overview (`controllers`) and team summary
(`controller` per seat, the name "AI agent" for an AI seat) say who plays each seat.
With `show_ai_roles` off (`views.partners_hidden`), a student's team overview lists
only their own seats and the other seats carry only their role names (no name, no
controller, members only the student), until the game is over; then the results show
who played each seat. The counts of orders in and expected (`order_submitted`, the
answer to `POST /api/submit-order`) are left out for students then, since they would
tell how many students play (`views.order_counts`).

`views.message_for` filters every broadcast the same way. It is deny-by-default:
message types not listed in `STUDENT_MESSAGES` (for example settings or `live_status`)
never reach students. Game metadata, AI usage and pause reasons are for the instructor
only.

### The students' guide

`guide.student_guide(settings)` writes the rules for the live settings: the chain and
who plays it in the play mode, the steps of a week, the delays (the same sentences
`prompts.delay_text` gives the agents), the start, the figures of the order form, who
sees what, the costs (`prompts.cost_text`), the horizon only when it is shown, and how
orders or instructions are given. It holds no strategy advice; a short neutral note on
the bullwhip effect comes only with the results. `/api/state` carries it as `guide` for
students and the instructor; the browser shows it before a student's first design or
playing screen (once per tab, session and play mode), from the "How the game works"
button, and to the instructor as a preview in the lobby. The text is plain: the browser
sets it with `textContent`.

## Game flow

Phases: `lobby` (players join) → `designing` (teams formed; in AI mode students write
instructions) → `playing` → `finished`. Only the instructor moves a session on:

| Route | Allowed in | Does |
|---|---|---|
| `POST /api/start` | lobby | Forms teams. AI mode opens the design phase; the human and mixed modes begin at once. If that begin is refused, the session goes back to the lobby. |
| `POST /api/begin` | designing | Begins the game whenever the instructor chooses. A player who has not locked in plays with the instructions they locked in last time, or the default objective. |
| `POST /api/pause`, `/api/resume` | playing | No week closes while paused; players may still submit. Resume also ends a pause caused by an AI error. |
| `POST /api/advance` | playing, a human week open | Closes the week now; missing orders become automatic orders. |
| `POST /api/end` | playing | Cancels the week loop; the weeks played so far are the result (`game_meta.end = "ended"`, `current_round` = weeks played). |
| `POST /api/restart` | finished | Play again with the same teams: archives the game, keeps each player's instructions to edit, opens the design phase (AI mode) or begins at once. In every mode the limits of a start (games left, AI calls and budget) are checked before anything changes, so a refusal keeps the results and, in the AI mode, comes before the students rewrite their instructions; Begin checks them again. A begin refused right after Play again (no design phase) goes back to the lobby. |
| `POST /api/new-game` | designing, finished | Archives the game and goes back to the lobby; teams are formed again. The design screen offers it as "Back to lobby", next to Export CSV. |
| `POST /api/kick-all` | not while playing | Removes every player and every game. The removed games still count against `total_games` (`state["games_cleared"]`). |

The week loop of a session runs as one task kept in `game.running_games`; `begin_game`
refuses while it runs. At shutdown the app first stops every loop
(`game.stop_all_loops`), then closes the AI runtime. Routes that reset a session refuse while a game is playing and
otherwise first stop a loop that is still announcing its results (`game.stop_loop`:
wait a few seconds, then cancel). Waiting steps (paused, collecting orders) wait on one
event per session and check their condition again whenever something changes
(`game.wake`). If the loop crashes, the game ends with the weeks played and
`game_error`; the instructor sees it on the results screen. A game cut off by a server
restart ends the same way when the session is loaded again
(`game_meta.end = "server_restart"`). A finished game's `current_round` is the number
of weeks played, never a week that was cut off before its orders were placed.

**Live panel.** During play the instructor gets `live_status` messages (and `live` in
`/api/state`): every seat of every team, whether each human seat of the open week has
ordered, the orders in and expected, and the seconds until the week closes on its own.
Students never get this message.

**Reload and reconnect.** A student's browser keeps the player secret per session and
rejoins with it after a reload; `/api/state` carries the open order form
(`open_orders`). The instructor's tab remembers the open session and opens it again. On
every WebSocket (re)connection the server sends `ready` and the browser loads the full
state, so nothing sent while it was away is lost. A socket closed on purpose (leaving a
session) does not reconnect; a lost one reconnects with growing delays (2 to 15 s).

**Teams.** `teams.team_sizes(n)` makes as few teams as possible with at most four
players each, sizes as even as possible: 9 players give 3, 3, 3 and 13 give 4, 3, 3, 3.
A team of two happens only with 2 or 5 players. In a team of fewer than four, each
player covers a block of neighboring roles (for example Retailer and Wholesaler); one
player alone plays all four roles. In the mixed mode, `team_sizes(n, human_roles)` puts
one student per human role in each team (5 students with two human roles give 2, 2, 1);
each student plays exactly one role, and `role_map` holds only the roles with a student.
A short last team fills the first human roles in chain order; its other human roles are
AI seats as well. The lobby shows the teams a start would form
(`teams.team_plan_note`, updated with every player and setting change), including the
AI roles and the short team, and a player with more than one role is told why.

## Results

- **Ranking per game:** teams by total team cost, the cheapest first; equal costs
  share a rank (1, 1, 3; `rankNumbers` in `static/js/core.js`).
- **Bullwhip:** for each stage, the variance of its orders divided by the variance of
  customer demand over the game (population variances; `engine.bullwhip`). It is `null`
  ("n/a") when customer demand did not vary.
- **Standings across games:** in every finished game, each team's cost is divided by
  the average team cost of that game (`results.relative_team_costs`; a game of one
  team gives 1.0). A player's `relative_cost` is the mean of these values over the
  games they played, and players are ranked by it, lowest first, with a shared `rank`
  for values equal to 4 decimals (`results.player_standings`). Every comparison is
  thus over the same weeks: weekly costs rise over a game, so cost per week would
  favour players who only played a game ended early. The standings follow players
  even when teams are formed again; `games`, `weeks` and `total_cost` are for
  information. The page shows `relative_cost` as "12% below average", "5% above
  average" or "average" (`relativeCostText` in `static/js/core.js`). They are shown
  from the second game on.
- **Games without weeks:** a game ended before its first week is not archived, gets no
  prizes, and counts neither in the standings nor against `total_games`.
- **Prizes:** the winning team of the game; with the setting `individual_prizes` and at
  least two teams also the cheapest stage per role (`results.compute_prizes`). Teams
  with the same lowest cost share the win (`best_teams`), as they share rank 1, and
  stages with the same lowest cost of a role share its prize (`best_per_role` holds a
  list per role); the page shows each of them.
- **AI seats:** in the team summaries every seat carries its `controller` (`human` or
  `ai`); a seat without a player (mixed mode) has `player_id` null and the name
  "AI agent". AI seats are not players: they are not in the standings, are not listed
  among the winning team's players and win no individual prize.

## Access

### Who is who

- **Instructor.** If `BEERGAME_ACCESS_CODE` is set, every instructor route needs it in
  the `X-Access-Code` header (`POST /api/login` checks it for the sign-in screen). Ten
  wrong codes within 10 minutes from one client block further tries with a 429. A
  request with a valid owner token counts as the client `owner:<token hash>`, any
  other request as its address, so ten guesses from a shared classroom address do not
  lock out the instructor of a running game (`access.owner_client`). The routes
  without a session (`POST /api/login`, `GET` and `POST /api/sessions`) take the first
  valid token of `X-Owner-Tokens`, where the browser sends the tokens it keeps, so an
  instructor whose browser has a session can also sign in again (a new tab) and create
  sessions (`api.instructor_access`). These tokens are read before the access code is
  checked, so the server reads at most `max_owner_tokens` of them (twice
  `BEERGAME_MAX_SESSIONS`, sent to the page in `/api/config`), skips any longer than
  64 characters and hashes each once (`api.owned_sessions`); the browser sends its
  newest first and no more. A forged token is no valid token and counts as
  the address; a browser without any session behind a blocked address waits until the
  block ends. The address is
  the peer; the last `X-Forwarded-For` hop is used only behind a trusted proxy
  (`BEERGAME_TRUST_PROXY=1`, or the `RENDER` variable Render sets), since any client
  can send the header. The counter forgets clients beyond 10,000.
- **Owner token.** Creating a session returns an owner token once; the server stores
  only its SHA-256 hash. Every route that reads or changes the session as instructor
  needs it in `X-Owner-Token`. `GET /api/sessions` lists only the sessions whose tokens
  the browser sends in `X-Owner-Tokens` (comma separated). The browser keeps the tokens
  in `localStorage`, so a session is visible in the browser that created it. The list
  also says how many of the tokens sent the server read (`max_owner_tokens`, which a
  restart with a lower session cap can lower while a tab is open). After each list the
  browser forgets the tokens among those read whose sessions the server no longer has;
  tokens it did not send or the server did not read are kept.
- **Player secret.** Joining returns a player secret (hash stored). Every student action
  sends it in `X-Player-Secret`; the player id comes from the secret, never from the
  request body. Joining again under the same name works only with that secret.
- **WebSocket.** A browser cannot set headers on a WebSocket, so the first message is
  `{"owner_token", "access_code"}` or `{"player_secret"}`. The server checks the Origin
  against the Host, answers `{"type": "ready"}`, and closes with 4401 on bad credentials
  (with the reason, for example a refused access code) or 1008 for an unknown session.
  Messages are at most 16 KiB (`ws.MAX_MESSAGE_BYTES`, passed to uvicorn as
  `ws_max_size`); a binary, oversized or late first message is refused, and anything
  the browser sends later is ignored.
- **Headers.** Every response carries `X-Frame-Options: DENY`,
  `Content-Security-Policy: frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`
  and `Referrer-Policy: same-origin`. A script CSP would first need the inline event
  handlers of the page removed.

### Routes

The session is named by `?session_id=`. "Owner" means the access code (if one is set)
plus the session's owner token.

| Route | Who | Does |
|---|---|---|
| `GET /`, `/static/...` | anyone | The page. |
| `GET /healthz` | anyone | `{"ok": true}` for the hosting platform's health check. |
| `GET /api/config` | anyone | Whether an access code is needed, whether AI is available (and why not), the limits for the forms and how many owner tokens the server reads. |
| `POST /api/login` | access code | Checks the code. |
| `GET /api/sessions`, `POST /api/sessions` | access code | The sessions this browser owns and how many of its tokens were read; create a session (returns its owner token once). |
| `DELETE /api/sessions/{id}` | owner | Deletes a session, not while a game runs. |
| `POST /api/api-key` | owner, only with `BEERGAME_ALLOW_UI_KEY=1` | The session's own key, in memory. |
| `POST /api/settings` | owner | Changes settings, in the lobby only. |
| `GET /api/join-info`, `POST /api/join` | anyone with the join link | Whether the lobby is open; join (returns the player secret once). |
| `POST /api/lock-in`, `/api/unlock`, `/api/ready` | player | The design phase. |
| `POST /api/submit-order` | player | The order of one of the player's own seats for the open week. |
| The routes under "Game flow" | owner | Start, begin, pause, resume, advance, end, play again, new game, remove all players. |
| `GET /api/export-csv` | owner | Every game of the session as CSV. |
| `GET /api/state` | owner or player | The whole session, or the student's filtered view. |
| `WS /ws` | owner or player (first message) | Broadcasts, filtered per viewer. |

### The API key

The key comes only from `ANTHROPIC_API_KEY` in the environment, and the server uses it
only when `BEERGAME_ACCESS_CODE` is set or `BEERGAME_LOCAL=1` (a machine of one's own).
A server with a key but no access code keeps AI off and says why, so a public
deployment never spends the key for anonymous visitors. For self-hosting,
`BEERGAME_ALLOW_UI_KEY=1` lets an instructor enter their own key at sign-in; it is held
in memory for their sessions only and never saved or returned. `BEERGAME_FAKE_AI=1`
needs no key. A local run whose key needs no access code listens on 127.0.0.1 only
(`server.bind_host`; `BEERGAME_HOST` overrides it), so nobody else on the network can
spend the key. `GET /api/config` tells the front end whether AI is available and why
not; without AI the human mode still works and the two modes with AI agents are greyed
out.

### Validation and limits

`limits.validate_settings` accepts only known settings, each with type and bounds
(rounds 1..`BEERGAME_MAX_ROUNDS`, lead time 1..4, costs 0..10 and so on); one bad value
rejects the whole update with a 422. `limits.check_settings_together` checks the
settings as they would be after the update: `warm_up_weeks` must be fewer than
`rounds`. Settings change only in the lobby. Names are at
most 40 characters without `<`, `>` or control characters; instructions at most
`BEERGAME_MAX_PROMPT_CHARS` per role; orders whole numbers 0..200 for the open week.
Request bodies over 64 KB get a 413, bodies without a Content-Length a 411. Counts:
`BEERGAME_MAX_SESSIONS` (20), `BEERGAME_MAX_PLAYERS` per session (60),
`BEERGAME_MAX_GAMES_PER_SESSION` (5). Routes that would wipe a running game answer 409.
`/docs`, `/redoc` and `/openapi.json` are off.

Errors come back as `{"error": "<sentence for the user>"}` with the status code.

## AI agents

### The request

One call to the Messages API per AI seat and week, through the official `anthropic`
Python SDK, pinned to `anthropic==2.20.0` in `requirements.txt`. The default model is
`claude-haiku-5-5` (`BEERGAME_MODEL` changes it). `agents.MODEL_PROFILES` holds the
defaults that depend on the model (effort, output cap, prices), matched by prefix.

How the request stays valid with this SDK and model (decided from the Claude API docs):

- SDK 2.x sends API version `2026-10-21`. On that version any `temperature`, `top_p` or
  `top_k` returns a 400 on every model, so the request sends none of them and the model
  samples at its default temperature (1.0). The first agent ran at temperature 0;
  keeping that would need an API-version override, which the SDK docs advise against.
  Agent v2 is a new agent version anyway, so its results are not pooled with v1.
- Claude Haiku 5.5 runs adaptive thinking by default, and thinking counts toward
  `max_tokens`. `thinking` is left unset and `output_config.effort` is `medium`, the
  model's default, set explicitly so the agent stays the same if the default changes
  (`BEERGAME_EFFORT` changes it), with a `max_tokens` of 4000 that leaves room for the
  thinking. Text is read by content-block
  type, so leading thinking blocks parse. Claude Haiku 4.5 has no `effort` parameter,
  so none is sent for it, and it keeps its cap of 700.
- The answer `{"reasoning": str, "order": int}` comes through structured outputs
  (`output_config.format` with a JSON schema). The schema cannot bound integers, so the
  order is clamped to 0..200 in code. A `refusal` or `max_tokens` stop, or an answer that
  does not parse, counts as a failed call.
- `max_tokens` is `BEERGAME_MAX_OUTPUT_TOKENS` (default 4000, Claude Haiku 4.5: 700); the prompt asks for at
  most about 120 words of reasoning.

### Prompt v3

`beergame/prompts.py`. Role-specific system prompt: the chain, the role's customer and
supplier, the week's steps, the 3-week delay (1 week until the supplier ships plus 2
weeks in transit; for the factory 1 week of production plus 2 weeks in transit, always
in full, unlimited capacity), costs in $ with the backlog-to-holding ratio computed from
the settings, the team objective, and the game length only if the setting
`show_total_weeks` is on. Student (or instructor) instructions go between
`<instructions>` tags as data; without instructions the agent gets the default
objective (minimize the total cost of the whole team). The weekly message has every
figure of a human's order form in that seat (the Factory's in transit and in production
apart), the loads of the trucks on the road to the seat (not for the Factory) and the
last 5 weeks. Only the Retailer is told customer demand. Changing the text means
raising `PROMPT_VERSION` (v3 since the trucks' loads and the Factory's two figures).

### Errors

The SDK retries transient errors (3 retries with backoff): error answers 408, 409,
429, 5xx and 529, and connection failures before the request left this server (connect
errors and timeouts, a full connection pool). It retries a spend-limit 429 too unless
the answer carries `x-should-retry: false`, which only delays the pause below; none of
these attempts is billed. A timeout or a connection lost after the
request was sent (a read timeout, a dropped connection) may still be billed, so the SDK
middleware `agents.no_retry_once_sent` raises it as `SentWithoutAnswer`, which the SDK
does not retry: one call sends at most one request that may be billed, and that is the
one the meter books at its worst case. What still fails is sorted by status and
SDK error class, never by message text (`agents.failure_kind`):

- Fatal (401, 402 billing, 403, the spend-limit 429s, other 4xx such as an unknown model):
  `AgentUnavailableError`. The game loop pauses the session (`state["pause"]`,
  broadcast `game_paused`), the instructor sees a banner with the reason and a Resume
  button (`POST /api/resume`), and after Resume only the failed seats are asked again.
  If the instructor had paused already, the AI reason replaces theirs (the pause keeps
  its start).
  The week's shipments are already done and its orders not yet placed, so nothing is
  lost or counted twice.
- Anything else, after retries: that seat orders its incoming order of the week, and the
  record gets `ai_fallback=true` and `ai_error` (for example `overloaded`). The
  instructor's leaderboard and session overview show a badge. A 200 answer that is not
  a Message (a proxy's or block page, a gateway's own JSON; the SDK does not validate
  answers) is such a failure too, `unexpected_response` (`agents.answer_tokens`).

Failures are logged with the request id, never with the key. If the week loop itself
crashes, the game ends, the weeks played are kept, and the instructor is told.

### Fake agent

`BEERGAME_FAKE_AI=1` replaces Claude with a deterministic agent that orders the
incoming order of the week and makes no network call. Its reasoning reads "Demo agent:
ordered the incoming order of N units." (students see it). AI games then run without a key,
for tests and local demos. It is never on by default.

### Runtime, metering and records

`AgentRuntime` holds the SDK client, a semaphore (at most 20 calls at once) and the
`UsageMeter`. It is created in the app lifespan, so the semaphore belongs to the running
event loop. `usage.UsageMeter` counts calls and tokens (from each response's `usage`)
per session and for the process, and estimates cost from the model's list prices
(Claude Haiku 5.5: 0.10 and 0.50 US dollars per million input and output tokens;
Claude Haiku 4.5: 1 and 5), which `BEERGAME_PRICE_IN_PER_MTOK` and
`BEERGAME_PRICE_OUT_PER_MTOK` override.
Before a game with AI seats begins, `game.begin_game` reserves its projected calls (AI
seats of all teams times the weeks after warm-up, `game.projected_ai_calls`) with
`UsageMeter.reserve`; in the mixed mode only the AI seats count, including those of a
short last team. `POST /api/start` checks the same number for the teams a start would
form. The reservation fails with a message for the instructor if the calls used plus all
reservations would exceed `BEERGAME_MAX_AI_CALLS` (default 5000 per process) or the
projected cost (average input of the answered calls, the full output cap) would exceed the optional
`BEERGAME_AI_BUDGET_USD`. The rest of the reservation is released when the game ends,
before the results are broadcast (`game_finished` carries the fresh `ai_usage`).

A call counts when it is sent (`UsageMeter.start_call`, inside the semaphore) and uses
up one reserved call; the SDK's retries belong to that one call (they are error answers
or requests that never left, none of them billed). An answer adds its
tokens (`finish_call`). An error answer (`anthropic.APIStatusError`) was not billed: the
call is taken back and returns to the reservation (`refund_call`), so a game paused by
a rejected key can resume. So is a call whose last attempt never left this server (an
`APIConnectionError` caused by a connect error or timeout, such as a refused connection
or a DNS failure): an earlier attempt that may have reached the API would have ended
the call as `SentWithoutAnswer`. A call cut off by End game or a shutdown, and a call that
got no answer (a timeout or connection error, a 200 answer that is not a Message), may
still be billed: it stays counted
with the average input and the full output cap (`cut_off_call`). The average input
comes from the answered calls only (`UsageMeter.answered`), so calls still waiting for
their answer and these worst-case bookings do not lower it; before the first answer it
is 1,500 tokens (`DEFAULT_INPUT_TOKENS_PER_CALL`). Until it ends, a call is in flight
(`UsageMeter.in_flight`, up to 20 at once): the budget check and the budget left count it
at that worst case, like the reserved calls, because its tokens are not booked yet
(`UsageMeter._committed_usd`). A call
for which no reserved call is left must fit the limits like a new game, otherwise it is
not sent and the game pauses with kind `limit`; so the limits are a hard stop. Sessions
on an instructor's own key (`UsageMeter.own_key`) are metered per session only and
never count against or reserve from the server's limits.

The instructor sees calls, tokens and the estimated cost of the session and what is
left on the server (`views.ai_usage`). The process totals start from zero when the
server starts; a session's own totals are saved with it.

Each game stores `game_meta`: game number, play mode, model, `agent_version`,
`prompt_version`, `max_output_tokens` and every team's instructions per AI seat (in the
mixed mode the instructor's `ai_instructions`). The archive keeps it, the instructor's
`/api/state` returns it with the usage, students never get it. `game_meta.end` says how
the game ended (`complete`, `ended`, `crashed`, `server_restart`).

The CSV export (`GET /api/export-csv`) has one row per game, team, role and week for
every game of the session (archived and current), with the columns Session, Game, Play
Mode, Team, Role, Player ("AI agent" for a seat without a player), Controller (who
played the seat in that game: `human` or `ai`), the weekly figures under the names of
the order form (Shipment Received, Incoming Order (Customer Demand at the Retailer),
Shipped, On Hand, Backlog, In Transit, In Production, On Order, Inventory Position,
Order), Week Cost, Cost So Far, the flags Warm-up, Auto Order and AI Fallback (yes or
no), AI Error, Reasoning, Prompt, Model, Agent Version and Prompt Version. A text cell
that starts like a spreadsheet formula (`=`, `+`, `-`, `@`, tab, carriage return) gets a
leading apostrophe (`export.spreadsheet_safe`), so names, instructions and AI
reasoning cannot run as formulas when the file is opened.

## Session files

Each session is saved as JSON in `sessions/` (or `BEERGAME_SESSIONS_DIR`) with
`"format": 2` (`store.SESSION_FORMAT`). Files saved by an older version (other role
names and record fields) are skipped at start with a log line. Settings added later
(for example the mixed-mode settings) get their defaults when a file is loaded. A game
that was running when the server stopped comes back finished, with the weeks played and
a note for the instructor. On Render's free plan the disk is ephemeral, so the files
last only until the service sleeps, restarts or is redeployed.

Sessions without a change for `BEERGAME_SESSION_EXPIRY_DAYS` days (default 14, `0`
turns it off) are deleted at startup and before a session is created, except while a
game runs (`store.idle_sessions`, `api._expire_idle_sessions`). Otherwise sessions
whose owner tokens are lost (another device, cleared storage) would fill
`BEERGAME_MAX_SESSIONS` for good.

## Running and deploying

- **Configuration** comes only from environment variables, read at startup;
  `.env.example` lists all of them. An empty value counts as not set.
- **Local:** `scripts/run-local.sh` (bash, macOS and Linux) finds Python 3.11 or newer
  (`asyncio.TaskGroup` needs 3.11; 3.12 is what the pins are tested with), creates
  `.venv` if needed, installs `requirements.txt`, sources `.env` if present (variables
  already set keep their values: `load_env_file` saves and restores them), exports
  `BEERGAME_LOCAL=1` and runs `server.py`. It says which AI the run uses (fake, Claude
  with the given key, or none) and warns when no access code is set.
- **Render:** `render.yaml` declares one free web service: Python 3.12, `pip install -r
  requirements.txt`, `python server.py`, health check `/healthz`, the two secrets with
  `sync: false` (values only in the Render Dashboard), `BEERGAME_TRUST_PROXY=1` and
  plain values for the caps.
  Run exactly one instance: sessions, WebSocket clients and the usage meter live in the
  process.
- **Dependencies:** `requirements.txt` pins the runtime set exactly (FastAPI,
  Starlette, uvicorn, anthropic and their dependencies). `requirements-dev.txt` adds
  pytest and pytest-asyncio. FastAPI's `TestClient` uses `httpx2`, which the `anthropic`
  SDK already brings.

## Tests

`.venv/bin/pytest -q`. The tests drive the app through its HTTP API with FastAPI's
`TestClient`. Every request the SDK sends goes through `httpx2` and lands in the
in-process fake in `tests/conftest.py`, so no test can reach the real API.
`tests/conftest.py` also removes every `ANTHROPIC_*` and `BEERGAME_*` variable of the
shell and points `BEERGAME_SESSIONS_DIR` at a temporary folder. `tests/test_repository.py`
checks that `.env.example` and the README name every variable the server reads, that
`render.yaml` keeps the secrets out and its health check answers, and that the
requirements are pinned.
