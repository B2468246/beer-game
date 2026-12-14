# Changelog

All notable changes to this project. Versions are 0.x while the app is an early
prototype.

## 0.2.1 (2026-12-14): Claude Haiku 5.5

- The AI agents now use **Claude Haiku 5.5** (`claude-haiku-5-5`) at medium effort, with
  an output cap of 4,000 tokens that leaves room for its thinking. It costs a tenth of
  Claude Haiku 4.5 per token.
- New setting `BEERGAME_EFFORT`. The output cap and the prices for the cost estimate
  now follow the model, so `BEERGAME_MODEL=claude-haiku-4-5-20251001` brings back the
  first version's model with its own cap (700) and prices.
- The game settings in the lobby no longer show the AI usage line. The instructor still
  sees calls, tokens and cost during play and in the results.

## 0.2.0 (2026-12-14): the rebuild

An English rebuild of the prototype so that instructors elsewhere can try it.

### Added

- The **Humans + AI agents** mode: the instructor ticks the roles students play (one to
  three), AI agents play the others with instructions the instructor writes, and a
  setting decides whether players are told which roles are AI agents.
- **Access and cost control** for a hosted demo on a server-side key: an instructor
  access code, an owner token per session, a secret per player, a cap on AI calls and
  an optional budget per server process, a reservation of each game's projected calls
  before it starts, and live usage (calls, tokens, estimated cost) for the instructor.
- **Instructor controls during play:** a live panel of who has ordered with a
  countdown, and Advance now, Pause, Resume and End game. Missing orders repeat the
  player's last order and are marked as automatic.
- **Reloads are safe:** students rejoin with their secret and get their open order form
  back; the instructor's tab reopens the session with its results and controls.
- A **students' guide** written from the live settings, shown before the first game
  and from a "How the game works" button.
- Settings: show or hide the number of weeks (hidden by default), warm-up weeks with
  fixed orders, random normal demand with a seed, individual prizes (off by default).
- A **fake AI agent** (`BEERGAME_FAKE_AI=1`) for tests and demos without a key.
- A CSV export of every game in the session, with who decided each order, the AI
  reasoning, fallbacks, automatic orders, the instructions, the model and the prompt
  version.
- `README.md`, `docs/ARCHITECTURE.md`, `.env.example`, `scripts/run-local.sh`, a
  `/healthz` route, an MIT `LICENSE` and automated tests.
- `scripts/real_key_smoke.py`: one real AI decision through the app's own code, to
  check a key (at most one request).

### Changed

- One engine and one week loop for all three modes. Humans and AI agents decide on the
  same information: the shipment and order received, on hand, backlog, in transit and
  on order (the Factory: in production). Only the Retailer sees customer demand.
- Defaults: 36 weeks and demand 4, then 8 from week 5, as in Sterman (1989); costs in
  $; 3 games per session. The stage at the top of the chain is called the Factory.
- The AI agents call Claude through the official `anthropic` SDK (2.20.0) with prompt
  v2: the correct 3-week delay, costs from the settings, no game length unless it is
  shown, brief reasoning and a structured JSON answer.
- AI errors are no longer silent: temporary errors are retried; a call that still fails
  orders the incoming order and is marked as a fallback; a rejected key, billing
  problems or a reached spend limit pause the game for the instructor.
- Teams avoid pairs when threes work (9 players give 3, 3, 3); a player in a small team
  covers neighboring roles.
- The bullwhip ratio is the variance of a stage's orders over the variance of customer
  demand, shown as "n/a" when undefined. Standings across games follow players, not
  team labels.
- The server is split into modules (`beergame/`) and the page into scripts
  (`static/js/`); the interface was reworded in one vocabulary, without emoji, with
  labels for every field.
- `requirements.txt` pins exact versions; `render.yaml` uses Python 3.12, a health
  check and secrets without values.

### Fixed

- Restart and play again no longer get stuck or start overlapping game loops, and only
  the instructor can start, restart or reset a session.
- Students no longer receive other teams' data during play, and player names and AI
  reasoning are escaped on the page.
- The order box no longer suggests the incoming order.
- Every setting is validated on the server with bounds.
- The cost limits hold: an AI call counts as soon as it is sent, calls cut off by End
  game or left without an answer (timeout, lost connection) stay counted at their worst
  case, error answers are not counted, a call past the limits is not sent, and removing
  all players does not reset the session's number of games. Games on an instructor's
  own key no longer use up the server's limits. The average input per call that the
  budget check and the worst case use comes from answered calls only, so calls still
  waiting for their answer no longer make the budget count too little. Those calls
  count against the budget at their worst case until they end, so a game started
  while others have calls in flight can no longer take the budget past its limit; the
  budget left subtracts the reserved calls, as the calls left do. A request that timed
  out or lost its connection after it was sent is no longer sent again by the SDK, so
  one call is never billed more than the one worst case it is counted at. A call that
  never reached the API (connection refused, a DNS failure) is no longer counted.
- `scripts/run-local.sh`: a variable set on the command line wins over `.env`. The
  README clones the `english-prototype` branch, says that a lone tester in Humans + AI
  agents plays the first ticked role, and that all teams play each week together.
- A refused Play again leaves the finished game on screen (in the AI agents mode the
  refusal comes at Play again, before the design phase, not at Begin); a begin refused
  after Start or Play again goes back to the lobby; the design screen has Back to lobby
  and Export CSV. A game ended before its first week counts nowhere (no archive, prizes,
  standings or game limit). Standings rank players by their team's cost against the
  average team of the same game, shown as a percentage above or below average, so a
  game ended early no longer puts its players first; equal results share a rank. An
  ended game shows the last week played, the student's board shows the order placed
  for the open week, and hidden AI seats no longer show through the order counts.
  Teams with the same lowest cost share the win, as they share rank 1 in the ranking,
  and stages with the same lowest cost of a role share its individual prize; before,
  the first team listed won alone.
  Warm-up weeks must be fewer than the weeks per game.
- Prompt v3: the agent gets the loads of the trucks on the road to it, as a student's
  board shows them, and the Factory agent gets in transit and in production apart. A
  teammate's trucks show no loads to students during play. The Factory's order form
  says its shipments come from its own production. The demo agent's reasoning no
  longer names a server setting.
- The CSV export neutralises cells that a spreadsheet would run as formulas (names,
  instructions, AI reasoning) and names its columns as the order form does.
- Access hardening: wrong access codes from a shared classroom address no longer lock
  out the instructor of a running game, nor keep an instructor whose browser has a
  session from signing in again or creating a session; `X-Forwarded-For` counts only
  behind a trusted proxy; WebSocket messages are limited to 16 KiB and binary or
  early-closed sockets are handled; a local run with a key and no access code listens
  on this computer only; idle sessions expire after 14 days; responses forbid framing
  and sniffing. Sign-in, the sessions list and New session read at most twice the
  session cap of owner tokens and hash each once, so a header of millions of made-up
  tokens no longer stalls the server; the browser sends its newest tokens first and
  forgets only tokens the server says it read, so a server restarted with a lower
  session cap while a tab is open no longer makes that tab forget a live session.
- The results show the AI usage after the unused calls are released; an AI error during
  the instructor's pause replaces the pause reason; shutting down with a running game
  no longer logs an error.
- A 200 answer that is not a message from Claude (a proxy's or block page, a gateway's
  own JSON) no longer ends the game: that seat falls back to its incoming order, and the
  call counts at its worst case instead of staying in flight. An order that is not a
  finite number (NaN, Infinity, 1e400) falls back the same way instead of ending the
  game.

### Removed

- The API-key screen for every instructor (the key now comes from the server's
  environment), the research-only factory placeholder setting, the German launcher
  and manual, duplicate guides and design prototypes.

## 0.1.0 (April to June 2026): first prototype

A single-file FastAPI server and page with a Humans mode and an AI mode (students write
strategies for Claude agents), multiple sessions, an animated board, results across
games and a CSV export.
