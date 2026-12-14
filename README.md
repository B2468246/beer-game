# Beer Game with AI agents

An online Beer Distribution Game for teaching supply chain dynamics. Students run
the four stages of a beer supply chain themselves, write instructions for AI agents
(Claude) that run the stages for them, or play next to AI agents.

> **Status: early prototype (v0.2.0, December 2026).** All three modes work end to
> end and are covered by automated tests, but the app has not yet been used with a
> full class. Expect rough edges. Feedback is welcome.

## The game in brief

A team runs a chain of four stages: **Retailer, Wholesaler, Distributor, Factory**.
Beer flows down the chain to the end customers, and orders flow up to the Factory.
Every week, each stage

1. receives the shipment that is due this week,
2. receives its customer's order and ships it, plus any backlog, as far as its stock
   allows,
3. decides how many units to order from its supplier (the Factory: how many to brew).

**Delays.** An order placed in week *t* arrives in week *t* + 3: one week until the
supplier ships it, then two weeks in transit. The Factory's beer spends one week in
production and two weeks in transit, and the Factory always gets what it brews. A
supplier that is short ships what it can and owes the rest.

**Information.** Each stage sees its own position: the shipment it just received, the
order it just received, stock on hand, backlog, beer in transit and on order. Only
the Retailer sees end-customer demand.

**Costs.** Every unit on hand costs $0.50 per week, every unit of backlog $1.00 per
week. A team is scored on the total cost of its four stages.

**Defaults.** The classic setup of Sterman (1989): customer demand of 4 units a
week, rising to 8 in week 5; 12 units on hand and 4 units in every shipping and
production slot at the start; 36 weeks per game, and players are not told how long
the game lasts. A session has 3 games. In the lobby the instructor can change all of
this, switch to random demand (normal, with a seed), add warm-up weeks with fixed
orders, and turn on individual prizes.

**Results.** After each game: the teams ranked by total cost, the bullwhip ratio of
each stage (the variance of its orders divided by the variance of customer demand
over the game, "n/a" when demand did not vary), standings across games by player
(each player's team against the average team of the same game, for example "12% below
average", so games of different length compare fairly), week-by-week details and a CSV
export of every game in the session.

## Three play modes

| Mode | Who places the orders | How a game runs |
|---|---|---|
| **Humans** | A student in every seat. | Each week every student fills in an order form. The week closes when all orders are in. |
| **AI agents** | An AI agent in every seat. | First a design phase: each student writes instructions for the agents of their roles, locks them in and presses "I'm ready". The instructor begins the game when they choose; the agents then play every week while the students watch the board and their agents' reasoning. |
| **Humans + AI agents** | Students in the roles the instructor ticks (one to three, default the Retailer), AI agents in the others. | Every week the AI seats decide while the students fill in their forms. All AI agents get the instructor's "Instructions for the AI agents" (prefilled with the objective of minimizing the team's total cost). A setting decides whether players are told which roles are AI agents (default: yes). |

**Teams** are formed when the instructor starts the game: as few teams as possible
with at most four players, sizes as even as possible (9 players give 3, 3, 3; 13 give
4, 3, 3, 3). In a team of fewer than four, a player covers neighboring roles; one
player alone plays all four. In Humans + AI agents each team gets one student per
ticked role; if the last team is short, AI agents also take its missing roles, and
the lobby says so.

**During play** the instructor sees who has ordered, a countdown, and buttons for
Advance now, Pause, Resume and End game. A week waits at most 5 minutes for missing
orders. When it closes without someone's order (on Advance now or on the timeout),
that player's last order is repeated and marked as automatic in the data and the CSV.
All teams play the same week at the same time: the next week opens when every team's
orders are in, so the slowest team sets the pace, and Advance now closes the week for
every team.

**After a game**: Play again (same teams), New game (new teams), Week-by-week details
and Export CSV.

## Try the hosted demo

If you were given the address of a demo and an access code:

1. Open the address. The demo runs on a free server that sleeps when nobody uses it,
   so the first page can take up to a minute.
2. Enter the access code. You do not need an Anthropic API key: the demo runs on a
   server-side key with spending limits.
3. Click **New session**, give it a name and click **Create**. The lobby opens.
4. Choose a play mode and the settings.
5. Copy the join link and give it to your students. To try it alone, open the link in
   a new tab and join as a student: alone you play all four roles (in Humans + AI
   agents, the first ticked role; AI agents play the other three). A browser holds one student per session, so for more
   students use other browsers or devices; phones work.
6. Click **Start game**. In the AI agents mode the students now write their
   instructions; click **Begin game** when they are ready.
7. Export the CSV before you leave. The demo forgets its sessions when the server
   sleeps (after about 15 minutes without visitors) or is redeployed.

A session is listed only in the browser that created it.

## Run it on your own computer

You need Python 3.11 or newer (3.12 recommended) on macOS or Linux. The `python3`
that comes with macOS is too old; install Python from python.org or with Homebrew.

```bash
git clone -b english-prototype https://github.com/B2468246/beer-game.git
cd beer-game
scripts/run-local.sh
```

The script creates `.venv`, installs `requirements.txt`, loads `.env` if it exists
(a variable you set in front of the command, such as `PORT=8001`, wins over `.env`),
sets `BEERGAME_LOCAL=1` and starts the server, which prints two addresses:

- **On this computer:** `http://localhost:8000`.
- **For a class:** the network address, for example `http://192.168.1.20:8000`. Open
  the app there, so that the join link in the lobby works on your students' devices
  in the same network.

Choices:

- **No API key:** the Humans mode works; the two modes with AI agents are greyed out.
- **Try the AI modes for free:** `BEERGAME_FAKE_AI=1 scripts/run-local.sh` uses a fake
  agent that orders whatever it was ordered this week. No key, no network, no cost.
- **Your own key:** `cp .env.example .env`, uncomment `ANTHROPIC_API_KEY=` in `.env`,
  add your key and run the script. The calls are billed to that key.
- **Check a key before class:** with `ANTHROPIC_API_KEY` exported in your shell,
  `.venv/bin/python scripts/real_key_smoke.py` sends one real AI decision through the
  app's own code (exactly one request, well under a cent with the default model) and
  prints the order, the reasoning and the token usage.
- **Another port:** `PORT=8001 scripts/run-local.sh`.

When you run a class from your computer, also set `BEERGAME_ACCESS_CODE` in `.env`.
Without a code, anyone who opens the address can use the instructor screens. If your
key is set and there is no code, the server listens on this computer only, so nobody
else on the network can spend the key; students cannot join until you set a code (or,
at your own risk, `BEERGAME_HOST=0.0.0.0`).

Without the script:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
BEERGAME_LOCAL=1 .venv/bin/python server.py
```

Tests (they never call the Anthropic API):

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -q
```

## Deploy on Render

`render.yaml` is a [Render Blueprint](https://render.com/docs/infrastructure-as-code)
for one free web service.

1. Put the code in a GitHub repository of your own (for example a fork).
2. In the Render Dashboard choose **New > Blueprint** and select the repository.
3. Render asks for `ANTHROPIC_API_KEY` and `BEERGAME_ACCESS_CODE`. Use a long random
   access code. Without a key the server offers only the Humans mode.
4. Wait for the first deploy. Render checks `/healthz` to see that the app is up.
5. Open the service's address and sign in with the access code.

**The API key.** Create a separate key for the app in the Anthropic Console, ideally
in its own workspace with a monthly spend limit, or use prepaid credits with
auto-reload off. The app's own limits count per server process and start from zero
whenever the service restarts, so the Console limit is your hard cap. Never put the
key in git, in `render.yaml` or into the app. A server that has a key but no access
code keeps the AI modes switched off. After a demo, change the access code and
remove or rotate the key.

**The free plan.** The service sleeps after 15 minutes without traffic; the next
visit wakes it, which takes up to a minute. Its disk is not kept: sessions are lost
when the service sleeps, restarts or is redeployed, so export the CSV and do not
deploy during a class. To keep sessions, use a paid instance with a persistent disk
and set `BEERGAME_SESSIONS_DIR` to the disk's mount path. Run exactly one instance:
every session lives in the memory of one server process.

If your service was created by hand rather than from the Blueprint, Render does not
read `render.yaml`. Set the build command (`pip install -r requirements.txt`), the
start command (`python server.py`), the health check path (`/healthz`) and the
environment variables on the service's settings pages instead.

## How the AI agents work

- **One call per AI seat and week.** Each call goes to Claude Haiku 5.5
  (`claude-haiku-5-5`) at medium effort through the official `anthropic` Python SDK. The
  AI seats of a week decide in parallel.
- **What an agent sees.** Every figure a student in the same seat sees on the order
  form: the shipment received, the order received (end-customer demand for the
  Retailer only), stock on hand, backlog, beer in transit, beer on order (the
  Factory: in production), the inventory position and the cost so far. Like the
  student's board, it also gets the loads of the trucks on the road to it, week by
  week. It gets its last 5 weeks, while a student's history table shows every week.
  Neither sees the loads on a teammate's road during the game. Its system prompt explains the chain, the steps of a week, the delays, the
  costs from the session's settings and the team objective. The agent learns the
  length of the game only if the setting "Tell players how many weeks a game lasts"
  is on.
- **Instructions.** In the AI agents mode each student writes the instructions for
  the agents of their roles; in Humans + AI agents the instructor writes them for all
  AI seats. They reach the agent as clearly marked text that cannot change the rules,
  the information or the answer format. Without instructions an agent aims for the
  lowest total cost of the team.
- **Answer.** A short reasoning (at most about 120 words) and an order, returned as
  JSON through structured outputs. Orders are whole numbers from 0 to 200. Students
  see their agents' reasoning on the board, in their week table and in the results.
- **Not deterministic.** The API version that the SDK uses no longer accepts a
  temperature, so the agents sample at the model's default. The same situation can
  give different orders.
- **Errors.** The SDK retries temporary problems such as rate limits, overload and a
  connection that could not be opened. A timeout or a connection lost after the
  request was sent is not retried, because Anthropic may bill that request. If a call
  still fails, that seat orders the amount it was ordered that week, and the week is marked as an AI fallback (a badge for the instructor and a
  column in the CSV). Problems that no retry can fix (a rejected key, billing, a
  reached spend limit, an unknown model) pause the game: the instructor sees the
  reason and a Resume button, and no week is lost.
- **Records.** Each game stores the model, the prompt and agent versions and the
  instructions. The CSV has a row per team, role and week of every game, with who
  decided (human or AI), the reasoning, fallbacks and automatic orders.

`BEERGAME_MODEL` selects another model. Claude Haiku 4.5 (`claude-haiku-4-5-20251001`,
the model of the first version) works with its own defaults: no effort setting, an
output cap of 700 tokens and its own prices. Other models are not drop-in replacements
and need their own testing; `scripts/real_key_smoke.py` makes one real call to check a
model with your key.

## Costs and limits

The number of AI calls of one game is

    calls = teams × AI seats per team × weeks

counting only weeks after any warm-up weeks. The AI agents mode has 4 AI seats per
team; Humans + AI agents has 4 minus the ticked roles (plus the missing roles of a
short last team); the Humans mode makes no calls.

Claude Haiku 5.5 costs $0.10 per million input tokens and $0.50 per million output
tokens (prompts of up to 100,000 tokens). By the length of the prompts, a call uses
roughly 1,300 input tokens and, with its thinking at medium effort, about 1,000 output
tokens, about $0.0006, and at most about $0.0021 at the output cap of 4,000 tokens.
These are estimates, not measurements:

| One game of 36 weeks | AI calls | Estimated cost |
|---|---|---|
| 1 team, AI agents mode | 144 | about $0.09 (at most about $0.31) |
| 6 teams, AI agents mode | 864 | about $0.55 (at most about $1.85) |
| 6 teams, Humans + AI agents, students as Retailers | 648 | about $0.40 (at most about $1.40) |

With Claude Haiku 4.5 ($1 and $5 per million tokens, no thinking, output cap 700) the
same games cost about three times as much.

The instructor sees the real figures for the session in the lobby, during play and in
the results: calls, input and output tokens and the estimated cost, plus the calls
and budget left on the server. They are updated after every week.

Before a game starts, the server reserves its projected calls. If they do not fit
under `BEERGAME_MAX_AI_CALLS` (default 5,000 per server process; the Render Blueprint
sets 2,000) or the optional `BEERGAME_AI_BUDGET_USD` (checked with the full output cap
per call), the game does not start and the instructor is told why. The Humans mode
always works.

A call counts as soon as it is sent. A call that the API answers with an error (a
rejected key, an overload) is not billed and is not counted, nor is one that never
reached the API (the connection could not be opened). A call cut off by End
game, or one that gets no answer (a timeout, a lost connection), may still be billed,
so it counts with the full output cap and the average input of the answered calls.
Until its answer arrives, a call counts against the budget at that worst case, like
the reserved calls of running games; the budget left that the instructor sees already
subtracts both. A call that would go
past the limits is not sent: the game pauses and the instructor can end it. Removing
all players does not give a session its games back. Sessions that run on an
instructor's own key (`BEERGAME_ALLOW_UI_KEY=1`) show their own usage but do not use up
the server's limits.

Other limits: at most 60 weeks per game, 60 players per session, 20 sessions on the
server, 5 games per session, 1,500 characters of instructions per role, 40 characters
per name and 64 KB per request. Sessions without changes for 14 days are deleted
(never while a game runs). Ten wrong access codes within 10 minutes block an address
for a while; an instructor whose browser already has one of their sessions keeps
working, signs in again and creates sessions, because their own wrong codes are
counted apart from their address.

## Configuration

The server reads these environment variables at startup. `.env.example` lists them
all with their defaults. An empty value counts as not set.

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | none | Server-side key for the AI agents. Secret. Used only if `BEERGAME_ACCESS_CODE` is set or `BEERGAME_LOCAL=1`. |
| `BEERGAME_ACCESS_CODE` | none | Instructor access code. Secret. |
| `BEERGAME_LOCAL` | off | `1` for a run on your own machine: the key may be used without an access code. Set by `scripts/run-local.sh`. |
| `BEERGAME_ALLOW_UI_KEY` | off | `1` lets instructors enter their own key at sign-in, kept in memory for their sessions only. For self-hosting. |
| `BEERGAME_FAKE_AI` | off | `1` replaces Claude with a fake agent: no key, no network, no cost. |
| `BEERGAME_MODEL` | `claude-haiku-5-5` | Model of the AI agents. `claude-haiku-4-5-20251001` is the model of the first version. |
| `BEERGAME_EFFORT` | `medium` for Claude Haiku 5.5 | How much the model thinks: `low`, `medium`, `high`, `xhigh` or `max`; `none` sends no effort. Claude Haiku 4.5 takes none. |
| `BEERGAME_MAX_OUTPUT_TOKENS` | 4000 (Claude Haiku 4.5: 700) | Largest answer per call in tokens, thinking included. |
| `BEERGAME_MAX_AI_CALLS` | 5000 | Most AI calls per server process. |
| `BEERGAME_AI_BUDGET_USD` | none | Optional budget in US dollars per server process. |
| `BEERGAME_PRICE_IN_PER_MTOK` | 0.10 (Claude Haiku 4.5: 1) | Input price for the cost estimate, US dollars per million tokens. |
| `BEERGAME_PRICE_OUT_PER_MTOK` | 0.50 (Claude Haiku 4.5: 5) | Output price for the cost estimate, US dollars per million tokens. |
| `BEERGAME_MAX_ROUNDS` | 60 | Most weeks per game. |
| `BEERGAME_MAX_PLAYERS` | 60 | Most players per session. |
| `BEERGAME_MAX_SESSIONS` | 20 | Most sessions on the server. |
| `BEERGAME_MAX_GAMES_PER_SESSION` | 5 | Most games per session. |
| `BEERGAME_MAX_PROMPT_CHARS` | 1500 | Longest instructions for the AI agents, in characters per role. |
| `BEERGAME_SESSION_EXPIRY_DAYS` | 14 | Sessions without changes for this many days are deleted (`0`: never). |
| `BEERGAME_SESSIONS_DIR` | `sessions/` | Folder for the session files. |
| `BEERGAME_TRUST_PROXY` | off | `1` when a proxy in front adds the client's address to `X-Forwarded-For` (on Render it is on by itself). Otherwise the header is ignored, because anyone can send it. |
| `BEERGAME_HOST` | `0.0.0.0` | Address the server listens on. A local run with a key and no access code listens on `127.0.0.1` unless this is set. |
| `PORT` | 8000 | Port of the web server (Render sets it). |

## Data and privacy

- There are no accounts. Students enter a display name of up to 40 characters; a
  first name or a nickname is enough.
- The server keeps each session in memory and in a JSON file on its disk: names,
  orders, instructions, the agents' reasoning and the results. On Render's free plan
  that disk is wiped whenever the service sleeps, restarts or is redeployed.
- During a game a student receives only their own team's data; other teams' costs
  appear after the game. The instructor's screens need the session's owner token,
  which only the browser that created the session holds.
- For AI seats, the server sends Anthropic the seat's game figures and the
  instructions written for it, never player names. Ask students not to put personal
  data in their instructions.
- The API key comes only from the server's environment, or, if allowed, from an
  instructor's sign-in, where it is held in memory. It is never written to disk or
  sent to a browser.

## Known limitations

- An early prototype: tested with automated tests and by hand, not yet in a class.
- One server process holds everything; on the free plan sessions do not survive
  sleep or redeploys.
- Sessions are tied to the browser that created them. Clearing the browser's data
  loses access to them.
- The instructor's access code is the only login. If a classroom on the same network
  has typed ten wrong codes, an instructor signing in from a browser that has none of
  their sessions yet gets "Too many wrong access codes" and must wait up to 10 minutes
  (or use another network).
- The board is designed for laptops; phones work for placing orders.
- No chart of orders by stage in the debrief yet.

## More

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): modules, the steps of a week, who sees
  what, access, the AI calls and their errors.
- [CHANGELOG.md](CHANGELOG.md): what changed.

## Credits

The Beer Distribution Game is the classic supply chain game from MIT's system dynamics
group. The default setup follows

> Sterman, J. D. (1989). Modeling managerial behavior: Misperceptions of feedback in a
> dynamic decision making experiment. *Management Science*, 35(3), 321–339.

The AI agents are Claude models by Anthropic.

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 Ben Rickert.
