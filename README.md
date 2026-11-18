# Adaptive Catan Strategy Agent

LLM players for [Catanatron](https://github.com/bcollazo/catanatron), following [PLAN.md](PLAN.md):

- **Baseline:** one model call per decision, with no tools.
- **Agent:** chooses which analyses to run (resources, expansion targets, threats from the leading opponent, a check of its candidate actions) before it commits.

Both use the OpenAI Responses API. Both see the same view of the game, and both keep a short saved plan between decisions.

## Setup

```bash
conda create -n catan-agent python=3.12
conda activate catan-agent
pip install -r requirements.txt
```

The code reads `OPENAI_API_KEY` from the environment, or from `.env` (copy `.env.example`).

## Run

```bash
python -m catan_agent.run --player baseline                  # 1 game vs WeightedRandom, WeightedRandom, ValueFunction
python -m catan_agent.run --player agent --games 4 --seed 100
python -m catan_agent.run --player baseline agent --games 20 --seed 100   # both players on the same 20 games, then a comparison
python -m catan_agent.run --player agent --fake              # offline stand-in model: no API calls, no cost
```

**Fast iteration.** For quick feedback, play short games several at a time:

```bash
python -m catan_agent.run --player agent --games 4 --vps-to-win 6 --workers 4            # about 2 minutes
python -m catan_agent.run --player baseline agent --games 4 --vps-to-win 6 --workers 8   # 4 seeds x 2 players = 8 games, all at once
```

`--games` counts seeds, and each listed player plays every seed, so the total number of games is `--games` × the number of players. Set `--workers` up to that total; more has no extra effect.

- **`--vps-to-win 6`:** games end at 6 victory points. In bot-only tests that cut the LLM player's decisions per game from about 23 to 14.
- **`--workers N`:** plays N games at once. LLM calls mostly wait on the network, so this scales well until you hit your API rate limit.
- **For the real benchmark**, keep the default 10 points: short games depend more on setup luck and leave less room to plan.

Game *i* uses seed `--seed + i`, and the LLM player sits in seat `seed mod 4` (seat 0 plays first). Other options:

- `--opponents W,W,F` (W = WeightedRandom, F = ValueFunction, R = Random)
- `--partner` for 2 vs 2 games, with `--team-plan`, `--trades`, `--structured-plan` and `--open-hands` to change its features (see below)
- `--threats on|off|both`: the agent's `analyze_threats` tool (default on)
- `--model` (default `gpt-5.6-luna`, or the first entry of `CATAN_MODELS`)
- `--effort low`
- `--max-turns 250`
- per-decision budgets: `--model-calls`, `--analysis-calls`, `--output-tokens`

Each run writes `results/<time>_<player>.jsonl`, one line per game: the outcome, victory points, turns, calls, tokens, fallbacks and decision times. It also writes:

- `results/tool_calls/<time>_<player>.jsonl`: one line per tool call by an LLM player, in the order they were made (both partners in 2 vs 2). Each line has the game (`seed`, `seat`, `arm`), the player's `color`, the `turn` (numbered as in the prompts, where setup placements count as turns), the `decision` (setup, pre_roll, turn, discard, or off_turn for answering an offer), `decision_number`, which of the decision's model calls made it (`model_call`), and the `tool` with its `args` and full `result`. To read it, run `make calls` (or `python -m catan_agent.calls`). It writes a page for the newest run next to the file and opens it in your browser. For another run, add its time stamp: `make calls RUN=20261116-192900`. Runs from before this file existed are read from their traces. The page lists the games. In each game, every turn shows each LLM player's decisions, their model calls in order, and every tool call with a one-line summary; click a call for its full arguments and result. Submissions show the explanation and any change to the plan. Checkboxes hide a tool's calls, and Expand all opens everything. For quick filtering in the terminal, `jq` works too: `jq -c 'select(.seed == 100) | [.turn, .color, .tool, .args.actions]' results/tool_calls/<time>_agent.jsonl`
- `results/traces/`: every decision of every game: the model calls, tool calls and results, the submitted list, the explanation and any fallback.

## 2 vs 2

```bash
python -m catan_agent.run --player agent --partner same --opponents F,F    # two agents against two ValueFunction bots
python -m catan_agent.run --player baseline agent --partner same --games 10 --seed 100   # compare the players as teams
python -m catan_agent.run --player agent --partner W                       # the agent with a WeightedRandom partner, vs W,F
python -m catan_agent.run --player agent --partner same --team-plan both --trades both --games 20 --workers 8   # what each feature adds
python -m catan_agent.run --player agent --partner same --open-hands both --threats both --games 20 --workers 8
```

- **Seats:** the partner (WHITE) sits opposite the player, so the teams play alternately.
- **Winning:** a team wins as soon as either partner reaches the points to win. In the results, `won` means the team won.
- **Partner:** `--partner same` is a second copy of the player. It calls the API too, and the results count both partners' calls, tokens and decisions. `--partner W`, `F` or `R` is a bot.
- **Opponents:** `--opponents` takes two bots here (default `W,F`).
- **What the LLM players know:** who their partner is, and that the partner's win counts as theirs. `analyze_actions` flags moves that rob or block the partner. Partners can't see each other's cards.
- **Trading:** on its turn, after rolling, an LLM player can offer its partner a trade, such as `offer:1wood>2ore`. It can make at most 2 offers per turn. The partner answers with `accept_trade` or `reject_trade`, and an accepted offer is carried out at once. Nobody trades with opponents.
- **Team plan:** when both partners can read a plan (LLM players, or you playing in the viewer), they share one saved plan (objective, observations, reconsider-if) instead of keeping one each. An LLM player can rewrite it at any of its decisions, including those off its own turn (answering an offer, discarding after a 7). The prompt says who changed the plan last and on which turn, and points out a change the partner made since the player's last decision. With a bot partner, the plan stays private.
- **A person and an LLM partner:** the person doesn't edit the plan; they suggest changes from the viewer. The LLM player is told its partner is a person, sees their unanswered suggestions in its prompt, and answers them at its next decision: adopted, partly adopted or declined (`suggestion_decision`), with a sentence for the person (`suggestion_reply`). It adopts a suggestion unless it would clearly cost the team the game, changes the plan to match, and records the person's own part (`partner_next`, `partner_needs`, `partner_spares`) from what they tell it. A suggestion sent while the LLM player is deciding waits for its next decision. Two people partnered together edit the plan directly.
- **Structured team plan (default):** the team plan has fixed parts. Two belong to the team: strategy (which partner goes for the win, and how the other helps) and threats (the opponent closest to winning, and how to slow them). Each partner also has its own part: next (its next build or goal), needs (the cards it lacks for that) and spares (cards it could give away). An LLM player fills only the fields that changed, in a few words each, and writes only its own part (`my_next`, `my_needs`, `my_spares`). The prompt shows the plan one part per line. Before offering a trade, a player is told to read its partner's needs and spares. `--structured-plan off` gives the free-text team plan (objective, observations, reconsider-if) instead.
- **Open hands (off by default):** with `--open-hands on`, each partner's prompt also shows the other's resource cards (not development cards), and `analyze_actions` flags an offer that asks the partner for cards they don't hold. This changes the rules of the 2 vs 2 variant, so it's a setting to compare rather than the default.
- **Turning features on and off:** `--team-plan off` gives each partner its own private plan, and `--trades off` stops trading between partners; the prompts then say nothing about the feature that is off. `--structured-plan`, `--open-hands` and `--threats` work the same way. With `both`, every game is played each way, on the same boards and seats, and the comparison at the end shows what each feature adds: every setting minus the one with the fewest features on. Each `both` doubles the games (combinations that play the same are skipped: without a team plan its form doesn't matter, and the baseline has no threats tool), so cost grows quickly.
- **Bots don't trade:** Catanatron's bots never offer trades. When offered one, ValueFunction always declines and WeightedRandom accepts about 1 in 5 at random. So trading only means something between two LLM partners.
- **Extra results:** `teammate`, `teammate_victory_points`, `shared_plan`, `trade_offers`, `trades`, and the settings `team_plan`, `trading`, `structured_plan` and `open_hands` (and `threats` for the agent, in any game). Every record also has `plan_changes`: how often the LLM players rewrote their plan, both partners counted.

## Watch or play games live

```bash
make                                  # starts the viewer and opens it in your browser (make PORT=8510 for another port)
make stop                             # stops a viewer still running on the port
python -m catan_agent.viewer          # or by hand: then open http://127.0.0.1:8502  (--port, --open)
```

`make` restarts a viewer already running on the port, so it also picks up code changes. If another program holds the port, it leaves it alone and says so. It uses the `catan-agent` conda env, through `conda run` when that env isn't activated.

The viewer is a NiceGUI page that redraws after every move. It shows:

- **Board:** tiles, number tokens, ports, roads, settlements, cities and the robber, with the last move highlighted.
- **Players:** each player's cards, victory points, knights and longest road.
- **Event log:** every move as it happens.
- **LLM players:** for each one, the analyses and model calls of the decision in progress, then its submitted list (moves already played are crossed out), its explanation and its saved plan. A tag marks a decision that rewrote the team plan.
- **Team plan (2 vs 2):** for each team that shares a plan, a card shows it live: who changed it last and on which turn, the fields that changed (they flash as a change arrives), a person's suggestions with their partner's answers, and a history of every change with the earlier text.

Controls:

- **Play / Pause / Step:** run the game, or advance one move at a time.
- **Delay per move:** slows the game down so you can follow it.
- **New game:** same seats, next seed.
- **Setup:** choose each of the four seats (seat 1 plays first), the seed, the points to win, the model and the turn limit. A seat can be:
  - the agent or the baseline, using the OpenAI API (this costs money)
  - an offline stand-in for either (free)
  - any Catanatron bot: WeightedRandom, ValueFunction, AlphaBeta, VictoryPoint, GreedyPlayouts, MCTS or Random
  - you, as **You (human)** (see below)

  Setup also has a **2 vs 2** switch: seats 1 + 3 play against seats 2 + 4.
- **Show hidden cards:** turn this off to see only what the players can see. A person always sees their own cards. The switch starts off in a page opened while a person is seated.
- **Show ids:** shows the tile and spot numbers that action ids like `settlement@12` refer to.

All open tabs share and control the same table.

**Playing a seat yourself.** Pick **You (human)** for a seat in Setup, then press Play. The bots and LLM players move on their own, and the game waits at each of your decisions:

- **Moving:** the YOUR MOVE panel says what to do and lists your legal moves as buttons (hover for what each does). Spots, roads and robber tiles are also marked on the board; click one to play it. During setup the panel lists the best spots by pips and the board marks all of them.
- **Taken for you:** steps with no real choice, such as a roll when you have no development card to play, a single legal move, and the trade steps decided by rule. Ending your turn is only taken for you once you can't offer your partner a trade.
- **Trading (2 vs 2):** after rolling, offer your partner cards with the form in YOUR MOVE (at most 2 offers per turn). Their answer and the trade follow at once. When your partner offers you a trade, YOUR MOVE shows Accept and Decline.
- **Team plan (2 vs 2):** with an LLM partner you share the team plan, but your partner keeps it: click **Suggest a change** on the TEAM PLAN card at any time, even mid-turn, and write what you'd change, in your own words. The plan doesn't change yet. At its next decision your partner reads the suggestion, adopts it, partly adopts it or declines it, changes the plan if it agrees (including your part: your next build, needs and spares, from what you tell it), and replies in a sentence. The card lists your suggestions with their status (waiting, adopted, partly adopted, declined) and the replies, and you get a notification when one is answered or the plan changes. Two people playing as partners edit the plan directly instead, with **Edit**.

## Compare players

Running with `--player baseline agent` plays every game with both players in turn, then prints a comparison. You can also compare saved results later:

```bash
python -m catan_agent.compare results/<time>_baseline+agent.jsonl
python -m catan_agent.compare results/a.jsonl results/b.jsonl --price-input 1.25 --price-output 10   # adds cost per game
```

The comparison reports the following for each player:

- win rate, final victory points and turns
- decisions per game
- model calls, analyses and tokens per decision
- decision time (mean and p95)
- fallbacks and rejected lists per game
- for the agent, how its calls split across decision types

In 2 vs 2 results it adds the leading partner's victory points (how close the team came to winning), trades per game and plan changes per game.

Players are told apart by their type, their settings (team plan, trades, structured plan, open hands, threats tool), and their model and effort. So you can compare runs made with different settings or efforts, even runs from before a setting existed (they count as having played without it). Labels mark only what differs between the players compared.

It then gives each difference from a reference player with a 95% bootstrap interval over the paired games. The reference is the one with the fewest of those features on (so with a setting at `both`, each difference is what the feature adds), and among equals the baseline (agent minus baseline). Games are paired by seed, seat, opponents, turn cap, points to win and partner, so they share the board, the seating and the development-card deck. The dice still diverge once the players' moves differ; `PLAN.md` §7.1 describes giving every player the same dice.

How many games you need depends on the measure:

- **Win rate** needs many games. With 20 paired games, only a very large gap will show.
- **Final victory points** is more sensitive.
- **Calls, tokens and time** are measured precisely even from a few games.

## How a decision works

1. A decision point is a setup placement, the moment before a roll when a development card could be played, the main turn, or a discard.
2. At each decision point the player submits an ordered list of action ids, such as `["trade:4wood>brick", "road@12-13", "settlement@13", "end_turn"]`.
3. The executor plays the list one engine action at a time. It asks the model again only if a step is no longer legal or the list runs out early.
4. Calls, analyses and output tokens are capped per decision point. When the cap is hit, or the answer is unusable, a deliberately weak fixed fallback plays instead: end the turn, otherwise the engine's first option.

| File | What it does |
|---|---|
| `catan_agent/view.py` | The prompt: board, public state, own cards, recent events, legal actions. Built only from public fields. |
| `catan_agent/actions.py` | Stable action ids and their one-line descriptions |
| `catan_agent/analysis.py` | The agent's tools (resources, expansion, threats, a check of candidate actions). They work from public information and compute effects directly, never running actions on a copy of the game. |
| `catan_agent/players.py` | Executor, budgets, fallback, baseline and agent |
| `catan_agent/llm.py` | OpenAI client and usage meter |
| `catan_agent/run.py` | Plays games against bots, logs results |
| `catan_agent/table.py` | The viewer's live game: seats, the move loop, a person's moves, offers and plan edits |
| `catan_agent/viewer.py` | The viewer page (NiceGUI) |
| `catan_agent/calls.py` | The page that shows a run's tool calls, turn by turn |

## Tests

```bash
pytest
```

The tests run offline. They cover:

- **Action ids:** each id is unique and maps back to its action.
- **Leak test:** changing only hidden information (opponents' cards, the deck, private log entries) must leave everything the player sees unchanged.
- **Full games:** both players complete games with the stand-in model.
- **Limits:** the per-decision budgets and the fallback work.
- **Seats:** the player lands in the seat it was assigned.
- **2 vs 2:** partners sit opposite and trade only with each other. Every trade moves exactly the offered cards. Offers are refused outside team games. Two LLM partners share one plan and each sees the other's changes, and a bot partner leaves the plan private. The team plan and trading can each be turned off, and a run with `both` plays every game each way and compares them. The structured plan keeps team parts and each partner's own part. Open hands show the partner's cards, and offers are checked against them.
- **Threats:** `analyze_threats` names the leading opponent, and its robber suggestions never block the player's own team. The leak test covers it too.
- **People:** the game waits for a person and takes the steps with no real choice for them. A person can offer their partner trades, within the limit. A person with an LLM partner can't edit the plan: they suggest changes, and the partner answers each one at its next decision (one sent while it decides waits for the next) and records the person's part.
- **Tool-call page:** it shows every call of a run, read from the tool-call file or from the traces of an older run, and escapes the model's text.
- **Viewer page:** a simulated user (NiceGUI's test client, no browser) suggests a change to the team plan, places a settlement by clicking the board and a road with a button, presses Play, sees the partner adopt the suggestion, and then sees the partner's own plan change arrive.
