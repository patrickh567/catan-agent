# Adaptive Catan Strategy Agent

LLM players for [Catanatron](https://github.com/bcollazo/catanatron), following [PLAN.md](PLAN.md):

- **Baseline:** one model call per decision, with no tools.
- **Agent:** chooses which analyses to run (resources, expansion targets, a check of its candidate actions) before it commits.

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
- `--model` (default `gpt-5.6-luna`, or the first entry of `CATAN_MODELS`)
- `--effort low`
- `--max-turns 250`
- per-decision budgets: `--model-calls`, `--analysis-calls`, `--output-tokens`

Each run writes `results/<time>_<player>.jsonl`, one line per game: the outcome, victory points, turns, calls, tokens, fallbacks and decision times. It also writes `results/traces/`, which records every decision: the model calls, tool calls and results, the submitted list, the explanation and any fallback.

## Watch games live

```bash
python -m catan_agent.viewer          # then open http://127.0.0.1:8502  (--port, --open)
```

The viewer is a NiceGUI page that redraws after every move. It shows:

- **Board:** tiles, number tokens, ports, roads, settlements, cities and the robber, with the last move highlighted.
- **Players:** each player's cards, victory points, knights and longest road.
- **Event log:** every move as it happens.
- **LLM players:** for each one, the analyses and model calls of the decision in progress, then its submitted list (moves already played are crossed out), its explanation and its saved plan.

Controls:

- **Play / Pause / Step:** run the game, or advance one move at a time.
- **Delay per move:** slows the game down so you can follow it.
- **New game:** same seats, next seed.
- **Setup:** choose each of the four seats (seat 1 plays first), the seed, the points to win, the model and the turn limit. A seat can be:
  - the agent or the baseline, using the OpenAI API (this costs money)
  - an offline stand-in for either (free)
  - any Catanatron bot: WeightedRandom, ValueFunction, AlphaBeta, VictoryPoint, GreedyPlayouts, MCTS or Random
- **Show hidden cards:** turn this off to see only what the players can see.
- **Show ids:** shows the tile and spot numbers that action ids like `settlement@12` refer to.

All open tabs share and control the same table.

## Play with a partner

```bash
python -m catan_agent.play            # then open http://127.0.0.1:8503  (--port, --open, --offline)
```

You take one seat against Catanatron bots, and an LLM partner plays alongside you in a chat panel:

- **Your moves:** click a highlighted spot, road or tile on the board, then **Play it**. Roll, End turn, bank trades, dev cards and discards are buttons under the board.
- **Chat:** ask anything ("Where should I expand next?", "Who's the biggest threat?"), or tell it what you want to do. The quick-prompt chips send common questions.
- **Check-ins:** at each of your decisions (each setup placement, before a roll, your turn, a discard) the partner says something on its own. You can turn this off with the **Check in on my turns** switch in the partner panel.
- **Board drawings:** the partner circles spots, roads and tiles on the board and in the chat (`show_on_board`).
- **Proposals:** when you ask it to act, it proposes a list of moves (`propose_moves`), drawn as numbered ghost pieces. Nothing is played until you press **Confirm**. **Reject** discards it, and the partner hears about it next time. Code checks every proposal before you see it: it must be your decision, the first move must be legal, and `analyze_actions` problems block it. A proposal expires if you move on without it. Confirmed moves are played one at a time and stop at the first one that is no longer legal.
- **Shared plan:** the partner keeps a plan (`update_plan`): an objective, why, and what would make it rethink. Earlier versions are listed under it.
- **Hidden information:** the partner sees only what you can see (`player_view` plus your own cards).
- **Setup advice:** during setup, the partner's `analyze_expansion` returns `analyze_setup`. Spots are scored the way Catanatron's value function scores them: pips plus 4 for each resource you don't produce yet. Each spot also says where its roads lead. A road's first step ends next to the new settlement, so that spot is blocked forever. A road is judged by the open spots one step further. Over 40 seeds, this ranking's top spot matched Catanatron's AlphaBeta bot's pick 84% of the time, and its top 3 always included it. Ranking by pips alone gave 27% and 64%. The agreement is partly by construction, because both use the same weighting.
- **Facts in tool results and a fact check:** proposals and drawings come back with facts, for example "ends at spot 17, which can never be settled once we settle spot 18". A suggestion circle on a spot that can never be settled is refused. Code also reads the reply: if it says to settle, expand toward or contest a spot that can never be settled, the partner is asked once to fix it before you see the reply.

`--offline` (or **Setup → Partner → Offline stand-in**) uses a free partner with no model calls, for trying out the UI. With the LLM partner, a check-in typically costs 2–3 model calls.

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

It then gives each difference (agent minus baseline) with a 95% bootstrap interval over the paired games. Games are paired by seed, seat, opponents and turn cap, so they share the board, the seating and the development-card deck. The dice still diverge once the players' moves differ; `PLAN.md` §7.1 describes giving every player the same dice.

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
| `catan_agent/analysis.py` | The agent's tools. They compute effects directly and never run actions on a copy of the game. |
| `catan_agent/players.py` | Executor, budgets, fallback, baseline and agent |
| `catan_agent/llm.py` | OpenAI client and usage meter |
| `catan_agent/run.py` | Plays games against bots, logs results |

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
- **Partner:** the game waits for the human and accepts only legal moves; nothing runs until Confirm; Reject and expiry; proposals are checked before you see them; a reply that promises a confirm card must actually make one; the partner never sees hidden information; check-ins happen once per decision; setup scores and road targets are right, and the ranking agrees with Catanatron's value function; replies pointing at spots that can never be settled get a fact check.
