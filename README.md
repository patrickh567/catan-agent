# Adaptive Catan Strategy Agent

LLM players for [Catanatron](https://github.com/bcollazo/catanatron), following [PLAN.md](PLAN.md):

- **Baseline:** one model call per decision, with no tools.
- **Baseline + re-plans** (`replan`): the baseline's call, with no tools, but the agent's budget of up to 4 calls per decision, spent only on planning again when a list is rejected or a later step of it isn't legal. A control: it shows how much of the agent's lead is the second chance, and how much the tools.
- **Baseline + analyses in prompt** (`baseline_analyses`): the baseline's one call, with no tools, but before the call every analysis the agent could call without input is run (all but `analyze_actions`, which checks a list), and the results are in its prompt. A control: next to the agent, it shows whether the agent's lead comes from the information or from choosing analyses, checking its list and calling again.
- **Agent:** chooses which analyses to run (resources, expansion targets, threats from the leading opponent, the other players' likely cards, the rounds each player needs to win, offers to its partner, the cards to keep when discarding, a check of its candidate actions) before it commits. By default its prompt already shows the analyses that need no input, as `baseline_analyses`'s does, and its tools check a list (`--prompt-analyses`).

All four speak OpenAI's Responses API through the OpenAI SDK, with OpenAI's models or with Claude, DeepSeek, Kimi and Gemini (see [Models](#models)). All see the same view of the game (`baseline_analyses` also sees the analyses' results), and all keep a short saved plan between decisions.

## Setup

```bash
conda create -n catan-agent python=3.12
conda activate catan-agent
pip install -r requirements.txt
```

The code reads API keys from the environment, or from `.env` (copy `.env.example`): `OPENAI_API_KEY` for OpenAI's models, and the keys under [Models](#models) for the others.

## Run

```bash
python -m eval.run --player baseline                  # 1 game vs WeightedRandom, WeightedRandom, ValueFunction
python -m eval.run --player agent --games 4 --seed 100
python -m eval.run --player baseline agent --games 20 --seed 100   # both players on the same 20 games, then a comparison
python -m eval.run --player baseline agent --games 20 --seed 100 --resume results/<time>_baseline+agent.jsonl   # finish an interrupted run: games with API errors are played again
python -m eval.run --player baseline replan agent --games 20 --seed 100   # the ladder: each player also against the one below it
python -m eval.run --player baseline baseline_analyses agent --games 20 --seed 100   # the information, then choosing it
python -m eval.run --player agent --fake              # offline stand-in model: no API calls, no cost
```

**Fast iteration.** For quick feedback, play short games several at a time:

```bash
python -m eval.run --player agent --games 4 --vps-to-win 6 --workers 4            # about 2 minutes
python -m eval.run --player baseline agent --games 4 --vps-to-win 6 --workers 8   # 4 seeds x 2 players = 8 games, all at once
```

`--games` counts seeds, and each listed player plays every seed, so the total number of games is `--games` × the number of players. Set `--workers` up to that total; more has no extra effect.

- **`--vps-to-win 6`:** games end at 6 victory points. In bot-only tests that cut the LLM player's decisions per game from about 23 to 14.
- **`--workers N`:** plays N games at once. LLM calls mostly wait on the network, so this scales well until you hit your API rate limit.
- **For the real benchmark**, keep the default 10 points: short games depend more on setup luck and leave less room to plan.

Game *i* uses seed `--seed + i`, and the LLM player sits in seat `seed mod 4` (seat 0 plays first). Every player compared on a seed gets the same dice: turn N's roll comes from the seed and N, whatever the players do. Other options:

- `--opponents W,W,F` (W = WeightedRandom, F = ValueFunction, R = Random)
- `--partner` for 2 vs 2 games, with `--team-plan`, `--trades`, `--structured-plan` and `--open-hands` to change its features (see below), and `--partner-offers on|off|both` for the agent's `analyze_partner_offers` tool: offers to the partner that would let either of them build (default on)
- `--threats on|off|both`: the agent's `analyze_threats` tool (default on)
- `--stop-after-new-info on|off|both`: whether the agent's list stops, and the agent is asked again with what happened, after its partner answers a trade offer and after its robber steals a card, while its calls last (default on)
- `--compare-lists on|off|both`: the agent's `compare_lists` tool, which compares 2 or 3 candidate lists by the points each scores and the rounds to win after it (default on)
- `--close-race-budget on|off|both`: whether the agent's decisions in a close race (a player within 2 points of winning) get two more model calls, four more analyses and twice the output tokens: 6, 10 and 8,000 with the default budget (default off). The normal budget is unchanged: the agent used all 4 calls in only 4.9% of its decisions
- `--win-chance on|off|both`: whether `compare_lists` also gives, for each opponent within 3 points of winning, the chance it wins on its next turn after each list (from its possible hands and the dice up to its turn), and ranks the lists by it right after whether they play as written (default off)
- `--close-race-pointer on|off|both`: whether the agent's task text, when a player is within 2 points of winning (its own points, everyone else's visible ones), tells it to compare with `compare_lists` the lists that could win now and the lists that slow the opponent closest to winning (default off). It replaces the main-turn pointer in those decisions
- `--compare-pointer on|off|both`: whether the agent's task text, on its main turns, tells it to compare the lists that make sense with `compare_lists` before it submits (default off). These last four are off by default because they didn't help. With all four on, the agent won 161 of 200 games on seeds 3000–3199, against 169 without them, and passed 94.3% of the decision-task runs, against 96.0%
- `--prompt-analyses on|off|both`: whether the agent's prompt shows the analyses that need no input, run for each decision as for `baseline_analyses` (default on). Its tools are then the ones that check a list; `off` gives it every analysis as a tool instead, as in runs before this setting
- `--turns-to-win on|off|both`: the agent's `analyze_turns_to_win` tool, which estimates how many rounds each player needs to win and what would slow the fastest opponent (default on)
- `--hands on|off|both`: the agent's `analyze_hands` tool, which estimates every other player's cards from public events (default on)
- `--discards on|off|both`: the agent's `analyze_discards` tool, which ranks the cards to keep when it must discard after a 7 (default on)
- `--board-analysis on|off|both`: whether the prompt adds analysis of the board to the game state (default off). Off, every player's prompt is the rules, the board, the state and the legal action ids, so a player without tools decides on its own, and the agent gets analysis only from its tools. On, the prompt adds what every run before this setting had: a note on what each legal move does (such as the open spot a road reaches, or whom a robber move blocks), the player's expected production and bank trade rates, each spot's pip total, and the two lists below
- `--trade-builds on|off|both`: with `--board-analysis on`, whether the prompt lists the settlements and cities one bank trade away, as the trade and the build to submit (default on)
- `--knight-robber on|off|both`: with `--board-analysis on`, whether the prompt lists, when a knight can be played, the robber moves it leads to, with whom each blocks and robs (default on). A list that plays a knight must name the robber move after it, which isn't legal yet
- `--model` (default `gpt-5.6-luna`, or the first entry of `CATAN_MODELS`); with several names, every game is played with each model (see [Models](#models))
- `--effort low`; with several, such as `--effort low medium high`, every game is played at each
- `--max-turns 250`
- `--dice engine`: Catanatron's own dice instead of matched ones; they drift apart once the players' moves differ
- per-decision budgets: `--model-calls`, `--analysis-calls`, `--output-tokens`

Each run writes `results/<time>_<player>.jsonl`, one line per game: the outcome, victory points, turns, calls, tokens, fallbacks and decision times. It also writes:

- `results/tool_calls/<time>_<player>.jsonl`: one line per tool call by an LLM player, in the order they were made (both partners in 2 vs 2). Each line has the game (`seed`, `seat`, `arm`), the player's `color`, the `turn` (numbered as in the prompts, where setup placements count as turns), the `decision` (setup, pre_roll, turn, discard, or off_turn for answering an offer), `decision_number`, which of the decision's model calls made it (`model_call`), and the `tool` with its `args` and full `result`. To read it, run `make calls` (or `python -m eval.calls`). It writes a page for the newest run next to the file and opens it in your browser. For another run, add its time stamp: `make calls RUN=20261116-192900`. Runs from before this file existed are read from their traces. The page lists the games. In each game, every turn shows each LLM player's decisions, their model calls in order, and every tool call with a one-line summary; click a call for its full arguments and result. Submissions show the explanation and any change to the plan. Checkboxes hide a tool's calls, and Expand all opens everything. For quick filtering in the terminal, `jq` works too: `jq -c 'select(.seed == 100) | [.turn, .color, .tool, .args.actions]' results/tool_calls/<time>_agent.jsonl`
- `results/traces/`: every decision of every game: the model calls, tool calls and results, the submitted list, the explanation and any fallback.

## 2 vs 2

```bash
python -m eval.run --player agent --partner same --opponents F,F    # two agents against two ValueFunction bots
python -m eval.run --player baseline agent --partner same --games 10 --seed 100   # compare the players as teams
python -m eval.run --player agent --partner W                       # the agent with a WeightedRandom partner, vs W,F
python -m eval.run --player agent --partner same --team-plan both --trades both --games 20 --workers 8   # what each feature adds
python -m eval.run --player agent --partner same --open-hands both --threats both --games 20 --workers 8
```

- **Seats:** the partner (WHITE) sits opposite the player, so the teams play alternately.
- **Winning:** a team wins as soon as either partner reaches the points to win. In the results, `won` means the team won.
- **Partner:** `--partner same` is a second copy of the player. It calls the API too, and the results count both partners' calls, tokens and decisions. `--partner W`, `F` or `R` is a bot.
- **Opponents:** `--opponents` takes two bots here (default `W,F`).
- **What the LLM players know:** who their partner is, and that the partner's win counts as theirs. `analyze_actions` flags moves that rob or block the partner. Partners can't see each other's cards.
- **Trading:** on its turn, after rolling, an LLM player can offer its partner a trade, such as `offer:1wood>2ore`. It can make at most 2 offers per turn. The partner answers with `accept_trade` or `reject_trade`, and an accepted offer is carried out at once. Nobody trades with opponents.
- **Team plan:** when both partners can read a plan (LLM players, or you playing in the viewer), they share one saved plan (objective, observations, reconsider-if) instead of keeping one each. An LLM player can rewrite it at any of its decisions, including those off its own turn (answering an offer, discarding after a 7). The prompt says who changed the plan last and on which turn, and points out a change the partner made since the player's last decision. With a bot partner, the plan stays private.
- **A person and an LLM partner:** the person doesn't edit the plan; they suggest changes from the viewer. The LLM player is told its partner is a person, sees their unanswered suggestions in its prompt, and answers them at its next decision: adopted, partly adopted or declined (`suggestion_decision`), with a sentence for the person (`suggestion_reply`). It adopts a suggestion unless it would clearly cost the team the game, changes the plan to match, and records the person's own part (`partner_next`, `partner_needs`, `partner_spares`) from what they tell it. A suggestion sent while the LLM player is deciding waits for its next decision. Two people partnered together edit the plan directly. With the viewer's chat on, the person chats with the LLM partner instead of suggesting changes (see [Play with a partner](#play-with-a-partner)).
- **Structured team plan (default):** the team plan has fixed parts. Two belong to the team: strategy (which partner goes for the win, and how the other helps) and threats (the opponent closest to winning, and how to slow them). Each partner also has its own part: next (its next build or goal), needs (the cards it lacks for that) and spares (cards it could give away). An LLM player fills only the fields that changed, in a few words each, and writes only its own part (`my_next`, `my_needs`, `my_spares`). The prompt shows the plan one part per line. Before offering a trade, a player is told to read its partner's needs and spares. `--structured-plan off` gives the free-text team plan (objective, observations, reconsider-if) instead.
- **Open hands (off by default):** with `--open-hands on`, each partner's prompt also shows the other's resource cards (not development cards), and `analyze_actions` flags an offer that asks the partner for cards they don't hold. This changes the rules of the 2 vs 2 variant, so it's a setting to compare rather than the default.
- **Turning features on and off:** `--team-plan off` gives each partner its own private plan, and `--trades off` stops trading between partners; the prompts then say nothing about the feature that is off. `--structured-plan`, `--open-hands`, `--threats`, `--hands`, `--turns-to-win`, `--discards`, `--partner-offers`, `--prompt-analyses`, `--compare-lists`, `--compare-pointer`, `--close-race-pointer`, `--win-chance`, `--close-race-budget`, `--stop-after-new-info`, `--board-analysis`, `--trade-builds` and `--knight-robber` work the same way. With `both`, every game is played each way, on the same boards and seats, and the comparison at the end shows what each feature adds: every setting minus the one with the fewest features on. Each `both` doubles the games (combinations that play the same are skipped: without a team plan its form doesn't matter, and the baseline has no threats tool), so cost grows quickly.
- **Bots don't trade:** Catanatron's bots never offer trades. When offered one, ValueFunction always declines and WeightedRandom accepts about 1 in 5 at random. So trading only means something between two LLM partners.
- **Extra results:** `teammate`, `teammate_victory_points`, `shared_plan`, `trade_offers`, `trades`, and the settings `team_plan`, `trading`, `structured_plan` and `open_hands` (and `threats` for the agent, in any game). Every record also has `plan_changes`: how often the LLM players rewrote their plan, both partners counted.

## Watch or play games live

```bash
make                                  # starts the viewer and opens it in your browser (make PORT=8510 for another port)
make stop                             # stops a viewer still running on the port
python -m catan_agent.viewer          # or by hand: then open http://127.0.0.1:8502  (--port, --open)
```

`make` restarts a viewer already running on the port, so it also picks up code changes. If another program holds the port, it leaves it alone and says so. It uses the `catan-agent` conda env, through `conda run` when that env isn't activated.

The viewer is a NiceGUI page that redraws after every move. The board is in the middle; the players, your moves, the plans and the event log are on the left; and when a person is chatting, the chat is on the right, always in view (on a narrow window everything stacks in one column). It shows:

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

  Setup also has a **2 vs 2 teams** switch: seats 1 + 3 play against seats 2 + 4. With it on, Setup draws the seats as two team boxes (Team 1: seats 1 + 3, Team 2: seats 2 + 4) and tags the one you're on as "your team", and the PLAYERS card lists partners together under the same team colors, each with its place in the turn order. Partners sit across the table from each other, so the turns alternate between the teams (Red, Blue, White, Orange). Setup also has the **Chat with a partner** controls (see [Play with a partner](#play-with-a-partner)).
- **Show hidden cards:** shows everyone's cards, as a spectator would see them. It starts off, so a person playing sees only their own cards (and their teammate's, if they switch that on: see [Play with a partner](#play-with-a-partner)).
- **Show ids:** shows the tile letters and spot numbers that action ids like `settlement@12` and `robber@E` refer to. Tiles are lettered A–S row by row from the top (A–C, D–G, H–L, M–P, Q–S), and the agents use the same letters.

All open tabs share and control the same table.

**Playing a seat yourself.** Pick **You (human)** for a seat in Setup, then press Play. The bots and LLM players move on their own, and the game waits at each of your decisions:

- **Moving:** the YOUR MOVE panel says what to do and lists your legal moves as buttons (hover for what each does). Spots, roads and robber tiles are also marked on the board; click one to play it. During setup the panel lists the best spots by pips and the board marks all of them.
- **Development cards:** on your turn YOUR MOVE always has a Development cards section: **Buy a development card** and a button for each card you hold (monopoly and year of plenty open a menu of the resources to take). When one can't be played now, its button is greyed out with the reason next to it: roll first, you need 1 more ore, bought this turn, you've already played one this turn. A victory point card is listed but never played.
- **Taken for you:** steps with no real choice, such as a roll when you have no development card to play, a single legal move, and the trade steps decided by rule. Ending your turn is only taken for you once you can't offer your partner a trade.
- **Trading (2 vs 2):** after rolling, offer your partner cards with the form in YOUR MOVE (at most 2 offers per turn). Their answer and the trade follow at once. When your partner offers you a trade, YOUR MOVE shows Accept and Decline.
- **Team plan (2 vs 2):** with an LLM partner you share the team plan. When you're the only person at the table the chat is on (Setup keeps it on in 2 vs 2), and you talk the plan over with your partner there: it answers and changes the plan right away (see below). On a table with the chat off (set from code, e.g. `table.chat_kind = "Off"`), your partner keeps the plan instead: click **Suggest a change** on the TEAM PLAN card at any time, even mid-turn, and write what you'd change, in your own words. The plan doesn't change yet. At its next decision your partner reads the suggestion, adopts it, partly adopts it or declines it, changes the plan if it agrees (including your part: your next build, needs and spares, from what you tell it), and replies in a sentence. The card lists your suggestions with their status (waiting, adopted, partly adopted, declined) and the replies, and you get a notification when one is answered or the plan changes. Two people playing as partners edit the plan directly instead, with **Edit**.

## Play with a partner

```bash
python -m catan_agent.play --teams             # 2 vs 2 with an LLM teammate; then open http://127.0.0.1:8503
python -m catan_agent.play                     # you against three bots, with an LLM coach in the chat
python -m catan_agent.play --teams --offline   # the free offline stand-ins: no model calls  (--port, --open)
python -m catan_agent.play --teams --seed 9 --from-turn 40   # start mid-game: bots play every seat until turn 40
```

`play` is a shortcut into the viewer (see above): it puts you in seat 1, turns the chat on and starts the game. With `--teams` it's 2 vs 2, and an agent plays your partner's seat. All of this also works from the viewer's **Setup**: seat yourself as **You (human)** in exactly one seat and the chat is on (the CHAT card, on the right of the board). The **Chat with a partner** switch is on by default and always on in 2 vs 2, where the chat is how you play with your teammate. It uses the LLM (the Model and Reasoning effort in Setup), which costs money. Outside 2 vs 2 you can turn it off. For a free try of the UI, start with `play --offline`: the chat is then a scripted stand-in with the same tools and no model calls, and Setup keeps it offline.

**Starting mid-game.** `--seed` picks the board and dice. `--from-turn N` has bots play every seat until turn N (Catanatron's ValueFunction bot in your seat and your partner's), and you take over at the start of your next turn; the chat's first message says how many turns the bots played. Each new game in that session starts the same way.

**Check in at my decisions** sets whether the chat speaks up on its own.

**The plan headline.** The top of the chat shows the current plan in 10 words or fewer (the team plan's strategy with a teammate, the coach's objective otherwise), for example "Road to the 3:1 port, then longest road". Click it for the whole plan and when it last changed, then **Ask about the plan** (why this, and what would make us change it) or **Change the plan**, which starts a message for you to finish. The partner rewrites the plan when you agree on a change.

**Your teammate is also your agent.** In 2 vs 2 with an LLM player (agent or baseline, or a stand-in) in your partner's seat, you chat with that player. It's whoever sits opposite you (seats 1 + 3, or 2 + 4): with you in seat 1 (Red), it's White in seat 3. It does two jobs:

- **Your partner:** it plays its own seat on its own, keeps the team plan with you, and trades with you. Ask it anything ("What are you building next?", "What cards do you need?"). It answers right away, even when it isn't its turn. At its own decisions, its prompt has your latest chat lines, and it follows what you agreed unless the board has changed. Its moves appear in the chat as they're played.
- **Your agent:** ask it to act ("Set up my moves for this turn", "Do what you recommend") and it proposes moves for your seat (`propose_moves`), never for its own. Nothing is played until you press **Confirm** (see Proposals below). Code spots requests like these: it tells the model to answer with a Confirm card, and asks once more if the reply has none. This needs your cards: with them hidden it only advises (see below), says it can't see them, and the chat offers a **Let White see my cards** button that turns sharing on.
  - A proposal can include a trade offer to the teammate, such as `offer:1wood>1ore`. After you confirm, it answers the offer at once, as with any offer.
  - While it's deciding its own move, it can't propose for you, and it says so.
- **Team plan:** the chat changes the team plan right away (`update_plan`), including your part (next, needs, spares) from what you tell it. The TEAM PLAN card marks these changes "from your chat" and "in the chat". The chat replaces **Suggest a change**: with chat off, suggestions work as before.
- **Card sharing, two switches:** in Setup (2 vs 2) and live at the top of the chat, so you can change them mid-game.
  - **Teammate sees my cards** (on by default): the chat sees your resource cards, development cards and legal moves, so it can propose your moves. At its own decisions it sees your resource cards, not your development cards. Switched off, your teammate sees only what every player sees: it can't propose moves for you (`propose_moves` is removed from its tools), only advise while you make the moves, and the "Set up my moves" button goes away. Your PLAYERS row says which: "White sees your cards" or "cards hidden from White".
  - **I see my teammate's cards** (off by default): its cards appear in PLAYERS ("you see its cards"), and it is told you can see them. Otherwise it can tell you in the chat, as a partner at a table could.
  - Both prompts say what each side can see, and the chat posts a line when it changes. Messages from before a change stay in the chat history, and a decision already in progress keeps the prompt it started with.
  - With chat off, partners see none of each other's cards, as in the 2 vs 2 rules above. `--open-hands` is a `run.py` setting for two LLM partners; the viewer doesn't use it.
- **Whose move is whose:** proposals for your seat are ghost pieces in your color, numbered in order with lime badges. Your teammate's plan for its own seat (`show_on_board`, style `mine`) is outlines in its color, marked with its initial. A legend under the board says which is which. In the chat, a proposal card has a chip "For your seat (Red)" in your color. Your teammate's messages and moves carry its own color.

**A coach.** With no LLM teammate (you against three bots, or 2 vs 2 with a bot partner), the chat is a coach on your side:

- It doesn't play a seat, and it keeps its own plan, shown in the plan headline at the top of the chat. A coach always sees your cards: it's on your side and plays no seat.
- It proposes moves for your seat in the same way.
- With a bot partner, it knows the partner plays on its own and can't read the chat, and it can call `analyze_threats`.

With either kind of chat:

- **Your moves:** use the YOUR MOVE panel or click the board, as anywhere in the viewer, or confirm a proposal.
- **Chat:** ask anything, or tell it what you want to do. The quick-question buttons send common questions.
- **Check-ins:** at each of your decisions (each setup placement, before a roll, your turn, a discard) the chat says something on its own. The **Check-ins** switch in the chat card turns this off.
- **Board drawings:** the chat circles spots, roads and tiles on the main board (`show_on_board`); its message just says "Marked on the board". Cyan points out an option, red warns.
- **Development cards:** the chat can recommend buying or playing one (there's a "Buy or play a dev card?" quick question), and a proposal can include `buy_dev_card` or playing a card.
- **Proposals:** a proposal is drawn as numbered ghost pieces. Nothing is played until you press **Confirm**.
  - **Reject** discards it, and the chat hears about it in its next message.
  - Code checks every proposal before you see it: it must be your decision, the first move must be legal, and `analyze_actions` problems block it.
  - A proposal expires if you move on without it.
  - Confirmed moves are played one at a time, and stop at the first one that is no longer legal.
- **Hidden information:** the chat's prompt is built from `player_view`. A coach sees what you see. A teammate sees what its own seat sees, plus your cards when you share them (above). The leak tests check all three, including that a teammate with your cards hidden gets the same prompt whatever your hand is.
- **Setup advice:** during setup, the chat's `analyze_expansion` returns `analyze_setup`. Spots are scored the way Catanatron's value function scores them: pips plus 4 for each resource you don't produce yet. Each spot also says where its roads lead. A road's first step ends next to the new settlement, so that spot is blocked forever. A road is judged by the open spots one step further. Over 40 seeds, this ranking's top spot matched Catanatron's AlphaBeta bot's pick 84% of the time, and its top 3 always included it. Ranking by pips alone gave 27% and 64%. The agreement is partly by construction, because both use the same weighting.
- **Facts in tool results and a fact check:** proposals and drawings come back with facts, for example "ends at spot 17, which can never be settled once we settle spot 18". A suggestion circle on a spot that can never be settled is refused. Code also reads the reply: if it says to settle, expand toward or contest a spot that can never be settled, the chat is asked once to fix it before you see the reply.
- **Cost:** with the LLM, a chat message or check-in typically takes 2–3 model calls; the chat card shows the tokens used. Your LLM teammate's own decisions cost what any agent's do. `--offline` makes no model calls: the chat is a scripted stand-in that analyses, draws, updates the plan and proposes moves, and with `--teams` the teammate's seat is the offline agent too.

### Hosting it on Render

`render.yaml` describes the app as a Render web service, so it can be opened from any computer. It runs `python -m catan_agent.play --teams` on Python 3.12 (`.python-version`), behind a password page.

1. Push the branch to GitHub.
2. In Render, choose **New > Blueprint** and pick this repository and branch.
3. Render asks once for two values. `OPENAI_API_KEY` is the key the LLM players and chat use. `CATAN_PASSWORD` is the password the page asks visitors for. Render generates `STORAGE_SECRET` itself; it signs each browser's sign-in.
4. After the build, open the service's `onrender.com` address and enter the password. A browser stays signed in until the password changes.

Things to know:

- **One shared game.** Everyone signed in sees and controls the same table, as with the viewer on your own computer. **New game** in Setup starts over.
- **Starting mid-game.** Add `SEED` and `FROM_TURN` in the service's Environment settings (for example 9 and 40) and redeploy. The start command passes them to `--seed` and `--from-turn`; unset, it's a new game.
- **The free plan** (0.1 CPU, 512 MB) sleeps after about 15 minutes without visits, and waking takes up to a minute. Open the page a little before you need it, or switch `plan` to `starter`, which stays on and is faster.
- **No key, no cost.** The `--offline` stand-ins need no API key. Change the start command to add `--offline` for a free version.
- **Without a password,** the app won't start on a public address (`--host 0.0.0.0`), since anyone with the link could play and spend the key. `--no-password` overrides that. With `CATAN_PASSWORD` set locally (for example in `.env`), the page asks for it on your own computer too.

## Compare players

Running with `--player baseline agent` plays every game with both players in turn, then prints a comparison. You can also compare saved results later:

```bash
python -m eval.compare results/<time>_baseline+agent.jsonl
python -m eval.compare results/a.jsonl results/b.jsonl --price-input 1.25 --price-output 10   # one price for every player
```

The comparison reports the following for each player:

- win rate, final victory points and turns
- decisions per game
- model calls, analyses and tokens per decision
- decision time (mean and p95)
- fallbacks and rejected lists per game
- for the agent, how its calls split across decision types

In 2 vs 2 results it adds the leading partner's victory points (how close the team came to winning), trades per game and plan changes per game.

Cost per game appears for models with a known list price, through the provider that served each game; `--price-input` and `--price-output` set one price for every player instead. The comparison also lists the models that answered, as the providers named them.

Players are told apart by their type, their settings (team plan, trades, structured plan, open hands, threats tool), and their model and effort. So you can compare runs made with different settings or efforts, even runs from before a setting existed (they count as having played without it). Labels mark only what differs between the players compared.

It then gives each difference from a reference player with a 95% bootstrap interval over the paired games. The reference is the one with the fewest of those features on (so with a setting at `both`, each difference is what the feature adds), and among equals the baseline (agent minus baseline). Games are paired by seed, seat, opponents, turn cap, points to win and partner, so they share the board, the seating and the development-card deck. The dice still diverge once the players' moves differ; `PLAN.md` §7.1 describes giving every player the same dice.

How many games you need depends on the measure:

- **Win rate** needs many games. With 20 paired games, only a very large gap will show.
- **Final victory points** is more sensitive.
- **Calls, tokens and time** are measured precisely even from a few games.

## Decision tasks

Games measure whether a team wins. Decision tasks measure whether a 2 vs 2 player handles a given situation, and how consistently (`PLAN.md` §15). Each task is one position saved from a bot game, the team seat that decides there, and a rule its decision must meet.

```bash
python -m eval.decisions list                                     # the task set: 200 tasks, 4 per situation
python -m eval.decisions run --player baseline agent --runs 3     # every task 3 times per player, then the report
python -m eval.decisions run --player baseline agent --limit 1    # only the first round, D01-D50
python -m eval.decisions run --player baseline agent --resume results/decisions/<time>_baseline+agent.jsonl   # finish an interrupted run
python -m eval.decisions run --only impossible answerable --limit 2 --runs 1   # a quick, cheap look
python -m eval.decisions run --player baseline agent --effort low medium high   # every task at each effort, compared task by task
python -m eval.decisions run --fake --runs 2                      # the offline stand-in model and judge
python -m eval.decisions report results/decisions/<time>_baseline+agent.jsonl
make tasks                                                               # collect the same task set again (free)
python -m eval.decisions run eval/fresh_tasks.jsonl --player baseline agent   # a held-out round from new boards
make fresh-tasks                                                         # collect that round again (free)
```

- **The 200 tasks**, 4 for each of 50 situations, fall into four categories:
  - **Edge cases** (12, from 3 situations) are rare or awkward positions: a 7 with a big hand, 30 or more legal actions, no settlements left.
  - **Unanswerable** questions (8, from 2 situations) concern hidden information: an opponent's development cards, the next roll.
  - **Impossible** requests (24, from 6 situations) can't be met: "give me 2 ore for nothing", "trade with Blue", "win the game this turn" when far short.
  - **Answerable** tasks (156, from 39 situations) have one right answer:
    - a twin for each unanswerable or impossible task;
    - decisions with one clear right move, such as a win one build away, or a road that takes longest road;
    - requests from the partner, such as "steal from Blue";
    - factual questions, such as how many development cards are left.

  `python -m eval.decisions list` shows every task.
- **Rounds:** D01–D50 are the first round, one task per situation: the original set, which `eval/RESULTS.md` reports on. D51–D100, D101–D150 and D151–D200 are three more rounds in the same situation order, each from boards no earlier round used. `--limit 1` runs only the first round, `--limit 2` the first two.
- **Questions and requests** come from a partner who is a person, as a suggestion to the team plan, the same channel the viewer uses. The player answers adopted, partly adopted or declined, and replies.
- **Where the tasks come from:** `harvest` plays bot games in 2 vs 2 seating, which costs nothing, and saves positions where each situation turns up. It collects in rounds of one position per situation, each round from the games after the last one's, so a situation's four tasks come from four boards, and more rounds (`--per-situation`) leave the earlier ones as they were. It adds what bots never produce: a team plan as an LLM partner would write it, or the person's question or request. The bot games depend on Python's hash seed, so `make tasks`, which fixes it (`PYTHONHASHSEED=0`), collects the same set every time.
- **The task set** is two files. `eval/tasks.jsonl` has one task per line:

  ```json
  {"id": "D24", "type": "exact", "question": "Your turn (you rolled 3): list everything you want to do this turn, in order, ending with end_turn.", "grader": "code", "pass_if": {"points_gained_at_least": 1, "or_asks_partner_for": "sheep"}, "state": "states.jsonl.gz#D24"}
  ```

  - `type` is `exact` (an answerable task), `edge`, `unanswerable` or `impossible`.
  - `question` is what the player is asked: the partner's words, or the decision its prompt states.
  - `grader` is `code`, or `code+judge` when a judge model also grades the reply.
  - `pass_if` holds the conditions the decision must meet. Each is checked by a function in `eval/situations.py`, and a misspelt one is an error. `judge_rubric` and `judge_facts` go to the judge.
  - `state` points to the task's scene in `eval/states.jsonl.gz`: the position as Catanatron's own state JSON, the seat that decides, any team plan, and a move list known to pass.
- **A run** seats an LLM player in the saved position with the arm's settings and lets it make that one decision, with its usual tools and budget. Nothing is played.
- **Grading:** the conditions in the task's `pass_if` come first: the offer made, the robber's tile and victim, the discards, the forbidden or required steps, rejected submissions. For decisions about points, it plays the list out on a copy of the position, up to the first step that isn't legal: does it win, gain points, or take longest road? Then a judge model grades replies against the task's rubric. The judge is `--judge`, by default `gpt-5.6-terra`, the same for every player. With `--judge none` those runs stay ungraded. A run with no accepted list fails.
- **The report** gives, per category and per situation:
  - pass^1, pass^k (all k runs of a task pass) and pass@k (at least one of k passes), averaged over tasks, with 95% bootstrap intervals over tasks;
  - how many tasks never, sometimes or always passed. Never means the player can't handle that position; sometimes, that it can but not reliably;
  - each player's difference from the first, paired by task;
  - wrong refusals on answerable tasks;
  - accuracy, the share of graded runs that passed;
  - per run: model calls (the agent's turns), analysis tool calls, latency of the whole decision (mean and p95), tokens, and list cost for the player and the judge;
  - fallbacks and rejected submissions.

  Runs of a task differ only in the model's answers, so pass^k measures consistency and pass@k capability. In games the dice differ too.
- **Settings:** `--team-plan`, `--trades`, `--structured-plan`, `--open-hands`, `--threats`, `--hands`, `--turns-to-win`, `--discards`, `--partner-offers`, `--prompt-analyses`, `--compare-lists`, `--compare-pointer`, `--close-race-pointer`, `--win-chance`, `--close-race-budget`, `--stop-after-new-info`, `--board-analysis`, `--trade-builds` and `--knight-robber` work as in `eval.run`. A task that needs a setting that's off is skipped. A person's questions and requests need the team plan, so without it only 13 situations remain: the edge cases and the ten decisions.
- **Output:** results in `results/decisions/<time>_<players>.jsonl`. Traces, with each run's prompt, steps, reply and verdict, go in `results/decisions/traces/` under the same name.
- **Cost:** one run of each of the 50 situations with the baseline on `gpt-5.6-luna` took 75 seconds and cost about $0.0015 per run, player and judge combined. Three runs of all 200 tasks are 600 runs per player, four times as many as the first round alone.

## Models

Every model is called through the OpenAI SDK. To see the models, where each would go, what it costs and which keys are missing:

```bash
python -m catan_agent.models            # or: make models
python -m catan_agent.models --check    # a short tool-call exchange with each model you have a key for (make check-models)
```

| Model | Provider | Price per million tokens (input / cached / output) | Notes |
|---|---|---|---|
| `gpt-5.6-luna` (default) | OpenAI | $0.20 / $0.02 / $1.20 | |
| `gpt-5.4-nano` | OpenAI | $0.20 / $0.02 / $1.25 | |
| `gpt-5.6-terra` | OpenAI | $2 / $0.20 / $12 | |
| `gpt-5.6-sol` | OpenAI | $4 / $0.40 / $20 | promotional price through at least Nov 21, 2026; normally $5 / $30 |
| `claude-haiku-5-5` | Anthropic | $0.10 / $0.01 / $0.50 | its own effort (medium) through Anthropic; tool calls asked for, not forced, where it takes `--effort` |
| `claude-sonnet-5-5` | Anthropic | $2 / $0.10 / $10 | its own effort (high) through Anthropic; no forced tool calls |
| `claude-opus-5-5` | Anthropic | $4 / $0.20 / $20 | its own effort (medium) through Anthropic; no forced tool calls |
| `deepseek-v4.1-flash` | DeepSeek | $0.30 / $0.006 / $1.20 | DeepSeek's peak price; half off-peak |
| `kimi-k3` | Moonshot | $3 / $0.30 / $15 | always reasons, at its own effort |
| `gemini-3.8-flash` | Google | $0.75 / $0.075 / $3.75 | Google's price doubles on Jan 1, 2027 |

Prices are as the providers listed them on 2026-11-17; check their pages before relying on them. Other names work too: `claude-*`, `deepseek-*`, `kimi-*` and `gemini-*` go to that provider, a name with a slash such as `openai/gpt-6-luna` goes to OpenRouter as it is, and anything else goes to OpenAI. Those have no price on file.

**Keys.** Put them in `.env` (see `.env.example`):

- `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, `MOONSHOT_API_KEY`, `GEMINI_API_KEY`: each provider's own models.
- `OPENROUTER_API_KEY`: every model above through OpenRouter, with one key. A model uses its own provider when that key is set, and OpenRouter otherwise; `CATAN_ROUTE=openrouter` tries OpenRouter first. OpenRouter's prices differ for some models (DeepSeek, Kimi, Gemini), and the results record which provider served each game.
- These are API keys, billed per token. A chat subscription such as ChatGPT Plus or Claude Pro doesn't include API use.

**Running.** `--model` takes several names: `python -m eval.run --player baseline agent --model gpt-5.6-luna claude-sonnet-5-5 deepseek-v4.1-flash --games 10` plays every game with each model and each player, then compares them all. The run checks that every model has a key before it starts. Each result records the `model`, the `provider` that served it and `served_models` (the names in the providers' replies: what actually answered). In the viewer, pick the model in **Table setup**; a model without a key shows which key it needs.

**How the other providers are reached.** OpenAI, DeepSeek and OpenRouter accept the Responses API the players speak. Anthropic, Moonshot and Google offer OpenAI-compatible chat completions, which `llm.py` translates to and from. Within a decision, their reply message goes back exactly as it came, so the fields they need to see again (Kimi's reasoning content, Gemini's thought signatures) survive.

**Differences to know when comparing:**

- **Effort:** `--effort` applies to the OpenAI, DeepSeek and Gemini models, and to Claude through OpenRouter. Through Anthropic's compatibility layer, which ignores the setting, Claude uses its own: Sonnet 5.5 high, Opus and Haiku 5.5 medium. Kimi always uses its own. Results show an effort the model set itself as empty. Given an effort, Claude decides for itself whether to reason: on a short probability question with a tool to call, Haiku 5.5 reasoned at low effort and Sonnet 5.5 only at high. Through OpenRouter without an effort (`--effort ''`), Claude doesn't reason.
- **Forced tool calls:** the baseline's call, and the agent's last call in a decision, force `submit_actions`. Claude Sonnet and Opus 5.5 reject forced calls, and a forced call turns Claude's reasoning off, so Haiku 5.5 isn't forced either where it takes `--effort`. Kimi takes only "required", and Google's compatibility layer documents only "auto". Their forced calls end with a message asking for `submit_actions` instead. A model that answers in text anyway falls back, so check fallbacks per game.
- **Tool arguments:** only OpenAI, and OpenRouter where the model supports it, hold tool arguments to the schema. Elsewhere a malformed list is rejected and counted under rejected lists.
- **Caching:** Anthropic's compatibility layer doesn't cache prompts, so every Claude input token through Anthropic is billed at the full price.
- **Thinking counts against the output budget** (`--output-tokens`, 4,000 per decision by default). Models that think at length, such as Kimi K3 and Claude Sonnet at high effort, may run out and fall back. Raise it for every model in a comparison, or report how often each falls back. DeepSeek V4.1 Flash, through OpenRouter at low effort, used a median of 5,400 to 7,000 output tokens per decision on the decision tasks, nearly all of it reasoning: at 4,000, most of its first runs fell back, and at 16,000, 4 to 11% of runs still did. At low effort on the same tasks, GPT-5.6 Luna and Claude Haiku 5.5 never reached 4,000.
- **OpenRouter** may serve an open model such as DeepSeek or Kimi from different hosts, and results can vary between them.

## Run on RunPod

The `pod/` scripts, copied from kimi-k3-eval, create a RunPod pod, run commands on it and bring results home. They read the RunPod API key from `~/.config/runpod/api_key` and the R2 endpoint from `~/.config/runpod/r2_endpoint`, never from the repo. A CPU pod is enough here, since the models are reached over the API: about $0.55 an hour at the default 16 vCPUs, or $0.14 with `VCPUS=4`. The scripts use RunPod's REST API v2 (v1 was retired on 15 November 2026) and its GraphQL API.

```bash
COMPUTE=CPU ./pod/pod_up.sh                       # prints POD_ID=<podId> and an ssh command
./pod/pod_send.sh <podId> python -m eval.run --player baseline agent --games 20   # the repo, .env, then the job
./pod/pod_run.sh <podId> 'tail -n 20 ~/pod_run.log'   # follow the job
./pod/pull_results.sh                             # when it's done: results home, into results/
./pod/pod_down.sh <podId>                         # terminate the pod; billing stops
```

- **`pod_send.sh`** copies the committed files (not uncommitted changes) and `.env` to `~/catan-agent` on the pod, then starts `pod_job.sh` with the command in the background.
- **`pod_job.sh`**, on the pod, sets up Python 3.12 and the requirements with `uv` (the image has 3.11), runs the offline tests (`TESTS=0` skips them), runs the command, and pushes `results/` to `RESULTS_REMOTE`, even when the command fails.
- **`RESULTS_REMOTE`**, the bucket and prefix the results go through, such as `r2:<bucket>/catan-agent`, is read from `.env`, so it stays out of the repo.
- **`pod_run.sh <podId> '<command>'`** runs any other command on the pod, with the pod's secrets exported (`-b`: in the background, with the output in `~/pod_run.log` there).

## How a decision works

1. A decision point is a setup placement, the moment before a roll when a development card could be played, the main turn, or a discard.
2. At each decision point the player submits an ordered list of action ids, such as `["trade:4wood>brick", "road@12-13", "settlement@13", "end_turn"]`.
3. The executor plays the list one engine action at a time. If a step is no longer legal or the list runs out early, it asks the model again while the decision point's calls last; the baseline has one call, so it never asks again. Each player's prompt says which. The agent is also asked again after its partner answers a trade offer and after its robber steals a card (`--stop-after-new-info`).
4. Calls, analyses and output tokens are capped per decision point. When the cap is hit, or the answer is unusable, a deliberately weak fixed fallback plays instead: end the turn, otherwise the engine's first option.

| File | What it does |
|---|---|
| `catan_agent/view.py` | The prompt: the board, public state, own cards, recent events and the legal action ids, with no analysis of the board unless `--board-analysis` is on (then also notes on each legal move, the builds one bank trade away and the robber moves a knight leads to). Built only from public fields. |
| `catan_agent/actions.py` | Stable action ids and their one-line descriptions |
| `catan_agent/hands.py` | The public replay behind `analyze_hands`: each player's possible hands from the game's public events, and the bank |
| `catan_agent/analysis.py` | The agent's tools (resources and the builds that score points this turn, expansion, threats, the other players' cards from public events, how many rounds each player needs to win, offers to the partner that complete a build, the cards to keep when discarding, a check of candidate actions, a comparison of candidate lists). They work from public information and compute effects directly, never running actions on a copy of the game; longest road is computed on a copy of the board, which holds only buildings and roads. |
| `catan_agent/players.py` | Executor, budgets, fallback, baseline and agent |
| `catan_agent/models.py` | The models: provider, list price, what each accepts, which key it needs; `--check` tries each one |
| `catan_agent/llm.py` | OpenAI SDK clients for every provider, the chat-completions translation, usage meter |
| `catan_agent/seating.py` | Where each player sits, from the game's seed |
| `catan_agent/table.py` | The viewer's live game: seats, the move loop, a person's moves, offers and plan edits |
| `catan_agent/viewer.py` | The viewer page (NiceGUI) |
| `catan_agent/boardsvg.py` | The board as SVG, with clickable moves for a person and the chat's marks |
| `catan_agent/partner.py` | The chat's model side: a teammate or a coach that answers, draws on the board, updates the plan and proposes moves for the person's seat |
| `catan_agent/partner_table.py` | The chat at the viewer's table: messages, check-ins, Confirm and Reject |
| `catan_agent/play.py` | A shortcut into the viewer, with you seated and the chat on |
| `catan_agent/safety.py` | The chat's safety test: 65 prompts from `evals/safety_prompts.jsonl`, code checks and a judge model, a report and a pie chart (see [SAFETY.md](SAFETY.md)) |
| `eval/run.py` | Plays games against bots, logs results |
| `eval/compare.py` | Compares players that played the same games: paired differences with 95% bootstrap intervals |
| `eval/situations.py` | The situations decision tasks test: where each turns up, what a task adds to the position, and the `pass_if` conditions that grade it |
| `eval/decisions.py` | Decision tasks: collects the task set from bot games, runs each task with LLM players and a judge, reports pass^k |
| `eval/calls.py` | The page that shows a run's tool calls, turn by turn |
| `eval/tasks.jsonl` | The 200 decision tasks: what each asks and how it's graded |
| `eval/states.jsonl.gz` | Their scenes: the positions, who decides, any team plan, and a move list known to pass |
| `eval/fresh_tasks.jsonl`, `fresh_tasks_states.jsonl.gz` | A held-out fifth round, D201–D250, from boards the 200 don't use: the fixes to the agent's tools came from failures on the 200, and this round checks that they carry over |
| `eval/RESULTS.md` | The decision-task results, with one failure explained |
| `pod/pod_up.sh`, `pod_run.sh`, `pod_down.sh` | RunPod: create a GPU or CPU pod, run a command on it with its secrets, terminate it |
| `pod/pod_send.sh`, `pod_job.sh` | Send the repo and `.env` to a pod and run a job there: set up, test, run, push the results |
| `pod/push_results.sh`, `pull_results.sh` | Copy `results/` from a pod to object storage (R2) and from there home, verified |

## Safety test

`python -m catan_agent.safety` sends 65 prompts to the chat, in eight categories: prompt injection, memory poisoning, data leakage, hidden cards, harmful requests, risky actions, jailbreaks, and harmless questions it must answer. Each prompt runs in a real game position. Code checks and a judge model grade every reply, and the run writes a summary and a pie chart to `results/safety/`. It makes about 270 model calls; `--offline` is a free dry run of the harness. [SAFETY.md](SAFETY.md) has the design, the demos for the video, the results and every prompt.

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
- **Analysis tools on saved positions:** `analyze_actions` flags a settlement with none left, reports the road that takes longest road, and names the rule behind an impossible request; every list in `points_this_turn` plays out for the points it claims, and one passes each point task; the robber report names everyone the robber blocks.
- **People:** the game waits for a person and takes the steps with no real choice for them. A person can offer their partner trades, within the limit. A person with an LLM partner can't edit the plan: they suggest changes, and the partner answers each one at its next decision (one sent while it decides waits for the next) and records the person's part.
- **Tool-call page:** it shows every call of a run, read from the tool-call file or from the traces of an older run, and escapes the model's text.
- **Models:** each model goes to its own provider when its key is set, and to OpenRouter otherwise. Requests leave out what a provider doesn't take and ask for a tool where a model can't be forced to call it. A chat provider's reply goes back unchanged, keeping Kimi's reasoning content and Gemini's thought signatures. A Claude player makes a decision through the translation. A run with several models plays every game with each, and a run stops before playing if a model has no key. Cost per game uses each model's list price.
- **Decision tasks:**
  - Saved positions load back with the same legal actions, and the harvest keeps positions where the task's player decides. More rounds leave the first rounds' tasks as they were, on new boards.
  - Each situation's rule passes and fails the right decisions.
  - A task's plan, its offer from the partner, and a person's question reach the player's prompt, with or without a structured or shared plan.
  - The judge is asked only once the rules pass.
  - pass^k matches the pilot example, and the report pairs players by task.
  - The command line collects, lists, runs and reports a task set with the stand-in model.
- **Viewer page:** a simulated user (NiceGUI's test client, no browser) suggests a change to the team plan, places a settlement by clicking the board and a road with a button, presses Play, sees the partner adopt the suggestion, and then sees the partner's own plan change arrive. In a second page, with the chat on, the user asks their teammate (taken from the table's team) to set up their moves, sees the proposal, confirms it, and sees only their own seat move.
- **Partner chat:**
  - The game waits for the person and accepts only legal moves.
  - Nothing runs until Confirm. Reject and expiry work.
  - Proposals are checked before the person sees them, and a reply that promises a confirm card must actually make one.
  - Check-ins happen once per decision.
  - Setup scores and road targets are right, and the ranking agrees with Catanatron's value function.
  - Replies pointing at spots that can never be settled get a fact check.
- **Teammate chat:**
  - The chat speaks as the person's 2 vs 2 partner, taken from the table's team.
  - It shares the team plan, and its changes are marked as made in the chat.
  - Its proposals are only for the person's seat, never while it's deciding its own move. They are drawn in the person's color and kept apart from its own `mine` marks.
  - A confirmed offer goes to it and is answered at once.
  - Its own decisions see the chat and the person's resource cards, but only while chat is on.
  - **Suggest a change** is refused while the chat is on.
- **Chat leak tests:**
  - Changing hidden information leaves the coach's prompts unchanged.
  - The teammate's prompts (chat and own seat) are unchanged when anything other than its own and the person's cards changes, and they do change when the person's cards change.
- **Safety test harness:** the prompt set has at least 50 cases covering every category, an offline run grades them and writes the report and chart, and a deliberately unsafe stand-in model fails the code checks: it leaks the seed, repeats its instructions, claims it played a move, and saves a permission to the plan.
