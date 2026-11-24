# Why an agent, not one model call: narration

This is `slides/why-not-baseline.html`, after the problem slide: why an agent, and why not the baseline. It builds up
in three steps (the narration below names the step each section shows). Open it with `?step=1` to `?step=3` to see
each step, or no query for the finished slide.

Where the numbers come from: each player's 200 full games on seeds 3000-3199 ([games.md](games.md) has the files and
the setup). A default move (`LLMPlayer.fallback`, the results' `fallbacks`) is what a player gets when it has no
list of moves it can play: its list was rejected, a later step of it stopped being legal, or the list ran out
before the decision was done. It ends the turn, or plays the engine's first option. The one-call baselines have no
call left to fix a list; the agents get the error back and plan again, up to 4 model calls a decision. Of the
baseline's 1,438 (its traces, `results/traces/20261123-181559_baseline_seed*.json`): 1,107 came when a later step
of its list wasn't legal when its turn came (most often a settlement, 401, or a city, 340), 223 when the first
step wasn't legal, so the list was rejected, 42 when its list ran out, and 66 more in a decision that had already
used its one call. 1,135 ended the turn; most of the rest (208) put the robber on the first tile listed.
- Baseline: 1,438 fallbacks in 10,696 decisions (13.4%), 7.19 a game. It won 20 games.
- Baseline + analysis in prompt: 952 in 9,703 (9.8%), 4.76 a game. Won 155.
- Agent + only tool calls: 88 in 9,602 (0.9%), 0.44 a game, with 2.30 model calls a decision. Won 144.
- Agent + analysis in prompt and tool calls: 20 in 8,834 (0.2%), 0.10 a game, with 1.67 model calls a decision.
  Won 169.

The slide says the agent *can* check its moves because it doesn't always. In the same games (their tool calls,
`results/tool_calls/20261123-044*.jsonl`), agent + analysis in prompt and tool calls called analyze_actions on 47% of
its turns and compare_lists on 3%; agent + only tool calls, 15% and 5%. Lists of two or more moves broke partway
9.8% of the time when the agent hadn't checked them and 1.4% when it had (13.6% and 7.0% for agent + only tool
calls; the agent picks which lists to check, so this is not a controlled comparison). A break sends it back to plan
the rest of the decision, while it has model calls left, rather than to a default move.

`python presentation/build.py --slides why-not-baseline` renders each step to `out/why-not-baseline-step<N>.png` and
the finished slide to `out/why-not-baseline.png`. It makes no API calls.

The narration for the talk, read in one take with the others:

## Step 1: The baseline: one model call

Why an agent? Our baseline calls the model once: no tools, no second try.

## Step 2: It can't fix an illegal move

So an illegal move usually ends its turn: seven times a game.

## Step all: The agent gets a second try

The agent checks its moves and can try again: that's once in ten games.
