# Why an agent, not one model call: narration

This is `slides/why-not-baseline.html`, after the problem slide: why an agent, and why not the baseline. It builds up
in three steps (the narration below names the step each section shows). Open it with `?step=1` to `?step=3` to see
each step, or no query for the finished slide.

Where the numbers come from: each player's 200 full games on seeds 3000-3199 ([games.md](games.md) has the files and
the setup). A fallback is the default move a player gets when it has no list of moves it can play: its list was
rejected, a later step of it stopped being legal, or the list ran out before the decision was done
(`LLMPlayer.fallback` ends the turn, or plays the engine's first move). The one-call baselines have no call left to
fix a list; the agents get the error back and plan again, up to 4 model calls a decision.
- Baseline: 1,438 fallbacks in 10,696 decisions (13.4%), 7.19 a game. It won 20 games.
- Baseline + analysis in prompt: 952 in 9,703 (9.8%), 4.76 a game. Won 155.
- Agent + only tool calls: 88 in 9,602 (0.9%), 0.44 a game, with 2.30 model calls a decision. Won 144.
- Agent + analysis in prompt and tool calls: 20 in 8,834 (0.2%), 0.10 a game, with 1.67 model calls a decision.
  Won 169.

`python presentation/build.py --slides why-not-baseline` renders each step to `out/why-not-baseline-step<N>.png` and
the finished slide to `out/why-not-baseline.png`. It makes no API calls.

The narration for the talk, read in one take with the others:

## Step 1: The baseline: one call

So why an agent, and not one model call? Our baseline gets the game state and returns a list of moves in a single
call, with no tools to check the board and no second try.

## Step 2: One call can't fix its moves

When that list is rejected, or breaks partway through, the engine just ends its turn: seven times a game, over two
hundred games. Even with our board analysis in its prompt, it's almost five.

## Step all: The agent checks, then plays

The agent checks before it plays. It calls tools on your cards, the open spots and the threats, and when a list is
rejected, it gets the error back and fixes it, so it falls back about once in ten games.
