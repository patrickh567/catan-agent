# Overview slide: narration

This is `slides/overview.html`, shown before the problem slide. It isn't a requirement of its own: it gives an
audience that doesn't know Catan just enough to follow the rest (tiles make resources, players trade, buildings
are points, our 2 vs 2 version). It stays general on purpose: no ports, robber or development cards. It builds up
in four steps while the narration below plays, one step per section. Open it with `?step=1` to `?step=4` to see
each step, or no query for the finished slide.

Where the facts come from:
- **The board:** `python presentation/overview_board.py` draws `slides/overview-board.svg` from the same real bot
  game as the why-agent slide (`why-agent-position.json.gz`, seed 10, turn 70), with no marks.
- **The rules:** the base game's, as Catanatron plays them: the dice pick which tiles produce, buildings next to
  them collect, settlements and cities are points, 10 points to win. (Roads score only as the longest road, which
  the slide leaves out.)
- **2 vs 2:** this branch's teammate mode: the person and an LLM teammate (White) against two bots, and the team
  wins when either of them reaches 10 points.

`python presentation/build.py --slides overview` renders each step to `out/overview-step<N>.png` and the finished slide to
`out/overview.png`, and prints each step's word count and an estimated length. It makes no API calls.

## Step 1: Tiles make resources

First, how Catan works. The board is made of land tiles, and each one produces a resource, like wood or wheat.
Every turn the dice pick which tiles pay out, to whoever has built next to them.

## Step 2: Trade for what you're missing

Nobody produces everything, so players trade, and that means talking: making offers, and saying yes or no.

## Step 3: Build to score

You spend your cards on roads, settlements and cities. Settlements and cities are worth points, and the first to
10 wins.

## Step 4: Our version: 2 vs 2

We play two versus two: you, in red, and an AI teammate we call White, against two computer players.
