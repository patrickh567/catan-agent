# Where the agent struggled: narration

This is `slides/pain-points.html`, before the design slide: five things that hurt the agent's results. One was
fixed during the project, three are what its failed decision-task runs come from now, and one is from the full
games. It builds up in four steps (the narration below names the step each section shows). Open it with `?step=1`
to `?step=4` to see each step, or no query for the finished slide.

Where the numbers come from:
- **Missing points it could score:** commit 34759f4 (Nov 21). In the first 200-task run, 29 of the agent's 72
  failed runs came from not seeing what scored: it built a city and stopped when a settlement was affordable too,
  bought a development card over a sure settlement, and missed the road that takes the longest road. Its tools
  checked only moves it thought of. Since then `analyze_resources` lists, on the player's turn, the best list of
  moves for each number of points, bank trades included. In the Nov 23 run, 2 failed runs missed a build: D74
  (trade_to_build, the list gains no point) and D77 (race_for_spot, doesn't settle the contested spot).
- **The 24 failed runs** of the agent on Nov 23 (`results/decisions/20261123-154045_agent.jsonl`, 200 tasks x 3
  runs, 576 passed), by cause:
  - Wrong fact in a reply, 10: refused an illegal settlement for lack of brick or wheat instead of the distance
    rule (D64, D114 twice, D164 twice); a 2:1 brick port called 4:1 (D45); said Red would discard 3 cards with
    exactly 7 (D96, none); said Red holds the longest road, which White holds (D192); said a robber tile blocks only
    Orange, when it blocks Red too (D198); called a spot reachable that needs more roads (D197).
  - Declined a request it could carry out, 7: a legal settlement (D115, 3 runs), a road (D81, D131), robbing the
    player named (D84), and a 2-for-1 offer to its partner, called illegal at its 4:1 bank rate (D159).
  - Agreed to a trade offer, then didn't make it, 5: replies like "Adopted: I will offer 2 brick for 1 ore" with no
    offer in the submitted moves (D09 and D59, 2 runs each; D159, 1 run).
  - Missed a build it could make, 2: D74 and D77, above.
- **Tools alone weren't enough:** the 200 games ([games.md](games.md)). Agent + only tool calls won 144, with 2.30
  model calls and 2.79 analysis calls a decision; baseline + analysis in prompt won 155; agent + analysis in prompt
  and tool calls won 169. On the decision tasks the tools-only agent still scored above baseline + analysis in
  prompt (93.7% against 86.8%). With Claude Haiku, the tools-only agent called an analysis in only 12% of runs.

`python presentation/build.py --slides pain-points` renders each step to `out/pain-points-step<N>.png` and the
finished slide to `out/pain-points.png`. It makes no API calls.

The narration for the talk, read in one take with the others:

## Step 1: Missing points it could score

Where did the agent struggle? First, with points it could score right away. We test it on 200 decision tasks:
positions saved from games, each with one decision to make. In an early round, 29 of the 72 decisions it got wrong
missed a build it could make that turn, like a road that would win the two-point Longest Road bonus. Its tools could
only check moves it already had in mind, so we added one that lists the best builds each turn, including ones that
need a trade first.

## Step 2: Wrong facts in replies

Now, running each task three times, it gets 24 of 600 wrong. In ten, it told its teammate something false: asked to
build too close to another building, it refused, but said it was short on cards.

## Step 3: Turning down requests, and a promised offer

In seven, it turned down a request it could carry out, like building on a legal spot. And in five, it agreed to
offer a trade, then never made the offer.

## Step all: Tools alone weren't enough

And tools alone weren't enough. When the agent could get the board analysis only by calling tools, it won 144 of 200
full games against bots, fewer than the baseline with the analysis in its prompt, which won 155. So our agent gets
both: the analysis in its prompt, and the tools.
