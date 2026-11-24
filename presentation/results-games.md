# Results slide, full games: narration

This is `slides/results-games.html`, the requirement "At least 200 tasks" as full games: success (games won), turns
and latency per condition. It builds up in four steps while the narration below plays, one step per section. Open
it with `?step=1` to `?step=4` to see each step, or no query for the finished slide.

Where the numbers come from: 2 vs 2 games on a RunPod pod, two copies of each player as a team (`--partner same`)
against two Catanatron ValueFunction bots (`--opponents F,F`), matched dice, 10 points to win, GPT-5.6 Luna at low
effort, on Nov 22–23 (UTC), before the merge that lettered the board. `python -m eval.compare <files>` reports each.
- **Seeds 2000–2199** (`results/20261123-021730_baseline+agent.jsonl`, `20261123-032847_baseline_analyses.jsonl`):
  one call 24/200 (12%), analyses then one call 142/200 (71%). Paired by seed: +59 points [+52, +66].
- **Seeds 3000–3199** (`results/20261123-0446*_baseline_analyses+agent.jsonl`, four files of 50 seeds): analyses
  then one call 155/200 (77.5%), the agent 169/200 (84.5%), the agent with analyses as tools 144/200 (72%). The
  agent minus analyses then one call, paired by seed: +7.0 points [−0.5, +14.5]; the agent with analyses as tools:
  −5.5 [−14.0, +2.5]. 200 paired games give an interval of about ±7 points.
- **Per game** (seeds 3000–3199): fallbacks (a decision played by default moves because no list was accepted) 4.8
  for analyses then one call, 0.1 for the agent; cost at list price $0.051 and $0.064; decision time 3.3 s and
  5.4 s; turns 86 and 83.

`python presentation/build.py --slides results-games` renders each step to `out/results-games-step<N>.png` and the
finished slide to `out/results-games.png`. It makes no API calls.

## Step 1: The test

Then full games. Two copies of each player team up against two of Catanatron's bots: two hundred games each, on
the same boards and the same dice, and the first team to ten points wins.

## Step 2: Without the analyses

Without our analyses, one model call won only 24 of its 200 games. With them in its prompt, the same call won 142
of the same 200.

## Step 3: The agent

On another 200 games, the agent won 169, against 155 for the fixed pipeline: 7 points more, though 200 games only
pin that down to within about 7. And it almost never fell back to a default move: once in ten games, against
almost five times a game.

## Step 4: What it costs

Each game cost about 6 cents instead of 5, and the agent took about 5 seconds a decision instead of 3.
