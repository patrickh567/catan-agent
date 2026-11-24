# Full games slide: narration

This is `slides/games.html`, the requirement "At least 200 tasks" as full games: success (games won), turns and
latency per player. It comes after the decision-tasks slide, which defines the four players. It builds up in four
steps (the narration below names the step each section shows). Open it with `?step=1` to `?step=4` to see each
step, or no query for the finished slide.

Where the numbers come from: 2 vs 2 games on a RunPod pod, two copies of each player as a team (`--partner same`)
against two Catanatron ValueFunction bots (`--opponents F,F`), matched dice, 10 points to win, GPT-5.6 Luna at low
effort, on Nov 22–23 (UTC), before the merge that lettered the board. `python -m eval.compare <files>` reports each.
- **Seeds 2000–2199** (`results/20261123-021730_baseline+agent.jsonl`, `20261123-032847_baseline_analyses.jsonl`):
  the baseline 24/200 (12%), baseline + analysis in prompt 142/200 (71%). Paired by seed: +59 points [+52, +66].
- **Seeds 3000–3199** (`results/20261123-0446*_baseline_analyses+agent.jsonl`, four files of 50 seeds): baseline +
  analysis in prompt 155/200 (77.5%), the agent 169/200 (84.5%), agent + only tool calls 144/200 (72%). The agent
  minus baseline + analysis in prompt, paired by seed: +7.0 points [−0.5, +14.5]; agent + only tool calls: −5.5
  [−14.0, +2.5]. 200 paired games give an interval of about ±7 points.
- **Per game** (seeds 3000–3199): fallbacks (a decision played by default moves because no list was accepted) 4.8
  for baseline + analysis in prompt, 0.1 for the agent; cost at list price $0.051 and $0.064; decision time 3.3 s
  and 5.4 s; turns 86 and 83.

`python presentation/build.py --slides games` renders each step to `out/games-step<N>.png` and the finished slide
to `out/games.png`. It makes no API calls.

The narration for the 3-minute talk, read in one take with the others:

## Step 1: The test

Then full games: two copies of each player against two of Catanatron's bots, 200 games each, same boards and dice.

## Step 2: The baselines

The baseline won only 24 of 200; baseline plus analysis in prompt won 142 of the same games.

## Step all: The agent

On another 200, agent plus analysis in prompt and tool calls won 169, against 155 for baseline plus analysis in
prompt, and it almost never fell back to a default move.
