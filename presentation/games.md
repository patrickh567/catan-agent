# Full games slide: narration

This is `slides/games.html`, the requirement "At least 200 tasks" as full games: games won by each of the four
players (the ones `tasks.md` defines), all on the same 200 games. It comes after the decision-tasks slide. It builds
up in three steps (the narration below names the step each section shows). Open it with `?step=1` to `?step=3` to
see each step, or no query for the finished slide.

Where the numbers come from: 2 vs 2 games, two copies of each player as a team (`--partner same`) against two
Catanatron ValueFunction bots (`--opponents F,F`), on seeds 3000–3199 with matched dice (every player gets the
same boards and rolls), 10 points to win, GPT-5.6 Luna at low effort, all at commit bdef921, before the merge that
lettered the board. `python -m eval.compare <files>` reports them.
- **Baseline + analysis in prompt, agent + only tool calls, agent + analysis in prompt and tool calls** (Nov 22–23,
  on a RunPod pod): `results/20261123-044655_baseline_analyses+agent.jsonl` and the three files after it, 50 seeds
  each: 155/200 (77.5%), 144/200 (72%) and 169/200 (84.5%). Agent + analysis in prompt and tool calls minus
  baseline + analysis in prompt, paired by seed: +7.0 points [−0.5, +14.5]; agent + only tool calls: −5.5
  [−14.0, +2.5]. 200 paired games give an interval of about ±7 points.
- **Baseline** (Nov 23, locally, the same command with `--player baseline`):
  `results/20261123-181559_baseline.jsonl`: 20/200 (10%). Baseline + analysis in prompt minus the baseline, paired
  by seed: +67.5 points [+60.5, +74.5] over 200 games.

`python presentation/build.py --slides games` renders each step to `out/games-step<N>.png` and the finished slide
to `out/games.png`. It makes no API calls.

The narration for the 3-minute talk, read in one take with the others:

## Step 1: The test

Then full games. Each player played as a team of two copies of itself, against two bots from Catanatron, the
open-source Catan simulator our app runs on. Every player got the same 200 boards and dice rolls.

## Step 2: The baselines

The baseline won 20 of them; baseline plus analysis in prompt, 155.

## Step all: The agents

Agent plus only tool calls won 144, and agent plus analysis in prompt and tool calls, 169.
