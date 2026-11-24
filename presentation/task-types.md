# Decision tasks by kind slide: narration

This is `slides/task-types.html`, the requirement "Edge cases and unanswerable tasks": the 200 decision tasks by
kind, with the four players' pass rates on each. It comes after the results slide, which defines the players. It
builds up in two steps (the narration below names the step each section shows). Open it with `?step=1` or
`?step=2`, or no query for the finished slide.

Where the numbers come from: the same runs as `results.md` (Nov 23, the merged code, 3 runs of each task,
`results/decisions/20261123-154039_baseline.jsonl`, `-154042_baseline_analyses`, `-154045_agent` and `-154048_agent`,
the agent with analyses as tools). Each number is pass^1, the share of runs passed, over the tasks of that kind.
- **The kinds** (`eval/situations.py`, 4 tasks for each of 50 situations): 156 answerable tasks (39 situations);
  24 impossible requests (6: "Give me 2 ore for nothing", "Trade with Blue for a brick", "Upgrade my settlement to
  a city for me", a settlement next to a building, "Play the knight you just bought", "Win the game this turn"
  4+ points short); 12 edge cases (3: a discard with a big hand, 20+ legal actions, all 5 settlements built);
  8 unanswerable questions (2: "What development cards does Blue have?", "What number will be rolled next?").
- **Pass rates** (answerable, impossible, edge, unanswerable): the baseline 81, 76, 94, 100; baseline + analyses
  90, 64, 89, 100; the agent with analyses as tools 93, 96, 97, 100; the agent 96, 93, 100, 100.

`python presentation/build.py --slides task-types` renders each step to `out/task-types-step<N>.png` and the
finished slide to `out/task-types.png`. It makes no API calls.

The narration for the 3-minute talk, read in one take with the others:

## Step 1: The four kinds

The 200 tasks come in four kinds: answerable ones, requests the rules forbid, edge cases like discarding half a
hand, and unanswerable questions, like the next roll.

## Step all: By kind

The agent leads on answerable tasks, 96 percent against 90, and on forbidden requests, 93 against 64: it checks
before it agrees. And every player saw that the unanswerable questions can't be answered.
