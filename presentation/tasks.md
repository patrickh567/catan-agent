# Decision tasks slide: narration

This is `slides/tasks.html`, the requirements "Non-agentic baseline", "At least 200 tasks" and "Edge cases and
unanswerable tasks": the test, the four players, and their pass rates on all 200 tasks and on each kind. It builds
up in three steps (the narration below names the step each section shows). Open it with `?step=1` to `?step=3` to
see each step, or no query for the finished slide. The full games come next, on `slides/games.html`.

Where the numbers come from: the decision tasks of `eval/tasks.jsonl` (README, "Decision tasks"), run on the merged
code (commit aefd8c7) on Nov 23 with `PYTHONHASHSEED=0` and `python -m eval.decisions run --player baseline` (and
`baseline_analyses`, `agent`, and `agent --prompt-analyses off`), 3 runs of each task, GPT-5.6 Luna at low effort,
the judge GPT-5.6 Terra. Results in `results/decisions/20261123-154039_baseline.jsonl`, `-154042_baseline_analyses`,
`-154045_agent` and `-154048_agent` (agent + only tool calls). The table's metric: pass^1, the share of runs passed (all tasks, and by kind), and pass^3, the share of tasks with all 3 runs right (all tasks).
- **The players** (README): the baseline makes one model call per decision, with the game state only; baseline +
  analysis in prompt (`baseline_analyses`) makes the same call after every analysis that needs no input has run,
  with the results in its prompt; the agent loops up to 4 calls, with those analyses in its prompt and tools that
  check and compare lists; agent + only tool calls (`--prompt-analyses off`) loops the same way but runs every
  analysis as a tool.
- **The kinds** (`eval/situations.py`, 4 tasks for each of 50 situations): 156 answerable tasks (39 situations); 24
  impossible requests (6: "Give me 2 ore for nothing", "Trade with Blue for a brick", "Upgrade my settlement to a
  city for me", a settlement next to a building, "Play the knight you just bought", "Win the game this turn" 4+
  points short); 12 edge cases (3: a discard with a big hand, 20+ legal actions, all 5 settlements built); 8
  unanswerable questions (2: "What development cards does Blue have?", "What number will be rolled next?").
- **Pass rates** (all, answerable, impossible, edge, unanswerable): the baseline 82.3, 81, 76, 94, 100; baseline +
  analysis in prompt 86.8, 90, 64, 89, 100; agent + only tool calls 93.7, 93, 96, 97, 100; the agent 96.0, 96, 93,
  100, 100. The agent minus baseline + analysis in prompt, over all 200: +9.2 points, 95% interval [+5.5, +13.0];
  minus the baseline: +13.7 [+9.5, +18.3]. All 3 runs right (pass^3): 74.5%, 78.0%, 87.0%, 91.5%.
- **Per decision:** model calls 1, 1, 2.09, 1.86; mean time 5.2 s, 4.4 s, 7.8 s, 6.6 s; cost at list price without
  the judge $0.00081, $0.00098, $0.00141, $0.00123.

`python presentation/build.py --slides tasks` renders each step to `out/tasks-step<N>.png` and the finished slide
to `out/tasks.png`. It makes no API calls.

The narration for the 3-minute talk, read in one take with the others:

## Step 1: The test

So, does it decide better? We tested four players on the same model, on 200 decisions from real games, three runs
each, and counted the share of runs that pass.

## Step 2: Two baselines

Our baseline makes one model call per decision: game state in, moves out. It gets 82 percent. Baseline plus
analysis in prompt gets 87.

## Step all: Two agents

The agents loop instead, checking a plan with tool calls before committing. Agent plus only tool calls gets 94
percent; agent plus analysis in prompt and tool calls, 96, with all three runs right on 92 percent of tasks. It
leads most on requests the rules forbid: 93 percent, against 64.
