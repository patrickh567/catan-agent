# Results slide: narration

This is `slides/results.html`, the requirements "Non-agentic baseline", "At least 200 tasks" and "Edge cases
and unanswerable tasks". It builds up in four steps (the narration below names the step each section shows). Open
it with `?step=1` to `?step=4` to see each step, or no query for the finished slide.

Where the numbers come from: the decision tasks of `eval/tasks.jsonl` (README, "Decision tasks"), run on the merged
code (commit aefd8c7) on Nov 23 with `PYTHONHASHSEED=0` and
`python -m eval.decisions run --player baseline` (and `baseline_analyses`, `agent`, and `agent --prompt-analyses
off`), 3 runs of each task, GPT-5.6 Luna at low effort, the judge GPT-5.6 Terra. Results in
`results/decisions/20261123-154039_baseline.jsonl`, `-154042_baseline_analyses`, `-154045_agent` and
`-154048_agent` (the agent with analyses as tools).
- **The test:** 200 tasks, 50 situations × 4: 156 answerable, 24 impossible requests, 12 edge cases and 8
  unanswerable questions. Code checks every move list; the judge grades replies that the code passes.
- **Pass rates** (pass^1, the share of runs passed): the baseline 82.3%, baseline + analyses 86.8%, the agent with
  analyses as tools 93.7%, the agent 96.0%. The agent minus baseline + analyses: +9.2 points, 95% interval
  [+5.5, +13.0]; minus the baseline: +13.7 [+9.5, +18.3]. All 3 runs right (pass^3): 74.5%, 78.0%, 87.0%, 91.5%.
- **Impossible requests** (24 tasks): the baseline 76%, baseline + analyses 64%, the agent with analyses as tools
  96%, the agent 93%. The widest gap of the four categories.
- **Full games** (the last step; `results-games.md` has the sources): of 200 games on seeds 3000–3199, the agent won 169
  and baseline + analyses 155; on seeds 2000–2199, the baseline won 24.
- **Per decision:** model calls 1, 1, 2.09, 1.86; mean time 5.2 s, 4.4 s, 7.8 s, 6.6 s; cost at list price without
  the judge $0.00081, $0.00098, $0.00141, $0.00123.

`python presentation/build.py --slides results` renders each step to `out/results-step<N>.png` and the
finished slide to `out/results.png`. It makes no API calls.

The narration for the 3-minute talk, read in one take (earlier versions are in git history: the full talk in commit
f1b657c, the relaxed 3-minute one in 8905277, the slower professional one in 9e39cfb):

## Step 1: The test

So, does it decide better? We tested four players on the same model, on 200 decisions from real games, three runs
each.

## Step 2: One call

Our baseline makes a single model call per decision: game state in, moves out. It gets 82 percent right. With our
board analyses added to its prompt, 87.

## Step all: The agent

The agents work in a loop instead: they check a plan with tools before committing. The agent reaches 96 percent, or
94 with its analyses only as tools, and handles moves the rules forbid far better: 93 percent, against 64. In 200
full games it won 169, against 155 for the baseline with analyses; the plain baseline won only 24 of another 200.
