# Results slide, decision tasks: narration

This is `slides/results-tasks.html`, the requirements "Non-agentic baseline", "At least 200 tasks" and "Edge cases
and unanswerable tasks". It builds up in four steps while the narration below plays, one step per section. Open it
with `?step=1` to `?step=4` to see each step, or no query for the finished slide.

Where the numbers come from: the decision tasks of `eval/tasks.jsonl` (README, "Decision tasks"), run on the merged
code (commit aefd8c7) on Nov 23 with `PYTHONHASHSEED=0` and
`python -m eval.decisions run --player baseline` (and `baseline_analyses`, `agent`, and `agent --prompt-analyses
off`), 3 runs of each task, GPT-5.6 Luna at low effort, the judge GPT-5.6 Terra. Results in
`results/decisions/20261123-154039_baseline.jsonl`, `-154042_baseline_analyses`, `-154045_agent` and
`-154048_agent` (the agent with analyses as tools).
- **The test:** 200 tasks, 50 situations × 4: 156 answerable, 24 impossible requests, 12 edge cases and 8
  unanswerable questions. Code checks every move list; the judge grades replies that the code passes.
- **Pass rates** (pass^1, the share of runs passed): one call 82.3%, analyses then one call 86.8%, the agent with
  analyses as tools 93.7%, the agent 96.0%. The agent minus analyses then one call: +9.2 points, 95% interval
  [+5.5, +13.0]; minus one call: +13.7 [+9.5, +18.3]. All 3 runs right (pass^3): 74.5%, 78.0%, 87.0%, 91.5%.
- **Impossible requests** (24 tasks): one call 76%, analyses then one call 64%, the agent with analyses as tools
  96%, the agent 93%. The widest gap of the four categories.
- **Per decision:** model calls 1, 1, 2.09, 1.86; mean time 5.2 s, 4.4 s, 7.8 s, 6.6 s; cost at list price without
  the judge $0.00081, $0.00098, $0.00141, $0.00123.

`python presentation/build.py --slides results-tasks` renders each step to `out/results-tasks-step<N>.png` and the
finished slide to `out/results-tasks.png`. It makes no API calls.

## Step 1: The test

How well does it decide? We built 200 test decisions from real games: fifty situations, four of each, from builds
and robber moves to a partner's requests, some of them impossible. Code checks every move list, a judge model
grades the replies, and each task runs three times.

## Step 2: One call

One plain model call gets 82 percent right. With our board analyses in its prompt, 87.

## Step 3: The agent

The agent uses the same model and the same analyses, but checks its plan with tools before it acts. It gets 96
percent, and all three runs right on 92 percent of the tasks. The gap is widest when it's asked for a move the
rules forbid: 93 percent, against 64.

## Step 4: What it costs

That takes about twice the model calls of the fixed pipeline: about two seconds more a decision, at about a
tenth of a cent.
