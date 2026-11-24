# Tradeoffs and limits slide: narration

This is `slides/tradeoffs.html`, the closing slide: the "final discussion of measured tradeoffs and limitations"
in PLAN.md. Each row of the chart is the agent minus analyses-then-one-call (the fixed pipeline), in percentage
points, with its 95% interval, paired by task or by game. It builds up in four steps while the narration below
plays, one step per section. Open it with `?step=1` to `?step=4` to see each step, or no query for the finished
slide.

Where the numbers come from (each is in the results files under `results/`, and in the reports the commands print):
- **Tasks, low effort, GPT-5.6 Luna:** +9.2 [+5.5, +13.0], Nov 23 on the merged code (see `results-tasks.md`).
  Before the merge, the same run gave +7.5 [+4.0, +11.2].
- **Tasks, medium and high effort:** `--effort medium high`, Nov 23 before the merge
  (`results/decisions/20261123-002124_baseline_analyses.jsonl`, `-002127_agent`): +7.7 [+4.7, +11.0] and
  +6.7 [+3.3, +10.2]. The agent at low effort minus the fixed pipeline at high effort: +6.5 [+3.7, +9.5]; the fixed
  pipeline at high effort took 15.5 s a decision, the agent at low effort 7.8 s, and cost $0.00216 against $0.00123
  a decision.
- **Tasks, other models** (Nov 23, before the merge, through OpenRouter, low effort): Claude Haiku 5.5
  (`results/decisions/20261123-1028{29,31,33,35}_*`): +6.0 [+2.7, +9.8]. DeepSeek V4.1 Flash with
  `--output-tokens 16000` (`results/decisions/20261123-1030{17,19,21,23}_*`): −5.0 [−9.8, −0.3]; it used a median of
  5,400–7,000 output tokens a decision, nearly all reasoning, and 4–11% of its runs still ran out and fell back (62
  of the agent's 600).
- **200 full games** (seeds 3000–3199, see `results-games.md`): +7.0 [−0.5, +14.5].
- **Tasks and games disagree:** the agent with analyses as tools beat the fixed pipeline on the tasks, +6.8
  [+2.7, +11.0], and lost to it in games, −5.5 [−14.0, +2.5].

`python presentation/build.py --slides tradeoffs` renders each step to `out/tradeoffs-step<N>.png` and the finished
slide to `out/tradeoffs.png`. It makes no API calls.

## Step 1: Does it hold up?

Does the agent's lead hold up? Each line here is how far it beats the fixed pipeline, with how sure we are of
that. On the tasks, it's 9 points.

## Step 2: More thinking isn't the fix

Letting the one call think harder doesn't close the gap. Even at high effort, it trails the agent at low effort,
and takes twice as long to decide.

## Step 3: Other models

With Claude Haiku, the agent still leads, by 6 points. DeepSeek is the exception: it thinks for thousands of
tokens every time, runs out of room, and its agent falls behind.

## Step 4: Limits

And two limits. Two hundred games only pin a win rate down to within about 7 points. And tasks and games can
disagree: the agent that has its analyses only as tools did better on the tasks, but worse in games. So there's
more to test.
