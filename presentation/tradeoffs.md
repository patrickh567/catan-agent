# Tradeoffs and limits slide: narration

This is `slides/tradeoffs.html`, the closing slide: the "final discussion of measured tradeoffs and limitations" in
PLAN.md. Each row of the chart is the agent minus baseline + analysis in prompt (one call, with the analyses in its
prompt), in percentage points, with its 95% interval, paired by task or by game. It builds up in four steps (the
narration below names the step each section shows). Open it with `?step=1` to `?step=4` to see each step, or no
query for the finished slide.

Where the numbers come from (each is in the results files under `results/`, and in the reports the commands print):
- **Tasks, low effort, GPT-5.6 Luna:** +9.2 [+5.5, +13.0], Nov 23 on the merged code (see `tasks.md`). Before the
  merge, the same run gave +7.5 [+4.0, +11.2].
- **Tasks, medium and high effort:** `--effort medium high`, Nov 23 before the merge
  (`results/decisions/20261123-002124_baseline_analyses.jsonl`, `-002127_agent`): +7.7 [+4.7, +11.0] and +6.7
  [+3.3, +10.2]. The agent at low effort minus baseline + analysis in prompt at high effort: +6.5 [+3.7, +9.5]; the
  fixed pipeline at high effort took 15.5 s a decision, the agent at low effort 7.8 s, and cost $0.00216 against
  $0.00123 a decision.
- **Tasks, other models** (Nov 23, before the merge, through OpenRouter, low effort): Claude Haiku 5.5
  (`results/decisions/20261123-1028{29,31,33,35}_*`): +6.0 [+2.7, +9.8]. DeepSeek V4.1 Flash with `--output-tokens
  16000` (`results/decisions/20261123-1030{17,19,21,23}_*`): −5.0 [−9.8, −0.3]; it used a median of 5,400–7,000
  output tokens a decision, nearly all reasoning, and 4–11% of its runs still ran out and fell back (62 of the
  agent's 600).
- **200 full games** (seeds 3000–3199, see `games.md`): +7.0 [−0.5, +14.5].
- **Tasks and games disagree:** agent + only tool calls beat baseline + analysis in prompt on the tasks, +6.8
  [+2.7, +11.0], and lost to it in games, −5.5 [−14.0, +2.5].

`python presentation/build.py --slides tradeoffs` renders each step to `out/tradeoffs-step<N>.png` and the finished
slide to `out/tradeoffs.png`. It makes no API calls.

The narration for the 3-minute talk, read in one take (earlier versions are in git history: the full talk in commit
f1b657c, the relaxed 3-minute one in 8905277, the slower professional one in 9e39cfb):

## Step all: Limits

Finally, the limits. The lead of agent plus analysis in prompt and tool calls over baseline plus analysis in prompt
holds at every reasoning effort we tested, and with Claude Haiku, but not with DeepSeek, which runs out of output
budget. And 200 games measure a win rate only to within about seven points. Thank you!
