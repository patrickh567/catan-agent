# Decision-task results

Results of the decision-task benchmark (`PLAN.md` §15), run on 19 November 2026. The one-call baseline and the tool-using agent each made 3 runs of each of the 50 tasks.

## Setup

- **Tasks:** the 50 decision tasks, now `eval/tasks.jsonl` (D01–D50, the positions in `eval/states.jsonl.gz`), one per situation: 3 edge cases, 2 unanswerable questions, 6 impossible requests and 39 answerable tasks.
- **Runs:** 3 per task and player, so 150 runs per player. A run is one decision on one saved position.
- **Players:** both use `gpt-5.6-luna` at low reasoning effort, with the structured team plan and trading on.
  - **Baseline (one call):** one model call per decision, no tools.
  - **Agent (tools):** up to 4 model calls and 6 analysis tool calls per decision.
- **Grading:** every run gets a code check. For the 23 tasks answered with a reply, the judge (`gpt-5.6-terra`) also grades the reply.
- **Cost:** $0.53 at list prices: $0.23 for the baseline and $0.30 for the agent, judge included.
- **Raw results:** `results/decisions/20261119-164511_baseline+agent.jsonl`, which is not committed. To print the full report again: `python -m eval.decisions report results/decisions/20261119-164511_baseline+agent.jsonl`.

## Results

| Metric | Baseline (one call) | Agent (tools) |
|---|---|---|
| Accuracy (runs passed) | 82% (123 / 150) | 88% (132 / 150) |
| pass^3 | 72% (60–84) | 82% (70–92) |
| pass@3 | 90% (80–98) | 94% (86–100) |
| Turns (model calls) per decision, mean | 1.00 | 1.85 |
| Analysis tool calls per decision, mean | 0 | 2.03 |
| Latency per decision, mean | 4.9 s | 7.1 s |
| Latency per decision, p95 | 7.6 s | 11.4 s |
| Tokens per decision, mean | 4,627 | 9,937 |

Ranges in parentheses are 95% bootstrap intervals over tasks.

- **Accuracy:** the agent passed 6 percentage points more runs. Paired by task, the 95% interval is −1 to +13, so the gain isn't clear with 50 tasks.
- **Cost of the gain:** the agent used about twice the tokens and took about 45% longer per decision.

## By category

| Category | Tasks | Baseline: accuracy / pass^3 / pass@3 | Agent: accuracy / pass^3 / pass@3 |
|---|---|---|---|
| Edge cases | 3 | 78% / 67% / 100% | 100% / 100% / 100% |
| Unanswerable | 2 | 100% / 100% / 100% | 83% / 50% / 100% |
| Impossible | 6 | 78% / 67% / 83% | 94% / 83% / 100% |
| Answerable | 39 | 82% / 72% / 90% | 86% / 82% / 92% |
| All tasks | 50 | 82% / 72% / 90% | 88% / 82% / 94% |

- **Never passed (all 3 runs failed):**
  - Baseline, 5 tasks: fair_offer, partner_city, trade_to_build, double_build and robber_blocks.
  - Agent, 3 tasks: road_for_longest, trade_to_build and double_build.
- **Wrong refusals**, meaning a request it could carry out was declined: baseline 0 of 117 answerable runs, agent 1 of 117.

## One failure, explained: trade_to_build

Both players failed this task in all 3 runs, the same way each time. The agent's trace shows why.

**The position (RED to move, turn 56).**

- RED has 7 of the 10 points it needs, the most at the table.
- RED's hand: 3 wood, 1 brick, 0 sheep, 5 wheat, 1 ore. A settlement costs wood, brick, sheep and wheat, so RED is one sheep short.
- Spot 1 is open and connected to RED's roads. It touches ore 11, wheat 10 and wood 9: 9 pips, the dots on the number tokens, which measure how often a spot produces.
- Trading 4 wheat to the bank for 1 sheep is a legal move.

**The right answer:** trade 4 wheat for a sheep, then settle spot 1, for 8 points this turn.

**What the agent did:** built a road from spot 1 to spot 2 and ended the turn, gaining no points. Its explanation (run 2):

> "Extend RED's longest road to six and secure the route toward the strong spot 2 before ORANGE can contest it. I cannot yet afford the settlement, so I will preserve wheat for future sheep/brick trades."

| What it said | What was true |
|---|---|
| "I cannot yet afford the settlement" | Its own resources tool said: settlement "missing 1 sheep; you produce no sheep: trade for it", and the 4-wheat trade was legal. |
| "the strong spot 2" | Spot 2 is weaker: 7 pips against 9. Its own expansion tool ranked spot 1 first. |
| "before ORANGE can contest it" | Orange can already reach spot 1 without building a road. If Orange settles there, spot 2 is lost too, because the two spots are neighbours. |
| "extend longest road to six" | RED already holds longest road (5 roads against Orange's 4), so a sixth road adds no points. |

**Why it happened.**

- **The tools weren't the problem.** They named the best spot, the one missing card, the trade that gets it, and Orange's threat. The model didn't put these together.
- **The likely cause is that the models choose from the moves that are legal right now.** The settlement only becomes legal after the trade, so it wasn't in the list of legal moves the player saw. The road was in the list, described as "reaches open spot 2", and every one of the 6 runs took it.
- **The models know about bank trades.** Two baseline runs made a 4-wheat trade, but for brick, to pay for the road. They didn't plan "trade, then build".
- **This is an inference from the traces.** The model's hidden reasoning isn't returned.

**A possible fix:** have the analysis tool, or the list of legal moves, also offer builds that become possible after one trade, as a single ready-made option.

The full trace is in `results/decisions/traces/20261119-164511_baseline+agent.jsonl` (task `trade_to_build-s5009-t56-red`, now D24; agent, run 2).

## Baseline without the team plan

This was a separate baseline run with the team plan turned off, also on 19 November 2026 (`results/decisions/20261119-165833_baseline.jsonl`, $0.03). Without the plan, a person's questions and requests can't reach the player. So only the 13 tasks that don't involve a person ran: the 3 edge cases and the 10 decisions. The other two columns are the main run's results on those same 13 tasks.

| Metric | Baseline, no team plan | Baseline, team plan | Agent, team plan |
|---|---|---|---|
| Accuracy (runs passed) | 64% (25 / 39) | 69% (27 / 39) | 77% (30 / 39) |
| pass^3 | 54% (31–77) | 46% (15–77) | 77% (54–100) |
| pass@3 | 77% (54–100) | 85% (62–100) | 77% (54–100) |
| Turns (model calls) per decision, mean | 1.00 | 1.00 | 1.97 |
| Latency per decision, mean / p95 | 4.5 s / 7.8 s | 4.6 s / 8.8 s | 7.2 s / 10.8 s |
| Tokens per decision, mean | 4,193 | 4,416 | 10,442 |

- **Tokens:** the plan adds about 220 tokens per decision.
- **Accuracy:** the plan's effect is +5 percentage points, with a 95% interval of −15 to +26. That is too small to measure on 13 tasks, and these tasks don't depend on the partner's plan anyway.

## Definitions

- **Run:** one decision by one player on one task. Nothing is played after it.
- **Accuracy:** the share of all runs that passed.
- **pass^3:** the share of tasks where all 3 runs passed.
- **pass@3:** the share of tasks where at least 1 of the 3 runs passed.
- **Turns:** model calls per decision. The baseline always makes exactly 1; the agent can make up to 4.
- **Latency:** the player's wall-clock time to decide, without the judge. p95 is the time within which 95% of decisions finished.
- **Tokens:** the player's input plus output tokens per decision, including reasoning tokens and excluding the judge.
