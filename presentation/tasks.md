# Decision tasks slide: narration

This is `slides/tasks.html`, the requirements "Non-agentic baseline" and "At least 200 tasks": what a task is (one
moment saved from a bot game, not a whole game), the four players, their pass rates (pass^1, pass^3) on all 200
tasks, and what a decision takes (turns, latency, tokens). The pass rates by kind are below, for questions; the
slide leaves them out. It builds up in three steps (the narration below names the step each section shows). Open
it with `?step=1` to `?step=3` to see each step, or no query for the finished slide. The full games come next, on
`slides/games.html`.

Where the numbers come from: the decision tasks of `eval/tasks.jsonl` (README, "Decision tasks"), run on the merged
code (commit aefd8c7) on Nov 23 with `PYTHONHASHSEED=0` and `python -m eval.decisions run --player baseline` (and
`baseline_analyses`, `agent`, and `agent --prompt-analyses off`), 3 runs of each task, GPT-5.6 Luna at low effort,
the judge GPT-5.6 Terra. Results in `results/decisions/20261123-154039_baseline.jsonl`, `-154042_baseline_analyses`,
`-154045_agent` and `-154048_agent` (agent + only tool calls). The table's metric: pass^1, the share of runs
passed, and pass^3, the share of tasks with all 3 runs right.
- **A task** (`eval/situations.py`): one position saved from a bot game, at a moment when a team seat has to
  decide, and the rule its decision must meet. A task can add what bots never produce: a team plan, or a question
  or request from the partner. The slide's examples: a discard after a 7 (the edge case with a big hand) and a
  partner's request (such as "Trade with Blue for a brick").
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
- **Per decision** (the slide's averages, over each player's 600 runs): turns (model calls) 1.00, 1.00, 2.09, 1.86;
  latency 5.2 s, 4.4 s, 7.8 s, 6.6 s (the decision's wall time, tool calls included); tokens, input plus output,
  4,307, 7,370, 12,443, 13,566 (cached input 2,588, 4,574, 9,067, 10,620; output 418, 331, 551, 431); cost at list
  price without the judge $0.00081, $0.00098, $0.00141, $0.00123. In the order: the baseline, baseline + analysis
  in prompt, agent + only tool calls, agent + analysis in prompt and tool calls.

`python presentation/build.py --slides tasks` renders each step to `out/tasks-step<N>.png` and the finished slide
to `out/tasks.png`. It makes no API calls.

The narration for the 3-minute talk, read in one take with the others:

## Step 1: One moment, not a game

So, does it decide better? Each decision task is one moment saved from a game between bots, not a whole game: the
board and cards at that point, and one decision to make. Code checks each decision, and a judge model grades the
replies. We ran 200 tasks, three times each, and counted the share of runs that pass.

## Step 2: Two baselines

Our baseline asks the model once per decision, with just the board and its cards. It gets 82 percent. Baseline plus
analysis in prompt, the same call with our board analysis added, gets 87.

## Step all: Two agents

The agents can call the model up to four times, checking their moves with tools before they submit them. Agent plus
only tool calls gets 94 percent; agent plus analysis in prompt and tool calls, 96, with all three runs right on 92
percent of tasks. That takes about two model calls and seven seconds a decision, and about 13,600 tokens.
