"""Evaluation of the LLM players (PLAN.md §7-8 and §15). The agent itself is in catan_agent/.

Run each from the repo root:

  python -m eval.run --player baseline agent --games 20     # games against bots, then a comparison
  python -m eval.compare results/<time>_baseline+agent.jsonl   # compare players that played the same games
  python -m eval.decisions run --player baseline agent --runs 3   # the 50 decision tasks: pass^k and pass@k
  python -m eval.decisions harvest --force                  # collect the decision tasks again from bot games (free)
  python -m eval.export_tasks                               # eval/tasks.jsonl: every task with its known answer
  python -m eval.calls                                      # a page with a run's tool calls, turn by turn

situations.py holds the decision tasks' situations and the rule each decision must meet. RESULTS.md has the
results so far.
"""
