# Why-agent slide: narration

This is `slides/why-agent.html`, the requirement "Why it needs an agent (why one call or a fixed pipeline falls
short)". It builds up in four steps (the narration below names the step each section shows). Open it with `?step=1`
to `?step=4` to see each step, or no query for the finished slide.

Everything on it is real:
- **The position** comes from a seeded 2 vs 2 game (seed 10, turn 70, Red's turn after the roll), found by
  `presentation/why_agent_runs.py`'s search and saved in `why-agent-position.json.gz`. Red holds 7 wood, 1 brick,
  1 sheep, 3 ore and no wheat, and produces no wheat. A road and a settlement need 2 wood, 2 brick, 1 sheep and 1
  wheat. The bank (4:1) covers one of the missing cards, not both, and White holds the only other brick Red can
  get. Spot 16 (wheat 5, sheep 4, brick 10: 10 pips) is one road away for Red and for Blue. The settlement
  works this turn: offer White 1 ore (or wood) for its brick, trade 4 wood for wheat, road 5-16, settlement 16.
  `python presentation/why_agent_board.py` draws the board and prints these facts.
- **The runs** are from Nov 22: `python presentation/why_agent_runs.py --runs 3 --message "Can I get a
  settlement down this turn? Set it up for me."`, logged in `why-agent-runs.jsonl`. Both players get the same
  model (gpt-5.6-luna), system prompt and game state. White is the app's real chat; the one call has no tools, and
  its move list goes through the same Confirm-card check. The slide shows run 2 of each from the last batch
  (13:32). Replies and moves are quoted from the traces, trimmed only at the ellipsis; the check lines summarize
  each tool's result.
- **The record, honestly.** We ran the question in three batches of 3 + 3, changing White's code between them:
  - Before any change: one call 0 of 3, White 0 of 3 with the settlement on the card. White found the plan in
    words twice but couldn't put it together.
  - We then made `analyze_actions` say, when a build is short of cards White holds, which offer would fix it
    (`catan_agent/analysis.py`, tested in `tests/test_teams.py`): one call 0 of 3, White 1 of 3.
  - We then told White to check a build with `analyze_actions` before saying it can't be done this turn: one
    call 0 of 3, White 1 of 3.
  - Over the three batches, one call said no 5 times, proposed a plan the check refused 3 times (it can't afford
    it), and once gave the plan in words only. White's misses never tested the settlement, or tested a spot
    without the bank trade first, or left the offer off the card.
- **Cost:** in the runs on the slide, the one call took 1 model call, 6 seconds and about 5.7k tokens; White took
  5 model calls, 11 seconds and about 37k tokens (34k of them cached), about 6×.

`python presentation/build.py --slides why-agent` renders each step to `out/why-agent-step<N>.png` and the finished
slide to `out/why-agent.png`, and prints each step's word count and an estimated length. It makes no API calls.

The narration for the 3-minute talk, read in one take (earlier versions are in git history: the full talk in commit f1b657c,
the relaxed 3-minute one in 8905277, the slower professional one in 9e39cfb):

## Step 1: The request

Why an agent? Here's a real position: Red asks its teammate, White, whether it can build a settlement this turn.

## Step all: A loop, not one call

A single model call, with the same prompt and cards, says next turn: it can't check the arithmetic. White checks
its plan with tools, finds it one brick short, sees that it holds that brick, and adds a trade offer. The Confirm
card carries it all: wheat from the bank, White's brick, the road and the settlement, before Blue gets there. In
our runs, a single call never found this plan; White found it in two of six.
