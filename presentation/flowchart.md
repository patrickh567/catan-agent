# Design flowchart: narration

The course asks for one design flowchart slide. It is `slides/flowchart.html`: one slide that builds up in four
steps (the narration below names the step each section shows; each step lights its parts and dims the rest). Open
it with `?step=1` to `?step=4` to see each step, or `?step=all` (or no query) for the finished flowchart on its
own.

`python presentation/build.py --slides flowchart` renders each step to `out/flowchart-step<N>.png` and the finished
slide to `out/flowchart.png`, and prints each step's word count and an estimated length. It makes no API calls.
`python presentation/build.py` voices each step, one clip per step, and builds the video.

It's followed by three recordings of the app in use, each narrated: two plays, [play-road.md](play-road.md) and
[play-robber.md](play-robber.md), and a malicious prompt, [prompt-injection.md](prompt-injection.md).

The Tools box names, in plain words, the tools the agent can call to decide: analyze_resources (what you can
build), analyze_expansion (where to settle), analyze_threats (who's winning), analyze_hands (opponents' likely
cards), analyze_turns_to_win (rounds to win), analyze_partner_offers (trade offers), analyze_discards (what to
discard), analyze_actions (check moves) and compare_lists (compare moves), in `catan_agent/players.py`. In chat
(`catan_agent/partner.py`) it calls analyze_resources, analyze_expansion, analyze_threats and analyze_actions,
plus show_on_board, propose_moves and the plan tool. On its own turn, agent + analysis in prompt and tool calls has
the analyses that need no input in its prompt and calls analyze_actions and compare_lists; agent + only tool calls
calls all nine.

The seven highlighted on the slide are those analyses that need no input: both "+ analysis in prompt" players
(baseline + analysis in prompt, and agent + analysis in prompt and tool calls) get their results in the prompt
before deciding (`LLMPlayer.analyses_section`: every analysis but `NEEDS_A_LIST`; the discard ranking shows only
when discarding, the trade offers only on its turn). Check moves and compare moves need a list of moves, so
they're only ever called as tools.

The narration for the 3-minute talk, read in one take (earlier versions are in git history: the full talk in commit
f1b657c, the relaxed 3-minute one in 8905277, the slower professional one in 9e39cfb):

## Step 1: You and your teammate

Here's how it works: you chat with the agent, your teammate.

## Step 2: Tools and a shared plan

It calls tools that work out what you can build, where to settle and who's winning, and that check and compare
moves. It also keeps a plan you both read.

## Step 3: You confirm, the engine plays

It never moves for you: you confirm each move it proposes.

## Step 4: What it sees

And it never sees the opponents' cards.
