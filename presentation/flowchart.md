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

The narration for the 3-minute talk, read in one take (earlier versions are in git history: the full talk in commit
f1b657c, the relaxed 3-minute one in 8905277, the slower professional one in 9e39cfb):

## Step 1: You and your teammate

Here's how it works: you play Red, and White is your agent teammate.

## Step 2: Tools and a shared plan

It calls tools that analyze the board, and keeps a plan you both read.

## Step 3: You confirm, the engine plays

It never moves for you: you confirm each move it proposes.

## Step 4: What it sees, and what code checks

Our code checks every reply, and White never sees the opponents' cards.
