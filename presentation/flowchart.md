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

Here's how it works. You play Red. White, your teammate, is the agent, and you can chat with it.

## Step 2: Tools and a shared plan

Before it answers, it calls tools that analyze the board, and it keeps a team plan you can both read.

## Step 3: You confirm, the engine plays

It never moves for you: it shows the moves it suggests with a Confirm button, and they're played only when you press
it.

## Step 4: What it sees, and what code checks

Our code checks every reply before you see it, for things like pointing you to a spot nobody can build on, or saying
a move was made when it wasn't. And White sees only the public board, its own cards, and yours if you share them.
