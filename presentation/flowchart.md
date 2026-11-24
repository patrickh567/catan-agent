# Design flowchart: narration

The course asks for one design flowchart slide. It is `slides/flowchart.html`: one slide that builds up in four
steps (the narration below names the step each section shows). Open it with `?step=1` to `?step=4` to see each
step, or `?step=all` (or no query) for the finished flowchart on its own.

`python presentation/build.py --slides flowchart` renders each step to `out/flowchart-step<N>.png` and the finished
slide to `out/flowchart.png`, and prints each step's word count and an estimated length. It makes no API calls.
`python presentation/build.py` voices each step, one clip per step, and builds the video.

It's followed by `slides/demo.html` ("Playing with White"), narrated in [demo.md](demo.md): a real mid-game board
with White's marks, drawn with the app's own board code, beside a mock of the chat whose text matches that position.

The narration for the 3-minute talk, read in one take (earlier versions are in git history: the full talk in commit f1b657c,
the relaxed 3-minute one in 8905277, the slower professional one in 9e39cfb):

## Step all: The design

Here's the design. You play Red, and White is an agent you can talk to. Before answering, it calls tools that
analyze the board, and it keeps a plan you share. It never moves for you: each suggestion becomes a Confirm card,
played only when you confirm it. And White sees only the public board, its own cards, and yours if you share them.
