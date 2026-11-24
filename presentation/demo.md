# Demo slide: narration

This is `slides/demo.html`, right after the flowchart: the design in play. It's one slide that builds up in three
steps (the narration below names the step each section shows). Open it with `?step=1` to `?step=3` to see each
step, or `?step=all` (or no query) for the finished slide.

The board is a real position, a seeded bot game at turn 70, with White's marks drawn by the app's own board code.
`python presentation/demo_board.py` draws it (`slides/demo-board.svg`, and `slides/demo-board-mate.svg` with White's
spot too) and prints the facts the chat matches. The chat is a mock of the app's chat panel, written to match that
position: Red holds one wood, one brick, one wheat and three ore, so it can build the road now but not the
settlement.

`python presentation/build.py --slides demo` renders each step to `out/demo-step<N>.png` and the finished slide to
`out/demo.png`, and prints each step's word count and an estimated length. It makes no API calls.

A recording of the app in use, not yet in the talk, is `presentation/demo-recording.mp4` (20.8 s). `python
presentation/record_demo.py` makes it: it starts the app mid-game (`play --teams --seed 9 --from-turn 40`, with
check-ins off, so you speak first) and uses it like a person in headless Chrome. It types "What gets me the most
points this turn? Set it up for me."; White marks road 0-1 and proposes it, since it gives Red the longest road (2
points, where the settlement it could also afford gives 1), and the pointer presses Confirm: Red goes from 2 points
to 4. Each take calls the model (a few cents) and White's answer varies (another take chose the settlement);
`--offline` tries the script for free.

The narration for the 3-minute talk, read in one take (earlier versions are in git history: the full talk in commit
f1b657c, the relaxed 3-minute one in 8905277, the slower professional one in 9e39cfb):

## Step all: White marks the board

Here it is mid-game. You ask White what to do; it checks your cards and the open spots, marks a road toward the
best one, and offers it as a Confirm card. The bar at the top is your shared plan.
