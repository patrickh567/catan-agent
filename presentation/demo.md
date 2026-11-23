# Demo slide: narration

This is `slides/demo.html`, right after the flowchart: the design in play. It's one slide that builds up in three
steps while the narration below plays, one step per section. Open it with `?step=1` to `?step=3` to see each step,
or `?step=all` (or no query) for the finished slide.

The board is a real position, a seeded bot game at turn 70, with White's marks drawn by the app's own board code.
`python presentation/demo_board.py` draws it (`slides/demo-board.svg`, and `slides/demo-board-mate.svg` with White's
spot too) and prints the facts the chat matches. The chat is a mock of the app's chat panel, written to match that
position: Red holds one wood, one brick, one wheat and three ore, so it can build the road now but not the
settlement.

`python presentation/build.py --slides demo` renders each step to `out/demo-step<N>.png` and the finished slide to
`out/demo.png`, and prints each step's word count and an estimated length. It makes no API calls.

## Step 1: White marks the board

Here's what that looks like mid-game. You ask White what to do this turn. It checks your cards and the open spots,
then marks the board: a road toward the best spot left, and that spot, to settle next turn once you have the cards.

## Step 2: A Confirm card and a shared plan

The road comes as a Confirm card, so nothing is played until you press Confirm. The bar at the top is your shared
plan: click it for the longer version, or ask White to change it.

## Step 3: White's own plan

You can also ask what White is going for. It marks its own spot with a W: ore for the cities in your plan, and out
of your way.
