# Design flowchart: narration

The course asks for one design flowchart slide. It is `slides/flowchart.html`: one slide that builds up in four
steps while the narration below plays, one step per section. Open it with `?step=1` to `?step=4` to see each step,
or `?step=all` (or no query) for the finished flowchart on its own.

`python presentation/render.py flowchart` renders each step to `out/flowchart-step<N>.png` and the finished slide to
`out/flowchart.png`, and prints each step's word count and an estimated length. It makes no API calls. The voice
comes later: these sections can be voiced the same way as `script.md`, one clip per step.

It's followed by `slides/demo.html` ("Playing with White"), narrated in [demo.md](demo.md): a real mid-game board
with White's marks, drawn with the app's own board code, beside a mock of the chat whose text matches that position.

## Step 1: You and your teammate

Here's the design. You play Red, and White, your teammate, is a language-model agent you can chat with about
strategy.

## Step 2: Tools and a shared plan

Before it answers, it calls tools that analyze resources, expansion and threats, circles spots on the board, and
updates a team plan you both share.

## Step 3: You confirm, the engine plays

It never moves for you: a suggested move becomes a Confirm card, and the Catanatron engine plays it only when you
press Confirm. On its own turns, White uses the same tools and plan, and the engine checks every move.

## Step 4: What it sees, and what code checks

White sees only the public board and its own cards, plus yours if you share them, and code checks each reply
before you read it.
