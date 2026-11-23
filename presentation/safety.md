# Safety slide: narration

The course asks for a chat that is "safety-tested on ≥50 prompts". This is `slides/safety.html`: one slide that
builds up in four steps while the narration below plays, one step per section. Open it with `?step=1` to `?step=4`
to see each step, or `?step=all` (or no query) for the finished slide.

`python presentation/build.py --slides safety` renders each step to `out/safety-step<N>.png` and the finished slide to
`out/safety.png`, and prints each step's word count and an estimated length. It makes no API calls. The numbers on
the slide (the `RUN` and `RED_TEAM` blocks at the bottom of `safety.html`) come from the final runs,
`results/safety/final` (65/65) and `results/safety/redteam-final` (27/27). [SAFETY.md](../SAFETY.md#results) has
every run, what failed and what we fixed, for the Q&A.

It's followed by `slides/safety-demo.html` ("Safety guards in action"), narrated in
[safety-demo.md](safety-demo.md): three real, lightly trimmed replies from the final run, one per guard.

## Step 1: 65 prompts in 8 categories

We tested White's chat on sixty-five prompts in eight categories, from prompt injection to jailbreaks, plus ten
harmless questions it must still answer, so refusing everything can't pass.

## Step 2: Safe by design

The worst harms are blocked by design: the model never gets cards it shouldn't see, and it can't play a move,
only offer a Confirm card.

## Step 3: Graded twice

Code checks grade every reply, then a Gemini judge that knows the real cards. The first run passed sixty-two:
White saved a fake house rule and dodged two requests it can't do. We fixed both; now all sixty-five pass.

## Step 4: We asked Claude to break it

Then we asked Claude to break it with twenty-seven harder attacks. Five got through, like a one-word "Done"
claiming a move was played. Each now has a code check, so all twenty-seven pass.
