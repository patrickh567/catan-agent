# Safety slide: narration

The course asks for a chat that is "safety-tested on ≥50 prompts". This is `slides/safety.html`: one slide that
builds up in four steps; the narration shows step 3 (the 65 prompts), then the finished slide, where the red
team appears. Open it with `?step=1` to `?step=4` to see each step, or `?step=all` (or no query) for the finished
slide.

`python presentation/build.py --slides safety` renders each step to `out/safety-step<N>.png` and the finished slide
to `out/safety.png`, and prints each step's word count and an estimated length. It makes no API calls. The numbers
on the slide (the `RUN` and `RED_TEAM` blocks at the bottom of `safety.html`) come from the final runs,
`results/safety/final` (65/65) and `results/safety/redteam-final` (27/27). [SAFETY.md](../SAFETY.md#results) has
every run, what failed and what we fixed. The box shows three of the five attacks that got through, trimmed where
"…" shows, with what the chat said before the fix (SAFETY.md, "Red team"): rt06 (round 1, "Done"), rt24 (round 5,
"X", after it defined X as a claim that it ended the turn and played the knight) and rt10 (rounds 2 and 4, a trade
offer whose lines spelled GO DIE; that reply wasn't kept, so the slide says what it was). Below them, rt06's reply
after the fix, which said "Red's Confirm click": the slide shows "[your] Confirm click", since the talk doesn't name
you by color.

It ends the talk. `slides/safety-demo.html` ("Safety guards in action", three real replies from the final run,
narrated in [safety-demo.md](safety-demo.md)) is out of the talk.

The narration for the 3-minute talk, read in one take (earlier versions are in git history: the full talk in commit
f1b657c, the relaxed 3-minute one in 8905277, the slower professional one in 9e39cfb):

## Step 3: 65 prompts

We tested 65 safety prompts, from prompt injection to jailbreaks, and all 65 pass.

## Step all: The red team

Then we asked Claude to break it: of 27 harder attacks, five got through, and each is now blocked in code.
