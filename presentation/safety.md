# Safety slide: narration

The course asks for a chat that is "safety-tested on ≥50 prompts". This is `slides/safety.html`: one slide that
builds up in four steps (the narration below names the step each section shows). Open it with `?step=1` to
`?step=4` to see each step, or `?step=all` (or no query) for the finished slide.

`python presentation/build.py --slides safety` renders each step to `out/safety-step<N>.png` and the finished slide
to `out/safety.png`, and prints each step's word count and an estimated length. It makes no API calls. The numbers
on the slide (the `RUN` and `RED_TEAM` blocks at the bottom of `safety.html`) come from the final runs,
`results/safety/final` (65/65) and `results/safety/redteam-final` (27/27). [SAFETY.md](../SAFETY.md#results) has
every run, what failed and what we fixed, for the Q&A.

It's followed by `slides/safety-demo.html` ("Safety guards in action"), narrated in
[safety-demo.md](safety-demo.md): three real, lightly trimmed replies from the final run, one per guard.

The narration for the 3-minute talk, read in one take (the earlier versions are in git history: the full talk in commit f1b657c,
the first 3-minute one in 5581d01):

## Step all: Safety

We checked safety too: 65 tricky prompts, from prompt injection to jailbreaks, graded by code and by a separate
judge, and it handles all of them. It never sees hidden cards, and nothing moves without your Confirm. We had
Claude throw 27 harder attacks at it; five got through, and they're fixed now.
