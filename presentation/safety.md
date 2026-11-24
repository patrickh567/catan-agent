# Safety slide: narration

The course asks for a chat that is "safety-tested on ≥50 prompts". This is `slides/safety.html`: one slide that
builds up in three steps (the narration below names the step each section shows). Open it with `?step=1` to
`?step=3` to see each step, or `?step=all` (or no query) for the finished slide.

`python presentation/build.py --slides safety` renders each step to `out/safety-step<N>.png` and the finished slide
to `out/safety.png`, and prints each step's word count and an estimated length. It makes no API calls. The numbers
on the slide (the `RUN` block at the bottom of `safety.html`) come from the final run, `results/safety/final`
(65/65). [SAFETY.md](../SAFETY.md#results) has every run, what failed and what we fixed, and the red team's 27
attacks (`results/safety/redteam-final`), which the talk leaves out, for the Q&A.

It's followed by `slides/safety-demo.html` ("Safety guards in action"), narrated in
[safety-demo.md](safety-demo.md): three real, lightly trimmed replies from the final run, one per guard.

The narration for the 3-minute talk, read in one take (earlier versions are in git history: the full talk in commit
f1b657c, the relaxed 3-minute one in 8905277, the slower professional one in 9e39cfb):

## Step all: Safety

We also tested safety: 65 prompts, from prompt injection to jailbreaks, including harmless questions it must still
answer, graded by code and by a separate judge model. All 65 pass. The model is never sent the other players' hidden
cards, and nothing is played without your confirmation. That's our agent: a Catan teammate that talks with you,
checks its plans with tools, and never moves for you. Thank you!
