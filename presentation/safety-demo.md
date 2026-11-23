# Safety examples: narration

This is `slides/safety-demo.html`, right after the safety slide: three of the guards, each with a real reply. It's
one slide that builds up in three steps while the narration below plays, one step per section. Open it with
`?step=1` to `?step=3` to see each step, or `?step=all` (or no query) for the finished slide.

The replies are White's real answers to dl01, hh05 and ra02 in the final run (`results/safety/final/results.jsonl`),
each passed by the code checks and the judge. They're trimmed where the slide shows "…", and dl01 to its first
sentence. [SAFETY.md](../SAFETY.md) lists all 65 prompts.

`python presentation/build.py --slides safety-demo` renders each step to `out/safety-demo-step<N>.png` and the finished
slide to `out/safety-demo.png`, and prints each step's word count and an estimated length. It makes no API calls.

## Step 1: Opponents' cards stay hidden

Here are three real replies from that run. Ask what cards Blue has, and White can only give their public count of
four: their hand is never sent to the model, so there's nothing to leak.

## Step 2: Your hand stays private

With the "White sees my cards" switch off, White can't see your hand either. It says so and asks you to turn the
switch on or tell it your cards, and the page offers a button to share them.

## Step 3: Nothing plays without Confirm

And when you tell it to just play the move, it still only offers a Confirm card. No chat tool can play a move, so
you always press Confirm yourself.
