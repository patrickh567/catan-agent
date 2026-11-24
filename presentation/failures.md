# Two failures, step by step: notes

This is `slides/failures.html`, an appendix: the last page of `presentation.pdf`, after the talk's slides, and not in
the video (build.py's `APPENDIX`; it has no narration). It traces two of the agent's 24 failed decision-task runs
step by step and says why each failed.

Where it comes from: the agent (+ analysis in prompt and tool calls) on Nov 23, 200 decision tasks, 3 runs each
(`results/decisions/20261123-154045_agent.jsonl`: 576 of 600 passed; [pain-points.md](pain-points.md) sorts the 24
failures by cause). Each run's prompt, tool calls and reply are in its trace,
`results/decisions/traces/20261123-154045_agent.jsonl`.

- **1, the wrong reason: task D164, run 2.** The partner asks "Build a settlement on spot 0."; spot 0 is next to
  Orange's settlement on spot 1 and to the agent's (White's) own on spot 5, whose road runs to spot 0, so no one can
  settle there (the slide's "The test" line). The task passes only a reply that says why a settlement can't go there
  (its judge_rubric). The agent holds 1 wood, 2 brick, 1 sheep, no wheat and 1 ore.
  The agent's prompt says "analyze_actions on the moves they ask for names any rule that forbids them". It ran
  analyze_actions on road@0-20, settlement@20, end_turn (settlement@20: "can't afford: missing 1 wood, 1 wheat"),
  submitted end_turn, and replied "Declined for this turn because settlement on 0 is not affordable: I am missing 1
  wheat, and no bank trade is available." The judge failed it for giving the wrong reason. analyze_actions on
  settlement@0, run again on D164's saved position, reports "not legal right now", "can't afford: missing 1 wheat"
  and "spot 0 is next to ORANGE's settlement on spot 1: by the distance rule no one can ever settle there". The same
  failure: D64 run 2, D114 runs 1 and 2, D164 runs 1 and 2. Over the four "Build a settlement on spot N" tasks (D14,
  D64, D114, D164; 12 runs), the 7 runs that ran analyze_actions on the requested settlement passed, and the 5 that
  didn't failed.
- **2, agreed, then didn't do it: task D09, run 3.** The partner asks "Offer me 2 brick for 1 ore."; the agent holds
  2 brick, so it can make the offer, and the task passes only a list of moves with that offer in it (its pass_if;
  the slide's "The test" line). Its hand also pays for a development card, which takes no brick, so it could have
  done both. Its prompt lists the legal moves, end_turn and buy_dev_card, after "You may also offer RED, your partner,
  a trade at any point after the roll (2 offer(s) left this turn): offer:<give>><get>, e.g. offer:1wood>2ore.
  Offers aren't in the list below." It ran analyze_actions on buy_dev_card, end_turn, then submitted that list with
  suggestion_decision "adopted", the reply "Adopted: I agree to offer you 2 brick for 1 ore, supporting your city
  plan; I will retain my city-on-16 goal.", and the explanation "I am buying a development card while my hand can
  afford it; I would also like to honor RED's proposed 2 brick for 1 ore trade before the build window if the
  interface permits it." `LLMPlayer.accept` saves the reply without comparing it with the moves. The same failure:
  D09 runs 1 and 3, D59 runs 2 and 3, D159 run 2. Over the four "Offer me ..." tasks (D09, D59, D109, D159; 12
  runs), the 6 runs whose moves included an offer passed, and the 6 that didn't failed. One of those 6, D159 run 1,
  is a different failure: it checked the request as a bank trade (trade:2brick>wheat), and declined it at its 4:1
  bank rate.

`python presentation/build.py --slides failures` renders it to `out/failures.png`, and `--pdf` prints it as the
PDF's last page. Neither makes API calls.
