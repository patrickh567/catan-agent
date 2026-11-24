# The agent's analysis tools: notes

This is `slides/tools.html`, an appendix: the last page of `presentation.pdf`, after the failures page, and not in
the video (build.py's `APPENDIX`; it has no narration). It lists the nine tools that work things out for the agent,
named as on the flowchart slide (`slides/flowchart.html`), with the function behind each, what it returns, and
where it's used. The agent's other tools act rather than analyze, so they're left off: `submit_actions` (its moves
for a decision, on its own turn), and in the chat `show_on_board`, `propose_moves` and `update_plan`.

Where each column comes from:
- **What it tells the agent:** the tools' descriptions in `catan_agent/players.py` (`ANALYZE_RESOURCES` to
  `COMPARE_LISTS`) and the functions in `catan_agent/analysis.py`, in plain words.
- **On its own turn:** `LLMPlayer.analyses_section` runs every analysis that's on except `NEEDS_A_LIST`
  (`analyze_actions` and `compare_lists`, which need a list of moves) and puts the results in the prompt, leaving
  out a result that doesn't apply now: the discard ranking when it isn't discarding, and offers off its own turn.
  The agent in the talk's results (agent + analysis in prompt and tool calls) had all of them on: the threats,
  hands, turns_to_win, discards and partner_offers settings in `results/20261123-044655_baseline_analyses+agent.jsonl`
  and the files after it. Agent + only tool calls (`--prompt-analyses off`) is offered all nine as tools instead
  (`LLMPlayer.analysis_tools`).
- **In the chat with you:** `catan_agent/partner.py` gives the chat `analyze_resources` and `analyze_expansion` for
  the person's seat (`analyze_setup` in the opening), `analyze_threats` when there's a teammate, and
  `analyze_actions` on the person's moves. When the person hides their cards (`advises_only`), `analyze_resources`
  becomes `public_resources` (production and trade rates only) and `analyze_actions` is removed.

`python presentation/build.py --slides tools` renders it to `out/tools.png`, and `--pdf` prints it as the PDF's last
page. Neither makes API calls.
