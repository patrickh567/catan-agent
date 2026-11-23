"""The tool-call page: built from a run's tool-call file or, for older runs, from its traces."""

import json

from eval import calls
from eval.run import main


def test_the_page_shows_every_call_turn_by_turn(tmp_path, capsys):
    main(["--player", "agent", "--fake", "--partner", "same", "--games", "2", "--workers", "2",
          "--vps-to-win", "6", "--prompt-analyses", "off", "--out", str(tmp_path)])  # every analysis a tool
    [calls_file] = (tmp_path / "tool_calls").glob("*.jsonl")
    rows = calls.read_calls(calls_file)

    calls.main(["--results", str(tmp_path), "--no-open"])  # the newest run
    page = calls_file.with_suffix(".html").read_text()
    assert f"{len(rows)} tool calls" in page and page.count('class="game"') == 2
    assert page.count('class="entry"') == len(rows)
    assert "Turn 1" in page and "RED · setup" in page and "WHITE · main turn" in page
    assert "analyze_expansion" in page and ">accepted<" in page

    calls_file.unlink()  # an older run: read from its traces, with the same calls in the same order
    stamp = calls_file.name.split("_")[0]
    title, from_traces, out = calls.resolve(stamp, tmp_path)
    assert out.name == f"{stamp}_from-traces.html"
    key = lambda r: (r["seed"], r["color"], r["decision_number"], r["model_call"], r["tool"], json.dumps(r["args"]))
    assert sorted(map(key, from_traces)) == sorted(map(key, rows))


def test_summaries_and_escaping():
    assert calls.summarize("submit_actions", {"accepted": True}) == ("accepted", "good")
    assert calls.summarize("submit_actions", {"accepted": False, "error": "x is not legal"})[1] == "bad"
    assert calls.summarize("analyze_actions", {"error": "No analyses left"}) == ("error: No analyses left", "bad")
    text, tone = calls.summarize("analyze_actions", {"all_steps_ok": False, "steps": [
        {"action": "settlement@14", "issues": ["can't afford: missing 1 wood"]}, {"action": "end_turn"}]})
    assert tone == "bad" and "settlement@14: can't afford: missing 1 wood" in text
    text, _ = calls.summarize("analyze_expansion", {"open_spots_within_3_roads": [
        {"spot": 14, "pips": 10, "roads_needed": 1, "contested": "BLUE is 1 road(s) away"}]})
    assert text == "best spots: 14 (10 pips, 1 road; BLUE is 1 road(s) away)"
    row = {"seed": 0, "seat": 0, "arm": "agent", "color": "RED", "turn": 3, "decision": "turn", "decision_number": 1,
           "model_call": 1, "tool": "submit_actions", "args": {"actions": ["end_turn"], "explanation": "<b>bold</b>"},
           "result": {"accepted": True}}
    page = calls.render("test", [row])
    assert "&lt;b&gt;bold&lt;/b&gt;" in page and "<b>bold</b>" not in page
