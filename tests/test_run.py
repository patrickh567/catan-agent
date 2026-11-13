"""The runner end to end, offline: both players, short games, several at a time."""

import json

from catan_agent.compare import load, task
from catan_agent.run import main


def test_quick_parallel_paired_run(tmp_path, capsys):
    main(["--player", "baseline", "agent", "--fake", "--games", "3", "--workers", "3",
          "--vps-to-win", "6", "--out", str(tmp_path)])
    [results] = tmp_path.glob("*_baseline+agent.jsonl")
    records = load([results])
    assert len(records) == 6  # 3 seeds x 2 players
    assert {r["vps_to_win"] for r in records} == {6}
    for r in records:
        if r["winner"]:
            assert r["all_victory_points"][r["winner"]] >= 6  # the game ended at the lower target
    pairs = {task(r) for r in records if r["arm"] == "baseline"} & {task(r) for r in records if r["arm"] == "agent"}
    assert len(pairs) == 3  # every game was played by both players
    assert len(list((tmp_path / "traces").glob("*.json"))) == 6
    assert "over 3 paired games" in capsys.readouterr().out
    json.loads(results.read_text().splitlines()[0])  # one JSON record per line
