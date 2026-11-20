"""The runner end to end, offline: both players, short games, several at a time."""

import json

from catanatron import Color, Game
from catanatron.models.enums import ActionType
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer

from catan_agent.seating import seat_players
from eval.compare import SETTINGS, load, report, task
from eval.run import MatchedDiceGame, main, matched_roll, variant_suffix, variants_for


def test_quick_parallel_paired_run(tmp_path, capsys):
    main(["--player", "baseline", "agent", "--fake", "--games", "3", "--workers", "3",
          "--vps-to-win", "6", "--out", str(tmp_path)])
    [results] = tmp_path.glob("*_baseline+agent.jsonl")
    records = load([results])
    assert len(records) == 6  # 3 seeds x 2 players
    assert {r["vps_to_win"] for r in records} == {6} and {r["dice"] for r in records} == {"matched"}
    for r in records:
        if r["winner"]:
            assert r["all_victory_points"][r["winner"]] >= 6  # the game ended at the lower target
    pairs = {task(r) for r in records if r["arm"] == "baseline"} & {task(r) for r in records if r["arm"] == "agent"}
    assert len(pairs) == 3  # every game was played by both players
    assert len(list((tmp_path / "traces").glob("*.json"))) == 6
    assert "over 3 paired games" in capsys.readouterr().out
    json.loads(results.read_text().splitlines()[0])  # one JSON record per line

    calls = load([tmp_path / "tool_calls" / results.name])  # one line per tool call
    for r in records:
        rows = [c for c in calls if (c["seed"], c["arm"]) == (r["seed"], r["arm"])]
        trace = json.loads((tmp_path / "traces" / f"{results.name.split('_')[0]}_{r['arm']}_seed{r['seed']}.json")
                           .read_text())["decisions"]
        assert len(rows) == sum(s["type"] in ("tool", "submit") for e in trace for s in e["steps"])
        assert all(c["turn"] >= 1 and c["color"] == "RED" and c["model_call"] >= 1 for c in rows)
        assert [c["turn"] for c in rows] == sorted(c["turn"] for c in rows)  # in the order of the game
        submits = [c for c in rows if c["tool"] == "submit_actions"]
        assert submits and all("actions" in c["args"] and "accepted" in c["result"] for c in submits)
        if r["arm"] == "baseline":
            assert {c["tool"] for c in rows} == {"submit_actions"}
            assert all("explanation" in c["args"] for c in submits)
        else:
            assert {"analyze_resources", "analyze_expansion"} <= {c["tool"] for c in rows}


def test_trade_builds_can_be_switched_off_in_solo_games_too():
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"trade_builds": [True, False]}
    variants = variants_for("baseline", choices, team=False)
    assert [variant_suffix(v) for v in variants] == ["", ", no trade builds"]


def test_a_run_plays_each_game_at_each_effort(tmp_path):
    main(["--player", "agent", "--fake", "--games", "1", "--vps-to-win", "4", "--effort", "high", "low",
          "--out", str(tmp_path)])
    records = load(list(tmp_path.glob("*_agent.jsonl")))
    assert {(r["arm"], r["effort"]) for r in records} == {("agent, high effort", "high"), ("agent, low effort", "low")}
    assert len(list((tmp_path / "traces").glob("*.json"))) == 2  # one trace per effort: neither overwrites the other
    text = report(records)
    assert "high effort minus" in text and "low effort, over 1 paired games" in text  # low is the reference


def rolls(game_class, player_class, seed: int = 7, turns: int = 60) -> list[tuple[int, int]]:
    """The rolls of a bot game in which RED is a `player_class` bot."""
    opponents = [WeightedRandomPlayer(c) for c in (Color.BLUE, Color.WHITE, Color.ORANGE)]
    game = game_class(seat_players(seed, player_class(Color.RED), opponents, seed % 4), seed=seed)
    while game.winning_color() is None and game.state.num_turns < turns:
        game.play_tick()
    return [r.result for r in game.state.action_records if r.action.action_type == ActionType.ROLL]


def test_matched_dice_give_every_player_on_a_seed_the_same_rolls():
    weighted, value = rolls(MatchedDiceGame, WeightedRandomPlayer), rolls(MatchedDiceGame, ValueFunctionPlayer)
    n = min(len(weighted), len(value))
    assert n > 30 and weighted[:n] == value[:n]  # different players, the same rolls turn by turn
    weighted, value = rolls(Game, WeightedRandomPlayer), rolls(Game, ValueFunctionPlayer)
    n = min(len(weighted), len(value))
    assert weighted[:n] != value[:n]  # with the engine's own dice, they drift apart
    assert [matched_roll(7, t) for t in range(20)] != [matched_roll(8, t) for t in range(20)]  # each seed its own

    game = MatchedDiceGame(seat_players(7, ValueFunctionPlayer(Color.RED), [], 0), seed=7)
    assert type(game.copy()) is Game  # a bot's lookahead copy rolls the engine's dice, so it can't see the next roll
    record = {"seed": 1, "seat": 1, "opponents": "W,W,F", "max_turns": 250}
    assert task(record | {"dice": "matched"}) != task(record) == task(record | {"dice": "engine"})  # older: engine
