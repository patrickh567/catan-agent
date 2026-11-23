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
          "--vps-to-win", "6", "--prompt-analyses", "off", "--out", str(tmp_path)])  # every analysis a tool
    [results] = tmp_path.glob("*_baseline+agent.jsonl")
    records = load([results])
    assert len(records) == 6  # 3 seeds x 2 players
    assert {r["vps_to_win"] for r in records} == {6} and {r["dice"] for r in records} == {"matched"}
    for r in records:
        if r["winner"]:
            assert r["all_victory_points"][r["winner"]] >= 6  # the game ended at the lower target
    pairs = ({task(r) for r in records if r["arm"] == "baseline"}
             & {task(r) for r in records if r["arm"].startswith("agent")})
    assert len(pairs) == 3  # every game was played by both players
    assert len(list((tmp_path / "traces").glob("*.json"))) == 6
    assert "over 3 paired games" in capsys.readouterr().out
    json.loads(results.read_text().splitlines()[0])  # one JSON record per line

    calls = load([tmp_path / "tool_calls" / results.name])  # one line per tool call
    for r in records:
        rows = [c for c in calls if (c["seed"], c["arm"]) == (r["seed"], r["arm"])]
        slug = r["arm"].replace(", ", "_").replace(" ", "-")  # as the runner names trace files
        trace = json.loads((tmp_path / "traces" / f"{results.name.split('_')[0]}_{slug}_seed{r['seed']}.json")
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
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"board_analysis": [True],
                                                                 "trade_builds": [True, False]}
    variants = variants_for("baseline", choices, team=False)
    assert [variant_suffix(v) for v in variants] == [", board analysis", ", board analysis, no trade builds"]
    # Without board analysis (the default) its lists don't apply, so there is nothing to vary
    choices["board_analysis"] = [False]
    assert [variant_suffix(v) for v in variants_for("baseline", choices, team=False)] == [""]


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


def test_resume_plays_only_the_missing_games_and_replays_those_with_api_errors(tmp_path, capsys):
    args = ["--player", "baseline", "agent", "--fake", "--games", "3", "--workers", "3", "--vps-to-win", "6"]
    main(args + ["--out", str(tmp_path)])
    [results] = tmp_path.glob("*_baseline+agent.jsonl")
    calls = tmp_path / "tool_calls" / results.name
    lines = [json.loads(line) for line in results.read_text().splitlines()]
    # An interrupted run: one game never finished (no record, no tool calls), one went on after API errors
    lost, broken = (lines[2]["seed"], lines[2]["arm"]), lines[1] | {"api_errors": 3}
    results.write_text("".join(json.dumps(r) + "\n" for r in [lines[0], broken, *lines[3:]]))
    rows = [json.loads(line) for line in calls.read_text().splitlines()]
    calls.write_text("".join(json.dumps(r) + "\n" for r in rows if (r["seed"], r["arm"]) != lost))
    capsys.readouterr()

    main(args + ["--resume", str(results)])
    printed = capsys.readouterr().out
    assert "4 games kept, 1 with API errors set aside to play again; 2 to play" in printed
    records = load([results])
    assert len(records) == 6 and not any(r["api_errors"] for r in records)
    assert len({(r["seed"], r["arm"]) for r in records}) == 6 and "over 3 paired games" in printed
    aside = results.with_name(f"{results.stem}_api_errors.jsonl")
    assert [(r["seed"], r["api_errors"]) for r in load([aside])] == [(broken["seed"], 3)]
    played = {(r["seed"], r["arm"]) for r in load([calls])}
    assert played == {(r["seed"], r["arm"]) for r in records}  # each game's tool calls, once
    assert load([calls.with_name(f"{calls.stem}_api_errors.jsonl")])  # the broken game's, set aside


def test_the_replan_baseline_runs_and_each_rung_is_compared_with_the_one_below(tmp_path, capsys):
    main(["--player", "baseline", "replan", "agent", "--fake", "--games", "2", "--workers", "6",
          "--vps-to-win", "6", "--out", str(tmp_path)])
    printed = capsys.readouterr().out
    [results] = tmp_path.glob("*_baseline+replan+agent.jsonl")
    assert {r["arm"] for r in load([results])} == {"baseline", "replan", "agent"}
    assert "Baseline + re-plans minus Baseline (one call), over 2 paired games" in printed
    assert "Agent (tools) minus Baseline (one call), over 2 paired games" in printed
    assert "Agent (tools) minus Baseline + re-plans, over 2 paired games" in printed  # the tools' share


def test_the_discards_tool_is_a_setting_for_the_agent_only():
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"discards": [True, False]}
    assert [variant_suffix(v) for v in variants_for("agent", choices, team=False)] == ["", ", no discards tool"]
    assert [variant_suffix(v) for v in variants_for("baseline", choices, team=False)] == [""]


def test_the_baseline_with_analyses_runs_one_call_a_decision_and_is_compared_with_the_agent(tmp_path, capsys):
    main(["--player", "baseline", "baseline_analyses", "agent", "--fake", "--games", "2", "--workers", "6",
          "--vps-to-win", "6", "--partner", "same", "--opponents", "F,F", "--out", str(tmp_path)])
    printed = capsys.readouterr().out
    [results] = tmp_path.glob("*_baseline+baseline_analyses+agent.jsonl")
    records = load([results])
    shown = [r for r in records if r["arm"] == "baseline_analyses"]
    assert len(shown) == 2
    assert all(r["analysis_calls"] == 0 and r["model_calls"] == r["decision_points"] for r in shown)  # one call each
    assert all(r["analyses_in_prompt"] > 3 * r["decision_points"] for r in shown)
    assert all(r["hands"] is True and r["partner_offers"] is True for r in shown)  # the agent's settings apply
    assert "Baseline + analyses in prompt minus Baseline (one call), over 2 paired games" in printed
    assert "Agent (tools) minus Baseline + analyses in prompt, over 2 paired games" in printed  # choosing them
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"hands": [True, False]}
    assert [variant_suffix(v) for v in variants_for("baseline_analyses", choices, team=False)] == ["", ", no hands tool"]


def test_the_analyses_in_the_agents_prompt_are_a_setting_of_the_agent_alone():
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"prompt_analyses": [True, False]}
    assert [variant_suffix(v) for v in variants_for("agent", choices, team=False)] == ["", ", no analyses in prompt"]
    for kind in ("baseline", "replan", "baseline_analyses"):
        assert [variant_suffix(v) for v in variants_for(kind, choices, team=False)] == [""]


def test_the_compare_lists_tool_is_a_setting_of_the_agent_alone():
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"compare_lists": [True, False]}
    assert [variant_suffix(v) for v in variants_for("agent", choices, team=False)] == ["", ", no compare-lists tool"]
    assert [variant_suffix(v) for v in variants_for("baseline_analyses", choices, team=False)] == [""]


def test_asking_the_agent_again_after_news_is_a_setting_of_the_agent_alone():
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"stop_after_new_info": [True, False]}
    assert [variant_suffix(v) for v in variants_for("agent", choices, team=False)] == ["", ", not asked again after news"]
    assert [variant_suffix(v) for v in variants_for("replan", choices, team=False)] == [""]


def test_the_compare_pointer_is_a_setting_of_the_agent_alone():
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"compare_pointer": [True, False]}
    assert [variant_suffix(v) for v in variants_for("agent", choices, team=False)] == ["", ", no compare pointer"]
    assert [variant_suffix(v) for v in variants_for("baseline_analyses", choices, team=False)] == [""]


def test_the_close_race_pointer_is_a_setting_of_the_agent_alone():
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"close_race_pointer": [True, False]}
    assert [variant_suffix(v) for v in variants_for("agent", choices, team=False)] == ["", ", no close-race pointer"]
    assert [variant_suffix(v) for v in variants_for("baseline_analyses", choices, team=False)] == [""]


def test_the_win_chance_is_a_setting_of_the_agent_alone():
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"win_chance": [True, False]}
    assert [variant_suffix(v) for v in variants_for("agent", choices, team=False)] == ["", ", no win chance"]
    assert [variant_suffix(v) for v in variants_for("baseline_analyses", choices, team=False)] == [""]


def test_the_close_race_budget_is_a_setting_of_the_agent_alone():
    choices = {name: [SETTINGS[name][0]] for name in SETTINGS} | {"close_race_budget": [True, False]}
    assert [variant_suffix(v) for v in variants_for("agent", choices, team=False)] == ["", ", no close-race budget"]
    assert [variant_suffix(v) for v in variants_for("replan", choices, team=False)] == [""]
