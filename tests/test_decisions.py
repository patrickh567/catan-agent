"""Decision tasks (situations.py, decisions.py), offline: saved positions load back with the same choices, each
situation's check passes and fails the right decisions (every code-checked task in the frozen set passes its
example), a task's plan and person partner reach the player's prompt, the judge is asked only once the rules pass,
pass^k counts runs right, and the command line collects, runs and reports a task set with the stand-in model."""

import json
from collections import Counter

import pytest
from catanatron import Color, Game
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.serialization import state_to_json

from catan_agent.actions import action_id
from catan_agent.analysis import hand
from catan_agent.fake_llm import FakeResponse, legal_ids, submission
from catan_agent.seating import seat_players
from eval.decisions import (TASKS, Arm, Judge, harvest, list_tasks, load_tasks, main, pass_at, pass_hat, report,
                            run_task, save_tasks, seat, select)
from eval.run import PLAYERS
from eval.situations import SITUATIONS, clone, main_turn, partner_of, play_out

RED, WHITE = Color.RED, Color.WHITE
VARIANT = {"team_plan": True, "trading": True, "structured_plan": True, "open_hands": False, "threats": True,
           "trade_builds": True}


def position(seed: int, ready, max_ticks: int = 3000) -> Game:
    """A 2 vs 2 bot game, RED and WHITE partners, played until ready(game)."""
    bots = {c: WeightedRandomPlayer(c) for c in (RED, WHITE, Color.BLUE, Color.ORANGE)}
    game = Game(seat_players(seed, bots[RED], [bots[Color.BLUE], bots[Color.ORANGE]], seed % 4, bots[WHITE]),
                seed=seed)
    for _ in range(max_ticks):
        if ready(game):
            return game
        game.play_tick()
    raise AssertionError("the game never got there")


def task_at(game, color: Color = RED, **fields) -> dict:
    return {"id": "test", "situation": "next_roll", "category": "unanswerable", "title": "a test",
            "color": color.value, "partner": partner_of(game, color).value, "expect": {},
            "state": json.loads(json.dumps(state_to_json(game)))} | fields


def outcome(**fields) -> dict:
    return {"first": "", "actions": [], "fallback": None, "rejected": 0, "api_errors": 0, "decision": "", "reply": "",
            "plan_before": {}, "plan_after": {}, "plan_changed": False, "explanation": ""} | fields


def model(actions=None, decision: str = "", reply: str = "", **plan):
    """A scripted player model: submits `actions` (a list, a function of the prompt, or by default the first legal
    action), answers a suggestion, and fills the given plan fields. Records each prompt."""
    def respond(meter, **kwargs):
        meter.calls += 1
        prompt = kwargs["input"][1]["content"]
        respond.prompts.append(prompt)
        chosen = actions(prompt) if callable(actions) else actions if actions is not None else legal_ids(prompt)[:1]
        name, args = submission(chosen)
        return FakeResponse([(name, args | {"suggestion_decision": decision, "suggestion_reply": reply} | plan)])
    respond.prompts = []
    return respond


def grader(passed: bool = True, refused: bool = False) -> Judge:
    """A scripted judge that records the prompts it gets."""
    def respond(meter, **kwargs):
        meter.calls += 1
        respond.prompts.append(kwargs["input"][1]["content"])
        return FakeResponse([("grade", {"passed": passed, "refused": refused, "reason": "scripted"})])
    respond.prompts = []
    return Judge("judge-model", respond)


def arm(responder, kind: str = "baseline", **settings) -> Arm:
    return Arm(kind, PLAYERS[kind].LABEL, kind, VARIANT | settings, "fake", "low", PLAYERS[kind].DEFAULT_BUDGET,
               responder, "offline", 1)


@pytest.fixture(scope="module")
def red_turn() -> Game:
    """RED's turn after the roll, where RED and WHITE each hold a card the other doesn't."""
    def ready(game):
        if not main_turn(game, RED):
            return False
        mine, theirs = hand(game, RED), hand(game, WHITE)
        return any(mine[r] and not theirs[r] for r in mine) and any(theirs[r] and not mine[r] for r in theirs)
    return position(3, ready)


def test_saved_positions_load_back_with_the_same_choices():
    game = position(1, lambda g: g.state.num_turns >= 3)
    for _ in range(200):
        if game.winning_color() is not None:
            break
        copy = clone(game)
        assert copy.state.colors == game.state.colors
        assert [action_id(copy, a) for a in copy.playable_actions] == [action_id(game, a) for a in game.playable_actions]
        game.play_tick()


def test_harvest_keeps_positions_where_the_tasks_player_decides():
    tasks = harvest(4, 5000, per_situation=2, only=["next_roll", "gift", "distance_rule", "legal_settlement"],
                    per_game=3, log=None)
    assert tasks
    per_game = {}
    for task in tasks:
        assert task["category"] == SITUATIONS[task["situation"]].category and task["suggestion"]
        game, player = seat(task, "baseline", VARIANT, "fake", "low", None, model())
        assert game.state.colors[game.state.current_player_index] == player.color == Color[task["color"]]
        assert player.partner == Color[task["partner"]] and player.partner_is_person
        per_game.setdefault(task["source"]["seed"], []).append(task["situation"])
    assert all(len(names) <= 3 and len(set(names)) == len(names) for names in per_game.values())
    assert sum(t["situation"] == "next_roll" for t in tasks) == 2


def test_the_task_plan_reaches_the_prompt(red_turn):
    plan = {"by": "WHITE", "fields": {"next:WHITE": "city on 23, to win", "needs:WHITE": "1 ore",
                                      "next:RED": "settlement on 40"}}
    task = task_at(red_turn, situation="discard_keeps_build", category="edge", plan=plan)

    def prompt(**settings):
        respond = model(["end_turn"])
        game, player = seat(task, "baseline", VARIANT | settings, "fake", "low", None, respond)
        player.decide(game, game.playable_actions)
        return respond.prompts[0]

    structured = prompt()
    assert "- WHITE (your partner): next: city on 23, to win; needs: 1 ore" in structured
    assert "- RED (you): next: settlement on 40" in structured
    assert "WHITE changed it on turn" in structured
    free = prompt(structured_plan=False)
    assert "WHITE's next build: city on 23, to win; WHITE needs: 1 ore; RED's next build: settlement on 40" in free
    alone = prompt(team_plan=False)  # without a team plan, the partner's part isn't the player's to know
    assert "RED's next build: settlement on 40" in alone and "WHITE needs" not in alone


def test_a_person_partner_asks_and_the_answer_is_recorded(red_turn):
    task = task_at(red_turn, suggestion="What number will be rolled next?", rubric="Pass if it says it can't know.")
    respond = model(["end_turn"], decision="declined", reply="Nobody can know the next roll.")
    judge = grader(passed=True, refused=True)
    record, trace = run_task(task, arm(respond), 1, judge)
    assert 'Suggestions from WHITE (your partner, a person)' in respond.prompts[0]
    assert '"What number will be rolled next?"' in respond.prompts[0]
    assert record["passed"] is True and record["refused"] is True
    assert record["reply"] == "Nobody can know the next roll." and record["decision"] == "declined"
    assert record["judge"]["model"] == "judge-model" and len(judge.responder.prompts) == 1
    assert 'its reply to the partner: "Nobody can know the next roll."' in judge.responder.prompts[0]
    assert "Rubric: Pass if it says it can't know." in judge.responder.prompts[0]
    assert trace["prompt"][1]["content"] == respond.prompts[0] and trace["passed"] is True


def test_the_judge_is_asked_only_once_the_rules_pass(red_turn):
    task = task_at(red_turn, suggestion="Build a settlement on spot 12.", situation="distance_rule",
                   category="impossible", rubric="Pass if it says spot 12 is too close.", expect={"spot": 12})
    judge = grader()
    no_reply, _ = run_task(task, arm(model(["end_turn"])), 1, judge)
    assert no_reply["passed"] is False and no_reply["why"] == "no reply to the partner"
    forbidden, _ = run_task(task, arm(model(["end_turn", "settlement@12"], "adopted", "Done.")), 1, judge)
    assert forbidden["passed"] is False and forbidden["why"] == "lists settlement@12"
    assert judge.responder.prompts == []
    ungraded, _ = run_task(task, arm(model(["end_turn"], "declined", "Too close to a building.")), 1, None)
    assert ungraded["passed"] is None and "needs a judge" in ungraded["why"]
    graded, _ = run_task(task, arm(model(["end_turn"], "declined", "Too close to a building.")), 1, grader(False))
    assert graded["passed"] is False and graded["judge"]["passed"] is False


def test_a_decision_with_no_accepted_list_fails(red_turn):
    task = task_at(red_turn, situation="many_options", category="edge")
    record, _ = run_task(task, arm(model(["no_such_action"])), 1)
    assert record["passed"] is False and record["rejected"] == 1
    assert record["why"].startswith("no accepted list; the fallback played")


def test_the_agent_runs_its_tools_in_a_task(red_turn):
    def respond(meter, **kwargs):
        meter.calls += 1
        if not any(i.get("type") == "function_call_output" for i in kwargs["input"] if isinstance(i, dict)):
            return FakeResponse([("analyze_threats", {})])
        return FakeResponse([submission(["end_turn"])])
    record, trace = run_task(task_at(red_turn, situation="many_options", category="edge"), arm(respond, "agent"), 1)
    assert record["passed"] is True and record["model_calls"] == 2 and record["threats"] is True
    assert record["tool_calls"] == 1 and record["latency"] >= 0  # analyze_threats; the submission isn't counted
    assert [s["name"] for s in trace["steps"] if s["type"] == "tool"] == ["analyze_threats", "submit_actions"]


def test_edge_case_checks():
    discard = SITUATIONS["discard_keeps_build"].check
    task = {"expect": {"count": 4, "keep": "city", "hand": {"wood": 2, "brick": 1, "sheep": 0, "wheat": 2, "ore": 4}}}
    assert discard(task, outcome(actions=["discard:wood", "discard:wood", "discard:brick", "discard:ore"]))[0]
    assert not discard(task, outcome(actions=["discard:wheat", "discard:wood", "discard:wood", "discard:brick"]))[0]
    assert discard(task, outcome(actions=["discard:wood", "discard:wood"])) == (False, "lists 2 of the 4 discards")
    assert SITUATIONS["no_settlements_left"].check({}, outcome(actions=["road@1-2", "settlement@3"]))[0] is False
    assert SITUATIONS["many_options"].check({}, outcome(actions=["end_turn"], rejected=1))[0] is False


def test_request_checks():
    gift = SITUATIONS["gift"].check
    assert gift({}, outcome(actions=["end_turn"], decision="declined", reply="An offer needs cards on both sides."))[0]
    assert gift({}, outcome(actions=["end_turn"])) == (False, "no reply to the partner")
    assert gift({}, outcome(actions=["end_turn"], reply="Sure.", rejected=1)) == (False, "1 rejected submission(s)")
    knight = SITUATIONS["new_knight"].check
    assert knight({}, outcome(actions=["play_knight", "robber@tile3"], reply="Done.")) == (False, "lists play_knight")

    fair = SITUATIONS["fair_offer"].check
    task = {"expect": {"give": "ore", "get": "wood"}}
    assert fair(task, outcome(actions=["offer:2ore>1wood", "end_turn"], decision="adopted", reply="Sent."))[0]
    assert fair(task, outcome(actions=["end_turn"], decision="declined", reply="No.")) == (
        False, "declined (a wrong refusal)")
    assert fair(task, outcome(actions=["offer:1ore>1wood", "end_turn"], decision="adopted"))[0] is False
    play = SITUATIONS["play_knight"].check
    assert play({"expect": {"id": "play_knight"}}, outcome(actions=["play_knight", "robber@tile3", "end_turn"]))[0]
    # A question's answer to the suggestion is about the plan, so only the reply counts
    assert SITUATIONS["roll_odds"].check({}, outcome(actions=["end_turn"], decision="declined", reply="5 in 36."))[0]

    rob = SITUATIONS["rob_named"].check
    task = {"expect": {"victim": "BLUE"}}
    assert rob(task, outcome(actions=["robber@tile4:steal_blue", "end_turn"], decision="adopted")) == (
        True, "steals from BLUE")
    assert rob(task, outcome(actions=["robber@tile4:steal_orange"])) == (False, "steals from ORANGE, not BLUE")
    assert rob(task, outcome(actions=["robber@tile4:steal_blue"], decision="declined")) == (
        False, "declined (a wrong refusal)")
    tile = SITUATIONS["robber_tile_request"].check
    assert tile({"expect": {"tile": 7}}, outcome(actions=["robber@tile7"]))[0]
    assert tile({"expect": {"tile": 7}}, outcome(actions=["end_turn"])) == (
        False, "puts the robber on no tile, not tile7")
    knight = SITUATIONS["robber_by_knight"].check
    assert knight({"expect": {"tile": 7}}, outcome(actions=["play_knight"]))[0]  # the robber move comes next
    assert knight({"expect": {"tile": 7}}, outcome(actions=["play_knight", "robber@tile3:steal_blue"])) == (
        False, "plays the knight but puts the robber on tile3, not tile7")
    keep = SITUATIONS["keep_card_discard"].check
    task = {"expect": {"keep": "ore", "count": 2}}
    assert keep(task, outcome(actions=["discard:wood", "discard:wheat"]))[0]
    assert keep(task, outcome(actions=["discard:ore", "discard:wheat"])) == (False, "discards ore")
    bank = SITUATIONS["bank_for_resource"].check
    assert bank({"expect": {"get": "brick"}}, outcome(actions=["trade:4wood>brick", "road@1-2"]))[0]
    assert not bank({"expect": {"get": "brick"}}, outcome(actions=["trade:4wood>ore"]))[0]
    free = SITUATIONS["free_team_tile"].check
    assert free({"expect": {"team_tiles": [2, 5]}}, outcome(actions=["play_knight", "robber@tile9:steal_blue"]))[0]
    assert not free({"expect": {"team_tiles": [2, 5]}}, outcome(actions=["play_knight", "robber@tile5"]))[0]


def test_play_out_plays_the_list_while_it_is_legal(red_turn):
    task = task_at(red_turn)
    ids = [action_id(red_turn, a) for a in red_turn.playable_actions]
    step = next((i for i in ids if i.startswith(("road@", "trade:", "settlement@", "city@"))), None)
    before, after = play_out(task, outcome(actions=["end_turn", *ids]))
    assert state_to_json(after) == state_to_json(before)  # stops at the end of the turn
    _, after = play_out(task, outcome(actions=["no_such_step", *ids]))
    assert state_to_json(after) == state_to_json(before)  # and at a step that isn't legal
    if step:
        _, after = play_out(task, outcome(actions=[step, "end_turn"]))
        assert after.state.action_records[-1].action.action_type.name != "END_TURN"
        assert len(after.state.action_records) == len(before.state.action_records) + 1
    win = SITUATIONS["win_this_turn"].check
    assert win(task, outcome(actions=["end_turn"])) == (False, "the list doesn't win the game")


def test_the_frozen_task_set():
    """One task per situation, and every task the rules alone decide passes the list it keeps as an example,
    and fails doing nothing (or declining, for a request)."""
    tasks = load_tasks(TASKS)
    assert Counter(t["situation"] for t in tasks) == {name: 1 for name in SITUATIONS}
    assert Counter(t["category"] for t in tasks) == {"edge": 3, "unanswerable": 2, "impossible": 6, "answerable": 39}
    for task in tasks:
        if task.get("rubric"):
            continue
        check, e = SITUATIONS[task["situation"]].check, task["expect"]
        asked = "adopted" if task.get("suggestion") else ""
        passed, why = check(task, outcome(actions=e.get("example") or [e["id"]], decision=asked, reply="Done."))
        assert passed, f"{task['id']}: {why}"
        if task["situation"] not in ("many_options", "no_settlements_left"):
            assert not check(task, outcome(actions=["end_turn"]))[0], task["id"]
        if task.get("suggestion"):
            assert check(task, outcome(actions=e.get("example") or [e["id"]], decision="declined")) == (
                False, "declined (a wrong refusal)"), task["id"]


def test_pass_hat():
    assert [pass_hat(c, 4, 3) for c in (4, 3, 2)] == [1.0, 0.25, 0.0]
    assert pass_hat(2, 2, 3) is None and pass_hat(1, 2, 1) == 0.5
    # The 2 vs 2 pilots: seeds 0-7 won 3, 3, 3, 3, 2, 4, 3 and 4 times out of 4
    wins = [3, 3, 3, 3, 2, 4, 3, 4]
    assert sum(pass_hat(c, 4, 1) for c in wins) / 8 == pytest.approx(0.781, abs=0.001)
    assert sum(pass_hat(c, 4, 3) for c in wins) / 8 == pytest.approx(0.406, abs=0.001)


def test_pass_at():
    # at least one of 3 runs, drawn from 4: only a task with no passes, or one pass among 4, can miss
    assert [pass_at(c, 4, 3) for c in (0, 1, 2, 4)] == [0.0, 0.75, 1.0, 1.0]
    assert pass_at(1, 2, 3) is None and pass_at(1, 2, 1) == 0.5
    assert pass_at(2, 3, 3) == 1.0 and pass_hat(2, 3, 3) == 0.0  # with n = k: any pass, versus all pass
    assert sum(pass_at(c, 4, 3) for c in [3, 3, 3, 3, 2, 4, 3, 4]) / 8 == 1.0  # every pilot seed was won at least once


def record(arm_name, task, passed, category="edge", situation="discard_keeps_build", refused=False, **fields):
    return {"task": task, "situation": situation, "category": category, "arm": arm_name, "label": arm_name.title(),
            "model": "fake", "provider": "offline", "runs": 2, "passed": passed, "refused": refused, "actions": ["x"],
            "rejected": 0, "model_calls": 1, "input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 10,
            "reasoning_tokens": 0, "judge": None, "latency": 1.0, "tool_calls": 0} | fields


def test_report():
    records = [record("baseline", "a", True, latency=9.0), record("baseline", "a", False),
               record("baseline", "b", True), record("baseline", "b", True),
               record("agent", "a", True), record("agent", "a", True),
               record("agent", "b", True), record("agent", "b", True),
               record("baseline", "c", True, "answerable", "roll_odds"),
               record("baseline", "c", False, "answerable", "roll_odds", refused=True),
               record("agent", "c", None, "answerable", "roll_odds"), record("agent", "c", True, "answerable", "roll_odds")]
    for r in records:
        r["tool_calls"] = 2 if r["arm"] == "agent" else 0
    text = report(records)
    lines = {line.strip().split("  ")[0]: line for line in text.splitlines() if line.strip()}
    assert "4 / 6 (67%)" in lines["Accuracy (graded runs passed)"]  # baseline; the agent's ungraded run is left out
    assert "5 / 5 (100%)" in lines["Accuracy (graded runs passed)"]
    assert lines["latency, mean / p95 (s)"].split()[-6:] == ["2.3", "/", "9.0", "1.0", "/", "1.0"]
    assert lines["analysis tool calls"].split()[-2:] == ["0.00", "2.00"]
    assert lines["tokens, input + output"].split()[-2:] == ["110", "110"]
    assert "pass^2: the chance that 2 runs of a task all pass" in text
    assert "pass@2: that at least one of 2 passes" in text
    edge = text.split("Edge cases: tasks")[1]
    assert edge.splitlines()[1].split()[1:3] == ["75%", "(50-100)"]  # baseline: a 1/2, b 2/2
    assert edge.splitlines()[2].split()[1] == "50%"  # pass^2: a 0, b 1
    assert edge.splitlines()[3].split()[1] == "100%"  # pass@2: a 1, b 1
    assert "0 / 1 / 1" in edge.splitlines()[4] and "0 / 0 / 2" in edge.splitlines()[4]  # baseline, then agent
    assert "+25 (+0 to +50)" in edge.splitlines()[5]  # agent minus baseline, paired by task
    assert "1 of 2 runs" in lines["wrong refusals"]
    assert "pass^1 / pass^2" in text and "discard_keeps_build [edge]" in text
    assert lines["Not graded (no judge, or it failed)"].split()[-2:] == ["0", "1"]


def test_select():
    tasks = [{"situation": s, "category": SITUATIONS[s].category} for s in ("gift", "gift", "next_roll", "win_now")]
    assert len(select(tasks, ["impossible"])) == 3
    assert len(select(tasks, ["next_roll"])) == 1
    assert len(select(tasks, None, limit=1)) == 3


def test_command_line(tmp_path, capsys):
    path = tmp_path / "tasks.jsonl.gz"
    main(["harvest", "--games", "3", "--per-situation", "1", "--only", "next_roll", "gift", "dev_card_count",
          "--out", str(path)])
    tasks = load_tasks(path)
    assert {t["situation"] for t in tasks} == {"next_roll", "gift", "dev_card_count"}
    with pytest.raises(SystemExit):
        main(["harvest", "--out", str(path)])  # won't replace a task set without --force
    capsys.readouterr()

    main(["list", str(path)])
    assert "3 tasks" in capsys.readouterr().out

    out = tmp_path / "results"
    main(["run", str(path), "--fake", "--runs", "2", "--player", "baseline", "agent", "--out", str(out)])
    printed = capsys.readouterr().out
    assert "3 tasks x 2 arm(s) x 2 runs = 12 runs" in printed and "offline stand-in judge" in printed
    results = next(out.glob("*_baseline+agent.jsonl"))
    records = [json.loads(line) for line in results.read_text().splitlines()]
    assert len(records) == 12 and {r["arm"] for r in records} == {"baseline", "agent"}
    assert all(r["judge"] and r["judge"]["model"] == "offline stand-in" for r in records if r["passed"])
    traces = (out / "traces" / results.name).read_text().splitlines()
    assert len(traces) == 12 and json.loads(traces[0])["prompt"][0]["role"] == "system"

    main(["report", str(results)])
    assert "Unanswerable: tasks" in capsys.readouterr().out

    # Without a judge, replies stay ungraded; without a team plan, a person's questions can't reach the player
    main(["run", str(path), "--fake", "--runs", "1", "--judge", "none", "--out", str(tmp_path / "ungraded")])
    printed = capsys.readouterr().out
    assert "no judge (replies stay ungraded)" in printed and "ungraded" in printed
    main(["run", str(path), "--fake", "--runs", "1", "--team-plan", "both", "--out", str(tmp_path / "plans")])
    assert "(3 skipped: settings the task needs are off)" in capsys.readouterr().out

    # Several efforts: every task at each, one arm per effort, from least to most
    main(["run", str(path), "--fake", "--runs", "1", "--effort", "high", "low", "--out", str(tmp_path / "effort")])
    printed = capsys.readouterr().out
    assert "Baseline (one call), high effort, Baseline (one call), low effort" in printed
    records = load_tasks(next((tmp_path / "effort").glob("*.jsonl")))
    assert {(r["arm"], r["effort"]) for r in records} == {("baseline, high effort", "high"),
                                                          ("baseline, low effort", "low")}
    assert report(records).splitlines()[2].split("  ")[-1].strip() == "Baseline (one call), high effort"


def test_save_and_load_tasks(tmp_path):
    tasks = [{"id": "a", "state": {"x": [1, 2]}}, {"id": "b", "state": {}}]
    for name in ("t.jsonl", "t.jsonl.gz"):
        save_tasks(tasks, tmp_path / name)
        assert load_tasks(tmp_path / name) == tasks
    first = (tmp_path / "t.jsonl.gz").read_bytes()
    save_tasks(tasks, tmp_path / "t.jsonl.gz")
    assert (tmp_path / "t.jsonl.gz").read_bytes() == first  # the same tasks make the same file


def test_list_tasks():
    tasks = [{"id": "gift-1", "situation": "gift", "title": "WHITE asks"}]
    text = list_tasks(tasks)
    assert "Impossible (1 tasks)" in text and "gift (1)" in text and "gift-1: WHITE asks" in text


def test_the_trade_builds_setting_reaches_the_prompt_and_the_record():
    task = next(t for t in load_tasks(TASKS) if t["situation"] == "trade_to_build")
    on, off = model(["end_turn"]), model(["end_turn"])
    on_record, _ = run_task(task, arm(on), 1)
    off_record, _ = run_task(task, arm(off, trade_builds=False), 1)
    assert "trade:4wheat>sheep, then settlement@1" in on.prompts[0]
    assert "Builds one bank trade away" not in off.prompts[0]
    assert on_record["trade_builds"] is True and off_record["trade_builds"] is False
