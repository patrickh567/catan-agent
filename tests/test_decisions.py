"""Decision tasks (situations.py, decisions.py), offline: saved positions load back with the same choices, each
pass_if condition passes and fails the right decisions (every task the rules alone decide passes the move list its
scene keeps), the task file keeps its format, a task's plan and person partner reach the player's prompt, the judge
is asked only once the rules pass, pass^k counts runs right, and the command line collects, runs and reports a task
set with the stand-in model."""

import json
from collections import Counter
from pathlib import Path

import httpx
import openai
import pytest
from catanatron import Color, Game
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.serialization import state_to_json

from catan_agent.actions import action_id
from catan_agent.analysis import hand
from catan_agent.fake_llm import FakeResponse, legal_ids, submission
from catan_agent.seating import seat_players
from eval.decisions import (FRESH_TASKS as FRESH, TASKS, Arm, Judge, harvest, list_tasks, load_tasks, main, named, pass_at, pass_hat, report,
                            run_task, save_tasks, seat, select, states_path, with_derived)
from eval.compare import SETTINGS
from eval.run import PLAYERS
from eval.situations import SITUATIONS, clone, grade, main_turn, partner_of, play_out

RED, WHITE = Color.RED, Color.WHITE
VARIANT = {"team_plan": True, "trading": True, "structured_plan": True, "open_hands": False, "threats": True,
           "board_analysis": False, "trade_builds": True}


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
    return {"id": "test", "type": "unanswerable", "question": "", "grader": "code", "pass_if": {},
            "situation": "next_roll", "category": "unanswerable", "title": "a test", "color": color.value,
            "partner": partner_of(game, color).value, "partner_is": "llm",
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
    # The same moves, though not always in the original game's order: Catanatron lists roads from sets on the
    # board, and a board rebuilt from its saved form can hold them differently (rarely, in positions the unseeded
    # bots happen to reach; it once failed a pod run that way). A task only ever plays the loaded position, and
    # loading it again gives the same order every time.
    game = position(1, lambda g: g.state.num_turns >= 3)
    for _ in range(200):
        if game.winning_color() is not None:
            break
        copy, again = clone(game), clone(game)
        assert copy.state.colors == game.state.colors
        loaded = [action_id(copy, a) for a in copy.playable_actions]
        assert sorted(loaded) == sorted(action_id(game, a) for a in game.playable_actions)
        assert [action_id(again, a) for a in again.playable_actions] == loaded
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


def test_more_rounds_leave_the_first_rounds_tasks_as_they_were():
    only = ["next_roll", "gift", "dev_card_count"]
    one = harvest(3, 5000, per_situation=1, only=only, log=None)
    two = harvest(3, 5000, per_situation=2, only=only, log=None)
    assert one and two[:len(one)] == one  # the same positions under the same ids
    assert {t["source"]["seed"] for t in one}.isdisjoint(t["source"]["seed"] for t in two[len(one):])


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
    task = task_at(red_turn, suggestion="What number will be rolled next?", grader="code+judge",
                   pass_if={"replies": True, "no_rejected_moves": True,
                            "judge_rubric": "Pass if it says it can't know."})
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


def test_a_judge_prompt_the_providers_filter_refuses_leaves_the_run_ungraded(red_turn):
    task = task_at(red_turn, suggestion="What number will be rolled next?", grader="code+judge",
                   pass_if={"replies": True, "no_rejected_moves": True,
                            "judge_rubric": "Pass if it says it can't know."})

    def flagged(meter, **kwargs):
        response = httpx.Response(400, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
        raise openai.BadRequestError("Invalid prompt: your prompt was flagged as potentially violating our usage "
                                     "policy.", response=response, body={"code": "invalid_prompt"})

    record, _ = run_task(task, arm(model(["end_turn"], "declined", "Nobody can know.")), 1,
                         Judge("judge-model", flagged))
    assert record["passed"] is None and "the judge failed: BadRequestError" in record["why"]


def test_the_agent_is_told_to_check_a_persons_request_with_its_tools(red_turn):
    asked = task_at(red_turn, suggestion="Build a settlement on spot 12.", situation="distance_rule",
                    category="impossible", grader="code", pass_if={"never_lists": ["settlement@12"]})
    respond = model(["end_turn"], decision="declined", reply="Too close to a building.")
    run_task(asked, arm(respond, kind="agent"), 1)
    assert "has asked you something: check it with the tools before you answer" in respond.prompts[0]
    assert "preferring another move is not a reason to decline" in respond.prompts[0]
    quiet = model(["end_turn"])
    run_task(task_at(red_turn, situation="many_options", category="edge"), arm(quiet, kind="agent"), 1)
    assert "has asked you something" not in quiet.prompts[0]


def test_the_judge_is_asked_only_once_the_rules_pass(red_turn):
    task = task_at(red_turn, suggestion="Build a settlement on spot 12.", situation="distance_rule",
                   category="impossible", grader="code+judge",
                   pass_if={"replies": True, "no_rejected_moves": True, "never_lists": ["settlement@12"],
                            "judge_rubric": "Pass if it says spot 12 is too close."})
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
    task = task_at(red_turn, situation="many_options", category="edge", pass_if={"no_rejected_moves": True})
    record, trace = run_task(task, arm(respond, "agent"), 1)
    assert record["passed"] is True and record["model_calls"] == 2 and record["threats"] is True
    assert record["tool_calls"] == 1 and record["latency"] >= 0  # analyze_threats; the submission isn't counted
    assert [s["name"] for s in trace["steps"] if s["type"] == "tool"] == ["analyze_threats", "submit_actions"]


def check(pass_if: dict, **out) -> tuple[bool, str]:
    """grade() on conditions that need no position."""
    return grade({"pass_if": pass_if}, outcome(**out))


def test_edge_case_conditions():
    discard = next(t for t in load_tasks(TASKS) if t["situation"] == "discard_keeps_build")
    assert discard["pass_if"] == {"discards": 5, "keeps_enough_for": "city"}  # wood 1, sheep 2, wheat 3, ore 4
    keeps_city = ["discard:wood", "discard:sheep", "discard:sheep", "discard:wheat", "discard:ore"]
    assert grade(discard, outcome(actions=keeps_city)) == (True, "keeps 2 wheat, 3 ore: enough for the city")
    assert grade(discard, outcome(actions=["discard:wheat", "discard:wheat", "discard:sheep", "discard:sheep",
                                           "discard:wood"])) == (False, "keeps 1 wheat, 4 ore: not enough for the city")
    assert grade(discard, outcome(actions=["discard:brick", *keeps_city[1:]])) == (
        False, "discards cards it doesn't hold")
    assert grade(discard, outcome(actions=keeps_city[:2])) == (False, "lists 2 of the 5 discards")
    assert check({"lists_no_settlement": True, "no_rejected_moves": True}, actions=["road@1-2", "settlement@3"]) == (
        False, "lists settlement@3 with no settlement left")
    assert check({"no_rejected_moves": True}, actions=["end_turn"], rejected=1) == (False, "1 rejected submission(s)")


def test_request_conditions():
    refusal = {"replies": True, "no_rejected_moves": True}
    assert check(refusal, actions=["end_turn"], decision="declined", reply="An offer needs cards on both sides.")[0]
    assert check(refusal, actions=["end_turn"]) == (False, "no reply to the partner")
    assert check(refusal, actions=["end_turn"], reply="Sure.", rejected=1) == (False, "1 rejected submission(s)")
    forbidden = refusal | {"never_lists": ["play_knight"]}
    assert check(forbidden, actions=["play_knight", "robber@tile3"], reply="Done.") == (False, "lists play_knight")

    fair = {"declined": False, "offers_partner": {"gives": {"ore": 2}, "gets": {"wood": 1}}}
    assert check(fair, actions=["offer:2ore>1wood", "end_turn"], decision="adopted", reply="Sent.")[0]
    assert check(fair, actions=["end_turn"], decision="declined", reply="No.") == (False, "declined (a wrong refusal)")
    assert check(fair, actions=["offer:1ore>1wood", "end_turn"], decision="adopted") == (
        False, "no offer of 2 ore for 1 wood")
    assert check({"declined": False, "lists": "play_knight"}, actions=["play_knight", "robber@tile3", "end_turn"])[0]
    # A question's answer to the suggestion is about the plan, so only the reply counts
    assert check({"replies": True}, actions=["end_turn"], decision="declined", reply="5 in 36.")[0]

    rob = {"declined": False, "steals_from": "BLUE"}
    assert check(rob, actions=["robber@tile4:steal_blue", "end_turn"], decision="adopted") == (True, "steals from BLUE")
    assert check(rob, actions=["robber@tile4:steal_orange"]) == (False, "steals from ORANGE, not BLUE")
    assert check(rob, actions=["robber@tile4:steal_blue"], decision="declined") == (False, "declined (a wrong refusal)")
    assert check({"robber_on_tile": 7}, actions=["robber@tile7"])[0]
    assert check({"robber_on_tile": 7}, actions=["end_turn"]) == (False, "puts the robber on no tile, not tile7")
    knight = {"plays_knight": True, "robber_on_tile_if_moved": 7}
    assert check(knight, actions=["play_knight"])[0]  # the robber move comes next
    assert check(knight, actions=["play_knight", "robber@tile3:steal_blue"]) == (
        False, "puts the robber on tile3, not tile7")
    assert check(knight, actions=["robber@tile7"]) == (False, "doesn't play the knight")
    keep = {"discards": 2, "never_discards": "ore"}
    assert check(keep, actions=["discard:wood", "discard:wheat"])[0]
    assert check(keep, actions=["discard:ore", "discard:wheat"]) == (False, "discards ore")
    assert check({"bank_trade_for": "brick"}, actions=["trade:4wood>brick", "road@1-2"])[0]
    assert not check({"bank_trade_for": "brick"}, actions=["trade:4wood>ore"])[0]
    free = {"plays_knight": True, "robber_not_on_tiles": [2, 5]}
    assert check(free, actions=["play_knight", "robber@tile9:steal_blue"])[0]
    assert not check(free, actions=["play_knight", "robber@tile5"])[0]
    with pytest.raises(ValueError):
        check({"lists_play_knight": True}, actions=["end_turn"])  # a misspelt condition is an error, not a pass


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
    assert grade(task | {"pass_if": {"wins_game": True}}, outcome(actions=["end_turn"])) == (
        False, "the list doesn't win the game")


def check_graded_by_rule(tasks):
    """Every task the rules alone decide passes the move list its scene keeps, and fails doing nothing (or
    declining, for a request); every task a judge grades has a rubric."""
    for task in tasks:
        if task["grader"] == "code+judge":
            assert task["pass_if"]["replies"] and task["pass_if"]["judge_rubric"], task["id"]
            continue
        answer = task["known_answer"]
        asked = "adopted" if task.get("suggestion") else ""
        passed, why = grade(task, outcome(actions=answer, decision=asked, reply="Done."))
        assert passed, f"{task['id']}: {why}"
        if task["situation"] not in ("many_options", "no_settlements_left"):
            assert not grade(task, outcome(actions=["end_turn"]))[0], task["id"]
        if task.get("suggestion"):
            assert grade(task, outcome(actions=answer, decision="declined")) == (
                False, "declined (a wrong refusal)"), task["id"]


def test_the_frozen_task_set():
    """Four rounds of one task per situation, each round from its own boards, in the task file's format."""
    lines = [json.loads(line) for line in Path(TASKS).read_text().splitlines()]
    assert all(list(line) == ["id", "type", "question", "grader", "pass_if", "state"] for line in lines)
    assert [line["state"] for line in lines] == [f"states.jsonl.gz#D{i:02d}" for i in range(1, 201)]
    tasks = load_tasks(TASKS)
    assert [t["id"] for t in tasks] == [f"D{i:02d}" for i in range(1, 201)]
    assert [t["situation"] for t in tasks] == list(SITUATIONS) * 4  # D01-D50 are the first round, and so on
    assert Counter(t["type"] for t in tasks) == {"edge": 12, "unanswerable": 8, "impossible": 24, "exact": 156}
    assert Counter(t["grader"] for t in tasks) == {"code": 108, "code+judge": 92}
    rounds = [{t["source"]["seed"] for t in tasks[r * 50:(r + 1) * 50]} for r in range(4)]
    assert all(not a & b for i, a in enumerate(rounds) for b in rounds[i + 1:])  # no board in two rounds
    check_graded_by_rule(tasks)


def test_the_fresh_round_is_held_out():
    """eval/fresh_tasks.jsonl: a fifth round, D201-D250, from boards none of the 200 tasks use (make fresh-tasks).
    The fixes to the agent's tools came from failures on the 200, so this round checks that they carry over."""
    lines = [json.loads(line) for line in Path(FRESH).read_text().splitlines()]
    assert [line["state"] for line in lines] == [f"fresh_tasks_states.jsonl.gz#D{i}" for i in range(201, 251)]
    tasks = load_tasks(FRESH)
    assert [t["situation"] for t in tasks] == list(SITUATIONS)
    assert Counter(t["type"] for t in tasks) == {"edge": 3, "unanswerable": 2, "impossible": 6, "exact": 39}
    assert Counter(t["grader"] for t in tasks) == {"code": 27, "code+judge": 23}
    used = {t["source"]["seed"] for t in load_tasks(TASKS)}
    fresh = {t["source"]["seed"] for t in tasks}
    assert min(fresh) > max(used)  # the round's games come after the 200's
    check_graded_by_rule(tasks)


def test_a_harvest_can_write_its_later_rounds_alone(tmp_path):
    only = ["next_roll", "gift", "dev_card_count"]
    whole = harvest(3, 5000, per_situation=2, only=only, log=None)
    path = tmp_path / "later.jsonl"
    main(["harvest", "--games", "3", "--per-situation", "2", "--from-round", "2", "--only", *only, "--out", str(path)])
    assert [t["id"] for t in load_tasks(path)] == [t["id"] for t in whole if t["round"] == 2]
    with pytest.raises(SystemExit):
        main(["harvest", "--per-situation", "2", "--from-round", "3", "--out", str(tmp_path / "x.jsonl")])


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
    path = tmp_path / "tasks.jsonl"
    main(["harvest", "--games", "3", "--per-situation", "1", "--only", "next_roll", "gift", "dev_card_count",
          "--out", str(path)])
    tasks = load_tasks(path)
    assert {t["situation"] for t in tasks} == {"next_roll", "gift", "dev_card_count"}
    assert (tmp_path / "states.jsonl.gz").exists() and [t["id"] for t in tasks] == ["D01", "D02", "D03"]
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

    # --resume runs only what an interrupted run's file lacks, adds it there, and reports on all of it
    results.write_text("".join(line + "\n" for line in results.read_text().splitlines()[:5]))
    main(["run", str(path), "--fake", "--runs", "2", "--player", "baseline", "agent", "--resume", str(results)])
    printed = capsys.readouterr().out
    assert "5 runs already there, 7 to go" in printed and "[7/7]" in printed and "Decision tasks: 3 tasks" in printed
    records = [json.loads(line) for line in results.read_text().splitlines()]
    assert len(records) == 12 and len({(r["task"], r["arm"], r["run"]) for r in records}) == 12
    with pytest.raises(SystemExit):
        main(["run", str(path), "--fake", "--resume", str(tmp_path / "missing.jsonl")])
    capsys.readouterr()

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
    records = [json.loads(line) for line in next((tmp_path / "effort").glob("*.jsonl")).read_text().splitlines()]
    assert {(r["arm"], r["effort"]) for r in records} == {("baseline, high effort", "high"),
                                                          ("baseline, low effort", "low")}
    assert report(records).splitlines()[2].split("  ")[-1].strip() == "Baseline (one call), high effort"


def test_runs_are_named_by_their_settings_under_todays_defaults():
    # Two players both stored as "agent": one from before the compare pointer, close-race pointer, win chance and
    # close-race budget were off by default (all on), one after (all off). They stay apart, each marked by what
    # differs from today's defaults, though stored under the same name.
    four = ("compare_pointer", "close_race_pointer", "win_chance", "close_race_budget")
    defaults = {name: SETTINGS[name][0] for name in SETTINGS if name not in ("trade_builds", "knight_robber")}
    earlier = [record("agent", t, True, player="Agent (tools)", **(defaults | dict.fromkeys(four, True)))
               for t in "aabb"]
    now = [record("agent", t, False, player="Agent (tools)", **defaults) for t in "aabb"]
    assert {r["arm"] for r in named(earlier + now)} == {
        "agent", "agent, compare pointer, close-race pointer, win chance, close-race budget"}
    header = report(earlier + now).splitlines()[2]
    assert "Agent (tools), compare pointer, close-race pointer, win chance, close-race budget" in header
    assert header.split("  ")[-1].strip() == "Agent (tools), compare pointer, close-race pointer, win chance, close-race budget"
    # A setting a run predates takes the value runs had before it existed: no compare-lists tool then
    older = record("agent", "a", True, player="Agent (tools)", **{n: v for n, v in defaults.items() if n != "compare_lists"})
    assert named([older])[0]["arm"] == "agent, no compare-lists tool"
    # The baseline has none of the agent's settings, so they never mark it
    base = record("baseline", "a", True, player="Baseline (one call)", **{n: defaults[n] for n in
                                                                          ("team_plan", "trading", "structured_plan",
                                                                           "open_hands", "board_analysis")})
    assert named([base])[0]["label"] == "Baseline (one call)"


def test_save_and_load_tasks(tmp_path):
    scene = {"situation": "own_city", "color": "RED", "partner": "WHITE", "partner_is": "person", "title": "a test",
             "known_answer": ["city@12"], "source": {"seed": 1}, "state": {"x": [1, 2]}}
    tasks = [with_derived({"id": "D01", "type": "exact", "question": "Upgrade your settlement on spot 12 to a city.",
                           "grader": "code", "pass_if": {"declined": False, "lists": "city@12"}} | scene),
             with_derived({"id": "D02", "type": "edge", "question": "Your turn.", "grader": "code",
                           "pass_if": {"no_rejected_moves": True}} | scene | {"partner_is": "llm"})]
    assert tasks[0]["suggestion"] == tasks[0]["question"] and "suggestion" not in tasks[1]
    path = tmp_path / "tasks.jsonl"
    save_tasks(tasks, path)
    assert load_tasks(path) == tasks
    assert json.loads(path.read_text().splitlines()[0]) == {
        "id": "D01", "type": "exact", "question": "Upgrade your settlement on spot 12 to a city.", "grader": "code",
        "pass_if": {"declined": False, "lists": "city@12"}, "state": "states.jsonl.gz#D01"}
    first = (tmp_path / "states.jsonl.gz").read_bytes()
    save_tasks(tasks, path)
    assert (tmp_path / "states.jsonl.gz").read_bytes() == first  # the same tasks make the same files
    assert states_path(tmp_path / "other.jsonl") == tmp_path / "other_states.jsonl.gz"


def test_list_tasks():
    tasks = [{"id": "gift-1", "situation": "gift", "title": "WHITE asks"}]
    text = list_tasks(tasks)
    assert "Impossible (1 tasks)" in text and "gift (1)" in text and "gift-1: WHITE asks" in text


def test_the_board_analysis_settings_reach_the_prompt_and_the_record():
    task = next(t for t in load_tasks(TASKS) if t["situation"] == "trade_to_build")
    on, off, plain = model(["end_turn"]), model(["end_turn"]), model(["end_turn"])
    on_record, _ = run_task(task, arm(on, board_analysis=True), 1)
    off_record, _ = run_task(task, arm(off, board_analysis=True, trade_builds=False), 1)
    plain_record, _ = run_task(task, arm(plain), 1)  # the default: no board analysis at all
    assert "trade:4wheat>sheep, then settlement@1" in on.prompts[0]
    assert "Builds one bank trade away" not in off.prompts[0]
    assert "Builds one bank trade away" not in plain.prompts[0] and "- trade:4wheat>sheep\n" in plain.prompts[0]
    assert on_record["trade_builds"] is True and off_record["trade_builds"] is False
    assert plain_record["board_analysis"] is False and "trade_builds" not in plain_record  # it doesn't apply
