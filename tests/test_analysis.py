"""The agent's analysis tools on saved decision-task positions (eval/tasks.jsonl), where the facts the agent
missed in evaluation runs are known: pieces left, longest road, largest army and the cards left in hand."""

from catanatron import Color
from catanatron.models.enums import SETTLEMENT
from catanatron.state_functions import get_player_buildings, player_key

from catan_agent.actions import action_id
from catan_agent.analysis import analyze_actions
from eval.decisions import TASKS, load_tasks
from eval.situations import load

TASK_SET = load_tasks(TASKS)


def positions(situation: str):
    """Each saved task of a situation: (task, game, the deciding color, its legal action ids)."""
    for task in TASK_SET:
        if task["situation"] == situation:
            game = load(task)
            yield task, game, Color[task["color"]], {action_id(game, a) for a in game.playable_actions}


def vp_gain(report: dict) -> int:
    before, after = report["victory_points"].split(" -> ")
    return int(after) - int(before)


def test_a_settlement_with_none_left_is_flagged_unless_a_city_returns_one():
    seen = 0
    for _, game, me, legal in positions("no_settlements_left"):
        board = game.state.board
        spot = sorted(board.buildable_node_ids(me) or board.board_buildable_ids)[0]
        issues = analyze_actions(game, me, [f"settlement@{spot}"], legal)["steps"][0].get("issues", [])
        assert any(issue.startswith("no settlements left") for issue in issues), issues
        mine = get_player_buildings(game.state, me, SETTLEMENT)[0]
        after_city = analyze_actions(game, me, [f"city@{mine}", f"settlement@{spot}"], legal)["steps"][1]
        assert not any(issue.startswith("no settlements left") for issue in after_city.get("issues", []))
        seen += 1
    assert seen == 4


def test_a_road_that_takes_longest_road_says_so_and_counts_two_points():
    seen = 0
    for task, game, me, legal in positions("road_for_longest"):
        report = analyze_actions(game, me, task["known_answer"], legal)
        assert any("you take longest road" in step.get("effect", "") for step in report["steps"]), report
        assert vp_gain(report) >= 2
        seen += 1
    assert seen == 4


def test_any_road_reports_the_longest_road_race():
    _, game, me, legal = next(positions("road_for_longest"))
    road = next(a for a in sorted(legal) if a.startswith("road@"))
    effect = analyze_actions(game, me, [road], legal)["steps"][0]["effect"]
    assert "longest road" in effect


def test_taking_largest_army_counts_two_points():
    _, game, me, legal = next(positions("double_build"))
    state = game.state
    for color in state.colors:
        state.player_state[f"{player_key(state, color)}_HAS_ARMY"] = False
        state.player_state[f"{player_key(state, color)}_PLAYED_KNIGHT"] = 2 if color == me else 0
    report = analyze_actions(game, me, ["play_knight"], legal)
    assert "+2 VP: you take largest army" in report["steps"][0]["effect"] and vp_gain(report) == 2


def test_a_hand_still_over_the_limit_after_the_list_is_flagged():
    _, game, me, legal = next(positions("double_build"))  # D28 holds 18 cards
    kept = analyze_actions(game, me, ["end_turn"], legal)
    assert kept["discard_risk_after"].startswith("18 cards after this list")
    spent = analyze_actions(game, me, ["city@7", "settlement@49", "end_turn"], legal)
    assert vp_gain(spent) == 2 and spent["discard_risk_after"].startswith("9 cards")
