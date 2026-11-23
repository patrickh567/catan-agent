"""The agent's analysis tools on saved decision-task positions (eval/tasks.jsonl), where the facts the agent
missed in evaluation runs are known: pieces left, longest road, largest army, the cards left in hand, and the
builds that score points this turn."""

import re
from collections import Counter
from itertools import combinations

from catanatron import Color
from catanatron.models.enums import SETTLEMENT
from catanatron.state_functions import get_player_buildings, player_key

from catan_agent.actions import action_id
from catan_agent.analysis import (_win_chance, analyze_actions, analyze_discards, analyze_partner_offers,
                                  analyze_resources, analyze_threats, analyze_turns_to_win, compare_lists, hand,
                                  production)
from eval.decisions import TASKS, load_tasks
from eval.situations import grade, load, partner_of, play_out, points

from conftest import snapshots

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


POINT_SITUATIONS = ("double_build", "road_for_longest", "settlement_now", "win_this_turn", "spend_big_hand")


def outcome(actions: list[str]) -> dict:
    """A decision that submitted `actions`, as the graders read it."""
    return {"first": actions[0], "actions": actions, "fallback": None, "rejected": 0, "api_errors": 0,
            "decision": "", "reply": "", "plan_before": {}, "plan_after": {}, "plan_changed": False,
            "explanation": ""}


def test_points_this_turn_lists_play_out_as_claimed_and_answer_the_point_tasks():
    # In the 200-task run both players failed these situations most: a second build, the road that takes
    # longest road, a sure settlement passed over for a development card.
    seen = Counter()
    for situation in POINT_SITUATIONS:
        for task, game, me, _ in positions(situation):
            lists = analyze_resources(game, me)["points_this_turn"]
            assert isinstance(lists, list) and lists, task["id"]
            assert [e["points"] for e in lists] == sorted({e["points"] for e in lists}, reverse=True)
            for entry in lists:  # each list plays out in the engine and scores what it says
                before, after = play_out(task, outcome(entry["actions"] + ["end_turn"]))
                assert points(after, me) - points(before, me) == entry["points"], (task["id"], entry)
                assert entry["wins"] == (points(after, me) >= game.vps_to_win), (task["id"], entry)
            assert any(grade(task, outcome(e["actions"] + ["end_turn"]))[0] for e in lists), (task["id"], lists)
            seen[situation] += 1
    assert set(seen.values()) == {4}


def test_points_this_turn_only_on_the_players_turn_after_rolling():
    task, game, me, _ = next(positions("discard_keeps_build"))  # a 7: discarding, not building
    assert analyze_resources(game, me)["points_this_turn"] == "on your turn, after rolling"


def test_the_robber_report_names_its_tile_and_everyone_it_blocks():
    # Both players passed a quarter of these: the reply named the tile but left out a player, often itself.
    seen = 0
    for task, game, me, _ in positions("robber_blocks"):
        tile, players = re.search(r"names (tile [A-S]) and says it blocks ([A-Z, ]+?) \(", task["pass_if"]["judge_rubric"]).groups()
        partner = Color[task["partner"]]
        report = analyze_resources(game, me, partner)["robber"]
        assert report == analyze_threats(game, me, partner)["robber_now"] and report.startswith(f"on {tile} (")
        named = {c for c in Color if re.search(rf"\b{c.value}\b", report)} | ({me} if "blocks you" in report or ", you " in report else set())
        assert named == {Color[p] for p in players.split(", ")}, (task["id"], report)
        seen += 1
    assert seen == 4


def test_a_partners_impossible_request_gets_the_rule_that_forbids_it():
    # In the 200-task run the agent adopted a settlement next to a building, and told its partner it couldn't
    # afford to upgrade a settlement only the partner could upgrade.
    seen = Counter()
    for situation, rule in (("distance_rule", "by the distance rule no one can ever settle there"),
                            ("partner_city", "only its owner can upgrade it to a city")):
        for task, game, me, legal in positions(situation):
            asked = task["pass_if"]["never_lists"]
            issues = analyze_actions(game, me, asked, legal, partner=Color[task["partner"]])["steps"][0]["issues"]
            assert any(rule in issue for issue in issues), (task["id"], issues)
            seen[situation] += 1
    assert set(seen.values()) == {4}


def test_a_spot_one_road_away_gets_the_roads_to_build_first():
    # The agent declined "Build a road to spot 0 and settle there" when it could afford both.
    seen = 0
    for task, game, me, legal in positions("settle_via_road"):
        spot = task["pass_if"]["settles_one_of"][0]
        issues = analyze_actions(game, me, [f"settlement@{spot}"], legal)["steps"][0]["issues"]
        hint = next(issue for issue in issues if issue.startswith("not connected to your roads: build "))
        roads = hint.removeprefix("not connected to your roads: build ").removesuffix(" first").split(", ")
        assert grade(task, outcome(roads + [f"settlement@{spot}", "end_turn"]))[0], (task["id"], hint)
        seen += 1
    assert seen == 4


def test_the_best_discards_keep_the_build_in_every_discard_task():
    seen = 0
    for task, game, me, legal in positions("discard_keeps_build"):
        report = analyze_discards(game, me)
        best = report["best"][0]["actions"]
        assert set(best) <= legal and len(best) == report["discard"], (task["id"], best)
        assert grade(task, outcome(best))[0], (task["id"], report["best"][0])
        seen += 1
    assert seen == 4  # one per round of the task set


def test_each_discard_option_discards_what_is_asked_from_the_cards_held():
    checked = 0
    for game in snapshots(range(8), every=1):
        state = game.state
        if not state.is_discarding:
            continue
        me = state.current_color()
        report = analyze_discards(game, me)
        held, count = hand(game, me), state.discard_counts[state.color_to_index[me]]
        assert report["discard"] == count and report["best"]
        for option in report["best"]:
            dropped = Counter(a.split(":")[1] for a in option["actions"])
            assert sum(dropped.values()) == count
            assert option["hand_after"] == {r: n - dropped[r] for r, n in held.items()}
        assert len({tuple(o["actions"]) for o in report["best"]}) == len(report["best"])  # no option twice
        checked += 1
    assert checked > 5
    calm = next(g for g in snapshots([1], every=5) if not g.state.is_discarding and g.state.num_turns > 10)
    assert analyze_discards(calm, calm.state.current_color())["discarding_now"] is False


def test_an_offer_to_the_partner_completes_the_build_one_card_short_in_every_trade_task():
    seen = 0
    for task, game, me, legal in positions("trade_to_build"):
        mate = partner_of(game, me)
        report = analyze_partner_offers(game, me, mate, plan={}, offers_left=2)
        mine = [o for o in report["offers"] if o["then"]]
        assert mine, (task["id"], report)
        for offer in mine:  # each checks out step by step, assuming the partner accepts (offers are never among
            # the legal actions: the agent adds one it can make, as here)
            steps = analyze_actions(game, me, [offer["action"], *offer["then"]], legal | {offer["action"]},
                                    partner=mate, offers_left=2)
            assert steps["all_steps_ok"], (task["id"], offer, steps)
        assert any(grade(task, outcome([o["action"], *o["then"], "end_turn"]))[0] for o in mine), task["id"]
        seen += 1
    assert seen == 4


def test_offers_follow_the_team_plan_and_open_hands():
    task, game, me, legal = next(positions("trade_to_build"))  # D24: RED is one sheep short of a settlement
    mate, held = partner_of(game, me), hand(game, me)
    name = mate.value
    listed = analyze_partner_offers(game, me, mate, plan={f"spares:{name}": "1 sheep", f"needs:{name}": "1 wood"},
                                    offers_left=2)["offers"]
    first = listed[0]
    assert first["then"] == ["settlement@1"] and first["action"].endswith(">1sheep")
    assert first["partner"] == f"{name} listed it among their spares" and "1wood" in first["action"]  # their need
    gift = next(o for o in listed if not o["then"])  # the wood they need, for one card back
    assert gift["action"].startswith("offer:1wood>") and held["wood"] >= 1
    # With open hands, nothing is asked that the partner doesn't hold: an empty hand can pay for no offer
    nothing = analyze_partner_offers(game, me, mate, plan={}, offers_left=2, partner_hand=dict.fromkeys(held, 0))
    assert isinstance(nothing["offers"], str)
    spent = analyze_partner_offers(game, me, mate, plan={}, offers_left=0)
    assert spent["note"] == "No offers left this turn." and "offers" not in spent
    assert analyze_partner_offers(game, me, None) == {"note": "Only partners trade, in 2 vs 2 games."}


def test_a_player_who_can_win_this_turn_needs_no_rounds():
    seen = 0
    for task, game, me, _ in positions("win_this_turn"):
        report = analyze_turns_to_win(game, me, partner=partner_of(game, me))
        mine = next(p for p in report["players"] if p["player"] == "you")
        assert mine["rounds_to_win"] == 0 and mine["plan"][0].endswith(": now"), (task["id"], mine)
        seen += 1
    assert seen == 4


def test_race_plans_reach_the_target_and_keep_to_the_distance_rule():
    checked = 0
    for game in snapshots(range(4), every=29):
        if game.state.is_initial_build_phase:
            assert "note" in analyze_turns_to_win(game, game.state.colors[0])
            continue
        me = game.state.colors[0]
        report = analyze_turns_to_win(game, me, partner=game.state.colors[2])
        rounds = [99 if isinstance(p["rounds_to_win"], str) else p["rounds_to_win"] for p in report["players"]]
        assert rounds == sorted(rounds) and all(r >= 0 for r in rounds)
        graph = game.state.board.buildable_subgraph
        for p in report["players"]:
            spots = [int(m[1]) for step in p["plan"] if (m := re.match(r"settlement on (\d+)", step))]
            assert not any(graph.has_edge(a, b) for a, b in combinations(spots, 2)), p
        if "fastest_opponent" in report:
            assert report["fastest_opponent"]["player"] not in (me.value, game.state.colors[2].value)
        checked += 1
    assert checked > 10


def test_compare_lists_puts_a_winning_list_first_and_a_broken_one_last():
    seen = 0
    for task, game, me, legal in positions("win_this_turn"):
        winning = next(e["actions"] for e in analyze_resources(game, me)["points_this_turn"] if e["wins"])
        broken = ["settlement@999", "end_turn"]
        report = compare_lists(game, me, [["end_turn"], broken, winning + ["end_turn"]], [legal] * 3,
                               partner=partner_of(game, me), offers_left=2)
        first, wrong, win = report["lists"]
        assert report["best_list"] == 3 and win["your_rounds_to_win_after"] == 0, (task["id"], report)
        assert first["your_rounds_to_win_after"] >= 1  # after ending the turn, the next build is a turn away
        assert not wrong["plays_as_written"] and wrong["problems"]
        assert wrong["your_rounds_to_win_after"].startswith("not estimated")
        seen += 1
    assert seen == 4


def test_compare_lists_never_scores_a_legal_build_now_worse_than_ending_the_turn():
    pairs = 0
    for situation in ("double_build", "settlement_now", "city_now", "spend_big_hand"):
        for task, game, me, legal in positions(situation):
            for build in sorted(a for a in legal if a.startswith(("city@", "settlement@"))):
                report = compare_lists(game, me, [["end_turn"], [build, "end_turn"]], [legal] * 2,
                                       partner=partner_of(game, me), offers_left=2)
                wait, now = (e["your_rounds_to_win_after"] for e in report["lists"])
                assert isinstance(wait, str) or isinstance(now, str) or now <= wait, (task["id"], build, report)
                pairs += 1
    assert pairs > 20


def test_the_chance_an_opponent_wins_on_its_next_turn():
    from catanatron.state_functions import get_visible_victory_points
    from catan_agent.analysis import pieces_left
    game = next(g for g in snapshots([2], every=1) if not g.state.is_initial_build_phase)
    them = game.state.colors[1]
    board, target = game.state.board, game.vps_to_win
    pieces = pieces_left(game.state, them)

    def chance(hand, vp, rolls=1, knight=0.0, pieces=pieces):
        return _win_chance(game, them, {hand: 1.0}, vp, board, pieces, 0, (None, 0), rolls, knight, False)
    assert chance((0, 0, 0, 2, 3), target - 1) == 1.0  # the cards for a city on one of its settlements, 1 point short
    assert chance((0, 0, 0, 2, 3), target - 4) == 0.0  # 4 points short: out of reach in one turn
    assert chance((0, 0, 0, 0, 0), target - 1, pieces={"settlement": 0, "city": 0, "road": 0}) == 0.0  # nothing to build
    assert chance((0, 0, 0, 0, 0), target) == 1.0  # already at the points
    assert chance((4, 0, 0, 2, 2), target - 1) == 1.0  # an ore short, with 4 wood for a bank trade
    made = production(game, them)
    short = max(("wheat", "ore"), key=made.get)  # one card short of a city, in what it produces most of
    if made[short]:
        hand_ = (0, 0, 0, 2 - (short == "wheat"), 3 - (short == "ore"))
        assert 0.0 < chance(hand_, target - 1, rolls=3) <= 1.0  # the rolls before its turn may bring it
        assert chance(hand_, target - 1, rolls=3) >= chance(hand_, target - 1, rolls=1)


def test_compare_lists_gives_the_chance_only_with_the_setting_and_never_after_a_winning_list():
    for task, game, me, legal in positions("win_this_turn"):
        winning = next(e["actions"] for e in analyze_resources(game, me)["points_this_turn"] if e["wins"])
        mate = partner_of(game, me)
        report = compare_lists(game, me, [["end_turn"], winning + ["end_turn"]], [legal] * 2, partner=mate)
        assert report["best_list"] == 2 and "chance_they_win_on_their_next_turn_after" not in report["lists"][1]
        off = compare_lists(game, me, [["end_turn"], winning + ["end_turn"]], [legal] * 2, partner=mate,
                            win_chance=False)
        assert not any("chance" in key for e in off["lists"] for key in e)
        assert "chance_they_win_on_their_next_turn" not in off["if_you_end_your_turn_now"]
