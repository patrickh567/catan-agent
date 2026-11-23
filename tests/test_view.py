"""What a player sees. The leak test (PLAN.md §5.4): change only information a player can't see, and check that
nothing the player sees changes: the prompt text with and without board analysis, and every analysis tool. Then
the default prompt, which is the state and the rules with no analysis of the board (PLAN.md §5.2), and the lists
that board analysis adds: the builds one bank trade away and the robber moves a knight leads to."""

import json
import random
import re

from catanatron import Color, Game, RandomPlayer
from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES, Action, ActionRecord, ActionType
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.serialization import state_from_json
from catanatron.state_functions import player_key, player_num_dev_cards, player_num_resource_cards

from catan_agent.actions import action_id
from catan_agent.analysis import (analyze_actions, analyze_discards, analyze_expansion, analyze_hands,
                                 analyze_partner_offers, analyze_resources, analyze_threats,
                                 analyze_turns_to_win, compare_lists)
from catan_agent.fake_llm import FakeModel, legal_ids
from catan_agent.players import BaselinePlayer
from catan_agent.seating import seat_players
from catan_agent.view import decision_text, one_trade_builds, player_view, static_board_text
from eval.decisions import TASKS, load_tasks

from conftest import COLORS, snapshots

MEMORY = {"objective": "city on 12", "observations": "", "reconsider_if": ""}
PROBE = ["buy_dev_card", "play_monopoly:ore", "robber@N:steal_blue", "play_knight", "end_turn"]


def visible(game, me, slow: bool = True) -> tuple:
    """Everything `me` sees. slow=False leaves out the three tools that replay the log or run the race
    estimate (about 0.1-0.5 s each late in a game), which the leak test checks on every fourth position."""
    legal = {action_id(game, a) for a in game.playable_actions}
    mate = game.state.colors[(game.state.colors.index(me) + 2) % 4]  # as if partners, for the offers tool
    fast = (
        static_board_text(game),
        static_board_text(game, board_analysis=True),
        player_view(game, me, MEMORY),
        player_view(game, me, MEMORY, board_analysis=True),
        decision_text(game, me, game.playable_actions),
        decision_text(game, me, game.playable_actions, board_analysis=True),
        json.dumps(analyze_resources(game, me)),
        json.dumps(analyze_expansion(game, me)),
        json.dumps(analyze_actions(game, me, PROBE, legal)),
        json.dumps(analyze_threats(game, me)),
        json.dumps(analyze_discards(game, me)),
        json.dumps(analyze_partner_offers(game, me, mate, plan={f"needs:{mate.value}": "1 ore",
                                                                f"spares:{mate.value}": "2 wood"}, offers_left=2)),
    )
    if not slow:
        return fast
    return fast + (
        json.dumps(analyze_hands(game, me)),
        json.dumps(analyze_turns_to_win(game, me, partner=mate)),
        json.dumps(compare_lists(game, me, [PROBE, ["end_turn"]], [legal, legal], partner=mate)),
    )


def hide_differently(game, me, rng, keep=()):
    """A copy that differs from `game` only in what `me` can't see. `keep`: other colors whose hidden
    information `me` is shown as well (a person shares their cards with their chat partner), left as is."""
    known = {me, *keep}
    copy = game.copy()
    state = copy.state
    for color in state.colors:
        if color in known:
            continue
        key = player_key(state, color)
        cards = [rng.choice(RESOURCES) for _ in range(player_num_resource_cards(state, color))]
        for r in RESOURCES:
            state.player_state[f"{key}_{r}_IN_HAND"] = cards.count(r)
        devs = [rng.choice(DEVELOPMENT_CARDS) for _ in range(player_num_dev_cards(state, color))]
        for d in DEVELOPMENT_CARDS:
            state.player_state[f"{key}_{d}_IN_HAND"] = devs.count(d)
        state.player_state[f"{key}_ACTUAL_VICTORY_POINTS"] = (
            state.player_state[f"{key}_VICTORY_POINTS"] + devs.count("VICTORY_POINT"))
    rng.shuffle(state.development_listdeck)
    for i, record in enumerate(state.action_records):
        action = record.action
        if action.action_type == ActionType.BUY_DEVELOPMENT_CARD and action.color not in known:
            card = rng.choice(DEVELOPMENT_CARDS)  # Catanatron keeps the card in the action too, not only the result
            state.action_records[i] = ActionRecord(Action(action.color, action.action_type, card), card)
        if (action.action_type == ActionType.MOVE_ROBBER and action.value[1] is not None
                and not known & {action.color, action.value[1]}):
            state.action_records[i] = ActionRecord(action, rng.choice(RESOURCES))
    copy.random = state.random = random.Random(rng.random())
    return copy


def test_hidden_information_never_changes_what_a_player_sees():
    rng = random.Random(0)
    checked = 0
    for game in snapshots(range(5), every=13):
        for me in game.state.colors:
            slow = checked % 4 == 0  # the slow tools on every fourth position
            assert visible(hide_differently(game, me, rng), me, slow) == visible(game, me, slow)
            checked += 1
    assert checked > 100


def test_the_check_would_notice_a_change_to_your_own_hand():
    """Guards against a vacuous leak test: the player's own cards must show up."""
    game = next(g for g in snapshots([1], every=97) if g.state.num_turns > 20)
    me = game.state.colors[0]
    copy = game.copy()
    key = player_key(copy.state, me)
    copy.state.player_state[f"{key}_WOOD_IN_HAND"] += 3
    assert visible(copy, me) != visible(game, me)


def test_builds_one_trade_away_are_listed_after_the_legal_actions():
    """The trade_to_build failure (eval/RESULTS.md): RED is one sheep short of a settlement on spot 1, and 4 wheat
    buy the sheep. The settlement isn't legal until after the trade, so the legal actions didn't show it."""
    task = next(t for t in load_tasks(TASKS) if t["situation"] == "trade_to_build")
    doc = json.loads(json.dumps(task["state"]))
    game = state_from_json(doc, [RandomPlayer(Color[c]) for c in doc["colors"]])
    red = Color[task["color"]]
    text = decision_text(game, red, game.playable_actions, board_analysis=True)
    assert "- trade:4wheat>sheep, then settlement@1: settlement: ore 11, wheat 10, wood 9 (9 pips)" in text
    assert legal_ids(text) == [action_id(game, a) for a in game.playable_actions]  # not read as legal actions
    assert "Builds one bank trade away" not in decision_text(game, red, game.playable_actions, board_analysis=True,
                                                             trade_builds=False)

    game.state.player_state[f"{player_key(game.state, red)}_SHEEP_IN_HAND"] += 1  # now it's affordable outright
    actions = generate_playable_actions(game.state)
    assert "settlement@1" in [action_id(game, a) for a in actions]
    assert not any("settlement@1" in line for line in one_trade_builds(game, red, actions))


def test_with_a_knight_to_play_the_prompt_lists_the_robber_moves_it_leads_to():
    # Before, a list that played a knight had to guess the robber move that follows it: the baseline guessed wrong
    # ~140 times in 200 games, and its fallback then played the engine's first robber move.
    game = next(g for g in snapshots(range(20), every=1)
                if any(a.action_type == ActionType.PLAY_KNIGHT_CARD for a in g.playable_actions))
    me = game.state.current_color()
    text = decision_text(game, me, game.playable_actions, board_analysis=True)
    header = "Robber moves after play_knight (not legal yet: list play_knight, then one of these):"
    assert header in text
    listed = re.findall(r"^- (robber@\S+): robber to tile", text.split(header)[1], re.M)
    after = game.copy()
    after.execute(next(a for a in after.playable_actions if a.action_type == ActionType.PLAY_KNIGHT_CARD))
    assert sorted(listed) == sorted(action_id(after, a) for a in after.playable_actions)  # just what becomes legal
    assert header not in decision_text(game, me, game.playable_actions, board_analysis=True, knight_robber=False)
    assert header not in decision_text(game, me, game.playable_actions)  # nor in the default prompt


ANALYSIS = ("(id: what it does)", "expected production", "bank trade rates", "Builds one bank trade away",
            "Robber moves after play_knight", "total pips")


def test_by_default_the_prompt_is_the_state_with_no_analysis_of_the_board():
    prompts = []

    def capture(meter, **kwargs):
        prompts.append((kwargs["input"][0]["content"], kwargs["input"][1]["content"]))
        return FakeModel()(meter, **kwargs)

    player = BaselinePlayer(Color.RED, model="fake", responder=capture)
    game = Game(seat_players(3, player, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=3)
    while game.winning_color() is None and game.state.num_turns < 60:
        game.play_tick()
    assert {"setup", "turn"} <= {decision_point_kind(user) for _, user in prompts}
    for system, user in prompts:
        assert not any(part in system or part in user for part in ANALYSIS)
        assert not re.search(r"^  \d+: .*pips", system, re.M)  # no spot's pip total
        assert re.search(r"^  [A-S] [a-z]+ \d+ \(\d+ pips\)", system, re.M)  # a tile's pips, as on its token
        listed = user.split("Legal actions right now:\n", 1)[1].split("\n\n", 1)[0].splitlines()
        assert listed and all(re.fullmatch(r"- \S+", line) for line in listed)  # each legal id alone
        assert legal_ids(user) == [line[2:] for line in listed]
    # With board analysis on, the same player sees the notes again
    noted = BaselinePlayer(Color.RED, model="fake", responder=FakeModel(), board_analysis=True)
    game = Game(seat_players(3, noted, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=3)
    user = noted.messages(game, game.playable_actions, "")[1]["content"]
    assert "Legal actions right now (id: what it does):" in user and "Your expected production per roll" in user
    assert re.search(r"^  \d+: .*\(\d+ pips\)", noted.system_prompt, re.M)  # each spot's pip total


def decision_point_kind(user: str) -> str:
    return "setup" if "DECISION: Setup" in user else "turn" if "DECISION: Your turn" in user else "other"
