"""What a player sees. The leak test (PLAN.md §5.4): change only information a player can't see, and check that
nothing the player sees changes: the prompt text, the legal-action descriptions and every analysis tool. Then the
builds one bank trade away, which the legal actions alone don't show (PLAN.md §5.2)."""

import json
import random
import re

from catanatron import Color, RandomPlayer
from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES, ActionRecord, ActionType
from catanatron.serialization import state_from_json
from catanatron.state_functions import player_key, player_num_dev_cards, player_num_resource_cards

from catan_agent.actions import action_id
from catan_agent.analysis import analyze_actions, analyze_expansion, analyze_resources, analyze_threats
from catan_agent.fake_llm import legal_ids
from catan_agent.view import decision_text, one_trade_builds, player_view, static_board_text
from eval.decisions import TASKS, load_tasks

from conftest import snapshots

MEMORY = {"objective": "city on 12", "observations": "", "reconsider_if": ""}
PROBE = ["buy_dev_card", "play_monopoly:ore", "robber@tile3:steal_blue", "play_knight", "end_turn"]


def visible(game, me) -> tuple:
    legal = {action_id(game, a) for a in game.playable_actions}
    return (
        static_board_text(game),
        player_view(game, me, MEMORY),
        decision_text(game, me, game.playable_actions),
        json.dumps(analyze_resources(game, me)),
        json.dumps(analyze_expansion(game, me)),
        json.dumps(analyze_actions(game, me, PROBE, legal)),
        json.dumps(analyze_threats(game, me)),
    )


def hide_differently(game, me, rng):
    """A copy that differs from `game` only in what `me` can't see."""
    copy = game.copy()
    state = copy.state
    for color in state.colors:
        if color == me:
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
        if action.action_type == ActionType.BUY_DEVELOPMENT_CARD and action.color != me:
            state.action_records[i] = ActionRecord(action, rng.choice(DEVELOPMENT_CARDS))
        if (action.action_type == ActionType.MOVE_ROBBER and action.value[1] is not None
                and me not in (action.color, action.value[1])):
            state.action_records[i] = ActionRecord(action, rng.choice(RESOURCES))
    copy.random = state.random = random.Random(rng.random())
    return copy


def test_hidden_information_never_changes_what_a_player_sees():
    rng = random.Random(0)
    checked = 0
    for game in snapshots(range(5), every=13):
        for me in game.state.colors:
            assert visible(hide_differently(game, me, rng), me) == visible(game, me)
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
    text = decision_text(game, red, game.playable_actions)
    assert "- trade:4wheat>sheep, then settlement@1: settlement: ore 11, wheat 10, wood 9 (9 pips)" in text
    assert legal_ids(text) == [action_id(game, a) for a in game.playable_actions]  # not read as legal actions
    assert "Builds one bank trade away" not in decision_text(game, red, game.playable_actions, trade_builds=False)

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
    text = decision_text(game, me, game.playable_actions)
    header = "Robber moves after play_knight (not legal yet: list play_knight, then one of these):"
    assert header in text
    listed = re.findall(r"^- (robber@\S+): robber to tile", text.split(header)[1], re.M)
    after = game.copy()
    after.execute(next(a for a in after.playable_actions if a.action_type == ActionType.PLAY_KNIGHT_CARD))
    assert sorted(listed) == sorted(action_id(after, a) for a in after.playable_actions)  # just what becomes legal
    assert header not in decision_text(game, me, game.playable_actions, knight_robber=False)
