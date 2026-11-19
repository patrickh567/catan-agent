"""Leak test (PLAN.md §5.4): change only information a player can't see, and check that nothing the
player sees changes: the prompt text, the legal-action descriptions and every analysis tool."""

import json
import random

from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES, ActionRecord, ActionType
from catanatron.state_functions import player_key, player_num_dev_cards, player_num_resource_cards

from catan_agent.actions import action_id
from catan_agent.analysis import analyze_actions, analyze_expansion, analyze_resources, analyze_threats
from catan_agent.view import decision_text, player_view, static_board_text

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
            state.action_records[i] = ActionRecord(action, rng.choice(DEVELOPMENT_CARDS))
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
