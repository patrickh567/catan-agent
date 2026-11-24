"""The board drawing, the live table behind the viewer, and the page's pure helpers (the NiceGUI page itself is
tested in test_viewer_page)."""

import asyncio
import math

from catanatron import Color
from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import RESOURCES, ActionPrompt
from catanatron.state_functions import player_has_rolled, player_key

from catan_agent.actions import action_id
from catan_agent.boardinfo import edge
from catan_agent.boardsvg import NODE_OFFSETS, center, node_positions, render_board
from catan_agent.play import preset
from catan_agent.table import Seat, Table
from catan_agent.viewer import dev_card_moves, headline

from conftest import bot_game


def test_dev_cards_show_what_can_be_played_now_and_why_not():
    game = bot_game(4)
    state = game.state
    while not (state.current_prompt == ActionPrompt.PLAY_TURN and not state.is_initial_build_phase
               and player_has_rolled(state, state.current_color())):
        game.play_tick()
    color = state.current_color()
    ps, key = state.player_state, player_key(state, color)

    def rows(**hand_and_cards):
        for r in RESOURCES:
            ps[f"{key}_{r}_IN_HAND"] = hand_and_cards.get(r.lower(), 0)
        for name, value in hand_and_cards.items():
            if name.isupper():
                ps[f"{key}_{name}"] = value
        game.playable_actions = generate_playable_actions(state)
        choices = {action_id(game, a): a for a in game.playable_actions}
        return {row["label"]: row for row in dev_card_moves(game, color, choices)}

    held = rows(sheep=1, KNIGHT_IN_HAND=1, KNIGHT_OWNED_AT_START=False, MONOPOLY_IN_HAND=1,
                MONOPOLY_OWNED_AT_START=True, VICTORY_POINT_IN_HAND=1, HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN=False)
    assert held["Buy a development card"]["why"] == "you need 1 more wheat, 1 more ore"
    assert not held["Buy a development card"]["ids"]
    assert held["Knight"]["why"].startswith("bought this turn") and not held["Knight"]["ids"]
    assert len(held["Monopoly"]["ids"]) == 5 and held["Monopoly"]["why"] == ""  # one per resource to take
    assert held["Victory point"]["why"].startswith("counts toward your points") and not held["Victory point"]["ids"]
    assert "Road building" not in held  # only cards in hand get a row

    played = rows(sheep=1, wheat=1, ore=1, MONOPOLY_IN_HAND=1, HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN=True)
    assert played["Buy a development card"]["ids"] == ["buy_dev_card"]
    assert played["Monopoly"]["why"] == "you've already played a development card this turn"


def test_the_plan_headline_keeps_at_most_ten_words():
    assert headline("Build toward ore and wheat for cities") == "Build toward ore and wheat for cities"
    assert headline("one two three four five six seven eight nine ten eleven") == \
        "one two three four five six seven eight nine ten…"


def test_every_tile_agrees_where_its_corners_are():
    catan_map = bot_game(0).state.board.map
    positions = node_positions(catan_map)
    for coordinate, tile in catan_map.tiles.items():
        cx, cy = center(coordinate)
        for ref, node in tile.nodes.items():
            dx, dy = NODE_OFFSETS[ref]
            assert math.dist(positions[node], (cx + dx, cy + dy)) < 1e-6


def test_the_svg_draws_every_tile_road_and_building():
    game = bot_game(4)
    for _ in range(260):
        if game.winning_color():
            break
        record = game.play_tick()
        render_board(game, highlight=record.action)  # every kind of last move draws
    board = game.state.board
    svg = render_board(game, highlight=record.action, show_ids=True)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert svg.count('class="tile"') == 19
    assert svg.count('class="port"') == 9
    assert svg.count('class="spot-id"') == 54
    assert svg.count('class="road"') == len({edge(*e) for e in board.roads})
    assert svg.count('class="building"') == len(board.buildings)
    assert 'class="spot-id"' not in render_board(game, show_ids=False)


def offline_table(seed=3) -> Table:
    table = Table()
    table.seats = [Seat(Color.ORANGE, "MCTS bot"), Seat(Color.RED, "Agent (offline stand-in)"),
                   Seat(Color.BLUE, "WeightedRandom bot"), Seat(Color.WHITE, "ValueFunction bot")]
    table.seats[0].kind = "Random bot"  # quick; the MCTS bot works too but is slower
    table.seed, table.delay, table.max_turns = seed, 0, 150
    table.new_game()
    return table


def test_the_table_seats_players_in_order_and_plays_to_the_end():
    table = offline_table()
    assert list(table.view.state.colors) == [Color.ORANGE, Color.RED, Color.BLUE, Color.WHITE]
    assert set(table.llm) == {Color.RED}

    async def play():
        table.start()
        await table.task

    asyncio.run(play())
    assert table.finished and not table.running and table.error is None
    assert table.view.state.num_turns == table.game.state.num_turns
    assert table.llm[Color.RED].stats["decision_points"] > 0


def test_a_game_can_start_mid_game_with_the_person_to_play():
    table = Table()
    preset(table, teams=True, offline=True, seed=9, from_turn=40)
    state = table.game.state
    assert 40 <= state.num_turns < 44  # bots played every seat to turn 40, then on to the start of Red's turn
    assert state.current_color() == Color.RED and state.current_prompt == ActionPrompt.PLAY_TURN
    assert not player_has_rolled(state, Color.RED)
    assert table.view.state.num_turns == state.num_turns
    assert table.llm[Color.WHITE].stats["decision_points"] == 0  # a stand-in bot played the agent's seat
    assert table.chat.feed[0]["text"].startswith(f"Bots played every seat for the first {state.num_turns} turns")


def test_bots_play_to_the_turn_asked_for_without_a_person():
    table = offline_table()
    table.from_turn = 12
    table.new_game()
    assert table.game.state.num_turns == 12 and table.game.winning_color() is None
    assert table.llm[Color.RED].stats["decision_points"] == 0


def test_a_move_from_a_replaced_game_is_discarded():
    table = offline_table()

    async def scenario():
        pending = asyncio.ensure_future(table.tick())
        await asyncio.sleep(0)  # the move is now running in a worker thread
        table.new_game()  # replaces the game mid-move
        assert await pending is False
        assert table.view.state.action_records == []  # the new game is untouched

    asyncio.run(scenario())
