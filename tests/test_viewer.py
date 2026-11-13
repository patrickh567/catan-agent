"""The board drawing and the live table behind the viewer (the NiceGUI page itself isn't tested here)."""

import asyncio
import math

from catanatron import Color

from catan_agent.boardinfo import edge
from catan_agent.boardsvg import NODE_OFFSETS, center, node_positions, render_board
from catan_agent.table import Seat, Table

from conftest import bot_game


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


def test_a_move_from_a_replaced_game_is_discarded():
    table = offline_table()

    async def scenario():
        pending = asyncio.ensure_future(table.tick())
        await asyncio.sleep(0)  # the move is now running in a worker thread
        table.new_game()  # replaces the game mid-move
        assert await pending is False
        assert table.view.state.action_records == []  # the new game is untouched

    asyncio.run(scenario())
