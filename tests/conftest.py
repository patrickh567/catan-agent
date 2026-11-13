"""Shared helpers: bot-only games to take snapshots from (no API calls)."""

from __future__ import annotations

from catanatron import Color, Game
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer

COLORS = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]


def bot_game(seed: int) -> Game:
    return Game([WeightedRandomPlayer(Color.RED), WeightedRandomPlayer(Color.BLUE),
                 WeightedRandomPlayer(Color.WHITE), ValueFunctionPlayer(Color.ORANGE)], seed=seed)


def snapshots(seeds, every: int, max_ticks: int = 1500):
    """Yield the live game every `every` ticks while bots play it. Don't modify what you're given."""
    for seed in seeds:
        game = bot_game(seed)
        for tick in range(max_ticks):
            if game.winning_color() is not None:
                break
            if tick % every == 0:
                yield game
            game.play_tick()
