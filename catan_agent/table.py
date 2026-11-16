"""A live game for the viewer: any mix of LLM players and bots, played one move at a time.

Moves run in a worker thread so the page stays responsive while an LLM thinks. After each move the
table keeps a frozen copy of the game (`view`) for drawing, so the page never reads the engine's
state while a move is being applied. No NiceGUI here, so tests can drive it with plain asyncio.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from catanatron import Color, Game, RandomPlayer
from catanatron.players.mcts import MCTSPlayer
from catanatron.players.minimax import AlphaBetaPlayer
from catanatron.players.playouts import GreedyPlayoutsPlayer
from catanatron.players.search import VictoryPointPlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer

from .fake_llm import FakeModel
from .llm import MODELS
from .players import AgentPlayer, BaselinePlayer, LLMPlayer
from .run import seat_in_order

SEAT_TYPES = {
    "Agent (LLM)": lambda color, model, effort: AgentPlayer(color, model=model, effort=effort),
    "Baseline (LLM)": lambda color, model, effort: BaselinePlayer(color, model=model, effort=effort),
    "Agent (offline stand-in)": lambda color, *_: AgentPlayer(color, model="offline", responder=FakeModel()),
    "Baseline (offline stand-in)": lambda color, *_: BaselinePlayer(color, model="offline", responder=FakeModel()),
    "WeightedRandom bot": lambda color, *_: WeightedRandomPlayer(color),
    "ValueFunction bot": lambda color, *_: ValueFunctionPlayer(color),
    "AlphaBeta bot": lambda color, *_: AlphaBetaPlayer(color),
    "VictoryPoint bot": lambda color, *_: VictoryPointPlayer(color),
    "GreedyPlayouts bot": lambda color, *_: GreedyPlayoutsPlayer(color),
    "MCTS bot": lambda color, *_: MCTSPlayer(color),
    "Random bot": lambda color, *_: RandomPlayer(color),
}
USES_API = {"Agent (LLM)", "Baseline (LLM)"}


@dataclass
class Seat:
    color: Color
    kind: str


class Table:
    def __init__(self):
        self.seats = [Seat(Color.RED, "Agent (LLM)"), Seat(Color.BLUE, "WeightedRandom bot"),
                      Seat(Color.WHITE, "WeightedRandom bot"), Seat(Color.ORANGE, "ValueFunction bot")]
        self.seed, self.model, self.effort, self.max_turns = 0, MODELS[0], "low", 250
        self.vps_to_win = 10
        self.teams = False  # 2 vs 2: seats 1 and 3 against seats 2 and 4
        self.delay = 0.6  # seconds between moves
        self.game = self.view = None
        self.labels: dict[Color, str] = {}
        self.llm: dict[Color, LLMPlayer] = {}
        self.running = False
        self.version = 0  # bumped whenever there is something new to draw
        self.generation = 0  # bumped by new_game, so a move still running for an old game is discarded
        self.last_action = None
        self.error: str | None = None
        self.task: asyncio.Task | None = None
        self._ticking = None

    def new_game(self) -> None:
        self.running = False
        self.generation += 1
        players = [SEAT_TYPES[s.kind](s.color, self.model, self.effort) for s in self.seats]
        for player in players:
            if isinstance(player, LLMPlayer):
                player.teams = self.teams  # read when the game starts, to find the partner
        self.game = Game(seat_in_order(self.seed, players), seed=self.seed, vps_to_win=self.vps_to_win)
        if list(self.game.state.colors) != [s.color for s in self.seats]:
            raise RuntimeError("Seat placement failed: Catanatron's seat shuffle has changed.")
        self.labels = {s.color: s.kind for s in self.seats}
        self.llm = {p.color: p for p in players if isinstance(p, LLMPlayer)}
        self.last_action, self.error = None, None
        self.view = self.game.copy()
        self.version += 1

    def team(self, color) -> list[Color]:
        """In 2 vs 2 games, the colors of `color`'s team (seats 1 and 3, or 2 and 4)."""
        colors = [s.color for s in self.seats]
        i = colors.index(color)
        return [colors[i % 2], colors[i % 2 + 2]]

    @property
    def finished(self) -> bool:
        return self.view is not None and (self.view.winning_color() is not None
                                          or self.view.state.num_turns >= self.max_turns)

    @property
    def busy(self) -> bool:
        return self._ticking is not None and self._ticking is self.game

    async def tick(self) -> bool:
        """Play one move. False if nothing was played or the game is over."""
        if self.game is None or self.finished or self.busy or self.error:
            return False
        game, generation = self.game, self.generation
        self._ticking = game
        try:
            record = await asyncio.to_thread(game.play_tick)
        except Exception as error:  # e.g. a bad API key or model name
            if generation == self.generation:
                self.error = f"{type(error).__name__}: {error}"
                self.running = False
                self.version += 1
            return False
        finally:
            if self._ticking is game:
                self._ticking = None
        if generation != self.generation:
            return False  # a new game started while this move was being decided
        self.last_action = record.action if record is not None else None
        self.view = game.copy()  # safe: the worker thread is done with the game
        self.version += 1
        return not self.finished

    async def play(self) -> None:
        generation = self.generation
        while self.running and generation == self.generation:
            if self.busy:  # a single step is still being decided
                await asyncio.sleep(0.05)
                continue
            if not await self.tick():
                break
            await asyncio.sleep(self.delay)
        if generation == self.generation:
            self.running = False
            self.version += 1

    def start(self) -> None:
        """Play moves until paused or the game ends. Call from inside a running event loop."""
        if self.running or self.finished or self.game is None or self.error:
            return
        self.running = True
        self.version += 1
        self.task = asyncio.get_running_loop().create_task(self.play())

    def pause(self) -> None:
        self.running = False
        self.version += 1

    def uses_api(self) -> bool:
        return any(s.kind in USES_API for s in self.seats)
