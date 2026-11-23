"""Each player's resource cards, as far as public events show them: what the analyze_hands tool reports.

Everything a player gains or spends is public except what a steal takes, and the steal is known to the two
players involved. So the game's action log is replayed from the start, reading only public parts: the dice,
builds (their cost), trades with the bank and between players, discards, year of plenty, monopoly, and who
stole from whom. Production comes from Catanatron's own payout rule (a resource nobody gets when the bank
can't pay everyone), run on a fresh board that holds only the public buildings, roads and robber, with the bank
tracked alongside; the bank is public, and the replay must end with the real one (tests check it).

What isn't public is never read: the development card drawn (Catanatron keeps it in the action as well as in its
result) and what a steal took when the viewer wasn't part of it. Such a steal is spread over what the victim
may have held, in proportion to their cards. Each player's hand is a set of possible hands with probabilities,
kept per player (the link between a thief's and a victim's hands is dropped, a small approximation) and
conditioned at the end on each player's card count, which is public.
"""

from __future__ import annotations

from collections import defaultdict

from catanatron.apply_action import yield_resources
from catanatron.models.board import Board
from catanatron.models.enums import RESOURCES, ActionType
from catanatron.state_functions import player_num_resource_cards

COST = {  # what each paid action takes from the hand, in RESOURCES order
    ActionType.BUILD_ROAD: (1, 1, 0, 0, 0),
    ActionType.BUILD_SETTLEMENT: (1, 1, 1, 1, 0),
    ActionType.BUILD_CITY: (0, 0, 0, 2, 3),
    ActionType.BUY_DEVELOPMENT_CARD: (0, 0, 1, 1, 1),
}
MAX_HANDS = 400  # possible hands kept per player, the likeliest first
Hands = dict  # a player's possible hands: tuple of 5 counts -> probability


def _normalized(hands: dict) -> Hands:
    total = sum(hands.values())
    kept = sorted(hands.items(), key=lambda kv: -kv[1])[:MAX_HANDS]
    total = sum(p for _, p in kept) or total
    return {h: p / total for h, p in kept}


def _shift(hands: Hands, delta) -> Hands:
    """Every possible hand plus delta (negative to spend); hands that can't pay are dropped. If none can (the
    approximation went wrong), the closest are kept, at zero where they run out."""
    out = defaultdict(float)
    for h, p in hands.items():
        new = tuple(a + d for a, d in zip(h, delta))
        if min(new) >= 0:
            out[new] += p
    if not out:
        for h, p in hands.items():
            out[tuple(max(0, a + d) for a, d in zip(h, delta))] += p
    return _normalized(out)


def _one(i: int, n: int = 1) -> tuple:
    return tuple(n if j == i else 0 for j in range(5))


class PublicReplay:
    """The game's public events, replayed for `viewer`: possible hands per player, and the bank."""

    def __init__(self, game, viewer):
        state = game.state
        self.game, self.viewer = game, viewer
        self.board = Board(catan_map=state.board.map)  # buildings, roads and robber only
        self.bank = [19] * 5
        self.hands: dict = {c: {(0, 0, 0, 0, 0): 1.0} for c in state.colors}
        self.roads = defaultdict(int)
        self.settlements_in_setup = defaultdict(int)
        self.free_roads = defaultdict(int)
        setup = True
        for record in state.action_records:
            if record.action.action_type == ActionType.ROLL:
                setup = False
            self._apply(record, setup)
        for c in state.colors:  # card counts are public: keep the hands that match
            count = player_num_resource_cards(state, c)
            matching = {h: p for h, p in self.hands[c].items() if sum(h) == count}
            if matching:
                self.hands[c] = _normalized(matching)

    def _gain(self, color, delta, from_bank: bool = True):
        self.hands[color] = _shift(self.hands[color], delta)
        if from_bank:
            self.bank = [b - d for b, d in zip(self.bank, delta)]

    def _apply(self, record, setup: bool):
        action = record.action
        t, v, color = action.action_type, action.value, action.color
        if t == ActionType.ROLL:
            number = sum(record.result)
            if number != 7:
                payout, _ = yield_resources(self.board, self.bank, number)
                for c, cards in payout.items():
                    self._gain(c, tuple(cards))
        elif t == ActionType.BUILD_SETTLEMENT:
            self.board.build_settlement(color, v, setup)
            if setup:
                self.settlements_in_setup[color] += 1
                if self.settlements_in_setup[color] == 2:  # the second settlement pays its tiles
                    gained = [0] * 5
                    for tile in self.board.map.adjacent_tiles[v]:
                        if tile.resource is not None:
                            gained[RESOURCES.index(tile.resource)] += 1
                    self._gain(color, tuple(gained))
            else:
                self._pay(color, COST[t])
        elif t == ActionType.BUILD_ROAD:
            self.board.build_road(color, v)
            self.roads[color] += 1
            if setup:
                pass
            elif self.free_roads[color] > 0:  # road building, as Catanatron ends it
                self.free_roads[color] -= 1
                if self.roads[color] >= 15 or not self.board.buildable_edges(color):
                    self.free_roads[color] = 0
            else:
                self._pay(color, COST[t])
        elif t == ActionType.BUILD_CITY:
            self.board.build_city(color, v)
            self._pay(color, COST[t])
        elif t == ActionType.BUY_DEVELOPMENT_CARD:  # the card drawn is never read: only the price is public
            self._pay(color, COST[t])
        elif t == ActionType.PLAY_ROAD_BUILDING:
            self.free_roads[color] = 2
        elif t == ActionType.END_TURN:
            self.free_roads[color] = 0
        elif t == ActionType.DISCARD_RESOURCE:
            self._pay(color, _one(RESOURCES.index(v)))
        elif t == ActionType.MARITIME_TRADE:
            give = [0] * 5
            for r in v[:4]:
                if r is not None:
                    give[RESOURCES.index(r)] += 1
            self._pay(color, tuple(give))
            self._gain(color, _one(RESOURCES.index(v[4])))
        elif t == ActionType.CONFIRM_TRADE:  # the offering player gives v[:5] and gets v[5:10] from v[10]
            other = v[10]
            self.hands[color] = _shift(self.hands[color], tuple(b - a for a, b in zip(v[:5], v[5:10])))
            self.hands[other] = _shift(self.hands[other], tuple(a - b for a, b in zip(v[:5], v[5:10])))
        elif t == ActionType.PLAY_YEAR_OF_PLENTY:
            gained = [0] * 5
            for r in v:
                gained[RESOURCES.index(r)] += 1
            self._gain(color, tuple(gained))
        elif t == ActionType.PLAY_MONOPOLY:
            self._monopoly(color, RESOURCES.index(v))
        elif t == ActionType.MOVE_ROBBER:
            coordinate, victim = v[0], v[1]
            self.board.robber_coordinate = coordinate
            if victim is not None:
                if self.viewer in (color, victim) and record.result is not None:  # a steal you saw
                    stolen = _one(RESOURCES.index(record.result))
                    self.hands[victim] = _shift(self.hands[victim], tuple(-n for n in stolen))
                    self.hands[color] = _shift(self.hands[color], stolen)
                else:
                    self._unseen_steal(color, victim)

    def _pay(self, color, cost):
        self.hands[color] = _shift(self.hands[color], tuple(-n for n in cost))
        self.bank = [b + n for b, n in zip(self.bank, cost)]

    def _unseen_steal(self, thief, victim):
        """A steal the viewer didn't see: each card the victim may hold is equally likely to be the one taken."""
        left, taken = defaultdict(float), [0.0] * 5
        for h, p in self.hands[victim].items():
            n = sum(h)
            if not n:
                left[h] += p
                continue
            for i in range(5):
                if h[i]:
                    w = p * h[i] / n
                    left[tuple(a - (j == i) for j, a in enumerate(h))] += w
                    taken[i] += w
        self.hands[victim] = _normalized(left)
        total = sum(taken)
        if not total:
            return
        gained = defaultdict(float)
        for g, p in self.hands[thief].items():
            for i in range(5):
                if taken[i]:
                    gained[tuple(a + (j == i) for j, a in enumerate(g))] += p * taken[i] / total
        self.hands[thief] = _normalized(gained)

    def _monopoly(self, player, i):
        """Every other player gives `player` all their cards of resource i: how many is known only as a spread."""
        amounts = {0: 1.0}
        for c in self.hands:
            if c == player:
                continue
            spread, left = defaultdict(float), defaultdict(float)
            for h, p in self.hands[c].items():
                spread[h[i]] += p
                left[tuple(0 if j == i else a for j, a in enumerate(h))] += p
            self.hands[c] = _normalized(left)
            combined = defaultdict(float)
            for a, pa in amounts.items():
                for b, pb in spread.items():
                    combined[a + b] += pa * pb
            amounts = combined
        gained = defaultdict(float)
        for g, p in self.hands[player].items():
            for k, pk in amounts.items():
                gained[tuple(a + (k if j == i else 0) for j, a in enumerate(g))] += p * pk
        self.hands[player] = _normalized(gained)
