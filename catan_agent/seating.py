"""Where each player sits: Catanatron shuffles the seats from the game's seed, so the seating is known
in advance (PLAN.md §7). Used by the viewer's table and by the evaluation runners in eval/."""

from __future__ import annotations

import random


def seat_in_order(seed: int, seating: list) -> list:
    """The list to give Catanatron so that seating[0] sits in seat 0 (plays first), seating[1] in seat 1, ...

    Catanatron seats players with random.Random(seed).sample(players, 4) before anything else draws
    from that generator, so the shuffle is known from the seed alone. Callers check the result.
    """
    shuffle = random.Random(seed).sample(range(len(seating)), len(seating))  # seat j gets list position shuffle[j]
    order = [None] * len(seating)
    for seat, player in enumerate(seating):
        order[shuffle[seat]] = player
    return order


def seat_players(seed: int, player, opponents: list, seat: int, partner=None) -> list:
    """Seat `player` in `seat` (0 plays first), its partner if any (2 vs 2) in the opposite seat, and
    the opponents in the other seats, in order."""
    seating = [None] * (len(opponents) + 1 + (partner is not None))
    seating[seat] = player
    if partner is not None:
        seating[(seat + 2) % 4] = partner
    rest = iter(opponents)
    return seat_in_order(seed, [p if p is not None else next(rest) for p in seating])
