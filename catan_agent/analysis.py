"""The agent's analysis tools.

Each one works only from public information plus the player's own cards, and computes effects
directly. Nothing is executed on a copy of the game: a copy shares the real game's random-number
generator and holds the real deck and hands (PLAN.md §5.4). A copy of the board alone is fine: it
holds only buildings and roads, which are public, and longest road is computed on one.
"""

from __future__ import annotations

import re
from collections import Counter, deque
from itertools import combinations

from catanatron.models.decks import starting_devcard_bank
from catanatron.models.enums import CITY, DEVELOPMENT_CARDS, RESOURCES, SETTLEMENT, ActionPrompt, ActionType
from catanatron.models.player import Color
from catanatron.state_functions import (
    get_actual_victory_points,
    get_largest_army,
    get_longest_road_color,
    get_player_buildings,
    get_player_freqdeck,
    get_visible_victory_points,
    player_has_rolled,
    player_key,
    player_num_dev_cards,
    player_num_resource_cards,
)

from .actions import cards_id, normalize, parse_id
from .boardinfo import edge, node_pips, node_summary, node_tiles, pips, tile_label, tile_name

NAMES = [r.lower() for r in RESOURCES]
COSTS = {
    "road": {"wood": 1, "brick": 1},
    "settlement": {"wood": 1, "brick": 1, "sheep": 1, "wheat": 1},
    "city": {"wheat": 2, "ore": 3},
    "dev_card": {"sheep": 1, "wheat": 1, "ore": 1},
}


def close_race(game, color, margin: int = 2) -> bool:
    """Whether some player is within `margin` points of winning: the player's own points, everyone else's
    visible ones."""
    state = game.state
    return any((get_actual_victory_points(state, c) if c == color else get_visible_victory_points(state, c))
               >= game.vps_to_win - margin for c in state.colors)


def hand(game, color) -> dict[str, int]:
    return dict(zip(NAMES, get_player_freqdeck(game.state, color)))


def production(game, color) -> dict[str, float]:
    """Expected cards per roll (anyone's roll); the tile under the robber produces nothing."""
    board = game.state.board
    robber_tile = board.map.land_tiles[board.robber_coordinate].id
    out = dict.fromkeys(NAMES, 0.0)
    for building, multiplier in ((SETTLEMENT, 1), (CITY, 2)):
        for node in get_player_buildings(game.state, color, building):
            for tile in node_tiles(board.map, node):
                if tile.id != robber_tile:
                    out[tile.resource.lower()] += multiplier * pips(tile.number) / 36
    return {r: round(p, 3) for r, p in out.items()}


def trade_rates(game, color) -> dict[str, int]:
    ports = game.state.board.get_player_port_resources(color)
    rates = dict.fromkeys(NAMES, 3 if None in ports else 4)
    for resource in ports:
        if resource is not None:
            rates[resource.lower()] = 2
    return rates


def _fmt(counts: dict) -> str:
    return ", ".join(f"{n} {r}" for r, n in counts.items())


def robber_report(game, color, partner=None) -> str:
    """Where the robber is and whose production it blocks, the player's own and its partner's included."""
    board = game.state.board
    tile = board.map.land_tiles[board.robber_coordinate]
    blocked = Counter()
    if tile.resource is not None:
        for node in tile.nodes.values():
            if building := board.buildings.get(node):
                blocked[building[0]] += pips(tile.number) * (2 if building[1] == CITY else 1)
    whom = ", ".join(f"{_who(c, color, partner)} {n}/36 cards per roll"
                     for c, n in sorted(blocked.items(), key=lambda kv: (-kv[1], kv[0].value)))
    return f"on tile {tile_name(tile)} ({tile_label(tile)}): blocks " + (whom or "nobody")


def _offer_hint(h: dict, cost: dict, missing: dict, partner, partner_hand: dict | None, can_offer: bool) -> str:
    """When the partner holds what a build lacks: an offer to put before it (2 vs 2, open hands)."""
    if partner is None or partner_hand is None or not can_offer:
        return ""
    if any(partner_hand.get(r, 0) < n for r, n in missing.items()):
        return ""
    need = sum(missing.values())
    spares = [r for r in NAMES if r not in missing and h[r] - cost.get(r, 0) >= need]
    give = max(spares, key=lambda r: (r not in cost, h[r] - cost.get(r, 0)), default=None)
    get = "+".join(f"{n}{r}" for r, n in missing.items())
    offer = f"offer:{need}{give}>{get}" if give else f"offer:<give>>{get}"
    return (f" ({partner.value} holds {_fmt(missing)}: put an offer such as {offer} before this step; the steps "
            f"after an offer run once {partner.value} accepts)")


def analyze_resources(game, color, partner=None) -> dict:
    """Hand, production, what each build still needs, trade rates, discard risk, and on the player's turn after
    rolling, the lists of builds that score points this turn."""
    h, prod, rates = hand(game, color), production(game, color), trade_rates(game, color)
    builds = {}
    for name, cost in COSTS.items():
        missing = {r: n - h[r] for r, n in cost.items() if h[r] < n}
        if not missing:
            builds[name] = "affordable now"
            continue
        unproduced = [r for r in missing if not prod[r]]
        if unproduced:
            eta = f"you produce no {'/'.join(unproduced)}: trade for it"
        else:
            rounds = max(need / (4 * prod[r]) for r, need in missing.items())
            eta = f"about {rounds:.1f} rounds of rolls at your production"
        builds[name] = f"missing {_fmt(missing)}; {eta}"
    trades = {r: f"{h[r] // rates[r]} trade(s) at {rates[r]}:1" for r in NAMES if h[r] >= rates[r]}
    total, limit = sum(h.values()), game.state.discard_limit
    risk = (f"{total} cards: a 7 (1 roll in 6) would make you discard {total // 2}" if total > limit
            else f"{total} cards: safe from discarding (limit {limit})")
    return {
        "hand": h,
        "production_per_roll": prod,
        "production_per_round_of_4_rolls": {r: round(4 * p, 2) for r, p in prod.items()},
        "builds": builds,
        "trade_rates": {r: f"{n}:1" for r, n in rates.items()},
        "possible_bank_trades_now": trades or "none",
        "discard_risk": risk,
        "robber": robber_report(game, color, partner),
        "points_this_turn": (points_this_turn(game, color, partner) if _main_turn(game, color)
                             else "on your turn, after rolling"),
    }


def _network(board, color) -> set[int]:
    """Spots your roads and buildings reach, excluding opponents' buildings (roads can't pass them)."""
    return {n for component in board.find_connected_components(color) for n in component
            if not board.is_enemy_node(n, color)}


def _distances(board, color, max_roads: int):
    """Roads needed to reach each spot from color's network (0-1 BFS); opponents' roads and buildings block."""
    graph = board.buildable_subgraph
    dist = {n: 0 for n in _network(board, color)}
    via: dict[int, int] = {}
    queue = deque(dist)
    while queue:
        node = queue.popleft()
        if board.is_enemy_node(node, color):
            continue  # a road may end at an opponent's building but not pass through it
        for nxt in graph.neighbors(node):
            owner = board.get_edge_color(edge(node, nxt))
            if owner is not None and owner != color:
                continue
            d = dist[node] + (0 if owner == color else 1)
            if d <= max_roads and d < dist.get(nxt, max_roads + 1):
                dist[nxt], via[nxt] = d, node
                (queue.appendleft if owner == color else queue.append)(nxt)
    return dist, via


def _roads_to(board, via: dict, target: int) -> list[str]:
    roads, node = [], target
    while node in via:
        prev = via[node]
        a, b = edge(prev, node)
        if board.get_edge_color((a, b)) is None:
            roads.append(f"road@{a}-{b}")
        node = prev
    return roads[::-1]


def analyze_expansion(game, color, limit: int = 8, max_roads: int = 3, partner=None) -> dict:
    """Open settlement spots you can reach, with the roads to build and who else is close."""
    state, board = game.state, game.state.board
    catan_map = board.map
    owned = get_player_buildings(state, color, SETTLEMENT) + get_player_buildings(state, color, CITY)
    have = {t.resource.lower() for n in owned for t in node_tiles(catan_map, n)}

    def spot_info(n):
        new = sorted({t.resource.lower() for t in node_tiles(catan_map, n)} - have)
        return {"spot": n, "pips": node_pips(catan_map, n), "tiles": node_summary(catan_map, n),
                "new_resources_for_you": new}

    if state.is_initial_build_phase:
        best = sorted(board.board_buildable_ids, key=lambda n: (-node_pips(catan_map, n), n))[:limit]
        return {"phase": "setup: any open spot is legal, no road needed",
                "your_resources_so_far": sorted(have),
                "best_open_spots": [spot_info(n) | {"action": f"settlement@{n}"} for n in best]}

    if state.player_state[f"{player_key(state, color)}_SETTLEMENTS_AVAILABLE"] == 0:
        return {"note": "You have no settlements left to place; only cities can add production."}
    dist, via = _distances(board, color, max_roads)
    rivals = {c: _distances(board, c, max_roads)[0] for c in state.colors if c != color}
    spots = []
    for n in board.board_buildable_ids:
        if n not in dist:
            continue
        spot = spot_info(n) | {"roads_needed": dist[n], "build": _roads_to(board, via, n) + [f"settlement@{n}"]}
        closer = sorted((d[n], c.value) for c, d in rivals.items() if n in d and d[n] <= dist[n])
        if closer:
            mine = partner is not None and closer[0][1] == partner.value
            spot["contested"] = f"{closer[0][1]}{' (your partner)' if mine else ''} is {closer[0][0]} road(s) away"
        spots.append(spot)
    spots.sort(key=lambda s: (-(s["pips"] - 2 * s["roads_needed"]), s["roads_needed"], s["spot"]))
    return {"ranking": "pips minus 2 per road needed",
            "open_spots_within_3_roads": spots[:limit] or "none: extend roads toward open areas, or build cities"}



def _main_turn(game, color) -> bool:
    """color's own turn after the roll, free to build (not moving the robber or placing free roads)."""
    state = game.state
    return (state.current_color() == color and state.current_prompt == ActionPrompt.PLAY_TURN
            and not state.is_initial_build_phase and not state.is_road_building and player_has_rolled(state, color))


def _bank_trades(h: dict, need: Counter, rates: dict) -> list[str] | None:
    """Bank trades that turn spare cards into what `need` lacks, best rate first, as action ids; None if the
    spare cards can't cover it."""
    left = Counter(h)
    left.subtract(need)
    trades = []
    for get in NAMES:
        while left[get] < 0:
            spare = [r for r in NAMES if left[r] >= rates[r]]
            if not spare:
                return None
            give = min(spare, key=lambda r: (rates[r], -left[r], r))
            left[give] -= rates[give]
            left[get] += 1
            trades.append(f"trade:{rates[give]}{give}>{get}")
    return trades


def _roads_to_longest(board, color, max_roads: int) -> list[str] | None:
    """The fewest new roads, up to max_roads, after which color holds longest road; None if none do.
    Each try is a copy of the board (buildings and roads only)."""
    needed = max(5, board.road_length + 1 if board.road_color not in (None, color) else 5)
    owned = len({edge(*e) for e, c in board.roads.items() if c == color})
    if owned + max_roads < needed:  # a road can join two stretches, but never make it longer than all of them
        return None
    frontier = [(board, [])]
    for count in range(1, max_roads + 1):
        nxt = []
        for b, roads in frontier:
            for a, z in sorted(b.buildable_edges(color)):
                copy = b.copy()
                copy.build_road(color, (a, z))
                ids = roads + [f"road@{a}-{z}"]
                if copy.road_color == color:
                    return ids
                if count < max_roads:
                    nxt.append((copy, ids))
        frontier = nxt
    return None


def points_this_turn(game, color, partner=None, best: int = 3) -> list[dict] | str:
    """The lists of builds this turn that score the most victory points, from the hand plus bank trades at the
    player's rates: cities, settlements on spots buildable now or one road away, the fewest roads (up to 2) that
    take longest road, and a knight that takes largest army. One list per number of points, most first, each with
    the trades it needs (they come first) and whether it wins. Settlements and cities spend the player's pieces;
    the cheapest list, then the most production, wins a tie."""
    state, board = game.state, game.state.board
    catan_map, graph = board.map, board.buildable_subgraph
    h, rates, left = hand(game, color), trade_rates(game, color), pieces_left(state, color)
    road = Counter(COSTS["road"])
    items = []  # (order, actions, points, cost, spots, pieces used, pips gained, note)
    for n in get_player_buildings(state, color, SETTLEMENT):
        items.append((1, [f"city@{n}"], 1, Counter(COSTS["city"]), (), {"city": 1}, node_pips(catan_map, n), ""))
    buildable = set(board.buildable_node_ids(color))
    for n in buildable:
        items.append((4, [f"settlement@{n}"], 1, Counter(COSTS["settlement"]), (n,), {"settlement": 1},
                      node_pips(catan_map, n), ""))
    dist, via = _distances(board, color, 1)
    for n in sorted(board.board_buildable_ids):
        if dist.get(n) == 1 and n not in buildable:
            roads = _roads_to(board, via, n)
            cost = Counter(COSTS["settlement"]) + Counter({r: k * len(roads) for r, k in road.items()})
            items.append((3, roads + [f"settlement@{n}"], 1, cost, (n,), {"settlement": 1, "road": len(roads)},
                          node_pips(catan_map, n), ""))
    if board.road_color != color and left["road"]:
        roads = _roads_to_longest(board, color, min(2, left["road"]))
        if roads:
            source = f" from {_who(board.road_color, color, partner)}" if board.road_color is not None else ""
            items.append((2, roads, 2, Counter({r: k * len(roads) for r, k in road.items()}), (),
                          {"road": len(roads)}, 0, f"takes longest road{source}"))
    holder, size = get_largest_army(state)
    knights = state.player_state[f"{player_key(state, color)}_PLAYED_KNIGHT"] + 1
    if (holder != color and knights >= 3 and knights > (size or 0)
            and any(a.action_type == ActionType.PLAY_KNIGHT_CARD for a in game.playable_actions)):
        items.append((5, ["play_knight"], 2, Counter(), (), {}, 0, "takes largest army (then move the robber)"))

    vp_now = get_actual_victory_points(state, color)
    by_points: dict[int, tuple] = {}
    for size_ in range(1, 5):
        for combo in combinations(items, size_):
            spots = [s for item in combo for s in item[4]]
            if len(spots) != len(set(spots)) or any(graph.has_edge(a, b) for a, b in combinations(spots, 2)):
                continue  # two settlements on one spot, or next to each other
            used = Counter()
            for item in combo:
                used.update(item[5])
            if (used["city"] > left["city"] or used["road"] > left["road"]
                    or used["settlement"] > left["settlement"] + used["city"]):  # a city returns a settlement
                continue
            cost = Counter()
            for item in combo:
                cost.update(item[3])
            trades = _bank_trades(h, cost, rates)
            if trades is None:
                continue
            points = sum(item[2] for item in combo)
            rank = (len(trades), sum(cost.values()), -sum(item[6] for item in combo))
            if points not in by_points or rank < by_points[points][0]:
                by_points[points] = (rank, trades, sorted(combo, key=lambda item: item[0]))
    lists = []
    for points in sorted(by_points, reverse=True)[:best]:
        _, trades, combo = by_points[points]
        entry = {"actions": trades + [a for item in combo for a in item[1]], "points": points,
                 "victory_points": f"{vp_now} -> {vp_now + points}", "bank_trades": len(trades),
                 "wins": vp_now + points >= game.vps_to_win}
        notes = [item[7] for item in combo if item[7]]
        if notes:
            entry["note"] = "; ".join(notes)
        lists.append(entry)
    return lists or "nothing: no settlement, city, longest road or largest army is within reach of your cards"

PIECE_STATS = {"settlement": "SETTLEMENTS_AVAILABLE", "city": "CITIES_AVAILABLE", "road": "ROADS_AVAILABLE"}
NO_PIECES = {
    "settlement": "no settlements left: all 5 are on the board (upgrading one to a city returns it to you)",
    "city": "no cities left: all 4 are on the board",
    "road": "no roads left: all 15 are on the board",
}


def pieces_left(state, color) -> dict[str, int]:
    """Settlements, cities and roads still in the player's supply (public: anyone can count the board)."""
    key = player_key(state, color)
    return {kind: state.player_state[f"{key}_{stat}"] for kind, stat in PIECE_STATS.items()}


def _who(c, color, partner) -> str:
    return "you" if c == color else f"{c.value} (your partner)" if c == partner else c.value


def _longest_road_change(holder_before, road_board, color, partner) -> tuple[str, int]:
    """What a step did to longest road, from a board copy that has the step: a note, and the player's VP change."""
    holder, length = road_board.road_color, road_board.road_lengths[color]
    if holder == color and holder_before != color:
        source = f" from {_who(holder_before, color, partner)}" if holder_before is not None else ""
        return f"+2 VP: you take longest road{source} ({length} roads)", 2
    if holder != holder_before:
        taker = f"; {_who(holder, color, partner)} takes it" if holder is not None else ""
        return f"{_who(holder_before, color, partner)} loses longest road{taker}", 0
    if holder == color:
        return f"you keep longest road ({length} roads)", 0
    if holder is None:
        return f"your longest road: {length} (it takes 5 to claim longest road)", 0
    return (f"your longest road: {length} ({_who(holder, color, partner)} holds longest road with "
            f"{road_board.road_length})"), 0


VARIETY_PIPS = 4  # Catanatron's value function counts each newly produced resource like 4 pips of production


def board_supply(catan_map) -> dict[str, int]:
    """Pips of each resource on the whole board: a low total means a scarce resource."""
    supply = dict.fromkeys(NAMES, 0)
    for tile in catan_map.land_tiles.values():
        if tile.resource is not None:
            supply[tile.resource.lower()] += pips(tile.number)
    return supply


def _spot_value(catan_map, n: int, have: set[str]) -> tuple[int, list[str]]:
    new = sorted({t.resource.lower() for t in node_tiles(catan_map, n)} - have)
    return node_pips(catan_map, n) + VARIETY_PIPS * len(new), new


def _beyond(board, near: int, far: int, have: set[str]) -> list[dict]:
    """Open spots one road past `far`, for a road from `near` to `far` (far itself is next to near)."""
    found = []
    for x in board.buildable_subgraph.neighbors(far):
        if x != near and x in board.board_buildable_ids:
            value, new = _spot_value(board.map, x, have)
            found.append({"spot": x, "value": value,
                          "text": f"spot {x}: {node_summary(board.map, x)}" + (f"; new for you: {'/'.join(new)}" if new else "")})
    return sorted(found, key=lambda s: (-s["value"], s["spot"]))


def analyze_setup(game, color, limit: int = 8) -> dict:
    """Setup placements. On a settlement step: the best open spots, scored as pips plus 4 per resource you
    don't produce yet, each with where its roads lead. On the road step: where each legal road leads."""
    state, board = game.state, game.state.board
    catan_map = board.map
    owned = get_player_buildings(state, color, SETTLEMENT) + get_player_buildings(state, color, CITY)
    have = {t.resource.lower() for n in owned for t in node_tiles(catan_map, n)}
    numbers = {t.number for n in owned for t in node_tiles(catan_map, n)}
    facts = {"your_resources_so_far": sorted(have) or "none", "your_numbers": sorted(numbers) or "none",
             "board_supply_in_pips": board_supply(catan_map) | {"note": "lower = scarcer"}}

    actions = game.playable_actions
    road_step = (state.is_initial_build_phase and state.current_color() == color and actions
                 and all(a.action_type == ActionType.BUILD_ROAD for a in actions))
    if road_step:
        roads = []
        for a in actions:
            near, far = a.value if a.value[0] in owned else a.value[::-1]
            beyond = _beyond(board, near, far, have)
            roads.append((sum(s["value"] for s in beyond), {
                "action": f"road@{edge(near, far)[0]}-{edge(near, far)[1]}",
                "ends_at": f"spot {far}, which can never be settled (next to your settlement at spot {near})",
                "best_target": beyond[0]["spot"] if beyond else None,
                "leads_toward": [s["text"] for s in beyond] or "no open spot beyond",
            }))
        roads.sort(key=lambda r: -r[0])
        return {"phase": f"setup: the road from your new settlement at spot {near}",
                "how_to_read": "A road's value is the open spots one step past its end (ranked by their combined "
                               "score); the end spot itself is blocked by your settlement. Best first.",
                **facts, "roads_best_first": [r for _, r in roads]}

    spots = []
    for n in board.board_buildable_ids:
        value, new = _spot_value(catan_map, n, have)
        have_after = have | {t.resource.lower() for t in node_tiles(catan_map, n)}
        roads = []
        for far in sorted(board.buildable_subgraph.neighbors(n)):
            beyond = _beyond(board, n, far, have_after)
            text = ("toward " + "; ".join(s["text"] for s in beyond[:2])) if beyond else "no open spot beyond"
            roads.append((sum(s["value"] for s in beyond), f"road@{edge(n, far)[0]}-{edge(n, far)[1]}", text))
        roads.sort(key=lambda r: -r[0])
        spot = {"spot": n, "action": f"settlement@{n}", "score": value, "tiles": node_summary(catan_map, n),
                "new_resources_for_you": new}
        repeats = sorted({t.number for t in node_tiles(catan_map, n)} & numbers)
        if repeats:
            spot["repeats_your_numbers"] = repeats
        spot["blocks_spots"] = sorted(board.buildable_subgraph.neighbors(n))
        spot["roads_best_first"] = {road: text for _, road, text in roads}
        spots.append((value, roads[0][0] if roads else -1, n, spot))
    spots.sort(key=lambda s: (-s[0], -s[1], s[2]))
    phase = ("setup: your first settlement" if not owned else
             "setup: your second settlement (it also pays one card per tile around it right away)")
    return {"phase": phase,
            "ranking": f"score = pips + {VARIETY_PIPS} per resource you don't produce yet (Catanatron's value-function "
                       "weighting); ties go to the better road. Settling a spot blocks its neighbours (blocks_spots) "
                       "for everyone; each road is judged by the open spots one step past its end (their combined score).",
            **facts, "best_open_spots": [s for *_, s in spots[:limit]]}


def dev_card_odds(game, color) -> dict[str, float]:
    """Chance of each card on the next draw, from the 25-card deck minus every card played so far
    (public) and the cards in your own hand. Opponents' unplayed cards stay unknown."""
    state = game.state
    unseen = Counter(starting_devcard_bank())
    for c in state.colors:
        for card in DEVELOPMENT_CARDS:
            unseen[card] -= state.player_state[f"{player_key(state, c)}_PLAYED_{card}"]
    for card in DEVELOPMENT_CARDS:
        unseen[card] -= state.player_state[f"{player_key(state, color)}_{card}_IN_HAND"]
    total = sum(max(n, 0) for n in unseen.values())
    return {card.lower(): round(max(n, 0) / total, 2) for card, n in unseen.items()} if total else {}


def _owned(building, color, partner) -> str:
    """A building as the player reads it: \"your settlement\", \"WHITE's city (your partner)\"."""
    owner, kind = building
    piece = "city" if kind == CITY else "settlement"
    if owner == color:
        return f"your {piece}"
    return f"{owner.value}'s {piece}" + (" (your partner)" if owner == partner else "")


def _spot_problem(board, graph, n, placed: set, color, partner) -> str:
    """Why spot n can't take a settlement: a building on it, or one next to it (the distance rule)."""
    def at(node):
        if node in board.buildings:
            return _owned(board.buildings[node], color, partner)
        return "your settlement from earlier in this list" if node in placed else None
    if n not in graph:
        return f"there is no spot {n} to build on"
    if building := at(n):
        return f"spot {n} is taken: {building}"
    for m in sorted(graph.neighbors(n)):
        if building := at(m):
            return (f"spot {n} is next to {building} on spot {m}: by the distance rule no one can ever settle "
                    f"there")
    return "spot is taken or too close to a building"


def analyze_actions(game, color, ids, legal_ids, partner=None, offers_left: int = 0,
                    partner_hand: dict | None = None) -> dict:
    """Walk a candidate list of action ids in order: cost, problems, and effects of each step (_walk_list)."""
    return _walk_list(game, color, ids, legal_ids, partner, offers_left, partner_hand)[0]


def _walk_list(game, color, ids, legal_ids, partner=None, offers_left: int = 0,
               partner_hand: dict | None = None) -> tuple[dict, dict]:
    """Walk a candidate list of action ids in order: cost, problems, and effects of each step. Returns the
    report, and the position the list leaves (for compare_lists): a copy of the board with its placeable
    buildings and roads and its robber move, and the hand, points, pieces and knights after it.
    In 2 vs 2 games, `partner` is the partner's color and `offers_left` the trade offers left this turn;
    an offer's effect assumes the partner accepts. With open hands, `partner_hand` is the partner's hand,
    and an offer that asks for cards the partner doesn't hold is flagged."""
    state, board = game.state, game.state.board
    catan_map = board.map
    graph = board.buildable_subgraph
    h, prod, rates = hand(game, color), production(game, color), trade_rates(game, color)
    prod_before = dict(prod)
    vp = vp_before = get_actual_victory_points(state, color)
    settlements = set(get_player_buildings(state, color, SETTLEMENT))
    network, open_spots = _network(board, color), set(board.board_buildable_ids)
    setup = state.is_initial_build_phase
    free_roads = state.free_roads_available if state.is_road_building else 0
    new_roads: set[tuple[int, int]] = set()
    knights = state.player_state[f"{player_key(state, color)}_PLAYED_KNIGHT"]
    pieces = pieces_left(state, color)
    reach = None  # roads to spots within 3 roads, for a settlement that isn't connected yet
    road_board = None if setup else board.copy()  # buildings and roads only: for longest road
    offers = 0
    mate = dict(partner_hand) if partner_hand is not None else None
    steps = []
    for i, raw in enumerate(list(ids)[:15]):
        aid = normalize(raw)
        kind, arg = parse_id(aid)
        if kind is None:
            steps.append({"action": aid, "issues": ["not a valid action id"]})
            continue
        step, issues = {"action": aid}, []
        if i == 0 and aid not in legal_ids:
            issues.append("not legal right now")
        if kind in ("settlement", "city") and arg not in graph:  # nothing to pay for, place or count
            steps.append(step | {"issues": issues + [f"there is no spot {arg} to build on"]})
            continue
        cost = COSTS.get(kind)
        if kind == "road" and (setup or free_roads):
            cost, free_roads = None, max(0, free_roads - 1)
        if kind == "settlement" and setup:
            cost = None
        if cost:
            missing = {r: n - h[r] for r, n in cost.items() if h[r] < n}
            if missing:
                issues.append(f"can't afford: missing {_fmt(missing)}"
                              + _offer_hint(h, cost, missing, partner, mate, offers < offers_left))
            else:
                for r, n in cost.items():
                    h[r] -= n
        if kind in pieces:
            if pieces[kind] < 1:
                issues.append(NO_PIECES[kind])
            else:
                pieces[kind] -= 1
                if kind == "city":
                    pieces["settlement"] += 1  # the upgraded settlement goes back to the supply

        if kind in ("settlement", "city"):
            n = arg
            if kind == "settlement" and n not in open_spots:
                issues.append(_spot_problem(board, graph, n, settlements, color, partner))
            elif kind == "settlement" and not setup and n not in network:
                reach = reach or _distances(board, color, 3)
                roads = [r for r in _roads_to(board, reach[1], n) if n in reach[0]
                         and parse_id(r)[1] not in new_roads]
                issues.append(f"not connected to your roads: build {', '.join(roads)} first" if roads
                              else "not connected to your roads, and more than 3 roads away")
            elif kind == "city" and n not in settlements:
                building = board.buildings.get(n)
                if building is None:
                    issues.append(f"no settlement on spot {n}: a city upgrades one of your settlements")
                elif building[1] == CITY:
                    issues.append(f"spot {n} is already a city: {_owned(building, color, partner)}")
                else:
                    issues.append(f"spot {n} has {_owned(building, color, partner)}: only its owner can "
                                  "upgrade it to a city")
            if kind == "city" and n in settlements and road_board is not None:
                try:
                    road_board.build_city(color, n)
                except ValueError:
                    pass  # a settlement this list couldn't place
            for tile in node_tiles(catan_map, n):
                prod[tile.resource.lower()] += pips(tile.number) / 36
            vp += 1
            step["effect"] = f"+1 VP; +{node_pips(catan_map, n)} pips: {node_summary(catan_map, n)}"
            if kind == "settlement":
                placeable = n in open_spots and (setup or n in network)
                settlements.add(n)
                network.add(n)
                open_spots -= {n, *graph.neighbors(n)}
                if placeable and road_board is not None:
                    holder = road_board.road_color
                    try:
                        road_board.build_settlement(color, n)
                    except ValueError:
                        pass
                    else:
                        if road_board.road_color != holder:  # it cut an opponent's road
                            note, gained = _longest_road_change(holder, road_board, color, partner)
                            step["effect"] += "; " + note
                            vp += gained
        elif kind == "road":
            a, b = arg
            placeable = False
            if not graph.has_edge(a, b):
                issues.append("no road segment between those spots")
            elif board.get_edge_color((a, b)) is not None or (a, b) in new_roads:
                issues.append("there is already a road there")
            elif a not in network and b not in network:
                issues.append("not connected to your roads")
            else:
                placeable = True
            new_roads.add((a, b))
            network |= {x for x in (a, b) if not board.is_enemy_node(x, color)}
            reached = [x for x in (a, b) if x in open_spots]
            step["effect"] = ("reaches open spot " + ", ".join(f"{x} ({node_summary(catan_map, x)})" for x in reached)
                              if reached else "extends your roads")
            if placeable and road_board is not None:
                holder = road_board.road_color
                try:
                    road_board.build_road(color, (a, b))
                except ValueError:
                    pass
                else:
                    note, gained = _longest_road_change(holder, road_board, color, partner)
                    step["effect"] += "; " + note
                    vp += gained
        elif kind == "trade":
            count, give, get = arg[0], arg[1].lower(), arg[2].lower()
            if count != rates[give]:
                issues.append(f"your rate for {give} is {rates[give]}:1")
            elif h[give] < count:
                issues.append(f"you don't have {count} {give}")
            else:
                h[give] -= count
                h[get] += 1
            step["effect"] = f"-{count} {give}, +1 {get}"
        elif kind == "dev_card":
            step["effect"] = f"random card; odds from public information: {dev_card_odds(game, color)}"
        elif kind == "knight":
            knights += 1
            holder, size = get_largest_army(state)
            if holder == color:
                army = "you keep largest army"
            elif knights >= 3 and knights > (size or 0):
                army = "+2 VP: you take largest army"
                vp += 2
            else:
                army = f"largest army needs at least 3 knights and more than {size or 2}"
            step["effect"] = f"move the robber next; {knights} knights played ({army})"
        elif kind == "monopoly":
            others = sum(player_num_resource_cards(state, c) for c in state.colors if c != color)
            mine = f", {partner.value} (your partner) included" if partner is not None else ""
            step["effect"] = (f"take every {arg.lower()} the other players hold{mine}; they hold {others} cards in "
                              "total, how many of them are this resource is hidden")
        elif kind == "year_of_plenty":
            for r in arg:
                h[r.lower()] += 1
            step["effect"] = "+" + ", +".join(f"1 {r.lower()}" for r in arg)
        elif kind == "road_building":
            free_roads += 2
            step["effect"] = "your next 2 roads are free"
        elif kind == "robber":
            tile_id, victim = arg
            tile = catan_map.tiles_by_id.get(tile_id)
            if tile is None:
                issues.append("no such tile")
            else:
                if road_board is not None:
                    road_board.robber_coordinate = next(c for c, t in catan_map.land_tiles.items() if t is tile)
                blocked = Counter()
                for n in tile.nodes.values():
                    if (b := board.buildings.get(n)) and tile.resource is not None:
                        blocked[b[0].value] += pips(tile.number) * (2 if b[1] == CITY else 1)
                text = f"blocks tile {tile_name(tile)} ({tile_label(tile)}): " + (
                    ", ".join(f"{who} loses {p}/36 cards per roll" for who, p in blocked.items()) or "nobody")
                if color.value in blocked:
                    issues.append("this blocks your own production")
                if partner is not None and partner.value in blocked:
                    issues.append("this blocks your partner's production")
                if partner is not None and victim == partner.value:
                    issues.append("this steals from your partner")
                if victim:
                    text += f"; steal 1 random card from {victim} ({player_num_resource_cards(state, Color(victim))} cards)"
                step["effect"] = text
        elif kind == "discard":
            r = arg.lower()
            if h[r] < 1:
                issues.append(f"you have no {r}")
            else:
                h[r] -= 1
        elif kind == "roll":
            step["effect"] = "random; a 7 (1 in 6) triggers the robber"
        elif kind == "offer":
            offers += 1
            give = {r: n for r, n in zip(NAMES, arg[0]) if n}
            get = {r: n for r, n in zip(NAMES, arg[1]) if n}
            if partner is None:
                issues.append("offers are only allowed to your partner, in 2 vs 2 games")
            elif offers > offers_left:
                issues.append("no offers left this turn")
            if set(give) & set(get):
                issues.append("can't offer and ask for the same resource")
            missing = {r: n - h[r] for r, n in give.items() if h[r] < n}
            if missing:
                issues.append(f"you don't have {_fmt(missing)}")
            if mate is not None:
                lacking = {r: n - mate.get(r, 0) for r, n in get.items() if mate.get(r, 0) < n}
                if lacking:
                    issues.append(f"{partner.value if partner else 'your partner'} doesn't hold {_fmt(lacking)}")
            if not issues:
                for r, n in give.items():
                    h[r] -= n
                for r, n in get.items():
                    h[r] += n
                if mate is not None:
                    for r, n in give.items():
                        mate[r] = mate.get(r, 0) + n
                    for r, n in get.items():
                        mate[r] -= n
            whom = partner.value if partner is not None else "your partner"
            step["effect"] = (f"if {whom} accepts: -{_fmt(give)}, +{_fmt(get)} (later steps assume they do); "
                              "if not, you are asked again")
        if issues:
            step["issues"] = issues
        steps.append(step)
    change = {r: round(prod[r] - prod_before[r], 3) for r in prod if abs(prod[r] - prod_before[r]) > 1e-9}
    out = {"steps": steps, "all_steps_ok": all("issues" not in s for s in steps), "hand_after": h,
           "victory_points": f"{vp_before} -> {vp}", "production_per_roll_change": change or "none"}
    total = sum(h.values())
    if total > state.discard_limit:
        out["discard_risk_after"] = (f"{total} cards after this list: a 7 before your next turn would make you "
                                     f"discard {total // 2}")
    return out, {"board": road_board, "hand": dict(h), "vp": vp, "pieces": pieces, "knights": knights}


def analyze_threats(game, color, partner=None) -> dict:
    """Who is closest to winning and how to slow them, from public information only: every player's
    visible victory points, the longest-road and largest-army races, the robber moves that hurt the
    leading opponent most without blocking your team, and the open spots that opponent can reach soonest."""
    state, board = game.state, game.state.board
    catan_map, player_state = board.map, state.player_state
    team = {color} | ({partner} if partner is not None else set())
    opponents = [c for c in state.colors if c not in team]

    def who(c) -> str:
        return "you" if c == color else f"{c.value} (your partner)" if c == partner else c.value

    def stat(c, name) -> int:
        return player_state[f"{player_key(state, c)}_{name}"]

    vp = {c: get_visible_victory_points(state, c) for c in state.colors}
    cards = {c: player_num_resource_cards(state, c) for c in state.colors}
    def count(n, word) -> str:
        return f"{n} {word}" + ("s" if n != 1 else "")

    standings = [f"{who(c)}: {vp[c]} visible VP, {game.vps_to_win - vp[c]} from winning; {count(cards[c], 'card')}, "
                 f"{player_num_dev_cards(state, c)} development cards; {stat(c, 'PLAYED_KNIGHT')} knights played; "
                 f"longest road {stat(c, 'LONGEST_ROAD_LENGTH')}"
                 for c in sorted(state.colors, key=lambda c: -vp[c])]
    leader = max(opponents, key=lambda c: (vp[c], cards[c] + player_num_dev_cards(state, c)))

    def race(holder, counts: dict, needed: int) -> str:
        ranked = sorted(state.colors, key=lambda c: -counts[c])
        if holder is not None:
            return f"{who(holder)} holds it with {counts[holder]}; next: " + ", ".join(
                f"{who(c)} {counts[c]}" for c in ranked if c != holder)
        return f"nobody holds it (it takes {needed}); " + ", ".join(f"{who(c)} {counts[c]}" for c in ranked)

    longest_road = race(get_longest_road_color(state), {c: stat(c, "LONGEST_ROAD_LENGTH") for c in state.colors}, 5)
    largest_army = race(get_largest_army(state)[0], {c: stat(c, "PLAYED_KNIGHT") for c in state.colors}, 3)

    targets = []
    for coordinate, tile in catan_map.land_tiles.items():
        if coordinate == board.robber_coordinate or tile.resource is None:
            continue
        blocked = Counter()
        for node in tile.nodes.values():
            if building := board.buildings.get(node):
                blocked[building[0]] += pips(tile.number) * (2 if building[1] == CITY else 1)
        if not blocked or team & set(blocked):
            continue  # it blocks nobody, or it blocks your own team
        victims = [c for c in blocked if cards[c]]
        victim = leader if leader in victims else max(victims, key=lambda c: vp[c], default=None)
        effect = (f"blocks tile {tile_name(tile)} ({tile_label(tile)}): "
                  + ", ".join(f"{who(c)} loses {n}/36 cards per roll" for c, n in blocked.most_common()))
        if victim is not None:
            effect += f"; steal from {who(victim)} ({count(cards[victim], 'card')})"
        action = f"robber@{tile_name(tile)}" + (f":steal_{victim.value.lower()}" if victim is not None else "")
        targets.append(((-blocked[leader], -sum(blocked.values()), tile.id), {"action": action, "effect": effect}))
    targets.sort(key=lambda t: t[0])  # ties broken by tile id, so the order never depends on how sets iterate

    out = {"standings": standings,
           "leading_opponent": f"{who(leader)}: {vp[leader]} visible VP, {game.vps_to_win - vp[leader]} from winning",
           "longest_road": longest_road, "largest_army": largest_army,
           "robber_now": robber_report(game, color, partner),
           "robber_targets": [t for _, t in targets[:3]] or "no tile blocks an opponent without blocking your team"}
    if state.is_initial_build_phase:
        out["leader_can_reach"] = "setup: any open spot is legal"
    else:
        dist, _ = _distances(board, leader, 2)
        mine, _ = _distances(board, color, 2)
        spots = sorted((n for n in board.board_buildable_ids if n in dist),
                       key=lambda n: (-node_pips(catan_map, n), dist[n], n))
        out["leader_can_reach"] = [f"spot {n} ({node_pips(catan_map, n)} pips): {dist[n]} road(s) for {who(leader)}"
                                   + (f", {mine[n]} for you" if n in mine else "") for n in spots[:3]] or \
            f"no open spot within 2 roads of {who(leader)}"
    return out


def rounds_to_afford(h: dict, cost: dict, per_round: dict, rates: dict, max_rounds: float = 20) -> float | None:
    """Rounds of rolls (each player rolls once) until hand `h` pays for `cost`, at the expected production per
    round, counting bank trades from the cards left over: 0 if it pays now, None if not within max_rounds."""
    t = 0.0
    while t <= max_rounds:
        have = {r: h.get(r, 0) + t * per_round.get(r, 0) for r in NAMES}
        short = sum(max(0.0, cost.get(r, 0) - have[r]) for r in NAMES)
        spare = sum(int(max(0.0, have[r] - cost.get(r, 0)) // rates[r]) for r in NAMES)
        if short <= spare + 1e-9:
            return t
        t += 0.5
    return None


def _eta(rounds: float | None) -> str:
    if rounds is None:
        return "more than 20 rounds"
    return "now" if rounds == 0 else f"about {rounds:g} round{'s' if rounds != 1 else ''}"


def _next_builds(game, color) -> dict[str, dict]:
    """The builds open to the player on its coming turns, with their cost: a city (a settlement to upgrade and
    a city piece), a settlement (a piece and an open spot within 2 roads, the roads included in the cost), a
    development card (cards left in the deck) and a road (a piece)."""
    state, board = game.state, game.state.board
    left = pieces_left(state, color)
    builds = {}
    if left["city"] and get_player_buildings(state, color, SETTLEMENT):
        builds["city"] = {"cost": COSTS["city"]}
    if left["settlement"]:
        if board.buildable_node_ids(color):
            builds["settlement"] = {"cost": COSTS["settlement"]}
        else:
            dist, _ = _distances(board, color, 2)
            reach = [dist[n] for n in board.board_buildable_ids if n in dist]
            if reach:
                roads = min(reach)
                cost = Counter(COSTS["settlement"]) + Counter({r: roads for r in COSTS["road"]})
                builds["settlement"] = {"cost": dict(cost), "roads": roads}
    if state.development_listdeck:
        builds["dev_card"] = {"cost": COSTS["dev_card"]}
    if left["road"]:
        builds["road"] = {"cost": COSTS["road"]}
    return builds


def _discard_lists(h: dict, n: int):
    """Every way to discard n cards from hand h, as resource counts."""
    def go(i, left):
        if i == len(NAMES):
            if left == 0:
                yield {}
            return
        r = NAMES[i]
        for k in range(min(h[r], left) + 1):
            for rest in go(i + 1, left - k):
                yield {r: k, **rest} if k else rest
    yield from go(0, n)


def analyze_discards(game, color, partner=None, best: int = 3) -> dict:
    """At a discard after a 7: every way to discard the cards asked, ranked by how soon the hand left pays for
    the next settlement or city, then the other one, then a development card, then a road (rounds of rolls at the
    player's production, bank trades at its rates). At any other time, what a 7 would cost."""
    state = game.state
    h = hand(game, color)
    total = sum(h.values())
    count = state.discard_counts[state.color_to_index[color]] if state.is_discarding else 0
    if not count:
        limit = state.discard_limit
        risk = (f"a 7 would make you discard {total // 2} of your {total} cards" if total > limit
                else f"{total} cards: safe from discarding (limit {limit})")
        return {"discarding_now": False, "note": f"No discard now; {risk}."}
    per_round = {r: 4 * p for r, p in production(game, color).items()}
    rates, builds = trade_rates(game, color), _next_builds(game, color)
    order = ("city", "settlement", "dev_card", "road")
    ranked = []
    for discard in _discard_lists(h, count):
        after = {r: h[r] - discard.get(r, 0) for r in NAMES}
        rounds = {name: rounds_to_afford(after, builds[name]["cost"], per_round, rates)
                  for name in order if name in builds}
        late = 99.0
        vp = sorted(late if rounds.get(name) is None else rounds[name] for name in ("city", "settlement")
                    if name in builds) + [late, late]
        key = (vp[0], vp[1], *(late if rounds.get(name) is None else rounds[name]
                               for name in ("dev_card", "road") if name in builds))
        ids = [f"discard:{r}" for r in NAMES for _ in range(discard.get(r, 0))]
        ranked.append((key, ids, after, rounds))
    ranked.sort(key=lambda item: (item[0], item[1]))
    options = []
    for key, ids, after, rounds in ranked[:best]:
        parts = []
        for name, eta in rounds.items():
            roads = builds[name].get("roads")
            label = {"dev_card": "development card"}.get(name, name) + (
                f" (with {roads} road{'s' if roads != 1 else ''})" if roads else "")
            parts.append(f"{label}: {_eta(eta)}")
        options.append({"actions": ids, "hand_after": after, "builds_after": "; ".join(parts)})
    return {"discard": count, "hand": h, "best": options,
            "ranking": "rounds of rolls (4 rolls each, at your production) until the hand left pays for your next "
                       "settlement or city, then the other, then a development card, then a road, with bank trades "
                       "at your rates"}


def _plan_cards(text: str) -> dict[str, int]:
    """The cards a team-plan field names, e.g. "1 ore, 2 wheat", or "wheat" for one; "none" names none."""
    found = Counter()
    for count, name in re.findall(r"(?:\b(\d+)\s*)?\b(wood|brick|sheep|wheat|ore)\b", (text or "").lower()):
        found[name] += int(count) if count else 1
    return dict(found)


def _builds_this_turn(game, color) -> list[tuple[str, str, dict, list[str]]]:
    """The builds the player has pieces and a place for this turn, points first: (kind, what, cost, the ids that
    build it). A city on its best settlement, a settlement on its best spot buildable now or one road away (the
    road in the cost), and a development card."""
    state, board = game.state, game.state.board
    catan_map, left = board.map, pieces_left(state, color)
    out = []
    mine = get_player_buildings(state, color, SETTLEMENT)
    if left["city"] and mine:
        spot = max(mine, key=lambda n: (node_pips(catan_map, n), -n))
        out.append(("city", f"a city on {spot}", dict(COSTS["city"]), [f"city@{spot}"]))
    if left["settlement"]:
        now = sorted(board.buildable_node_ids(color), key=lambda n: (-node_pips(catan_map, n), n))
        if now:
            out.append(("settlement", f"a settlement on {now[0]}", dict(COSTS["settlement"]),
                        [f"settlement@{now[0]}"]))
        elif left["road"]:
            dist, via = _distances(board, color, 1)
            near = sorted((n for n in board.board_buildable_ids if dist.get(n) == 1),
                          key=lambda n: (-node_pips(catan_map, n), n))
            if near:
                roads = _roads_to(board, via, near[0])
                cost = Counter(COSTS["settlement"]) + Counter({r: len(roads) for r in COSTS["road"]})
                out.append(("settlement", f"a settlement on {near[0]} (after {', '.join(roads)})", dict(cost),
                            roads + [f"settlement@{near[0]}"]))
    if state.development_listdeck:
        out.append(("dev_card", "a development card", dict(COSTS["dev_card"]), ["buy_dev_card"]))
    return out


def _offer_id(give: dict, get: dict) -> str:
    return (f"offer:{cards_id(tuple(give.get(r, 0) for r in NAMES))}>"
            f"{cards_id(tuple(get.get(r, 0) for r in NAMES))}")


def analyze_partner_offers(game, color, partner=None, plan: dict | None = None, partner_hand: dict | None = None,
                           offers_left: int = 0, best: int = 4) -> dict:
    """Offers to the partner that would let either partner build. For you: the 1 or 2 cards a build this turn
    lacks, asked for cards that build doesn't use, those the partner said they need first. For the partner: the
    cards they said they need, if you can spare them, for one card back. Built from your hand, the team plan's
    needs and spares, and the partner's card count (their hand only with open hands)."""
    state = game.state
    if partner is None:
        return {"note": "Only partners trade, in 2 vs 2 games."}
    plan, name = plan or {}, partner.value
    said = {part: plan.get(f"{part}:{name}", "") for part in ("next", "needs", "spares")}
    spares, needs = _plan_cards(said["spares"]), _plan_cards(said["needs"])
    out = {"partner": {"cards": player_num_resource_cards(state, partner),
                       **{part: text or "not set" for part, text in said.items()}}}
    if partner_hand is not None:
        out["partner"]["hand"] = partner_hand
    if not _main_turn(game, color):
        out["note"] = "Offers can be made only on your turn, after rolling."
        return out
    if offers_left <= 0:
        out["note"] = "No offers left this turn."
        return out
    h, builds = hand(game, color), _builds_this_turn(game, color)

    def holds(get: dict) -> bool:  # the partner's hand with open hands; else only their card count
        if partner_hand is not None:
            return all(partner_hand.get(r, 0) >= n for r, n in get.items())
        return out["partner"]["cards"] >= sum(get.values())

    rank = {"city": 0, "settlement": 1, "partner": 2, "dev_card": 3}  # points first; their build before a card
    offers, keep = [], {}
    for kind, what, cost, ids in builds:
        missing = {r: n - h[r] for r, n in cost.items() if h[r] < n}
        if not missing:
            keep = keep or cost  # affordable already: keep its cards
            continue
        if sum(missing.values()) > 2 or not holds(missing):
            continue
        spare = Counter({r: h[r] - cost.get(r, 0) for r in NAMES if h[r] > cost.get(r, 0) and r not in missing})
        if not spare:
            continue
        wanted = [r for r in NAMES if needs.get(r) and spare[r]]
        give = Counter()
        for r in wanted + sorted((r for r in NAMES if spare[r] and r not in wanted), key=lambda r: (-spare[r], r)):
            while spare[r] and sum(give.values()) < sum(missing.values()):
                give[r] += 1
                spare[r] -= 1
        listed = all(spares.get(r, 0) >= n for r, n in missing.items())
        source = (f"{name} holds it" if partner_hand is not None else
                  f"{name} listed it among their spares" if listed else f"not among the spares {name} listed")
        why = f"you get the {_fmt(missing)} {what} needs, for {_fmt(dict(give))}"
        if any(needs.get(r) for r in give):
            why += f", which {name} said they need"
        offers.append((not (listed or partner_hand is not None), rank[kind],
                       {"action": _offer_id(give, missing), "then": ids, "why": why, "partner": source}))
        keep = keep or cost
    can = {r: n for r, n in needs.items() if h[r] - keep.get(r, 0) >= n}
    if can:  # what they said they need, for one card back: one you lack yourself, among their spares, first
        lacking = {r for _, _, cost, _ in builds for r, n in cost.items() if h[r] < n}
        back = sorted((r for r in NAMES if r not in can),
                      key=lambda r: (not spares.get(r), r not in lacking, h[r], r))
        if back and holds({back[0]: 1}):
            choice = back[0]
            offers.append((not spares.get(choice), rank["partner"], {
                "action": _offer_id(can, {choice: 1}), "then": [],
                "why": f"gives {name} the {_fmt(can)} they said they need for {said['next'] or 'their next build'}, "
                       f"for 1 {choice}",
                "partner": f"{name} listed {choice} among their spares" if spares.get(choice)
                           else f"{name} didn't list {choice} as a spare"}))
    offers.sort(key=lambda o: (o[0], o[1]))
    out["offers_left"] = offers_left
    out["offers"] = [o for *_, o in offers[:best]] or (
        "none: no build is 1 or 2 cards short with cards left to give, and the team plan names nothing "
        f"{name} needs that you can spare")
    out["note"] = (f"If {name} accepts, the trade happens at once and your list goes on with the build; if not, "
                   "the build won't be legal.")
    return out


def analyze_hands(game, color, partner=None, partner_hand: dict | None = None) -> dict:
    """Every other player's resource cards as public events show them (hands.py): exactly, or the cards they
    surely hold and the expected count of each, with the chance each can pay for a build now and what a steal
    from them would likely get. With open hands, the partner's hand as shown."""
    from .hands import PublicReplay  # a replay of the whole log: only this tool needs it

    state = game.state
    replay = PublicReplay(game, color)
    players = []
    for c in state.colors:
        if c == color:
            continue
        if c == partner and partner_hand is not None:
            hands = {tuple(partner_hand[r] for r in NAMES): 1.0}
        else:
            hands = replay.hands[c]
        entry = {"player": _who(c, color, partner), "cards": player_num_resource_cards(state, c)}
        if len(hands) == 1:
            entry["hand"] = dict(zip(NAMES, next(iter(hands))))
        else:
            surely = {r: min(h[i] for h in hands) for i, r in enumerate(NAMES)}
            entry["surely"] = {r: n for r, n in surely.items() if n} or "nothing for sure"
            entry["expected"] = {r: round(sum(p * h[i] for h, p in hands.items()), 1) for i, r in enumerate(NAMES)}
        entry["can_pay_now"] = {name: round(sum(p for h, p in hands.items()
                                                if all(h[NAMES.index(r)] >= n for r, n in cost.items())), 2)
                                for name, cost in COSTS.items()}
        if entry["cards"]:
            steal = {r: sum(p * h[i] / sum(h) for h, p in hands.items() if sum(h)) for i, r in enumerate(NAMES)}
            entry["a_steal_gets"] = {r: round(p, 2) for r, p in steal.items() if p >= 0.005}
        players.append(entry)
    return {"players": players,
            "note": "From public events: production, builds, trades, discards, and the steals you took part in. A "
                    "steal you didn't see is spread over what the victim may have held. can_pay_now and "
                    "a_steal_gets are chances from 0 to 1."}


def _spot_gain(catan_map, node, robber_tile) -> dict[str, float]:
    """Expected cards per round (4 rolls) a settlement on `node` adds, the robber's tile excluded."""
    gain = dict.fromkeys(NAMES, 0.0)
    for tile in node_tiles(catan_map, node):
        if tile.id != robber_tile:
            gain[tile.resource.lower()] += 4 * pips(tile.number) / 36
    return gain


def _race_plan(game, c, h: dict, vp: int, odds: dict, board=None, pieces: dict | None = None,
               knights: int | None = None, max_rounds: float = 30,
               follow: list[str] | None = None) -> tuple[float | None, list[str], list]:
    """Rounds of rolls until player c reaches the points to win, building greedily (the faster of two greedy
    orders, _greedy_race) from cities, settlements on open spots within 2 roads (then cities on them), longest road
    (up to 2 roads), largest army and victory-point cards (development cards, at the deck's odds). Returns the
    rounds (None if beyond max_rounds), the plan as text, and its steps (what, cost). `board`, `pieces` and
    `knights` give another position than the game's, such as the one a candidate list leaves; `follow`, the
    builds of another plan (option keys, _option_key), tried first in their order as a third plan."""
    state = game.state
    board = board if board is not None else state.board
    catan_map = board.map
    robber_tile = catan_map.land_tiles[board.robber_coordinate].id
    per_round = {r: 4 * p for r, p in _production_on(board, c).items()}
    rates, left = _rates_on(board, c), dict(pieces or pieces_left(state, c))
    options = []  # (what, cost, points, production gain, spot)
    for n in sorted(n for n, (owner, kind) in board.buildings.items() if owner == c and kind == SETTLEMENT):
        options.append((f"city on {n}", COSTS["city"], 1, _spot_gain(catan_map, n, robber_tile), None))
    if left["settlement"] or left["city"]:  # with no settlement left, a city returns one
        dist, _ = _distances(board, c, 2)
        spots = sorted((n for n in board.board_buildable_ids if n in dist),
                       key=lambda n: (-(node_pips(catan_map, n) - 2 * dist[n]), dist[n], n))[:4]
        named = {int(key.split()[2]) for key in follow or [] if key.startswith("settlement on ")}
        spots += sorted(n for n in named if n in dist and n in board.board_buildable_ids and n not in spots)
        for n in spots:
            cost = Counter(COSTS["settlement"]) + Counter({r: dist[n] for r in COSTS["road"]})
            roads = f" ({dist[n]} road{'s' if dist[n] != 1 else ''})" if dist[n] else ""
            options.append((f"settlement on {n}{roads}", dict(cost), 1, _spot_gain(catan_map, n, robber_tile), n))
    if board.road_color != c and left["road"]:
        roads = _roads_to_longest(board, c, min(2, left["road"]))
        if roads:
            options.append((f"longest road ({', '.join(roads)})", {r: len(roads) for r in COSTS["road"]}, 2, {},
                            None))
    holder, size = get_largest_army(state)
    played = knights if knights is not None else state.player_state[f"{player_key(state, c)}_PLAYED_KNIGHT"]
    if holder != c and not (played >= 3 and played > (size or 0)) and odds.get("knight"):
        knights = max(3, (size or 0) + 1) - played
        cards = knights / odds["knight"]
        options.append((f"largest army ({knights} more knight{'s' if knights != 1 else ''}, about {cards:.0f} "
                        f"development cards)", {r: n * cards for r, n in COSTS["dev_card"].items()}, 2, {}, None))
    if odds.get("victory_point"):
        cards = 1 / odds["victory_point"]
        options.append((f"a victory-point card (about {cards:.0f} development cards)",
                        {r: n * cards for r, n in COSTS["dev_card"].items()}, 1, {}, None))
    vp_target = game.vps_to_win
    orders = ["per_point", "soonest"] + ([list(follow)] if follow else [])
    runs = [_greedy_race(list(options), dict(h), dict(per_round), rates, left, vp, vp_target, board, order, max_rounds)
            for order in orders]
    finished = [run for run in runs if run[0] is not None]
    return min(finished, key=lambda run: run[0]) if finished else runs[0]


def _option_key(what: str) -> str:
    """An option's name without its details: "city on 12", "settlement on 30", "longest road", ..."""
    found = re.match(r"(city on \d+|settlement on \d+|longest road|largest army|a victory-point card)", what)
    return found[1] if found else what


def _greedy_race(options, hand_now, per_round, rates, left, vp, target, board, order, max_rounds):
    """One greedy plan for _race_plan: at each step the option with the fewest rounds per point ("per_point"),
    the fewest rounds ("soonest"), or the next of a list of option keys to follow (then per point). No order is
    always the fastest, so _race_plan keeps the fastest plan."""
    rounds, plan, steps = 0.0, [], []
    settlements, cities = left["settlement"], left["city"]
    follow = list(order) if isinstance(order, list) else []
    while vp < target:
        best = None
        for i, (what, cost, points, gain, spot) in enumerate(options):
            if (what.startswith("city") and not cities) or (what.startswith("settlement") and not settlements):
                continue
            t = rounds_to_afford(hand_now, cost, per_round, rates, max_rounds - rounds)
            if t is None:
                continue
            if follow:
                key = (follow.index(_option_key(what)) if _option_key(what) in follow else len(follow), t / points)
            else:
                key = (t, -points) if order == "soonest" else (t / points, -points)
            if best is None or key < best[0]:
                best = (key, t, i, cost, points)
        if best is None:
            return None, plan, steps
        _, t, i, cost, points = best
        what, _, _, gain, spot = options.pop(i)
        if _option_key(what) in follow:
            follow.remove(_option_key(what))
        rounds += t
        hand_now = {r: hand_now[r] + t * per_round[r] - cost.get(r, 0) for r in NAMES}
        for r in NAMES:  # cover what the build lacked with bank trades from the cards left over
            while hand_now[r] < -1e-9:
                spare = max(NAMES, key=lambda x: hand_now[x] / rates[x])
                if hand_now[spare] < rates[spare]:
                    break
                hand_now[spare] -= rates[spare]
                hand_now[r] += 1
        for r, g in gain.items():
            per_round[r] += g
        if what.startswith("settlement"):
            settlements -= 1
            near = set(board.buildable_subgraph.neighbors(spot))  # the distance rule, within the plan too
            options = [o for o in options if o[4] not in near]
            options.append((f"city on {spot}", COSTS["city"], 1, gain, None))
        elif what.startswith("city"):
            cities -= 1
            settlements += 1
        vp += points
        if not plan:
            plan.append(f"{what}: {_eta(t)}")
        else:
            plan.append(f"{what}: " + ("right after" if not t else f"about {t:g} more round{'s' if t != 1 else ''}"))
        steps.append((what, cost))
    return rounds, plan, steps


def analyze_turns_to_win(game, color, partner=None, partner_hand: dict | None = None) -> dict:
    """How many rounds of rolls (one turn each) every player needs to reach the points to win, at their expected
    production with bank trades, building greedily the points that take the fewest rounds; and, for the opponent
    who needs the fewest, what they're short of and what would slow them. Opponents' points are the visible ones
    (hidden victory-point cards not counted); their hands are the public estimates of analyze_hands."""
    from .hands import PublicReplay

    state, board = game.state, game.state.board
    if state.is_initial_build_phase:
        return {"note": "Setup isn't over: the race starts after the second placements."}
    replay, odds = PublicReplay(game, color), dev_card_odds(game, color)
    team = {color} | ({partner} if partner is not None else set())
    players, plans = [], {}
    for c in state.colors:
        if c == color:
            h = hand(game, c)
        elif c == partner and partner_hand is not None:
            h = dict(partner_hand)
        else:
            hands = replay.hands[c]
            h = {r: sum(p * hh[i] for hh, p in hands.items()) for i, r in enumerate(NAMES)}
        vp = get_actual_victory_points(state, c) if c == color else get_visible_victory_points(state, c)
        rounds, plan, steps = _race_plan(game, c, h, vp, odds)
        plans[c] = (rounds, steps, h)
        players.append({"player": _who(c, color, partner),
                        "points": f"{vp}" + ("" if c == color else " visible"),
                        "rounds_to_win": "more than 30" if rounds is None else round(rounds, 1),
                        "plan": plan})
    players.sort(key=lambda p: 99 if isinstance(p["rounds_to_win"], str) else p["rounds_to_win"])
    out = {"target": game.vps_to_win, "players": players}
    rivals = [c for c in state.colors if c not in team and plans[c][0] is not None]
    if rivals:
        leader = min(rivals, key=lambda c: plans[c][0])
        rounds, steps, h = plans[leader]
        report = {"player": leader.value, "rounds_to_win": round(rounds, 1)}
        if steps:
            what, cost = steps[0]
            short = {r: round(n - h[r], 1) for r, n in cost.items() if h[r] < n}
            report["next_build"] = what
            if short:
                worst = max(short, key=short.get)
                report["short_of"] = short
                tiles = Counter()
                for building, mult in ((SETTLEMENT, 1), (CITY, 2)):
                    for n in get_player_buildings(state, leader, building):
                        for tile in node_tiles(board.map, n):
                            if tile.resource.lower() == worst:
                                tiles[tile] += mult * pips(tile.number)
                blocked = [t for t, _ in tiles.most_common()
                           if not any((b := board.buildings.get(n)) and b[0] in team for n in t.nodes.values())]
                if blocked:
                    tile = blocked[0]
                    report["robber"] = (f"robber@{tile_name(tile)}" + (f":steal_{leader.value.lower()}"
                                                                    if player_num_resource_cards(state, leader) else "")
                                        + f" blocks their best {worst} ({tile_label(tile)}), without blocking your team")
            spot = next((int(w.split()[2]) for w, _ in steps if w.startswith("settlement on")), None)
            if spot is not None:
                mine, _ = _distances(board, color, 3)
                report["their_spot"] = (f"they plan a settlement on {spot}"
                                        + (f"; you are {mine[spot]} road(s) from it" if spot in mine else ""))
        out["fastest_opponent"] = report
    out["note"] = ("Rounds at each player's expected production (4 rolls a round, the robber's tile excluded), with "
                   "bank trades at their rates; development-card points at the deck's odds. Opponents' hidden "
                   "victory-point cards aren't counted, and nobody's plans get in each other's way.")
    return out


def _production_on(board, color) -> dict[str, float]:
    """production(), on any board: expected cards per roll from color's buildings, the robber's tile excluded."""
    robber_tile = board.map.land_tiles[board.robber_coordinate].id
    out = dict.fromkeys(NAMES, 0.0)
    for node, (owner, kind) in board.buildings.items():
        if owner == color:
            for tile in node_tiles(board.map, node):
                if tile.id != robber_tile:
                    out[tile.resource.lower()] += (2 if kind == CITY else 1) * pips(tile.number) / 36
    return {r: round(p, 3) for r, p in out.items()}


def _rates_on(board, color) -> dict[str, int]:
    """trade_rates(), on any board."""
    ports = board.get_player_port_resources(color)
    rates = dict.fromkeys(NAMES, 3 if None in ports else 4)
    for resource in ports:
        if resource is not None:
            rates[resource.lower()] = 2
    return rates


def _rounds(value) -> float | str:
    return "more than 30" if value is None or value >= 99 else round(value, 1)


def compare_lists(game, color, lists, legal_ids, partner=None, offers_left: int = 0,
                  partner_hand: dict | None = None, win_chance: bool = True) -> dict:
    """Two or three candidate lists side by side: whether each plays as written (analyze_actions' checks), the
    points it scores, the cards it leaves and the risk on a 7, and the rounds to win after it for the player and
    for the fastest opponent: analyze_turns_to_win's race, run on the position the list leaves (its buildings,
    roads and robber move on a copy of the board; the hand, points, pieces and knights after it). Opponents lose
    longest road or largest army when the list takes it. Also the race if the player ends its turn now. With
    win_chance, for each opponent within 3 points of winning, the chance it wins on its next turn now and after
    each list (_win_chance), which ranks the lists right after whether they play as written.
    `legal_ids` holds, for each list, the ids that are legal as its first step."""
    from .hands import PublicReplay

    state, board = game.state, game.state.board
    if state.is_initial_build_phase:
        return {"note": "During setup there is one placement to choose: analyze_expansion ranks the open spots."}
    lists = [list(ids) for ids in lists if ids][:3]
    if not lists:
        return {"error": "Give 2 or 3 candidate lists of action ids."}
    replay, odds = PublicReplay(game, color), dev_card_odds(game, color)
    team = {color} | ({partner} if partner is not None else set())
    rivals = [c for c in state.colors if c not in team]
    rival_hands = {c: {r: sum(p * h[i] for h, p in replay.hands[c].items()) for i, r in enumerate(NAMES)}
                   for c in rivals}
    holder, size = get_largest_army(state)

    def rival_vp(c, on_board, army_lost_by=None) -> int:
        vp = get_visible_victory_points(state, c)
        if board.road_color == c and on_board.road_color != c:
            vp -= 2  # the list took longest road from them
        elif on_board.road_color == c and board.road_color != c:
            vp += 2
        return vp - (2 if c == army_lost_by else 0)

    seat = state.colors.index(color)
    knight_odds = {c: 1 - (1 - odds.get("knight", 0)) ** player_num_dev_cards(state, c) for c in rivals}

    def chances(on_board, army, army_lost_by=None, stolen_from=()) -> dict:
        """Each opponent within 3 points of winning: the chance it wins on its next turn from this position."""
        out = {}
        for c in rivals:
            vp = rival_vp(c, on_board, army_lost_by)
            if win_chance and game.vps_to_win - vp <= 3:
                rolls = (state.colors.index(c) - seat) % len(state.colors)  # the rolls up to and including its own
                out[c.value] = _win_chance(game, c, replay.hands[c], vp, on_board, pieces_left(state, c),
                                           state.player_state[f"{player_key(state, c)}_PLAYED_KNIGHT"], army,
                                           rolls, knight_odds[c], c in stolen_from)
        return out

    def fastest(on_board, army_lost_by=None) -> tuple:
        best = None
        for c in rivals:
            vp = rival_vp(c, on_board, army_lost_by)
            rounds, _, _ = _race_plan(game, c, rival_hands[c], vp, odds, board=on_board)
            rounds = 99 if rounds is None else rounds
            if best is None or rounds < best[1]:
                best = (c, rounds)
        return best

    def mine_after(h, vp, on_board, pieces=None, knights=None, ends_turn=True, follow=None):
        """The player's rounds to win from a position, and the plan's builds. After its turn ends it builds
        again only on its next turn, a round later and a round of production richer."""
        if vp >= game.vps_to_win:
            return 0.0, []
        if ends_turn:
            h = {r: h[r] + 4 * p for r, p in _production_on(on_board, color).items()}
        rounds, _, steps = _race_plan(game, color, h, vp, odds, board=on_board, pieces=pieces, knights=knights,
                                      follow=follow)
        return (None if rounds is None else rounds + (1 if ends_turn else 0)), steps

    now, now_steps = mine_after(hand(game, color), get_actual_victory_points(state, color), board)
    reference = [_option_key(what) for what, _ in now_steps]  # what ending the turn now would build, in order
    out = {}
    if rivals:
        rival = fastest(board)
        out["if_you_end_your_turn_now"] = {"your_rounds_to_win": _rounds(now),
                                           "fastest_opponent": f"{rival[0].value}: {_rounds(rival[1])} rounds"}
        if now_chances := chances(board, (holder, size)):
            out["if_you_end_your_turn_now"]["chance_they_win_on_their_next_turn"] = now_chances
    entries, keys = [], []
    for i, ids in enumerate(lists):
        report, after = _walk_list(game, color, ids, legal_ids[i] if i < len(legal_ids) else set(), partner,
                                   offers_left, partner_hand)
        entry = {"list": i + 1, "actions": [s["action"] for s in report["steps"]],
                 "plays_as_written": report["all_steps_ok"], "victory_points": report["victory_points"],
                 "hand_after": report["hand_after"]}
        problems = [f"{s['action']}: {'; '.join(s['issues'])}" for s in report["steps"] if s.get("issues")]
        if problems:
            entry["problems"] = problems[:3]
        if "discard_risk_after" in report:
            entry["discard_risk_after"] = report["discard_risk_after"]
        if not report["all_steps_ok"]:  # its points and position aren't what it would really leave
            entry["your_rounds_to_win_after"] = "not estimated: the list doesn't play as written"
            entries.append(entry)
            keys.append((True, 1, 99, 0, 0, 0))
            continue
        vp_after = int(report["victory_points"].split(" -> ")[1])
        built = {f"{kind} on {spot}" for kind, spot in (parse_id(a) for a in entry["actions"])
                 if kind in ("city", "settlement")}
        rounds, _ = mine_after(after["hand"], vp_after, after["board"], after["pieces"], after["knights"],
                               ends_turn="end_turn" in entry["actions"],
                               follow=[key for key in reference if key not in built])
        entry["your_rounds_to_win_after"] = _rounds(rounds)
        threat = 0.0
        if rivals and vp_after < game.vps_to_win:  # a list that wins leaves the opponents no turn
            took_army = (holder != color and after["knights"] >= 3 and after["knights"] > (size or 0))
            army = (color, after["knights"]) if took_army else (holder, size)
            robbed = {Color[victim] for kind, arg in (parse_id(a) for a in entry["actions"])
                      if kind == "robber" and (victim := arg[1])}
            after_chances = chances(after["board"], army, holder if took_army else None, robbed)
            if after_chances:
                entry["chance_they_win_on_their_next_turn_after"] = after_chances
                threat = round(max(after_chances.values()) * 20) / 20  # to 0.05: below that it's sampling
        key = (False, threat, 99 if rounds is None else rounds)
        if rivals:
            took_army = (holder in rivals and after["knights"] >= 3 and after["knights"] > (size or 0))
            rival = fastest(after["board"], holder if took_army else None)
            entry["fastest_opponent_after"] = f"{rival[0].value}: {_rounds(rival[1])} rounds"
            key += (-rival[1],)
        exposed = sum(after["hand"].values())
        key += (exposed // 2 if exposed > state.discard_limit else 0, -vp_after)  # then a 7's cost, points now
        entries.append(entry)
        keys.append(key)
    out["lists"] = entries
    out["best_list"] = min(range(len(entries)), key=lambda i: (keys[i], i)) + 1
    out["note"] = ("Rounds of rolls from now (one turn each), at expected production with bank trades, as "
                   "analyze_turns_to_win estimates them; a list that wins needs 0, and after a list that ends your "
                   "turn you build again only on your next turn. Best: plays as written, then (with an opponent "
                   "within 3 points) the lowest chance an opponent wins on its next turn, to the nearest 0.05, "
                   "then the fewest rounds for you, then the most for the fastest opponent, then the fewest cards "
                   "a 7 would cost you, then the most points now. The chances sample the opponent's possible "
                   "hands and the dice up to its turn; its hidden victory-point cards aren't counted.")
    return out


WIN_CHANCE_SAMPLES = 150  # sampled hands and dice per estimate; the same draws for every candidate list


def _scoring_options(board, c, pieces: dict, knights_played: int, army: tuple) -> list[tuple]:
    """The ways player c could score in one turn from a position: (points, cost, spots, needs a knight). A city on
    each of its settlements, a settlement on each spot it can build now or one road away (the road in the cost),
    the roads (up to 2) that take longest road, and a knight that takes largest army (paid with a knight card in
    hand, not resources)."""
    holder, size = army
    options = []
    if pieces["city"]:
        options += [(1, Counter(COSTS["city"]), (), False) for n, (owner, kind) in board.buildings.items()
                    if owner == c and kind == SETTLEMENT]
    if pieces["settlement"]:
        now = set(board.buildable_node_ids(c))
        options += [(1, Counter(COSTS["settlement"]), (n,), False) for n in sorted(now)]
        dist, via = _distances(board, c, 1)
        for n in sorted(board.board_buildable_ids):
            if dist.get(n) == 1 and n not in now:
                roads = _roads_to(board, via, n)
                cost = Counter(COSTS["settlement"]) + Counter({r: len(roads) for r in COSTS["road"]})
                options.append((1, cost, (n,), False))
    if board.road_color != c and pieces["road"]:
        roads = _roads_to_longest(board, c, min(2, pieces["road"]))
        if roads:
            options.append((2, Counter({r: len(roads) for r in COSTS["road"]}), (), False))
    if holder != c and knights_played + 1 >= 3 and knights_played + 1 > (size or 0):
        options.append((2, Counter(), (), True))
    return options


def _win_chance(game, c, hands: dict, vp: int, board, pieces: dict, knights_played: int, army: tuple,
                rolls: int, knight_odds: float, stolen: bool, seed: int = 0) -> float:
    """The chance player c wins on its next turn: sampled hands (from `hands`, its possible hands), the production
    of the `rolls` rolls up to and including its own on `board`, and then whether it can pay, with bank trades at
    its rates, for builds worth the points it lacks (_scoring_options). `stolen`: a card is taken first, at random;
    knight_odds: the chance it holds a knight it can play. Hidden victory-point cards aren't counted."""
    need = game.vps_to_win - vp
    if need <= 0:
        return 1.0
    if need > 3:
        return 0.0
    options = _scoring_options(board, c, pieces, knights_played, army)
    graph, rates = board.buildable_subgraph, _rates_on(board, c)
    combos = []  # the option sets worth enough points, with their cost: cheapest first
    for k in range(1, 4):
        for combo in combinations(options, k):
            spots = [s for o in combo for s in o[2]]
            if (sum(o[0] for o in combo) < need or len(spots) != len(set(spots))
                    or any(graph.has_edge(a, b) for a, b in combinations(spots, 2))
                    or sum(o[3] for o in combo) > 1):
                continue
            cost = sum((o[1] for o in combo), Counter())
            combos.append((sum(cost.values()), any(o[3] for o in combo), cost))
    if not combos:
        return 0.0
    combos.sort(key=lambda x: x[0])
    robber = board.map.land_tiles[board.robber_coordinate].id
    yields = {s: Counter() for s in range(2, 13)}  # what each roll pays player c
    for node, (owner, kind) in board.buildings.items():
        if owner == c:
            for tile in node_tiles(board.map, node):
                if tile.id != robber:
                    yields[tile.number][tile.resource.lower()] += 2 if kind == CITY else 1
    ranked = sorted(hands.items(), key=lambda kv: -kv[1])
    rng, wins = __import__("random").Random(seed), 0
    for _ in range(WIN_CHANCE_SAMPLES):
        pick, h = rng.random(), ranked[-1][0]
        for hand_, p in ranked:
            pick -= p
            if pick <= 0:
                h = hand_
                break
        cards = Counter(dict(zip(NAMES, h)))
        if stolen and sum(cards.values()):
            take = rng.randrange(sum(cards.values()))
            for r in NAMES:
                if take < cards[r]:
                    cards[r] -= 1
                    break
                take -= cards[r]
        for _ in range(rolls):
            total = rng.randint(1, 6) + rng.randint(1, 6)
            if total != 7:
                cards.update(yields[total])
        knight = rng.random() < knight_odds
        hand_now = {r: cards[r] for r in NAMES}
        if any((knight or not needs_knight) and _bank_trades(hand_now, cost, rates) is not None
               for _, needs_knight, cost in combos):
            wins += 1
    return round(wins / WIN_CHANCE_SAMPLES, 2)
