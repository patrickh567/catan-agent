"""The agent's analysis tools.

Each one works only from public information plus the player's own cards, and computes effects
directly. Nothing is executed on a copy of the game: a copy shares the real game's random-number
generator and holds the real deck and hands (PLAN.md §5.4).
"""

from __future__ import annotations

from collections import Counter, deque

from catanatron.models.decks import starting_devcard_bank
from catanatron.models.enums import CITY, DEVELOPMENT_CARDS, RESOURCES, SETTLEMENT, ActionType
from catanatron.models.player import Color
from catanatron.state_functions import (
    get_actual_victory_points,
    get_largest_army,
    get_player_buildings,
    get_player_freqdeck,
    player_key,
    player_num_resource_cards,
)

from .actions import normalize, parse_id
from .boardinfo import edge, node_pips, node_summary, node_tiles, pips, tile_label

NAMES = [r.lower() for r in RESOURCES]
COSTS = {
    "road": {"wood": 1, "brick": 1},
    "settlement": {"wood": 1, "brick": 1, "sheep": 1, "wheat": 1},
    "city": {"wheat": 2, "ore": 3},
    "dev_card": {"sheep": 1, "wheat": 1, "ore": 1},
}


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


def analyze_resources(game, color) -> dict:
    """Hand, production, what each build still needs, trade rates and discard risk."""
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


def analyze_expansion(game, color, limit: int = 8, max_roads: int = 3) -> dict:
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
            spot["contested"] = f"{closer[0][1]} is {closer[0][0]} road(s) away"
        spots.append(spot)
    spots.sort(key=lambda s: (-(s["pips"] - 2 * s["roads_needed"]), s["roads_needed"], s["spot"]))
    return {"ranking": "pips minus 2 per road needed",
            "open_spots_within_3_roads": spots[:limit] or "none: extend roads toward open areas, or build cities"}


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


def analyze_actions(game, color, ids, legal_ids) -> dict:
    """Walk a candidate list of action ids in order: cost, problems, and effects of each step."""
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
        cost = COSTS.get(kind)
        if kind == "road" and (setup or free_roads):
            cost, free_roads = None, max(0, free_roads - 1)
        if kind == "settlement" and setup:
            cost = None
        if cost:
            missing = {r: n - h[r] for r, n in cost.items() if h[r] < n}
            if missing:
                issues.append(f"can't afford: missing {_fmt(missing)}")
            else:
                for r, n in cost.items():
                    h[r] -= n

        if kind in ("settlement", "city"):
            n = arg
            if kind == "settlement" and n not in open_spots:
                issues.append("spot is taken or too close to a building")
            elif kind == "settlement" and not setup and n not in network:
                issues.append("not connected to your roads")
            elif kind == "city" and n not in settlements:
                issues.append("needs your settlement on that spot")
            for tile in node_tiles(catan_map, n):
                prod[tile.resource.lower()] += pips(tile.number) / 36
            vp += 1
            if kind == "settlement":
                settlements.add(n)
                network.add(n)
                open_spots -= {n, *graph.neighbors(n)}
            step["effect"] = f"+1 VP; +{node_pips(catan_map, n)} pips: {node_summary(catan_map, n)}"
        elif kind == "road":
            a, b = arg
            if not graph.has_edge(a, b):
                issues.append("no road segment between those spots")
            elif board.get_edge_color((a, b)) is not None or (a, b) in new_roads:
                issues.append("there is already a road there")
            elif a not in network and b not in network:
                issues.append("not connected to your roads")
            new_roads.add((a, b))
            network |= {x for x in (a, b) if not board.is_enemy_node(x, color)}
            reached = [x for x in (a, b) if x in open_spots]
            step["effect"] = ("reaches open spot " + ", ".join(f"{x} ({node_summary(catan_map, x)})" for x in reached)
                              if reached else "extends your roads")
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
            else:
                army = f"largest army needs at least 3 knights and more than {size or 2}"
            step["effect"] = f"move the robber next; {knights} knights played ({army})"
        elif kind == "monopoly":
            others = sum(player_num_resource_cards(state, c) for c in state.colors if c != color)
            step["effect"] = (f"take every {arg.lower()} the opponents hold; they hold {others} cards in total, "
                              "how many of them are this resource is hidden")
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
                blocked = Counter()
                for n in tile.nodes.values():
                    if (b := board.buildings.get(n)) and tile.resource is not None:
                        blocked[b[0].value] += pips(tile.number) * (2 if b[1] == CITY else 1)
                text = f"blocks tile{tile_id} ({tile_label(tile)}): " + (
                    ", ".join(f"{who} loses {p}/36 cards per roll" for who, p in blocked.items()) or "nobody")
                if color.value in blocked:
                    issues.append("this blocks your own production")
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
        if issues:
            step["issues"] = issues
        steps.append(step)
    change = {r: round(prod[r] - prod_before[r], 3) for r in prod if abs(prod[r] - prod_before[r]) > 1e-9}
    return {"steps": steps, "all_steps_ok": all("issues" not in s for s in steps), "hand_after": h,
            "victory_points": f"{vp_before} -> {vp}", "production_per_roll_change": change or "none"}
