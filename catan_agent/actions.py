"""Stable ids for Catanatron actions, and one-line descriptions of what they do.

An id names an action the same way in every game state ("road@12-13", "settlement@13"), so a
turn plan can name actions that only become legal after its earlier steps.
"""

from __future__ import annotations

import re

from catanatron.models.enums import RESOURCES, Action, ActionType
from catanatron.state_functions import player_num_resource_cards

from .boardinfo import TILE_ID, edge, node_summary, pips, tile_label, tile_name

NAMES = {r: r.lower() for r in RESOURCES}  # "WOOD" -> "wood"
RESOURCE_OF = {name: r for r, name in NAMES.items()}  # "wood" -> "WOOD"
_R = "(wood|brick|sheep|wheat|ore)"
_CARDS = rf"[1-9]\d?{_R}(\+[1-9]\d?{_R})*"  # one side of an offer: 1wood+2ore
ID_PATTERN = re.compile(
    "roll|end_turn|buy_dev_card|play_knight|play_road_building"
    r"|settlement@\d+|city@\d+|road@\d+-\d+"
    rf"|play_monopoly:{_R}|play_year_of_plenty:{_R}(\+{_R})?"
    r"|robber@[A-S](:steal_(red|blue|white|orange))?"  # tiles by letter, as on the board
    rf"|discard:{_R}|trade:[234]{_R}>{_R}"
    # Trades between partners in 2 vs 2 games
    rf"|offer:{_CARDS}>{_CARDS}|accept_trade|reject_trade|cancel_trade|confirm_trade:(red|blue|white|orange)"
)
_SIMPLE = {
    ActionType.ROLL: "roll",
    ActionType.END_TURN: "end_turn",
    ActionType.BUY_DEVELOPMENT_CARD: "buy_dev_card",
    ActionType.PLAY_KNIGHT_CARD: "play_knight",
    ActionType.PLAY_ROAD_BUILDING: "play_road_building",
    ActionType.ACCEPT_TRADE: "accept_trade",
    ActionType.REJECT_TRADE: "reject_trade",
    ActionType.CANCEL_TRADE: "cancel_trade",
}


def cards_side(text: str) -> tuple[int, ...] | None:
    """'1wood+2ore' -> card counts in Catanatron's resource order, or None if it isn't one."""
    counts = [0] * len(RESOURCES)
    for part in text.split("+"):
        m = re.fullmatch(rf"([1-9]\d?){_R}", part)
        if not m:
            return None
        counts[RESOURCES.index(RESOURCE_OF[m[2]])] += int(m[1])
    return tuple(counts)


def cards_id(counts) -> str:
    """Card counts -> '1wood+2ore', the form used in offer ids."""
    return "+".join(f"{n}{NAMES[r]}" for r, n in zip(RESOURCES, counts) if n)


def cards_text(counts) -> str:
    """Card counts -> '1 wood and 2 ore', for descriptions and the event log."""
    parts = [f"{n} {NAMES[r]}" for r, n in zip(RESOURCES, counts) if n]
    if len(parts) > 1:
        return ", ".join(parts[:-1]) + " and " + parts[-1]
    return parts[0] if parts else "nothing"


def offer_action(color, give, get) -> Action:
    """A player-to-player offer: give these cards, get those. Catanatron never lists offers as legal
    actions (there are too many), but accepts one from the player whose turn it is, after the roll."""
    return Action(color, ActionType.OFFER_TRADE, (*give, *get))


def action_id(game, action: Action) -> str:
    t, v = action.action_type, action.value
    if t in _SIMPLE:
        return _SIMPLE[t]
    if t == ActionType.BUILD_SETTLEMENT:
        return f"settlement@{v}"
    if t == ActionType.BUILD_CITY:
        return f"city@{v}"
    if t == ActionType.BUILD_ROAD:
        a, b = edge(*v)
        return f"road@{a}-{b}"
    if t == ActionType.MARITIME_TRADE:
        give = [r for r in v[:4] if r is not None]
        return f"trade:{len(give)}{NAMES[give[0]]}>{NAMES[v[4]]}"
    if t == ActionType.MOVE_ROBBER:
        coordinate, victim = v[0], v[1]
        tile = game.state.board.map.land_tiles[coordinate]
        return f"robber@{tile_name(tile)}" + (f":steal_{victim.value.lower()}" if victim else "")
    if t == ActionType.DISCARD_RESOURCE:
        return f"discard:{NAMES[v]}"
    if t == ActionType.PLAY_MONOPOLY:
        return f"play_monopoly:{NAMES[v]}"
    if t == ActionType.PLAY_YEAR_OF_PLENTY:
        return "play_year_of_plenty:" + "+".join(NAMES[r] for r in v)
    if t == ActionType.OFFER_TRADE:
        return f"offer:{cards_id(v[:5])}>{cards_id(v[5:10])}"
    if t == ActionType.CONFIRM_TRADE:
        return f"confirm_trade:{v[-1].value.lower()}"
    return t.value.lower()


def normalize(raw) -> str:
    """Forgive case, spaces, road direction and card order: ' Road@13-12 ' -> 'road@12-13',
    'robber@tile e' -> 'robber@E'."""
    text = re.sub(r"\s+", "", str(raw)).lower()
    if m := re.fullmatch(r"road@(\d+)-(\d+)", text):
        a, b = edge(int(m[1]), int(m[2]))
        return f"road@{a}-{b}"
    if m := re.fullmatch(r"robber@(?:tile)?([a-s])(:steal_\w+)?", text):
        return f"robber@{m[1].upper()}{m[2] or ''}"
    if m := re.fullmatch(r"play_year_of_plenty:(\w+)\+(\w+)", text):
        if m[1] in RESOURCE_OF and m[2] in RESOURCE_OF:
            a, b = sorted((m[1], m[2]), key=lambda r: RESOURCES.index(RESOURCE_OF[r]))
            return f"play_year_of_plenty:{a}+{b}"
    if m := re.fullmatch(r"offer:([^>]+)>(.+)", text):
        give, get = cards_side(m[1]), cards_side(m[2])
        if give and get:
            return f"offer:{cards_id(give)}>{cards_id(get)}"
    return text


def is_action_id(text: str) -> bool:
    return ID_PATTERN.fullmatch(text) is not None


def parse_id(aid: str):
    """(kind, argument) for a normalized id, or (None, None) if it isn't one."""
    if not is_action_id(aid):
        return None, None
    simple = {"roll": "roll", "end_turn": "end_turn", "buy_dev_card": "dev_card",
              "play_knight": "knight", "play_road_building": "road_building",
              "accept_trade": "accept_trade", "reject_trade": "reject_trade", "cancel_trade": "cancel_trade"}
    if aid in simple:
        return simple[aid], None
    head, _, rest = aid.partition("@") if "@" in aid else aid.partition(":")
    if head in ("settlement", "city"):
        return head, int(rest)
    if head == "road":
        a, b = rest.split("-")
        return "road", (int(a), int(b))
    if head == "robber":
        tile, _, steal = rest.partition(":steal_")
        return "robber", (TILE_ID[tile], steal.upper() or None)
    if head == "discard":
        return "discard", RESOURCE_OF[rest]
    if head == "play_monopoly":
        return "monopoly", RESOURCE_OF[rest]
    if head == "play_year_of_plenty":
        return "year_of_plenty", tuple(RESOURCE_OF[r] for r in rest.split("+"))
    if head == "trade":
        m = re.fullmatch(r"(\d)(\w+)>(\w+)", rest)
        return "trade", (int(m[1]), RESOURCE_OF[m[2]], RESOURCE_OF[m[3]])
    if head == "offer":
        give, _, get = rest.partition(">")
        return "offer", (cards_side(give), cards_side(get))
    if head == "confirm_trade":
        return "confirm_trade", rest.upper()
    return None, None


def describe(game, color, action: Action, partner=None) -> str:
    """What an action does, in a few words, from public information."""
    state = game.state
    board, catan_map = state.board, state.board.map
    t, v = action.action_type, action.value

    def who(c) -> str:
        return "you" if c == color else f"{c.value} (your partner)" if c == partner else c.value

    def whose(c) -> str:
        return f"your partner {c.value}'s" if c == partner else f"{c.value}'s"
    if t == ActionType.BUILD_SETTLEMENT:
        return f"settlement: {node_summary(catan_map, v)}"
    if t == ActionType.BUILD_CITY:
        return f"city: doubles {node_summary(catan_map, v)}"
    if t == ActionType.BUILD_ROAD:
        network = set().union(*board.find_connected_components(color))
        ends = [n for n in edge(*v) if n not in network]
        if not ends:
            return "road: links two parts of your road network"
        end = ends[0]
        owner = board.get_node_color(end)
        if owner is not None and owner != color:
            return f"road: ends at {owner.value}'s building on spot {end}"
        if end in board.board_buildable_ids:
            return f"road: reaches open spot {end} ({node_summary(catan_map, end)})"
        return f"road: extends toward spot {end} (too close to a building to settle)"
    if t == ActionType.MOVE_ROBBER:
        coordinate, victim = v[0], v[1]
        tile = catan_map.land_tiles[coordinate]
        hits = sorted(f"{who(b[0])} ({b[1].lower()})" for n in tile.nodes.values() if (b := board.buildings.get(n)))
        text = f"robber to tile {tile_name(tile)} ({tile_label(tile)}"
        text += f", {pips(tile.number)} pips)" if tile.number else ")"
        text += "; blocks " + ", ".join(hits) if hits else "; blocks nobody"
        if victim:
            cards = player_num_resource_cards(state, victim)
            text += f"; steal 1 random card from {who(victim)} ({cards} cards)"
        return text
    if t == ActionType.MARITIME_TRADE:
        give = [r for r in v[:4] if r is not None]
        return f"trade {len(give)} {NAMES[give[0]]} for 1 {NAMES[v[4]]}"
    if t == ActionType.OFFER_TRADE:
        return f"offer {cards_text(v[:5])} for {cards_text(v[5:10])}"
    if t == ActionType.ACCEPT_TRADE:  # value: the offer, then the offering player's seat
        return f"accept {whose(state.colors[v[10]])} offer: you give {cards_text(v[5:10])} and get {cards_text(v[:5])}"
    if t == ActionType.REJECT_TRADE:
        return f"turn down {whose(state.colors[v[10]])} offer"
    if t == ActionType.CONFIRM_TRADE:
        return f"trade {cards_text(v[:5])} for {cards_text(v[5:10])} with {who(v[10])}"
    if t == ActionType.CANCEL_TRADE:
        return "call off your offer"
    if t == ActionType.DISCARD_RESOURCE:
        return f"discard 1 {NAMES[v]}"
    if t == ActionType.PLAY_MONOPOLY:
        # Catanatron takes the resource from every other player, so in 2 vs 2 from the partner too
        mine = f", your partner {partner.value}'s included" if partner is not None else ""
        return f"monopoly: take every {NAMES[v]} the other players hold{mine}"
    if t == ActionType.PLAY_YEAR_OF_PLENTY:
        return "year of plenty: take " + " and ".join(NAMES[r] for r in v) + " from the bank"
    texts = {
        ActionType.ROLL: "roll the dice",
        ActionType.END_TURN: "end your turn",
        ActionType.BUY_DEVELOPMENT_CARD: "buy a development card (sheep + wheat + ore)",
        ActionType.PLAY_KNIGHT_CARD: "knight: move the robber and steal; counts toward largest army",
        ActionType.PLAY_ROAD_BUILDING: "road building: build 2 roads for free",
    }
    return texts.get(t, t.value.lower().replace("_", " "))
