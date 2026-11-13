"""Stable ids for Catanatron actions, and one-line descriptions of what they do.

An id names an action the same way in every game state ("road@12-13", "settlement@13"), so a
turn plan can name actions that only become legal after its earlier steps.
"""

from __future__ import annotations

import re

from catanatron.models.enums import RESOURCES, Action, ActionType
from catanatron.state_functions import player_num_resource_cards

from .boardinfo import edge, node_summary, pips, tile_label

NAMES = {r: r.lower() for r in RESOURCES}  # "WOOD" -> "wood"
RESOURCE_OF = {name: r for r, name in NAMES.items()}  # "wood" -> "WOOD"
_R = "(wood|brick|sheep|wheat|ore)"
ID_PATTERN = re.compile(
    "roll|end_turn|buy_dev_card|play_knight|play_road_building"
    r"|settlement@\d+|city@\d+|road@\d+-\d+"
    rf"|play_monopoly:{_R}|play_year_of_plenty:{_R}(\+{_R})?"
    r"|robber@tile\d+(:steal_(red|blue|white|orange))?"
    rf"|discard:{_R}|trade:[234]{_R}>{_R}"
)
_SIMPLE = {
    ActionType.ROLL: "roll",
    ActionType.END_TURN: "end_turn",
    ActionType.BUY_DEVELOPMENT_CARD: "buy_dev_card",
    ActionType.PLAY_KNIGHT_CARD: "play_knight",
    ActionType.PLAY_ROAD_BUILDING: "play_road_building",
}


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
        return f"robber@tile{tile.id}" + (f":steal_{victim.value.lower()}" if victim else "")
    if t == ActionType.DISCARD_RESOURCE:
        return f"discard:{NAMES[v]}"
    if t == ActionType.PLAY_MONOPOLY:
        return f"play_monopoly:{NAMES[v]}"
    if t == ActionType.PLAY_YEAR_OF_PLENTY:
        return "play_year_of_plenty:" + "+".join(NAMES[r] for r in v)
    if t == ActionType.CONFIRM_TRADE:
        return f"confirm_trade:{v[-1].value.lower()}"
    return t.value.lower()  # other domestic-trade replies; Catanatron's bots never offer trades


def normalize(raw) -> str:
    """Forgive case, spaces and road direction: ' Road@13-12 ' -> 'road@12-13'."""
    text = re.sub(r"\s+", "", str(raw)).lower()
    if m := re.fullmatch(r"road@(\d+)-(\d+)", text):
        a, b = edge(int(m[1]), int(m[2]))
        return f"road@{a}-{b}"
    if m := re.fullmatch(r"play_year_of_plenty:(\w+)\+(\w+)", text):
        if m[1] in RESOURCE_OF and m[2] in RESOURCE_OF:
            a, b = sorted((m[1], m[2]), key=lambda r: RESOURCES.index(RESOURCE_OF[r]))
            return f"play_year_of_plenty:{a}+{b}"
    return text


def is_action_id(text: str) -> bool:
    return ID_PATTERN.fullmatch(text) is not None


def parse_id(aid: str):
    """(kind, argument) for a normalized id, or (None, None) if it isn't one."""
    if not is_action_id(aid):
        return None, None
    simple = {"roll": "roll", "end_turn": "end_turn", "buy_dev_card": "dev_card",
              "play_knight": "knight", "play_road_building": "road_building"}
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
        return "robber", (int(tile.removeprefix("tile")), steal.upper() or None)
    if head == "discard":
        return "discard", RESOURCE_OF[rest]
    if head == "play_monopoly":
        return "monopoly", RESOURCE_OF[rest]
    if head == "play_year_of_plenty":
        return "year_of_plenty", tuple(RESOURCE_OF[r] for r in rest.split("+"))
    if head == "trade":
        m = re.fullmatch(r"(\d)(\w+)>(\w+)", rest)
        return "trade", (int(m[1]), RESOURCE_OF[m[2]], RESOURCE_OF[m[3]])
    return None, None


def describe(game, color, action: Action) -> str:
    """What an action does, in a few words, from public information."""
    state = game.state
    board, catan_map = state.board, state.board.map
    t, v = action.action_type, action.value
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
        hits = sorted(f"{'you' if b[0] == color else b[0].value} ({b[1].lower()})"
                      for n in tile.nodes.values() if (b := board.buildings.get(n)))
        text = f"robber to tile{tile.id} ({tile_label(tile)}"
        text += f", {pips(tile.number)} pips)" if tile.number else ")"
        text += "; blocks " + ", ".join(hits) if hits else "; blocks nobody"
        if victim:
            cards = player_num_resource_cards(state, victim)
            text += f"; steal 1 random card from {victim.value} ({cards} cards)"
        return text
    if t == ActionType.MARITIME_TRADE:
        give = [r for r in v[:4] if r is not None]
        return f"trade {len(give)} {NAMES[give[0]]} for 1 {NAMES[v[4]]}"
    if t == ActionType.DISCARD_RESOURCE:
        return f"discard 1 {NAMES[v]}"
    if t == ActionType.PLAY_MONOPOLY:
        return f"monopoly: take every {NAMES[v]} the opponents hold"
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
