"""Public facts about the fixed board: tiles, number tokens, settlement spots and ports."""

from __future__ import annotations

from catanatron.models.map import BASE_MAP_TEMPLATE, number_probability
from catanatron.models.tiles import LandTile


def _letters() -> dict[int, str]:
    """Tile id -> letter in reading order: rows top to bottom, left to right (A-C, D-G, H-L, M-P, Q-S).
    Catanatron numbers land tiles in the template's order (a spiral from the center), the same on every
    board, so the letters are fixed too."""
    land = [c for c, kind in BASE_MAP_TEMPLATE.topology.items() if kind == LandTile]  # index = tile id
    order = sorted(range(len(land)), key=lambda i: (land[i][2], land[i][0] - land[i][1]))  # (row, column)
    return {tile_id: chr(ord("A") + k) for k, tile_id in enumerate(order)}


TILE_LETTER = _letters()
TILE_ID = {letter: tile_id for tile_id, letter in TILE_LETTER.items()}
TILE_ROWS = "top row A-C, then D-G, H-L (the middle row), M-P, and bottom row Q-S"


def pips(number) -> int:
    """Dots on a number token: how many of the 36 dice outcomes roll it (6 and 8 have 5)."""
    return 0 if number is None else round(36 * number_probability(number))


def tile_name(tile) -> str:
    """A tile's letter, from the tile or its id."""
    tile_id = tile if isinstance(tile, int) else tile.id
    return TILE_LETTER.get(tile_id, f"#{tile_id}")


def tile_label(tile) -> str:
    return "desert" if tile.resource is None else f"{tile.resource.lower()} {tile.number}"


def node_tiles(catan_map, node: int) -> list:
    """Producing tiles around a spot (the desert is left out), by tile id."""
    tiles = catan_map.adjacent_tiles.get(node, [])
    return sorted((t for t in tiles if t.resource is not None), key=lambda t: t.id)


def node_pips(catan_map, node: int) -> int:
    return sum(pips(t.number) for t in node_tiles(catan_map, node))


def node_port(catan_map, node: int) -> str | None:
    for resource, nodes in catan_map.port_nodes.items():
        if node in nodes:
            return "3:1" if resource is None else f"2:1 {resource.lower()}"
    return None


def node_summary(catan_map, node: int, tile_ids: bool = False, pip_total: bool = True) -> str:
    """e.g. 'wheat 6, ore 8, brick 3 (12 pips), port 3:1'; with tile_ids 'A wheat 6, E ore 8, ...'; without the
    pip total 'wheat 6, ore 8, brick 3, port 3:1'."""
    tiles = node_tiles(catan_map, node)
    parts = ", ".join((f"{tile_name(t)} " if tile_ids else "") + tile_label(t) for t in tiles)
    text = parts or "no production"
    if pip_total:
        text += f" ({node_pips(catan_map, node)} pips)"
    port = node_port(catan_map, node)
    return text + (f", port {port}" if port else "")


def edge(a: int, b: int) -> tuple[int, int]:
    """Road segments are named with the smaller spot first."""
    return (a, b) if a < b else (b, a)
