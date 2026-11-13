"""Draw a Catanatron board as SVG: tiles, numbers, ports, robber, roads and buildings.

Catanatron places tiles on cube coordinates and names each tile's corners (spots) by direction,
so pointy-top hexes line up exactly. The SVG only ever contains game data (numbers, resource and
color names), never model-written text, so the viewer can insert it without sanitizing.
"""

from __future__ import annotations

import math

from catanatron.models.enums import CITY, ActionType, NodeRef
from catanatron.models.map import PORT_DIRECTION_TO_NODEREFS
from catanatron.models.tiles import Port, Water

from .boardinfo import edge, pips

SIZE = 52  # hex corner radius in SVG units
W = math.sqrt(3) * SIZE  # hex width
CORNERS = [NodeRef.NORTH, NodeRef.NORTHEAST, NodeRef.SOUTHEAST, NodeRef.SOUTH, NodeRef.SOUTHWEST, NodeRef.NORTHWEST]
NODE_OFFSETS = {
    NodeRef.NORTH: (0, -SIZE), NodeRef.NORTHEAST: (W / 2, -SIZE / 2), NodeRef.SOUTHEAST: (W / 2, SIZE / 2),
    NodeRef.SOUTH: (0, SIZE), NodeRef.SOUTHWEST: (-W / 2, SIZE / 2), NodeRef.NORTHWEST: (-W / 2, -SIZE / 2),
}
RESOURCE_FILL = {"WOOD": "#2f7a3b", "BRICK": "#b4552d", "SHEEP": "#8cc15a", "WHEAT": "#e3b53c",
                 "ORE": "#7b8794", None: "#d9c79f"}
PLAYER_FILL = {"RED": "#e53935", "BLUE": "#1e88e5", "WHITE": "#f4f4f4", "ORANGE": "#fb8c00"}
HIGHLIGHT = "#fff59d"
FONT = 'font-family="Inter, Segoe UI, system-ui, sans-serif"'


def center(coordinate) -> tuple[float, float]:
    """Pixel center of a tile. Catanatron's EAST is (1,-1,0) and NORTHEAST is (1,0,-1)."""
    x, y, z = coordinate
    return W / 2 * (x - y), 1.5 * SIZE * z


def node_positions(catan_map) -> dict[int, tuple[float, float]]:
    positions = {}
    for coordinate, tile in catan_map.tiles.items():
        cx, cy = center(coordinate)
        for ref, node in tile.nodes.items():
            dx, dy = NODE_OFFSETS[ref]
            positions.setdefault(node, (cx + dx, cy + dy))
    return positions


def _f(value: float) -> str:
    return f"{value:.1f}"


def _hexagon(cx, cy, scale=1.0) -> str:
    return " ".join(f"{_f(cx + scale * NODE_OFFSETS[r][0])},{_f(cy + scale * NODE_OFFSETS[r][1])}" for r in CORNERS)


def _polygon(points, x, y) -> str:
    return " ".join(f"{_f(x + px)},{_f(y + py)}" for px, py in points)


SETTLEMENT_SHAPE = [(-8, 6), (-8, -2), (0, -10), (8, -2), (8, 6)]
CITY_SHAPE = [(-13, 8), (-13, -2), (-6, -9), (1, -2), (13, -2), (13, 8)]


def render_board(game, highlight=None, show_ids: bool = True) -> str:
    """The board as an SVG string. `highlight` is the last Action, drawn with a glow."""
    board = game.state.board
    catan_map = board.map
    positions = node_positions(catan_map)
    xs = [center(c)[0] for c in catan_map.tiles]
    ys = [center(c)[1] for c in catan_map.tiles]
    left, top = min(xs) - W / 2 - 6, min(ys) - SIZE - 6
    width, height = max(xs) - min(xs) + W + 12, max(ys) - min(ys) + 2 * SIZE + 12

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{_f(left)} {_f(top)} {_f(width)} {_f(height)}" '
           f'class="catan-board" role="img" aria-label="Catan board">',
           "<defs>",
           '<filter id="shadow" x="-50%" y="-50%" width="200%" height="200%">'
           '<feDropShadow dx="0" dy="1.5" stdDeviation="1.3" flood-color="#000" flood-opacity="0.6"/></filter>']
    for resource, fill in RESOURCE_FILL.items():
        out.append(f'<radialGradient id="g-{resource}" cx="50%" cy="40%" r="65%">'
                   f'<stop offset="0%" stop-color="{fill}" stop-opacity="0.82"/>'
                   f'<stop offset="100%" stop-color="{fill}"/></radialGradient>')
    out.append("</defs>")
    out.append(f'<rect x="{_f(left)}" y="{_f(top)}" width="{_f(width)}" height="{_f(height)}" rx="18" fill="#123c63"/>')

    # Sea ring, then land.
    for coordinate, tile in catan_map.tiles.items():
        if isinstance(tile, (Water, Port)):
            cx, cy = center(coordinate)
            out.append(f'<polygon class="water" points="{_hexagon(cx, cy, 0.97)}" fill="#1b5a91" '
                       f'stroke="#174d7c" stroke-width="2"/>')
    robber_tile = catan_map.land_tiles[board.robber_coordinate]
    for coordinate, tile in catan_map.land_tiles.items():
        cx, cy = center(coordinate)
        out.append(f'<polygon class="tile" points="{_hexagon(cx, cy, 0.97)}" fill="url(#g-{tile.resource})" '
                   f'stroke="#f3e7c9" stroke-width="3" stroke-linejoin="round"/>')
        if tile.number:
            red = tile.number in (6, 8)
            out.append(f'<circle cx="{_f(cx)}" cy="{_f(cy)}" r="17" fill="#f6efd9" stroke="#5b4a2f" stroke-width="1.2"/>')
            out.append(f'<text x="{_f(cx)}" y="{_f(cy + 3)}" text-anchor="middle" font-size="16" font-weight="700" '
                       f'{FONT} fill="{"#c62828" if red else "#2b2b2b"}">{tile.number}</text>')
            dots = pips(tile.number)
            for i in range(dots):
                dx = (i - (dots - 1) / 2) * 4.2
                out.append(f'<circle cx="{_f(cx + dx)}" cy="{_f(cy + 10)}" r="1.5" '
                           f'fill="{"#c62828" if red else "#2b2b2b"}"/>')
        if show_ids:
            out.append(f'<text x="{_f(cx)}" y="{_f(cy - SIZE * 0.58)}" text-anchor="middle" font-size="10" {FONT} '
                       f'fill="#fffffff0" stroke="#0009" stroke-width="2.4" paint-order="stroke">tile{tile.id}</text>')

    # Ports: a marker on the water tile with piers to its two spots.
    for coordinate, tile in catan_map.tiles.items():
        if not isinstance(tile, Port):
            continue
        cx, cy = center(coordinate)
        a, b = (positions[tile.nodes[ref]] for ref in PORT_DIRECTION_TO_NODEREFS[tile.direction])
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        px, py = cx + 0.3 * (mx - cx), cy + 0.3 * (my - cy)
        for x, y in (a, b):
            out.append(f'<line x1="{_f(px)}" y1="{_f(py)}" x2="{_f(x)}" y2="{_f(y)}" stroke="#e8dcc0" '
                       f'stroke-width="3" stroke-dasharray="4 3" stroke-linecap="round"/>')
        ring = RESOURCE_FILL[tile.resource] if tile.resource else "#5b4a2f"
        label = "3:1" if tile.resource is None else "2:1"
        out.append(f'<g class="port"><circle cx="{_f(px)}" cy="{_f(py)}" r="15" fill="#f6efd9" stroke="{ring}" '
                   f'stroke-width="4"/><text x="{_f(px)}" y="{_f(py + (0 if tile.resource else 4))}" text-anchor="middle" '
                   f'font-size="11" font-weight="700" {FONT} fill="#2b2b2b">{label}</text>')
        if tile.resource:
            out.append(f'<text x="{_f(px)}" y="{_f(py + 10)}" text-anchor="middle" font-size="7.5" {FONT} '
                       f'fill="#2b2b2b">{tile.resource.lower()}</text>')
        out.append("</g>")

    # The last move, highlighted underneath the pieces.
    kind = highlight.action_type if highlight is not None else None
    if kind == ActionType.MOVE_ROBBER:
        hx, hy = center(highlight.value[0])
        out.append(f'<polygon points="{_hexagon(hx, hy, 0.97)}" fill="none" stroke="{HIGHLIGHT}" stroke-width="5"/>')
    elif kind == ActionType.BUILD_ROAD:
        (x1, y1), (x2, y2) = positions[highlight.value[0]], positions[highlight.value[1]]
        out.append(f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke="{HIGHLIGHT}" '
                   f'stroke-width="16" stroke-linecap="round" opacity="0.6"/>')
    elif kind in (ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY):
        x, y = positions[highlight.value]
        out.append(f'<circle cx="{_f(x)}" cy="{_f(y)}" r="19" fill="{HIGHLIGHT}" opacity="0.45"/>')

    if show_ids:
        for node in sorted(catan_map.land_nodes):
            x, y = positions[node]
            out.append(f'<g class="spot-id"><circle cx="{_f(x)}" cy="{_f(y)}" r="8" fill="#0f172acc"/>'
                       f'<text x="{_f(x)}" y="{_f(y + 3)}" text-anchor="middle" font-size="8.5" {FONT} '
                       f'fill="#e2e8f0">{node}</text></g>')

    rx, ry = center(board.robber_coordinate)
    rx -= 24 if robber_tile.number else 0
    out.append(f'<g class="robber" filter="url(#shadow)"><ellipse cx="{_f(rx)}" cy="{_f(ry + 4)}" rx="8" ry="10" '
               f'fill="#1f1f1f" stroke="#d6d6d6" stroke-width="1.2"/><circle cx="{_f(rx)}" cy="{_f(ry - 9)}" r="5.5" '
               f'fill="#1f1f1f" stroke="#d6d6d6" stroke-width="1.2"/></g>')

    roads = {edge(*e): color for e, color in board.roads.items()}
    for (a, b), color in sorted(roads.items()):
        (x1, y1), (x2, y2) = positions[a], positions[b]
        x1, y1, x2, y2 = x1 + 0.18 * (x2 - x1), y1 + 0.18 * (y2 - y1), x2 - 0.18 * (x2 - x1), y2 - 0.18 * (y2 - y1)
        line = f'x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke-linecap="round"'
        out.append(f'<g class="road"><line {line} stroke="#111" stroke-width="9.5"/>'
                   f'<line {line} stroke="{PLAYER_FILL[color.value]}" stroke-width="6"/></g>')

    for node, (color, building) in sorted(board.buildings.items()):
        x, y = positions[node]
        shape = CITY_SHAPE if building == CITY else SETTLEMENT_SHAPE
        out.append(f'<polygon class="building" points="{_polygon(shape, x, y)}" fill="{PLAYER_FILL[color.value]}" '
                   f'stroke="#111" stroke-width="1.6" stroke-linejoin="round" filter="url(#shadow)"/>')
    out.append("</svg>")
    return "".join(out)
