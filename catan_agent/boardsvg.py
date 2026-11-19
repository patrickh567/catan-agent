"""Draw a Catanatron board as SVG: tiles, numbers, ports, robber, roads and buildings.

Catanatron places tiles on cube coordinates and names each tile's corners (spots) by direction,
so pointy-top hexes line up exactly. The SVG only ever contains game data (numbers, resource and
color names, action ids and their descriptions), never model-written text, so the viewer can insert
it without sanitizing.

Optional overlays: `choices` (a person's legal moves, clickable) and `marks` from a chat partner:
spots, roads and tiles it points at, the numbered ghost pieces of a proposal for the person's seat
(filled in the person's color), and the partner's own plans (outlined in the partner's color, with
its initial). Marks carry only ids validated by our own code.
"""

from __future__ import annotations

import math
from html import escape

from catanatron.models.enums import CITY, ActionType, NodeRef
from catanatron.models.map import PORT_DIRECTION_TO_NODEREFS
from catanatron.models.tiles import Port, Water

from .actions import parse_id
from .boardart import RESOURCE_FILL, defs
from .boardinfo import edge, pips, tile_label, tile_name

SIZE = 52  # hex corner radius in SVG units
W = math.sqrt(3) * SIZE  # hex width
CORNERS = [NodeRef.NORTH, NodeRef.NORTHEAST, NodeRef.SOUTHEAST, NodeRef.SOUTH, NodeRef.SOUTHWEST, NodeRef.NORTHWEST]
NODE_OFFSETS = {
    NodeRef.NORTH: (0, -SIZE), NodeRef.NORTHEAST: (W / 2, -SIZE / 2), NodeRef.SOUTHEAST: (W / 2, SIZE / 2),
    NodeRef.SOUTH: (0, SIZE), NodeRef.SOUTHWEST: (-W / 2, SIZE / 2), NodeRef.NORTHWEST: (-W / 2, -SIZE / 2),
}
PLAYER_FILL = {"RED": "#e53935", "BLUE": "#1e88e5", "WHITE": "#f4f4f4", "ORANGE": "#fb8c00"}
HIGHLIGHT = "#fff59d"
CHOICE = "#e879f9"  # a person's possible moves
PICK_EVENT = "cv_pick"  # sent with the action id when a person clicks one of their moves on the board
FONT = 'font-family="Inter, Segoe UI, system-ui, sans-serif"'
SERIF = 'font-family="Georgia, Cambria, \'Times New Roman\', serif"'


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


def _choice_marks(catan_map, positions, choices: dict) -> list[str]:
    """A person's moves on the board: spots, road segments and robber tiles. Clicking one sends
    PICK_EVENT with its action id. A tile where the robber could rob more than one player is outlined
    only; the buttons pick whom to rob."""
    out, robber = [], {}

    def mark(aid, text, shape) -> str:
        return (f'<g class="choice" onclick="emitEvent(\'{PICK_EVENT}\', \'{aid}\')">'
                f"<title>{escape(aid)}: {escape(text)}</title>{shape}</g>")
    for aid, text in choices.items():
        kind, arg = parse_id(aid)
        if kind in ("settlement", "city"):
            x, y = positions[arg]
            out.append(mark(aid, text, f'<circle cx="{_f(x)}" cy="{_f(y)}" r="12" fill="{CHOICE}" fill-opacity="0.35" '
                                       f'stroke="{CHOICE}" stroke-width="2.5"/>'))
        elif kind == "road":
            (x1, y1), (x2, y2) = positions[arg[0]], positions[arg[1]]
            x1, y1, x2, y2 = x1 + 0.2 * (x2 - x1), y1 + 0.2 * (y2 - y1), x2 - 0.2 * (x2 - x1), y2 - 0.2 * (y2 - y1)
            out.append(mark(aid, text, f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke="{CHOICE}" '
                                       f'stroke-width="11" stroke-opacity="0.55" stroke-linecap="round"/>'))
        elif kind == "robber":
            robber.setdefault(arg[0], []).append((aid, text))
    coordinates = {tile.id: coordinate for coordinate, tile in catan_map.land_tiles.items()}
    for tile_id, options in sorted(robber.items()):
        cx, cy = center(coordinates[tile_id])
        hexagon = f'points="{_hexagon(cx, cy, 0.86)}" stroke="{CHOICE}" stroke-width="3.5"'
        if len(options) == 1:
            out.append(mark(*options[0], f'<polygon {hexagon} fill="{CHOICE}" fill-opacity="0.18"/>'))
        else:
            out.append(f'<polygon class="choice-several" {hexagon} fill="none" stroke-dasharray="7 5">'
                       f"<title>tile {tile_name(tile_id)}: pick whom to rob with the buttons</title></polygon>")
    return out


MARK_COLOR = {"suggest": "#22d3ee", "proposal": "#a3e635", "warn": "#f87171", "selected": "#ffffff"}
# proposal: lime, unlike every seat color (red, blue, white, orange), so a proposal for the person
# never looks like a piece. "mine" marks use the partner's own seat color instead.


def _badge(x, y, label, color) -> str:
    return (f'<g class="mark-badge"><circle cx="{_f(x)}" cy="{_f(y)}" r="7.5" fill="{color}" stroke="#111" '
            f'stroke-width="1.2"/><text x="{_f(x)}" y="{_f(y + 3.2)}" text-anchor="middle" font-size="9.5" '
            f'font-weight="800" {FONT} fill="#111">{escape(str(label))}</text></g>')


def _marks_svg(catan_map, positions, marks, me, mate) -> list[str]:
    """Chat partner overlays. Each mark: {"kind": "spot"|"road"|"tile"|"settlement"|"city", "id": ...,
    "style": "suggest"|"proposal"|"warn"|"selected"|"mine", "label": short text or ""}.
    A proposal's settlement/city/road is a ghost piece filled in `me` (the person's color), with a lime
    outline and its step number. A "mine" mark is the partner's own plan: an outline-only ghost in
    `mate`'s color, badged with its initial, never a step number."""
    tiles_by_id = {t.id: (coord, t) for coord, t in catan_map.land_tiles.items()}
    ghost = PLAYER_FILL.get(me.value, "#fff") if me is not None else "#fff"
    mate_fill = PLAYER_FILL.get(mate.value, "#fff") if mate is not None else "#fff"
    out, badges = [], []
    for mark in marks or []:
        kind, ident, style = mark.get("kind"), mark.get("id"), mark.get("style")
        mine = style == "mine"
        color = mate_fill if mine else MARK_COLOR.get(style, MARK_COLOR["suggest"])
        label = (mate.value[0] if mate is not None else "P") if mine else mark.get("label", "")
        css = "mark mine" if mine else "mark"
        if kind == "tile" and ident in tiles_by_id:
            cx, cy = center(tiles_by_id[ident][0])
            out.append(f'<polygon class="{css}" points="{_hexagon(cx, cy, 0.86)}" fill="{color}" fill-opacity="0.16" '
                       f'stroke="{color}" stroke-width="4" stroke-dasharray="9 5"/>')
            if label:
                badges.append(_badge(cx + 22, cy - 22, label, color))
        elif kind == "road" and isinstance(ident, (tuple, list)) and len(ident) == 2 \
                and all(n in positions for n in ident):
            (x1, y1), (x2, y2) = positions[ident[0]], positions[ident[1]]
            line = f'x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke-linecap="round"'
            if mine:
                out.append(f'<g class="{css}"><line {line} stroke="{color}" stroke-width="7" opacity="0.9" '
                           f'stroke-dasharray="3 6"/></g>')
            else:
                out.append(f'<g class="{css}"><line {line} stroke="{color}" stroke-width="15" opacity="0.35"/>'
                           + (f'<line class="ghost" {line} stroke="{ghost}" stroke-width="6" opacity="0.8" '
                              f'stroke-dasharray="7 5"/>' if style == "proposal" else "")
                           + "</g>")
            if label:
                badges.append(_badge((x1 + x2) / 2, (y1 + y2) / 2, label, color))
        elif kind in ("spot", "settlement", "city") and ident in positions:
            x, y = positions[ident]
            if not mine:
                out.append(f'<circle class="{css}" cx="{_f(x)}" cy="{_f(y)}" r="15" fill="{color}" fill-opacity="0.22" '
                           f'stroke="{color}" stroke-width="3"><animate attributeName="r" values="13;18;13" dur="1.8s" '
                           f'repeatCount="indefinite"/></circle>')
            if kind in ("settlement", "city") or mine:
                shape = CITY_SHAPE if kind == "city" else SETTLEMENT_SHAPE
                fill = 'fill="none"' if mine else f'fill="{ghost}" fill-opacity="0.55"'
                out.append(f'<polygon class="{css} ghost" points="{_polygon(shape, x, y)}" {fill} '
                           f'stroke="{color}" stroke-width="2" stroke-dasharray="3 2"/>')
            if label:
                badges.append(_badge(x + 13, y - 13, label, color))
    return out + badges


def render_board(game, highlight=None, show_ids: bool = True, choices: dict | None = None, marks=None,
                 me=None, mate=None) -> str:
    """The board as an SVG string. `highlight` is the last Action, drawn with a glow. `choices` maps a
    person's legal action ids to descriptions: the spots, roads and robber tiles among them are drawn on
    top, and can be clicked. `marks` are a chat partner's overlays (see _marks_svg); `me` is the person's
    color and `mate` the partner's."""
    board = game.state.board
    catan_map = board.map
    positions = node_positions(catan_map)
    xs = [center(c)[0] for c in catan_map.tiles]
    ys = [center(c)[1] for c in catan_map.tiles]
    left, top = min(xs) - W / 2 - 6, min(ys) - SIZE - 6
    width, height = max(xs) - min(xs) + W + 12, max(ys) - min(ys) + 2 * SIZE + 12

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{_f(left)} {_f(top)} {_f(width)} {_f(height)}" '
           f'class="catan-board" role="img" aria-label="Catan board">', defs(_hexagon(0, 0, 0.97))]
    out.append(f'<rect x="{_f(left)}" y="{_f(top)}" width="{_f(width)}" height="{_f(height)}" rx="18" fill="#1b5688"/>')

    # Sea ring, then land: each tile is its terrain scene, with paper grain over all of it.
    for coordinate, tile in catan_map.tiles.items():
        if isinstance(tile, (Water, Port)):
            cx, cy = center(coordinate)
            flip = " scale(-1 1)" if (coordinate[0] + coordinate[2]) % 2 else ""
            out.append(f'<polygon class="water" points="{_hexagon(cx, cy, 1.0)}" fill="#2a6fae" '
                       f'stroke="#235f97" stroke-width="1.5"/>'
                       f'<use href="#a-waves" transform="translate({_f(cx)} {_f(cy)}){flip}"/>')
    robber_tile = catan_map.land_tiles[board.robber_coordinate]
    hexagon = _hexagon(0, 0, 0.97)
    out.append('<g class="land" filter="url(#grain)">')
    for coordinate, tile in catan_map.land_tiles.items():
        cx, cy = center(coordinate)
        flip = ' transform="scale(-1 1)"' if tile.id % 2 else ""
        out.append(f'<g transform="translate({_f(cx)} {_f(cy)})"><title>tile {tile_name(tile)}: {tile_label(tile)}'
                   f'</title><polygon class="tile" points="{hexagon}" fill="url(#g-{tile.resource})" '
                   f'stroke="#f2e4bd" stroke-width="2.4" stroke-linejoin="round"/>'
                   f'<use href="#s-{tile.resource}"{flip}/>'
                   + (f'<polygon points="{hexagon}" fill="#000" opacity="0.28"/>' if tile is robber_tile else "")
                   + "</g>")
    out.append("</g>")
    for coordinate, tile in catan_map.land_tiles.items():
        cx, cy = center(coordinate)
        if tile.number:
            dots = pips(tile.number)
            ink = "#c62828" if tile.number in (6, 8) else "#2b2116"
            size = 14 + dots  # likelier numbers are printed bigger, as on the real tokens
            out.append(f'<g class="token"><circle cx="{_f(cx)}" cy="{_f(cy)}" r="17.5" fill="url(#g-token)" '
                       f'stroke="#7a6238" stroke-width="1.3" filter="url(#shadow)"/>'
                       f'<circle cx="{_f(cx)}" cy="{_f(cy)}" r="15.2" fill="none" stroke="#c9b27e" stroke-width="0.7"/>'
                       f'<text x="{_f(cx)}" y="{_f(cy - 2 + 0.35 * size)}" text-anchor="middle" font-size="{size}" '
                       f'font-weight="700" {SERIF} fill="{ink}">{tile.number}</text>')
            for i in range(dots):
                dx = (i - (dots - 1) / 2) * 4
                out.append(f'<circle cx="{_f(cx + dx)}" cy="{_f(cy + 10.5)}" r="1.45" fill="{ink}"/>')
            out.append("</g>")
        if show_ids:
            out.append(f'<g class="tile-tag"><rect x="{_f(cx - 7.5)}" y="{_f(cy - 41.5)}" width="15" height="14" '
                       f'rx="3" fill="#fbf3dc" stroke="#4a3b24" stroke-width="1.1"/><text x="{_f(cx)}" '
                       f'y="{_f(cy - 30.4)}" text-anchor="middle" font-size="11.5" font-weight="700" {SERIF} '
                       f'fill="#3b2f1e">{tile_name(tile)}</text></g>')

    # Harbors: a marker on the water with wooden piers to its two spots.
    for coordinate, tile in catan_map.tiles.items():
        if not isinstance(tile, Port):
            continue
        cx, cy = center(coordinate)
        a, b = (positions[tile.nodes[ref]] for ref in PORT_DIRECTION_TO_NODEREFS[tile.direction])
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        px, py = cx + 0.3 * (mx - cx), cy + 0.3 * (my - cy)
        for x, y in (a, b):
            line = f'x1="{_f(px)}" y1="{_f(py)}" x2="{_f(x)}" y2="{_f(y)}" stroke-linecap="round"'
            out.append(f'<line {line} stroke="#5a3d1f" stroke-width="5"/>'
                       f'<line {line} stroke="#c49a62" stroke-width="3" stroke-dasharray="2.5 1.5"/>')
        ring = RESOURCE_FILL[tile.resource] if tile.resource else "#5b4a2f"
        out.append(f'<g class="port"><title>harbor: trade {"2 " + tile.resource.lower() if tile.resource else "3 of a kind"}'
                   f' for 1</title><circle cx="{_f(px)}" cy="{_f(py)}" r="15.5" fill="url(#g-token)" stroke="{ring}" '
                   f'stroke-width="3.5" filter="url(#shadow)"/>')
        if tile.resource:
            out.append(f'<use href="#i-{tile.resource}" transform="translate({_f(px)} {_f(py - 4)}) scale(0.6)"/>'
                       f'<text x="{_f(px)}" y="{_f(py + 11)}" text-anchor="middle" font-size="8.5" font-weight="700" '
                       f'{FONT} fill="#2b2116">2:1</text>')
        else:
            out.append(f'<text x="{_f(px)}" y="{_f(py - 0.5)}" text-anchor="middle" font-size="12" font-weight="700" '
                       f'{SERIF} fill="#2b2116">?</text><text x="{_f(px)}" y="{_f(py + 10)}" text-anchor="middle" '
                       f'font-size="8.5" font-weight="700" {FONT} fill="#2b2116">3:1</text>')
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
    rx -= 25 if robber_tile.number else 0
    out.append(f'<g class="robber" filter="url(#shadow)" transform="translate({_f(rx)} {_f(ry + 1)})">'
               f'<title>robber on tile {tile_name(robber_tile)}</title>'
               '<path d="M-8.5,12 L8.5,12 Q8.5,6 4,4 Q6.5,-1.5 3,-5 A5.6,5.6 0 1 0 -3,-5 Q-6.5,-1.5 -4,4 '
               'Q-8.5,6 -8.5,12 Z" fill="url(#g-robber)" stroke="#111" stroke-width="1.1" stroke-linejoin="round"/>'
               '<ellipse cx="-2" cy="-11.5" rx="1.5" ry="2.2" fill="#fff" opacity="0.35"/></g>')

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
    out += _marks_svg(catan_map, positions, marks, me, mate)
    if choices:
        out += _choice_marks(catan_map, positions, choices)
    out.append("</svg>")
    return "".join(out)
