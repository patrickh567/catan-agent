"""Draw the board for the why-agent slide (slides/why-agent.html): the position in why-agent-position.json.gz
(seed 10, turn 70; see why_agent_runs.py), where Red asks White for a settlement this turn. Two images: the
position, then White's Confirm card from the run the slide quotes, as the app draws it (lime ghosts numbered by
step: 3 = road 5-16, 4 = settlement 16), with Blue's one road to spot 16 (dashed blue). Prints the facts the slide
should match. No API calls.

    python presentation/why_agent_board.py
"""
import gzip
import json
import re
import sys
from pathlib import Path

from catanatron import Color
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.serialization import state_from_json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from catan_agent.boardinfo import node_summary  # noqa: E402
from catan_agent.boardsvg import PLAYER_FILL, node_positions, render_board  # noqa: E402
from catan_agent.partner import proposal_marks  # noqa: E402
from demo_board import for_slide  # noqa: E402

POSITION = HERE / "why-agent-position.json.gz"
OUT, OUT_AFTER = HERE / "slides" / "why-agent-board.svg", HERE / "slides" / "why-agent-board-after.svg"
STEPS = ["trade:4wood>wheat", "offer:1ore>1brick", "road@5-16", "settlement@16"]  # agent run 2, Nov 22 13:32
SPOT = 16
ZOOM, CENTER = 1.5, (-55, -25)
RESOURCES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")


def main() -> None:
    with gzip.open(POSITION, "rt", encoding="utf-8") as f:
        scene = json.load(f)
    state = scene["state"]
    game = state_from_json(state, [WeightedRandomPlayer(Color[c]) for c in state["colors"]])
    board = game.state.board

    blue_roads = [e for e in board.buildable_edges(Color.BLUE) if SPOT in e]
    positions = node_positions(board.map)
    extra = "".join(ghost_road(positions, r, PLAYER_FILL["BLUE"]) for r in blue_roads)
    for path, marks, under in ((OUT, [], ""), (OUT_AFTER, proposal_marks(STEPS), extra)):
        svg = render_board(game, show_ids=False, marks=marks, me=Color.RED, mate=Color.WHITE)
        if under:
            first = svg.rfind("<", 0, svg.find('class="mark'))
            svg = svg[:first] + under + svg[first:]  # under White's marks
        path.write_text(zoom(for_slide(svg)), encoding="utf-8")

    print(scene["title"])
    for color in (Color.RED, Color.WHITE):
        i = game.state.color_to_index[color]
        print(f"{color.value} hand:", {r.lower(): game.state.player_state[f"P{i}_{r}_IN_HAND"] for r in RESOURCES},
              "VP", game.state.player_state[f"P{i}_VICTORY_POINTS"])
    print(f"spot {SPOT}: {node_summary(board.map, SPOT, tile_ids=True)}")
    print("Blue's roads to it:", blue_roads)
    print(f"Wrote {OUT} and {OUT_AFTER}")


def zoom(svg: str) -> str:
    """Closer in, on Red's side of the board (spot 16 is at -90, -52), so the marks read on a slide."""
    box = re.search(r'viewBox="([^"]+)"', svg)
    _, _, w, h = (float(v) for v in box.group(1).split())
    w, h = w / ZOOM, h / ZOOM
    return svg.replace(box.group(0), f'viewBox="{CENTER[0] - w / 2:.1f} {CENTER[1] - h / 2:.1f} {w:.1f} {h:.1f}"', 1)


def ghost_road(positions, road, color) -> str:
    """A road not built yet: dashed, in its player's color, outlined so it shows on any tile."""
    (x1, y1), (x2, y2) = positions[road[0]], positions[road[1]]
    line = f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke-linecap="round"'
    return (f'<g class="slide-road"><line {line} stroke="#111" stroke-width="10" opacity="0.6"/>'
            f'<line {line} stroke="{color}" stroke-width="6" stroke-dasharray="8 5"/></g>')


if __name__ == "__main__":
    main()
