"""Draw the board for the demo slide (slides/demo.html): a real mid-game position from a seeded bot game, with
the chat's marks as the app draws them: Red's best legal expansion (1 = the road proposed for Red now, cyan = the
spot it opens, to settle once Red can afford it), then also White's own plan (W). Two images, because the slide
shows White's mark only at its last step. Prints the facts the slide's chat text should match. No API calls.

    python presentation/demo_board.py
"""
import os
import re
import subprocess
import sys
from pathlib import Path

from catanatron import Color, Game
from catanatron.players.weighted_random import WeightedRandomPlayer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from catan_agent.boardinfo import edge, node_pips, node_summary  # noqa: E402
from catan_agent.boardsvg import render_board  # noqa: E402

SEED, TURNS = 10, 70
CROP = 40  # board units trimmed off each side of the sea
SLIDES = Path(__file__).resolve().parent / "slides"
OUT, OUT_MATE = SLIDES / "demo-board.svg", SLIDES / "demo-board-mate.svg"  # Red's marks; Red's and White's


def main() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":  # the bots' moves depend on set order, so pin it
        sys.exit(subprocess.run([sys.executable, *sys.argv], env={**os.environ, "PYTHONHASHSEED": "0"}).returncode)
    game = Game([WeightedRandomPlayer(c) for c in (Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE)],
                seed=SEED, vps_to_win=10)
    while game.state.num_turns < TURNS or game.state.current_color() != Color.RED:
        game.play_tick()
    board = game.state.board

    road, spot = best_expansion(board, Color.RED)
    after = board.copy()
    after.build_settlement(Color.RED, spot, initial_build_phase=True)  # so White's spot keeps its distance
    mate_road, mate_spot = best_expansion(after, Color.WHITE)
    marks = [{"kind": "road", "id": list(road), "style": "proposal", "label": "1"},
             {"kind": "settlement", "id": spot, "style": "suggest"}]  # Red can't afford it until next turn
    mate = {"kind": "settlement", "id": mate_spot, "style": "mine"}  # its road's badge would cover this one

    for path, shown in ((OUT, marks), (OUT_MATE, [*marks, mate])):
        svg = render_board(game, show_ids=False, marks=shown, me=Color.RED, mate=Color.WHITE)
        path.write_text(for_slide(svg), encoding="utf-8")
    vps = {c.value: game.state.player_state[f"P{game.state.color_to_index[c]}_VICTORY_POINTS"] for c in game.state.colors}
    print(f"turn {game.state.num_turns}, VP {vps}")
    red = game.state.color_to_index[Color.RED]
    print("Red hand:", {r: game.state.player_state[f"P{red}_{r}_IN_HAND"]
                        for r in ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")})
    print(f"Red: road {road[0]}-{road[1]}, then settlement {spot}: {node_summary(board.map, spot, tile_ids=True)}")
    print(f"White: road {mate_road[0]}-{mate_road[1]}, then settlement {mate_spot}: "
          f"{node_summary(board.map, mate_spot, tile_ids=True)}")
    print(f"Wrote {OUT} and {OUT_MATE}")


def for_slide(svg: str) -> str:
    """Zoom in: trim the outer half of the sea ring (the ports stay), and draw the marks' badges bigger."""
    box = re.search(r'viewBox="([^"]+)"', svg)
    x, y, w, h = (float(v) for v in box.group(1).split())
    svg = svg.replace(box.group(0), f'viewBox="{x + CROP:.1f} {y + CROP:.1f} {w - 2 * CROP:.1f} {h - 2 * CROP:.1f}"', 1)

    def bigger(badge: re.Match) -> str:
        g = badge.group(0)
        cy = float(re.search(r'cy="([-\d.]+)"', g).group(1))
        g = re.sub(r'(<text [^>]*?)y="[-\d.]+"', rf'\g<1>y="{cy + 5:.1f}"', g, count=1)
        return g.replace('r="7.5"', 'r="11"').replace('font-size="9.5"', 'font-size="14"')
    return re.sub(r'<g class="mark-badge">.*?</g>', bigger, svg)


def best_expansion(board, color) -> tuple[tuple[int, int], int]:
    """The road that opens the most productive new settlement spot for `color`, and that spot."""
    have, options = set(board.buildable_node_ids(color)), []
    for road in board.buildable_edges(color):
        after = board.copy()
        after.build_road(color, road)
        options += [(node_pips(board.map, n), edge(*road), n) for n in set(after.buildable_node_ids(color)) - have]
    _, road, spot = max(options)
    return road, spot


if __name__ == "__main__":
    main()
