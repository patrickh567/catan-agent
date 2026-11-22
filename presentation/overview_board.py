"""Draw the board for the overview slide (slides/overview.html): the whole board, no marks, from the same real
bot game as the why-agent slide (why-agent-position.json.gz: seed 10, turn 70), so the audience sees tiles,
roads, settlements and cities in play. No API calls.

    python presentation/overview_board.py
"""
import gzip
import json
import sys
from pathlib import Path

from catanatron import Color
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.serialization import state_from_json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from catan_agent.boardsvg import render_board  # noqa: E402
from demo_board import for_slide  # noqa: E402

POSITION = HERE / "why-agent-position.json.gz"
OUT = HERE / "slides" / "overview-board.svg"


def main() -> None:
    with gzip.open(POSITION, "rt", encoding="utf-8") as f:
        state = json.load(f)["state"]
    game = state_from_json(state, [WeightedRandomPlayer(Color[c]) for c in state["colors"]])
    svg = render_board(game, show_ids=False, marks=[], me=Color.RED, mate=Color.WHITE)
    OUT.write_text(for_slide(svg), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
