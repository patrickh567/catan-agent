"""Play Catan with an AI partner: python -m catan_agent.play [--teams] [--offline], then open http://127.0.0.1:8503

A shortcut into the viewer (viewer.py) with you in seat 1 and the chat on, the game already running.
With --teams it's 2 vs 2: an Agent (LLM) plays your partner seat (seat 3), and the chat is with that
teammate, which plays its own seat, keeps the team plan with you, trades with you, and sets up moves for
your seat that are played only when you press Confirm. Without --teams you play against three bots, with
a coach on your side in the chat. --offline uses the free offline stand-ins for the chat and the agent.
Setup in the page changes any of this.
"""

from __future__ import annotations

import argparse

from nicegui import app

from . import viewer
from .table import HUMAN, OFFLINE_CHAT, Table


def preset(table: Table, teams: bool = False, offline: bool = False) -> None:
    """You in seat 1 with the chat on; with `teams`, 2 vs 2 with an agent in your partner seat."""
    you = table.seats[0]
    you.kind = HUMAN
    table.teams = teams
    if teams:
        mate = next(c for c in table.team(you.color) if c != you.color)
        next(s for s in table.seats if s.color == mate).kind = \
            "Agent (offline stand-in)" if offline else "Agent (LLM)"
    table.chat_kind = OFFLINE_CHAT if offline else "LLM"
    table.new_game()


def run(host: str = "127.0.0.1", port: int = 8503, show: bool = False, teams: bool = False,
        offline: bool = False) -> None:
    preset(viewer.table, teams, offline)
    app.on_startup(viewer.table.start)
    viewer.run(host, port, show)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play Catan with an AI partner in the browser.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8503)
    parser.add_argument("--open", action="store_true", help="open a browser tab")
    parser.add_argument("--teams", action="store_true", help="2 vs 2, with an agent as your teammate")
    parser.add_argument("--offline", action="store_true", help="the free offline stand-ins for the chat and agent")
    args = parser.parse_args()
    run(args.host, args.port, args.open, args.teams, args.offline)
