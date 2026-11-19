"""The viewer page itself, driven by NiceGUI's simulated user (no browser): a person and an offline
agent partner. The person suggests a change to the team plan, moves by clicking the board and a button,
and sees the partner adopt the suggestion and later change its own part of the plan while the game runs."""

import asyncio
import sys

from catanatron import Color
from nicegui import ui
from nicegui.testing import UserInteraction, user_simulation

from catan_agent import viewer
from catan_agent.boardinfo import node_pips
from catan_agent.table import HUMAN, Seat, Table

from test_people import simple_policy

RED, BLUE, WHITE, ORANGE = Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE
SUGGESTION = "Red: longest road; White: cities"


async def wait_for(condition, seconds: float = 30):
    for _ in range(int(seconds / 0.05)):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("timed out")


async def scenario(table: Table) -> None:
    async with user_simulation(root=viewer.main) as user:
        await user.open("/")
        await user.should_see("YOUR MOVE · RED", retries=30)
        await user.should_see("No plan yet. Suggest a change", retries=30)
        await user.should_not_see(kind=ui.button, content="Edit")  # with an LLM partner, a person suggests

        # The person suggests a change: the plan stays as it is until the partner answers
        user.find(kind=ui.button, content="Suggest a change").click()
        await user.should_see(kind=ui.textarea, retries=30)
        user.find(kind=ui.textarea, content="Your suggestion for White").type(SUGGESTION)
        user.find(kind=ui.button, content="Send suggestion").click()
        await user.should_see("Waiting for White's next decision", retries=30)
        saved = table.people[RED].saved
        assert saved is table.llm[WHITE].saved and saved.changes == 0
        assert [(s["text"], s["status"]) for s in saved.suggestions] == [(SUGGESTION, "pending")]

        # A settlement by clicking the board, then its road with a button
        spots = [a for a in table.person_choices() if a.startswith("settlement@")]
        best = max(spots, key=lambda a: node_pips(table.view.state.board.map, int(a.split("@")[1])))
        UserInteraction(user, [user.client.layout], None).trigger(viewer.PICK_EVENT, best)
        await user.should_see("Place the road next to the settlement", retries=30)
        road = next(a for a in table.person_choices() if a.startswith("road@"))
        user.find(kind=ui.button, content="–".join(road.split("@")[1].split("-"))).click()
        await wait_for(lambda: not table.waiting_for_person())
        assert [r.action.color for r in table.view.state.action_records] == [RED, RED]

        # Play: at its next decision WHITE answers (the offline stand-in adopts it as the strategy)
        user.find(kind=ui.button, content="Play").click()
        await wait_for(lambda: saved.suggestions[0]["status"] != "pending")
        await user.should_see("White adopted it on turn", retries=30)
        assert saved.fields["strategy"] == SUGGESTION and saved.history[0]["by"] == WHITE
        assert any(m.startswith("White adopted your suggestion") for m in user.notify.messages)
        await wait_for(table.waiting_for_person)
        await user.should_see("Place your second settlement", retries=30)

        def person_plays() -> bool:  # until WHITE writes its own part of the plan
            if table.waiting_for_person():
                table.person_move(RED, simple_policy(list(table.person_choices())))
            return bool(saved.fields["next:WHITE"])

        await wait_for(person_plays)
        table.pause()
        await user.should_see(f"Change {saved.changes}: White, turn {saved.turn}", retries=30)
        assert "White updated the team plan" in user.notify.messages
        with user.client:
            next(iter(user.find(kind=ui.expansion).elements)).value = True  # open the history
        await user.should_see(f"#1 · White · turn {saved.history[0]['turn']}", retries=30)
        await user.should_see(f"Strategy: {SUGGESTION}", retries=30)
        await user.should_see("White · next: WHITE builds", retries=30)
        await asyncio.sleep(0.1)  # let the paused loop finish


def test_a_person_suggests_and_plays_in_the_page(monkeypatch):
    table = Table()
    table.seats = [Seat(RED, HUMAN), Seat(BLUE, "Random bot"), Seat(WHITE, "Agent (offline stand-in)"),
                   Seat(ORANGE, "Random bot")]
    table.seed, table.teams, table.delay, table.max_turns = 5, True, 0, 150
    table.new_game()
    monkeypatch.setattr(viewer, "table", table)
    modules = dict(sys.modules)  # NiceGUI's reset after a simulation unloads the page's modules
    try:
        asyncio.run(scenario(table))
    finally:
        sys.modules.update(modules)


def board_svg(user) -> str:
    with user.client:
        return next(e for e in user.find(kind=ui.html).elements if "cv-board" in e.classes).content


async def chat_scenario(table: Table) -> None:
    chat = table.chat
    mate = next(c for c in table.team(RED) if c != RED)
    mate_name = mate.value.title()
    async with user_simulation(root=viewer.main) as user:
        await user.open("/")
        await user.should_see("YOUR MOVE · RED", retries=30)
        await user.should_see(f"{mate_name} · your partner", retries=30)
        await user.should_see(f"{mate_name} sees your cards", retries=30)
        await user.should_see(f"{mate_name} updates it from your chat", retries=30)
        await user.should_not_see(kind=ui.button, content="Suggest a change")  # the chat replaces suggestions

        # Asked to, the teammate proposes moves for the person's seat: drawn as numbered pieces, not played
        user.find(kind=ui.button, content="Set up my moves for this turn").click()
        await wait_for(lambda: chat.proposal is not None and not chat.thinking)
        await user.should_see("PROPOSED MOVES #1", retries=30)
        await user.should_see("For your seat (Red)", retries=30)
        await user.should_see("proposed for your seat (Red), played only when you press Confirm", retries=30)
        assert "mark ghost" in board_svg(user) and not table.view.state.action_records
        assert table.people[RED].saved.history[-1]["via"] == "chat"
        await user.should_see("from your chat", retries=30)

        user.find(kind=ui.button, content="Confirm").click()
        await wait_for(lambda: chat.proposal.status == "played")
        await user.should_see("Played", retries=30)
        assert [r.action.color for r in table.view.state.action_records] == [RED]
        assert "mark ghost" not in board_svg(user)

        # A typed message, answered right away
        user.find(kind=ui.input).type("What are you building next?").trigger("keydown.enter")
        await wait_for(lambda: sum(e["role"] == "you" for e in chat.feed) == 2 and not chat.thinking)
        await user.should_see("What are you building next?", retries=30)
        assert chat.feed[-1]["role"] == "partner"


def test_a_person_chats_with_their_teammate_in_the_page(monkeypatch):
    table = Table()
    table.seats = [Seat(RED, HUMAN), Seat(BLUE, "Random bot"), Seat(WHITE, "Agent (offline stand-in)"),
                   Seat(ORANGE, "Random bot")]
    table.seed, table.teams, table.delay, table.max_turns = 5, True, 0, 150
    table.chat_kind, table.check_ins = "Offline stand-in (free)", False
    table.new_game()
    mate = next(c for c in table.team(RED) if c != RED)
    assert table.chat.mate == mate == table.people[RED].partner and table.labels[mate].startswith("Agent")
    monkeypatch.setattr(viewer, "table", table)
    modules = dict(sys.modules)
    try:
        asyncio.run(chat_scenario(table))
    finally:
        sys.modules.update(modules)
