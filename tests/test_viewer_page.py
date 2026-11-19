"""The viewer page itself, driven by NiceGUI's simulated user (no browser): a person and an offline
agent partner. With the chat off, the person suggests a change to the team plan, moves by clicking the
board and a button, and sees the partner adopt the suggestion and later change its own part of the plan
while the game runs. With the chat on (the default), they chat with the partner instead, open the plan
headline and switch card sharing. A person on their turn sees their development cards and plays one."""

import asyncio
import sys

from catanatron import Color
from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import ActionPrompt
from catanatron.state_functions import player_has_rolled, player_key
from nicegui import ui
from nicegui.testing import UserInteraction, user_simulation

from catan_agent import viewer
from catan_agent.boardinfo import node_pips
from catan_agent.table import HUMAN, OFFLINE_CHAT, Seat, Table

from test_people import drive, simple_policy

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
    table.chat_kind = "Off"  # suggestions are how a person reaches an LLM partner without the chat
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


def headline_text(user) -> str:
    with user.client:
        return next(e for e in user.find(kind=ui.label).elements if "cv-headline-text" in e.classes).text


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
        assert not next(iter(user.find(kind=ui.switch, content="Show hidden cards").elements)).value
        assert headline_text(user) == "No plan yet"

        # Teammates are listed together, by team, and Setup groups the seats the same way, with the chat kept on
        await user.should_see("Red + White · play 1st & 3rd", retries=30)
        await user.should_see("Blue + Orange · play 2nd & 4th", retries=30)
        user.find(kind=ui.button, content="Setup").click()
        await user.should_see("Turns go Red, Blue, White, Orange", retries=30)
        await user.should_see("I see my teammate's cards", retries=30)
        chat_switch = next(iter(user.find(kind=ui.switch, content="Chat with a partner").elements))
        assert chat_switch.value and not chat_switch.enabled
        user.find(kind=ui.switch, content="2 vs 2 teams").click()
        await user.should_not_see("Turns go Red, Blue, White, Orange", retries=30)
        await user.should_not_see("I see my teammate's cards", retries=30)  # card sharing is for teammates
        assert chat_switch.enabled  # a coach outside 2 vs 2 can be turned off
        user.find(kind=ui.button, content="Cancel").click()

        # Asked to, the teammate proposes moves for the person's seat: drawn as numbered pieces, not played
        user.find(kind=ui.button, content="Set up my moves for this turn").click()
        await wait_for(lambda: chat.proposal is not None and not chat.thinking)
        await user.should_see("PROPOSED MOVES #1", retries=30)
        await user.should_see("For your seat (Red)", retries=30)
        await user.should_see("proposed for your seat (Red), played only when you press Confirm", retries=30)
        await user.should_see("Drawn on the board as numbered pieces", retries=30)  # on the main board, not the chat
        with user.client:
            assert not any("cv-mini" in e.classes for e in user.find(kind=ui.html).elements)
        assert "mark ghost" in board_svg(user) and not table.view.state.action_records
        assert table.people[RED].saved.history[-1]["via"] == "chat"
        await user.should_see("from your chat", retries=30)
        await wait_for(lambda: headline_text(user) == viewer.plan_summary(chat)[0] != "No plan yet")
        assert len(headline_text(user).removesuffix("…").split()) <= viewer.HEADLINE_WORDS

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

        # The plan headline opens to the whole plan, with a button to ask about it
        with user.client:
            next(e for e in user.find(kind=ui.expansion).elements if "cv-headline" in e.classes).value = True
        user.find(kind=ui.button, content="Ask about the plan").click()
        await wait_for(lambda: any(e["text"] == viewer.ASK_PLAN for e in chat.feed) and not chat.thinking)

        # Hiding the person's cards from the teammate mid-game: it only advises, and the chat says so
        user.find(kind=ui.switch, content=f"{mate_name} sees my cards").click()
        await wait_for(lambda: chat.agent.advises_only)
        await user.should_see(f"cards hidden from {mate_name}", retries=30)
        await user.should_see("Card sharing changed", retries=30)
        await user.should_not_see(kind=ui.button, content="Set up my moves for this turn", retries=30)
        user.find(kind=ui.switch, content=f"I see {mate_name}'s cards").click()
        await user.should_see("you see its cards", retries=30)
        assert table.see_partner_hand and chat.agent.person_sees_partner
        # Asked to make the move with its cards hidden, the teammate says so, with a button that shares them
        user.find(kind=ui.input).type("do it for me").trigger("keydown.enter")

        def answer():
            asked = [k for k, e in enumerate(chat.feed) if e["role"] == "you" and e["text"] == "do it for me"]
            return next((e for e in chat.feed[asked[-1] + 1:] if e["role"] == "partner"), None) if asked else None

        await wait_for(lambda: answer() is not None and not chat.thinking)
        assert answer()["ask_share"] and "proposal" not in answer()
        await user.should_see(kind=ui.button, content=f"Let {mate_name} see my cards", retries=30)
        user.find(kind=ui.button, content=f"Let {mate_name} see my cards").click()
        await wait_for(lambda: not chat.agent.advises_only)
        await user.should_not_see(kind=ui.button, content=f"Let {mate_name} see my cards", retries=30)
        await user.should_see(kind=ui.button, content="Set up my moves for this turn", retries=30)
        assert next(iter(user.find(kind=ui.switch, content=f"{mate_name} sees my cards").elements)).value

        # Setup keeps a play --offline table offline: its New game doesn't switch the chat to the paid model.
        # Its sharing switches apply to the new game.
        table.pause()
        user.find(kind=ui.button, content="Setup").click()
        await user.should_see("the chat is the free scripted stand-in", retries=30)
        user.find(kind=ui.switch, content="Teammate sees my cards").click()
        new_game = next(e for e in user.find(kind=ui.button, content="New game").elements if not e.props.get("icon"))
        UserInteraction(user, {new_game}, None).click()
        await wait_for(lambda: table.chat is not chat)
        assert table.chat_kind == OFFLINE_CHAT and table.chat_offline() and table.chat.mate == mate
        assert not table.share_hand and table.chat.agent.advises_only
        table.pause()
        await asyncio.sleep(0.1)

def test_a_person_chats_with_their_teammate_in_the_page(monkeypatch):
    table = Table()
    table.seats = [Seat(RED, HUMAN), Seat(BLUE, "Random bot"), Seat(WHITE, "Agent (offline stand-in)"),
                   Seat(ORANGE, "Random bot")]
    table.seed, table.teams, table.delay, table.max_turns = 5, True, 0, 150
    table.chat_kind, table.check_ins = OFFLINE_CHAT, False
    table.new_game()
    mate = next(c for c in table.team(RED) if c != RED)
    assert table.chat.mate == mate == table.people[RED].partner and table.labels[mate].startswith("Agent")
    monkeypatch.setattr(viewer, "table", table)
    modules = dict(sys.modules)
    try:
        asyncio.run(chat_scenario(table))
    finally:
        sys.modules.update(modules)


async def dev_card_scenario(table: Table) -> None:
    async with user_simulation(root=viewer.main) as user:
        await user.open("/")
        await user.should_see("YOUR MOVE · RED", retries=30)
        await user.should_see("Development cards ·", retries=30)
        await user.should_see("Buy a development card", retries=30)
        await user.should_see("1 sheep, 1 wheat, 1 ore · you need", retries=30)  # why it can't be bought
        await user.should_see("bought this turn: you can play it from your next turn", retries=30)
        await user.should_see("Victory point ×1", retries=30)
        assert not next(iter(user.find(kind=ui.button, content="Play knight").elements)).enabled
        user.find(kind=ui.button, content="Play monopoly").click()  # a menu of the resource to take
        ore = next(a for a in table.person_choices() if a.startswith("play_monopoly") and a.lower().endswith("ore"))
        user.find(marker=ore).click()
        await wait_for(lambda: table.view.state.action_records[-1].action.action_type.value == "PLAY_MONOPOLY")
        await user.should_see("you've already played a development card this turn", retries=30)


def test_a_person_sees_their_dev_cards_and_plays_one_in_the_page(monkeypatch):
    table = Table()
    table.seats = [Seat(RED, HUMAN), Seat(BLUE, "Random bot"), Seat(WHITE, "Random bot"), Seat(ORANGE, "Random bot")]
    table.seed, table.delay, table.max_turns, table.chat_kind = 5, 0, 300, "Off"
    table.new_game()

    def reds_turn(t):
        state = t.view.state
        return (t.waiting_for_person() and state.current_prompt == ActionPrompt.PLAY_TURN
                and not state.is_initial_build_phase and player_has_rolled(state, RED))

    drive(table, until=reds_turn)
    state = table.game.state  # a knight bought this turn, a monopoly from before, a victory point; no ore
    key = player_key(state, RED)
    for name, value in {"KNIGHT_IN_HAND": 1, "KNIGHT_OWNED_AT_START": False, "MONOPOLY_IN_HAND": 1,
                        "MONOPOLY_OWNED_AT_START": True, "VICTORY_POINT_IN_HAND": 1, "ORE_IN_HAND": 0,
                        "HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN": False}.items():
        state.player_state[f"{key}_{name}"] = value
    table.game.playable_actions = generate_playable_actions(state)
    table.view = table.game.copy()
    monkeypatch.setattr(viewer, "table", table)
    modules = dict(sys.modules)
    try:
        asyncio.run(dev_card_scenario(table))
    finally:
        sys.modules.update(modules)
