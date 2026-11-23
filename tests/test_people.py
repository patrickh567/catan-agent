"""A person at the viewer's table: the game waits for their moves, steps with no real choice are taken
for them, they can offer their partner trades, and they share the team plan with an LLM partner."""

import asyncio

from catanatron import Color
from catanatron.models.enums import ActionType
from catanatron.state_functions import get_player_freqdeck, player_has_rolled

from catan_agent.actions import action_id
from catan_agent.fake_llm import FakeModel
from catan_agent.table import HUMAN, Seat, Table

RED, BLUE, WHITE, ORANGE = Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE


def person_table(seed=5, teams=True, partner="Agent (offline stand-in)") -> Table:
    """RED is a person; WHITE (opposite) is their partner in 2 vs 2 games."""
    table = Table()
    table.seats = [Seat(RED, HUMAN), Seat(BLUE, "Random bot"), Seat(WHITE, partner), Seat(ORANGE, "Random bot")]
    table.seed, table.delay, table.max_turns, table.teams = seed, 0, 150, teams
    table.chat_kind = "Off"  # these tests reach the partner through suggestions, not the chat
    table.new_game()
    return table


def simple_policy(ids):
    for prefix in ("accept_trade", "roll", "settlement@", "city@", "road@", "robber@", "discard:", "end_turn"):
        options = sorted(a for a in ids if a.startswith(prefix))
        if options:
            return options[0]
    return sorted(ids)[0]


def drive(table, on_choice=None, until=None, limit=20000):
    """Play the table's game: other players' moves through tick(), the person's with simple_policy.
    on_choice(table, color, choices) runs before each of the person's choices; `until(table)` stops early."""

    async def run():
        for _ in range(limit):
            if table.finished or (until and until(table)):
                return
            if table.waiting_for_person():
                color, choices = table.person_to_move(), table.person_choices()
                if on_choice:
                    on_choice(table, color, choices)
                assert table.person_move(color, simple_policy(list(choices))) == ""
            else:
                await table.tick()
        raise AssertionError("the game didn't finish")

    asyncio.run(run())


def test_the_game_waits_for_the_person_and_takes_steps_without_a_choice():
    table = person_table(teams=False, partner="Random bot")
    assert not table.team_plans() and table.people[RED].partner is None

    async def until_waiting():
        table.start()
        while not table.waiting_for_person():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)  # the loop keeps waiting rather than playing for the person
        assert table.running and table.waiting_for_person()
        table.pause()

    asyncio.run(until_waiting())
    assert table.view.state.current_color() == RED and table.view.state.is_initial_build_phase

    seen = []

    def check(table, color, choices):
        assert color == RED and choices
        only_end = list(choices) == ["end_turn"]
        assert len(choices) > 1 or (only_end and table.can_offer(color))  # single moves are played for them
        seen.append(choices)

    drive(table, check)
    assert table.finished and table.error is None
    assert len(seen) > 20
    assert table.person_move(RED, "end_turn") == "It isn't your move."
    rolls = [r for r in table.view.state.action_records if r.action.color == RED and r.action.action_type == ActionType.ROLL]
    assert rolls  # rolled for the person whenever rolling was the only move


def test_a_person_suggests_changes_and_the_agent_answers_them():
    table = person_table()
    person, white = table.people[RED], table.llm[WHITE]
    assert person.saved is white.saved and white.shares_plan and white.partner_is_person
    assert table.team_plans() == [([RED, WHITE], white.saved)]
    assert "RED is a person, not a program" in white.system_prompt and "suggestion_reply" in white.system_prompt
    assert {"partner_next", "partner_needs", "partner_spares", "suggestion_decision", "suggestion_reply"} <= set(
        white.submit_tool["parameters"]["properties"])

    prompts = []

    def capture(meter, **kwargs):
        prompts.append(kwargs["input"][1]["content"])
        return FakeModel()(meter, **kwargs)

    white.responder = capture
    assert table.edit_plan(RED, {"strategy": "mine"}, {"strategy": ""}) == []  # no direct edits with an LLM partner
    assert table.suggest(RED, "   ") == "Write a suggestion first."
    assert table.suggest(RED, "RED goes for longest road; WHITE builds cities") == ""
    assert person.saved.changes == 0  # a suggestion alone doesn't change the plan

    later = []

    def suggest_midgame(table, color, choices):
        turn = table.view.state.num_turns
        if turn >= 20 and not later and "end_turn" in choices:
            later.append(turn + 1)
            assert table.suggest(color, "Rob BLUE's wheat next time") == ""

    drive(table, suggest_midgame)
    assert table.finished and table.error is None
    first = next(p for p in prompts if "Suggestions from RED" in p)
    assert 'Suggestions from RED (your partner, a person) that you haven\'t answered:\n- turn 1: "RED goes for ' \
           'longest road; WHITE builds cities"' in first
    assert later and any(f'- turn {later[0]}: "Rob BLUE\'s wheat next time"' in p for p in prompts)
    suggestions = person.saved.suggestions
    assert [(s["status"], s["answered_by"]) for s in suggestions] == [("adopted", WHITE), ("adopted", WHITE)]
    assert suggestions[0]["reply"] == "Adopted: RED goes for longest road; WHITE builds cities"
    assert any(h["fields"]["strategy"] == "RED goes for longest road; WHITE builds cities" for h in person.saved.history)
    assert all(h["by"] == WHITE for h in person.saved.history)  # only the agent changed the plan


def test_a_suggestion_made_while_the_agent_decides_waits_for_its_next_decision():
    table = person_table(seed=2)
    white = table.llm[WHITE]
    drive(table, until=lambda t: t.view.state.current_color() == WHITE and not t.view.state.is_initial_build_phase)
    game = table.game
    white.messages(game, game.playable_actions, "")  # WHITE starts deciding, before the suggestion
    assert table.suggest(RED, "Build a city on 12") == ""
    legal = {action_id(game, a): a for a in game.playable_actions}
    entry = {"steps": []}
    first = next(iter(legal))
    ids, error = white.accept({"actions": [first], "suggestion_decision": "adopted",
                               "suggestion_reply": "ok", "partner_needs": "2 ore"}, legal, entry, game)
    assert ids == [first] and not error and "suggestion_answer" not in entry
    assert white.saved.suggestions[0]["status"] == "pending"  # WHITE hadn't seen it yet
    assert white.saved.fields["needs:RED"] == "2 ore"  # the agent records the person's part

    user = white.messages(game, game.playable_actions, "")[1]["content"]
    assert '(your partner, a person) that you haven\'t answered:\n- turn' in user and "Build a city on 12" in user
    entry = {"steps": []}
    ids, error = white.accept({"actions": [first], "suggestion_decision": "declined",
                               "suggestion_reply": "Not enough ore yet."}, legal, entry, game)
    assert ids == [first] and not error  # answering doesn't change the submitted list
    answer = white.saved.suggestions[0]
    assert (answer["status"], answer["reply"], answer["answered_by"]) == ("declined", "Not enough ore yet.", WHITE)
    assert entry["suggestion_answer"]["decision"] == "declined"


def test_a_person_offers_their_partner_a_trade():
    table = person_table(seed=1)

    def my_turn(t):
        state = t.view.state
        return (t.waiting_for_person() and state.current_color() == RED and not state.is_initial_build_phase
                and player_has_rolled(state, RED) and "end_turn" in t.person_choices()
                and any(get_player_freqdeck(state, RED)) and any(get_player_freqdeck(state, WHITE)))

    drive(table, until=my_turn)
    state = table.game.state
    mine, theirs = get_player_freqdeck(state, RED), get_player_freqdeck(state, WHITE)
    give_i = next(i for i, n in enumerate(mine) if n)
    get_i = next((i for i, n in enumerate(theirs) if n and i != give_i), None)
    assert get_i is not None, "pick another seed: WHITE only holds what RED would give"
    give, get = [0] * 5, [0] * 5
    give[give_i], get[get_i] = 1, 1

    person, turn = table.people[RED], table.view.state.num_turns
    person.offers[turn] = 2  # as if two offers had been made this turn
    assert table.person_offer(RED, give, get) == "No offers left this turn (at most 2)."
    assert not table.can_offer(RED)
    person.offers[turn] = 0
    assert table.person_offer(RED, give, give) == "You can't give and ask for the same resource."
    assert table.person_offer(RED, [0] * 5, get) == "An offer needs cards on both sides."
    assert table.person_offer(RED, [9] * 5, [0] * 5) == "An offer needs cards on both sides."
    assert table.person_offer(BLUE, give, get) == "It isn't your move."
    assert table.person_offer(RED, give, get) == ""
    drive(table, until=lambda t: t.waiting_for_person())  # the others answer; the confirm is taken by rule
    records = [r.action for r in table.view.state.action_records]
    assert records[-1].action_type == ActionType.CONFIRM_TRADE and records[-1].value[10] == WHITE
    after = get_player_freqdeck(table.view.state, RED)
    assert after[give_i] == mine[give_i] - 1 and after[get_i] == mine[get_i] + 1

    assert person.offers[turn] == 1 and table.can_offer(RED)
    held = next(i for i, n in enumerate(get_player_freqdeck(table.view.state, RED)) if n)
    give, get = [int(i == held) for i in range(5)], [int(i == (held + 1) % 5) for i in range(5)]
    assert table.person_offer(RED, give, get) == ""  # WHITE may turn this one down; it counts all the same
    assert person.offers[turn] == 2 and person.offers_left(table.view) == 0
    drive(table)  # once no offer is left, a turn with nothing else to do is ended for the person
    assert table.finished and table.error is None


def test_offers_need_a_partner():
    table = person_table(teams=False, partner="Random bot")
    drive(table, until=lambda t: t.waiting_for_person() and not t.view.state.is_initial_build_phase
          and player_has_rolled(t.view.state, RED))
    assert table.person_offer(RED, [1, 0, 0, 0, 0], [0, 1, 0, 0, 0]) == "Only partners trade, in 2 vs 2 games."
    assert not table.can_offer(RED)
