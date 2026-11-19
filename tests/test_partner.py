"""The chat partner, offline (FakePartner and scripted stand-ins; no API calls). With one person at the
table it is a coach on their side (alone, or with a bot partner in 2 vs 2); with an LLM player as their
2 vs 2 partner it is that teammate, which plays its own seat, keeps the team plan with the person, sees
their cards while chat is on, and proposes moves for the person's seat that run only when they confirm."""

import asyncio
import json
import random
import re

import pytest
from catanatron import Color, Game
from catanatron.models.enums import ActionType
from catanatron.players.value import ValueFunctionPlayer
from catanatron.state_functions import player_has_rolled, player_key

from catan_agent.actions import action_id
from catan_agent.analysis import VARIETY_PIPS, analyze_setup, hand
from catan_agent.boardinfo import node_pips, node_tiles
from catan_agent.boardsvg import PICK_EVENT, PLAYER_FILL, render_board
from catan_agent.fake_llm import FakePartner, FakeResponse
from catan_agent.partner import TEAMMATE_SHARING, UNBACKED_CLAIM, PartnerAgent, proposal_marks
from catan_agent.play import preset
from catan_agent.table import HUMAN, Seat, Table

from conftest import COLORS, snapshots
from test_people import simple_policy
from test_view import hide_differently

RED, BLUE, WHITE, ORANGE = Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE
OFFLINE = "Offline stand-in (free)"
AGENT = "Agent (offline stand-in)"
PLACEHOLDER = re.compile(r"\{[a-z_]+\}")


def mate_of(table: Table, color) -> Color:
    return next(c for c in table.team(color) if c != color)


def offline_table(seed=5, human_seat=0, teams=False, partner="Random bot", chat=OFFLINE) -> Table:
    """A person in `human_seat` with the offline chat, against bots; in 2 vs 2 games `partner` plays the
    other seat of the person's team."""
    table = Table()
    table.seats = [Seat(c, HUMAN if i == human_seat else "Random bot") for i, c in enumerate(COLORS)]
    table.teams = teams
    if teams:
        mate = mate_of(table, table.seats[human_seat].color)
        next(s for s in table.seats if s.color == mate).kind = partner
    table.chat_kind = chat
    table.seed, table.delay, table.max_turns, table.check_ins = seed, 0, 300, False
    table.new_game()
    return table


def teammate_table(seed=5, chat=OFFLINE) -> Table:
    """Red is a person; the offline agent in Red's partner seat is their teammate in the chat."""
    return offline_table(seed, teams=True, partner=AGENT, chat=chat)


async def until_person(table: Table, limit=2000):
    """Play the other seats (and the person's steps without a choice) until the person has a real decision."""
    for _ in range(limit):
        if table.waiting_for_person() or table.finished:
            return
        await table.tick()
    raise AssertionError(f"the person never got a decision ({table.error})")


async def play_until(table: Table, condition, limit=20000):
    """Play the game, the person's moves with simple_policy, until condition(table)."""
    for _ in range(limit):
        if condition(table):
            return
        assert not table.finished and table.error is None
        if table.waiting_for_person():
            assert table.person_move(table.person_to_move(), simple_policy(list(table.person_choices()))) == ""
        else:
            await table.tick()
    raise AssertionError("never got there")


def own_turn(color):
    return lambda t: t.view.state.current_color() == color and not t.view.state.is_initial_build_phase


def test_the_game_waits_for_the_person_and_takes_only_legal_moves():
    table = offline_table(human_seat=1)

    async def scenario():
        await until_person(table)
        assert table.view.state.current_color() == BLUE
        records = len(table.game.state.action_records)
        assert await table.tick() is False  # nothing happens without the person
        assert len(table.game.state.action_records) == records
        assert table.person_move(BLUE, "road@0-999") != ""
        aid = sorted(table.person_choices())[0]
        assert table.person_move(BLUE, aid) == ""
        assert len(table.game.state.action_records) == records + 1

    asyncio.run(scenario())


@pytest.mark.parametrize("teams", [False, True], ids=["coach", "teammate"])
def test_a_whole_game_with_the_person_always_following_the_partner(teams):
    table = teammate_table(seed=8) if teams else offline_table(seed=8)
    chat = table.chat
    assert chat.agent.teammate_mode == teams

    async def scenario():
        for _ in range(3000):
            await until_person(table)
            if table.finished:
                return
            entry = await chat.ask("What should I do?")
            proposal = entry.get("proposal")
            if proposal and proposal.status == "pending":
                await chat.confirm(proposal.id)
            if table.waiting_for_person():
                legal = table.person_choices()
                table.person_move(RED, "end_turn" if "end_turn" in legal else sorted(legal)[0])
        raise AssertionError("game did not finish")

    asyncio.run(scenario())
    assert table.finished and table.error is None
    assert chat.agent.stats["proposals"] > 10
    assert any(e["role"] == "system" and e["text"].startswith("✓") for e in chat.feed)
    played_for = {r.action.color for r in table.view.state.action_records if r.action.color in table.team(RED)}
    assert RED in played_for


def test_nothing_is_played_until_the_person_confirms():
    table = offline_table()
    chat = table.chat

    async def scenario():
        await until_person(table)
        before = len(table.game.state.action_records)
        entry = await chat.ask("Place my settlement for me")
        proposal = entry["proposal"]
        assert proposal.status == "pending" and entry["proposal_svg"].count('class="mark ghost"') == 1
        assert len(table.game.state.action_records) == before  # proposing changed nothing
        chat.reject(proposal.id)
        assert proposal.status == "rejected" and len(table.game.state.action_records) == before
        assert await chat.confirm(proposal.id) == "That proposal is no longer pending."
        assert len(table.game.state.action_records) == before

        entry = await chat.ask("ok, do it")
        result = await chat.confirm(entry["proposal"].id)
        assert result.startswith("Played settlement@")
        assert len(table.game.state.action_records) > before

    asyncio.run(scenario())


def test_a_proposal_expires_when_the_person_moves_on():
    table = offline_table()
    chat = table.chat

    async def scenario():
        await until_person(table)
        entry = await chat.ask("what now?")
        proposal = entry["proposal"]
        other = next(a for a in table.person_choices() if a != proposal.steps[0])
        assert table.person_move(RED, other) == ""
        assert proposal.status == "expired"
        assert await chat.confirm(proposal.id) == "That proposal is no longer pending."

    asyncio.run(scenario())


class Scripted:
    """A responder that plays back fixed rounds (a list of tool calls, or a reply text), then "done"."""

    def __init__(self, *rounds):
        self.rounds, self.seen = list(rounds), []

    def __call__(self, meter, **kwargs):
        self.seen.append({**kwargs, "input": list(kwargs["input"])})
        meter.calls += 1
        step = self.rounds.pop(0) if self.rounds else "done"
        return FakeResponse([], text=step) if isinstance(step, str) else FakeResponse(step)


def tool_outputs(responder: Scripted) -> list[dict]:
    return [json.loads(i["output"]) for i in responder.seen[-1]["input"]
            if isinstance(i, dict) and i.get("type") == "function_call_output"]


def setup_game():
    return next(g for g in snapshots([2], every=1) if len(g.playable_actions) > 1)


def test_proposals_are_checked_before_the_player_sees_them():
    game = setup_game()
    me = game.state.current_color()
    legal = sorted(action_id(game, a) for a in game.playable_actions)
    responder = Scripted([("propose_moves", {"actions": ["city@3"], "summary": ""})],
                         [("propose_moves", {"actions": ["settlement@999"], "summary": ""})],
                         [("propose_moves", {"actions": [legal[0]], "summary": "ok"})])
    partner = PartnerAgent(me, model="offline", responder=responder)
    reply = partner.respond(game, "go")
    outputs = tool_outputs(responder)
    assert "not legal right now" in outputs[0]["error"]
    assert "Not valid action ids" in outputs[1]["error"] or "not legal" in outputs[1]["error"]
    assert outputs[2]["steps"] == [legal[0]]
    assert reply.proposal.steps == [legal[0]] and reply.text == "done"


def test_a_reply_that_promises_a_confirm_card_must_make_one():
    game = setup_game()
    legal = sorted(action_id(game, a) for a in game.playable_actions)
    responder = Scripted("Spot 8 is best. I've set it up for you to confirm.",
                         [("propose_moves", {"actions": [legal[0]], "summary": ""})],
                         "Proposed: confirm the card.")
    partner = PartnerAgent(game.state.current_color(), model="offline", responder=responder)
    reply = partner.respond(game, "do it")
    assert any(i.get("content") == UNBACKED_CLAIM for i in responder.seen[1]["input"] if isinstance(i, dict))
    assert reply.proposal is not None and reply.text == "Proposed: confirm the card."
    assert partner.stats["unbacked_claims"] == 1

    honest = Scripted("Spot 8 looks best; want me to propose it?")
    reply = PartnerAgent(game.state.current_color(), model="offline", responder=honest).respond(game, "where?")
    assert len(honest.seen) == 1 and reply.proposal is None


def blocked_pair(game):
    """A legal first settlement and one of its neighbours, which the settlement would block."""
    n = next(a.value for a in game.playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT)
    return n, min(game.state.board.buildable_subgraph.neighbors(n))


def test_setup_analysis_scores_new_resources_and_says_where_roads_lead():
    game = setup_game()
    me = game.state.current_color()
    result = analyze_setup(game, me)
    spots = result["best_open_spots"]
    catan_map = game.state.board.map
    for s in spots:
        resources = {t.resource.lower() for t in node_tiles(catan_map, s["spot"])}
        assert s["score"] == node_pips(catan_map, s["spot"]) + VARIETY_PIPS * len(resources)
        for road, text in s["roads_best_first"].items():
            targets = {int(x) for x in re.findall(r"spot (\d+)", text)}
            assert targets and not targets & set(s["blocks_spots"]) or text == "no open spot beyond"
    assert [s["score"] for s in spots] == sorted((s["score"] for s in spots), reverse=True)

    game = game.copy()
    game.execute(next(a for a in game.playable_actions if a.value == spots[0]["spot"]))
    roads = analyze_setup(game, me)["roads_best_first"]
    near = spots[0]["spot"]
    assert len(roads) == len(game.playable_actions)
    for r in roads:
        assert f"next to your settlement at spot {near}" in r["ends_at"]
        assert r["best_target"] is None or not game.state.board.buildable_subgraph.has_edge(near, r["best_target"])


def test_setup_ranking_agrees_with_catanatrons_value_function():
    hits = total = 0
    for seed in range(4):
        game = Game([ValueFunctionPlayer(c) for c in COLORS], seed=seed)
        while game.state.is_initial_build_phase:
            if game.playable_actions[0].action_type == ActionType.BUILD_SETTLEMENT:
                me = game.state.current_color()
                top = [s["spot"] for s in analyze_setup(game, me, limit=3)["best_open_spots"]]
                hits += ValueFunctionPlayer(me).decide(game.copy(), game.playable_actions).value in top
                total += 1
            game.play_tick()
    assert hits / total >= 0.9  # measured: 100% top-3 over 40 seeds (pips alone: 67%)


def test_the_partner_hears_the_facts_about_roads_and_blocked_spots():
    game = setup_game()
    n, m = blocked_pair(game)
    responder = Scripted([("propose_moves", {"actions": [f"settlement@{n}", f"road@{min(n, m)}-{max(n, m)}"],
                                             "summary": ""}),
                          ("show_on_board", {"spots": [m, n], "roads": [], "tiles": [], "style": "suggest"}),
                          ("analyze_expansion", {})])
    partner = PartnerAgent(game.state.current_color(), model="offline", responder=responder)
    reply = partner.respond(game, "place it")
    outputs = tool_outputs(responder)
    road = f"road@{min(n, m)}-{max(n, m)}"
    assert f"ends at spot {m}, which can never be settled once we settle spot {n}" in \
        outputs[0]["where_the_roads_lead"][road]
    assert reply.proposal.lines[1].startswith(f"road: ends at spot {m}")  # the Confirm card says so too
    assert [x["id"] for x in reply.marks if x["kind"] == "spot"] == [n]  # m is not drawn as a suggestion
    assert str(m) in json.dumps(outputs[1]["not drawn (use style warn to point out a blocked spot)"])
    assert "best_open_spots" in outputs[2] and "score" in outputs[2]["best_open_spots"][0]  # setup analysis


def test_a_reply_that_points_at_a_blocked_spot_gets_one_fact_check():
    game = setup_game()
    n, m = blocked_pair(game)
    proposal = [("propose_moves", {"actions": [f"settlement@{n}"], "summary": ""})]
    responder = Scripted(proposal, f"Settle spot {n}, then contest the expansion at spot {m}.", "Fixed reply.")
    partner = PartnerAgent(game.state.current_color(), model="offline", responder=responder)
    reply = partner.respond(game, "go")
    nudge = [i["content"] for i in responder.seen[2]["input"] if isinstance(i, dict) and i.get("role") == "user"][-1]
    assert nudge.startswith("Fact check") and f"spot {m}" in nudge
    assert reply.text == "Fixed reply." and partner.stats["fact_checks"] == 1

    honest = Scripted(proposal, f"Settle spot {n}; spot {m} can never be settled after that.")
    reply = PartnerAgent(game.state.current_color(), model="offline", responder=honest).respond(game, "go")
    assert len(honest.seen) == 2 and reply.text.startswith(f"Settle spot {n}")


def test_no_proposals_when_its_not_the_players_decision():
    game = setup_game()
    other = next(c for c in game.state.colors if c != game.state.current_color())
    responder = Scripted([("propose_moves", {"actions": ["roll"], "summary": ""})])
    reply = PartnerAgent(other, model="offline", responder=responder).respond(game, "roll for me")
    assert reply.proposal is None
    user = [i for i in responder.seen[0]["input"] if isinstance(i, dict) and i.get("role") == "user"][-1]
    assert "WAITING" in user["content"]
    output = next(i for i in responder.seen[1]["input"] if isinstance(i, dict) and i.get("type") == "function_call_output")
    assert "not the player's" in json.loads(output["output"])["error"]


def test_marks_from_the_model_are_validated():
    game = setup_game()
    responder = Scripted([("show_on_board", {"spots": [3, 999], "roads": ["0-1", "0-40", "x"],
                                             "tiles": ["tile i", "Z", 4], "style": "warn"})])
    reply = PartnerAgent(game.state.current_color(), model="offline", responder=responder).respond(game, "show")
    assert [(m["kind"], m["id"]) for m in reply.marks] == [("spot", 3), ("road", (0, 1)), ("tile", 4)]
    assert all(m["style"] == "warn" for m in reply.marks)


def test_setup_check_ins_cover_the_road_but_never_fire_mid_confirm():
    table = offline_table()
    chat = table.chat
    chat.check_ins = True

    async def check_in():
        chat.maybe_check_in()
        await asyncio.gather(*chat._tasks)

    def autos():
        return [e for e in chat.feed if e.get("auto")]

    async def scenario():
        await until_person(table)
        await check_in()
        assert len(autos()) == 1 and autos()[0]["proposal"].steps[0].startswith("settlement@")
        await check_in()
        assert len(autos()) == 1  # once per decision

        chat.executing = True  # as if a confirmed proposal had just played the settlement
        table._apply(table.person_choices()[autos()[0]["proposal"].steps[0]])
        await check_in()
        assert len(autos()) == 1

        chat.executing = False  # the person now places the road alone: the partner checks in on it
        await check_in()
        assert len(autos()) == 2 and autos()[1]["proposal"].steps[0].startswith("road@")

    asyncio.run(scenario())


def test_the_partner_hears_what_changed_and_what_the_person_decided():
    table = offline_table()
    chat = table.chat

    async def scenario():
        await until_person(table)
        entry = await chat.ask("help")
        chat.reject(entry["proposal"].id)
        table.person_move(RED, sorted(table.person_choices())[0])
        await until_person(table)
        prompt = chat.agent.context(table.view)
        assert "rejected proposal" in prompt
        assert "SINCE WE LAST TALKED" in prompt and "you built" in prompt

    asyncio.run(scenario())


def test_a_game_budget_stops_the_partner():
    game = setup_game()
    partner = PartnerAgent(game.state.current_color(), model="offline", responder=FakePartner())
    partner.stats["model_calls"] = partner.budget.game_calls
    reply = partner.respond(game, "hi")
    assert reply.error == "game budget" and partner.meter.calls == 0


def test_the_board_draws_proposals_in_the_persons_color_and_the_teammates_plan_in_its_own():
    game = setup_game()
    colors = game.state.colors
    me = game.state.current_color()
    mate = colors[(colors.index(me) + 2) % 4]
    choices = {action_id(game, a): "" for a in game.playable_actions}
    marks = proposal_marks(["road@0-1", "settlement@1", "city@3", "robber@I", "trade:4wood>brick"])
    svg = render_board(game, marks=marks, choices=choices, me=me, mate=mate)
    assert svg.count('class="choice"') == len(choices)
    first = next(iter(choices))
    assert svg.count(f"emitEvent('{PICK_EVENT}', '{first}')") == 1
    assert svg.count('class="mark-badge"') == 4  # the trade has nothing to draw
    assert svg.count('class="mark ghost"') == 2
    assert svg.count(f'fill="{PLAYER_FILL[me.value]}" fill-opacity="0.55"') == 2  # ghost pieces in the person's color

    own = render_board(game, marks=[{"kind": "spot", "id": 5, "style": "mine"}], me=me, mate=mate)
    assert re.search(r'<polygon class="mark mine ghost" points="[^"]*" fill="none" stroke="'
                     + re.escape(PLAYER_FILL[mate.value]) + '"', own)  # an outline in the teammate's color
    assert f'fill="#111">{mate.value[0]}</text>' in own and "mark ghost" not in own
    assert render_board(game) == render_board(game, marks=None, choices=None)


def test_without_an_llm_teammate_the_chat_is_a_coach_on_the_persons_side():
    solo = offline_table()
    agent = solo.chat.agent
    assert solo.chat.mate is None and agent.partner is None and not agent.teammate_mode
    assert "against three computer opponents" in agent.system(solo.view)
    assert solo.chat.feed[0]["text"].startswith("New game. You are Red (seat 1)")

    team = offline_table(teams=True, partner="Random bot")
    mate = mate_of(team, RED)
    seat = [s.color for s in team.seats].index(mate) + 1
    agent = team.chat.agent
    assert team.chat.mate is None and agent.partner == mate == team.people[RED].partner and not agent.teammate_mode
    assert f"{mate.value} plays on its own: it can't read this chat" in agent.system(team.view)
    assert f"Your teammate {mate.value.title()} (seat {seat}) plays on its own" in team.chat.feed[0]["text"]
    assert "analyze_threats" in [t["name"] for t in agent.tools]
    for text in (agent.system(team.view), agent.context(team.view)):
        assert not PLACEHOLDER.search(text)

    next(s for s in team.seats if s.color == mate).kind = HUMAN  # two people: no chat
    team.new_game()
    assert team.chat is None and not team.chat_on()


def test_the_chat_is_the_persons_teammate_taken_from_the_table():
    table = teammate_table()
    chat, member = table.chat, table.people[RED]
    mate = mate_of(table, RED)
    teammate = table.llm[mate]
    assert chat.mate == mate == member.partner and chat.teammate is teammate
    assert chat.agent.teammate_mode and chat.agent.saved is member.saved is teammate.saved
    seat = [s.color for s in table.seats].index(mate) + 1
    intro = chat.feed[0]["text"]
    assert f"your partner is {mate.value.title()} (seat {seat}), an LLM agent that plays its own seat" in intro
    assert f"{mate.value.title()} sees your cards; you don't see theirs" in intro

    system, context = chat.agent.system(table.view), chat.agent.context(table.view)
    assert system.startswith(f"You are {mate.value}, playing Settlers of Catan 2 vs 2. Your partner {RED.value}")
    assert TEAMMATE_SHARING.format(person=RED.value) in system
    assert f"Your partner {RED.value}'s hand:" in context and f"{RED.value}'s DECISION" in context
    assert teammate.chat_partner and teammate.sees_partner_hand
    assert "shares them with you while you chat, but can't see yours" in teammate.system_prompt
    assert "suggestion_reply" not in teammate.submit_tool["parameters"]["properties"]
    for text in (system, context, teammate.system_prompt):
        assert not PLACEHOLDER.search(text)
    assert table.suggest(RED, "Rob Blue") == \
        f"Chat with {mate.value.title()} instead: it answers right away and can change the plan."


def test_the_teammate_proposes_for_the_persons_seat_and_plays_its_own_seat_outside_the_chat():
    table = teammate_table()
    chat, mate = table.chat, mate_of(table, RED)
    teammate, saved = table.llm[mate], table.people[RED].saved

    async def scenario():
        await until_person(table)
        entry = await chat.ask("Set up my moves for this turn")
        proposal = entry["proposal"]
        assert proposal.status == "pending" and proposal.steps[0] in table.person_choices()
        assert f'fill="{PLAYER_FILL[RED.value]}" fill-opacity="0.55"' in entry["proposal_svg"]
        assert not table.view.state.action_records  # nothing played yet
        assert entry["plan_changed"] and (saved.history[-1]["by"], saved.history[-1]["via"]) == (mate, "chat")

        result = await chat.confirm(proposal.id)
        assert result.startswith("Played ") and ";" not in result
        assert {r.action.color for r in table.view.state.action_records} == {RED}  # only the person's seat
        assert teammate.chat_lines[0] == f"{RED.value}: Set up my moves for this turn"
        assert teammate.chat_lines[-1].startswith(f"({RED.value} confirmed your proposal #{proposal.id}: Played")

        # At its own turn the teammate plays for itself; the chat can't propose moves for it
        await play_until(table, own_turn(mate))
        assert any(e["role"] == "mate" and e["text"].startswith(f"{mate.value.title()} (") for e in chat.feed)
        user = teammate.messages(table.view, table.view.playable_actions, "")[1]["content"]
        assert f"Your partner {RED.value}'s hand:" in user and f"Your latest chat with {RED.value}" in user

        chat.agent.responder = responder = Scripted([("propose_moves", {"actions": ["roll"], "summary": ""})])
        reply = chat.agent.respond(table.view, "roll for yourself")
        assert reply.proposal is None
        assert f"WAITING: it's your own move as {mate.value}" in responder.seen[0]["input"][-1]["content"]
        assert tool_outputs(responder)[0]["error"].startswith(f"It's your own move as {mate.value}")

    asyncio.run(scenario())


def test_a_confirmed_offer_goes_to_the_teammate_which_answers_it():
    table = teammate_table(seed=3)
    chat, mate = table.chat, mate_of(table, RED)

    def pair(t):
        """Cards for a 1-for-1 offer: one the person holds, for another the teammate holds."""
        mine, theirs = hand(t.view, RED), hand(t.view, mate)
        return next(((g, r) for g, n in mine.items() if n for r, k in theirs.items() if k and r != g), None)

    def ready(t):
        return (t.waiting_for_person() and not t.view.state.is_initial_build_phase
                and player_has_rolled(t.view.state, RED) and t.can_offer(RED) and pair(t) is not None)

    async def scenario():
        await play_until(table, ready)
        give, get = pair(table)
        before = hand(table.view, RED)
        offer = f"offer:1{give}>1{get}"
        chat.agent.responder = Scripted([("propose_moves", {"actions": [offer], "summary": "a swap"})], "Offer it.")
        proposal = (await chat.ask("Trade with me"))["proposal"]
        assert proposal.steps == [offer] and proposal.lines[0].startswith(f"offer {mate.value}: ")
        assert hand(table.view, RED) == before  # not offered until the person confirms

        assert await chat.confirm(proposal.id) == f"Played {offer}"
        after = hand(table.view, RED)
        assert (after[give], after[get]) == (before[give] - 1, before[get] + 1)  # the teammate accepted
        assert table.people[RED].offers[table.view.state.num_turns] == 1

    asyncio.run(scenario())


def test_the_teammate_sees_the_persons_cards_only_while_chat_is_on():
    for chat_kind in ("Off", OFFLINE):
        table = teammate_table(chat=chat_kind)
        mate = mate_of(table, RED)
        teammate = table.llm[mate]
        asyncio.run(play_until(table, own_turn(mate)))
        user = teammate.messages(table.view, table.view.playable_actions, "")[1]["content"]
        chat_on = chat_kind != "Off"
        assert (table.chat is not None) == teammate.sees_partner_hand == chat_on
        assert (f"Your partner {RED.value}'s hand:" in user) == chat_on
        assert ("suggestion_reply" in teammate.system_prompt) == (not chat_on)  # without chat: suggestions


def test_hidden_information_never_changes_what_the_coach_sees():
    rng = random.Random(1)
    checked = 0
    for game in snapshots(range(3), every=17):
        colors = game.state.colors
        for i, me in enumerate(colors):
            for partner in (None, colors[(i + 2) % 4]):  # alone, or with a bot partner whose cards stay hidden
                coach = PartnerAgent(me, model="offline", responder=FakePartner(), partner=partner)
                coach.seen = max(0, len(game.state.action_records) - 20)
                twin = hide_differently(game, me, rng)
                assert coach.system(twin) == coach.system(game)
                assert coach.context(twin) == coach.context(game)
                checked += 1
    assert checked > 100


def test_hidden_information_never_changes_what_the_teammate_sees():
    """The teammate sees its own cards and, while chat is on, the person's: only the opponents' hidden
    information may change, and the person's cards must show."""
    table = teammate_table(seed=3)
    chat, mate = table.chat, mate_of(table, RED)
    snaps, last = [], {"view": None, "moves": 0}

    def collect(t) -> bool:
        if t.view is not last["view"]:
            last["view"], last["moves"] = t.view, last["moves"] + 1
            if last["moves"] % 7 == 0:
                snaps.append(t.view)
        return len(snaps) >= 25

    asyncio.run(play_until(table, collect))
    rng = random.Random(2)
    agent, teammate = chat.agent, chat.teammate
    for game in snaps:
        agent.seen = max(0, len(game.state.action_records) - 20)
        twin = hide_differently(game, mate, rng, keep=(RED,))
        assert agent.system(twin) == agent.system(game)
        assert agent.context(twin) == agent.context(game)
        assert teammate.messages(twin, twin.playable_actions, "") == teammate.messages(game, game.playable_actions, "")

        richer = game.copy()
        richer.state.player_state[f"{player_key(richer.state, RED)}_WOOD_IN_HAND"] += 3
        assert agent.context(richer) != agent.context(game)
        assert teammate.messages(richer, richer.playable_actions, "") != \
            teammate.messages(game, game.playable_actions, "")


def test_the_play_shortcut_seats_the_person_with_the_chat_on():
    table = Table()
    preset(table, teams=True, offline=True)
    you = table.seats[0].color
    mate = mate_of(table, you)
    assert (table.labels[you], table.labels[mate]) == (HUMAN, AGENT)
    assert table.chat.mate == mate and table.chat.agent.teammate_mode and not table.uses_api()

    solo = Table()
    preset(solo, offline=True)
    assert not solo.teams and solo.chat is not None and solo.chat.mate is None and not solo.uses_api()

    live = Table()
    preset(live, teams=True)
    assert live.labels[mate_of(live, you)] == "Agent (LLM)" and not live.chat_offline() and live.uses_api()
