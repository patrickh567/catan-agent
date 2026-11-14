"""The chat partner and the human seat, offline (FakePartner and scripted stand-ins; no API calls)."""

import asyncio
import json
import random
import re

from catanatron import Color, Game
from catanatron.models.enums import ActionType
from catanatron.players.value import ValueFunctionPlayer

from catan_agent.actions import action_id
from catan_agent.analysis import VARIETY_PIPS, analyze_setup
from catan_agent.boardinfo import node_pips, node_tiles
from catan_agent.boardsvg import PICK_EVENT, render_board
from catan_agent.fake_llm import FakePartner, FakeResponse
from catan_agent.partner import UNBACKED_CLAIM, PartnerAgent, proposal_marks
from catan_agent.partner_table import HUMAN, PartnerTable
from catan_agent.table import Seat

from conftest import COLORS, snapshots
from test_view import hide_differently


def offline_table(seed=5, human_seat=0) -> PartnerTable:
    table = PartnerTable()
    colors = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]
    table.seats = [Seat(c, HUMAN if i == human_seat else "Random bot") for i, c in enumerate(colors)]
    table.partner_kind = "Offline stand-in (free)"
    table.seed, table.delay, table.max_turns, table.check_ins = seed, 0, 300, False
    table.new_game()
    return table


async def until_human(table: PartnerTable, limit=500):
    """Advance bots (and the human's forced moves) until the human has a real decision."""
    for _ in range(limit):
        if table.waiting_for_human() or table.finished:
            return
        await table.tick()
    raise AssertionError("the human never got a decision")


def test_the_game_waits_for_the_human_and_takes_only_legal_moves():
    table = offline_table(human_seat=1)

    async def scenario():
        await until_human(table)
        assert table.view.state.current_color() == Color.BLUE
        records = len(table.game.state.action_records)
        assert await table.tick() is False  # nothing happens without the human
        assert len(table.game.state.action_records) == records
        assert table.human_move("road@0-999") != ""
        aid = sorted(table.legal_ids())[0]
        assert table.human_move(aid) == ""
        assert len(table.game.state.action_records) == records + 1

    asyncio.run(scenario())


def test_a_whole_game_with_the_human_always_following_the_partner():
    table = offline_table(seed=8)

    async def scenario():
        for _ in range(400):
            await until_human(table)
            if table.finished:
                return
            entry = await table.ask("What should I do?")
            proposal = entry.get("proposal")
            if proposal and proposal.status == "pending":
                await table.confirm(proposal.id)
            if table.waiting_for_human() and table.view.state.current_color() == table.human:
                table.human_move("end_turn") if "end_turn" in table.legal_ids() else \
                    table.human_move(sorted(table.legal_ids())[0])
        raise AssertionError("game did not finish")

    asyncio.run(scenario())
    assert table.finished
    assert table.partner.stats["proposals"] > 10
    assert any(e["role"] == "system" and e["text"].startswith("✓") for e in table.feed)


def test_nothing_is_played_until_the_player_confirms():
    table = offline_table()

    async def scenario():
        await until_human(table)
        before = len(table.game.state.action_records)
        entry = await table.ask("Place my settlement for me")
        proposal = entry["proposal"]
        assert proposal.status == "pending" and entry["proposal_svg"].count('class="mark ghost"') == 1
        assert len(table.game.state.action_records) == before  # proposing changed nothing
        table.reject(proposal.id)
        assert proposal.status == "rejected" and len(table.game.state.action_records) == before
        assert await table.confirm(proposal.id) == "That proposal is no longer pending."
        assert len(table.game.state.action_records) == before

        entry = await table.ask("ok, do it")
        result = await table.confirm(entry["proposal"].id)
        assert result.startswith("Played settlement@")
        assert len(table.game.state.action_records) == before + 1

    asyncio.run(scenario())


def test_a_proposal_expires_when_the_player_moves_on():
    table = offline_table()

    async def scenario():
        await until_human(table)
        entry = await table.ask("what now?")
        proposal = entry["proposal"]
        other = next(a for a in table.legal_ids() if a != proposal.steps[0])
        assert table.human_move(other) == ""
        assert proposal.status == "expired"
        assert await table.confirm(proposal.id) == "That proposal is no longer pending."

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
    outputs = [json.loads(i["output"]) for i in responder.seen[-1]["input"]
               if isinstance(i, dict) and i.get("type") == "function_call_output"]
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
    outputs = [json.loads(i["output"]) for i in responder.seen[-1]["input"]
               if isinstance(i, dict) and i.get("type") == "function_call_output"]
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
    responder = Scripted([("show_on_board", {"spots": [3, 999], "roads": ["0-1", "0-40", "x"], "tiles": [4, 77],
                                             "style": "warn"})])
    reply = PartnerAgent(game.state.current_color(), model="offline", responder=responder).respond(game, "show")
    assert [(m["kind"], m["id"]) for m in reply.marks] == [("spot", 3), ("road", (0, 1)), ("tile", 4)]
    assert all(m["style"] == "warn" for m in reply.marks)


def test_setup_check_ins_cover_the_road_but_never_fire_mid_confirm():
    table = offline_table()
    table.check_ins = True

    async def check_in():
        table._maybe_check_in()
        await asyncio.gather(*table._tasks)

    def autos():
        return [e for e in table.feed if e.get("auto")]

    async def scenario():
        await until_human(table)
        await check_in()
        assert len(autos()) == 1 and autos()[0]["proposal"].steps[0].startswith("settlement@")
        await check_in()
        assert len(autos()) == 1  # once per decision

        table.executing = True  # as if a confirmed proposal had just played the settlement
        table._apply(table.legal_ids()[autos()[0]["proposal"].steps[0]])
        await check_in()
        assert len(autos()) == 1

        table.executing = False  # the player now places the road alone: the partner checks in on it
        await check_in()
        assert len(autos()) == 2 and autos()[1]["proposal"].steps[0].startswith("road@")

    asyncio.run(scenario())


def test_the_partner_hears_what_changed_and_what_the_player_decided():
    table = offline_table()

    async def scenario():
        await until_human(table)
        entry = await table.ask("help")
        table.reject(entry["proposal"].id)
        table.human_move(sorted(table.legal_ids())[0])
        await until_human(table)
        prompt = table.partner.context(table.view)
        assert "rejected proposal" in prompt
        assert "SINCE WE LAST TALKED" in prompt and "you built" in prompt

    asyncio.run(scenario())


def test_a_game_budget_stops_the_partner():
    game = setup_game()
    partner = PartnerAgent(game.state.current_color(), model="offline", responder=FakePartner())
    partner.stats["model_calls"] = partner.budget.game_calls
    reply = partner.respond(game, "hi")
    assert reply.error == "game budget" and partner.meter.calls == 0


def test_hidden_information_never_changes_what_the_partner_sees():
    rng = random.Random(1)
    checked = 0
    for game in snapshots(range(3), every=17):
        for me in game.state.colors:
            partner = PartnerAgent(me, model="offline", responder=FakePartner())
            partner.seen = max(0, len(game.state.action_records) - 20)
            twin = hide_differently(game, me, rng)
            assert partner.system(twin) == partner.system(game)
            assert partner.context(twin) == partner.context(game)
            checked += 1
    assert checked > 50


def test_the_board_draws_partner_marks_and_clickable_choices():
    game = setup_game()
    legal = [action_id(game, a) for a in game.playable_actions]
    marks = proposal_marks(["road@0-1", "settlement@1", "city@3", "robber@tile4", "trade:4wood>brick"])
    svg = render_board(game, marks=marks, choices=legal, selected=legal[0], me=game.state.current_color())
    assert svg.count('class="pick"') == len(legal)
    assert svg.count(f"emitEvent('{PICK_EVENT}', '{legal[0]}')") == 1
    assert svg.count('class="mark-badge"') == 4  # the trade has nothing to draw
    assert svg.count('class="mark ghost"') == 2
    assert render_board(game) == render_board(game, marks=None, choices=None)
