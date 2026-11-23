"""2 vs 2 games: seating, the prompts, trades between partners, and the runner and table in team mode."""

import asyncio
import json

import pytest
from catanatron import Color, Game, RandomPlayer
from catanatron.models.enums import ActionType
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.state_functions import get_player_freqdeck

from catan_agent.actions import action_id, cards_text, is_action_id, normalize, offer_action, parse_id
from catan_agent.analysis import analyze_actions, analyze_threats, hand, player_key
from catan_agent.boardinfo import tile_name
from catan_agent.fake_llm import FakeModel
from catan_agent.players import AgentPlayer, BaselinePlayer, SavedPlan
from catan_agent.seating import seat_players
from catan_agent.table import Seat, Table
from catan_agent.view import event_text
from eval.compare import load, report
from eval.run import main, variants_for

from conftest import bot_game

RED, BLUE, WHITE, ORANGE = Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE


class Refuses(FakeModel):
    """The stand-in model, except that it turns down every trade offer."""

    @staticmethod
    def choose(prompt, board=""):
        return ["reject_trade"] if "offers you a trade" in prompt else FakeModel.choose(prompt, board)


def team_game(seed: int, white_model, max_turns: int = 150):
    """RED and WHITE (stand-in LLM players, partners) against two WeightedRandom bots, which accept
    about one offer in five at random. Returns the game and, for each trade, the hands around it."""
    red = BaselinePlayer(RED, model="fake", responder=FakeModel(), teams=True)
    white = BaselinePlayer(WHITE, model="fake", responder=white_model, teams=True)
    game = Game(seat_players(seed, red, [WeightedRandomPlayer(BLUE), WeightedRandomPlayer(ORANGE)], seed % 4, white),
                seed=seed)
    trades = []
    while game.winning_color() is None and game.state.num_turns < max_turns:
        before = {c: get_player_freqdeck(game.state, c) for c in game.state.colors}
        record = game.play_tick()
        if record.action.action_type == ActionType.CONFIRM_TRADE:
            trades.append((record, before, {c: get_player_freqdeck(game.state, c) for c in game.state.colors}))
    return game, red, white, trades


def test_the_partner_sits_opposite():
    for seed in range(12):
        for seat in range(4):
            players = [RandomPlayer(c) for c in (RED, WHITE, BLUE, ORANGE)]
            game = Game(seat_players(seed, players[0], players[2:], seat, players[1]), seed=seed)
            assert game.state.colors[seat] == RED
            assert game.state.colors[(seat + 2) % 4] == WHITE


def test_the_prompts_name_the_partner_and_the_team_rule():
    prompts = []

    def capture(meter, **kwargs):
        prompts.append(kwargs["input"])
        return FakeModel()(meter, **kwargs)

    player = BaselinePlayer(RED, model="fake", responder=capture, teams=True)
    game = Game(seat_players(0, player, [RandomPlayer(BLUE), RandomPlayer(ORANGE)], 0, RandomPlayer(WHITE)), seed=0)
    game.play_tick()
    system, user = prompts[0][0]["content"], prompts[0][1]["content"]
    assert "You and WHITE, sitting opposite you, are a team against BLUE and ORANGE" in system
    assert "either of you reaches 10 victory points" in system
    assert "offer:<give>><get>" in system
    assert "WHITE (your partner)" in user
    # A bot partner can't read a plan, so the plan stays private
    assert not player.shares_plan and "team plan" not in system and "Your saved plan: none yet" in user

    solo = BaselinePlayer(RED, model="fake", responder=FakeModel())
    Game(seat_players(0, solo, [RandomPlayer(c) for c in (BLUE, WHITE, ORANGE)], 0), seed=0)
    assert "partner" not in solo.system_prompt
    assert "against three computer opponents" in solo.system_prompt


def test_partners_trade_with_each_other_and_with_nobody_else():
    traded = 0
    for seed in range(3):
        game, red, white, trades = team_game(seed, FakeModel())
        traded += len(trades)
        colors = game.state.colors
        for record in game.state.action_records:
            if record.action.action_type == ActionType.ACCEPT_TRADE:
                assert colors[record.action.value[10]] != record.action.color  # never one's own offer
        assert red.stats["offers"] + white.stats["offers"] > 0
        for record, before, after in trades:
            offerer, other = record.action.color, record.action.value[10]
            assert {offerer, other} == {RED, WHITE}
            give, get = record.action.value[:5], record.action.value[5:10]
            assert [b - g + w for b, g, w in zip(before[offerer], give, get)] == after[offerer]
            assert [b + g - w for b, g, w in zip(before[other], give, get)] == after[other]
            text = event_text(record, game.state.board.map.land_tiles, viewer=other, colors=colors)
            assert text.startswith(f"{offerer.value} traded ") and text.endswith("with you")
    assert traded, "the stand-ins should have traded at least once"


def test_a_declined_offer_trades_nothing_and_the_game_goes_on():
    game, red, white, trades = team_game(1, Refuses(), max_turns=120)
    assert red.stats["offers"] > 0
    assert all(record.action.color == WHITE for record, _, _ in trades)  # every one of RED's offers was turned down
    colors = game.state.colors
    rejects = [r for r in game.state.action_records if r.action.action_type == ActionType.REJECT_TRADE]
    assert any(r.action.color == WHITE for r in rejects)
    for r in rejects:  # the engine asks the offering player too; the log leaves that out
        if colors[r.action.value[10]] == r.action.color:
            assert event_text(r, game.state.board.map.land_tiles, colors=colors) is None
    assert game.state.num_turns >= 120 or game.winning_color() is not None


def test_two_llm_partners_share_one_plan_and_see_each_others_changes():
    prompts = {RED: [], WHITE: []}

    def capturing(color):
        def respond(meter, **kwargs):
            prompts[color].append(kwargs["input"][1]["content"])
            return FakeModel()(meter, **kwargs)  # rewrites its next build at the start of each of its turns
        return respond

    red = BaselinePlayer(RED, model="fake", responder=capturing(RED), teams=True)
    white = BaselinePlayer(WHITE, model="fake", responder=capturing(WHITE), teams=True)
    game = Game(seat_players(0, red, [WeightedRandomPlayer(BLUE), WeightedRandomPlayer(ORANGE)], 0, white), seed=0)
    assert red.saved is white.saved and red.memory is white.memory
    assert "You and WHITE keep one team plan" in red.system_prompt
    assert "You and RED keep one team plan" in white.system_prompt
    assert "is a person" not in red.system_prompt + white.system_prompt
    while game.winning_color() is None and game.state.num_turns < 60:
        game.play_tick()
    assert red.stats["plan_changes"] and white.stats["plan_changes"]
    assert any("WHITE changed it on turn" in p and "after your last decision" in p
               and "- WHITE (your partner): next: WHITE builds" in p
               for p in prompts[RED])
    assert any("RED changed it on turn" in p and "after your last decision" in p
               and "- RED (your partner): next: RED builds" in p
               for p in prompts[WHITE])
    changes = [e["plan_change"] for e in red.trace + white.trace if "plan_change" in e]
    assert len(changes) == red.stats["plan_changes"] + white.stats["plan_changes"]


def test_the_team_plan_says_who_changed_it_and_starts_fresh_each_game():
    red = BaselinePlayer(RED, model="fake", responder=FakeModel(), teams=True)
    white = BaselinePlayer(WHITE, model="fake", responder=FakeModel(), teams=True)
    Game(seat_players(0, red, [RandomPlayer(BLUE), RandomPlayer(ORANGE)], 0, white), seed=0)
    assert red.plan_label() == "Team plan (shared with WHITE, your partner)"
    assert white.saved.rewrite(WHITE, 7, {"strategy": "WHITE goes for longest road"}) == (["strategy"], [])
    assert red.plan_label() == ("Team plan (shared with WHITE, your partner; WHITE changed it on turn 7, "
                                "after your last decision)")
    red.plan_seen = 1  # RED has seen that change
    assert red.plan_label() == "Team plan (shared with WHITE, your partner; WHITE last changed it on turn 7)"
    assert white.plan_label() == "Team plan (shared with RED, your partner; you last changed it on turn 7)"
    white.saved.rewrite(WHITE, 8, {"threats": "BLUE is ahead"})
    red.saved.rewrite(RED, 8, {"next:RED": "RED builds cities"})  # RED's own change doesn't hide WHITE's
    assert red.plan_label() == ("Team plan (shared with WHITE, your partner; WHITE changed it on turn 8, "
                                "after your last decision)")

    first = red.saved
    Game(seat_players(1, red, [RandomPlayer(BLUE), RandomPlayer(ORANGE)], 1, white), seed=1)
    assert red.saved is white.saved and red.saved is not first and red.saved.by is None


def two_partners(seed=0, cls=BaselinePlayer, **settings):
    red = cls(RED, model="fake", responder=FakeModel(), teams=True, **settings)
    white = cls(WHITE, model="fake", responder=FakeModel(), teams=True, **settings)
    game = Game(seat_players(seed, red, [RandomPlayer(BLUE), RandomPlayer(ORANGE)], seed % 4, white), seed=seed)
    return game, red, white


def test_the_structured_team_plan_has_team_parts_and_a_part_for_each_partner():
    game, red, white = two_partners()
    assert red.structured and {"strategy", "threats", "my_next", "my_needs", "my_spares"} <= set(
        red.submit_tool["parameters"]["properties"])
    assert "read their needs and spares" in red.system_prompt and "fill only the fields" in red.system_prompt
    legal = {action_id(game, a): a for a in game.playable_actions}
    red.messages(game, game.playable_actions, "")
    ids, error = red.accept({"actions": [next(iter(legal))], "strategy": "RED goes for the win",
                             "my_needs": "2 ore", "my_spares": "3 wood"}, legal, {"steps": []}, game)
    assert ids and not error
    fields = red.saved.fields
    assert (fields["needs:RED"], fields["spares:RED"], fields["needs:WHITE"]) == ("2 ore", "3 wood", "")
    user = white.messages(game, game.playable_actions, "")[1]["content"]
    assert "- strategy: RED goes for the win" in user and "- threats: not set" in user
    assert "- WHITE (you): next: not set; needs: not set; spares: not set" in user
    assert "- RED (your partner): next: not set; needs: 2 ore; spares: 3 wood" in user


def test_the_free_text_team_plan_is_still_an_option():
    _, red, white = two_partners(structured_plan=False)
    assert red.saved is white.saved and not red.structured
    assert set(red.saved.fields) == {"objective", "observations", "reconsider_if"}
    assert "A rewrite replaces the whole plan" in red.system_prompt and "needs and spares" not in red.system_prompt
    assert "my_needs" not in red.submit_tool["parameters"]["properties"]
    mixed_red = BaselinePlayer(RED, model="fake", responder=FakeModel(), teams=True, structured_plan=False)
    mixed_white = BaselinePlayer(WHITE, model="fake", responder=FakeModel(), teams=True)
    Game(seat_players(0, mixed_red, [RandomPlayer(BLUE), RandomPlayer(ORANGE)], 0, mixed_white), seed=0)
    assert not mixed_red.shares_plan and not mixed_white.shares_plan  # different forms don't mix


def test_open_hands_show_the_partners_cards_and_check_offers_against_them():
    game, red, white = two_partners(open_hands=True)
    while game.state.num_turns < 30:
        game.play_tick()
    user = red.messages(game, game.playable_actions, "")[1]["content"]
    partner = hand(game, WHITE)
    assert ("Your partner WHITE's hand: " + ", ".join(f"{r} {n}" for r, n in partner.items())) in user
    assert user.count("hand:") == 2  # yours and your partner's, no opponent's
    assert "plus WHITE's resource cards" in red.system_prompt and "ask only for cards they hold" in red.system_prompt
    check = analyze_actions(game, RED, ["offer:1wood>19ore"], set(), partner=WHITE, offers_left=2, partner_hand=partner)
    assert any(issue.startswith("WHITE doesn't hold") for issue in check["steps"][0]["issues"])


def test_a_build_short_of_cards_the_partner_holds_points_at_an_offer():
    game = bot_game(4)
    while game.state.is_initial_build_phase:
        game.play_tick()
    key = player_key(game.state, RED)
    for r, n in {"WOOD": 2, "BRICK": 0, "SHEEP": 1, "WHEAT": 1, "ORE": 3}.items():
        game.state.player_state[f"{key}_{r}_IN_HAND"] = n
    mate = {"wood": 0, "brick": 1, "sheep": 0, "wheat": 0, "ore": 0}

    def issue(ids, **kw):
        check = analyze_actions(game, RED, ids, {ids[0]}, partner=WHITE, partner_hand=mate, **kw)
        return next(i for s in check["steps"] for i in s.get("issues", []) if i.startswith("can't afford"))

    assert "WHITE holds 1 brick: put an offer such as offer:1ore>1brick before this step" in issue(
        ["settlement@0"], offers_left=2)
    assert issue(["settlement@0"], offers_left=0) == "can't afford: missing 1 brick"  # no offers left
    # the partner's only brick already went to an earlier offer in the list
    assert issue(["offer:1ore>1brick", "road@0-1", "settlement@0"], offers_left=2) == "can't afford: missing 1 brick"
    mate["brick"] = 0
    assert issue(["settlement@0"], offers_left=2) == "can't afford: missing 1 brick"
    check = analyze_actions(game, RED, ["offer:1ore>1brick", "settlement@0"], {"offer:1ore>1brick"}, partner=WHITE,
                            offers_left=2, partner_hand={**mate, "brick": 1})
    assert not any(i.startswith("can't afford") for s in check["steps"] for i in s.get("issues", []))

    game, red, _ = two_partners()  # closed hands, the default
    assert "Your partner WHITE's hand" not in red.messages(game, game.playable_actions, "")[1]["content"]
    assert "your own cards only" in red.system_prompt


def test_analyze_threats_points_at_the_leading_opponent_and_spares_the_team():
    game = bot_game(4)
    for _ in range(160):
        game.play_tick()
    colors, board = game.state.colors, game.state.board
    me, partner = colors[0], colors[2]
    result = analyze_threats(game, me, partner=partner)
    assert result["leading_opponent"].split(":")[0] in {colors[1].value, colors[3].value}
    assert len(result["standings"]) == 4 and result["robber_targets"]
    for target in result["robber_targets"]:
        kind, (tile_id, victim) = parse_id(target["action"])
        tile = board.map.tiles_by_id[tile_id]
        owners = {board.buildings[n][0] for n in tile.nodes.values() if n in board.buildings}
        assert kind == "robber" and not owners & {me, partner} and owners
        assert victim is None or victim in {colors[1].value, colors[3].value}

    with_tool, _, _ = two_partners(cls=AgentPlayer, prompt_analyses=False)
    assert "analyze_threats" in [t["name"] for t in with_tool.state.players[0].tools]
    _, without, _ = two_partners(cls=AgentPlayer, threats=False, prompt_analyses=False)
    assert "analyze_threats" not in [t["name"] for t in without.tools]


def test_a_run_compares_open_hands_and_the_threats_tool(tmp_path):
    main(["--player", "agent", "--fake", "--partner", "same", "--open-hands", "both", "--threats", "both",
          "--games", "2", "--workers", "8", "--vps-to-win", "6", "--out", str(tmp_path)])
    records = load(list(tmp_path.glob("*_agent.jsonl")))
    assert {r["arm"] for r in records} == {"agent", "agent, open hands", "agent, no threats tool",
                                           "agent, open hands, no threats tool"}
    assert len(records) == 8 and all(r["structured_plan"] for r in records)
    assert "Agent (tools) minus Agent (tools), no threats tool, over 2 paired games" in report(records)
    choices = {"team_plan": [True, False], "trading": [True], "structured_plan": [True, False],
               "open_hands": [False], "threats": [True, False]}
    assert len(variants_for("agent", choices, team=True)) == 6  # without a team plan, its form doesn't matter
    assert len(variants_for("baseline", choices, team=True)) == 3  # and only the agent has the threats tool


def test_a_rewrite_keeps_a_field_someone_else_changed_since_the_writer_saw_the_plan():
    plan = SavedPlan()
    seen = plan.snapshot()  # an LLM player starts deciding
    assert plan.rewrite(RED, 3, {"objective": "RED: city on 12"}) == (["objective"], [])  # a person edits meanwhile
    assert plan.rewrite(WHITE, 3, {"objective": "WHITE's idea", "observations": "BLUE leads"}, base=seen) \
        == (["observations"], ["objective"])
    assert plan.fields == {"objective": "RED: city on 12", "observations": "BLUE leads", "reconsider_if": ""}
    assert (plan.by, plan.turn, plan.changes) == (WHITE, 3, 2)
    assert [(h["by"], h["changed"], h["kept"]) for h in plan.history] == [
        (RED, ["objective"], []), (WHITE, ["observations"], ["objective"])]
    assert plan.rewrite(RED, 4, {"objective": "RED: city on 12"}) == ([], [])  # no change, no history entry
    assert plan.changes == len(plan.history) == 2


def test_trading_and_the_team_plan_can_be_turned_off():
    def partners(seed, **switches):
        red = BaselinePlayer(RED, model="fake", responder=FakeModel(), teams=True, **switches)
        white = BaselinePlayer(WHITE, model="fake", responder=FakeModel(), teams=True, **switches)
        game = Game(seat_players(seed, red, [WeightedRandomPlayer(BLUE), WeightedRandomPlayer(ORANGE)], seed % 4, white),
                    seed=seed)
        return game, red, white

    game, red, white = partners(0, trading=False)
    assert red.saved is white.saved  # the plan is still shared
    assert "Trading with your partner" not in red.system_prompt and "Trading: with the bank only" in red.system_prompt
    assert "trade each other" not in red.system_prompt and "answer an offer" not in red.system_prompt
    assert red.offer_closed(game) == "Trading between partners is off in this game."
    while game.winning_color() is None and game.state.num_turns < 80:
        game.play_tick()
    assert red.stats["offers"] + white.stats["offers"] == 0
    assert not any(r.action.action_type == ActionType.OFFER_TRADE for r in game.state.action_records)

    game, red, white = partners(0, team_plan=False)
    assert not red.shares_plan and red.saved is not white.saved
    assert "team plan" not in red.system_prompt and "Trading with your partner" in red.system_prompt
    while game.winning_color() is None and game.state.num_turns < 80:
        game.play_tick()
    assert red.stats["offers"] + white.stats["offers"] > 0  # trading still works


def test_a_run_plays_each_game_with_and_without_the_team_features(tmp_path):
    main(["--player", "agent", "--fake", "--partner", "same", "--team-plan", "both", "--trades", "both",
          "--games", "2", "--workers", "8", "--vps-to-win", "6", "--out", str(tmp_path)])
    records = load(list(tmp_path.glob("*_agent.jsonl")))
    assert len(records) == 8 and len(list((tmp_path / "traces").glob("*.json"))) == 8
    assert {r["arm"] for r in records} == {"agent", "agent, no team plan", "agent, no trades",
                                           "agent, no team plan, no trades"}
    for r in records:
        assert r["shared_plan"] == r["team_plan"]
        if not r["trading"]:
            assert r["trades"] == r["trade_offers"] == 0
    assert {(r["seed"], r["seat"]) for r in records if r["arm"] == "agent"} == \
        {(r["seed"], r["seat"]) for r in records if r["arm"] == "agent, no team plan, no trades"}
    assert "Agent (tools) minus Agent (tools), no team plan, no trades, over 2 paired games" in report(records)
    with pytest.raises(SystemExit):
        main(["--player", "agent", "--fake", "--trades", "off", "--out", str(tmp_path)])


def test_offers_are_refused_outside_team_games():
    class Offers(FakeModel):
        @staticmethod
        def choose(prompt, board=""):
            return (["offer:1wood>1ore", "end_turn"] if "Your turn (you rolled" in prompt
                    else FakeModel.choose(prompt, board))

    player = BaselinePlayer(RED, model="fake", responder=Offers())
    game = Game(seat_players(2, player, [WeightedRandomPlayer(c) for c in (BLUE, WHITE, ORANGE)], 2), seed=2)
    while game.winning_color() is None and game.state.num_turns < 40:
        game.play_tick()
    assert player.stats["rejected_submissions"] > 0
    assert not any(r.action.action_type == ActionType.OFFER_TRADE for r in game.state.action_records)


def test_offer_ids():
    assert normalize("offer:1Brick + 1wood>2ORE") == "offer:1wood+1brick>2ore"
    assert parse_id("offer:1wood>2ore") == ("offer", ((1, 0, 0, 0, 0), (0, 0, 0, 0, 2)))
    assert is_action_id("accept_trade") and is_action_id("confirm_trade:white")
    assert not is_action_id("offer:0wood>1ore") and not is_action_id("offer:1wood>")
    assert action_id(None, offer_action(RED, (1, 0, 0, 0, 0), (0, 0, 0, 0, 2))) == "offer:1wood>2ore"
    assert cards_text((1, 0, 2, 0, 1)) == "1 wood, 2 sheep and 1 ore"


def test_analyze_actions_flags_robbing_the_partner():
    game = bot_game(0)
    while game.state.is_initial_build_phase:
        game.play_tick()
    me, partner = game.state.colors[0], game.state.colors[2]
    board = game.state.board
    tile = next(t for t in board.map.land_tiles.values() if t.resource is not None
                and any(board.buildings.get(n, (None,))[0] == partner for n in t.nodes.values()))
    aid = f"robber@{tile_name(tile)}:steal_{partner.value.lower()}"
    issues = analyze_actions(game, me, [aid], {aid}, partner=partner)["steps"][0]["issues"]
    assert "this steals from your partner" in issues
    assert "this blocks your partner's production" in issues
    offer = analyze_actions(game, me, ["offer:9wood>1ore"], set(), partner=partner, offers_left=2)
    assert any(i.startswith("you don't have") for i in offer["steps"][0]["issues"])


def test_a_quick_2_vs_2_run(tmp_path):
    main(["--player", "agent", "--fake", "--partner", "same", "--games", "2", "--workers", "2",
          "--vps-to-win", "6", "--out", str(tmp_path)])
    records = load(list(tmp_path.glob("*_agent.jsonl")))
    assert len(records) == 2
    for r in records:
        assert (r["partner"], r["teammate"], r["llm_players"], r["opponents"]) == ("same", "WHITE", 2, "W,F")
        assert r["won"] == (r["winner"] in ("RED", "WHITE"))
    for path in (tmp_path / "traces").glob("*.json"):
        assert json.loads(path.read_text())["partner"]["color"] == "WHITE"
    calls = load(list((tmp_path / "tool_calls").glob("*.jsonl")))
    for seed in {r["seed"] for r in records}:  # both partners' calls, in the order of the game
        rows = [c for c in calls if c["seed"] == seed]
        assert {c["color"] for c in rows} == {"RED", "WHITE"}
        assert [c["turn"] for c in rows] == sorted(c["turn"] for c in rows)
    with pytest.raises(SystemExit):
        main(["--player", "agent", "--fake", "--partner", "F", "--opponents", "W,W,F", "--out", str(tmp_path)])


def test_the_table_plays_a_2_vs_2_game():
    table = Table()
    table.seats = [Seat(RED, "Agent (offline stand-in)"), Seat(BLUE, "Random bot"),
                   Seat(WHITE, "Baseline (offline stand-in)"), Seat(ORANGE, "Random bot")]
    table.seed, table.delay, table.max_turns, table.teams = 5, 0, 150, True
    table.new_game()
    assert table.llm[RED].partner == WHITE and table.llm[WHITE].partner == RED
    assert table.team(ORANGE) == [BLUE, ORANGE]

    async def play():
        table.start()
        await table.task

    asyncio.run(play())
    assert table.finished and table.error is None


def test_the_agent_has_the_partner_offers_tool_in_2_vs_2_with_trading_unless_it_is_off():
    def agent(**settings):
        player = AgentPlayer(RED, model="fake", responder=FakeModel(), teams=True,
                             **({"prompt_analyses": False} | settings))
        Game(seat_players(0, player, [RandomPlayer(BLUE), RandomPlayer(ORANGE)], 0, RandomPlayer(WHITE)), seed=0)
        return player

    def names(player):
        return [t["name"] for t in player.tools]
    player = agent()
    assert "analyze_partner_offers" in names(player)
    player.point = ("turn", 9)
    assert "analyze_partner_offers lists offers to WHITE" in player.TASK
    player.point = ("pre_roll", 9)
    assert "analyze_partner_offers" not in player.TASK
    assert "analyze_partner_offers" not in names(agent(partner_offers=False))
    assert "analyze_partner_offers" not in names(agent(trading=False))
    solo = AgentPlayer(RED, model="fake", responder=FakeModel(), prompt_analyses=False)
    Game(seat_players(0, solo, [RandomPlayer(c) for c in (BLUE, WHITE, ORANGE)], 0), seed=0)
    assert "analyze_partner_offers" not in names(solo)


def test_the_partner_offers_setting_varies_only_the_agent_in_2_vs_2_with_trading():
    choices = {"team_plan": [True], "trading": [True], "structured_plan": [True], "open_hands": [False],
               "partner_offers": [True, False]}
    assert len(variants_for("agent", choices, team=True)) == 2
    assert len(variants_for("baseline", choices, team=True)) == 1
    assert len(variants_for("agent", choices | {"trading": [False]}, team=True)) == 1  # no trades, no offers
    assert len(variants_for("agent", choices, team=False)) == 1


def offering(meter, **kwargs):
    """The stand-in, except that on a main turn's first call it offers WHITE 1 of its most plentiful card."""
    import re
    from catan_agent.fake_llm import FakeResponse, submission
    meter.calls += 1
    prompt = kwargs["input"][1]["content"]
    if "DECISION: Your turn (you rolled" in prompt and "Note:" not in prompt:
        def cards(label):
            line = prompt.split(label, 1)[1].split("\n", 1)[0]
            return {r: int(n) for r, n in re.findall(r"(wood|brick|sheep|wheat|ore) (\d+)", line)}
        hand_now = cards("Your hand:")
        theirs = cards("Your partner WHITE's hand:") if "Your partner WHITE's hand:" in prompt else None
        give = max(hand_now, key=hand_now.get)
        get = next((r for r in hand_now if r != give and (theirs is None or theirs[r])), None)
        if hand_now[give] and get:  # with open hands, a card the partner holds, so they can accept
            return FakeResponse([submission([f"offer:1{give}>1{get}", "end_turn"])])
    return FakeResponse([submission(FakeModel.choose(prompt, kwargs["input"][0]["content"]))])


def offers_to(white_model, open_hands=False, **settings):
    red = AgentPlayer(RED, model="fake", responder=offering, teams=True, open_hands=open_hands, **settings)
    white = BaselinePlayer(WHITE, model="fake", responder=white_model, teams=True, open_hands=open_hands)
    game = Game(seat_players(1, red, [RandomPlayer(BLUE), RandomPlayer(ORANGE)], 0, white), seed=1)
    while game.winning_color() is None and game.state.num_turns < 40:
        game.play_tick()
    return red, [e["note"] for e in red.trace if e["note"]]


def test_the_agent_is_asked_again_after_its_partner_answers_an_offer():
    red, notes = offers_to(Refuses())
    assert red.stats["offers"] and red.stats["stops_for_new_info"] == red.stats["offers"]
    assert "WHITE declined your offer. Plan the rest of this decision again." in notes
    red, notes = offers_to(FakeModel(), open_hands=True)  # it accepts offers it can pay for: ask for what it holds
    accepted = [n for n in notes if n.startswith("WHITE accepted your offer: you gave 1 ")]
    assert accepted and red.stats["stops_for_new_info"] >= len(accepted)
    red, notes = offers_to(Refuses(), stop_after_new_info=False)  # off: the list goes on
    assert red.stats["offers"] and not red.stats["stops_for_new_info"]
    assert not any("your offer" in n for n in notes)
