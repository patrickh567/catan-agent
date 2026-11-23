"""The players run whole games with an offline stand-in model; budgets and the fallback hold."""

import re
from collections import defaultdict

import httpx
import openai
import pytest
from catanatron import Color, Game, RandomPlayer
from catanatron.models.enums import Action, ActionType
from catanatron.state_functions import get_player_freqdeck
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer

from catan_agent.actions import describe
from catan_agent.analysis import analyze_actions
from catan_agent.boardinfo import edge
from catan_agent.fake_llm import FakeModel, FakeResponse, legal_ids, submission
from catan_agent.players import AgentPlayer, AnalysesBaselinePlayer, BaselinePlayer, ReplanPlayer
from catan_agent.seating import seat_players

from conftest import COLORS, bot_game


def play(player, seed=3, max_turns=300):
    opponents = [WeightedRandomPlayer(Color.BLUE), WeightedRandomPlayer(Color.WHITE),
                 ValueFunctionPlayer(Color.ORANGE)]
    game = Game(seat_players(seed, player, opponents, seed % 4), seed=seed)
    while game.winning_color() is None and game.state.num_turns < max_turns:
        game.play_tick()
    return game


def calls_per_decision_point(player) -> dict:
    calls = defaultdict(int)
    for entry in player.trace:
        calls[tuple(entry["point"])] += sum(step["type"] == "model_call" for step in entry["steps"])
    return calls


@pytest.mark.parametrize("cls, settings", [(BaselinePlayer, {}), (AgentPlayer, {}),
                                           (AgentPlayer, {"prompt_analyses": False})])
def test_plays_a_whole_game_with_the_fake_model(cls, settings):
    player = cls(Color.RED, model="fake", responder=FakeModel(), **settings)
    game = play(player)
    stats = player.stats
    assert game.winning_color() is not None or game.state.num_turns >= 300
    assert stats["decision_points"] > 10
    most = (getattr(player, "race_budget", None) or player.budget).model_calls  # more in a close race
    assert max(calls_per_decision_point(player).values()) <= most
    if cls is AgentPlayer and settings:  # every analysis a tool: the stand-in calls two
        assert stats["analysis_calls"] > 0 and not stats["analyses_in_prompt"]
    elif cls is AgentPlayer:  # the analyses that need no input are in the prompt (the default)
        assert stats["analyses_in_prompt"] > stats["decision_points"]


def test_later_steps_of_a_list_play_without_another_model_call():
    prompts = []

    def scripted(meter, **kwargs):
        """Each setup placement: the first legal spot, plus a road to one of its neighbours."""
        meter.calls += 1
        system, prompt = kwargs["input"][0]["content"], kwargs["input"][1]["content"]
        prompts.append(prompt)
        spot = legal_ids(prompt)[0].split("@")[1]
        neighbour = re.search(rf"^  {spot}: .*; neighbours (\d+)", system, re.M)[1]
        return FakeResponse([submission([f"settlement@{spot}", f"road@{spot}-{neighbour}"])])

    player = BaselinePlayer(Color.RED, model="fake", responder=scripted)
    game = Game(seat_players(0, player, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=0)
    while game.state.is_initial_build_phase:
        game.play_tick()
    assert len(prompts) == 2  # one model call per placement
    assert player.stats["planned_steps"] == 4  # each call's settlement and road were both played
    assert len({edge(*e) for e, c in game.state.board.roads.items() if c == Color.RED}) == 2


def test_a_model_that_never_submits_uses_the_budget_then_falls_back():
    def silent(meter, **kwargs):
        meter.calls += 1
        meter.output_tokens += 100
        return FakeResponse([])

    player = AgentPlayer(Color.RED, model="fake", responder=silent, close_race_budget=False)  # one budget throughout
    play(player, max_turns=30)
    assert player.stats["fallbacks"] >= player.stats["decision_points"] > 0
    assert set(calls_per_decision_point(player).values()) == {player.budget.model_calls}


def bad_request(message: str, code: str):
    """A responder that fails the way the API does when it refuses a request (HTTP 400)."""
    def respond(meter, **kwargs):
        response = httpx.Response(400, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
        raise openai.BadRequestError(message, response=response, body={"code": code, "message": message})
    return respond


def test_a_prompt_the_providers_filter_refuses_counts_as_an_api_error_and_falls_back():
    # The usage-policy filter misfires on some positions; one such refusal once stopped a 1,200-run evaluation.
    flagged = bad_request("Invalid prompt: your prompt was flagged as potentially violating our usage policy.",
                          "invalid_prompt")
    player = BaselinePlayer(Color.RED, model="fake", responder=flagged)
    play(player, max_turns=5)
    assert player.stats["api_errors"] == player.stats["decision_points"] > 0
    assert player.stats["fallbacks"] >= player.stats["decision_points"]
    steps = [step for entry in player.trace for step in entry["steps"]]
    assert steps and all(step["type"] == "api_error" and "BadRequestError" in step["error"] for step in steps)
    # Any other bad request is a setup error (a bad model name, a malformed request): it still stops the run.
    with pytest.raises(openai.BadRequestError):
        play(BaselinePlayer(Color.RED, model="fake", responder=bad_request("Unknown parameter: 'x'.",
                                                                           "unknown_parameter")), max_turns=5)


def test_a_failing_analysis_tool_is_counted_and_the_game_goes_on(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("a bug in a tool")
    for name in ("analyze_resources", "analyze_expansion", "analyze_actions", "analyze_threats"):
        monkeypatch.setattr(f"catan_agent.players.{name}", broken)
    player = AgentPlayer(Color.RED, model="fake", responder=FakeModel(), prompt_analyses=False)
    play(player, max_turns=60)
    assert player.stats["tool_errors"] == player.stats["analysis_calls"] > 0
    errors = [step for entry in player.trace for step in entry["steps"] if step["type"] == "tool_error"]
    assert errors and "a bug in a tool" in errors[0]["error"]


def test_an_account_out_of_credits_stops_the_game_and_a_rate_limit_does_not():
    def limited(message: str):
        def respond(meter, **kwargs):
            response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
            raise openai.RateLimitError(message, response=response, body={"message": message})
        return respond
    with pytest.raises(openai.RateLimitError):  # no wait helps: playing on would fill the game with fallbacks
        play(BaselinePlayer(Color.RED, model="fake", responder=limited(
            "Error code: 429 - You have no credits remaining. Add credits to continue using the API")), max_turns=5)
    player = BaselinePlayer(Color.RED, model="fake", responder=limited("Rate limit reached for requests"))
    play(player, max_turns=5)
    assert player.stats["api_errors"] == player.stats["decision_points"] > 0


def setup_with(cls, respond):
    """RED's two setup placements, played by `cls` with the scripted `respond`; returns the player."""
    player = cls(Color.RED, model="fake", responder=respond)
    game = Game(seat_players(0, player, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=0)
    while game.state.is_initial_build_phase:
        game.play_tick()
    return player


def test_the_replan_baseline_plans_again_where_the_baseline_falls_back():
    def scripted(meter, **kwargs):
        """A settlement, then a road that doesn't exist; asked again, a real one. Only submit_actions on offer."""
        meter.calls += 1
        assert [tool["name"] for tool in kwargs["tools"]] == ["submit_actions"]
        prompt = kwargs["input"][1]["content"]
        legal = legal_ids(prompt)
        return FakeResponse([submission([legal[0]] if "is not legal now" in prompt else [legal[0], "road@98-99"])])

    baseline, replan = setup_with(BaselinePlayer, scripted), setup_with(ReplanPlayer, scripted)
    assert baseline.stats["replans"] == replan.stats["replans"] == 2  # each placement's road wasn't legal
    assert baseline.stats["fallbacks"] == 2 and baseline.meter.calls == 2  # no call left: the fallback road
    assert replan.stats["fallbacks"] == 0 and replan.meter.calls == 4  # one more call each, and a real road
    assert replan.stats["analysis_calls"] == 0


def test_the_replan_baseline_gets_its_rejected_list_back_and_tries_again():
    seen = []

    def scripted(meter, **kwargs):
        meter.calls += 1
        seen.append(kwargs["input"])
        if len(seen) % 2:  # each prompt's first answer: a settlement that doesn't exist
            return FakeResponse([submission(["settlement@999"])])
        returned = [item for item in kwargs["input"] if isinstance(item, dict)
                    and item.get("type") == "function_call_output"]
        assert returned and "settlement@999 is not legal right now" in returned[-1]["output"]
        return FakeResponse([submission(legal_ids(kwargs["input"][1]["content"])[:1])])

    player = setup_with(ReplanPlayer, scripted)
    # Four prompts (two settlements, then each one's road, as the list ran out), each first answered wrongly
    assert player.stats["rejected_submissions"] == 4 and player.meter.calls == 8
    assert player.stats["fallbacks"] == 0


def test_an_illegal_first_action_is_rejected():
    def wrong(meter, **kwargs):
        meter.calls += 1
        return FakeResponse([submission(["settlement@999"])])

    player = BaselinePlayer(Color.RED, model="fake", responder=wrong)
    play(player, max_turns=20)
    assert player.stats["rejected_submissions"] > 0
    assert player.stats["fallbacks"] >= player.stats["rejected_submissions"]
    assert player.memory["objective"] == ""  # a rejected submission doesn't change the saved plan


def test_the_prompt_states_the_games_points_to_win():
    prompts = []

    def capture(meter, **kwargs):
        prompts.append(kwargs["input"][0]["content"])
        return FakeModel()(meter, **kwargs)

    player = BaselinePlayer(Color.RED, model="fake", responder=capture)
    game = Game(seat_players(0, player, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=0, vps_to_win=6)
    game.play_tick()
    assert "The first player to 6 victory points wins." in prompts[0]


def test_the_rules_say_what_each_development_card_does():
    solo = BaselinePlayer(Color.RED, model="fake", responder=FakeModel())
    Game(seat_players(0, solo, [RandomPlayer(c) for c in COLORS[1:]], 0), seed=0)
    for effect in ("knight (see Robber; played knights count toward largest army)",
                   "road building (build 2 roads for free)",
                   "year of plenty (take any 2 resource cards from the bank)",
                   "monopoly (name a resource: every other player gives you all their cards of it)",
                   "victory point (1 VP, counted automatically)"):
        assert effect in solo.system_prompt
    # Catanatron's monopoly takes from every other player: in 2 vs 2, from the partner too
    team = BaselinePlayer(Color.RED, model="fake", responder=FakeModel(), teams=True)
    game = Game(seat_players(0, team, [RandomPlayer(Color.BLUE), RandomPlayer(Color.ORANGE)], 0,
                             RandomPlayer(Color.WHITE)), seed=0)
    assert "every other player, WHITE included, gives you all their cards of it" in team.system_prompt
    monopoly = Action(Color.RED, ActionType.PLAY_MONOPOLY, "ORE")
    assert describe(game, Color.RED, monopoly, Color.WHITE) == \
        "monopoly: take every ore the other players hold, your partner WHITE's included"
    assert describe(game, Color.RED, monopoly) == "monopoly: take every ore the other players hold"


def test_the_rules_say_what_happens_when_a_step_cant_be_played():
    prompts = {}
    for cls in (BaselinePlayer, ReplanPlayer, AgentPlayer):
        player = cls(Color.RED, model="fake", responder=FakeModel(), teams=True)
        Game(seat_players(0, player, [RandomPlayer(Color.BLUE), RandomPlayer(Color.ORANGE)], 0,
                          RandomPlayer(Color.WHITE)), seed=0)
        prompts[cls] = player.system_prompt
    # The baseline has one call per decision, so it is never asked again: the fallback plays the rest
    assert ("You get one model call per decision: if a step turns out not to be legal when its turn comes, or your "
            "list ends before the decision is finished, the rest of the decision is played by default moves "
            "(end_turn when it is legal, otherwise the first legal action listed).") in prompts[BaselinePlayer]
    assert "asked again" not in prompts[BaselinePlayer]
    for cls in (ReplanPlayer, AgentPlayer):  # four calls: asked again while they last
        assert "you will be asked again, up to 4 model calls per decision; after that" in prompts[cls]
    # A declined offer promises no new call either
    assert "if not, your list goes on anyway, and a later step that needed the cards won't be legal" \
        in prompts[BaselinePlayer]


def test_the_rules_state_the_piece_limits():
    # Catanatron's supply: 15 roads, 5 settlements, 4 cities, and a city returns its settlement
    player = BaselinePlayer(Color.RED, model="fake", responder=FakeModel())
    Game(seat_players(0, player, [RandomPlayer(c) for c in COLORS[1:]], 0), seed=0)
    assert ("Each player has 15 roads, 5 settlements and 4 cities to build; a city puts its settlement back in "
            "your supply.") in player.system_prompt


def test_the_rules_state_the_setup_order_and_the_second_settlements_cards():
    player = BaselinePlayer(Color.RED, model="fake", responder=FakeModel())
    game = Game(seat_players(0, player, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=0)
    assert "then, in reverse seat order, a second settlement and road" in player.system_prompt
    assert "Your second settlement gives you one card from each tile around it" in player.system_prompt
    # As Catanatron plays it: seat order, then reversed, so the last seat places twice in a row
    placers = []
    while game.state.is_initial_build_phase:
        if game.state.current_prompt.name == "BUILD_INITIAL_SETTLEMENT":
            placers.append(game.state.current_color())
        game.play_tick()
    seats = game.state.colors
    assert placers == [*seats, *reversed(seats)]


def test_seat_placement_puts_the_player_where_asked():
    for seed in range(12):
        for seat in range(4):
            player = RandomPlayer(Color.RED)
            opponents = [RandomPlayer(c) for c in COLORS[1:]]
            game = Game(seat_players(seed, player, opponents, seat), seed=seed)
            assert game.state.colors[seat] == Color.RED


def test_analyze_actions_flags_problems():
    game = bot_game(0)
    me = game.state.current_color()
    report = analyze_actions(game, me, ["city@0", "road@0-99", "settlement@999"], legal_ids=set())
    issues = [issue for step in report["steps"] for issue in step.get("issues", [])]
    assert "not legal right now" in issues
    assert any("no road segment" in issue or "not a valid" in issue for issue in issues)
    assert "there is no spot 999 to build on" in issues  # a spot that isn't on the board
    assert report["all_steps_ok"] is False


def test_the_agent_has_the_discards_tool_unless_it_is_off_and_is_pointed_to_it_at_a_discard():
    # A discard decision from a bot game: the first position where the player to act must discard
    from conftest import snapshots
    game = next(g for g in snapshots(range(20), every=1) if g.state.is_discarding)
    me = game.state.current_color()
    player = AgentPlayer(me, model="fake", responder=FakeModel(), prompt_analyses=False)
    player.point = ("discard", game.state.num_turns)
    assert "analyze_discards" in [t["name"] for t in player.tools]
    assert "To choose your discards, analyze_discards ranks the cards to keep." in player.TASK
    for kind in ("setup", "pre_roll", "turn", "off_turn"):  # only at a discard
        player.point = (kind, game.state.num_turns)
        assert "analyze_discards ranks" not in player.TASK
    off = AgentPlayer(me, model="fake", responder=FakeModel(), discards=False, prompt_analyses=False)
    assert "analyze_discards" not in [t["name"] for t in off.tools]


def test_the_agent_has_every_tool_without_analyses_in_its_prompt_and_each_setting_removes_its_own():
    def names(**settings):
        return [t["name"] for t in AgentPlayer(Color.RED, model="fake", responder=FakeModel(),
                                               **({"prompt_analyses": False} | settings)).tools]
    everything = names()
    assert {"analyze_resources", "analyze_expansion", "analyze_threats", "analyze_hands", "analyze_turns_to_win",
            "analyze_discards", "analyze_actions", "compare_lists", "submit_actions"} <= set(everything)
    for setting, tool in (("threats", "analyze_threats"), ("hands", "analyze_hands"),
                          ("turns_to_win", "analyze_turns_to_win"), ("discards", "analyze_discards"),
                          ("compare_lists", "compare_lists")):
        assert set(everything) - set(names(**{setting: False})) == {tool}


def test_the_baseline_with_analyses_shows_what_each_analysis_returns_and_calls_no_tools():
    import json as json_module
    calls = []

    def capture(meter, **kwargs):
        calls.append(kwargs)
        return FakeModel()(meter, **kwargs)

    player = AnalysesBaselinePlayer(Color.RED, model="fake", responder=capture)
    play(player, max_turns=50)
    assert all([t["name"] for t in c["tools"]] == ["submit_actions"] for c in calls)
    assert max(calls_per_decision_point(player).values()) == 1
    assert "- analyze_hands: Every other player's resource cards" in player.system_prompt
    assert "analyze_actions" not in player.system_prompt  # it checks a list: there is none before the call
    shown = [e for e in player.trace if "analyses_in_prompt" in e]
    assert shown and player.stats["analyses_in_prompt"] == sum(len(e["analyses_in_prompt"]) for e in shown)
    discards = [e for e in shown if e["point"][0] == "discard"]
    assert all("analyze_discards" in e["analyses_in_prompt"] for e in discards)
    assert not any("analyze_discards" in e["analyses_in_prompt"] for e in shown if e["point"][0] != "discard")
    # Each line is the analysis itself, as the agent would get it from the tool
    game = Game(seat_players(0, player, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=0)
    user = player.messages(game, game.playable_actions, "")[1]["content"]
    lines = dict(line.split(": ", 1) for line in user.split("ANALYSES of this position", 1)[1].splitlines()[1:]
                 if line.startswith("analyze_"))
    functions = player.analyses(game, None)
    assert lines and all(json_module.loads(text) == functions[name]({}) for name, text in lines.items())
    # The agent's settings turn analyses off here too
    off = AnalysesBaselinePlayer(Color.RED, model="fake", responder=FakeModel(), hands=False, turns_to_win=False)
    game = Game(seat_players(0, off, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=0)
    user = off.messages(game, game.playable_actions, "")[1]["content"]
    assert "analyze_hands" not in user + off.system_prompt and "analyze_turns_to_win" not in off.system_prompt


def test_a_failing_analysis_in_the_prompt_is_counted_and_the_game_goes_on(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("a bug in a tool")
    monkeypatch.setattr("catan_agent.players.analyze_threats", broken)
    player = AnalysesBaselinePlayer(Color.RED, model="fake", responder=FakeModel())
    play(player, max_turns=30)
    assert player.stats["tool_errors"] > 0
    assert any(s["type"] == "tool_error" for e in player.trace for s in e["steps"])


def test_by_default_the_agent_sees_the_analyses_in_its_prompt_and_is_offered_only_the_list_check():
    prompts = []

    def capture(meter, **kwargs):
        prompts.append(([t["name"] for t in kwargs["tools"]], kwargs["input"][1]["content"]))
        return FakeModel()(meter, **kwargs)

    player = AgentPlayer(Color.RED, model="fake", responder=capture)
    play(player, max_turns=40)
    assert prompts and all(names == ["analyze_actions", "compare_lists", "submit_actions"] for names, _ in prompts)
    assert all("ANALYSES of this position" in user and "analyze_resources: {" in user for _, user in prompts)
    assert all("The analyses above are already run for this decision" in user for _, user in prompts)
    # Without them, the agent's prompt and task text are as before the setting existed
    off = AgentPlayer(Color.RED, model="fake", responder=FakeModel(), prompt_analyses=False)
    game = Game(seat_players(0, off, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=0)
    user = off.messages(game, game.playable_actions, "")[1]["content"]
    assert "ANALYSES of this position" not in user
    assert user.endswith("then call submit_actions. Simple decisions can be submitted right away. On your turn after "
                         "rolling, analyze_resources lists the builds that score the most points this turn.")


def test_analyze_actions_says_a_monopoly_takes_the_partners_cards_too():
    game = bot_game(0)
    me = game.state.current_color()
    partner = game.state.colors[(game.state.colors.index(me) + 2) % 4]
    effect = analyze_actions(game, me, ["play_monopoly:ore"], legal_ids=set(), partner=partner)["steps"][0]["effect"]
    assert effect.startswith(f"take every ore the other players hold, {partner.value} (your partner) included")


def test_the_agent_is_told_about_compare_lists_unless_it_is_off():
    player = AgentPlayer(Color.RED, model="fake", responder=FakeModel())
    assert "compare_lists compares 2 or 3 candidate lists" in player.TASK
    off = AgentPlayer(Color.RED, model="fake", responder=FakeModel(), compare_lists=False)
    assert "compare_lists" not in off.TASK and [t["name"] for t in off.tools] == ["analyze_actions", "submit_actions"]


def test_on_main_turns_the_agent_is_sent_to_compare_lists_unless_the_pointer_is_off():
    pointer = "when more than one list makes sense, compare them with compare_lists before you submit."
    for prompt_analyses in (True, False):
        player = AgentPlayer(Color.RED, model="fake", responder=FakeModel(), prompt_analyses=prompt_analyses,
                             compare_pointer=True)
        for kind in ("setup", "pre_roll", "discard", "off_turn"):
            player.point = (kind, 9)
            assert pointer not in player.TASK
        player.point = ("turn", 9)
        assert pointer in player.TASK
        player.compare_pointer = False  # off: the task text each version had before the pointer
        assert pointer not in player.TASK
        softer = "compare_lists scores each by the points and the rounds to win after it"
        assert (softer in player.TASK) == (not prompt_analyses)
    no_tool = AgentPlayer(Color.RED, model="fake", responder=FakeModel(), compare_lists=False, compare_pointer=True)
    no_tool.point = ("turn", 9)
    assert "compare_lists" not in no_tool.TASK
    default = AgentPlayer(Color.RED, model="fake", responder=FakeModel())  # the pointer is off by default
    default.point = ("turn", 9)
    assert pointer not in default.TASK


def robber_position_with_choices_after():
    """A bot-game position where the player to act moves the robber after a 7 and, whatever it steals, still has
    a choice to make after it (it can pay for a road and has somewhere to build one)."""
    from catanatron.models.enums import ActionPrompt
    from conftest import snapshots
    for game in snapshots(range(40), every=1):
        state = game.state
        if state.current_prompt != ActionPrompt.MOVE_ROBBER or state.is_initial_build_phase:
            continue
        me = state.current_color()
        cards = get_player_freqdeck(state, me)  # wood, brick, ...: a road stays affordable whatever is stolen
        if (any(a.value[1] is not None for a in game.playable_actions) and cards[0] and cards[1]
                and state.board.buildable_edges(me)):
            return game.copy()
    raise AssertionError("no such position in the bot games")


def stealing_decisions(cls, **settings):
    """The first two decisions of `cls` at that position, its list a steal then end_turn: its prompts."""
    game = robber_position_with_choices_after()
    me, prompts = game.state.current_color(), []

    def respond(meter, **kwargs):
        meter.calls += 1
        prompts.append(kwargs["input"][1]["content"])
        steal = next((a for a in legal_ids(prompts[-1]) if ":steal_" in a), None)
        return FakeResponse([submission([steal, "end_turn"] if steal else ["end_turn"])])
    player = cls(me, model="fake", responder=respond, **settings)
    game.state.players[game.state.colors.index(me)] = player
    player.before(game)
    game.execute(player.decide(game, game.playable_actions))
    player.decide(game, game.playable_actions)
    return player, prompts


def test_the_agent_is_asked_again_after_its_robber_steals_a_card():
    agent, prompts = stealing_decisions(AgentPlayer)
    assert len(prompts) == 2 and agent.stats["stops_for_new_info"] == 1
    assert re.search(r"Note: You stole 1 (wood|brick|sheep|wheat|ore) from [A-Z]+\. Plan the rest", prompts[1])
    # Off, or for a player the setting doesn't apply to, the list just goes on
    for cls, settings in ((AgentPlayer, {"stop_after_new_info": False}), (ReplanPlayer, {})):
        player, prompts = stealing_decisions(cls, **settings)
        assert len(prompts) == 1 and not player.stats["stops_for_new_info"], cls


def test_only_the_agent_is_told_it_is_asked_again_after_news():
    def rules(cls, **settings):
        player = cls(Color.RED, model="fake", responder=FakeModel(), teams=True, **settings)
        Game(seat_players(0, player, [RandomPlayer(Color.BLUE), RandomPlayer(Color.ORANGE)], 0,
                          RandomPlayer(Color.WHITE)), seed=0)
        return player.system_prompt
    news = "You are also asked again after your partner answers a trade offer and after your robber steals a card"
    assert news in rules(AgentPlayer) and "either way you are then asked again, with the answer" in rules(AgentPlayer)
    for text in (rules(AgentPlayer, stop_after_new_info=False), rules(ReplanPlayer), rules(BaselinePlayer)):
        assert news not in text and "if not, your list goes on anyway" in text


def test_in_a_close_race_the_agent_is_sent_to_compare_lists_that_win_or_slow_the_leader():
    from catan_agent.analysis import close_race
    close = "A player is within 2 points of winning. Before you submit, compare with compare_lists"
    game = Game(seat_players(0, RandomPlayer(Color.RED), [RandomPlayer(c) for c in COLORS[1:]], 0), seed=0,
                vps_to_win=4)
    while not close_race(game, Color.RED):  # play until someone has 2 points of the 4 to win
        game.play_tick()
    far = Game(seat_players(0, RandomPlayer(Color.RED), [RandomPlayer(c) for c in COLORS[1:]], 0), seed=0)
    assert not close_race(far, Color.RED)
    for prompt_analyses in (True, False):
        player = AgentPlayer(Color.RED, model="fake", responder=FakeModel(), prompt_analyses=prompt_analyses,
                             compare_pointer=True, close_race_pointer=True)
        for kind in ("turn", "pre_roll"):
            player.point, player.in_close_race = (kind, 9), True
            assert close in player.TASK and "On your turn after rolling, when more than one" not in player.TASK
            player.in_close_race = False
            assert close not in player.TASK
        player.point, player.in_close_race = ("discard", 9), True
        assert close not in player.TASK
        player.point = ("turn", 9)
        player.close_race_pointer = False  # off: the main-turn pointer as before
        assert close not in player.TASK and "On your turn after rolling, when more than one" in player.TASK
    no_tool = AgentPlayer(Color.RED, model="fake", responder=FakeModel(), compare_lists=False,
                          close_race_pointer=True)
    no_tool.point, no_tool.in_close_race = ("turn", 9), True
    assert "compare_lists" not in no_tool.TASK
    default = AgentPlayer(Color.RED, model="fake", responder=FakeModel())  # the pointer is off by default
    default.point, default.in_close_race = ("turn", 9), True
    assert close not in default.TASK


def test_each_decision_knows_whether_the_race_is_close():
    player = AgentPlayer(Color.RED, model="fake", responder=FakeModel())
    game = Game(seat_players(0, player, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=0, vps_to_win=4)
    while game.winning_color() is None and game.state.num_turns < 80:
        game.play_tick()
    assert 0 < player.stats["close_race_decisions"] < player.stats["decision_points"]


def test_in_a_close_race_a_decision_gets_the_larger_budget():
    def silent(meter, **kwargs):  # never submits: every decision uses its whole budget of calls
        meter.calls += 1
        meter.output_tokens += 100
        return FakeResponse([])

    def calls_used(**settings):
        player = AgentPlayer(Color.RED, model="fake", responder=silent, **settings)
        game = Game(seat_players(0, player, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=0, vps_to_win=4)
        while game.winning_color() is None and game.state.num_turns < 30:
            game.play_tick()
        return player, set(calls_per_decision_point(player).values())
    # with 4 to win, setup isn't a close race and every decision after it is
    player, used = calls_used(close_race_budget=True)
    assert used == {4, 6} and player.stats["close_race_decisions"] > 0
    assert "up to 4 model calls per decision (6 once a player is within 2 points of winning)" in player.system_prompt
    for settings in ({"close_race_budget": False}, {}):  # off, as by default
        player, used = calls_used(**settings)
        assert used == {4} and "once a player is within 2 points" not in player.system_prompt
    for cls in (ReplanPlayer, BaselinePlayer):  # the setting is the agent's
        other = cls(Color.RED, model="fake", responder=silent)
        assert other.race_budget is None


def test_the_task_text_states_the_decisions_budget():
    player = AgentPlayer(Color.RED, model="fake", responder=FakeModel(), close_race_budget=True)
    player.point = ("turn", 9)
    player.point_budget = player.race_budget
    assert "this decision allows 6 model calls and 10 analyses" in player.TASK
    player.point_budget = player.budget
    assert "this decision allows 4 model calls and 6 analyses" in player.TASK
