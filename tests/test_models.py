"""Other models (models.py, llm.py), offline: each model goes to the right provider for the keys that are set, requests
are adapted to what each provider and model accepts, chat-completions providers are translated both ways with
their own fields kept for the next call, and runs and comparisons handle several models."""

import json
from types import SimpleNamespace

import pytest
from catanatron import Color, Game
from catanatron.players.weighted_random import WeightedRandomPlayer
from openai.types.chat import ChatCompletion

from catan_agent import llm
from catan_agent.fake_llm import legal_ids
from catan_agent.llm import Meter, adapt, as_input, call_args, force, function_calls, respond, tool_output
from catan_agent.models import (CHECK_TOOLS, PRICES_AS_OF, PROVIDERS, MissingKey, available, check, effort_for, listing,
                                route)
from catan_agent.players import BaselinePlayer
from catan_agent.seating import seat_players
from eval.compare import load, report
from eval.run import main

from conftest import COLORS
from test_compare import record


@pytest.fixture
def keys(monkeypatch):
    """No provider keys, base URLs or route preference from the developer's environment; set_keys adds some."""
    for provider in PROVIDERS.values():
        monkeypatch.delenv(provider.key, raising=False)
        monkeypatch.delenv(f"{provider.prefix}_BASE_URL", raising=False)
    monkeypatch.delenv("CATAN_ROUTE", raising=False)

    def set_keys(*names):
        for name in names:
            monkeypatch.setenv(name, "test-key")
    return set_keys


def completion(model, calls=(), content=None, usage=None, extra=None, **message_fields) -> dict:
    """A chat completion as a provider sends it. calls: (id, name, args); extra goes on each tool call."""
    tool_calls = [{"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)},
                   **({"extra_content": extra} if extra else {})} for i, name, args in calls]
    return {"id": "chat-1", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop",
                         "message": {"role": "assistant", "content": content, "tool_calls": tool_calls or None,
                                     **message_fields}}],
            "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


class FakeChat:
    """Stands in for an OpenAI client pointed at a chat-completions provider: records requests, answers from a
    function of the request."""

    def __init__(self, answer):
        self.requests, self.answer = [], answer
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **params):
        self.requests.append(params)
        return ChatCompletion.model_validate(self.answer(params))


def scripted(monkeypatch, *replies) -> FakeChat:
    answers = iter(replies)
    fake = FakeChat(lambda params: next(answers))
    monkeypatch.setattr(llm, "client_for", lambda r: fake)
    return fake


# ---- where each model goes ----

def test_a_model_goes_to_its_own_provider_when_its_key_is_set(keys):
    keys("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY")
    sonnet = route("claude-sonnet-5-5")
    assert (sonnet.provider.name, sonnet.model_id, sonnet.force, sonnet.effort) == (
        "anthropic", "claude-sonnet-5-5", "auto", None)  # no forced tool calls; Claude keeps its own effort
    assert route("gpt-5.6-luna").provider.name == "openai" and route("gpt-5.6-luna").cache_key
    flash = route("deepseek-v4.1-flash")  # no DeepSeek key: through OpenRouter, under OpenRouter's name
    assert (flash.provider.name, flash.model_id) == ("openrouter", "deepseek/deepseek-v4.1-flash")
    assert flash.prices == (0.051, 0.018, 0.567)  # OpenRouter's price, not DeepSeek's


def test_openrouter_carries_every_model_and_can_be_preferred(keys, monkeypatch):
    keys("OPENROUTER_API_KEY")
    kimi = route("kimi-k3")
    assert (kimi.provider.name, kimi.model_id, kimi.force, kimi.effort) == (
        "openrouter", "moonshotai/kimi-k3", "required", None)
    assert route("claude-opus-5-5").force == "auto"  # the model's own limits hold on any route
    gemini = route("gemini-3.8-flash")  # OpenRouter can force a named tool, unlike Google's compatibility layer
    assert (gemini.force, gemini.effort) == ("named", "reasoning")
    assert not route("gpt-5.6-luna").cache_key  # OpenAI's cache key is for OpenAI only
    keys("OPENAI_API_KEY")
    assert route("gpt-5.6-luna").provider.name == "openai"
    monkeypatch.setenv("CATAN_ROUTE", "openrouter")
    assert route("gpt-5.6-luna").provider.name == "openrouter"


def test_a_model_without_a_key_says_which_keys_would_do(keys):
    keys("OPENAI_API_KEY")
    assert available("gpt-5.6-luna") and not available("claude-haiku-5-5")
    with pytest.raises(MissingKey, match=r"ANTHROPIC_API_KEY \(Anthropic\) or OPENROUTER_API_KEY \(OpenRouter\)"):
        route("claude-haiku-5-5")
    text = listing()
    assert PRICES_AS_OF in text and "via OpenAI" in text
    assert "needs MOONSHOT_API_KEY (Moonshot (Kimi)) or OPENROUTER_API_KEY (OpenRouter)" in text


def test_names_that_are_not_listed_go_by_their_prefix(keys, monkeypatch):
    keys("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "MOONSHOT_API_KEY", "OPENROUTER_API_KEY")
    fable = route("claude-fable-5-2")
    assert (fable.provider.name, fable.force, fable.prices) == ("anthropic", "auto", None)
    assert route("kimi-k3.1-pro").force == "required" and route("gemini-4-argon").provider.name == "google"
    slug = route("openai/gpt-6-luna")
    assert (slug.provider.name, slug.model_id) == ("openrouter", "openai/gpt-6-luna")
    assert route("gpt-6-luna").provider.name == "openai"
    assert effort_for("claude-fable-5-2", "low") == "" and effort_for("gpt-6-luna", "low") == "low"
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:4000")  # a proxy: no OpenAI cache key
    proxy = route("gpt-5.6-luna")
    assert not proxy.cache_key and proxy.describe() == "OpenAI at http://127.0.0.1:4000"


# ---- requests as each provider takes them ----

def request(model) -> dict:
    return {"model": model, "input": [{"role": "user", "content": "hi"}], "tools": [], "prompt_cache_key": "k",
            "reasoning": {"effort": "low"}, "tool_choice": force("submit_actions")}


def test_requests_are_adapted_to_each_provider_and_model(keys):
    keys("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "MOONSHOT_API_KEY", "GEMINI_API_KEY")
    assert adapt(route("gpt-5.6-luna"), request("gpt-5.6-luna")) == request("gpt-5.6-luna")  # as it was
    flash = adapt(route("deepseek-v4.1-flash"), request("deepseek-v4.1-flash"))
    assert flash["model"] == "deepseek-flash" and "prompt_cache_key" not in flash
    assert flash["reasoning"] == {"effort": "low"} and flash["tool_choice"] == force("submit_actions")
    sonnet = adapt(route("claude-sonnet-5-5"), request("claude-sonnet-5-5"))
    assert "reasoning" not in sonnet and "reasoning_effort" not in sonnet
    assert sonnet["tool_choice"] == "auto"  # Sonnet 5.5 rejects forced tool calls: asked for it instead
    assert sonnet["input"] == [{"role": "user", "content": "hi"}, {"role": "user", "content": "Call submit_actions now."}]
    haiku = adapt(route("claude-haiku-5-5"), request("claude-haiku-5-5"))
    assert haiku["tool_choice"] == force("submit_actions") and len(haiku["input"]) == 1
    kimi = adapt(route("kimi-k3"), request("kimi-k3"))
    assert kimi["tool_choice"] == "required" and kimi["input"][-1]["content"] == "Call submit_actions now."
    gemini = adapt(route("gemini-3.8-flash"), request("gemini-3.8-flash"))
    assert (gemini["reasoning_effort"], gemini["tool_choice"]) == ("low", "auto")


def test_claude_takes_the_effort_through_openrouter_and_is_asked_for_tools_there(keys):
    keys("OPENROUTER_API_KEY")
    for name in ("claude-haiku-5-5", "claude-sonnet-5-5", "anthropic/claude-fable-5.2"):
        sent = adapt(route(name), request(name))
        assert sent["reasoning"] == {"effort": "low"} and effort_for(name, "low") == "low"
        # A forced call would turn Claude's reasoning off: the call asks for the tool instead.
        assert sent["tool_choice"] == "auto" and sent["input"][-1]["content"] == "Call submit_actions now."
    assert adapt(route("kimi-k3"), request("kimi-k3")).get("reasoning") is None  # Kimi sets its own everywhere
    keys("ANTHROPIC_API_KEY")  # through Anthropic's compatibility layer, which ignores an effort: Claude's own
    assert effort_for("claude-haiku-5-5", "low") == "" and route("claude-haiku-5-5").force == "named"


def test_a_chat_provider_round_trip_keeps_what_it_needs_to_see_again(keys, monkeypatch):
    keys("GEMINI_API_KEY")
    fake = scripted(
        monkeypatch,
        completion("gemini-3.8-flash-001", calls=[("call_1", "note", {"value": 7})], reasoning_content="thinking",
                   extra={"google": {"thought_signature": "sig"}},
                   usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 150,
                          "prompt_tokens_details": {"cached_tokens": 60}}),
        completion("gemini-3.8-flash-001", calls=[("call_2", "done", {"ok": True})]))
    meter = Meter()
    items = [{"role": "system", "content": "rules"}, {"role": "user", "content": "Call note."}]
    first = respond(meter, model="gemini-3.8-flash", input=items, tools=CHECK_TOOLS, tool_choice=force("note"),
                    max_output_tokens=900, reasoning={"effort": "low"})
    sent = fake.requests[0]
    assert (sent["model"], sent["reasoning_effort"], sent["max_tokens"], sent["tool_choice"]) == (
        "gemini-3.8-flash", "low", 900, "auto")
    assert sent["messages"][-1] == {"role": "user", "content": "Call note now."}
    assert sent["tools"][0] == {"type": "function", "function": {  # chat form, without strict
        "name": "note", "description": "Save a number.", "parameters": CHECK_TOOLS[0]["parameters"]}}
    [call] = function_calls(first)
    assert (call.name, call_args(call), first.model) == ("note", {"value": 7}, "gemini-3.8-flash-001")
    # Thinking left out of completion_tokens still counts as output: 150 - 100 generated, 30 of it thinking.
    assert (meter.input_tokens, meter.cached_input_tokens, meter.output_tokens, meter.reasoning_tokens) == (100, 60, 50, 30)

    items += as_input(first.output) + [tool_output(call.call_id, {"saved": 7}), {"role": "user", "content": "Done?"}]
    respond(meter, model="gemini-3.8-flash", input=items, tools=CHECK_TOOLS, tool_choice="auto", max_output_tokens=900)
    messages = fake.requests[1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "user"]  # the call isn't repeated
    assert messages[2]["reasoning_content"] == "thinking"  # sent back as it came
    assert messages[2]["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig"}}
    assert messages[3] == {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"saved": 7})}


def test_a_player_decides_through_a_chat_provider(keys, monkeypatch):
    keys("ANTHROPIC_API_KEY")

    def first_legal_spot(params):
        spot = legal_ids(params["messages"][1]["content"])[0]
        return completion("claude-sonnet-5-5", calls=[("toolu_1", "submit_actions", {"actions": [spot]})])

    fake = FakeChat(first_legal_spot)
    monkeypatch.setattr(llm, "client_for", lambda r: fake)
    player = BaselinePlayer(Color.RED, model="claude-sonnet-5-5", effort="low")
    assert player.effort == ""  # Claude sets its own; records show that
    game = Game(seat_players(0, player, [WeightedRandomPlayer(c) for c in COLORS[1:]], 0), seed=0)
    while not player.trace:
        game.play_tick()
    [entry] = player.trace
    assert entry["plan"] and "fallback" not in entry
    sent = fake.requests[0]
    assert sent["tool_choice"] == "auto" and sent["messages"][-1]["content"] == "Call submit_actions now."
    assert sent["messages"][0]["role"] == "system" and "reasoning_effort" not in sent
    assert player.served == {"claude-sonnet-5-5": 1}


def test_check_runs_a_two_step_exchange(keys, monkeypatch):
    keys("MOONSHOT_API_KEY")
    fake = scripted(monkeypatch,
                    completion("kimi-k3", calls=[("c1", "note", {"value": 7})], reasoning_content="r"),
                    completion("kimi-k3", calls=[("c2", "done", {"ok": True})]))
    assert check("kimi-k3").startswith("kimi-k3 via Moonshot (Kimi): OK")
    assert fake.requests[0]["tool_choice"] == "required"
    assert fake.requests[1]["messages"][2]["reasoning_content"] == "r"
    assert check("claude-opus-5-5").startswith("claude-opus-5-5: skipped. claude-opus-5-5 needs ANTHROPIC_API_KEY")


# ---- runs, comparisons and the viewer ----

def test_a_run_with_two_models_plays_every_game_with_each(tmp_path, keys):
    main(["--player", "baseline", "--model", "gpt-5.6-luna", "claude-sonnet-5-5", "--fake", "--games", "2",
          "--vps-to-win", "4", "--out", str(tmp_path)])
    [results] = tmp_path.glob("*_baseline.jsonl")
    records = load([results])
    assert sorted((r["seed"], r["arm"], r["effort"]) for r in records) == [
        (0, "baseline, claude-sonnet-5-5", ""), (0, "baseline, gpt-5.6-luna", "low"),
        (1, "baseline, claude-sonnet-5-5", ""), (1, "baseline, gpt-5.6-luna", "low")]
    assert {r["provider"] for r in records} == {"offline"} and all(r["served_models"] == [] for r in records)
    assert len(list((tmp_path / "traces").glob("*.json"))) == 4  # one per game and model


def test_a_run_stops_before_playing_when_a_model_has_no_key(tmp_path, keys, capsys):
    keys("OPENAI_API_KEY")
    with pytest.raises(SystemExit):
        main(["--player", "baseline", "--model", "gpt-5.6-luna", "kimi-k3", "--out", str(tmp_path)])
    assert "kimi-k3 needs MOONSHOT_API_KEY (Moonshot (Kimi)) or OPENROUTER_API_KEY (OpenRouter)" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.jsonl"))


def test_cost_per_game_uses_each_models_list_price():
    luna = [record("baseline", s, won=False, vp=5) | {"model": "gpt-5.6-luna", "served_models": ["gpt-5.6-luna-0709"]}
            for s in range(3)]
    sonnet = [record("baseline", s, won=False, vp=6) | {"model": "claude-sonnet-5-5", "provider": "anthropic",
                                                         "effort": ""} for s in range(3)]
    text = report(luna + sonnet)
    # 10,000 input and 1,000 output tokens a game: $0.0032 with Luna, $0.030 with Sonnet
    assert "Cost per game, list (USD)" in text and "0.003" in text and "0.030" in text
    assert "+0.027" in text  # the paired difference
    assert "Models that answered" in text and "gpt-5.6-luna-0709" in text and "not recorded" in text
    assert "Cost per game" not in report([record("baseline", s, won=False, vp=5) for s in range(3)])  # model "m"


def test_the_viewer_lists_models_and_the_keys_missing_ones_need(keys):
    from catan_agent import viewer

    keys("OPENAI_API_KEY")
    options = viewer.model_options()
    assert options["gpt-5.6-luna"] == "gpt-5.6-luna"
    assert options["claude-sonnet-5-5"] == "claude-sonnet-5-5 (needs ANTHROPIC_API_KEY or OPENROUTER_API_KEY)"
