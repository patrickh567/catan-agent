"""The models the LLM players can use, and how each one is reached.

Every request goes through the OpenAI SDK. OpenAI, DeepSeek and OpenRouter accept OpenAI's Responses API, which
the players speak; Anthropic, Moonshot (Kimi) and Google (Gemini) offer OpenAI-compatible chat completions, and
llm.py translates for them. A model goes to its own provider when that provider's key is set, and otherwise through
OpenRouter when OPENROUTER_API_KEY is set (one key for every model). CATAN_ROUTE=openrouter tries OpenRouter first.

  python -m catan_agent.models                    # every model: where it would go, its list price, missing keys
  python -m catan_agent.models --check            # a two-step tool-call exchange with each model you have a key for
  python -m catan_agent.models --check kimi-k3    # just that one

Names that aren't listed still work: claude-*, deepseek-*, kimi-* and gemini-* go to that provider, a name with a
slash (openai/gpt-6-luna) goes to OpenRouter as it is, and anything else goes to OpenAI. Prices are in USD per
million tokens (input, cached input, output), as the providers listed them on PRICES_AS_OF; check their pages
before relying on them.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # explicit path: works when Python reads stdin

PRICES_AS_OF = "2026-11-17"
FORCE_ORDER = ("auto", "required", "named")  # how a model is made to call a given tool, weakest first


@dataclass(frozen=True)
class Provider:
    name: str
    label: str
    key: str  # the environment variable with its API key; <PREFIX>_BASE_URL overrides the URL
    base_url: str
    api: str  # "responses" (OpenAI's Responses API) or "chat" (chat completions, translated by llm.py)
    effort: str | None = "reasoning"  # how a reasoning effort is sent: "reasoning" (Responses API),
    #                                   "reasoning_effort" (chat completions), or None where it is ignored
    force: str = "named"  # the strongest forced tool call its API takes (see FORCE_ORDER)

    @property
    def prefix(self) -> str:  # OPENAI, ANTHROPIC, ...
        return self.key.removesuffix("_API_KEY")

    @property
    def custom_url(self) -> bool:
        return bool(os.getenv(f"{self.prefix}_BASE_URL"))

    @property
    def url(self) -> str:
        return os.getenv(f"{self.prefix}_BASE_URL") or self.base_url

    def api_key(self) -> str:
        return os.getenv(self.key, "")


PROVIDERS = {p.name: p for p in [
    Provider("openai", "OpenAI", "OPENAI_API_KEY", "https://api.openai.com/v1", "responses"),
    # Anthropic's compatibility layer ignores reasoning_effort: Claude uses its own default effort.
    Provider("anthropic", "Anthropic", "ANTHROPIC_API_KEY", "https://api.anthropic.com/v1/", "chat", effort=None),
    Provider("deepseek", "DeepSeek", "DEEPSEEK_API_KEY", "https://api.deepseek.com", "responses"),
    # Kimi's documented tool_choice values are none, auto and required: no forcing one tool by name.
    Provider("moonshot", "Moonshot (Kimi)", "MOONSHOT_API_KEY", "https://api.moonshot.ai/v1", "chat", effort=None,
             force="required"),
    # Google's compatibility layer documents only tool_choice auto.
    Provider("google", "Google (Gemini)", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/",
             "chat", effort="reasoning_effort", force="auto"),
    Provider("openrouter", "OpenRouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1", "responses"),
]}


@dataclass(frozen=True)
class Model:
    name: str  # what --model, CATAN_MODELS and the viewer use
    label: str
    provider: str  # its own provider
    ids: dict  # provider -> that provider's name for the model: its own provider, and OpenRouter
    prices: dict  # provider -> (input, cached input, output), USD per million tokens
    force: str = "named"  # the strongest forced tool call the model itself accepts
    effort: bool = True  # False: the model sets its own reasoning effort on every route, and --effort is ignored
    reasons_when_forced: bool = True  # False: a forced tool call turns its reasoning off (Claude Haiku), so where
    #                                   an effort is sent, the call asks for the tool instead of forcing it
    note: str = ""


def _model(name, label, provider, own_id, router_id, own_price, router_price=None, **extra) -> Model:
    return Model(name, label, provider, {provider: own_id, "openrouter": router_id},
                 {provider: own_price, "openrouter": router_price or own_price}, **extra)


MODEL_LIST = [
    _model("gpt-5.6-luna", "GPT-5.6 Luna", "openai", "gpt-5.6-luna", "openai/gpt-5.6-luna", (0.20, 0.02, 1.20)),
    _model("gpt-5.4-nano", "GPT-5.4 nano", "openai", "gpt-5.4-nano", "openai/gpt-5.4-nano", (0.20, 0.02, 1.25)),
    _model("gpt-5.6-terra", "GPT-5.6 Terra", "openai", "gpt-5.6-terra", "openai/gpt-5.6-terra", (2.00, 0.20, 12.00)),
    _model("gpt-5.6-sol", "GPT-5.6 Sol", "openai", "gpt-5.6-sol", "openai/gpt-5.6-sol", (4.00, 0.40, 20.00),
           note="promotional price through at least 2026-11-21, normally $5 / $30"),
    _model("claude-haiku-5-5", "Claude Haiku 5.5", "anthropic", "claude-haiku-5-5", "anthropic/claude-haiku-5.5",
           (0.10, 0.01, 0.50), reasons_when_forced=False,
           note="own effort through Anthropic (default medium); forced tool calls only there, as they turn its "
                "reasoning off; prompts up to 100K tokens"),
    _model("claude-sonnet-5-5", "Claude Sonnet 5.5", "anthropic", "claude-sonnet-5-5", "anthropic/claude-sonnet-5.5",
           (2.00, 0.10, 10.00), force="auto", note="own effort through Anthropic (default high); no forced tool calls"),
    _model("claude-opus-5-5", "Claude Opus 5.5", "anthropic", "claude-opus-5-5", "anthropic/claude-opus-5.5",
           (4.00, 0.20, 20.00), force="auto",
           note="own effort through Anthropic (default medium); no forced tool calls"),
    _model("deepseek-v4.1-flash", "DeepSeek V4.1 Flash", "deepseek", "deepseek-flash", "deepseek/deepseek-v4.1-flash",
           (0.30, 0.006, 1.20), (0.051, 0.018, 0.567), note="DeepSeek's peak price; half off-peak"),
    _model("kimi-k3", "Kimi K3", "moonshot", "kimi-k3", "moonshotai/kimi-k3", (3.00, 0.30, 15.00),
           (0.192, 0.182, 16.00), force="required", effort=False, note="always reasons, at its own effort"),
    _model("gemini-3.8-flash", "Gemini 3.8 Flash", "google", "gemini-3.8-flash", "google/gemini-3.8-flash",
           (0.75, 0.075, 3.75), (0.825, 0.0825, 4.125), note="Google's price doubles on 2027-01-01"),
]
BY_NAME = {m.name: m for m in MODEL_LIST}
# First = default. Override with CATAN_MODELS=model-a,model-b
MODELS = [m.strip() for m in os.getenv("CATAN_MODELS", "").split(",") if m.strip()] or [m.name for m in MODEL_LIST]

# Names that aren't in MODEL_LIST: the provider by prefix, and what the model is assumed to accept.
PREFIXES = (("claude-", "anthropic"), ("deepseek-", "deepseek"), ("kimi-", "moonshot"), ("moonshot-", "moonshot"),
            ("gemini-", "google"))
OWN_EFFORT = ("kimi-", "moonshot-", "moonshotai/")  # set their own reasoning effort on every route
NO_NAMED_FORCE = {"claude-": "auto", "anthropic/": "auto", "kimi-": "required", "moonshot-": "required",
                  "moonshotai/": "required"}  # most current Claude models reject forced tool calls


class MissingKey(RuntimeError):
    pass


@dataclass(frozen=True)
class Route:
    """Where a model's requests go, and what they may ask for there."""
    name: str  # the model's name here
    provider: Provider
    model_id: str  # the provider's name for it
    force: str  # "named", "required" or "auto" (see FORCE_ORDER)
    effort: str | None  # how to send a reasoning effort, or None to leave it out
    prices: tuple | None

    @property
    def cache_key(self) -> bool:
        """OpenAI's prompt_cache_key: only OpenAI itself takes it, not a proxy."""
        return self.provider.name == "openai" and not self.provider.custom_url

    def describe(self) -> str:
        return self.provider.label + (f" at {self.provider.url}" if self.provider.custom_url else "")


def find(name: str) -> Model | None:
    return BY_NAME.get(name)


def own_effort(name: str) -> bool:
    """Whether the model sets its own reasoning effort on every route (Kimi)."""
    model = find(name)
    return not model.effort if model is not None else name.startswith(OWN_EFFORT)


def takes_effort(name: str) -> bool:
    """Whether the model's requests carry a reasoning effort, on the route it would take (the first one tried,
    when no key is set). Kimi sets its own everywhere. Claude sets its own through Anthropic's compatibility
    layer, which ignores the setting, and takes one through OpenRouter."""
    if own_effort(name):
        return False
    tried = candidates(name)
    provider = next((p for p, _ in tried if PROVIDERS[p].api_key()), tried[0][0])
    return PROVIDERS[provider].effort is not None


def effort_for(name: str, effort: str) -> str:
    """The effort a player with this model actually runs at: "" (the model's own) when it doesn't take one."""
    return effort if takes_effort(name) else ""


def candidates(name: str) -> list[tuple[str, str]]:
    """(provider, the provider's name for the model) pairs, in the order they're tried."""
    model = find(name)
    if model is not None:
        own, router = [(model.provider, model.ids[model.provider])], [("openrouter", model.ids["openrouter"])]
    elif "/" in name:
        own, router = [], [("openrouter", name)]
    else:
        own, router = [(next((p for prefix, p in PREFIXES if name.startswith(prefix)), "openai"), name)], []
    return router + own if os.getenv("CATAN_ROUTE", "").strip().lower() == "openrouter" else own + router


def needs(name: str) -> str:
    """The keys that would let this model run, e.g. "ANTHROPIC_API_KEY (Anthropic) or OPENROUTER_API_KEY (...)"."""
    return " or ".join(f"{PROVIDERS[p].key} ({PROVIDERS[p].label})" for p, _ in candidates(name))


def route(name: str) -> Route:
    """The first provider with a key set. Raises MissingKey if there is none."""
    for provider_name, model_id in candidates(name):
        provider = PROVIDERS[provider_name]
        if provider.api_key():
            model = find(name)
            effort = None if own_effort(name) else provider.effort
            own_force = model.force if model is not None else next(
                (force for prefix, force in NO_NAMED_FORCE.items() if name.startswith(prefix)), "named")
            if effort and model is not None and not model.reasons_when_forced:
                own_force = "auto"  # forcing the call would turn its reasoning off
            return Route(name, provider, model_id,
                         force=min(own_force, provider.force, key=FORCE_ORDER.index),
                         effort=effort,
                         prices=model.prices.get(provider.name) if model is not None else None)
    raise MissingKey(f"{name} needs {needs(name)}. Add it to .env (see .env.example).")


def available(name: str) -> bool:
    return any(PROVIDERS[p].api_key() for p, _ in candidates(name))


def price(name: str, provider: str | None = None) -> tuple | None:
    """List price for a model, through a provider (default: its own). None when unknown."""
    model = find(name)
    if model is None:
        return None
    return model.prices.get(provider or model.provider)


# ---- python -m catan_agent.models ----

def _usd(amount: float) -> str:
    return f"${amount:.2f}" if round(amount, 2) == amount else f"${amount:g}"


def listing() -> str:
    lines = [f"Prices: USD per million tokens (input / cached input / output), listed on {PRICES_AS_OF}.", ""]
    for name in dict.fromkeys(MODELS + [m.name for m in MODEL_LIST]):
        model = find(name)
        try:
            r = route(name)
            where, prices = f"via {r.describe()}", r.prices
        except MissingKey:
            where, prices = f"needs {needs(name)}", price(name)
        cost = " / ".join(_usd(p) for p in prices) if prices else "price unknown"
        note = f"; {model.note}" if model is not None and model.note else ""
        lines.append(f"{name:22} {where}")
        lines.append(f"{'':22} {cost}{note}")
    return "\n".join(lines)


CHECK_TOOLS = [
    {"type": "function", "name": name, "description": description, "strict": True,
     "parameters": {"type": "object", "properties": properties, "required": list(properties),
                    "additionalProperties": False}}
    for name, description, properties in [
        ("note", "Save a number.", {"value": {"type": "integer"}}),
        ("done", "Say that the test is finished.", {"ok": {"type": "boolean"}}),
    ]
]


def check(name: str) -> str:
    """Two calls, as a decision makes them: the model calls one tool, gets its result back with its own
    output, and calls a second tool. Costs a fraction of a cent."""
    from .llm import Meter, as_input, call_args, force, function_calls, respond, tool_output

    try:
        r = route(name)
    except MissingKey as error:
        return f"{name}: skipped. {error}"
    effort = {"reasoning": {"effort": "low"}} if r.effort else {}
    meter, started = Meter(), time.perf_counter()
    items = [{"role": "system", "content": "You are testing a tool-calling setup. Follow the instructions exactly."},
             {"role": "user", "content": "Call the note tool with value 7."}]
    try:
        first = respond(meter, model=name, input=items, tools=CHECK_TOOLS, tool_choice=force("note"),
                        max_output_tokens=4000, **effort)
        notes = [c for c in function_calls(first) if c.name == "note"]
        if not notes:
            return f"{name} via {r.describe()}: FAILED, no note call (text: {first.output_text[:120]!r})"
        items += as_input(first.output) + [tool_output(notes[0].call_id, {"saved": call_args(notes[0])})]
        items.append({"role": "user", "content": "Now call the done tool with ok true."})
        second = respond(meter, model=name, input=items, tools=CHECK_TOOLS, tool_choice=force("done"),
                         max_output_tokens=4000, **effort)
        if not any(c.name == "done" for c in function_calls(second)):
            return f"{name} via {r.describe()}: FAILED, no done call after the tool result " \
                   f"(text: {second.output_text[:120]!r})"
    except Exception as error:  # report every failure, then go on to the next model
        return f"{name} via {r.describe()}: FAILED, {type(error).__name__}: {str(error)[:300]}"
    served = ", ".join(sorted({str(getattr(resp, 'model', '') or '?') for resp in (first, second)}))
    return (f"{name} via {r.describe()}: OK in {time.perf_counter() - started:.1f}s, answered by {served}; "
            f"{meter.input_tokens:,} tokens in ({meter.cached_input_tokens:,} cached), {meter.output_tokens:,} out "
            f"({meter.reasoning_tokens:,} reasoning)")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="The models the LLM players can use, and where each would go.")
    parser.add_argument("--check", nargs="*", metavar="MODEL",
                        help="send a short tool-call exchange to these models (default: every model with a key)")
    args = parser.parse_args(argv)
    if args.check is None:
        print(listing())
        return
    names = args.check or [m.name for m in MODEL_LIST if available(m.name)]
    if not names:
        print("No model has a key: add one to .env (see .env.example).")
    for name in names:
        print(check(name), flush=True)


if __name__ == "__main__":
    main()
