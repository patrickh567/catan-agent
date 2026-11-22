"""OpenAI SDK clients for every provider, a translation for the providers that only offer chat completions, and a
usage meter (same conventions as codenames-coach/codenames/llm.py).

Which provider a model goes to, and with which key, comes from models.py and the keys in the environment (or .env
in the repo root; see .env.example). The players always speak OpenAI's Responses API. Requests to providers that
accept it (OpenAI, DeepSeek, OpenRouter) go out as they are, after small adjustments (`adapt`). For the others
(Anthropic, Moonshot, Google) `respond` sends chat completions and returns a reply the players read the same way.
A chat reply keeps the provider's own assistant message and sends it back unchanged on the next call of the same
decision, so fields a provider needs to see again (Kimi's reasoning_content, Gemini's thought signatures) survive.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import openai
from openai import OpenAI

from .models import MODELS, Route, route  # noqa: F401  (MODELS: the model names, re-exported)

_clients: dict[tuple, OpenAI] = {}
_clients_lock = threading.Lock()  # games run in threads


def out_of_credits(error: Exception) -> bool:
    """Whether the provider refused a call because the account can't pay: OpenAI's insufficient_quota, sent as a
    429 ("You have no credits remaining", or "You exceeded your current quota")."""
    message = str(error).lower()
    return (getattr(error, "code", None) == "insufficient_quota" or "insufficient_quota" in message
            or "no credits remaining" in message or "exceeded your current quota" in message)


def recoverable(error: Exception) -> bool:
    """Whether a failed model call should count as an API error for that one call, rather than stop the run:
    a transient failure (after the SDK's own retries), or a prompt the provider's usage-policy filter refused.
    The filter misfires on some positions, where the robber steals and blocks; one flagged prompt once stopped
    a 1,200-run evaluation at run 955. Setup errors (a bad key or model, a malformed request) still raise, and so
    does an account out of credits: a 429 like a rate limit, but no wait fixes it, and a run that played on would
    fill its games with fallbacks (12 of a 400-game run were, before this)."""
    if isinstance(error, openai.RateLimitError) and out_of_credits(error):
        return False
    if isinstance(error, (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)):
        return True
    return isinstance(error, openai.BadRequestError) and (
        getattr(error, "code", None) == "invalid_prompt" or "flagged" in str(error).lower())


def backend(model: str | None = None) -> str:
    """Where a model's requests go, e.g. "OpenAI" or "OpenRouter"."""
    return route(model or MODELS[0]).describe()


def client_for(r: Route) -> OpenAI:
    provider = r.provider
    key = (provider.name, provider.url, provider.api_key())
    with _clients_lock:
        if key not in _clients:
            headers = {}
            if provider.name == "anthropic" and os.getenv("ANTHROPIC_WORKSPACE_ID"):  # keys not scoped to a workspace
                headers["anthropic-workspace-id"] = os.environ["ANTHROPIC_WORKSPACE_ID"]
            _clients[key] = OpenAI(api_key=provider.api_key(), base_url=provider.url, default_headers=headers or None)
        return _clients[key]


@dataclass
class Meter:
    """Counts model calls, tokens and wall time; snapshot/since give per-decision numbers."""
    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0  # includes reasoning tokens
    reasoning_tokens: int = 0
    seconds: float = 0.0

    def snapshot(self) -> dict:
        return asdict(self)

    def since(self, before: dict) -> dict:
        now = self.snapshot()
        return {k: round(now[k] - before[k], 2) for k in now}


def respond(meter: Meter, **kwargs):
    """One model call, timed and metered. kwargs are Responses API parameters, with this project's model names."""
    r = route(kwargs["model"])
    kwargs = adapt(r, kwargs)
    t0 = time.perf_counter()
    if r.provider.api == "chat":
        resp = chat_respond(client_for(r), **kwargs)
    else:
        resp = client_for(r).responses.create(**kwargs)
    meter.calls += 1
    meter.seconds += time.perf_counter() - t0
    usage = resp.usage
    if usage:
        meter.input_tokens += usage.input_tokens or 0
        meter.output_tokens += usage.output_tokens or 0
        meter.cached_input_tokens += getattr(usage.input_tokens_details, "cached_tokens", 0) or 0
        meter.reasoning_tokens += getattr(usage.output_tokens_details, "reasoning_tokens", 0) or 0
    return resp


def adapt(r: Route, kwargs: dict) -> dict:
    """The request as the route's provider takes it: its name for the model, OpenAI's cache key only for OpenAI,
    the reasoning effort the provider's way (or not at all), and a forced tool call the model accepts. A model
    that can't be forced to call a tool by name gets tool_choice "required" or "auto", and a closing user message
    asking for that tool."""
    kwargs = dict(kwargs, model=r.model_id)
    if not r.cache_key:
        kwargs.pop("prompt_cache_key", None)
    effort = (kwargs.pop("reasoning", None) or {}).get("effort")
    if effort and r.effort == "reasoning":
        kwargs["reasoning"] = {"effort": effort}
    elif effort and r.effort == "reasoning_effort":
        kwargs["reasoning_effort"] = effort
    choice = kwargs.get("tool_choice")
    if isinstance(choice, dict) and choice.get("type") == "function" and r.force != "named":
        kwargs["tool_choice"] = r.force
        kwargs["input"] = [*kwargs["input"], {"role": "user", "content": f"Call {choice['name']} now."}]
    return kwargs


# ---- chat completions, for providers without the Responses API ----

REPLY_ONLY = ("refusal", "audio", "annotations", "function_call")  # fields of a reply message not sent back


class Item(SimpleNamespace):
    """An output item of a translated chat reply, read like a Responses output item."""

    def model_dump(self, **_) -> dict:
        return dict(vars(self))


def chat_respond(client: OpenAI, *, model: str, input: list, tools: list | None = None, tool_choice=None,
                 max_output_tokens: int | None = None, reasoning_effort: str | None = None):
    params = {"model": model, "messages": chat_messages(input)}
    if tools:
        params["tools"] = [chat_tool(t) for t in tools]
        if tool_choice is not None:
            params["tool_choice"] = chat_tool_choice(tool_choice)
    if max_output_tokens:
        params["max_tokens"] = max_output_tokens
    if reasoning_effort:
        params["reasoning_effort"] = reasoning_effort
    return chat_reply(client.chat.completions.create(**params))


def chat_messages(items: list[dict]) -> list[dict]:
    """Responses input items as chat messages. A chat reply's own message goes back as it came; its function
    calls are inside it."""
    messages, calls = [], []

    def flush():  # function calls that didn't come from a chat reply: one assistant message
        if calls:
            messages.append({"role": "assistant", "tool_calls": [
                {"id": c["call_id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls]})
            calls.clear()

    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            if not item.get("chat_echo"):
                calls.append(item)
            continue
        flush()
        if kind == "chat_message":
            messages.append(item["message"])
        elif kind == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]})
        elif kind in (None, "message") and item.get("role"):
            role = "system" if item["role"] == "developer" else item["role"]
            messages.append({"role": role, "content": _text(item.get("content"))})
        # Other Responses items (reasoning) have no chat form.
    flush()
    return messages


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or [] if isinstance(part, dict))


def chat_tool(tool: dict) -> dict:
    """A Responses function tool as chat completions take it. strict stays out: not every provider accepts it,
    and the players check every submission anyway."""
    return {"type": "function", "function": {k: tool[k] for k in ("name", "description", "parameters") if k in tool}}


def chat_tool_choice(choice):
    if isinstance(choice, dict) and choice.get("type") == "function":
        return {"type": "function", "function": {"name": choice["name"]}}
    return choice


def chat_reply(completion):
    """A chat completion read like a Responses reply: output items, output_text, usage and model."""
    message = completion.choices[0].message if completion.choices else None
    output, text = [], ""
    if message is not None:
        text = message.content or ""
        sent_back = {k: v for k, v in message.model_dump(exclude_none=True).items() if k not in REPLY_ONLY}
        sent_back["role"] = "assistant"
        if not sent_back.get("content"):
            sent_back.pop("content", None)  # some providers reject an empty text part
        if sent_back.get("content") or sent_back.get("tool_calls"):
            output.append(Item(type="chat_message", message=sent_back))
        for call in message.tool_calls or []:
            function = getattr(call, "function", None)
            if function is not None:
                output.append(Item(type="function_call", call_id=call.id, name=function.name,
                                   arguments=function.arguments or "{}", chat_echo=True))
    return SimpleNamespace(model=completion.model, output=output, output_text=text, usage=chat_usage(completion.usage))


def chat_usage(usage):
    """Chat usage in the Responses shape. Output counts every generated token: where a provider leaves thinking
    out of completion_tokens, the total shows it."""
    if usage is None:
        return None
    prompt, completion = usage.prompt_tokens or 0, usage.completion_tokens or 0
    generated = max(completion, (getattr(usage, "total_tokens", 0) or 0) - prompt)
    reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
    cached = (getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0)
              or getattr(usage, "cached_tokens", 0) or 0)  # Moonshot reports it at the top level
    return SimpleNamespace(input_tokens=prompt, output_tokens=generated,
                           input_tokens_details=SimpleNamespace(cached_tokens=cached),
                           output_tokens_details=SimpleNamespace(reasoning_tokens=max(reasoning, generated - completion)))


# ---- helpers the players use ----

def as_input(output_items) -> list[dict]:
    # Re-send plain dicts, not SDK objects (the objects carry fields some proxies reject).
    return [o.model_dump(by_alias=True, exclude_none=True) for o in output_items]


def function_calls(resp) -> list:
    return [o for o in resp.output if o.type == "function_call"]


def call_args(call) -> dict:
    try:
        args = json.loads(call.arguments or "{}")
        return args if isinstance(args, dict) else {}
    except json.JSONDecodeError:
        return {}


def tool_output(call_id: str, result) -> dict:
    return {"type": "function_call_output", "call_id": call_id, "output": json.dumps(result)}


def force(tool_name: str) -> dict:
    return {"type": "function", "name": tool_name}
