"""OpenAI SDK client and usage meter (same conventions as codenames-coach/codenames/llm.py).

The backend is chosen only by environment variables (or .env in the repo root; see .env.example):
  - OpenAI API: OPENAI_API_KEY=<your key>, and no OPENAI_BASE_URL
  - A proxy:    OPENAI_BASE_URL=<OpenAI-compatible URL that supports the Responses API>
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # explicit path: works when Python reads stdin
OPENAI_URL = "https://api.openai.com/v1"
# First = default. Override with CATAN_MODELS=model-a,model-b
MODELS = [m.strip() for m in os.getenv("CATAN_MODELS", "gpt-5.6-luna,gpt-5.4-nano,gpt-5.6-terra").split(",")
          if m.strip()]
_client: OpenAI | None = None


def backend() -> str:
    base = os.getenv("OPENAI_BASE_URL")
    return f"proxy at {base}" if base else "OpenAI API"


def client() -> OpenAI:
    global _client
    if _client is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set. Export it, or copy .env.example to .env and add it.")
        # An empty OPENAI_BASE_URL= line would otherwise give the SDK an empty URL.
        _client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or OPENAI_URL)
    return _client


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
    """client.responses.create, timed and metered."""
    if os.getenv("OPENAI_BASE_URL"):
        kwargs.pop("prompt_cache_key", None)  # OpenAI-only parameter; proxies may reject it
    t0 = time.perf_counter()
    resp = client().responses.create(**kwargs)
    meter.calls += 1
    meter.seconds += time.perf_counter() - t0
    usage = resp.usage
    if usage:
        meter.input_tokens += usage.input_tokens or 0
        meter.output_tokens += usage.output_tokens or 0
        meter.cached_input_tokens += getattr(usage.input_tokens_details, "cached_tokens", 0) or 0
        meter.reasoning_tokens += getattr(usage.output_tokens_details, "reasoning_tokens", 0) or 0
    return resp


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
