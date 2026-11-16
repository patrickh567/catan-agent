"""An offline stand-in for the Responses API, for tests and dry runs: no network, no cost.

It reads the legal actions from the prompt and follows a fixed, simple policy. When it is given the
agent's tools it first calls two analyses, so the agent's whole tool loop runs. In 2 vs 2 games it
accepts its partner's offers and offers 1 of a plentiful card for 1 of its scarcest, so the whole
trade flow runs too, and with a team plan it rewrites the objective at the start of each of its turns.
"""

from __future__ import annotations

import json
import re


class _Call:
    type = "function_call"

    def __init__(self, name: str, args: dict, index: int):
        self.name, self.arguments, self.call_id = name, json.dumps(args), f"fake_call_{index}"

    def model_dump(self, **_):
        return {"type": self.type, "name": self.name, "arguments": self.arguments, "call_id": self.call_id}


class FakeResponse:
    status = "completed"
    output_text = ""
    usage = None

    def __init__(self, calls: list[tuple[str, dict]]):
        self.output = [_Call(name, args, i) for i, (name, args) in enumerate(calls)]


def legal_ids(prompt: str) -> list[str]:
    section = prompt.split("Legal actions right now", 1)[-1]
    return re.findall(r"^- (\S+): ", section, flags=re.M)


def submission(actions: list[str], objective: str = "") -> tuple[str, dict]:
    return "submit_actions", {"actions": actions, "explanation": "fake model", "objective": objective,
                              "observations": "", "reconsider_if": ""}


class FakeModel:
    """Call it like llm.respond(meter, **kwargs)."""

    def __init__(self, analyses=("analyze_resources", "analyze_expansion")):
        self.analyses = analyses

    def __call__(self, meter, **kwargs):
        items = kwargs.get("input", [])
        prompt = next(i["content"] for i in items if isinstance(i, dict) and i.get("role") == "user")
        tools = {t["name"] for t in kwargs.get("tools", [])}
        answered = any(isinstance(i, dict) and i.get("type") == "function_call_output" for i in items)
        if kwargs.get("tool_choice") == "auto" and not answered and tools.issuperset(self.analyses):
            calls = [(name, {}) for name in self.analyses]
        else:
            calls = [submission(self.choose(prompt), self.team_objective(prompt))]
        meter.calls += 1
        meter.input_tokens += sum(len(str(i.get("content", ""))) for i in items if isinstance(i, dict)) // 4
        meter.output_tokens += 40
        return FakeResponse(calls)

    @staticmethod
    def team_objective(prompt: str) -> str:
        """With a team plan, a new objective naming this player at the start of each of its turns; else ""."""
        if "Team plan (shared with" not in prompt or "DECISION: Your turn" not in prompt:
            return ""
        turn, me = re.search(r"GAME STATE: turn (\d+); you are (\w+)\.", prompt).groups()
        return f"{me} builds what the simple policy picks (turn {turn})"

    @staticmethod
    def choose(prompt: str) -> list[str]:
        legal = legal_ids(prompt)
        if "DECISION: Setup" in prompt:
            spots = re.findall(r"^- (settlement@\d+): .*?\((\d+) pips\)", prompt, flags=re.M)
            return [max(spots, key=lambda s: int(s[1]))[0]] if spots else legal[:1]
        if "accept_trade" in legal:
            return ["accept_trade"]
        robber = [a for a in legal if a.startswith("robber@")]
        if robber:
            return [next((a for a in robber if ":steal_" in a), robber[0])]
        if "roll" in legal:
            return ["roll"]
        offer = []
        if "offer(s) left this turn" in prompt:
            line = prompt.split("Your hand:", 1)[1].split("\n", 1)[0]
            counts = {r: int(n) for r, n in re.findall(r"(wood|brick|sheep|wheat|ore) (\d+)", line)}
            most, least = max(counts, key=counts.get), min(counts, key=counts.get)
            if counts[most] >= 3 and most != least:
                offer = [f"offer:1{most}>1{least}"]
        for prefix in ("city@", "settlement@", "road@", "buy_dev_card"):
            options = [a for a in legal if a.startswith(prefix)]
            if options:
                return offer + [options[0], "end_turn"]
        return offer + ["end_turn"] if "end_turn" in legal else legal[:1]
