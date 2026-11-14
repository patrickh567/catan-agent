"""An offline stand-in for the Responses API, for tests and dry runs: no network, no cost.

It reads the legal actions from the prompt and follows a fixed, simple policy. When it is given the
agent's tools it first calls two analyses, so the agent's whole tool loop runs.
"""

from __future__ import annotations

import itertools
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
    usage = None

    def __init__(self, calls: list[tuple[str, dict]], text: str = ""):
        self.output = [_Call(name, args, i) for i, (name, args) in enumerate(calls)]
        self.output_text = text


def legal_ids(prompt: str) -> list[str]:
    section = prompt.split("Legal actions right now", 1)[-1]
    return re.findall(r"^- (\S+): ", section, flags=re.M)


def submission(actions: list[str]) -> tuple[str, dict]:
    return "submit_actions", {"actions": actions, "explanation": "fake model", "objective": "",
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
            calls = [submission(self.choose(prompt))]
        meter.calls += 1
        meter.input_tokens += sum(len(str(i.get("content", ""))) for i in items if isinstance(i, dict)) // 4
        meter.output_tokens += 40
        return FakeResponse(calls)

    @staticmethod
    def choose(prompt: str) -> list[str]:
        legal = legal_ids(prompt)
        if "DECISION: Setup" in prompt:
            spots = re.findall(r"^- (settlement@\d+): .*?\((\d+) pips\)", prompt, flags=re.M)
            return [max(spots, key=lambda s: int(s[1]))[0]] if spots else legal[:1]
        robber = [a for a in legal if a.startswith("robber@")]
        if robber:
            return [next((a for a in robber if ":steal_" in a), robber[0])]
        if "roll" in legal:
            return ["roll"]
        for prefix in ("city@", "settlement@", "road@", "buy_dev_card"):
            options = [a for a in legal if a.startswith(prefix)]
            if options:
                return [options[0], "end_turn"]
        return ["end_turn"] if "end_turn" in legal else legal[:1]

class FakePartner:
    """Offline stand-in for the chat partner (partner.py): it runs analyze_expansion, points at the best
    spots, saves a plan, proposes the simple policy's move when it's the player's decision, then replies."""

    def __init__(self):
        self.ids = itertools.count()

    def __call__(self, meter, **kwargs):
        response = self._respond(meter, **kwargs)
        for call in response.output:  # unique ids across rounds, as a real API gives
            call.call_id = f"fake_partner_{next(self.ids)}"
        return response

    def _respond(self, meter, **kwargs):
        items = kwargs.get("input", [])
        prompt = [i for i in items if isinstance(i, dict) and i.get("role") == "user"][-1]["content"]
        outputs = {}
        names = {i.get("call_id"): i.get("name") for i in items if isinstance(i, dict) and i.get("type") == "function_call"}
        for i in items:
            if isinstance(i, dict) and i.get("type") == "function_call_output":
                outputs[names.get(i["call_id"])] = json.loads(i["output"])
        meter.calls += 1
        meter.input_tokens += sum(len(str(i.get("content", ""))) for i in items if isinstance(i, dict)) // 4
        meter.output_tokens += 40
        if kwargs.get("tool_choice") != "none" and not outputs:
            return FakeResponse([("analyze_expansion", {})])
        if kwargs.get("tool_choice") != "none" and "show_on_board" not in outputs:
            spots = self.spots(outputs.get("analyze_expansion", {}))
            calls = [("show_on_board", {"spots": spots, "roads": [], "tiles": [], "style": "suggest"}),
                     ("update_plan", {"objective": f"Expand toward spot {spots[0]}" if spots else "Build cities",
                                      "why": "highest pips in reach (offline stand-in)", "reconsider_if": ""})]
            if "Legal actions right now" in prompt:
                moves = FakeModel.choose(prompt)
                if len(moves) > 1 and moves[-1] == "end_turn":
                    moves = moves[:-1]
                calls.append(("propose_moves", {"actions": moves, "summary": "The simple policy's move."}))
            return FakeResponse(calls)
        spots = self.spots(outputs.get("analyze_expansion", {}))
        text = "Offline stand-in (no model call). "
        text += f"Best spots in reach: {', '.join(map(str, spots))}. " if spots else "No open spots in reach. "
        proposal = outputs.get("propose_moves")
        if proposal and "steps" in proposal:
            text += f"I proposed {', '.join(proposal['steps'])}: confirm it on the card, or reject it."
        elif proposal:
            text += f"My proposal was refused: {proposal.get('error', '')}"
        return FakeResponse([], text=text)

    @staticmethod
    def spots(expansion: dict) -> list[int]:
        found = expansion.get("best_open_spots") or expansion.get("open_spots_within_3_roads")
        if isinstance(found, list):
            return [s["spot"] for s in found[:2]]
        roads = expansion.get("roads_best_first")  # setup road step: the best spot past each road
        if isinstance(roads, list):
            return [r["best_target"] for r in roads if r.get("best_target") is not None][:2]
        return []
