"""LLM players for Catanatron: a one-call baseline and a simple tool-using agent (PLAN.md §5-6).

Both act once per decision point (a setup placement, the moment before a roll when a development
card could be played, the main turn, a discard) and return an ordered list of action ids. An
executor plays the list one engine action at a time, and asks again only when a step is no longer
legal or the list runs out before the decision is finished.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import openai
from catanatron import Player
from catanatron.models.enums import ActionType

from .actions import action_id, is_action_id, normalize
from .analysis import analyze_actions, analyze_expansion, analyze_resources
from .llm import MODELS, Meter, as_input, call_args, force, function_calls, respond, tool_output
from .view import decision_point, decision_text, player_view, static_board_text

RULES = """You are playing Settlers of Catan as {color} against three computer opponents. The first player to 10 victory points wins.

Scoring: settlement 1 VP; city 2 VP (replaces your settlement); longest road of 5+ segments 2 VP; largest army of 3+ played knights 2 VP; victory-point development card 1 VP.
Costs: road = wood + brick; settlement = wood + brick + sheep + wheat; city = 2 wheat + 3 ore; development card = sheep + wheat + ore.
Production: each roll of a tile's number gives every settlement on that tile 1 card and every city 2, except on the tile under the robber.
Building: a settlement needs an open spot (no building on it or on a neighbouring spot) connected to your roads, except during setup. Roads extend from your own roads and buildings and cannot pass an opponent's building.
Robber: on a roll of 7, everyone holding more than 7 cards discards half, and the roller moves the robber onto a tile, blocking it, and steals a random card from a player with a building there. A knight does the same, without the discards.
Development cards: play at most one per turn, never on the turn you bought it. Victory-point cards count automatically.
Trading: with the bank only, 4:1; 3:1 with a 3:1 port; 2:1 for that resource with a 2:1 port. You use a port by having a settlement or city on one of its spots.

How you play: at each decision you submit an ordered list of action ids, and they are played in order. The first id must be one of the legal actions listed. Later ids may be actions that only become legal after the earlier steps (e.g. road@12-13 and then settlement@13), so plan the whole decision; on your turn, list everything you want to do, ending with end_turn. If a step turns out not to be legal, you will be asked again.
Action ids: roll, end_turn, settlement@<spot>, city@<spot>, road@<spot>-<spot>, buy_dev_card, play_knight, play_road_building, play_monopoly:<resource>, play_year_of_plenty:<resource>+<resource>, robber@tile<id>:steal_<color> (or robber@tile<id> if nobody can be robbed), discard:<resource>, trade:<count><give>><get> (e.g. trade:4wood>brick). Resources: wood, brick, sheep, wheat, ore.
You see public information and your own cards only; opponents' hands, the deck order and future rolls are hidden.
You can keep a short plan between decisions: when you submit, fill objective, observations and reconsider_if to change it, or leave them empty to keep the saved plan."""


def _tool(name: str, description: str, properties: dict | None = None) -> dict:
    """A strict function tool: every field required, no extra fields."""
    properties = properties or {}
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "properties": properties, "required": list(properties),
                           "additionalProperties": False}}


SUBMIT_ACTIONS = _tool(
    "submit_actions",
    "Submit your list for this decision. Final: the actions are played in order.",
    {
        "actions": {"type": "array", "items": {"type": "string"},
                    "description": "Action ids in order, e.g. [\"trade:4wood>brick\", \"road@12-13\", "
                                   "\"settlement@13\", \"end_turn\"]. The first must be legal right now."},
        "explanation": {"type": "string", "description": "One or two sentences: why this list."},
        "objective": {"type": "string", "description": "Your objective for the coming turns, or \"\" to keep the saved one."},
        "observations": {"type": "string", "description": "The facts behind that objective, or \"\" to keep the saved ones."},
        "reconsider_if": {"type": "string", "description": "What would make you change the objective, or \"\" to keep the saved one."},
    },
)
ANALYZE_RESOURCES = _tool(
    "analyze_resources",
    "Your hand, expected production per resource, what each build still needs and roughly how many rounds "
    "that takes, your bank trade rates, and your risk of discarding on a 7. No side effects.",
)
ANALYZE_EXPANSION = _tool(
    "analyze_expansion",
    "Open settlement spots you can reach within 3 roads, ranked, with the road ids to build and whether an "
    "opponent is as close. During setup: the best open spots. No side effects.",
)
ANALYZE_ACTIONS = _tool(
    "analyze_actions",
    "Check a candidate list before submitting: walks the action ids in order and reports for each step its "
    "cost, any problem (not affordable, not legal, not connected) and its effect (production, VP, spots "
    "reached, robber impact, development-card odds). No side effects.",
    {"actions": {"type": "array", "items": {"type": "string"}, "description": "Candidate action ids, in order."}},
)


@dataclass(frozen=True)
class Budget:
    """Ceilings per decision point (PLAN.md §5.5). Re-plans within the same decision share them."""
    model_calls: int = 4
    analysis_calls: int = 6
    output_tokens: int = 4000  # includes reasoning tokens


MIN_CALL_TOKENS = 500  # don't start a model call with less output room than this


class LLMPlayer(Player):
    """Shared machinery: decision points, the plan executor, budgets, the fallback and the trace."""

    LABEL = "LLM player"
    DEFAULT_BUDGET = Budget()
    TASK = ""

    def __init__(self, color, model: str | None = None, effort: str = "low", budget: Budget | None = None,
                 responder=respond):
        super().__init__(color)
        self.model = model or MODELS[0]
        self.effort = effort
        self.budget = budget or self.DEFAULT_BUDGET
        self.responder = responder  # respond(meter, **kwargs); tests pass an offline stand-in
        self.before(None)

    def before(self, game):
        """Catanatron calls this once per game, before the first action."""
        self.memory = {"objective": "", "observations": "", "reconsider_if": ""}
        self.queue: list[str] = []
        self.point = None
        self.used = Counter()
        self.stats = Counter()
        self.trace: list[dict] = []
        self.current: dict | None = None  # the decision being worked on right now (read by the viewer)
        self.latencies: list[float] = []
        self.meter = Meter()
        self.board_text = static_board_text(game) if game is not None else ""
        self.cache_key = f"catan-{game.seed}-{self.color.value}" if game is not None else None

    def decide(self, game, playable_actions):
        if len(playable_actions) == 1:
            self.stats["forced"] += 1
            return playable_actions[0]
        legal = {action_id(game, a): a for a in playable_actions}
        point = decision_point(game, self.color)
        if point != self.point:
            self.point, self.queue, self.used = point, [], Counter()
            self.stats["decision_points"] += 1
        note = ""
        if self.queue:
            step = self.queue.pop(0)
            if step in legal:
                self.stats["planned_steps"] += 1
                return legal[step]
            note = f"The next step of your list, {step}, is not legal now. Plan the rest of this decision again."
            self.queue = []
            self.stats["replans"] += 1
        elif self.used["accepted"]:
            note = "Your list ran out before this decision was finished. Continue from here."
            self.stats["replans"] += 1

        started = time.perf_counter()
        entry = {"point": list(point), "note": note, "steps": [], "started": time.time()}
        self.current = entry
        try:
            plan = self.plan(game, playable_actions, legal, note, entry) if self._can_call() else None
        finally:
            self.current = None
        if plan:
            self.queue = plan[1:]
            entry["plan"] = plan
            action = legal[plan[0]]
            self.stats["planned_steps"] += 1
        else:
            action = self.fallback(playable_actions)
            entry["fallback"] = action_id(game, action)
            self.stats["fallbacks"] += 1
        entry["seconds"] = round(time.perf_counter() - started, 2)
        self.latencies.append(entry["seconds"])
        self.trace.append(entry)
        return action

    @staticmethod
    def fallback(playable_actions):
        """Weak and deterministic (PLAN.md §5.6): end the turn if possible, else the engine's first option."""
        for action in playable_actions:
            if action.action_type == ActionType.END_TURN:
                return action
        return playable_actions[0]

    def plan(self, game, playable_actions, legal: dict, note: str, entry: dict) -> list[str] | None:
        raise NotImplementedError

    def messages(self, game, playable_actions, note: str) -> list[dict]:
        system = RULES.format(color=self.color.value) + "\n\n" + self.board_text  # fixed per game: cacheable
        user = "\n\n".join([player_view(game, self.color, self.memory),
                            decision_text(game, self.color, playable_actions, note), self.TASK])
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _can_call(self) -> bool:
        return (self.used["model_calls"] < self.budget.model_calls
                and self.budget.output_tokens - self.used["output_tokens"] >= MIN_CALL_TOKENS)

    def _call(self, entry: dict, **kwargs):
        """One metered model call inside this decision point's budget. None if over budget or the API failed."""
        if not self._can_call():
            return None
        room = self.budget.output_tokens - self.used["output_tokens"]
        extra = {"reasoning": {"effort": self.effort}} if self.effort else {}
        before = self.meter.snapshot()
        self.used["model_calls"] += 1
        try:
            resp = self.responder(self.meter, model=self.model, max_output_tokens=room,
                                  prompt_cache_key=self.cache_key, **extra, **kwargs)
        except (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError) as error:
            # Transient, after the SDK's own retries. Configuration errors (bad key or model) still raise.
            self.stats["api_errors"] += 1
            entry["steps"].append({"type": "api_error", "error": f"{type(error).__name__}: {error}"[:300]})
            return None
        spent = self.meter.since(before)
        self.used["output_tokens"] += spent["output_tokens"]
        entry["steps"].append({"type": "model_call", **{k: spent[k] for k in (
            "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "seconds")}})
        text = (getattr(resp, "output_text", "") or "").strip()
        if text:
            entry["steps"].append({"type": "text", "text": text[:600]})
        return resp

    def accept(self, args: dict, legal: dict, entry: dict):
        """Check a submitted list. Returns (ids, "") if usable, else (None, reason)."""
        ids = [normalize(a) for a in (args.get("actions") or []) if str(a).strip()]
        if not ids:
            return None, "The list is empty."
        if ids[0] not in legal:
            return None, f"{ids[0]} is not legal right now; the first action must be one of the legal actions listed."
        bad = [a for a in ids if a not in legal and not is_action_id(a)]
        if bad:
            return None, "Not valid action ids: " + ", ".join(bad[:5])
        for key in self.memory:
            value = str(args.get(key) or "").strip()
            if value:
                self.memory[key] = value[:400]
        entry["explanation"] = str(args.get("explanation") or "")[:600]
        self.used["accepted"] += 1
        return ids[:30], ""


class BaselinePlayer(LLMPlayer):
    """Direct LLM baseline: one model call per decision point and no analysis tools (PLAN.md §6)."""

    LABEL = "Baseline (one call)"
    DEFAULT_BUDGET = Budget(model_calls=1, analysis_calls=0)
    TASK = "Decide, then call submit_actions with your list."

    def plan(self, game, playable_actions, legal, note, entry):
        resp = self._call(entry, input=self.messages(game, playable_actions, note),
                          tools=[SUBMIT_ACTIONS], tool_choice=force("submit_actions"))
        if resp is None:
            return None
        calls = [c for c in function_calls(resp) if c.name == "submit_actions"]
        args = call_args(calls[0]) if calls else {}
        ids, error = self.accept(args, legal, entry) if calls else (None, "No submit_actions call.")
        entry["steps"].append({"type": "submit", "actions": args.get("actions"), "error": error})
        if error:
            self.stats["rejected_submissions"] += 1
        return ids


class AgentPlayer(LLMPlayer):
    """A simple adaptive agent: it chooses which analyses to run, then submits (PLAN.md §6)."""

    LABEL = "Agent (tools)"
    DEFAULT_BUDGET = Budget()
    TOOLS = [ANALYZE_RESOURCES, ANALYZE_EXPANSION, ANALYZE_ACTIONS, SUBMIT_ACTIONS]

    @property
    def TASK(self) -> str:
        return (f"Use the analysis tools when they would help (they have no side effects; this decision allows "
                f"{self.budget.model_calls} model calls and {self.budget.analysis_calls} analyses), then call "
                "submit_actions. Simple decisions can be submitted right away.")

    def plan(self, game, playable_actions, legal, note, entry):
        analyses = {
            "analyze_resources": lambda args: analyze_resources(game, self.color),
            "analyze_expansion": lambda args: analyze_expansion(game, self.color),
            "analyze_actions": lambda args: analyze_actions(game, self.color, args.get("actions") or [], legal),
        }
        items = self.messages(game, playable_actions, note)
        while self._can_call():
            last = self.used["model_calls"] == self.budget.model_calls - 1
            resp = self._call(entry, input=items, tools=self.TOOLS,
                              tool_choice=force("submit_actions") if last else "auto")
            if resp is None:
                return None
            items += as_input(resp.output)
            calls = function_calls(resp)
            if not calls:
                items.append({"role": "user", "content": "Call a tool: an analysis, or submit_actions with your list."})
                continue
            plan = None
            for call in calls:
                args = call_args(call)
                if plan is not None:
                    result = {"error": "Your list was already accepted."}
                elif call.name == "submit_actions":
                    ids, error = self.accept(args, legal, entry)
                    result = {"accepted": True} if not error else {"accepted": False, "error": error}
                    if error:
                        self.stats["rejected_submissions"] += 1
                    plan = ids
                elif call.name in analyses:
                    if self.used["analysis_calls"] >= self.budget.analysis_calls:
                        result = {"error": "No analyses left for this decision. Call submit_actions now."}
                    else:
                        self.used["analysis_calls"] += 1
                        self.stats["analysis_calls"] += 1
                        result = analyses[call.name](args)
                else:
                    result = {"error": f"Unknown tool {call.name}."}
                entry["steps"].append({"type": "tool", "name": call.name, "args": args, "result": result})
                items.append(tool_output(call.call_id, result))
            if plan:
                return plan
        return None
