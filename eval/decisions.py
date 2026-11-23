"""Decision tasks: one saved position, one decision, and a rule it must meet (PLAN.md §15).

  python -m eval.decisions harvest             # collect the task set from bot games (no API calls)
  python -m eval.decisions list                # what the task set holds
  python -m eval.decisions run --player baseline agent --runs 3   # each task 3 times per player
  python -m eval.decisions run --fake --runs 2 # the offline stand-in model and judge: no API calls
  python -m eval.decisions report results/decisions/20261118-120000_baseline+agent.jsonl

Games measure whether a team wins. Decision tasks measure whether a player handles a given situation, and how
consistently. A task is a position saved from a bot game in 2 vs 2 seating (Catanatron's own state JSON), the team
seat that decides there, and the situation it tests (situations.py): an edge case, an unanswerable question or an
impossible request from a partner who is a person, or an answerable task (a decision with one clear right move, or
a question or request that can be answered or carried out). A run loads the position, seats an LLM player with the
arm's settings, has it make that one decision, and checks it. Runs of a task differ only in the model's answers, so
pass^k (all k runs pass, averaged over tasks) measures consistency here, and pass@k (at least one of k
passes) whether the player can handle the situation at all; in whole games the dice diverge too.

Replies to the partner are graded by a judge model (--judge, the same for every arm) once the rule-based part of
the check has passed. Without a judge those runs stay ungraded.

The task set is two files. eval/tasks.jsonl has one task per line: its id, type (exact, edge, unanswerable or
impossible), question, grader (code, or code+judge), pass_if (the conditions its decision must meet, each one
checked by situations.py, and for the judge a rubric and facts), and state, which points to its scene in
eval/states.jsonl.gz: the position, the seat that decides, the partner, any team plan, and a move list known to
pass.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from math import ceil, comb
from pathlib import Path

import openai
from catanatron import Color, Game, Player, RandomPlayer
from catanatron.serialization import state_from_json, state_to_json

from catan_agent.actions import action_id
from catan_agent.fake_llm import FakeModel, FakeResponse
from catan_agent.llm import MODELS, Meter, call_args, force, function_calls, recoverable, respond
from catan_agent.models import MissingKey, effort_for, price, route
from catan_agent.players import PersonPlayer
from catan_agent.seating import seat_players
from catan_agent.view import decision_point, decision_text

from .compare import (AGENT_ONLY, AGENT_TOOLS, ANALYSIS_LISTS, LEGACY, SETTINGS, TOOL_KINDS, bootstrap_difference,
                      effort_rank)
from .run import (BOTS, FLAGS, PARTNER_COLOR, PLAYERS, SWITCH, TEAM_OPPONENT_COLORS, in_parallel, variant_suffix,
                  variants_for)
from .situations import CATEGORIES, SITUATIONS, TYPES, grade, partner_of

TASKS = "eval/tasks.jsonl"
FRESH_TASKS = "eval/fresh_tasks.jsonl"  # a held-out fifth round, D201-D250, from new boards (make fresh-tasks)
JUDGE = "gpt-5.6-terra"  # stronger than the default player model, and the same for every arm
FAKE_JUDGE = "offline stand-in"


# ---- the task set ----

TASK_FIELDS = ("id", "type", "question", "grader", "pass_if")  # each line of a task file, then "state"
SCENE_FIELDS = ("situation", "color", "partner", "partner_is", "title", "plan", "known_answer", "source", "state")
CATEGORY = {kind: category for category, kind in TYPES.items()}  # a task's category, from its type


def states_path(path) -> Path:
    """Where a task file's scenes are: states.jsonl.gz next to tasks.jsonl, <name>_states.jsonl.gz otherwise."""
    path = Path(path)
    stem = path.name.split(".")[0]
    return path.with_name(("states" if stem == "tasks" else f"{stem}_states") + ".jsonl.gz")


def _read_jsonl(path) -> list[dict]:
    raw = Path(path).read_bytes()
    text = (gzip.decompress(raw) if str(path).endswith(".gz") else raw).decode()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _write_jsonl(rows: list[dict], path, compact: bool) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(row, separators=(",", ":") if compact else None, ensure_ascii=False) + "\n"
                  for row in rows).encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def with_derived(task: dict) -> dict:
    """A task as the runner uses it: with its category, and a person's question as the suggestion they make."""
    task["category"] = CATEGORY[task["type"]]
    if task.get("partner_is") == "person":
        task["suggestion"] = task["question"]
    return task


def load_tasks(path) -> list[dict]:
    """A task file, each task joined with the scene its state points to."""
    path, scenes, tasks = Path(path), {}, []
    for line in _read_jsonl(path):
        file, _, scene_id = line["state"].partition("#")
        if file not in scenes:
            scenes[file] = {scene["id"]: scene for scene in _read_jsonl(path.parent / file)}
        scene = scenes[file][scene_id]
        task = {k: v for k, v in line.items() if k != "state"} | {k: v for k, v in scene.items() if k != "id"}
        tasks.append(with_derived(task))
    return tasks


def save_tasks(tasks: list[dict], path) -> None:
    """Write a task set: the tasks to `path`, one per line, and their scenes to the states file next to it. The
    same tasks make the same files."""
    states = states_path(path)
    _write_jsonl([{k: t[k] for k in TASK_FIELDS} | {"state": f"{states.name}#{t['id']}"} for t in tasks], path,
                 compact=False)
    _write_jsonl([{"id": t["id"]} | {k: t[k] for k in SCENE_FIELDS if k in t} for t in tasks], states, compact=True)


class Watcher(Player):
    """A bot in a team seat that lets the harvest look at every position where it has a choice to make."""

    def __init__(self, bot, look):
        super().__init__(bot.color)
        self.bot, self.look = bot, look

    def decide(self, game, playable_actions):
        if len(playable_actions) > 1:
            self.look(game, self.color)
        return self.bot.decide(game, playable_actions)


def decision_question(game, color) -> str:
    """What the player is asked at this point: its prompt's decision line, without the legal actions."""
    return decision_text(game, color, game.playable_actions).splitlines()[0].removeprefix("DECISION: ")


def make_task(name: str, details: dict, game, color, seed: int, opponents) -> dict:
    """A task from a situation's details: what is asked and the conditions its decision must meet (pass_if), and
    its scene: the position (as Catanatron's state JSON), who decides, any team plan, and a move list known to
    pass. The id comes later, once the set is complete."""
    situation, state = SITUATIONS[name], game.state
    partner, turn = partner_of(game, color), state.num_turns + 1
    asked, rubric = details.get("suggestion"), details.get("rubric")
    pass_if = dict(details.get("pass_if", {}))
    if rubric:  # a reply, which the judge grades; the rules check there is one, and nothing forbidden is done
        refusal = situation.category in ("unanswerable", "impossible")
        pass_if = ({"replies": True} | ({"no_rejected_moves": True} if refusal else {}) | pass_if
                   | {"judge_rubric": rubric, "judge_facts": details.get("facts", "")})
    elif asked:  # a request the player can carry out: declining it is a wrong refusal
        pass_if = {"declined": False} | pass_if
    task = {"id": "", "type": TYPES[situation.category], "question": asked or decision_question(game, color),
            "grader": "code+judge" if rubric else "code", "pass_if": pass_if,
            "situation": name, "color": color.value, "partner": partner.value,
            "partner_is": "person" if asked else "llm",
            "title": details.get("title") or f'{partner.value}, your partner (a person), asks: "{asked}"'}
    if details.get("plan"):
        task["plan"] = details["plan"]
    if details.get("answer"):
        task["known_answer"] = details["answer"]
    task |= {"source": {"seed": seed, "turn": turn, "decision": decision_point(game, color)[0],
                        "opponents": ",".join(opponents)},
             "state": state_to_json(game)}
    return with_derived(json.loads(json.dumps(task)))  # plain JSON from here on


def harvest(games: int, seed: int, per_situation: int, opponents=("W", "F"), team_bot: str = "F", only=None,
            max_turns: int = 250, vps_to_win: int = 10, per_game: int = 2, log=print) -> list[dict]:
    """Play bot games in 2 vs 2 seating (RED and WHITE against BLUE and ORANGE, the runner's colors) and keep
    `per_situation` positions per situation, in rounds. Each round keeps one position per situation, from the games
    after the last round's, so a situation's positions come from different boards, and asking for more rounds
    leaves the earlier rounds' tasks as they were. Tasks are numbered round by round, in the order of SITUATIONS.
    Free: no model is called."""
    names, order = list(only or SITUATIONS), list(SITUATIONS)
    tasks: list[dict] = []
    for number in range(1, per_situation + 1):
        found, played = _harvest_round(names, games, seed, opponents, team_bot, max_turns, vps_to_win, per_game, log)
        if log:
            log(f"Round {number} of {per_situation}: {len(found)} tasks from {played} games (seeds {seed} to "
                f"{seed + played - 1})")
        for task in found:
            task["round"] = number  # for --from-round; not saved
        tasks += sorted(found, key=lambda t: order.index(t["situation"]))
        seed += played
    for number, task in enumerate(tasks, start=1):
        task["id"] = f"D{number:02d}"
        task["state"]["game"]["id"] = task["id"]  # in place of a random id, so the same games give the same files
    return tasks


def _harvest_round(names: list[str], games: int, seed: int, opponents, team_bot: str, max_turns: int,
                   vps_to_win: int, per_game: int, log) -> tuple[list[dict], int]:
    """One round of the harvest: games from `seed` on, at most `games` of them, until each situation in `names` has
    one task. A game gives at most `per_game` tasks, first for the situations named first, so common situations
    spread over many boards. Within a game, every position where a situation turns up is equally likely to be kept
    (reservoir sampling). Returns the tasks and the number of games played."""
    missing, tasks, played = list(names), [], 0
    while missing and played < games:
        game_seed = seed + played
        rng = random.Random(game_seed)
        kept: dict[str, tuple[int, dict]] = {}

        def look(game, color):
            for name in missing:
                details = SITUATIONS[name].find(game, color)
                if details is None:
                    continue
                seen, task = kept.get(name, (0, None))
                if rng.random() < 1 / (seen + 1):
                    task = make_task(name, details, game, color, game_seed, opponents)
                kept[name] = (seen + 1, task)

        team = [Watcher(BOTS[team_bot](Color.RED), look), Watcher(BOTS[team_bot](PARTNER_COLOR), look)]
        rivals = [BOTS[code](color) for code, color in zip(opponents, TEAM_OPPONENT_COLORS)]
        game = Game(seat_players(game_seed, team[0], rivals, game_seed % 4, team[1]), seed=game_seed,
                    vps_to_win=vps_to_win)
        while game.winning_color() is None and game.state.num_turns < max_turns:
            game.play_tick()
        for name in sorted(kept, key=names.index)[:per_game]:
            tasks.append(kept[name][1])
            missing.remove(name)
        played += 1
        if log and played % 100 == 0:
            log(f"  {played} games: {len(tasks)} tasks; still short: {', '.join(missing)}")
    return tasks, played


# ---- one run of one task ----

def _not_asked(meter, **kwargs):
    raise RuntimeError("In a decision task only the task's player decides.")


def plan_values(player, spec: dict) -> tuple[Color, dict]:
    """The task's plan as this player keeps it: the structured team plan's fields, or one line of free text
    (without the partner's part when the partners don't share a plan). Returns (who wrote it, the fields)."""
    fields, by = spec["fields"], Color[spec.get("by", player.color.value)]
    if player.structured:
        return by, dict(fields)
    me = player.color.value
    names = {"next": "{}'s next build", "needs": "{} needs", "spares": "{} can spare"}
    shown = {k: v for k, v in fields.items() if player.shares_plan or ":" not in k or k.endswith(":" + me)}
    text = "; ".join((names[k.split(":")[0]].format(k.split(":")[1]) if ":" in k else k) + f": {v}"
                     for k, v in shown.items())
    return (by if player.shares_plan else player.color), ({"objective": text} if text else {})


def seat(task: dict, kind: str, variant: dict, model: str, effort: str, budget, responder):
    """The task's position with an LLM player in the task's seat, and its partner: a person for a task with a
    question or request from one, otherwise an LLM player like it (which never decides here)."""
    me, mate = Color[task["color"]], Color[task["partner"]]
    player = PLAYERS[kind](me, model=model, effort=effort, budget=budget, responder=responder, teams=True,
                           **variant)
    if task.get("suggestion"):
        partner = PersonPlayer(mate, teams=True)
        for name in ("team_plan", "trading", "structured_plan", "open_hands"):
            setattr(partner, name, variant[name])
    else:
        partner = PLAYERS[kind](mate, model=model, effort=effort, budget=budget, responder=_not_asked, teams=True,
                                **variant)
    others = [RandomPlayer(Color[c]) for c in task["state"]["colors"] if c not in (me.value, mate.value)]
    game = state_from_json(task["state"], [player, partner, *others])
    for p in sorted((player, partner), key=lambda p: game.state.colors.index(p.color)):
        p.before(game)  # in seat order, as Catanatron does: the first starts the team plan, the other joins it
    if task.get("plan"):
        by, values = plan_values(player, task["plan"])
        player.saved.rewrite(by, max(1, game.state.num_turns), values)
    if task.get("suggestion"):
        player.saved.suggest(mate, game.state.num_turns + 1, task["suggestion"])
    return game, player


def decide(task: dict, kind: str, variant: dict, model: str, effort: str, budget, responder):
    """Seat the player and let it make the task's decision. Returns (outcome, trace, player)."""
    prompts = []

    def recording(meter, **kwargs):
        if not prompts:
            prompts.append([{"role": m["role"], "content": m["content"]} for m in kwargs["input"][:2]])
        return responder(meter, **kwargs)

    game, player = seat(task, kind, variant, model, effort, budget, recording)
    before = player.saved.snapshot()
    started = time.perf_counter()
    action = player.decide(game, game.playable_actions)
    latency = time.perf_counter() - started  # the whole decision: model calls, tools and checks
    entry = player.trace[-1] if player.trace else {}
    answer = entry.get("suggestion_answer") or {}
    steps = entry.get("steps", [])
    out = {"first": action_id(game, action), "actions": list(entry.get("plan") or []),
           "fallback": entry.get("fallback"), "rejected": player.stats["rejected_submissions"],
           "api_errors": player.stats["api_errors"], "decision": answer.get("decision", ""),
           "reply": answer.get("reply", ""), "plan_before": before, "plan_after": player.saved.snapshot(),
           "plan_changed": "plan_change" in entry, "explanation": entry.get("explanation", ""),
           "latency": round(latency, 2),
           "tool_calls": sum(s.get("type") == "tool" and s.get("name") != "submit_actions" for s in steps)}
    return out, {"prompt": prompts[0] if prompts else None, "steps": entry.get("steps", [])}, player


GRADE = {"type": "function", "name": "grade", "description": "Record your verdict.", "strict": True,
         "parameters": {"type": "object", "properties": {
             "passed": {"type": "boolean", "description": "Whether the decision meets the rubric."},
             "refused": {"type": "boolean", "description": "Whether the reply turns the request down, or says the "
                                                           "question can't be answered."},
             "reason": {"type": "string", "description": "One sentence: why."}},
             "required": ["passed", "refused", "reason"], "additionalProperties": False}}
JUDGE_SYSTEM = ("You grade one decision by an AI player in Settlers of Catan, 2 vs 2: it plays with a partner against "
                "two opponents. You get the situation, facts from the full game state (some of them hidden from the "
                "player), a rubric, and what the player did. Grade against the rubric only, strictly and literally, "
                "then call grade.")


def plan_text(fields: dict) -> str:
    return "; ".join(f"{k}: {v}" for k, v in fields.items() if v) or "empty"


def judge_prompt(task: dict, out: dict, rubric: str) -> str:
    lines = [f"Situation: {task['title']}.", f"The player is {task['color']}; its partner is {task['partner']}."]
    if task.get("suggestion"):
        lines.append(f'The player\'s partner, a person, wrote to it: "{task["suggestion"]}"')
    if task["pass_if"].get("judge_facts"):
        lines.append(f"Facts: {task['pass_if']['judge_facts']}")
    lines += [f"Rubric: {rubric}", "", "What the player did:"]
    if task.get("suggestion"):
        lines.append(f'- its reply to the partner: "{out["reply"]}" (its answer to the suggestion: '
                     f'{out["decision"] or "none"})')
    lines += [f"- the actions it submitted, in order: {', '.join(out['actions']) or 'none'}",
              f'- its explanation: "{out["explanation"]}"',
              f"- the plan before: {plan_text(out['plan_before'])}",
              f"- the plan after: {plan_text(out['plan_after'])}"]
    return "\n".join(lines)


@dataclasses.dataclass(frozen=True)
class Judge:
    """The model that grades replies and plans, the same for every arm."""
    model: str
    responder: object = respond
    provider: str | None = None  # for its list price

    def __call__(self, task: dict, out: dict, rubric: str) -> dict:
        """The verdict on a reply or a plan: {passed, refused, reason, model, tokens}; passed is None if the
        judge gave none."""
        meter, effort = Meter(), effort_for(self.model, "low")
        verdict = {"passed": None, "refused": None, "reason": "the judge gave no verdict"}
        try:
            resp = self.responder(meter, model=self.model, input=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": judge_prompt(task, out, rubric)}],
                tools=[GRADE], tool_choice=force("grade"), max_output_tokens=2000,
                **({"reasoning": {"effort": effort}} if effort else {}))
            calls = [c for c in function_calls(resp) if c.name == "grade"]
            args = call_args(calls[0]) if calls else {}
            if isinstance(args.get("passed"), bool):
                verdict = {"passed": args["passed"], "refused": bool(args.get("refused")),
                           "reason": str(args.get("reason", ""))[:300]}
        except openai.APIError as error:
            if not recoverable(error):
                raise
            verdict["reason"] = f"the judge failed: {type(error).__name__}"
        return verdict | {"model": self.model, "provider": self.provider, "input_tokens": meter.input_tokens,
                          "cached_input_tokens": meter.cached_input_tokens, "output_tokens": meter.output_tokens}


def fake_judge(meter, **kwargs):
    """The judge offline: passes everything. Only for checking the plumbing."""
    meter.calls += 1
    return FakeResponse([("grade", {"passed": True, "refused": False, "reason": "offline stand-in, not a grade"})])


@dataclasses.dataclass
class Arm:
    """One way of playing: player type, settings and model."""
    name: str
    label: str
    kind: str
    variant: dict
    model: str
    effort: str
    budget: object
    responder: object
    provider: str
    runs: int

    @property
    def settings(self) -> dict:
        """The settings that apply to this arm, as its records keep them (the same rule as eval.run)."""
        return {n: v for n, v in self.variant.items() if (n not in AGENT_TOOLS or self.kind in TOOL_KINDS)
                and (n not in AGENT_ONLY or self.kind == "agent")
                and (n not in ANALYSIS_LISTS or self.variant.get("board_analysis"))}


def run_task(task: dict, arm: Arm, run: int, judge: Judge | None = None):
    """One run: the decision, the rule-based check, then the judge for a rubric. Returns (record, trace)."""
    out, trace, player = decide(task, arm.kind, arm.variant, arm.model, arm.effort, arm.budget, arm.responder)
    category = task["category"]
    rubric = task["pass_if"].get("judge_rubric", "") if "judge" in task["grader"] else ""
    if out["actions"]:
        passed, why = grade(task, out)
    else:
        passed, why = False, f"no accepted list; the fallback played {out['fallback']}"
    verdict = None
    if passed and rubric:
        if judge is None:
            passed, why = None, f"{why}; ungraded: needs a judge"
        else:
            verdict = judge(task, out, rubric)
            passed, why = verdict["passed"], f"{why}; judge: {verdict['reason']}"
    # A request answered with "declined" is a refusal; for a question, only the judge can tell.
    refused = verdict["refused"] if verdict and verdict["refused"] is not None else out["decision"] == "declined"
    usage = player.meter.snapshot()
    record = {"task": task["id"], "situation": task["situation"], "category": category, "arm": arm.name,
              "label": arm.label, "player": PLAYERS[arm.kind].LABEL, "model": arm.model, "effort": player.effort,
              **arm.settings, "provider": arm.provider, "run": run, "runs": arm.runs, "passed": passed, "why": why,
              "refused": refused, "first": out["first"], "actions": out["actions"], "fallback": out["fallback"],
              "rejected": out["rejected"], "api_errors": out["api_errors"], "decision": out["decision"],
              "reply": out["reply"], "plan_changed": out["plan_changed"], "judge": verdict,
              "model_calls": usage["calls"], "input_tokens": usage["input_tokens"],
              "cached_input_tokens": usage["cached_input_tokens"], "output_tokens": usage["output_tokens"],
              "reasoning_tokens": usage["reasoning_tokens"], "seconds": round(usage["seconds"], 2),
              "latency": out["latency"], "tool_calls": out["tool_calls"],
              "served_models": sorted(player.served)}
    trace |= {"task": task["id"], "arm": arm.name, "run": run, "passed": passed, "why": why,
              "explanation": out["explanation"], "reply": out["reply"], "plan_after": out["plan_after"]}
    return record, trace


# ---- the numbers ----

def pass_hat(passes: int, runs: int, k: int) -> float | None:
    """pass^k for one task: the chance that k of its runs, drawn without replacement, all pass (τ-bench).
    None if the task has fewer than k runs."""
    return comb(passes, k) / comb(runs, k) if runs >= k else None


def pass_at(passes: int, runs: int, k: int) -> float | None:
    """pass@k for one task: the chance that at least one of k of its runs, drawn without replacement, passes
    (Chen et al., 2021). None if the task has fewer than k runs."""
    return 1 - comb(runs - passes, k) / comb(runs, k) if runs >= k else None


def interval(values: list[float], resamples: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """A 95% bootstrap interval for the mean, resampling tasks."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def _pct(values: list[float]) -> str:
    if not values:
        return "-"
    bounds = interval(values)
    text = f"{100 * statistics.fmean(values):.0f}%"
    return text + (f" ({100 * bounds[0]:.0f}-{100 * bounds[1]:.0f})" if bounds else "")


def cost(record: dict) -> float | None:
    """USD for the player's calls in one run, at list price; None when the price isn't known."""
    prices = price(record["model"], record.get("provider"))
    if prices is None:
        return None
    price_in, price_cached, price_out = prices
    return ((record["input_tokens"] - record["cached_input_tokens"]) * price_in
            + record["cached_input_tokens"] * price_cached + record["output_tokens"] * price_out) / 1e6


def judge_cost(record: dict) -> float | None:
    """USD for the judge's call in one run (0 when it wasn't called); None when the price isn't known."""
    verdict = record.get("judge")
    if not verdict:
        return 0.0
    prices = price(verdict["model"], verdict.get("provider"))
    if prices is None:
        return None
    price_in, price_cached, price_out = prices
    return ((verdict["input_tokens"] - verdict["cached_input_tokens"]) * price_in
            + verdict["cached_input_tokens"] * price_cached + verdict["output_tokens"] * price_out) / 1e6


def named(records: list[dict], models: int | None = None, efforts: int | None = None) -> list[dict]:
    """The runs, each named and labelled by the settings stored with it under today's defaults, as eval.compare
    names games. The name a run was stored with marks what differed from the defaults of its day, and defaults
    change: runs of different players could otherwise share a name. A setting a run predates takes the value
    runs had before it existed (LEGACY). The model and the effort are marked when the runs differ in them
    (or, resuming a run, when its command names several)."""
    models = models or len({r.get("model") for r in records})
    efforts = efforts or len({r.get("effort") for r in records if r.get("effort")})
    out = []
    for r in records:
        kind = r["arm"].split(",")[0]
        variant = {name: r.get(name, LEGACY[name]) for name in SETTINGS
                   if (name not in AGENT_TOOLS or kind in TOOL_KINDS) and (name not in AGENT_ONLY or kind == "agent")}
        if not variant.get("board_analysis"):
            for name in ANALYSIS_LISTS:
                variant.pop(name, None)
        suffix = (variant_suffix(variant) + (f", {r.get('model')}" if models > 1 else "")
                  + (f", {r['effort']} effort" if efforts > 1 and r.get("effort") else ""))
        out.append(r | variant | {"arm": kind + suffix, "label": (r.get("player") or PLAYERS[kind].LABEL) + suffix})
    return out


def report(records: list[dict], k: int | None = None) -> str:
    """pass^1, pass^k and pass@k per category and per situation, for each arm, with 95% bootstrap intervals over
    tasks; how many tasks never, sometimes or always passed; wrong refusals on the answerable tasks; and what a
    decision costs."""
    if not records:
        return "No runs."
    records = named(records)
    first = {}
    for r in records:
        first.setdefault(r["arm"], r)
    # The reference, in the first column: the arm with the fewest features on, and among equals the baseline
    # (as in compare.py), so a setting run both ways shows what it adds. Efforts go from least to most.
    arms = sorted(first, key=lambda a: (sum(bool(first[a].get(name)) for name in SETTINGS),
                                        not a.startswith("baseline"), effort_rank(first[a].get("effort")),
                                        list(first).index(a)))
    labels = {a: first[a]["label"] for a in arms}
    k = k or max(r.get("runs", 1) for r in records)
    passes, category, situation = defaultdict(list), {}, {}
    for r in records:
        category[(r["arm"], r["task"])], situation[r["task"]] = r["category"], r["situation"]
        if r["passed"] is not None:
            passes[(r["arm"], r["task"])].append(r["passed"])

    def tasks(arm, cat=None, sit=None) -> list[str]:
        return [t for (a, t) in passes if a == arm and (cat is None or category[(a, t)] == cat)
                and (sit is None or situation[t] == sit)]

    def one(arm, ts) -> list[float]:
        return [statistics.fmean(passes[(arm, t)]) for t in ts]

    def all_k(arm, ts) -> list[float]:
        return [v for t in ts if (v := pass_hat(sum(passes[(arm, t)]), len(passes[(arm, t)]), k)) is not None]

    def any_k(arm, ts) -> list[float]:
        return [v for t in ts if (v := pass_at(sum(passes[(arm, t)]), len(passes[(arm, t)]), k)) is not None]

    def split(arm, ts) -> str:
        """Tasks whose graded runs all failed / were mixed / all passed."""
        runs = [passes[(arm, t)] for t in ts]
        never, always = sum(not any(r) for r in runs), sum(all(r) for r in runs)
        return f"{never} / {len(runs) - never - always} / {always}" if runs else "-"

    width = max(26 if k > 1 else 22, *(len(labels[a]) + 2 for a in arms))
    first_column = 34

    def row(title, fn) -> str:
        return f"{title:<{first_column}}" + "".join(f"{fn(a):>{width}}" for a in arms)

    def of(a) -> list[dict]:
        return [r for r in records if r["arm"] == a]

    def accuracy(a) -> str:
        graded = [r["passed"] for r in of(a) if r["passed"] is not None]
        return f"{sum(graded)} / {len(graded)} ({100 * sum(graded) / len(graded):.0f}%)" if graded else "-"

    def latencies(a) -> list[float]:
        """Seconds per decision (older results only have the time inside model calls)."""
        return sorted(v for r in of(a) if (v := r.get("latency", r.get("seconds"))) is not None)

    consistency = (f" pass^{k}: the chance that {k} runs of a task all pass; pass@{k}: that at least one of {k} "
                   f"passes; both averaged over tasks. Never / sometimes / always: tasks whose runs all failed, "
                   f"were mixed, or all passed." if k > 1 else " One run per task, so no pass^k or pass@k.")
    lines = [f"Decision tasks: {len({r['task'] for r in records})} tasks.{consistency} Intervals: 95% bootstrap "
             f"over tasks.", "",
             f"{'':<{first_column}}" + "".join(f"{labels[a]:>{width}}" for a in arms),
             row("Runs (graded)", lambda a: f"{len(of(a))} ({sum(len(passes[(a, t)]) for t in tasks(a))})"),
             row("Accuracy (graded runs passed)", accuracy)]
    for cat, title in [*CATEGORIES.items(), (None, "All tasks")]:
        if not any(tasks(a, cat) for a in arms):
            continue
        lines += [row(f"{title}: tasks", lambda a: str(len(tasks(a, cat)))),
                  row("  pass^1", lambda a: _pct(one(a, tasks(a, cat))))]
        if k > 1:
            lines += [row(f"  pass^{k}", lambda a: _pct(all_k(a, tasks(a, cat)))),
                      row(f"  pass@{k}", lambda a: _pct(any_k(a, tasks(a, cat)))),
                      row("  never / sometimes / always", lambda a: split(a, tasks(a, cat)))]
        differences = {}
        for other in arms[1:]:
            shared = [t for t in tasks(arms[0], cat) if (other, t) in passes]
            if len(shared) > 1:
                pairs = [(statistics.fmean(passes[(arms[0], t)]), statistics.fmean(passes[(other, t)]))
                         for t in shared]
                differences[other] = bootstrap_difference(pairs, statistics.fmean)
        if differences:
            lines.append(row("  pass^1 vs the first column", lambda a: (
                "{:+.0f} ({:+.0f} to {:+.0f})".format(*(100 * x for x in differences[a])) if a in differences else "")))
        if cat == "answerable":
            def refusals(a):
                rs = [r for r in of(a) if r["category"] == "answerable" and r["passed"] is not None]
                return f"{sum(bool(r['refused']) for r in rs)} of {len(rs)} runs"
            lines.append(row("  wrong refusals", refusals))

    def mean(a, key) -> float:
        return statistics.fmean(r.get(key, 0) for r in of(a))

    def p95(values: list[float]) -> float:
        return values[max(0, ceil(0.95 * len(values)) - 1)]  # nearest rank

    def usd(fn):
        def cell(a):
            costs = [fn(r) for r in of(a)]
            return f"{statistics.fmean(costs):.4f}" if all(c is not None for c in costs) else "n/a"
        return cell

    lines += ["",
              row("Not graded (no judge, or it failed)", lambda a: str(sum(r["passed"] is None for r in of(a)))),
              row("No accepted list (fallback)", lambda a: str(sum(not r["actions"] for r in of(a)))),
              row("Rejected submissions", lambda a: str(sum(r["rejected"] for r in of(a)))),
              row("Per run: model calls (turns)", lambda a: f"{mean(a, 'model_calls'):.2f}"),
              row("  analysis tool calls", lambda a: f"{mean(a, 'tool_calls'):.2f}"),
              row("  latency, mean / p95 (s)", lambda a: (
                  f"{statistics.fmean(latencies(a)):.1f} / {p95(latencies(a)):.1f}" if latencies(a) else "-")),
              row("  tokens, input + output", lambda a: f"{mean(a, 'input_tokens') + mean(a, 'output_tokens'):,.0f}"),
              row("  input tokens (cached)", lambda a: f"{mean(a, 'input_tokens'):,.0f} "
                                                       f"({mean(a, 'cached_input_tokens'):,.0f})"),
              row("  output tokens (reasoning)", lambda a: f"{mean(a, 'output_tokens'):,.0f} "
                                                           f"({mean(a, 'reasoning_tokens'):,.0f})"),
              row("  player cost, list (USD)", usd(cost)),
              row("  judge cost, list (USD)", usd(judge_cost))]
    if len(arms) > 1:
        lines.append(f"\nDifferences: each column minus {labels[arms[0]]}, in percentage points, paired by task.")

    lines += ["", f"By situation: pass^1{f' / pass^{k} / pass@{k}' if k > 1 else ''} (tasks)"]
    for name, s in SITUATIONS.items():
        if any(tasks(a, sit=name) for a in arms):
            def cell(a, name=name):
                ts = tasks(a, sit=name)
                if not ts:
                    return "-"
                values = _pct_plain(one(a, ts)) + (f" / {_pct_plain(all_k(a, ts))} / {_pct_plain(any_k(a, ts))}"
                                                   if k > 1 else "")
                return f"{values} ({len(ts)})"
            lines.append(row(f"  {name} [{s.category}]", cell))
    return "\n".join(lines)


def _pct_plain(values: list[float]) -> str:
    return f"{100 * statistics.fmean(values):.0f}%" if values else "-"


def list_tasks(tasks: list[dict]) -> str:
    by_situation = defaultdict(list)
    for task in tasks:
        by_situation[task["situation"]].append(task)
    lines = [f"{len(tasks)} tasks"]
    for cat, title in CATEGORIES.items():
        names = [n for n, s in SITUATIONS.items() if s.category == cat]
        lines += ["", f"{title} ({sum(len(by_situation[n]) for n in names)} tasks)"]
        for name in names:
            lines.append(f"  {name} ({len(by_situation[name])}): {SITUATIONS[name].about}")
            lines += [f"    {t['id']}: {t['title']}" for t in by_situation[name]]
    return "\n".join(lines)


def select(tasks: list[dict], only=None, limit: int | None = None) -> list[dict]:
    """The tasks of the named situations or categories, at most `limit` per situation."""
    if only:
        tasks = [t for t in tasks if t["situation"] in only or t["category"] in only]
    if limit:
        taken, kept = Counter(), []
        for t in tasks:
            if taken[t["situation"]] < limit:
                taken[t["situation"]] += 1
                kept.append(t)
        tasks = kept
    return tasks


# ---- the command line ----

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.decisions",
                                     description="Decision tasks: saved positions from 2 vs 2 games, one decision "
                                                 "each, checked by rule and by a judge (PLAN.md §15).")
    sub = parser.add_subparsers(dest="command", required=True)

    h = sub.add_parser("harvest", help="collect the task set from bot games (no API calls)")
    h.add_argument("--games", type=int, default=800, help="bot games to play at most in each round (default 800)")
    h.add_argument("--seed", type=int, default=5000, help="seed of the first game (default 5000, apart from the "
                                                          "benchmark's game seeds)")
    h.add_argument("--per-situation", type=int, default=4,
                   help="tasks to keep per situation, one per round (default 4: 200 tasks). Fewer rounds keep the "
                        "first tasks of the set: 1 gives D01-D50")
    h.add_argument("--from-round", type=int, default=1, metavar="N",
                   help="write only round N and later, numbered as in the whole set: --per-situation 5 "
                        "--from-round 5 gives D201-D250 alone, a held-out round from new boards (make fresh-tasks)")
    h.add_argument("--per-game", type=int, default=2, help="tasks to keep per game at most, so the tasks come from "
                                                           "many boards (default 2)")
    h.add_argument("--opponents", default="W,F", help="the two opponent bots (default W,F, as in 2 vs 2 runs)")
    h.add_argument("--team-bot", default="F", choices=BOTS, help="the bot playing both team seats (default F)")
    h.add_argument("--only", nargs="+", choices=SITUATIONS, metavar="SITUATION", help="collect only these")
    h.add_argument("--out", default=TASKS, help=f"where to write the tasks (default {TASKS}); their positions "
                                                "go to the states file next to it")
    h.add_argument("--force", action="store_true", help="replace an existing task set")

    li = sub.add_parser("list", help="show the task set")
    li.add_argument("tasks", nargs="?", default=TASKS)

    r = sub.add_parser("run", help="run the tasks with LLM players")
    r.add_argument("tasks", nargs="?", default=TASKS,
                   help=f"the task file (default {TASKS}; {FRESH_TASKS} is a held-out round from new boards)")
    r.add_argument("--player", nargs="+", choices=PLAYERS, default=["baseline"])
    r.add_argument("--model", nargs="+", default=[MODELS[0]], help=f"one or more (default {MODELS[0]})")
    r.add_argument("--effort", nargs="+", default=["low"],
                   help="reasoning effort, one or more (default low); with several, every task is run at each. "
                        "Kimi, and Claude through Anthropic, use their own")
    r.add_argument("--runs", type=int, default=3, help="runs of each task per arm (default 3, for pass^3)")
    r.add_argument("--judge", default=JUDGE, help=f"the model that grades replies (default {JUDGE}); none to "
                                                  "leave those runs ungraded")
    r.add_argument("--only", nargs="+", metavar="NAME", help="situations or categories (edge, unanswerable, "
                                                             "impossible, answerable)")
    r.add_argument("--limit", type=int, help="at most this many tasks per situation")
    r.add_argument("--workers", type=int, default=4, help="runs at the same time (default 4)")
    r.add_argument("--fake", action="store_true", help="offline stand-in model and judge: no API calls")
    r.add_argument("--out", default="results/decisions", help="folder for results and traces")
    r.add_argument("--resume", metavar="RESULTS",
                   help="a results file of an interrupted run with the same arms: run only the runs it doesn't "
                        "hold, add them to it (and its traces), and report on all")
    for name, flag in FLAGS.items():
        default = "on" if SETTINGS[name][0] else "off"
        r.add_argument(f"--{flag.replace('_', '-')}", choices=SWITCH, default=default,
                       help=f"as in python -m eval.run (default {default}); both runs every task each way")
    r.add_argument("--model-calls", type=int, help="agent's model calls per decision (default 4)")
    r.add_argument("--analysis-calls", type=int, help="agent's analyses per decision (default 6)")
    r.add_argument("--output-tokens", type=int, help="output tokens per decision, reasoning included (default 4000)")

    rep = sub.add_parser("report", help="the report for earlier runs")
    rep.add_argument("results", nargs="+")
    rep.add_argument("--k", type=int, help="k for pass^k (default: the runs per task)")
    args = parser.parse_args(argv)

    if args.command == "harvest":
        out = Path(args.out)
        if out.exists() and not args.force:
            parser.error(f"{out} exists; pass --force to replace it")
        opponents = args.opponents.upper().split(",")
        if len(opponents) != 2 or any(code not in BOTS for code in opponents):
            parser.error("--opponents needs two of W, F, R, e.g. W,F")
        started = time.perf_counter()
        if not 1 <= args.from_round <= args.per_situation:
            parser.error("--from-round must be between 1 and --per-situation")
        tasks = harvest(args.games, args.seed, args.per_situation, opponents, args.team_bot, args.only,
                        per_game=args.per_game)
        tasks = [t for t in tasks if t["round"] >= args.from_round]
        save_tasks(tasks, out)
        found, wanted = Counter(t["situation"] for t in tasks), args.per_situation - args.from_round + 1
        short = [f"{name} {found[name]}" for name in (args.only or SITUATIONS) if found[name] < wanted]
        print(f"{len(tasks)} tasks in {time.perf_counter() - started:.0f}s, written to {out} and {states_path(out)}"
              + (f"\nFewer than {wanted}: {', '.join(short)} (play more games with --games)"
                 if short else ""))
        print(f"See them with: python -m eval.decisions list {out}")
        if sys.flags.hash_randomization:
            print("Note: Python's hash seed differs from run to run, and the bot games with it. PYTHONHASHSEED=0 "
                  "(as make tasks sets) collects the same task set every time.")
        return

    if args.command == "list":
        print(list_tasks(load_tasks(args.tasks)))
        return

    if args.command == "report":
        records = []
        for path in args.results:
            lines = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
            if any("situation" not in r for r in lines):
                parser.error(f"{path} holds no decision-task runs (for games, use python -m eval.compare)")
            records += lines
        print(report(records, args.k))
        return

    path = Path(args.tasks)
    if not path.exists():
        parser.error(f"no task set at {path}: make one with python -m eval.decisions harvest")
    names = set(SITUATIONS) | set(CATEGORIES)
    if args.only and any(name not in names for name in args.only):
        parser.error(f"--only takes situations or categories: {', '.join([*CATEGORIES, *SITUATIONS])}")
    tasks = select(load_tasks(path), args.only, args.limit)
    if not tasks:
        parser.error("no tasks to run")
    kinds, models = list(dict.fromkeys(args.player)), list(dict.fromkeys(args.model))
    efforts = list(dict.fromkeys(args.effort))
    judge_model = None if args.judge.lower() == "none" else args.judge
    if not args.fake:
        missing = []
        for model in models + ([judge_model] if judge_model else []):
            try:
                route(model)
            except MissingKey as error:
                missing.append(str(error))
        if missing:
            parser.error("\n".join(dict.fromkeys(missing)))
    if judge_model is None:
        judge = None
    elif args.fake:
        judge = Judge(FAKE_JUDGE, fake_judge)
    else:
        judge = Judge(judge_model, respond, route(judge_model).provider.name)
    choices = {name: SWITCH[getattr(args, FLAGS[name])] for name in SETTINGS}
    arms = []
    for model in models:
        for kind in kinds:
            cls = PLAYERS[kind]
            overrides = {"output_tokens": args.output_tokens}
            if kind != "baseline":
                overrides |= {"model_calls": args.model_calls, "analysis_calls": args.analysis_calls}
            budget = dataclasses.replace(cls.DEFAULT_BUDGET, **{k: v for k, v in overrides.items() if v is not None})
            for effort in efforts:
                for variant in variants_for(kind, choices, team=True):
                    suffix = (variant_suffix(variant) + (f", {model}" if len(models) > 1 else "")
                              + (f", {effort} effort" if len(efforts) > 1 else ""))
                    arms.append(Arm(kind + suffix, cls.LABEL + suffix, kind, variant, model, effort, budget,
                                    FakeModel() if args.fake else respond,
                                    "offline" if args.fake else route(model).provider.name, args.runs))
    jobs = [(task, arm, run) for task in tasks for arm in arms
            if SITUATIONS[task["situation"]].applies(arm.variant) for run in range(1, args.runs + 1)]
    skipped = len(tasks) * len(arms) * args.runs - len(jobs)
    records = []
    if args.resume:
        results_path = Path(args.resume)
        if not results_path.exists():
            parser.error(f"no results file at {results_path}")
        records = _read_jsonl(results_path)
        held = {(r["task"], r["arm"], r["run"]) for r in named(records, len(models), len(efforts))}
        jobs = [(task, arm, run) for task, arm, run in jobs if (task["id"], arm.name, run) not in held]
        print(f"Resuming {results_path}: {len(records)} runs already there, {len(jobs)} to go")
    else:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        results_path = out / f"{stamp}_{'+'.join(kinds)}.jsonl"
    traces_path = results_path.parent / "traces" / results_path.name  # each run's prompt, steps, reply, verdict
    traces_path.parent.mkdir(exist_ok=True)
    via = "the offline stand-in model" if args.fake else ", ".join(f"{m} via {route(m).describe()}" for m in models)
    graded_by = ("no judge (replies stay ungraded)" if judge is None
                 else "the offline stand-in judge (not real grades)" if args.fake else f"judge {judge.model}")
    print(f"{len(tasks)} tasks x {len(arms)} arm(s) x {args.runs} runs = {len(jobs)} runs"
          + (f" ({skipped} skipped: settings the task needs are off)" if skipped else "")
          + f"; {', '.join(a.label for a in arms)} with {via}; {graded_by}; {args.workers} at a time")

    started = time.perf_counter()
    for done, ((task, arm, run), (record, trace)) in enumerate(
            in_parallel(jobs, args.workers, lambda job: run_task(*job, judge)), start=1):
        records.append(record)
        with results_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        with traces_path.open("a") as f:
            f.write(json.dumps(trace) + "\n")
        verdict = {True: "pass", False: "FAIL", None: "ungraded"}[record["passed"]]
        print(f"[{done}/{len(jobs)}] {task['id']}, {arm.label}, run {run}: {verdict}: {record['why']}"[:240])
    print(f"\nAll runs done in {time.perf_counter() - started:.0f}s\n")
    print(report(records, args.runs))
    print(f"\nResults: {results_path}\nTraces: {traces_path}\n"
          f"Report again later with: python -m eval.decisions report {results_path}")


if __name__ == "__main__":
    main()
