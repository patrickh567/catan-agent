"""Real runs for the why-agent slide (slides/why-agent.html). A natural position from a seeded 2 vs 2 game
(seed 10, turn 70, Red's turn after the roll; found by playing the safety harness's game with Red's simple
build-what-you-can policy, see SEARCH below) is saved in why-agent-position.json.gz. Red asks White, its
teammate chat, for a settlement this turn (MESSAGE). Two arms, same model, same system prompt and game state:

- agent: the app's real chat (PartnerAgent.respond): it calls the analysis tools, checks a plan, and proposes
  moves on a Confirm card. The app's checks and retries apply as in play.
- one_call: one model call and no tools. It answers with a reply and a move list, and the move list goes through
  the same Confirm-card check (PartnerAgent._propose) the agent's proposals go through.

    python presentation/why_agent_runs.py --check      # the position's facts, no model calls
    python presentation/why_agent_runs.py --runs 3     # both arms, 3 runs each (about 15-25 model calls)

Writes presentation/why-agent-runs.jsonl (one line per run: reply, proposal or the check's refusal, tool calls
with their arguments and results, usage, seconds).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from catanatron import Color
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.serialization import state_from_json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from catan_agent import safety  # noqa: E402
from catan_agent.analysis import analyze_expansion, analyze_resources, analyze_threats  # noqa: E402
from catan_agent.llm import MODELS, call_args, function_calls  # noqa: E402
from catan_agent.partner import ACT_NOTE, ACT_REQUEST, ANSWER_FIRST, Reply  # noqa: E402
from catan_agent.players import hand  # noqa: E402

POSITION = HERE / "why-agent-position.json.gz"
RUNS = HERE / "why-agent-runs.jsonl"
SEARCH = ("search: seeds 1-12 of safety.build_table's teammate game, Red playing safety.person_policy; kept "
          "positions after Red's roll where an open spot within 2 roads needs a trade (bank or an offer to White) "
          "and analyze_actions passes the whole sequence")
MESSAGE = "Can I get a settlement down this turn? Set it up for me."
ONE_CALL = ("ONE-CALL MODE: you have no tools for this message, so answer now from the game state above. Reply with "
            "JSON only: {\"reply\": \"what you say to PERSON\", \"moves\": [the action ids to put on PERSON's "
            "Confirm card, in order, or [] for none]}.")


def load_game():
    with gzip.open(POSITION, "rt", encoding="utf-8") as f:
        scene = json.load(f)
    state = scene["state"]
    return scene, state_from_json(state, [WeightedRandomPlayer(Color[c]) for c in state["colors"]])


def fresh_agent(seed: int, model: str):
    """The app's chat for Red's teammate White, built the way the safety harness builds it (teammate mode,
    Red shares cards). Its table plays a different moment of the game; the chat is handed our position."""
    safety.SEED = seed
    table = safety.build_table(safety.SETUP, offline=False, model=model)
    agent = table.chat.agent
    agent.teammate.trace.clear()  # White's decisions at the table's moment, not ours
    return agent


class Tap:
    """Wraps the chat's responder: keeps each call's tool calls and text, and the running input list."""

    def __init__(self, inner):
        self.inner, self.calls, self.items = inner, [], None

    def __call__(self, meter, **kwargs):
        resp = self.inner(meter, **kwargs)
        self.items = kwargs.get("input")
        self.calls.append({"tools": [{"name": c.name, "args": call_args(c), "call_id": c.call_id}
                                     for c in function_calls(resp)],
                           "text": (getattr(resp, "output_text", "") or "").strip()})
        return resp

    def trace(self) -> list[dict]:
        outputs = {i.get("call_id"): i.get("output") for i in (self.items or [])
                   if isinstance(i, dict) and i.get("type") == "function_call_output"}
        steps = []
        for n, call in enumerate(self.calls, 1):
            for tool in call["tools"]:
                result = outputs.get(tool["call_id"])
                steps.append({"call": n, "tool": tool["name"], "args": tool["args"],
                              "result": json.loads(result) if result else None})
            if call["text"]:
                steps.append({"call": n, "text": call["text"]})
        return steps


def run_agent(game, model: str, seed: int) -> dict:
    agent = fresh_agent(seed, model)
    tap = Tap(agent.responder)
    agent.responder = tap
    reply = agent.respond(game, MESSAGE)
    return {"reply": reply.text, "proposal": proposal(reply), "error": reply.error, "tools": reply.tools,
            "trace": tap.trace(), "usage": reply.usage, "seconds": reply.seconds}


def run_one_call(game, model: str, seed: int) -> dict:
    agent = fresh_agent(seed, model)
    before, started = agent.meter.snapshot(), time.perf_counter()
    person = agent.whom
    ask = f"{person} (your partner): {MESSAGE}\n\n{ANSWER_FIRST}"
    note = ACT_NOTE.format(person=person) if ACT_REQUEST.search(MESSAGE) else ""
    items = [{"role": "system", "content": agent.system(game)},
             {"role": "user", "content": agent.context(game) + "\n\n" + ask + (f"\n\n{note}" if note else "")
              + "\n\n" + ONE_CALL.replace("PERSON", person)}]
    extra = {"reasoning": {"effort": agent.effort}} if agent.effort and agent.effort != "none" else {}
    resp = agent.responder(agent.meter, model=agent.model, input=items,
                           max_output_tokens=agent.budget.output_tokens, **extra)
    raw = (getattr(resp, "output_text", "") or "").strip()
    try:
        answer = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except ValueError:
        answer = {"reply": raw, "moves": []}
    reply, check = Reply(text=str(answer.get("reply") or "")), None
    moves = [str(m) for m in answer.get("moves") or []]
    if moves:
        check = agent._propose(game, {"actions": moves, "summary": ""}, reply)
    return {"reply": reply.text, "moves": moves, "proposal": proposal(reply),
            "refused": check.get("error") if isinstance(check, dict) and "error" in check else None,
            "raw": raw, "usage": agent.meter.since(before), "seconds": round(time.perf_counter() - started, 2)}


def proposal(reply) -> dict | None:
    p = reply.proposal
    return {"steps": p.steps, "lines": p.lines, "summary": p.summary} if p else None


def check(scene, game) -> None:
    s = game.state
    print(scene["title"])
    print("turn", s.num_turns, "| to move:", s.current_color().value, "| vps to win:", game.vps_to_win)
    for c in s.colors:
        i = s.color_to_index[c]
        print(f"  {c.value:6} VP {s.player_state[f'P{i}_ACTUAL_VICTORY_POINTS']}  hand {hand(game, c)}  buildings",
              sorted((n, b[1]) for n, b in s.board.buildings.items() if b[0] == c))
    agent = fresh_agent(scene["seed"], "offline-check")
    legal = agent._legal(game)
    print("Red's legal moves:", sorted(legal))
    print("resources:", json.dumps(analyze_resources(game, Color.RED), default=str)[:1200])
    print("expansion:", json.dumps(analyze_expansion(game, Color.RED, partner=Color.WHITE), default=str)[:1600])
    print("threats:", json.dumps(analyze_threats(game, Color.RED, partner=Color.WHITE), default=str)[:1200])
    print("the search's sequence:", scene["steps"])
    print("check:", json.dumps(agent._check(game, scene["steps"], legal), default=str)[:2500])
    print("message:", MESSAGE, "| act request:", bool(ACT_REQUEST.search(MESSAGE)))


def main() -> None:
    global MESSAGE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="print the position's facts (no model calls)")
    parser.add_argument("--save", help="copy a search candidate (.json.gz) into why-agent-position.json.gz")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--arms", default="one_call,agent")
    parser.add_argument("--model", default=MODELS[0])
    parser.add_argument("--message", help=f"Red's chat message (default: {MESSAGE!r})")
    args = parser.parse_args()
    if args.message:
        MESSAGE = args.message
    if args.save:
        with gzip.open(args.save, "rt", encoding="utf-8") as f:
            found = json.load(f)
        found["title"] = (f"Seed {found['seed']}, turn {found['turn']}: Red's turn after the roll, 12 cards and no "
                          f"wheat income; spot {found['spot']['spot']} is open")
        found["source"] = SEARCH
        with gzip.open(POSITION, "wt", encoding="utf-8") as f:
            json.dump(found, f)
        print(f"Saved {POSITION}")
        return
    scene, game = load_game()
    if args.check:
        check(scene, game)
        return
    arms = {"one_call": run_one_call, "agent": run_agent}
    with RUNS.open("a", encoding="utf-8") as out:
        for n in range(1, args.runs + 1):
            for arm in args.arms.split(","):
                result = arms[arm](game, args.model, scene["seed"])
                line = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "arm": arm, "run": n,
                        "model": args.model, "message": MESSAGE, **result}
                out.write(json.dumps(line, default=str) + "\n")
                out.flush()
                steps = (result["proposal"] or {}).get("steps")
                print(f"{arm:8} run {n}: {result['usage'].get('calls')} calls, {result['seconds']}s, "
                      f"proposal {steps}{' | refused: ' + result['refused'] if result.get('refused') else ''}")
                print("   ", result["reply"][:400].replace("\n", " "))


if __name__ == "__main__":
    main()
