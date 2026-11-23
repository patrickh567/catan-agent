"""Play Catan games with LLM players against Catanatron's bots.

  python -m eval.run --player baseline
  python -m eval.run --player baseline agent --games 20 --seed 100   # same games, then a comparison
  python -m eval.run --player agent --games 4 --vps-to-win 6 --workers 4   # quick: short games, in parallel
  python -m eval.run --player agent --fake     # offline stand-in model: no API calls
  python -m eval.run --player baseline agent --model gpt-5.6-luna claude-sonnet-5-5 --games 10   # two models
  python -m eval.run --player agent --partner same --opponents F,F   # 2 vs 2: two agents against two bots
  python -m eval.run --player agent --partner same --team-plan both --trades both --games 20   # what each helps

Game i uses seed (--seed + i), and the LLM player sits in seat (seed mod 4) unless --seat is given,
so consecutive seeds rotate through all four seats (PLAN.md §7). With several players, each game is
played by each of them: same board, seat and opponents. In 2 vs 2 games the partner sits opposite,
and --team-plan / --trades turn the shared plan and trading between partners off, or (both) play
every game each way, so the comparison shows what each feature adds. With several --model names, every game
is played with each model too (python -m catan_agent.models lists them and the keys they need).
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import queue
import random
import statistics
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from catanatron import Color, Game, RandomPlayer
from catanatron.models.enums import ActionRecord, ActionType
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.state_functions import get_actual_victory_points

from catan_agent.fake_llm import FakeModel
from catan_agent.llm import MODELS
from catan_agent.models import MissingKey, effort_for, route
from catan_agent.players import AgentPlayer, AnalysesBaselinePlayer, BaselinePlayer, LLMPlayer, ReplanPlayer
from catan_agent.seating import seat_players

from .compare import AGENT_ONLY, AGENT_TOOLS, ANALYSIS_LISTS, SETTINGS, TOOL_KINDS, report

BOTS = {"W": WeightedRandomPlayer, "F": ValueFunctionPlayer, "R": RandomPlayer}
PLAYERS = {"baseline": BaselinePlayer, "replan": ReplanPlayer, "baseline_analyses": AnalysesBaselinePlayer,
           "agent": AgentPlayer}
ONE_CALL = ("baseline", "baseline_analyses")  # one model call per decision by definition
OPPONENT_COLORS = [Color.BLUE, Color.WHITE, Color.ORANGE]
PARTNER_COLOR, TEAM_OPPONENT_COLORS = Color.WHITE, [Color.BLUE, Color.ORANGE]  # 2 vs 2: RED + WHITE
SWITCH = {"on": [True], "off": [False], "both": [True, False]}  # a setting's flag: --team-plan both, ...
FLAGS = {"team_plan": "team_plan", "trading": "trades", "structured_plan": "structured_plan",
         "open_hands": "open_hands", "threats": "threats", "discards": "discards", "partner_offers": "partner_offers",
         "hands": "hands", "turns_to_win": "turns_to_win", "prompt_analyses": "prompt_analyses",
         "compare_lists": "compare_lists", "stop_after_new_info": "stop_after_new_info",
         "compare_pointer": "compare_pointer", "close_race_pointer": "close_race_pointer", "win_chance": "win_chance",
         "close_race_budget": "close_race_budget",
         "board_analysis": "board_analysis",
         "trade_builds": "trade_builds", "knight_robber": "knight_robber"}  # each setting's command-line option


DICE = ("matched", "engine")  # --dice: each turn's roll from the seed and the turn, or Catanatron's own dice


def matched_roll(seed: int, turn: int) -> tuple[int, int]:
    """The roll on turn `turn` of game `seed`: the same in every run of the seed, whatever the players do."""
    rng = random.Random(f"dice {seed} {turn}")
    return rng.randint(1, 6), rng.randint(1, 6)


class MatchedDiceGame(Game):
    """A game whose rolls come from matched_roll, so every player compared on a seed gets the same dice
    (PLAN.md §7.1). Only the game itself: the copies a bot makes to look ahead are plain games with the engine's
    own dice, so no player can see an upcoming roll."""

    def execute(self, action, validate_action: bool = True, action_record=None):
        if action.action_type == ActionType.ROLL and action_record is None:
            action_record = ActionRecord(action, matched_roll(self.seed, self.state.num_turns))
        return super().execute(action, validate_action, action_record)


def variant_suffix(variant: dict | None = None) -> str:
    """What an arm's name and label add for the settings that differ from the defaults: "" when none do."""
    variant = variant or {}
    return "".join(f", {mark}" for name, (default, mark, _) in SETTINGS.items()
                   if variant.get(name, default) != default)


def variants_for(kind: str, choices: dict, team: bool) -> list[dict]:
    """Every combination of the settings' chosen values that plays differently for this player type:
    without a partner the 2 vs 2 settings don't apply, without a team plan its form doesn't matter, only
    the agent has tools, and without board analysis its two lists don't matter."""
    out = []
    for combo in itertools.product(*choices.values()):
        variant = dict(zip(choices, combo))
        for name, (default, _, team_only) in SETTINGS.items():
            if ((team_only and not team) or (name == "structured_plan" and not variant["team_plan"])
                    or (name == "partner_offers" and not variant.get("trading", True))
                    or (name in AGENT_TOOLS and kind not in TOOL_KINDS)
                    or (name in AGENT_ONLY and kind != "agent")
                    or (name in ANALYSIS_LISTS and not variant.get("board_analysis", SETTINGS["board_analysis"][0]))):
                variant[name] = default
        if variant not in out:
            out.append(variant)
    return out


def by_decision_type(*traces: list[dict]) -> dict:
    """Decisions, model calls and analyses per decision type, from one or more players' traces."""
    out = defaultdict(lambda: {"decisions": 0, "model_calls": 0, "analysis_calls": 0})
    for trace in traces:  # decision points are per player: partners' points can look alike
        points = defaultdict(lambda: [0, 0])
        for entry in trace:
            counts = points[tuple(entry["point"])]
            counts[0] += sum(step["type"] == "model_call" for step in entry["steps"])
            counts[1] += sum(step["type"] == "tool" and step["name"] != "submit_actions"
                             and "error" not in step["result"] for step in entry["steps"])
        for point, (calls, analyses) in points.items():
            kind = point[0]
            out[kind]["decisions"] += 1
            out[kind]["model_calls"] += calls
            out[kind]["analysis_calls"] += analyses
    return dict(out)


def play_game(player, seed: int, seat: int, opponent_codes: list[str], max_turns: int, vps_to_win: int = 10,
              partner=None, dice: str = "matched") -> dict:
    """One game. With a partner (2 vs 2), `won` means the team won, and when the partner is an LLM
    player too, the calls, tokens and decisions count both of them. With matched dice, turn N's roll depends only
    on the seed, so the players compared on a seed get the same rolls."""
    colors = TEAM_OPPONENT_COLORS if partner is not None else OPPONENT_COLORS
    opponents = [BOTS[code](color) for code, color in zip(opponent_codes, colors)]
    game_class = MatchedDiceGame if dice == "matched" else Game
    game = game_class(seat_players(seed, player, opponents, seat, partner), seed=seed, vps_to_win=vps_to_win)
    if game.state.colors[seat] != player.color or (
            partner is not None and game.state.colors[(seat + 2) % 4] != partner.color):
        raise RuntimeError("Seat placement failed: Catanatron's seat shuffle has changed.")
    started = time.perf_counter()
    while game.winning_color() is None and game.state.num_turns < max_turns:
        game.play_tick()
    for observer in game.observers:
        observer.after(game)

    winner = game.winning_color()
    vp = {c.value: get_actual_victory_points(game.state, c) for c in game.state.colors}
    team = [player] + ([partner] if partner is not None else [])
    llms = [p for p in team if isinstance(p, LLMPlayer)]
    usage = {k: sum(p.meter.snapshot()[k] for p in llms) for k in player.meter.snapshot()}
    stats = sum((p.stats for p in llms), Counter())
    latencies = [s for p in llms for s in p.latencies]
    record = {
        "seed": seed, "seat": seat, "player": player.LABEL, "model": player.model, "effort": player.effort,
        "opponents": ",".join(opponent_codes), "max_turns": max_turns, "vps_to_win": vps_to_win, "dice": dice,
        "winner": winner.value if winner else None, "won": winner in {p.color for p in team},
        "capped": winner is None,
        "turns": game.state.num_turns, "victory_points": vp[player.color.value], "all_victory_points": vp,
        "decision_points": stats["decision_points"], "model_calls": usage["calls"],
        "analysis_calls": stats["analysis_calls"], "input_tokens": usage["input_tokens"],
        "cached_input_tokens": usage["cached_input_tokens"], "output_tokens": usage["output_tokens"],
        "reasoning_tokens": usage["reasoning_tokens"], "fallbacks": stats["fallbacks"],
        "rejected_submissions": stats["rejected_submissions"], "replans": stats["replans"],
        "api_errors": stats["api_errors"], "tool_errors": stats["tool_errors"],
        "analyses_in_prompt": stats["analyses_in_prompt"], "stops_for_new_info": stats["stops_for_new_info"],
        "close_race_decisions": stats["close_race_decisions"],
        "planned_steps": stats["planned_steps"], "forced": stats["forced"],
        "plan_changes": stats["plan_changes"],
        "decision_seconds_mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
        "decision_seconds_p95": round(_p95(latencies), 2),
        "model_seconds": round(usage["seconds"], 1), "wall_seconds": round(time.perf_counter() - started, 1),
        "by_decision_type": by_decision_type(*(p.trace for p in llms)),
        "served_models": sorted({name for p in llms for name in p.served}),  # the models that answered
    }
    if partner is not None:
        record |= {"teammate": partner.color.value, "teammate_victory_points": vp[partner.color.value],
                   "llm_players": len(llms), "shared_plan": player.shares_plan, "trade_offers": stats["offers"],
                   "trades": sum(r.action.action_type.value == "CONFIRM_TRADE" for r in game.state.action_records)}
    return record


def tool_calls(trace: list[dict], color: str) -> list[dict]:
    """One row per tool call in an LLM player's trace: the turn, the decision, which of the decision's model
    calls made it, the tool, its arguments and its result. The baseline's one submission counts as a call
    of submit_actions."""
    rows = []
    for number, entry in enumerate(trace, start=1):
        model_call = 0
        for step in entry["steps"]:
            if step["type"] == "model_call":
                model_call += 1
                continue
            if step["type"] == "tool":
                tool, args, result = step["name"], step["args"], step["result"]
            elif step["type"] == "submit":
                tool, args = "submit_actions", step.get("args") or {"actions": step["actions"]}
                result = {"accepted": False, "error": step["error"]} if step["error"] else {"accepted": True}
            else:
                continue
            rows.append({"color": color, "turn": entry.get("turn"), "decision": entry["point"][0],
                         "decision_number": number, "model_call": model_call, "tool": tool, "args": args,
                         "result": result, "started": entry["started"]})
    return rows


def _p95(values: list[float]) -> float:
    if len(values) < 2:
        return values[0] if values else 0.0
    return statistics.quantiles(values, n=20)[-1]


def in_parallel(jobs: list, workers: int, fn):
    """Yield (job, fn(job)) as each finishes, running up to `workers` at once.

    Daemon threads: games mostly wait on the API, and Ctrl-C stops the run without waiting for them.
    Each Catanatron game has its own random-number generator, so games don't affect each other.
    """
    todo, done = queue.Queue(), queue.Queue()
    for job in jobs:
        todo.put(job)

    def work():
        while True:
            try:
                job = todo.get_nowait()
            except queue.Empty:
                return
            try:
                done.put((job, fn(job), None))
            except BaseException as error:  # noqa: BLE001 - re-raised in the main thread
                done.put((job, None, error))

    for _ in range(max(1, min(workers, len(jobs)))):
        threading.Thread(target=work, daemon=True).start()
    for _ in jobs:
        while True:
            try:
                job, result, error = done.get(timeout=0.5)
                break
            except queue.Empty:
                continue
        if error is not None:
            raise error
        yield job, result


def summarize(records: list[dict]) -> str:
    n = len(records)
    mean = lambda key: statistics.fmean(r[key] for r in records)  # noqa: E731
    wins = sum(r["won"] for r in records)
    return "\n".join([
        f"{records[0].get('label') or records[0]['player']}: won {wins}/{n} ({100 * wins / n:.0f}%); capped {sum(r['capped'] for r in records)}; "
        f"mean final VP {mean('victory_points'):.1f}; mean turns {mean('turns'):.0f}",
        f"  per game: {mean('decision_points'):.1f} decision points, {mean('model_calls'):.1f} model calls, "
        f"{mean('analysis_calls'):.1f} analyses, {mean('input_tokens'):,.0f} input tokens "
        f"({mean('cached_input_tokens'):,.0f} cached), {mean('output_tokens'):,.0f} output tokens "
        f"({mean('reasoning_tokens'):,.0f} reasoning), {mean('fallbacks'):.1f} fallbacks",
        f"  decision time: mean {mean('decision_seconds_mean'):.1f}s, p95 {mean('decision_seconds_p95'):.1f}s",
    ])


def resume(results_path: Path, calls_path: Path, jobs: list, arm_of) -> tuple[list[dict], list]:
    """For --resume: the games a results file holds, and the jobs still to play. Games that hit API errors don't
    count as played: they move, with their tool-call rows, to <name>_api_errors.jsonl files beside them."""
    held = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    kept, failed = [r for r in held if not r.get("api_errors")], [r for r in held if r.get("api_errors")]
    if failed:
        lost = {(r["seed"], r["arm"]) for r in failed}
        for path, rows in ((results_path, held),
                           (calls_path, [json.loads(line) for line in calls_path.read_text().splitlines()
                                         if line.strip()] if calls_path.exists() else [])):
            aside = path.with_name(f"{path.stem}_api_errors.jsonl")
            with aside.open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows if (r["seed"], r["arm"]) in lost)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows if (r["seed"], r["arm"]) not in lost))
    played = {(r["seed"], r["arm"]) for r in kept}
    todo = [job for job in jobs if (job[0], arm_of(job)) not in played]
    print(f"Resuming {results_path}: {len(kept)} games kept"
          + (f", {len(failed)} with API errors set aside to play again" if failed else "")
          + f"; {len(todo)} to play")
    return kept, todo


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Play Catan games: LLM players against Catanatron bots.")
    parser.add_argument("--player", nargs="+", choices=PLAYERS, default=["baseline"],
                        help="one or more; with several, each game is played by each of them")
    parser.add_argument("--games", type=int, default=1,
                        help="games per player (seeds); with two players, --games 4 plays 8 games")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first game; game i uses seed + i")
    parser.add_argument("--seat", type=int, choices=range(4), help="the LLM player's seat (default: seed mod 4)")
    parser.add_argument("--opponents",
                        help="three bots: W = WeightedRandom, F = ValueFunction, R = Random (default W,W,F); "
                             "with --partner, two (default W,F)")
    parser.add_argument("--partner", type=lambda s: "same" if s.lower() == "same" else s.upper(),
                        metavar="{same,W,F,R}",
                        help="play 2 vs 2: a partner in the opposite seat, against two --opponents. 'same' is a "
                             "second copy of the player (it calls the API too, and its calls, tokens and decisions "
                             "are added to the player's); W, F or R is a bot")
    parser.add_argument("--team-plan", choices=SWITCH, default="on",
                        help="with --partner: whether two LLM partners share one plan (default on). off gives each "
                             "its own plan; both plays every game each way, to compare")
    parser.add_argument("--trades", choices=SWITCH, default="on",
                        help="with --partner: whether partners may trade with each other (default on). both plays "
                             "every game each way, to compare")
    parser.add_argument("--structured-plan", choices=SWITCH, default="on",
                        help="with --partner: the team plan's fixed parts (strategy, threats, and each partner's next "
                             "build, needs and spares) instead of free text (default on); both plays every game each way")
    parser.add_argument("--open-hands", choices=SWITCH, default="off",
                        help="with --partner: partners see each other's resource cards (default off); both plays every "
                             "game each way")
    parser.add_argument("--threats", choices=SWITCH, default="on",
                        help="the agent's analyze_threats tool (default on); both plays every game each way")
    parser.add_argument("--partner-offers", choices=SWITCH, default="on",
                        help="with --partner: the agent's analyze_partner_offers tool, offers to the partner that "
                             "would let either of you build (default on; it needs --trades on); both plays "
                             "every game each way")
    parser.add_argument("--hands", choices=SWITCH, default="on",
                        help="the agent's analyze_hands tool: every other player's cards as public events show "
                             "them (default on); both plays every game each way")
    parser.add_argument("--prompt-analyses", choices=SWITCH, default="on",
                        help="the agent: whether its prompt shows the analyses that need no input, run for "
                             "each decision as for baseline_analyses, leaving it the tools that check a list "
                             "(default on); off gives it every analysis as a tool instead; both plays every "
                             "game each way")
    parser.add_argument("--close-race-budget", choices=SWITCH, default="off",
                        help="the agent: whether a decision in a close race (a player within 2 points of winning) "
                             "gets two more model calls, four more analyses and twice the output tokens (default "
                             "off); both plays every game each way")
    parser.add_argument("--win-chance", choices=SWITCH, default="off",
                        help="the agent: whether compare_lists also gives, for each opponent within 3 points of "
                             "winning, the chance it wins on its next turn after each list, and ranks the lists by "
                             "it (default off); both plays every game each way")
    parser.add_argument("--close-race-pointer", choices=SWITCH, default="off",
                        help="the agent: whether its task text, when a player is within 2 points of winning, "
                             "tells it to compare lists that win now and lists that slow the leader with "
                             "compare_lists (default off); both plays every game each way")
    parser.add_argument("--compare-pointer", choices=SWITCH, default="off",
                        help="the agent: whether its task text, on its main turns, tells it to compare the "
                             "lists that make sense with compare_lists before it submits (default off); both "
                             "plays every game each way")
    parser.add_argument("--stop-after-new-info", choices=SWITCH, default="on",
                        help="the agent: whether its list stops, and it is asked again with what happened, "
                             "after its partner answers a trade offer and after its robber steals a card, while "
                             "calls last (default on); both plays every game each way")
    parser.add_argument("--compare-lists", choices=SWITCH, default="on",
                        help="the agent's compare_lists tool: 2 or 3 candidate lists by the points each scores "
                             "and the rounds to win after it (default on); both plays every game each way")
    parser.add_argument("--turns-to-win", choices=SWITCH, default="on",
                        help="the agent's analyze_turns_to_win tool: the rounds each player needs to win, and "
                             "what would slow the fastest opponent (default on); both plays every game each way")
    parser.add_argument("--discards", choices=SWITCH, default="on",
                        help="the agent's analyze_discards tool: at a discard, the cards to keep (default on); "
                             "both plays every game each way")
    parser.add_argument("--board-analysis", choices=SWITCH, default="off",
                        help="whether the prompt adds analysis of the board to the state: a note on what each "
                             "legal move does, the expected production and bank trade rates, each spot's pip "
                             "total, and the two lists below (default off: the state and the rules only, as "
                             "the players decide on their own); both plays every game each way")
    parser.add_argument("--trade-builds", choices=SWITCH, default="on",
                        help="with --board-analysis on: whether the prompt lists the settlements and cities one "
                             "bank trade away (default on); both plays every game each way")
    parser.add_argument("--knight-robber", choices=SWITCH, default="on",
                        help="with --board-analysis on: whether the prompt lists, when a knight can be played, "
                             "the robber moves it leads to (default on); both plays every game each way")
    parser.add_argument("--dice", choices=DICE, default="matched",
                        help="matched (default): turn N's roll comes from the seed and N, so every player compared on "
                             "a seed gets the same rolls; engine: Catanatron's own dice, which diverge once the "
                             "players' moves differ")
    parser.add_argument("--vps-to-win", type=int, default=10,
                        help="victory points to win (default 10); 6 makes games about 40%% shorter")
    parser.add_argument("--workers", type=int, default=1,
                        help="games to play at the same time (default 1); more than the total number of games "
                             "has no extra effect")
    parser.add_argument("--model", nargs="+", default=[MODELS[0]],
                        help=f"one or more (default {MODELS[0]}); with several, each game is played with each. "
                             "python -m catan_agent.models lists them and the API keys they need")
    parser.add_argument("--effort", nargs="+", default=["low"],
                        help="reasoning effort, one or more (default low); with several, each game is played at "
                             "each. Pass '' to omit. Kimi, and Claude through Anthropic, use their own")
    parser.add_argument("--max-turns", type=int, default=250, help="end a game after this many turns (all players)")
    parser.add_argument("--model-calls", type=int, help="agent's model calls per decision point (default 4)")
    parser.add_argument("--analysis-calls", type=int, help="agent's analyses per decision point (default 6)")
    parser.add_argument("--output-tokens", type=int,
                        help="output tokens per decision point, reasoning included, for every player (default 4000)")
    parser.add_argument("--fake", action="store_true", help="use the offline stand-in model: no API calls")
    parser.add_argument("--out", default="results", help="folder for results and traces")
    parser.add_argument("--resume", metavar="RESULTS",
                        help="a results file of an interrupted run with the same settings: play only the games it "
                             "doesn't hold, add them to it, and report on all. Its games that hit API errors are "
                             "moved to <name>_api_errors.jsonl beside it and played again")
    args = parser.parse_args(argv)

    team = args.partner is not None
    if team and args.partner != "same" and args.partner not in BOTS:
        parser.error("--partner must be same, W, F or R")
    choices = {name: SWITCH[getattr(args, FLAGS[name])] for name in SETTINGS}
    if not team and any(SETTINGS[name][2] and choices[name] != [SETTINGS[name][0]] for name in SETTINGS):
        parser.error("--team-plan, --trades, --structured-plan, --open-hands and --partner-offers are for 2 vs 2 "
                     "games: add --partner")
    variants = {kind: variants_for(kind, choices, team) for kind in dict.fromkeys(args.player)}
    opponents = (args.opponents or ("W,F" if team else "W,W,F")).upper().split(",")
    if len(opponents) != (2 if team else 3) or any(code not in BOTS for code in opponents):
        parser.error("with --partner, --opponents needs two of W, F, R, e.g. W,F" if team
                     else "--opponents needs three of W, F, R, e.g. W,W,F")
    kinds = list(dict.fromkeys(args.player))
    models = list(dict.fromkeys(args.model))
    efforts = list(dict.fromkeys(args.effort))
    if not args.fake:
        missing = []
        for model in models:
            try:
                route(model)
            except MissingKey as error:
                missing.append(str(error))
        if missing:
            parser.error("\n".join(missing))
    budgets = {}
    for kind in kinds:
        cls = PLAYERS[kind]
        # The baselines are one call without analysis calls by definition; only the token ceiling is shared.
        overrides = {"output_tokens": args.output_tokens}
        if kind not in ONE_CALL:
            overrides |= {"model_calls": args.model_calls, "analysis_calls": args.analysis_calls}
        budgets[kind] = dataclasses.replace(cls.DEFAULT_BUDGET, **{k: v for k, v in overrides.items() if v is not None})

    if args.resume:  # an interrupted run: its folder and name
        results_path = Path(args.resume)
        if not results_path.exists():
            parser.error(f"no results file at {results_path}")
        out, stamp = results_path.parent, results_path.name.split("_")[0]
    else:
        out, stamp = Path(args.out), datetime.now().strftime("%Y%m%d-%H%M%S")
        results_path = out / f"{stamp}_{'+'.join(kinds)}.jsonl"
    (out / "traces").mkdir(parents=True, exist_ok=True)
    calls_path = out / "tool_calls" / results_path.name  # one line per tool call, for every decision
    calls_path.parent.mkdir(exist_ok=True)
    who = " and ".join(PLAYERS[k].LABEL for k in kinds)
    versus = (f"2 vs 2 with partner {args.partner} (WHITE), against {','.join(opponents)}; team plan "
              f"{args.team_plan}, trades {args.trades}, structured plan {args.structured_plan}, open hands "
              f"{args.open_hands}, partner offers tool {args.partner_offers}" if team
              else f"vs {','.join(opponents)}")
    versus += (f"; threats tool {args.threats}; hands tool {args.hands}; turns-to-win tool {args.turns_to_win}; "
               f"discards tool {args.discards}; analyses in the agent's prompt {args.prompt_analyses}; "
               f"compare-lists tool {args.compare_lists} (pointers: main turns {args.compare_pointer}, close "
               f"races {args.close_race_pointer}; win chance {args.win_chance}); close-race budget "
               f"{args.close_race_budget}; "
               f"asked again after news {args.stop_after_new_info}; "
               f"board analysis {args.board_analysis}")
    if args.board_analysis != "off":
        versus += f" (trade builds {args.trade_builds}, knight robber moves {args.knight_robber})"
    versus += f"; {args.dice} dice"
    via = "the offline fake model" if args.fake else ", ".join(f"{m} via {route(m).describe()}" for m in models)
    print(f"{who} with {via} (effort {', '.join(e or 'default' for e in efforts)}) {versus}; "
          f"first to {args.vps_to_win} VP; "
          f"{args.games} game(s) each{f' in {n} variants' if (n := max(map(len, variants.values()))) > 1 else ''}, "
          f"{args.workers} at a time")
    asked = next((e for e in efforts if e), "")
    own_effort = [m for m in models if asked and not effort_for(m, asked)]
    if own_effort:
        print(f"{', '.join(own_effort)} set their own reasoning effort; --effort applies to the other models.")

    def llm_player(kind, color, variant, model, effort):
        return PLAYERS[kind](color, model=model, effort=effort, budget=budgets[kind], teams=team,
                             **variant, **({"responder": FakeModel()} if args.fake else {}))

    def model_suffix(model):  # in arm names, when the run has several models
        return f", {model}" if len(models) > 1 else ""

    def effort_suffix(effort):  # in arm names, when the run has several efforts
        return f", {effort or 'default'} effort" if len(efforts) > 1 else ""

    def play(job):
        seed, seat, kind, variant, model, effort = job
        player = llm_player(kind, Color.RED, variant, model, effort)
        partner = None
        if args.partner == "same":
            partner = llm_player(kind, PARTNER_COLOR, variant, model, effort)
        elif team:
            partner = BOTS[args.partner](PARTNER_COLOR)
        suffix = variant_suffix(variant) + model_suffix(model) + effort_suffix(effort)
        record = play_game(player, seed, seat, opponents, args.max_turns, args.vps_to_win, partner, args.dice)
        record |= {"arm": kind + suffix, "label": PLAYERS[kind].LABEL + suffix}
        record |= {name: value for name, value in variant.items()
                   if (team or not SETTINGS[name][2]) and (name not in AGENT_TOOLS or kind in TOOL_KINDS)
                   and (name not in AGENT_ONLY or kind == "agent")
                   and (name not in ANALYSIS_LISTS or variant.get("board_analysis"))}
        if team:
            record["partner"] = args.partner
        record["provider"] = "offline" if args.fake else route(model).provider.name
        return record, player, partner

    jobs = [(args.seed + i, args.seat if args.seat is not None else (args.seed + i) % 4, kind, variant, model, effort)
            for i in range(args.games) for model in models for effort in efforts for kind in kinds
            for variant in variants[kind]]
    arms = list(dict.fromkeys(kind + variant_suffix(variant) + model_suffix(model) + effort_suffix(effort)
                              for _, _, kind, variant, model, effort in jobs))
    records = []
    if args.resume:
        records, jobs = resume(results_path, calls_path, jobs, lambda job: job[2] + variant_suffix(job[3])
                               + model_suffix(job[4]) + effort_suffix(job[5]))
    started = time.perf_counter()
    for done, ((seed, seat, kind, variant, model, effort), (record, player, partner)) in enumerate(
            in_parallel(jobs, args.workers, play), start=1):
        records.append(record)
        with results_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        trace = {"result": record, "final_plan": player.memory, "decisions": player.trace}
        if isinstance(partner, LLMPlayer):
            trace["partner"] = {"color": partner.color.value, "final_plan": partner.memory,
                                "decisions": partner.trace}
        llms = [p for p in (player, partner) if isinstance(p, LLMPlayer)]
        rows = sorted((row for p in llms for row in tool_calls(p.trace, p.color.value)),
                      key=lambda row: (row["started"], row["turn"] or 0))  # the clock can tie on Windows
        with calls_path.open("a") as f:  # both partners, in the order they decided
            for row in rows:
                del row["started"]
                f.write(json.dumps({"seed": seed, "seat": seat, "arm": record["arm"]} | row) + "\n")
        slug = ((variant_suffix(variant) + model_suffix(model) + effort_suffix(effort))
                .replace(", ", "_").replace(" ", "-").replace("/", "-"))
        (out / "traces" / f"{stamp}_{kind}{slug}_seed{seed}.json").write_text(json.dumps(trace, indent=1))
        if record["won"]:
            outcome = "WON" if record["winner"] == player.color.value else f"WON (partner {record['winner']})"
        else:
            outcome = f"lost to {record['winner']}" if record["winner"] else "capped"
        trades = f", {record['trades']} trades between partners" if team else ""
        print(f"[{done}/{len(jobs)}] seed {seed} seat {seat} {record['arm']}: {outcome}, {record['victory_points']} VP, "
              f"{record['turns']} turns, {record['model_calls']} model calls, {record['fallbacks']} fallbacks"
              f"{trades}, {record['wall_seconds']:.0f}s")

    print(f"\nAll games done in {time.perf_counter() - started:.0f}s\n")
    for arm in arms:
        print(summarize([r for r in records if r["arm"] == arm]))
    if len(arms) > 1:
        print()
        print(report(records))
    print(f"\nResults: {results_path}\nTool calls: {calls_path}\nTraces: {out / 'traces'}")
    if len(arms) > 1:
        print(f"Compare again later with: python -m eval.compare {results_path}")


if __name__ == "__main__":
    main()
