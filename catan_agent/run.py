"""Play Catan games with LLM players against Catanatron's bots.

  python -m catan_agent.run --player baseline
  python -m catan_agent.run --player baseline agent --games 20 --seed 100   # same games, then a comparison
  python -m catan_agent.run --player agent --games 4 --vps-to-win 6 --workers 4   # quick: short games, in parallel
  python -m catan_agent.run --player agent --fake     # offline stand-in model: no API calls

Game i uses seed (--seed + i), and the LLM player sits in seat (seed mod 4) unless --seat is given,
so consecutive seeds rotate through all four seats (PLAN.md §7). With several players, each game is
played by each of them: same board, seat and opponents.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import queue
import random
import statistics
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from catanatron import Color, Game, RandomPlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.state_functions import get_actual_victory_points

from .compare import report
from .fake_llm import FakeModel
from .llm import MODELS, backend
from .players import AgentPlayer, BaselinePlayer

BOTS = {"W": WeightedRandomPlayer, "F": ValueFunctionPlayer, "R": RandomPlayer}
PLAYERS = {"baseline": BaselinePlayer, "agent": AgentPlayer}
OPPONENT_COLORS = [Color.BLUE, Color.WHITE, Color.ORANGE]


def seat_in_order(seed: int, seating: list) -> list:
    """The list to give Catanatron so that seating[0] sits in seat 0 (plays first), seating[1] in seat 1, ...

    Catanatron seats players with random.Random(seed).sample(players, 4) before anything else draws
    from that generator, so the shuffle is known from the seed alone. Callers check the result.
    """
    shuffle = random.Random(seed).sample(range(len(seating)), len(seating))  # seat j gets list position shuffle[j]
    order = [None] * len(seating)
    for seat, player in enumerate(seating):
        order[shuffle[seat]] = player
    return order


def seat_players(seed: int, player, opponents: list, seat: int) -> list:
    """Seat `player` in `seat` (0 plays first) and the opponents in the other seats, in order."""
    seating = list(opponents)
    seating.insert(seat, player)
    return seat_in_order(seed, seating)


def by_decision_type(trace: list[dict]) -> dict:
    """Decisions, model calls and analyses per decision type, from a player's trace."""
    points = defaultdict(lambda: [0, 0])
    for entry in trace:
        counts = points[tuple(entry["point"])]
        counts[0] += sum(step["type"] == "model_call" for step in entry["steps"])
        counts[1] += sum(step["type"] == "tool" and step["name"] != "submit_actions"
                         and "error" not in step["result"] for step in entry["steps"])
    out = defaultdict(lambda: {"decisions": 0, "model_calls": 0, "analysis_calls": 0})
    for (kind, _), (calls, analyses) in points.items():
        out[kind]["decisions"] += 1
        out[kind]["model_calls"] += calls
        out[kind]["analysis_calls"] += analyses
    return dict(out)


def play_game(player, seed: int, seat: int, opponent_codes: list[str], max_turns: int, vps_to_win: int = 10) -> dict:
    opponents = [BOTS[code](color) for code, color in zip(opponent_codes, OPPONENT_COLORS)]
    game = Game(seat_players(seed, player, opponents, seat), seed=seed, vps_to_win=vps_to_win)
    if game.state.colors[seat] != player.color:
        raise RuntimeError("Seat placement failed: Catanatron's seat shuffle has changed.")
    started = time.perf_counter()
    while game.winning_color() is None and game.state.num_turns < max_turns:
        game.play_tick()
    for observer in game.observers:
        observer.after(game)

    winner = game.winning_color()
    vp = {c.value: get_actual_victory_points(game.state, c) for c in game.state.colors}
    usage, stats, latencies = player.meter.snapshot(), player.stats, player.latencies
    return {
        "seed": seed, "seat": seat, "player": player.LABEL, "model": player.model, "effort": player.effort,
        "opponents": ",".join(opponent_codes), "max_turns": max_turns, "vps_to_win": vps_to_win,
        "winner": winner.value if winner else None, "won": winner == player.color, "capped": winner is None,
        "turns": game.state.num_turns, "victory_points": vp[player.color.value], "all_victory_points": vp,
        "decision_points": stats["decision_points"], "model_calls": usage["calls"],
        "analysis_calls": stats["analysis_calls"], "input_tokens": usage["input_tokens"],
        "cached_input_tokens": usage["cached_input_tokens"], "output_tokens": usage["output_tokens"],
        "reasoning_tokens": usage["reasoning_tokens"], "fallbacks": stats["fallbacks"],
        "rejected_submissions": stats["rejected_submissions"], "replans": stats["replans"],
        "api_errors": stats["api_errors"], "planned_steps": stats["planned_steps"], "forced": stats["forced"],
        "decision_seconds_mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
        "decision_seconds_p95": round(_p95(latencies), 2),
        "model_seconds": round(usage["seconds"], 1), "wall_seconds": round(time.perf_counter() - started, 1),
        "by_decision_type": by_decision_type(player.trace),
    }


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
        f"{records[0]['player']}: won {wins}/{n} ({100 * wins / n:.0f}%); capped {sum(r['capped'] for r in records)}; "
        f"mean final VP {mean('victory_points'):.1f}; mean turns {mean('turns'):.0f}",
        f"  per game: {mean('decision_points'):.1f} decision points, {mean('model_calls'):.1f} model calls, "
        f"{mean('analysis_calls'):.1f} analyses, {mean('input_tokens'):,.0f} input tokens "
        f"({mean('cached_input_tokens'):,.0f} cached), {mean('output_tokens'):,.0f} output tokens "
        f"({mean('reasoning_tokens'):,.0f} reasoning), {mean('fallbacks'):.1f} fallbacks",
        f"  decision time: mean {mean('decision_seconds_mean'):.1f}s, p95 {mean('decision_seconds_p95'):.1f}s",
    ])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Play Catan games: LLM players against Catanatron bots.")
    parser.add_argument("--player", nargs="+", choices=PLAYERS, default=["baseline"],
                        help="one or more; with several, each game is played by each of them")
    parser.add_argument("--games", type=int, default=1,
                        help="games per player (seeds); with two players, --games 4 plays 8 games")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first game; game i uses seed + i")
    parser.add_argument("--seat", type=int, choices=range(4), help="the LLM player's seat (default: seed mod 4)")
    parser.add_argument("--opponents", default="W,W,F",
                        help="three bots: W = WeightedRandom, F = ValueFunction, R = Random (default W,W,F)")
    parser.add_argument("--vps-to-win", type=int, default=10,
                        help="victory points to win (default 10); 6 makes games about 40%% shorter")
    parser.add_argument("--workers", type=int, default=1,
                        help="games to play at the same time (default 1); more than the total number of games "
                             "has no extra effect")
    parser.add_argument("--model", default=MODELS[0], help=f"default {MODELS[0]} (set CATAN_MODELS to change)")
    parser.add_argument("--effort", default="low", help="reasoning effort; pass '' to omit")
    parser.add_argument("--max-turns", type=int, default=250, help="end a game after this many turns (all players)")
    parser.add_argument("--model-calls", type=int, help="agent's model calls per decision point (default 4)")
    parser.add_argument("--analysis-calls", type=int, help="agent's analyses per decision point (default 6)")
    parser.add_argument("--output-tokens", type=int,
                        help="output tokens per decision point, reasoning included, for every player (default 4000)")
    parser.add_argument("--fake", action="store_true", help="use the offline stand-in model: no API calls")
    parser.add_argument("--out", default="results", help="folder for results and traces")
    args = parser.parse_args(argv)

    opponents = args.opponents.upper().split(",")
    if len(opponents) != 3 or any(code not in BOTS for code in opponents):
        parser.error("--opponents needs three of W, F, R, e.g. W,W,F")
    kinds = list(dict.fromkeys(args.player))
    budgets = {}
    for kind in kinds:
        cls = PLAYERS[kind]
        # The baseline is one call without analyses by definition; only the token ceiling is shared.
        overrides = {"output_tokens": args.output_tokens}
        if kind != "baseline":
            overrides |= {"model_calls": args.model_calls, "analysis_calls": args.analysis_calls}
        budgets[kind] = dataclasses.replace(cls.DEFAULT_BUDGET, **{k: v for k, v in overrides.items() if v is not None})

    out = Path(args.out)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_path = out / f"{stamp}_{'+'.join(kinds)}.jsonl"
    who = " and ".join(PLAYERS[k].LABEL for k in kinds)
    print(f"{who} with {'the offline fake model' if args.fake else f'{args.model} via {backend()}'}"
          f" (effort {args.effort or 'default'}) vs {','.join(opponents)}; first to {args.vps_to_win} VP; "
          f"{args.games} game(s) each, {args.workers} at a time")

    def play(job):
        seed, seat, kind = job
        player = PLAYERS[kind](Color.RED, model=args.model, effort=args.effort, budget=budgets[kind],
                               **({"responder": FakeModel()} if args.fake else {}))
        record = play_game(player, seed, seat, opponents, args.max_turns, args.vps_to_win) | {"arm": kind}
        return record, player

    jobs = [(args.seed + i, args.seat if args.seat is not None else (args.seed + i) % 4, kind)
            for i in range(args.games) for kind in kinds]
    started = time.perf_counter()
    records = []
    for done, ((seed, seat, kind), (record, player)) in enumerate(in_parallel(jobs, args.workers, play), start=1):
        records.append(record)
        with results_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        trace_path = out / "traces" / f"{stamp}_{kind}_seed{seed}.json"
        trace_path.write_text(json.dumps({"result": record, "final_plan": player.memory,
                                          "decisions": player.trace}, indent=1))
        outcome = "WON" if record["won"] else f"lost to {record['winner']}" if record["winner"] else "capped"
        print(f"[{done}/{len(jobs)}] seed {seed} seat {seat} {kind}: {outcome}, {record['victory_points']} VP, "
              f"{record['turns']} turns, {record['model_calls']} model calls, {record['fallbacks']} fallbacks, "
              f"{record['wall_seconds']:.0f}s")

    print(f"\nAll games done in {time.perf_counter() - started:.0f}s\n")
    for kind in kinds:
        print(summarize([r for r in records if r["arm"] == kind]))
    if len(kinds) > 1:
        print()
        print(report(records))
    print(f"\nResults: {results_path}  Traces: {out / 'traces'}")
    if len(kinds) > 1:
        print(f"Compare again later with: python -m catan_agent.compare {results_path}")


if __name__ == "__main__":
    main()
