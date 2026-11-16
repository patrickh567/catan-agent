"""Compare players that played the same games (PLAN.md §8).

  python -m catan_agent.compare results/20261112-170000_baseline+agent.jsonl
  python -m catan_agent.compare results/a.jsonl results/b.jsonl --price-input 1.25 --price-output 10

Games are paired by seed, seat, opponents, turn cap, points to win and partner (2 vs 2), and each difference uses
only the games both players played, with a 95% bootstrap interval over those pairs. Paired games share the board,
the seating and the development-card deck; the dice still diverge once the players' moves differ.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict

REFERENCE = "baseline"  # every other player is compared with this one when it is present


def load(paths) -> list[dict]:
    records = []
    for path in paths:
        with open(path) as f:
            records += [json.loads(line) for line in f if line.strip()]
    return records


def task(record) -> tuple:
    return (record["seed"], record["seat"], record["opponents"], record.get("max_turns"),
            record.get("vps_to_win", 10), record.get("partner"))


def _mean(values) -> float:
    values = list(values)
    return statistics.fmean(values) if values else 0.0


def _per_decision(records, *keys) -> float:
    decisions = sum(r["decision_points"] for r in records)
    return sum(r[k] for r in records for k in keys) / decisions if decisions else 0.0


def _cost(record, prices) -> float:
    price_in, price_cached, price_out = prices
    uncached = record["input_tokens"] - record["cached_input_tokens"]
    return (uncached * price_in + record["cached_input_tokens"] * price_cached
            + record["output_tokens"] * price_out) / 1e6


def bootstrap_difference(pairs, stat, resamples: int = 4000, seed: int = 0):
    """stat(second) - stat(first) over (first, second) pairs, with a 95% percentile interval."""
    first, second = [p[0] for p in pairs], [p[1] for p in pairs]
    estimate = stat(second) - stat(first)
    rng, k = random.Random(seed), len(pairs)
    diffs = []
    for _ in range(resamples):
        idx = [rng.randrange(k) for _ in range(k)]
        diffs.append(stat([second[i] for i in idx]) - stat([first[i] for i in idx]))
    diffs.sort()
    return estimate, diffs[int(0.025 * resamples)], diffs[int(0.975 * resamples) - 1]


def report(records: list[dict], prices=None) -> str:
    arms: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        arms[r.get("arm") or r["player"]].append(r)
    names = list(arms)
    label = {name: rs[0]["player"] for name, rs in arms.items()}
    lines = []

    settings = {name: sorted({f"{r['model']} (effort {r['effort'] or 'default'})" for r in rs})
                for name, rs in arms.items()}
    if len({tuple(s) for s in settings.values()}) > 1:
        lines.append("Warning: the players used different models or effort, so differences mix "
                     "player design with model: " + "; ".join(f"{label[n]}: {', '.join(s)}" for n, s in settings.items()))

    def row(title, fn):
        return f"{title:<27}" + "".join(f"{fn(arms[n]):>24}" for n in names)

    lines += [
        f"{'':<27}" + "".join(f"{label[n]:>24}" for n in names),
        row("Games", lambda rs: str(len(rs))),
        row("Win rate", lambda rs: f"{100 * _mean(r['won'] for r in rs):.0f}% ({sum(r['won'] for r in rs)}/{len(rs)})"),
        row("Final VP (mean)", lambda rs: f"{_mean(r['victory_points'] for r in rs):.1f}"),
        row("Turns (mean); capped", lambda rs: f"{_mean(r['turns'] for r in rs):.0f}; {sum(r['capped'] for r in rs)}"),
        row("Decisions per game", lambda rs: f"{_mean(r['decision_points'] for r in rs):.1f}"),
        row("Model calls per decision", lambda rs: f"{_per_decision(rs, 'model_calls'):.2f}"),
        row("Analyses per decision", lambda rs: f"{_per_decision(rs, 'analysis_calls'):.2f}"),
        row("Input tokens per decision", lambda rs: f"{_per_decision(rs, 'input_tokens'):,.0f}"),
        row("  of which cached", lambda rs: f"{_per_decision(rs, 'cached_input_tokens'):,.0f}"),
        row("Output tokens per decision", lambda rs: f"{_per_decision(rs, 'output_tokens'):,.0f}"),
        row("  of which reasoning", lambda rs: f"{_per_decision(rs, 'reasoning_tokens'):,.0f}"),
    ]
    if prices:
        lines.append(row("Cost per game (USD)", lambda rs: f"{_mean(_cost(r, prices) for r in rs):.3f}"))
    lines += [
        row("Decision time mean / p95", lambda rs: f"{_mean(r['decision_seconds_mean'] for r in rs):.1f}s / "
                                                    f"{_mean(r['decision_seconds_p95'] for r in rs):.1f}s"),
        row("Fallbacks per game", lambda rs: f"{_mean(r['fallbacks'] for r in rs):.1f}"),
        row("Rejected lists per game", lambda rs: f"{_mean(r['rejected_submissions'] for r in rs):.1f}"),
    ]

    differences = [
        ("Win rate (points)", lambda rs: 100 * _mean(r["won"] for r in rs), "{:+.0f}"),
        ("Final VP", lambda rs: _mean(r["victory_points"] for r in rs), "{:+.2f}"),
        ("Tokens per decision", lambda rs: _per_decision(rs, "input_tokens", "output_tokens"), "{:+,.0f}"),
        ("Model calls per decision", lambda rs: _per_decision(rs, "model_calls"), "{:+.2f}"),
        ("Decision time (s)", lambda rs: _mean(r["decision_seconds_mean"] for r in rs), "{:+.1f}"),
    ]
    if prices:
        differences.append(("Cost per game (USD)", lambda rs: _mean(_cost(r, prices) for r in rs), "{:+.3f}"))
    reference = REFERENCE if REFERENCE in arms else names[0]
    for name in names:
        if name == reference:
            continue
        by_task = {task(r): r for r in arms[reference]}
        pairs = [(by_task[task(r)], r) for r in arms[name] if task(r) in by_task]
        lines += ["", f"{label[name]} minus {label[reference]}, over {len(pairs)} paired games (95% intervals):"]
        if len(pairs) < 2:
            lines.append("  Not enough paired games: run both players on the same seeds.")
            continue
        for title, stat, fmt in differences:
            estimate, low, high = bootstrap_difference(pairs, stat)
            lines.append(f"  {title:<26}{fmt.format(estimate):>9}   [{fmt.format(low)}, {fmt.format(high)}]")
        lines.append("  An interval that contains 0 means these games can't tell the players apart on that measure.")

    allocation = {}
    for name, rs in arms.items():
        totals = defaultdict(lambda: defaultdict(int))
        for r in rs:
            for kind, counts in (r.get("by_decision_type") or {}).items():
                for k, v in counts.items():
                    totals[kind][k] += v
        if totals:
            allocation[name] = totals
    if allocation:
        lines += ["", "Model calls / analyses per decision, by decision type:"]
        for name, totals in allocation.items():
            parts = [f"{kind} {t['model_calls'] / t['decisions']:.1f} / {t['analysis_calls'] / t['decisions']:.1f} "
                     f"(n={t['decisions']})" for kind, t in sorted(totals.items()) if t["decisions"]]
            lines.append(f"  {label[name]}: " + "; ".join(parts))
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Compare players that played the same games.")
    parser.add_argument("results", nargs="+", help="results .jsonl files written by catan_agent.run")
    parser.add_argument("--price-input", type=float, help="USD per million uncached input tokens (adds a cost row)")
    parser.add_argument("--price-cached", type=float, help="USD per million cached input tokens (default: input price)")
    parser.add_argument("--price-output", type=float, help="USD per million output tokens, reasoning included")
    args = parser.parse_args(argv)
    prices = None
    if args.price_input is not None and args.price_output is not None:
        cached = args.price_cached if args.price_cached is not None else args.price_input
        prices = (args.price_input, cached, args.price_output)
    elif args.price_input is not None or args.price_output is not None:
        parser.error("give both --price-input and --price-output")
    print(report(load(args.results), prices))


if __name__ == "__main__":
    main()
