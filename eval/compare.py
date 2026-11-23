"""Compare players that played the same games (PLAN.md §8).

  python -m eval.compare results/20261112-170000_baseline+agent.jsonl
  python -m eval.compare results/a.jsonl results/b.jsonl --price-input 1.25 --price-output 10

Games are paired by seed, seat, opponents, turn cap, points to win, partner (2 vs 2) and dice, and each difference
uses only the games both players played, with a 95% bootstrap interval over those pairs. Paired games share the
board, the seating and the development-card deck, and with matched dice (the runner's default) every roll too. What
still diverges once the players' moves differ is the rest of the engine's randomness, such as robber steals and the
bots' random choices.

Players are told apart by their type, their settings (team plan, trades, structured plan, open hands, the threats
tool, the board analysis in the prompt and its two lists) and their model and effort, so runs made with
different settings, even before a setting existed, compare correctly. Every other player is compared with a reference: the one with the fewest of
those features turned on, so a run with a setting at "both" shows what it adds; among equals, the baseline.

Cost per game uses --price-input/--price-output for every player when given, and otherwise each game's model at
its list price through the provider that served it (models.py), for the models whose price is known.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict

from catan_agent.models import price

REFERENCE = "baseline"  # among players with the same features, the others are compared with this one
LADDERS = (("baseline", "replan", "agent"),  # each adds one thing to the one before: calling again, then tools
           ("baseline", "baseline_analyses", "agent"))  # or: the analyses in the prompt, then choosing them
# when a run has all the players of one of these, each is also compared with the one before it
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")  # reasoning efforts, least first
SETTINGS = {  # a player setting the runner can vary: (default, how an arm's name marks the other value, 2 vs 2 only)
    "team_plan": (True, "no team plan", True),
    "trading": (True, "no trades", True),
    "structured_plan": (True, "free plan", True),
    "open_hands": (False, "open hands", True),
    "threats": (True, "no threats tool", False),
    "discards": (True, "no discards tool", False),
    "partner_offers": (True, "no partner offers tool", True),
    "hands": (True, "no hands tool", False),
    "turns_to_win": (True, "no turns-to-win tool", False),
    "prompt_analyses": (True, "no analyses in prompt", False),
    "compare_lists": (True, "no compare-lists tool", False),
    "stop_after_new_info": (True, "not asked again after news", False),
    "compare_pointer": (True, "no compare pointer", False),
    "close_race_pointer": (True, "no close-race pointer", False),
    "win_chance": (True, "no win chance", False),
    "close_race_budget": (True, "no close-race budget", False),
    "board_analysis": (False, "board analysis", False),
    "trade_builds": (True, "no trade builds", False),
    "knight_robber": (True, "no knight robber moves", False),
}
LEGACY = {"team_plan": True, "trading": True, "structured_plan": False, "open_hands": False, "threats": False,
          "discards": False, "partner_offers": False, "hands": False, "turns_to_win": False, "prompt_analyses": False,
          "compare_lists": False, "stop_after_new_info": False, "compare_pointer": False, "close_race_pointer": False,
          "win_chance": False, "close_race_budget": False,
          "board_analysis": True,
          "trade_builds": False, "knight_robber": False}
# ^ what games recorded before a setting existed were played with
ANALYSIS_LISTS = ("trade_builds", "knight_robber")  # parts of the board analysis: they apply only with it on
# Settings that turn one of the agent's analyses on or off, for the players that get them: the agent, as
# tools, and baseline_analyses, in its prompt
AGENT_TOOLS = ("threats", "discards", "partner_offers", "hands", "turns_to_win")
TOOL_KINDS = ("agent", "baseline_analyses")
AGENT_ONLY = ("prompt_analyses", "compare_lists", "stop_after_new_info", "compare_pointer",  # the agent alone
              "close_race_pointer", "win_chance", "close_race_budget")


def effort_rank(effort) -> int:
    return EFFORTS.index(effort) if effort in EFFORTS else len(EFFORTS)


def load(paths) -> list[dict]:
    records = []
    for path in paths:
        with open(path) as f:
            records += [json.loads(line) for line in f if line.strip()]
    return records


def task(record) -> tuple:
    return (record["seed"], record["seat"], record["opponents"], record.get("max_turns"),
            record.get("vps_to_win", 10), record.get("partner"), record.get("dice", "engine"))


def kind(record) -> str:
    return (record.get("arm") or record["player"]).split(",")[0]


def setting(record, name):
    """A game's value for a setting, or None where it doesn't apply: 2 vs 2 settings in solo games, the
    agent's tools for any other player, and the board analysis's two lists without board analysis."""
    team_only = SETTINGS[name][2]
    if ((team_only and "teammate" not in record) or (name in AGENT_TOOLS and kind(record) not in TOOL_KINDS)
            or (name in AGENT_ONLY and kind(record) != "agent")):
        return None
    if name in ANALYSIS_LISTS and not setting(record, "board_analysis"):
        return None
    return record.get(name, LEGACY[name])


def features_on(record) -> int:
    """How many of the settings that add something were on: team plan, trades, structured plan, open hands,
    the threats tool, the board analysis and its two lists."""
    return sum(bool(setting(record, name)) for name in SETTINGS)


def arm(record) -> tuple:
    """What tells players apart: type, settings, model and effort."""
    return (kind(record), tuple(setting(record, name) for name in SETTINGS), record.get("model"), record.get("effort"))


def team_vp(record) -> int:
    """The leading partner's victory points: how close the team came to winning."""
    return max(record["victory_points"], record["teammate_victory_points"])


def _mean(values) -> float:
    values = list(values)
    return statistics.fmean(values) if values else 0.0


def _per_decision(records, *keys) -> float:
    decisions = sum(r["decision_points"] for r in records)
    return sum(r[k] for r in records for k in keys) / decisions if decisions else 0.0


def _cost(record, prices=None) -> float | None:
    """USD for one game: at the given prices, else at the model's list price. None when that isn't known."""
    prices = prices or price(record.get("model") or "", record.get("provider"))
    if prices is None:
        return None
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
    arms: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        arms[arm(r)].append(r)
    names = sorted(arms, key=lambda n: effort_rank(n[3]))  # the same player from the least effort to the most
    # Each player's label marks the settings that differ between the players compared, and the model and effort
    # when those differ.
    varies = [i for i, name in enumerate(SETTINGS) if len({n[1][i] for n in names if n[1][i] is not None}) > 1]
    models = len({(n[2], n[3]) for n in names}) > 1
    label = {}
    for name in names:
        marks = [mark for i, (setting_name, (default, mark, _)) in enumerate(SETTINGS.items())
                 if i in varies and name[1][i] is not None and name[1][i] != default]
        if models:
            marks.append(f"{name[2]} {name[3] or 'default'} effort")
        label[name] = arms[name][0]["player"] + "".join(f", {m}" for m in marks)
    header = {name: text.split(", ", 1) for name, text in label.items()}  # "Agent (tools)" / "no trades"
    width = max(24, *(len(part) + 2 for parts in header.values() for part in parts))
    team = all("teammate" in r for r in records)
    lines = []

    settings = {name: sorted({f"{r['model']} (effort {r['effort'] or 'default'})" for r in rs})
                for name, rs in arms.items()}
    if len({tuple(s) for s in settings.values()}) > 1:
        lines.append("Warning: the players used different models or effort, so differences mix "
                     "player design with model: " + "; ".join(f"{label[n]}: {', '.join(s)}" for n, s in settings.items()))

    def row(title, fn):
        return f"{title:<27}" + "".join(f"{fn(arms[n]):>{width}}" for n in names)

    lines.append(f"{'':<27}" + "".join(f"{header[n][0]:>{width}}" for n in names))
    if any(len(parts) > 1 for parts in header.values()):
        lines.append(f"{'':<27}" + "".join(f"{(header[n] + [''])[1]:>{width}}" for n in names))
    lines += [
        row("Games", lambda rs: str(len(rs))),
        row("Win rate", lambda rs: f"{100 * _mean(r['won'] for r in rs):.0f}% ({sum(r['won'] for r in rs)}/{len(rs)})"),
        row("Final VP (mean)", lambda rs: f"{_mean(r['victory_points'] for r in rs):.1f}"),
    ]
    if team:
        lines += [
            row("Team VP, leading partner", lambda rs: f"{_mean(team_vp(r) for r in rs):.1f}"),
            row("Trades per game", lambda rs: f"{_mean(r.get('trades', 0) for r in rs):.1f}"),
            row("Plan changes per game", lambda rs: f"{_mean(r.get('plan_changes', 0) for r in rs):.1f}"),
        ]
    lines += [
        row("Turns (mean); capped", lambda rs: f"{_mean(r['turns'] for r in rs):.0f}; {sum(r['capped'] for r in rs)}"),
        row("Decisions per game", lambda rs: f"{_mean(r['decision_points'] for r in rs):.1f}"),
        row("Model calls per decision", lambda rs: f"{_per_decision(rs, 'model_calls'):.2f}"),
        row("Analyses per decision", lambda rs: f"{_per_decision(rs, 'analysis_calls'):.2f}"),
        row("Input tokens per decision", lambda rs: f"{_per_decision(rs, 'input_tokens'):,.0f}"),
        row("  of which cached", lambda rs: f"{_per_decision(rs, 'cached_input_tokens'):,.0f}"),
        row("Output tokens per decision", lambda rs: f"{_per_decision(rs, 'output_tokens'):,.0f}"),
        row("  of which reasoning", lambda rs: f"{_per_decision(rs, 'reasoning_tokens'):,.0f}"),
    ]
    costed = all(_cost(r, prices) is not None for r in records)  # every game has a price: costs can be compared
    if any(_cost(r, prices) is not None for r in records):
        lines.append(row("Cost per game (USD)" if prices else "Cost per game, list (USD)", lambda rs: (
            f"{_mean(_cost(r, prices) for r in rs):.3f}" if all(_cost(r, prices) is not None for r in rs) else "n/a")))
    lines += [
        row("Decision time mean / p95", lambda rs: f"{_mean(r['decision_seconds_mean'] for r in rs):.1f}s / "
                                                    f"{_mean(r['decision_seconds_p95'] for r in rs):.1f}s"),
        row("Fallbacks per game", lambda rs: f"{_mean(r['fallbacks'] for r in rs):.1f}"),
        row("Rejected lists per game", lambda rs: f"{_mean(r['rejected_submissions'] for r in rs):.1f}"),
    ]

    differences = [
        ("Win rate (points)", lambda rs: 100 * _mean(r["won"] for r in rs), "{:+.0f}"),
        ("Final VP", lambda rs: _mean(r["victory_points"] for r in rs), "{:+.2f}"),
        *([("Team VP, leading partner", lambda rs: _mean(team_vp(r) for r in rs), "{:+.2f}")] if team else []),
        ("Tokens per decision", lambda rs: _per_decision(rs, "input_tokens", "output_tokens"), "{:+,.0f}"),
        ("Model calls per decision", lambda rs: _per_decision(rs, "model_calls"), "{:+.2f}"),
        ("Decision time (s)", lambda rs: _mean(r["decision_seconds_mean"] for r in rs), "{:+.1f}"),
    ]
    if costed:
        differences.append(("Cost per game (USD)", lambda rs: _mean(_cost(r, prices) for r in rs), "{:+.3f}"))
    reference = min(names, key=lambda n: (features_on(arms[n][0]), n[0] != REFERENCE, names.index(n)))

    def versus(first, second):
        by_task = {task(r): r for r in arms[first]}
        pairs = [(by_task[task(r)], r) for r in arms[second] if task(r) in by_task]
        lines.extend(["", f"{label[second]} minus {label[first]}, over {len(pairs)} paired games (95% intervals):"])
        if len(pairs) < 2:
            lines.append("  Not enough paired games: run both players on the same seeds.")
            return
        for title, stat, fmt in differences:
            estimate, low, high = bootstrap_difference(pairs, stat)
            lines.append(f"  {title:<26}{fmt.format(estimate):>9}   [{fmt.format(low)}, {fmt.format(high)}]")
        lines.append("  An interval that contains 0 means these games can't tell the players apart on that measure.")

    for name in names:
        if name != reference:
            versus(reference, name)
    for ladder in LADDERS:  # each player against the one before it, beyond the reference
        for lower, upper in zip(ladder[1:], ladder[2:]):
            for name in (n for n in names if n[0] == upper):
                below = next((n for n in names if n[0] == lower and n[2:] == name[2:]), None)
                if below is not None and below != reference:
                    versus(below, name)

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
    served = {name: sorted({m for r in rs for m in r.get("served_models") or []}) for name, rs in arms.items()}
    if any(served.values()):
        lines += ["", "Models that answered (as the providers named them):"]
        lines += [f"  {label[name]}: {', '.join(names) or 'not recorded'}" for name, names in served.items()]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Compare players that played the same games.")
    parser.add_argument("results", nargs="+", help="results .jsonl files written by eval.run")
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
