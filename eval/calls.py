"""Read the LLM players' tool calls turn by turn: python -m eval.calls [RUN]

Writes one HTML page for a run and opens it in the browser. RUN is a tool-call file
(results/tool_calls/<time>_<player>.jsonl), a results file, or a run's time stamp (20261116-192900);
by default, the newest run. Runs from before tool-call files existed are read from their traces.

On the page, each game lists its turns. A turn shows each decision of each LLM player (both partners
in 2 vs 2), its model calls in order, and every tool call with a one-line summary; a tool call opens to
its full arguments and result. Submissions show the explanation and any change to the plan.
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from catan_agent.boardsvg import PLAYER_FILL

from .run import tool_calls

TOOLS = ["analyze_resources", "analyze_expansion", "analyze_threats", "analyze_hands", "analyze_turns_to_win",
         "analyze_partner_offers", "analyze_discards", "analyze_actions", "compare_lists", "submit_actions"]
PLAN_ARGS = ["strategy", "threats", "my_next", "my_needs", "my_spares", "partner_next", "partner_needs",
             "partner_spares", "objective", "observations", "reconsider_if"]
DECISIONS = {"setup": "setup", "pre_roll": "before rolling", "turn": "main turn", "discard": "discard",
             "off_turn": "answering an offer"}


# ---- finding and reading a run ----

def _stamp(path: Path) -> str:
    return path.name.split("_", 1)[0]


def resolve(run: str | None, results: Path) -> tuple[str, list[dict], Path]:
    """The run to show: (a description, its tool calls in order, where to write the page)."""
    calls_dir, traces_dir = results / "tool_calls", results / "traces"
    if run and Path(run).suffix == ".jsonl" and Path(run).parent.name == "tool_calls":
        path = Path(run)
        return path.name, read_calls(path), path.with_suffix(".html")
    if run is None:
        found = list(calls_dir.glob("*.jsonl")) + list(traces_dir.glob("*.json"))
        if not found:
            sys.exit(f"No runs in {results}: run python -m eval.run first.")
        stamp = max(_stamp(p) for p in found)
    else:
        stamp = _stamp(Path(run))  # a results file, or the stamp itself
    files = sorted(calls_dir.glob(f"{stamp}_*.jsonl"))
    if files:
        return files[0].name, read_calls(files[0]), files[0].with_suffix(".html")
    traces = sorted(traces_dir.glob(f"{stamp}_*.json"))
    if not traces:
        sys.exit(f"No tool calls or traces for run {stamp} in {results}.")
    return f"{stamp} (from {len(traces)} traces)", read_traces(traces), calls_dir / f"{stamp}_from-traces.html"


def read_calls(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_traces(paths) -> list[dict]:
    """Tool calls from trace files, for runs from before tool-call files existed. Their decisions have
    no turn number; it is taken from the decision point where it has one (not during setup)."""
    rows = []
    for path in paths:
        trace = json.loads(path.read_text())
        record = trace["result"]
        players = [("RED", trace["decisions"])]
        if "partner" in trace:
            players.append((trace["partner"]["color"], trace["partner"]["decisions"]))
        game = []
        for color, decisions in players:
            for entry in decisions:
                if "turn" not in entry and entry["point"][0] != "setup":
                    entry["turn"] = entry["point"][1] + 1
            game += tool_calls(decisions, color)
        game.sort(key=lambda row: row["started"])  # both partners, in the order they decided
        for row in game:
            del row["started"]
        arm = record.get("arm") or record["player"]
        rows += [{"seed": record["seed"], "seat": record["seat"], "arm": arm} | row for row in game]
    return rows


# ---- one-line summaries ----

def _cards(counts: dict) -> str:
    return ", ".join(f"{r} {n}" for r, n in counts.items())


def summarize(tool: str, result) -> tuple[str, str]:
    """A tool call's result in one line, and its tone: "good", "bad" or ""."""
    if not isinstance(result, dict):
        return str(result)[:160], ""
    if tool == "submit_actions":
        return ("accepted", "good") if result.get("accepted") else (f"rejected: {result.get('error', '')}", "bad")
    if "error" in result:
        return f"error: {result['error']}", "bad"
    if tool == "analyze_resources":
        ready = [name.replace("_", " ") for name, text in result.get("builds", {}).items() if text == "affordable now"]
        return f"hand: {_cards(result.get('hand', {}))} · can build: {', '.join(ready) or 'nothing'}", ""
    if tool == "analyze_expansion":
        if "note" in result:
            return result["note"], ""
        spots = result.get("best_open_spots", result.get("open_spots_within_3_roads", []))
        if isinstance(spots, str):
            return spots, ""
        parts = []
        for spot in spots[:3]:
            text = f"{spot['spot']} ({spot['pips']} pips"
            if "roads_needed" in spot:
                text += f", {spot['roads_needed']} road" + ("s" if spot["roads_needed"] != 1 else "")
            if spot.get("contested"):
                text += f"; {spot['contested']}"
            parts.append(text + ")")
        return ("best spots: " + "; ".join(parts)) if parts else "no open spots", ""
    if tool == "analyze_threats":
        targets = result.get("robber_targets")
        robber = f" · robber: {targets[0]['action']}" if isinstance(targets, list) and targets else ""
        return f"leader: {result.get('leading_opponent', '?')}{robber}", ""
    if tool == "compare_lists":
        if "lists" not in result:
            return result.get("note", ""), ""
        parts = [f"{e['list']}: {e['victory_points']}, {e['your_rounds_to_win_after']} rounds"
                 + ("" if e["plays_as_written"] else " (problems)") for e in result["lists"]]
        return f"best {result['best_list']} · " + "; ".join(parts), ""
    if tool == "analyze_turns_to_win":
        if "players" not in result:
            return result.get("note", ""), ""
        return "; ".join(f"{p['player']} {p['rounds_to_win']} rounds" for p in result["players"]), ""
    if tool == "analyze_hands":
        parts = [f"{p['player']} {p['cards']} cards" + (" (known)" if "hand" in p else "")
                 for p in result.get("players", [])]
        return "; ".join(parts), ""
    if tool == "analyze_partner_offers":
        offers = result.get("offers")
        if not isinstance(offers, list):
            return str(offers or result.get("note", "")), ""
        return " | ".join(f"{o['action']}: {o['why']}" for o in offers[:2]), ""
    if tool == "analyze_discards":
        if not result.get("best"):
            return result.get("note", "no discard now"), ""
        return f"keep: {_cards(result['best'][0]['hand_after'])} · {result['best'][0]['builds_after']}", ""
    if tool == "analyze_actions":
        if result.get("all_steps_ok"):
            return f"all steps ok · VP {result.get('victory_points', '?')}", "good"
        problems = [f"{step['action']}: {'; '.join(step['issues'])}" for step in result.get("steps", [])
                    if step.get("issues")]
        more = f" (+{len(problems) - 2} more)" if len(problems) > 2 else ""
        return "problems: " + " | ".join(problems[:2]) + more, "bad"
    return json.dumps(result)[:160], ""


# ---- the page ----

CSS = """
:root { --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #64748b; --line: #e2e8f0; --code: #f1f5f9;
        --good: #15803d; --bad: #b91c1c; --accent: #b45309; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #0b1120; --card: #111827; --text: #e2e8f0; --muted: #94a3b8; --line: #1f2937; --code: #1e293b;
          --good: #4ade80; --bad: #f87171; --accent: #fbbf24; } }
body { background: var(--bg); color: var(--text); font: 14px/1.45 Inter, "Segoe UI", system-ui, sans-serif;
       margin: 0 auto; padding: 16px; max-width: 1150px; }
h1 { font-size: 20px; margin: 0 0 4px; }
.muted { color: var(--muted); font-size: 12.5px; }
.bar { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; margin: 10px 0; }
button { background: var(--card); color: var(--text); border: 1px solid var(--line); border-radius: 6px;
         padding: 3px 10px; cursor: pointer; }
label { white-space: nowrap; }
table { border-collapse: collapse; width: 100%; background: var(--card); margin: 8px 0 16px; }
th, td { border-bottom: 1px solid var(--line); padding: 4px 8px; text-align: left; font-size: 13px; }
th { color: var(--muted); font-weight: 600; }
a { color: var(--accent); }
details.game { background: var(--card); border: 1px solid var(--line); border-radius: 10px; margin: 10px 0;
               padding: 6px 12px; }
details.game > summary { font-weight: 700; cursor: pointer; padding: 4px 0; }
.turn { border-top: 1px solid var(--line); padding: 6px 0; display: grid; grid-template-columns: 76px 1fr; gap: 8px; }
.turn-no { font-weight: 700; color: var(--muted); }
.decision { margin-bottom: 6px; }
.who { font-weight: 600; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; border: 1px solid #0006;
       margin-right: 4px; vertical-align: -1px; }
.mc { color: var(--muted); font-size: 11.5px; margin: 2px 0 0 14px; }
.call { margin-left: 14px; }
details.call > summary { cursor: pointer; list-style-position: outside; }
.tool { font-family: ui-monospace, monospace; font-weight: 600; }
code { background: var(--code); border-radius: 4px; padding: 0 4px; font-size: 12.5px; }
.good { color: var(--good); }
.bad { color: var(--bad); }
.expl { margin: 2px 0 4px 30px; font-style: italic; }
.plan { margin: 0 0 4px 30px; color: var(--muted); font-size: 12.5px; }
pre { background: var(--code); border-radius: 6px; padding: 6px 8px; margin: 4px 0 6px 14px; overflow-x: auto;
      font-size: 12px; white-space: pre-wrap; }
.hidden { display: none; }
"""

SCRIPT = """
function setAll(open) { document.querySelectorAll('details').forEach(d => d.open = open); }
document.querySelectorAll('input[data-tool]').forEach(box => box.addEventListener('change', () => {
  document.querySelectorAll('.entry[data-tool="' + box.dataset.tool + '"]')
    .forEach(e => e.classList.toggle('hidden', !box.checked));
}));
function openGame() { const g = location.hash && document.querySelector(location.hash); if (g) g.open = true; }
window.addEventListener('hashchange', openGame); openGame();
"""


def _dot(color: str) -> str:
    return f'<span class="dot" style="background:{PLAYER_FILL.get(color, "#888")}"></span>'


def _call(row: dict) -> str:
    tool, args, result = row["tool"], row.get("args") or {}, row.get("result")
    text, tone = summarize(tool, result)
    actions = args.get("actions") if isinstance(args, dict) else None
    listed = f' <code>{escape(", ".join(map(str, actions)))}</code>' if actions else ""
    head = (f'<summary><span class="tool">{escape(tool)}</span>{listed} '
            f'<span class="{tone}">{escape(text)}</span></summary>')
    full = (f"<pre>arguments: {escape(json.dumps(args, indent=1))}</pre>"
            f"<pre>result: {escape(json.dumps(result, indent=1))}</pre>")
    out = f'<div class="entry" data-tool="{escape(tool)}"><details class="call">{head}{full}</details>'
    if tool == "submit_actions" and isinstance(args, dict):
        if args.get("explanation"):
            out += f'<div class="expl">{escape(str(args["explanation"]))}</div>'
        plan = [f"{key.replace('_', ' ')}: {args[key]}" for key in PLAN_ARGS if args.get(key)]
        if plan:
            out += f'<div class="plan">plan: {escape("; ".join(plan))}</div>'
        if args.get("suggestion_decision"):
            answer = f'{args["suggestion_decision"]}: {args.get("suggestion_reply", "")}'
            out += f'<div class="plan">answer to the partner\'s suggestion: {escape(answer)}</div>'
    return out + "</div>"


def _game(key: str, rows: list[dict]) -> str:
    first = rows[0]
    analyses = sum(r["tool"] != "submit_actions" for r in rows)
    rejected = sum(r["tool"] == "submit_actions" and not (r.get("result") or {}).get("accepted") for r in rows)
    colors = list(dict.fromkeys(r["color"] for r in rows))
    title = (f'{escape(str(first["arm"]))} · seed {first["seed"]} · seat {first["seat"]} · '
             f'{"".join(_dot(c) for c in colors)}{escape(" + ".join(colors))} · {len(rows)} tool calls '
             f'({analyses} analyses{f", {rejected} rejected list" + "s" * (rejected != 1) if rejected else ""})')
    parts = [f'<details class="game" id="{key}"><summary>{title}</summary>']
    turns: dict = {}
    for row in rows:  # rows are in the order of the game
        turns.setdefault(row.get("turn"), []).append(row)
    for turn, turn_rows in turns.items():
        parts.append(f'<div class="turn"><div class="turn-no">{"Turn " + str(turn) if turn else "Setup"}</div><div>')
        decisions: dict = {}
        for row in turn_rows:
            decisions.setdefault((row["color"], row["decision_number"]), []).append(row)
        for (color, _), decision_rows in decisions.items():
            kind = DECISIONS.get(decision_rows[0]["decision"], decision_rows[0]["decision"])
            parts.append(f'<div class="decision"><div class="who">{_dot(color)}{escape(color)} · {escape(kind)}</div>')
            calls = sorted({r["model_call"] for r in decision_rows})
            for call in calls:
                if len(calls) > 1 or call > 1:
                    parts.append(f'<div class="mc">model call {call}</div>')
                parts += [_call(r) for r in decision_rows if r["model_call"] == call]
            parts.append("</div>")
        parts.append("</div></div>")
    parts.append("</details>")
    return "\n".join(parts)


def render(title: str, rows: list[dict]) -> str:
    games = defaultdict(list)
    for row in rows:
        games[(str(row["arm"]), row["seed"])].append(row)
    keys = {game: f"g{i}" for i, game in enumerate(sorted(games))}
    counts = Counter(r["tool"] for r in rows)
    tools = [t for t in TOOLS if t in counts] + sorted(set(counts) - set(TOOLS))
    filters = "".join(f'<label><input type="checkbox" data-tool="{escape(t)}" checked> {escape(t)} ({counts[t]})'
                      f"</label>" for t in tools)
    index = ["<table><tr><th>Arm</th><th>Seed</th><th>Seat</th><th>Players</th><th>Turns with calls</th><th>Tool calls</th>"
             "<th>Analyses</th><th>Rejected lists</th></tr>"]
    for game in sorted(games):
        rs = games[game]
        colors = list(dict.fromkeys(r["color"] for r in rs))
        index.append(
            f'<tr><td><a href="#{keys[game]}">{escape(game[0])}</a></td><td>{rs[0]["seed"]}</td><td>{rs[0]["seat"]}</td>'
            f'<td>{"".join(_dot(c) for c in colors)}{escape(" + ".join(colors))}</td>'
            f'<td>{len({r.get("turn") for r in rs})}</td><td>{len(rs)}</td>'
            f'<td>{sum(r["tool"] != "submit_actions" for r in rs)}</td>'
            f'<td>{sum(r["tool"] == "submit_actions" and not (r.get("result") or {}).get("accepted") for r in rs)}</td></tr>')
    index.append("</table>")
    body = "\n".join(_game(keys[game], games[game]) for game in sorted(games))
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>Tool calls · {escape(title)}</title>'
            f"<style>{CSS}</style></head><body>"
            f"<h1>Tool calls</h1><div class=\"muted\">{escape(title)} · {len(games)} games · {len(rows)} tool calls. "
            "Each game lists its turns; click a tool call for its full arguments and result.</div>"
            f'<div class="bar"><button onclick="setAll(true)">Expand all</button>'
            f'<button onclick="setAll(false)">Collapse all</button><span class="muted">Show:</span>{filters}</div>'
            + "".join(index) + body + f"<script>{SCRIPT}</script></body></html>")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Show the LLM players' tool calls, turn by turn, in the browser.")
    parser.add_argument("run", nargs="?", help="a tool-call file, a results file or a run's time stamp "
                                               "(default: the newest run)")
    parser.add_argument("--results", default="results", help="the runs' folder (the runner's --out)")
    parser.add_argument("--no-open", action="store_true", help="write the page without opening a browser")
    args = parser.parse_args(argv)
    title, rows, out = resolve(args.run, Path(args.results))
    if not rows:
        sys.exit(f"{title}: no tool calls.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(title, rows))
    print(f"{len(rows)} tool calls -> {out}")
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
