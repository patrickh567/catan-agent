"""Watch games live in the browser: python -m catan_agent.viewer, then open http://127.0.0.1:8502

There is one shared table: every open tab shows and controls the same game. Under Setup, each of the
four seats can be an LLM player or one of Catanatron's bots. LLM seats call the OpenAI API and cost
money; the offline stand-ins and the bots are free.
"""

from __future__ import annotations

import argparse
import time

from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES, ActionType
from catanatron.state_functions import (
    get_actual_victory_points,
    get_largest_army,
    get_longest_road_color,
    get_visible_victory_points,
    player_key,
    player_num_dev_cards,
    player_num_resource_cards,
)
from nicegui import ui

from .boardsvg import PLAYER_FILL, RESOURCE_FILL, render_board
from .llm import MODELS
from .table import SEAT_TYPES, Table
from .view import event_text

EFFORTS = ["low", "medium", "high", "none"]
DICE = "⚀⚁⚂⚃⚄⚅"

table = Table()
table.new_game()

CSS = """
body.body--dark { background: radial-gradient(1200px 700px at 50% -10%, #1f3150 0%, #0f172a 55%, #0a0f1b 100%) fixed; }
.nicegui-content { padding: 12px 18px; gap: 10px; }
.cv-title { font-weight: 800; letter-spacing: .18em; font-size: 20px; color: #fcd34d; }
.cv-status { color: #e2e8f0; font-size: 15px; }
.cv-error { color: #fca5a5; font-size: 15px; }
.cv-layout { display: grid; grid-template-columns: minmax(0, 1fr) 420px; gap: 16px; width: 100%; align-items: start; }
@media (max-width: 1150px) { .cv-layout { grid-template-columns: 1fr; } }
.cv-board svg { width: 100%; height: auto; max-height: calc(100vh - 130px); display: block; margin: 0 auto; }
.cv-card { width: 100%; background: rgba(15, 23, 42, .78); border: 1px solid rgba(148, 163, 184, .18);
           border-radius: 12px; padding: 10px 12px; }
.cv-section { font-size: 11px; letter-spacing: .14em; color: #94a3b8; font-weight: 700; margin-bottom: 4px; }
.cv-muted { color: #94a3b8; font-size: 12px; }
.cv-small { font-size: 12.5px; color: #cbd5e1; }
.cv-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; border: 1px solid #000a; flex: none; }
.cv-player { padding: 6px 8px; border-radius: 8px; border-left: 3px solid transparent; }
.cv-current { background: rgba(252, 211, 77, .08); border-left-color: #fcd34d; }
.cv-vp { font-weight: 800; font-size: 16px; color: #fde68a; }
.cv-res { min-width: 22px; text-align: center; border-radius: 5px; color: #111; font-weight: 700; font-size: 12px; padding: 0 4px; }
.cv-badge { background: #334155; color: #fde68a; border-radius: 6px; padding: 0 6px; font-size: 11px; }
.cv-step { background: #1e293b; border: 1px solid #334155; border-radius: 6px; padding: 1px 6px;
           font-family: ui-monospace, monospace; font-size: 12px; }
.cv-step-done { opacity: .45; text-decoration: line-through; }
.cv-expl { font-size: 13px; color: #e2e8f0; font-style: italic; }
.cv-memory { padding: 6px 8px; border-radius: 8px; background: rgba(30, 41, 59, .7); font-size: 12px; color: #cbd5e1; }
.cv-warn { color: #fca5a5; font-size: 12.5px; }
.cv-log { font-size: 12.5px; line-height: 1.5; max-height: 300px; overflow-y: auto; color: #cbd5e1; width: 100%; }
.cv-dialog { min-width: 540px; max-width: 100%; }
"""


def dot(color) -> None:
    ui.element("span").classes("cv-dot").style(f"background:{PLAYER_FILL[color.value]}")


def last_roll(state):
    return next((r.result for r in reversed(state.action_records) if r.action.action_type == ActionType.ROLL), None)


def status_text() -> str:
    game = table.view
    state = game.state
    winner = game.winning_color()
    if winner and table.teams:
        team = " + ".join(c.value.title() for c in table.team(winner))
        return f"Team {team} wins after {state.num_turns} turns: {winner.value.title()} reached {game.vps_to_win} VP"
    if winner:
        return f"{winner.value.title()} wins after {state.num_turns} turns · {table.labels[winner]}"
    if state.num_turns >= table.max_turns:
        return f"Stopped at the {table.max_turns}-turn limit"
    roll = last_roll(state)
    dice = f" · last roll {DICE[roll[0] - 1]}{DICE[roll[1] - 1]} {sum(roll)}" if roll else ""
    who = state.current_color()
    return (f"Turn {state.num_turns + 1} · first to {game.vps_to_win} VP · {who.value.title()} to move: "
            f"{table.labels[who]}{dice}")


def step_text(step: dict) -> str:
    if step["type"] == "model_call":
        return f"model call: {step['input_tokens']:,} tokens in, {step['output_tokens']:,} out"
    if step["type"] == "tool":
        actions = step["args"].get("actions")
        return step["name"] + (f" {actions}" if actions else "")
    if step["type"] == "submit":
        return f"submitted {step['actions']}" + (f": {step['error']}" if step.get("error") else "")
    if step["type"] == "api_error":
        return f"API error: {step['error']}"
    return step.get("text", step["type"])


def main() -> None:
    ui.add_css(CSS)
    ui.page_title("Catan viewer")
    local = {"version": None, "reveal": True, "ids": True, "thinking_drawn": 0.0}

    # ---- setup dialog ----
    with ui.dialog() as setup, ui.card().classes("cv-dialog"):
        ui.label("Table setup").classes("text-lg font-bold")
        ui.label("Seat 1 plays first. LLM seats call the OpenAI API; the offline stand-ins and the bots are free.") \
            .classes("cv-muted")
        kinds = []
        for i, seat in enumerate(table.seats):
            with ui.row().classes("items-center no-wrap gap-3 w-full"):
                dot(seat.color)
                ui.label(f"Seat {i + 1} · {seat.color.value.title()}").classes("w-32")
                kinds.append(ui.select(list(SEAT_TYPES), value=seat.kind).props("outlined dense").classes("grow"))
        with ui.row().classes("w-full gap-3 no-wrap"):
            seed = ui.number("Seed", value=table.seed, precision=0, min=0).props("outlined dense").classes("w-32")
            vps = ui.number("Points to win", value=table.vps_to_win, precision=0, min=3, max=20) \
                .props("outlined dense").classes("w-32").tooltip("6 makes games about 40% shorter")
            turns = ui.number("Turn limit", value=table.max_turns, precision=0, min=10).props("outlined dense") \
                .classes("w-32")
        with ui.row().classes("w-full gap-3 no-wrap"):
            model = ui.select(MODELS, value=table.model, label="Model").props("outlined dense").classes("grow")
            effort = ui.select(EFFORTS, value=table.effort, label="Reasoning effort").props("outlined dense") \
                .classes("w-40")
        teams = ui.switch("2 vs 2: seats 1 + 3 against seats 2 + 4", value=table.teams) \
            .tooltip("A team wins when either partner reaches the points to win. LLM partners can trade with each "
                     "other; the bots never offer trades, and the ValueFunction bot never accepts them.")

        def open_setup():
            for select, seat in zip(kinds, table.seats):
                select.value = seat.kind
            seed.value, turns.value, model.value, effort.value = table.seed, table.max_turns, table.model, table.effort
            vps.value, teams.value = table.vps_to_win, table.teams
            setup.open()

        def apply_setup():
            for seat, select in zip(table.seats, kinds):
                seat.kind = select.value
            table.seed, table.max_turns = int(seed.value or 0), int(turns.value or 250)
            table.vps_to_win, table.teams = int(vps.value or 10), bool(teams.value)
            table.model, table.effort = model.value, effort.value
            table.new_game()
            setup.close()

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Cancel", on_click=setup.close).props("flat color=grey")
            ui.button("New game", on_click=apply_setup).props("unelevated color=amber-8")

    # ---- controls ----
    def toggle():
        table.pause() if table.running else table.start()

    async def step():
        await table.tick()

    def next_game():
        table.seed += 1
        table.new_game()

    def set_flag(name, value):
        local[name] = value
        local["version"] = None  # redraw

    with ui.row().classes("w-full items-center justify-between gap-3"):
        with ui.row().classes("items-center gap-3"):
            ui.label("CATAN").classes("cv-title")
            status = ui.label().classes("cv-status")
        with ui.row().classes("items-center gap-2"):
            play_button = ui.button("Play", icon="play_arrow", on_click=toggle).props("unelevated color=amber-8")
            step_button = ui.button("Step", icon="skip_next", on_click=step).props("outline color=grey-4")
            ui.button("New game", icon="refresh", on_click=next_game).props("outline color=grey-4") \
                .tooltip("Same seats, next seed")
            ui.button("Setup", icon="tune", on_click=open_setup).props("outline color=grey-4")
    with ui.row().classes("items-center gap-5"):
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.label("Delay per move").classes("cv-muted")
            ui.slider(min=0, max=2, step=0.1, value=table.delay,
                      on_change=lambda e: setattr(table, "delay", e.value)).props("label").classes("w-40")
        ui.switch("Show hidden cards", value=True, on_change=lambda e: set_flag("reveal", e.value))
        ui.switch("Show ids", value=True, on_change=lambda e: set_flag("ids", e.value))
        api_note = ui.label("LLM seats call the OpenAI API").classes("cv-muted")

    # ---- panels ----
    @ui.refreshable
    def players_panel():
        state = table.view.state
        road_holder = get_longest_road_color(state)
        army_holder, _ = get_largest_army(state)
        to_move = None if table.finished else state.current_color()
        with ui.element("div").classes("cv-card"):
            ui.label("PLAYERS").classes("cv-section")
            for color in state.colors:
                key, ps = player_key(state, color), state.player_state
                vp = get_actual_victory_points(state, color) if local["reveal"] else get_visible_victory_points(state, color)
                with ui.element("div").classes("cv-player w-full" + (" cv-current" if color == to_move else "")):
                    with ui.row().classes("w-full items-center justify-between no-wrap"):
                        with ui.row().classes("items-center gap-2 no-wrap"):
                            dot(color)
                            ui.label(color.value.title()).classes("font-bold")
                            ui.label(table.labels[color]).classes("cv-muted")
                            if table.teams:
                                partner = next(c for c in table.team(color) if c != color)
                                ui.label(f"with {partner.value.title()}").classes("cv-badge")
                        ui.label(f"{vp} VP").classes("cv-vp")
                    with ui.row().classes("items-center gap-1 cv-small"):
                        if local["reveal"]:
                            for r in RESOURCES:
                                n = ps[f"{key}_{r}_IN_HAND"]
                                ink = "#fff" if r in ("WOOD", "BRICK", "ORE") else "#111"
                                ui.label(str(n)).classes("cv-res").tooltip(r.lower()) \
                                    .style(f"background:{RESOURCE_FILL[r]};color:{ink}" + ("" if n else ";opacity:.35"))
                        else:
                            ui.label(f"{player_num_resource_cards(state, color)} cards")
                        ui.label(f"· {player_num_dev_cards(state, color)} dev · {ps[f'{key}_PLAYED_KNIGHT']} knights "
                                 f"· road {ps[f'{key}_LONGEST_ROAD_LENGTH']}")
                        if road_holder == color:
                            ui.label("longest road").classes("cv-badge")
                        if army_holder == color:
                            ui.label("largest army").classes("cv-badge")
                    devs = [f"{d.lower().replace('_', ' ')} ×{ps[f'{key}_{d}_IN_HAND']}"
                            for d in DEVELOPMENT_CARDS if ps[f"{key}_{d}_IN_HAND"]]
                    if local["reveal"] and devs:
                        ui.label("Development cards: " + ", ".join(devs)).classes("cv-muted")

    @ui.refreshable
    def agents_panel():
        for color, player in table.llm.items():
            usage = player.meter.snapshot()
            with ui.element("div").classes("cv-card"):
                with ui.row().classes("w-full items-center justify-between no-wrap"):
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        dot(color)
                        ui.label(f"{color.value.title()} · {table.labels[color]}").classes("font-bold")
                    ui.label(player.model).classes("cv-muted")
                ui.label(f"{usage['calls']} model calls · {usage['input_tokens']:,} tokens in, "
                         f"{usage['output_tokens']:,} out · {player.stats['fallbacks']} fallbacks").classes("cv-muted")
                current = player.current
                if current is not None:
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.spinner("dots", size="1.4rem", color="amber")
                        ui.label(f"Thinking about the {current['point'][0].replace('_', ' ')} decision, "
                                 f"{time.time() - current['started']:.0f}s").classes("cv-small")
                    for step in list(current["steps"]):
                        ui.label("· " + step_text(step)).classes("cv-muted")
                elif player.trace:
                    last = player.trace[-1]
                    plan = last.get("plan") or []
                    remaining = len(player.queue) if player.point == tuple(last["point"]) else 0
                    ui.label(f"Last decision: {last['point'][0].replace('_', ' ')}, {last['seconds']}s") \
                        .classes("cv-small")
                    if plan:
                        with ui.row().classes("gap-1"):
                            for i, aid in enumerate(plan):
                                ui.label(aid).classes("cv-step" + (" cv-step-done" if i < len(plan) - remaining else ""))
                    else:
                        ui.label(f"No usable plan; fell back to {last.get('fallback')}").classes("cv-warn")
                    analyses = [s["name"].removeprefix("analyze_") for s in last["steps"]
                                if s["type"] == "tool" and s["name"] != "submit_actions"]
                    if analyses:
                        ui.label("Analyses: " + ", ".join(analyses)).classes("cv-muted")
                    if last.get("explanation"):
                        ui.label(last["explanation"]).classes("cv-expl")
                memory = {k: v for k, v in player.memory.items() if v}
                if memory:
                    with ui.element("div").classes("cv-memory w-full"):
                        if player.shares_plan:
                            ui.label(f"Team plan, shared with {player.partner.value.title()} · last changed by "
                                     f"{player.saved.by.value.title()} on turn {player.saved.turn}").classes("font-bold")
                        for k, v in memory.items():
                            ui.label(f"{k.replace('_', ' ').capitalize()}: {v}")

    @ui.refreshable
    def log_panel():
        state = table.view.state
        land_tiles = state.board.map.land_tiles
        lines = []
        for record in reversed(state.action_records):
            text = event_text(record, land_tiles, reveal=local["reveal"], colors=state.colors)
            if text:
                lines.append((record.action.color, text))
            if len(lines) == 40:
                break
        with ui.element("div").classes("cv-card"):
            ui.label("EVENTS (newest first)").classes("cv-section")
            with ui.element("div").classes("cv-log"):
                for color, text in lines:
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        dot(color)
                        ui.label(text)

    with ui.element("div").classes("cv-layout"):
        board = ui.html("", sanitize=False).classes("cv-board")  # our own SVG of game data; no model text
        with ui.column().classes("w-full gap-3"):
            players_panel()
            agents_panel()
            log_panel()

    def update():
        thinking = any(p.current is not None for p in table.llm.values())
        if table.version != local["version"]:
            local["version"] = table.version
            board.content = render_board(table.view, highlight=table.last_action, show_ids=local["ids"])
            players_panel.refresh()
            log_panel.refresh()
            agents_panel.refresh()
            local["thinking_drawn"] = time.time()
        elif thinking and time.time() - local["thinking_drawn"] > 1:
            agents_panel.refresh()  # the elapsed time and the analyses as they happen
            local["thinking_drawn"] = time.time()
        if table.error:
            status.set_text(f"Stopped: {table.error}")
            status.classes(replace="cv-error")
        else:
            status.set_text(status_text())
            status.classes(replace="cv-status")
        play_button.set_text("Pause" if table.running else "Play")
        play_button.set_icon("pause" if table.running else "play_arrow")
        play_button.set_enabled(not table.finished and not table.error)
        step_button.set_enabled(not table.running and not table.busy and not table.finished and not table.error)
        api_note.set_visibility(table.uses_api())

    update()
    ui.timer(0.3, update)


def run(host: str = "127.0.0.1", port: int = 8502, show: bool = False) -> None:
    ui.run(main, title="Catan viewer", dark=True, favicon="🎲", host=host, port=port, reload=False, show=show)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch Catan games live in the browser.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8502)
    parser.add_argument("--open", action="store_true", help="open a browser tab")
    args = parser.parse_args()
    run(args.host, args.port, args.open)
