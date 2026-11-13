"""Play Catan with an AI partner: python -m catan_agent.play, then open http://127.0.0.1:8503

You hold one seat against Catanatron's bots. Click a highlighted spot, road or tile on the board (or
use the buttons) to move. The partner on the right chats about strategy, draws on the board, keeps a
shared plan, and proposes moves that are played only when you press Confirm. With "Check in on my
turns" on, it speaks up at each of your decisions. One shared table: every open tab shows the same game.
The LLM partner calls the OpenAI API (or the proxy in .env); the offline stand-in is free.
"""

from __future__ import annotations

import argparse

from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES, ActionPrompt, ActionType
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

from .actions import describe, parse_id
from .boardsvg import PICK_EVENT, PLAYER_FILL, RESOURCE_FILL, render_board
from .llm import MODELS, backend
from .partner_table import HUMAN, OPPONENTS, PARTNERS, PartnerTable
from .table import Seat
from .view import decision_point, event_text

EFFORTS = ["low", "medium", "high", "none"]
DICE = "⚀⚁⚂⚃⚄⚅"
SPATIAL = ("settlement", "city", "road", "robber")
QUICK = ["What should I do now?", "Where should I expand next?", "Who's the biggest threat?",
         "Set up my moves for this turn", "Why did the plan change?"]

table = PartnerTable()
table.new_game()
controls = {"paused": False}

CSS = """
body.body--dark { background: radial-gradient(1200px 700px at 50% -10%, #1f3150 0%, #0f172a 55%, #0a0f1b 100%) fixed; }
.nicegui-content { padding: 10px 16px; gap: 8px; }
.cp-title { font-weight: 800; letter-spacing: .18em; font-size: 20px; color: #fcd34d; }
.cp-status { color: #e2e8f0; font-size: 15px; }
.cp-yours { color: #fde68a; font-weight: 700; }
.cp-error { color: #fca5a5; font-size: 15px; }
.cp-layout { display: grid; grid-template-columns: minmax(0, 1fr) 470px; gap: 14px; width: 100%; align-items: start; }
.cp-board { width: 100%; align-self: stretch; }
.cp-board svg { width: 100%; height: auto; max-height: calc(100vh - 300px); min-height: 380px; display: block; margin: 0 auto; }
@media (max-width: 1150px) {
  .cp-layout { grid-template-columns: 1fr; }
  .cp-board svg { max-height: 78vh; }
  .cp-chat { height: 65vh; }
  .cp-mini svg { max-height: 420px; }
}
.cp-card { width: 100%; background: rgba(15, 23, 42, .8); border: 1px solid rgba(148, 163, 184, .18);
           border-radius: 12px; padding: 10px 12px; }
.cp-move { border-color: rgba(252, 211, 77, .55); }
.cp-section { font-size: 11px; letter-spacing: .14em; color: #94a3b8; font-weight: 700; }
.cp-muted { color: #94a3b8; font-size: 12px; }
.cp-small { font-size: 12.5px; color: #cbd5e1; }
.cp-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; border: 1px solid #000a; flex: none; }
.cp-res { min-width: 26px; text-align: center; border-radius: 5px; font-weight: 700; font-size: 13px; padding: 1px 5px; }
.cp-badge { background: #334155; color: #fde68a; border-radius: 6px; padding: 0 6px; font-size: 11px; }
.cp-vp { font-weight: 800; color: #fde68a; }
.cp-log { font-size: 12.5px; line-height: 1.5; max-height: 170px; overflow-y: auto; color: #cbd5e1; width: 100%; }
.cp-plan { background: rgba(34, 211, 238, .07); border: 1px solid rgba(34, 211, 238, .35); border-radius: 10px;
           padding: 6px 10px; font-size: 12.5px; color: #e2e8f0; width: 100%; }
.cp-chat { height: calc(100vh - 380px); min-height: 340px; width: 100%; }
.cp-you { align-self: flex-end; background: #1d4ed8; color: #fff; border-radius: 12px 12px 2px 12px;
          padding: 6px 10px; max-width: 85%; font-size: 13.5px; }
.cp-partner { background: rgba(30, 41, 59, .95); border: 1px solid #334155; border-radius: 12px 12px 12px 2px;
              padding: 8px 10px; width: 96%; font-size: 13.5px; color: #e2e8f0; }
.cp-partner .nicegui-markdown p { margin: 0 0 4px 0; }
.cp-partner .nicegui-markdown ul { margin: 2px 0 4px 18px; padding: 0; }
.cp-system { align-self: center; color: #94a3b8; font-size: 12px; text-align: center; }
.cp-mini svg { width: 100%; height: auto; border-radius: 8px; margin-top: 6px; display: block; }
.cp-proposal { border: 1px solid #fbbf24; background: rgba(251, 191, 36, .08); border-radius: 10px; padding: 8px 10px;
               width: 96%; }
.cp-step { font-size: 12.5px; color: #e2e8f0; }
.cp-step b { color: #fbbf24; font-family: ui-monospace, monospace; }
.cp-tag { background: #0e7490; color: #ecfeff; border-radius: 6px; padding: 0 6px; font-size: 10.5px; }
.cp-dialog { min-width: 560px; max-width: 100%; }
.pick { cursor: pointer; }
.pick:hover .pick-vis { fill-opacity: .7; stroke-width: 6; opacity: 1; }
"""


def dot(color) -> None:
    ui.element("span").classes("cp-dot").style(f"background:{PLAYER_FILL[color.value]}")


def last_roll(state):
    return next((r.result for r in reversed(state.action_records) if r.action.action_type == ActionType.ROLL), None)


def name(color) -> str:
    return "You" if color == table.human else color.value.title()


def task_text() -> str:
    """What the human is asked to do now, in plain words."""
    game, color = table.game, table.human
    state = game.state
    kind = decision_point(game, color)[0]
    if kind == "setup":
        if state.current_prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT:
            return "Setup: click a green spot to place a settlement."
        return "Setup: click a dashed road touching your new settlement."
    if kind == "discard":
        return f"A 7 was rolled: discard {state.discard_counts[state.color_to_index[color]]} cards."
    if kind == "pre_roll":
        return "Before rolling you may play a development card, or just roll."
    if state.current_prompt == ActionPrompt.MOVE_ROBBER:
        return "Move the robber: click a red tile, then choose whom to steal from."
    if state.is_road_building:
        return f"Road building: click where to put your free roads ({state.free_roads_available} left)."
    roll = last_roll(state)
    return f"Your turn{f' (you rolled {sum(roll)})' if roll else ''}: build, trade or buy, then End turn."


def status_text() -> tuple[str, str]:
    game = table.view
    state = game.state
    if table.error:
        return f"Stopped: {table.error}", "cp-error"
    winner = game.winning_color()
    if winner:
        return ("You win! 🎉" if winner == table.human else f"{winner.value.title()} wins") + \
            f" after {state.num_turns} turns", "cp-status"
    if state.num_turns >= table.max_turns:
        return f"Stopped at the {table.max_turns}-turn limit", "cp-status"
    roll = last_roll(state)
    dice = f" · last roll {DICE[roll[0] - 1]}{DICE[roll[1] - 1]} {sum(roll)}" if roll else ""
    if table.executing:
        return "Playing your partner's moves…" + dice, "cp-yours"
    if table.waiting_for_human():
        return "Your move: " + task_text(), "cp-yours"
    who = state.current_color()
    paused = " (paused)" if controls["paused"] else ""
    return f"Turn {state.num_turns + 1} · {who.value.title()} ({table.labels[who]}) is playing{paused}{dice}", "cp-status"


def label_for(aid: str) -> str:
    kind, arg = parse_id(aid)
    simple = {"roll": "🎲 Roll", "end_turn": "End turn", "dev_card": "Buy development card",
              "knight": "Play knight", "road_building": "Play road building"}
    if kind in simple:
        return simple[kind]
    if kind == "trade":
        return f"{arg[0]} {arg[1].lower()} → 1 {arg[2].lower()}"
    if kind == "monopoly":
        return f"Monopoly on {arg.lower()}"
    if kind == "year_of_plenty":
        return "Year of plenty: " + " + ".join(r.lower() for r in arg)
    if kind == "discard":
        return f"Discard {arg.lower()}"
    return aid


def main() -> None:
    ui.add_css(CSS)
    ui.page_title("Catan partner")
    local = {"selected": None, "board_key": None, "panel_key": None, "version": None, "gen": None,
             "rendered": set(), "cards": {}, "plan_n": -1, "thinking": None, "show_ids": True}

    # ---- setup dialog ----
    with ui.dialog() as setup, ui.card().classes("cp-dialog"):
        ui.label("New game").classes("text-lg font-bold")
        ui.label("Pick your seat (seat 1 plays first) and the bots you play against.").classes("cp-muted")
        kinds = []
        for i, seat in enumerate(table.seats):
            with ui.row().classes("items-center no-wrap gap-3 w-full"):
                dot(seat.color)
                ui.label(f"Seat {i + 1} · {seat.color.value.title()}").classes("w-32")
                kinds.append(ui.select([HUMAN] + OPPONENTS, value=seat.kind).props("outlined dense").classes("grow"))
        with ui.row().classes("w-full gap-3 no-wrap"):
            seed = ui.number("Seed", value=table.seed, precision=0, min=0).props("outlined dense").classes("w-28")
            vps = ui.number("Points to win", value=table.vps_to_win, precision=0, min=3, max=20) \
                .props("outlined dense").classes("w-32")
            delay = ui.number("Bot delay (s)", value=table.delay, min=0, max=3, step=0.1) \
                .props("outlined dense").classes("w-32")
        with ui.row().classes("w-full gap-3 no-wrap"):
            partner_kind = ui.select(list(PARTNERS), value=table.partner_kind, label="Partner") \
                .props("outlined dense").classes("w-56")
            model = ui.select(MODELS, value=table.model, label="Model").props("outlined dense").classes("grow")
            effort = ui.select(EFFORTS, value=table.effort, label="Effort").props("outlined dense").classes("w-28")
        ui.label(f"The LLM partner calls the model through the {backend()}.").classes("cp-muted")

        def open_setup():
            for select, seat in zip(kinds, table.seats):
                select.value = seat.kind
            seed.value, vps.value, delay.value = table.seed, table.vps_to_win, table.delay
            partner_kind.value, model.value, effort.value = table.partner_kind, table.model, table.effort
            setup.open()

        def apply_setup():
            chosen = [k.value for k in kinds]
            if chosen.count(HUMAN) != 1:
                ui.notify("Choose exactly one seat for yourself.", type="warning")
                return
            table.seats = [Seat(seat.color, kind) for seat, kind in zip(table.seats, chosen)]
            table.seed, table.vps_to_win = int(seed.value or 0), int(vps.value or 10)
            table.delay = float(delay.value or 0)
            table.partner_kind, table.model, table.effort = partner_kind.value, model.value, effort.value
            start_new()
            setup.close()

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Cancel", on_click=setup.close).props("flat color=grey")
            ui.button("Start", on_click=apply_setup).props("unelevated color=amber-8")

    def start_new():
        table.new_game()
        local["selected"] = None
        controls["paused"] = False

    def next_game():
        table.seed += 1
        start_new()

    def toggle_pause():
        controls["paused"] = not controls["paused"]
        if controls["paused"]:
            table.pause()

    # ---- header ----
    with ui.row().classes("w-full items-center justify-between gap-3 no-wrap"):
        with ui.row().classes("items-center gap-3 no-wrap"):
            ui.label("CATAN · PARTNER").classes("cp-title")
            status = ui.label().classes("cp-status")
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.switch("Spot ids", value=True, on_change=lambda e: local.update(show_ids=e.value, board_key=None))
            pause_button = ui.button("Pause bots", icon="pause", on_click=toggle_pause).props("outline color=grey-4")
            ui.button("New game", icon="refresh", on_click=next_game).props("outline color=grey-4") \
                .tooltip("Same seats, next seed")
            ui.button("Setup", icon="tune", on_click=open_setup).props("outline color=grey-4")

    # ---- actions ----
    def play(aid: str):
        error = table.human_move(aid)
        if error:
            ui.notify(error, type="warning")
        local["selected"] = None

    def pick(event):
        aid = event.args[0] if isinstance(event.args, list) and event.args else event.args
        if not isinstance(aid, str) or not table.waiting_for_human() or table.executing:
            return
        local["selected"] = None if local["selected"] == aid else aid

    ui.on(PICK_EVENT, pick)

    async def send(text: str | None = None):
        text = (text if text is not None else box.value or "").strip()
        if not text:
            return
        if table.thinking:
            ui.notify("Your partner is still answering.", type="info")
            return
        box.value = ""
        await table.ask(text)

    async def confirm(pid: int):
        result = await table.confirm(pid)
        if not result.startswith("Played"):
            ui.notify(result, type="warning")

    # ---- left: board, your move, players, log ----
    @ui.refreshable
    def move_panel():
        with ui.element("div").classes("cp-card cp-move"):
            if not table.waiting_for_human() or table.executing:
                ui.label("YOUR MOVE").classes("cp-section")
                ui.label("Waiting for the other players…" if not table.finished else "Game over.").classes("cp-muted")
                return
            legal = table.legal_ids()
            ui.label("YOUR MOVE · " + task_text()).classes("cp-section")
            selected = local["selected"]
            if selected:
                options = [a for a in legal if a == selected or a.startswith(selected + ":")]
                with ui.row().classes("items-center gap-2 w-full"):
                    if len(options) == 1:
                        ui.label(f"{options[0]}: {describe(table.game, table.human, legal[options[0]])}") \
                            .classes("cp-small grow")
                        ui.button("Play it", icon="check", on_click=lambda a=options[0]: play(a)) \
                            .props("unelevated dense color=green-8")
                    elif options:
                        ui.label("Steal from:").classes("cp-small")
                        for a in options:
                            ui.button(describe(table.game, table.human, legal[a]).split("; steal 1 random card from ")[-1],
                                      on_click=lambda a=a: play(a)).props("unelevated dense color=red-8 no-caps")
                    ui.button("Ask partner", icon="forum",
                              on_click=lambda: send(f"What do you think of {selected}?")) \
                        .props("outline dense color=cyan-4 no-caps")
                    ui.button(icon="close", on_click=lambda: local.update(selected=None)).props("flat dense color=grey")
            other = [a for a in legal if parse_id(a)[0] not in SPATIAL]
            buttons = [a for a in other if parse_id(a)[0] in ("roll", "end_turn", "dev_card", "knight",
                                                                 "road_building", "discard")]
            with ui.row().classes("items-center gap-2 w-full"):
                for a in sorted(buttons, key=lambda a: (a == "end_turn", a)):
                    color = "amber-8" if a == "roll" else ("grey-7" if a == "end_turn" else "blue-grey-7")
                    ui.button(label_for(a), on_click=lambda a=a: play(a)).props(f"unelevated dense no-caps color={color}")
                for kind, title in (("trade", "Bank trade"), ("monopoly", "Monopoly"), ("year_of_plenty", "Year of plenty")):
                    ids = [a for a in other if parse_id(a)[0] == kind]
                    if ids:
                        chooser = ui.select({a: label_for(a) for a in ids}, value=ids[0], label=title) \
                            .props("outlined dense options-dense").classes("w-48")
                        ui.button("Go", on_click=lambda c=chooser: play(c.value)).props("unelevated dense color=blue-grey-7")
            if any(parse_id(a)[0] in SPATIAL for a in legal):
                ui.label("Click a highlighted spot, road or tile on the board, then Play it.").classes("cp-muted")

    @ui.refreshable
    def players_panel():
        state = table.view.state
        road_holder = get_longest_road_color(state)
        army_holder, _ = get_largest_army(state)
        to_move = None if table.finished else state.current_color()
        with ui.element("div").classes("cp-card"):
            me = table.human
            key = player_key(state, me)
            with ui.row().classes("items-center gap-2 w-full"):
                ui.label("YOUR HAND").classes("cp-section")
                for r in RESOURCES:
                    n = state.player_state[f"{key}_{r}_IN_HAND"]
                    ink = "#fff" if r in ("WOOD", "BRICK", "ORE") else "#111"
                    ui.label(f"{n} {r.lower()}").classes("cp-res") \
                        .style(f"background:{RESOURCE_FILL[r]};color:{ink}" + ("" if n else ";opacity:.35"))
                devs = [f"{d.lower().replace('_', ' ')} ×{state.player_state[f'{key}_{d}_IN_HAND']}"
                        for d in DEVELOPMENT_CARDS if state.player_state[f"{key}_{d}_IN_HAND"]]
                ui.label("· dev cards: " + (", ".join(devs) or "none")).classes("cp-small")
            with ui.row().classes("w-full gap-4 mt-1"):
                for color in state.colors:
                    vp = get_actual_victory_points(state, color) if color == me else get_visible_victory_points(state, color)
                    k = player_key(state, color)
                    style = "border-bottom:2px solid #fcd34d" if color == to_move else ""
                    with ui.column().classes("gap-0").style(style):
                        with ui.row().classes("items-center gap-1 no-wrap"):
                            dot(color)
                            ui.label(name(color)).classes("font-bold")
                            ui.label(f"{vp} VP").classes("cp-vp")
                        badges = (" · longest road" if road_holder == color else "") + \
                                 (" · largest army" if army_holder == color else "")
                        ui.label(f"{player_num_resource_cards(state, color)} cards · "
                                 f"{player_num_dev_cards(state, color)} dev · "
                                 f"{state.player_state[f'{k}_PLAYED_KNIGHT']} knights · "
                                 f"road {state.player_state[f'{k}_LONGEST_ROAD_LENGTH']}{badges}").classes("cp-muted")

    @ui.refreshable
    def log_panel():
        state = table.view.state
        land_tiles = state.board.map.land_tiles
        lines = []
        for record in reversed(state.action_records):
            text = event_text(record, land_tiles, viewer=table.human)
            if text:
                lines.append((record.action.color, text))
            if len(lines) == 30:
                break
        with ui.element("div").classes("cp-card"):
            ui.label("EVENTS (newest first)").classes("cp-section")
            with ui.element("div").classes("cp-log"):
                for color, text in lines:
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        dot(color)
                        ui.label(text)

    # ---- right: the partner ----
    @ui.refreshable
    def plan_panel():
        partner = table.partner
        log = partner.plan_log
        with ui.element("div").classes("cp-plan"):
            with ui.row().classes("items-center justify-between w-full no-wrap"):
                ui.label("OUR PLAN").classes("cp-section")
                if log:
                    ui.label(f"version {len(log)} · turn {log[-1]['turn']}").classes("cp-muted")
            if not partner.plan["objective"]:
                ui.label("No plan yet. Ask your partner what to aim for.").classes("cp-muted")
                return
            ui.label(partner.plan["objective"]).classes("font-bold")
            if partner.plan["why"]:
                ui.label("Why: " + partner.plan["why"]).classes("cp-small")
            if partner.plan["reconsider_if"]:
                ui.label("Rethink if: " + partner.plan["reconsider_if"]).classes("cp-small")
            if len(log) > 1:
                with ui.expansion(f"Earlier versions ({len(log) - 1})").classes("w-full cp-muted").props("dense"):
                    for old in reversed(log[:-1]):
                        ui.label(f"Turn {old['turn']}: {old['objective']}").classes("cp-muted")

    def proposal_status(box, p):
        box.clear()
        with box:
            if p.status == "pending":
                ui.button("Confirm", icon="check", on_click=lambda: confirm(p.id)).props("unelevated dense color=green-8")
                ui.button("Reject", icon="close", on_click=lambda: table.reject(p.id)).props("outline dense color=grey-4")
                ui.label("Nothing is played until you confirm.").classes("cp-muted")
            else:
                text = {"running": "Playing…", "rejected": "Rejected", "replaced": "Replaced by a newer proposal",
                        "expired": "Expired: that decision is over"}.get(p.status, p.result)
                ui.label(text).classes("cp-small")

    def render_entry(entry: dict):
        if entry["role"] == "you":
            ui.label(entry["text"]).classes("cp-you")
            return
        if entry["role"] == "system":
            ui.label(entry["text"]).classes("cp-system")
            return
        with ui.element("div").classes("cp-partner"):
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.label("Partner").classes("font-bold text-cyan-300")
                if entry.get("auto"):
                    ui.label("check-in").classes("cp-tag")
                if entry.get("plan_changed"):
                    ui.label("plan updated").classes("cp-tag").style("background:#a16207")
                ui.label(f"turn {entry['turn']}").classes("cp-muted")
            ui.markdown(entry["text"])  # sanitized: model text
            if entry.get("svg"):
                ui.html(entry["svg"], sanitize=False).classes("cp-mini")  # our SVG; marks are validated ids
            tools = [t.removeprefix("analyze_") for t in entry.get("tools", [])]
            usage = entry.get("usage") or {}
            ui.label(" · ".join(filter(None, [
                ", ".join(tools) if tools else "no tools",
                f"{entry.get('seconds', 0)}s",
                f"{int(usage.get('input_tokens', 0)):,} in / {int(usage.get('output_tokens', 0)):,} out tokens"
                if usage.get("calls") else "",
            ]))).classes("cp-muted")
        p = entry.get("proposal")
        if p:
            with ui.element("div").classes("cp-proposal"):
                ui.label(f"PROPOSED MOVES #{p.id}").classes("cp-section").style("color:#fbbf24")
                if p.summary:
                    ui.label(p.summary).classes("cp-small")
                for i, (aid, line) in enumerate(zip(p.steps, p.lines), 1):
                    ui.html(f"<span class='cp-step'>{i}. <b>{aid}</b></span>", sanitize=True)
                    ui.label(line).classes("cp-muted").style("margin:-2px 0 2px 18px")
                ui.html(entry["proposal_svg"], sanitize=False).classes("cp-mini")
                box = ui.row().classes("items-center gap-2 mt-1")
                proposal_status(box, p)
                local["cards"][p.id] = (box, p, p.status)

    def sync_chat():
        if local["gen"] != table.generation:
            chat.clear()
            local.update(gen=table.generation, rendered=set(), cards={})
        new = False
        for entry in list(table.feed):
            if entry["id"] in local["rendered"]:
                continue
            with chat:
                render_entry(entry)
            local["rendered"].add(entry["id"])
            new = True
        for pid, (box, p, drawn) in list(local["cards"].items()):
            if p.status != drawn:
                proposal_status(box, p)
                local["cards"][pid] = (box, p, p.status)
        if new:
            ui.timer(0.15, lambda: scroller.scroll_to(percent=1.0), once=True)

    @ui.refreshable
    def thinking_panel():
        tools = table.partner.current
        if not table.thinking:
            return
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.spinner("dots", size="1.4rem", color="cyan")
            steps = ", ".join(t.removeprefix("analyze_") for t in (tools or []))
            ui.label("Partner is thinking" + (f": {steps}" if steps else "…")).classes("cp-small")

    with ui.element("div").classes("cp-layout"):
        with ui.column().classes("w-full gap-2"):
            board = ui.html("", sanitize=False).classes("cp-board")  # our own SVG of game data
            move_panel()
            players_panel()
            log_panel()
        with ui.column().classes("w-full gap-2"):
            with ui.element("div").classes("cp-card"):
                with ui.row().classes("w-full items-center justify-between no-wrap"):
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.label("PARTNER").classes("cp-section")
                        usage_label = ui.label().classes("cp-muted")
                    ui.switch("Check in on my turns", value=table.check_ins,
                              on_change=lambda e: setattr(table, "check_ins", e.value)) \
                        .tooltip("The partner speaks up at each of your decisions (one model message each)")
                plan_panel()
                with ui.scroll_area().classes("cp-chat") as scroller:
                    chat = ui.column().classes("w-full gap-2")
                thinking_panel()
                with ui.row().classes("gap-1 w-full"):
                    for q in QUICK:
                        ui.button(q, on_click=lambda q=q: send(q)).props("outline dense rounded no-caps size=sm color=cyan-4")
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    box = ui.input(placeholder="Ask your partner, or tell it what you want to do…") \
                        .props("outlined dense").classes("grow").on("keydown.enter", lambda: send())
                    ui.button(icon="send", on_click=lambda: send()).props("unelevated color=cyan-8")

    def board_marks() -> list:
        p = table.partner.proposal
        if p and p.status in ("pending", "running"):
            return p.marks
        latest = next((e for e in reversed(table.feed) if e["role"] == "partner"), None)
        if latest and latest.get("marks") and latest.get("human_moves") == table.human_moves:
            return latest["marks"]
        return []

    def update():
        if not table.running and not controls["paused"] and not table.finished and not table.error:
            table.start()
        if not table.busy and not table.executing:
            table.expire_proposal()
        waiting = table.waiting_for_human() and not table.executing
        if not waiting:
            local["selected"] = None
        p = table.partner.proposal
        marks = board_marks()
        key = (table.version, waiting, local["selected"], local["show_ids"], p and (p.id, p.status),
               len(marks), table.human_moves)
        if key != local["board_key"]:
            local["board_key"] = key
            choices = [a for a in table.legal_ids() if parse_id(a)[0] in SPATIAL] if waiting else None
            board.content = render_board(table.view, highlight=table.last_action, show_ids=local["show_ids"],
                                         marks=marks, choices=choices, selected=local["selected"], me=table.human)
        panel_key = (table.version, waiting, local["selected"])
        if panel_key != local["panel_key"]:
            local["panel_key"] = panel_key
            move_panel.refresh()
        if table.version != local["version"]:
            local["version"] = table.version
            players_panel.refresh()
            log_panel.refresh()
        sync_chat()
        if len(table.partner.plan_log) != local["plan_n"] or local["gen"] != table.generation:
            local["plan_n"] = len(table.partner.plan_log)
            plan_panel.refresh()
        thinking = (table.thinking, tuple(table.partner.current or ()))
        if thinking != local["thinking"]:
            local["thinking"] = thinking
            thinking_panel.refresh()
        text, css = status_text()
        status.set_text(text)
        status.classes(replace=css)
        pause_button.set_text("Resume bots" if controls["paused"] else "Pause bots")
        pause_button.set_icon("play_arrow" if controls["paused"] else "pause")
        u = table.partner.meter
        usage_label.set_text(f"{table.partner.model} · {u.calls} calls · {u.input_tokens + u.output_tokens:,} tokens")

    update()
    ui.timer(0.25, update)


def run(host: str = "127.0.0.1", port: int = 8503, show: bool = False) -> None:
    ui.run(main, title="Catan partner", dark=True, favicon="🤝", host=host, port=port, reload=False, show=show)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play Catan with an AI partner in the browser.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8503)
    parser.add_argument("--open", action="store_true", help="open a browser tab")
    parser.add_argument("--offline", action="store_true", help="start with the free offline stand-in partner")
    args = parser.parse_args()
    if args.offline:
        table.partner_kind = "Offline stand-in (free)"
        table.new_game()
    run(args.host, args.port, args.open)
