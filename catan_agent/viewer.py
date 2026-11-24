"""Watch games live in the browser, or play one: python -m catan_agent.viewer, then open http://127.0.0.1:8502

There is one shared table: every open tab shows and controls the same game. Under Setup, each of the
four seats can be you (a person), an LLM player or one of Catanatron's bots. LLM seats call the OpenAI
API and cost money; the offline stand-ins and the bots are free. A person moves with the YOUR MOVE
panel or by clicking the marked spots, roads and tiles on the board. In 2 vs 2 games (seats 1 + 3 against
2 + 4, shown grouped by team), partners who can read a plan (LLM players and people) share a team plan,
which the page shows live. With one person at the table the chat is on (Setup keeps it on in 2 vs 2) and
sits on the right of the board, with the players, moves and plan on the left: the person chats with a
partner, their LLM teammate in 2 vs 2 (it answers at once and can update the team plan), else a coach on
their side. The plan's headline tops the chat. Whether the teammate sees the person's cards, and the person
the teammate's, are switches (Setup, and live in the chat): with the person's cards shared, the partner can
propose moves for their seat, drawn as numbered pieces in the person's color and played only when the
person presses Confirm; with them hidden, the teammate only advises. A coach always sees them. Other
players' cards stay hidden unless "Show hidden cards" is on. On a table with the chat off (set from code), a
person with an LLM partner suggests plan changes instead, which the partner answers at its next decision;
two people edit the plan directly.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import os
import secrets
import time

from catanatron import Color
from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES, SETTLEMENT, ActionPrompt, ActionType
from catanatron.state_functions import (
    get_actual_victory_points,
    get_largest_army,
    get_longest_road_color,
    get_player_buildings,
    get_visible_victory_points,
    player_has_rolled,
    player_key,
    player_num_dev_cards,
    player_num_resource_cards,
)
from nicegui import app, ui

from .actions import cards_text, describe, parse_id
from .analysis import COSTS, hand
from .boardart import icon_svg
from .boardinfo import node_pips, tile_name
from .boardsvg import PICK_EVENT, PLAYER_FILL, RESOURCE_FILL, render_board
from .llm import MODELS, backend
from .models import PROVIDERS, MissingKey, available, candidates, needs
from .table import HUMAN, OFFLINE_CHAT, SEAT_TYPES, Table
from .view import decision_point, event_text

EFFORTS = ["low", "medium", "high", "none"]
DICE = "⚀⚁⚂⚃⚄⚅"
FIELD_NAMES = {"objective": "Objective", "observations": "Observations", "reconsider_if": "Reconsider if",
               "strategy": "Strategy", "threats": "Threats"}
GROUPS = [  # how a person's moves are grouped in the YOUR MOVE panel, in order
    ("Answer", ("accept_trade", "reject_trade")),
    ("", ("roll",)),
    ("Settlement", ("settlement",)),
    ("City", ("city",)),
    ("Road", ("road",)),
    ("Robber", ("robber",)),
    ("Development cards", ("knight", "road_building", "monopoly", "year_of_plenty", "dev_card")),
    ("Trade with the bank", ("trade",)),
    ("Discard one card", ("discard",)),
    ("", ("end_turn",)),
]
DEV_CARDS = (  # the cards a person can hold: (Catanatron's name, the kind of id that plays it, label)
    ("KNIGHT", "knight", "Knight"),
    ("ROAD_BUILDING", "road_building", "Road building"),
    ("YEAR_OF_PLENTY", "year_of_plenty", "Year of plenty"),
    ("MONOPOLY", "monopoly", "Monopoly"),
    ("VICTORY_POINT", None, "Victory point"),
)
MANY = 14  # spots listed as buttons in a setup placement; the board marks all of them
ORDINALS = ("1st", "2nd", "3rd", "4th")
QUICK = {  # quick questions in the chat: with an LLM teammate, and with a coach
    "teammate": ["What should I do now?", "Set up my moves for this turn", "What are you building next?",
                 "What cards do you need?", "Buy or play a dev card?", "Who's the biggest threat?"],
    "coach": ["What should I do now?", "Where should I expand next?", "Who's the biggest threat?",
              "Set up my moves for this turn", "Buy or play a dev card?", "Why did the plan change?"],
}
ASK_PLAN = "Explain our plan: why this, and what would make us change it?"
CHANGE_PLAN = "Let's change the plan: "
HEADLINE_WORDS = 10
PROPOSAL_STATUS = {"running": "Playing…", "rejected": "Rejected", "replaced": "Replaced by a newer proposal",
                   "expired": "Expired: that decision is over"}

table = Table()
table.new_game()

CSS = """
body.body--dark { background: radial-gradient(1200px 700px at 50% -10%, #1f3150 0%, #0f172a 55%, #0a0f1b 100%) fixed; }
.nicegui-content { padding: 12px 18px; gap: 10px; }
.cv-title { font-weight: 800; letter-spacing: .18em; font-size: 20px; color: #fcd34d; }
.cv-status { color: #e2e8f0; font-size: 15px; }
.cv-error { color: #fca5a5; font-size: 15px; }
.cv-layout { display: grid; grid-template-columns: 370px minmax(0, 1fr); gap: 16px; width: 100%; align-items: start; }
.cv-layout.cv-with-chat { grid-template-columns: 370px minmax(0, 1fr) 410px; }
.cv-side { position: sticky; top: 10px; }
@media (max-width: 1100px) { .cv-layout, .cv-layout.cv-with-chat { grid-template-columns: minmax(0, 1fr); }
                             .cv-side { position: static; } }
.cv-board svg { width: 100%; height: auto; max-height: calc(100vh - 130px); display: block; margin: 0 auto; }
.cv-board .choice { cursor: pointer; }
.cv-board .choice:hover > * { fill-opacity: .75; stroke-opacity: 1; }
.cv-card { width: 100%; background: rgba(15, 23, 42, .78); border: 1px solid rgba(148, 163, 184, .18);
           border-radius: 12px; padding: 10px 12px; }
.cv-move { border-color: rgba(232, 121, 249, .6); box-shadow: 0 0 14px rgba(232, 121, 249, .18); }
.cv-plan { border-color: rgba(250, 204, 21, .32); }
.cv-section { font-size: 11px; letter-spacing: .14em; color: #94a3b8; font-weight: 700; margin-bottom: 4px; }
.cv-muted { color: #94a3b8; font-size: 12px; }
.cv-small { font-size: 12.5px; color: #cbd5e1; }
.cv-task { font-size: 14px; color: #f8fafc; margin-bottom: 4px; }
.cv-group { font-size: 10.5px; letter-spacing: .1em; color: #94a3b8; text-transform: uppercase; margin-top: 6px; }
.cv-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; border: 1px solid #000a; flex: none; }
.cv-player { padding: 6px 8px; border-radius: 8px; border-left: 3px solid transparent; }
.cv-current { background: rgba(252, 211, 77, .08); border-left-color: #fcd34d; }
.cv-vp { font-weight: 800; font-size: 16px; color: #fde68a; }
.cv-rcard { display: inline-flex; align-items: center; gap: 3px; background: #fbf3dc; color: #2b2116; border-radius: 4px;
            border-left: 4px solid; padding: 1px 5px 1px 3px; font-weight: 800; font-size: 12px; line-height: 16px;
            box-shadow: 0 1px 2px #0007; white-space: nowrap; }
.cv-rcard svg { flex: none; }
.cv-rname { font-weight: 600; font-size: 10.5px; }
.cv-badge { background: #334155; color: #fde68a; border-radius: 6px; padding: 0 6px; font-size: 11px; }
.cv-tag { background: #713f12; color: #fde68a; border-radius: 6px; padding: 0 6px; font-size: 11px; }
.cv-step { background: #1e293b; border: 1px solid #334155; border-radius: 6px; padding: 1px 6px;
           font-family: ui-monospace, monospace; font-size: 12px; }
.cv-step-done { opacity: .45; text-decoration: line-through; }
.cv-expl { font-size: 13px; color: #e2e8f0; font-style: italic; }
.cv-memory { padding: 6px 8px; border-radius: 8px; background: rgba(30, 41, 59, .7); font-size: 12px; color: #cbd5e1; }
.cv-field { width: 100%; padding: 3px 8px; margin: 1px 0; border-left: 3px solid transparent; border-radius: 6px; }
.cv-field-name { font-size: 10.5px; letter-spacing: .06em; color: #94a3b8; text-transform: uppercase; }
.cv-field-text { font-size: 13px; color: #e2e8f0; white-space: pre-wrap; }
.cv-changed { border-left-color: #facc15; }
@keyframes cv-flash { from { background-color: rgba(250, 204, 21, .42); } to { background-color: rgba(250, 204, 21, 0); } }
.cv-fresh { animation: cv-flash 3s ease-out; }
.cv-was { font-size: 11.5px; color: #64748b; text-decoration: line-through; }
.cv-suggestion { font-size: 12.5px; color: #cbd5e1; padding: 3px 8px; border-left: 3px solid #475569; margin: 2px 0; }
.cv-answer-adopted { color: #86efac; }
.cv-answer-partly { color: #fcd34d; }
.cv-answer-declined { color: #fca5a5; }
.cv-count { width: 56px; }
.cv-warn { color: #fca5a5; font-size: 12.5px; }
.cv-log { font-size: 12.5px; line-height: 1.5; max-height: 300px; overflow-y: auto; color: #cbd5e1; width: 100%; }
.cv-dialog { min-width: 540px; max-width: 100%; }
.cv-chatcard { border-color: rgba(34, 211, 238, .45); }
.cv-chat { height: calc(100vh - 380px); min-height: 240px; width: 100%; }
.cv-headline { width: 100%; border-radius: 8px; background: rgba(250, 204, 21, .08); border: 1px solid rgba(250, 204, 21, .3); }
.cv-headline .q-item { min-height: 0; padding: 4px 8px; }
.cv-headline-text { font-size: 13.5px; font-weight: 700; color: #fde68a; line-height: 1.3; }
.cv-hidden-tag { background: #334155; color: #cbd5e1; border-radius: 6px; padding: 0 6px; font-size: 11px; }
.cv-onboard { font-size: 11.5px; color: #67e8f9; }
.cv-you { align-self: flex-end; max-width: 85%; }
.cv-you-text { background: #1d4ed8; color: #fff; border-radius: 12px 12px 2px 12px; padding: 6px 10px; font-size: 13.5px; }
.cv-partner { background: rgba(30, 41, 59, .95); border: 1px solid #334155; border-radius: 12px 12px 12px 2px;
              padding: 8px 10px; width: 96%; font-size: 13.5px; color: #e2e8f0; }
.cv-partner .nicegui-markdown p { margin: 0 0 4px 0; }
.cv-partner .nicegui-markdown ul { margin: 2px 0 4px 18px; padding: 0; }
.cv-mate-line { font-size: 12px; color: #94a3b8; width: 96%; }
.cv-system { align-self: center; color: #94a3b8; font-size: 12px; text-align: center; }
.cv-proposal { border: 1px solid #a3e635; background: rgba(163, 230, 53, .07); border-radius: 10px; padding: 8px 10px;
               width: 96%; }
.cv-pstep { font-size: 12.5px; color: #e2e8f0; }
.cv-pstep b { color: #a3e635; font-family: ui-monospace, monospace; }
.cv-chip { border-radius: 6px; padding: 0 6px; font-size: 11px; font-weight: 700; color: #111; }
.cv-share { background: #0e7490; color: #ecfeff; border-radius: 6px; padding: 0 6px; font-size: 11px; }
.cv-legend { font-size: 12px; color: #cbd5e1; text-align: center; }
.cv-team { width: 100%; border: 1px solid; border-left-width: 4px; border-radius: 10px; padding: 4px 8px 6px;
           margin: 2px 0 4px; display: flex; flex-direction: column; gap: 4px; }
.cv-team-0 { border-color: rgba(250, 204, 21, .55); background: rgba(250, 204, 21, .06); }
.cv-team-1 { border-color: rgba(56, 189, 248, .5); background: rgba(56, 189, 248, .06); }
.cv-team-title { font-size: 11px; letter-spacing: .12em; font-weight: 800; color: #e2e8f0; }
.cv-team-0 .cv-team-title { color: #fde047; }
.cv-team-1 .cv-team-title { color: #7dd3fc; }
"""


def chat_route(model: str) -> str:
    """Where the chat's model calls go, or the key its model needs."""
    try:
        return f"The chat calls {model} through {backend(model)}."
    except MissingKey:
        return f"The chat's model, {model}, needs {needs(model)}."


def dot(color) -> None:
    ui.element("span").classes("cv-dot").style(f"background:{PLAYER_FILL[color.value]}")


def resource_card(resource, text="", dim=False) -> None:
    """A small resource card like the game's: its picture, then a count or name."""
    style = f"border-left-color:{RESOURCE_FILL[resource]}" + (";opacity:.35" if dim else "")
    ui.html(f'<span class="cv-rcard" style="{style}">{icon_svg(resource, 16)}<span>{text}</span></span>',
            sanitize=False).tooltip(resource.lower())


def name(color) -> str:
    return color.value.title()


def who(color) -> str:
    """A player's name, marked when it is a person playing here."""
    return name(color) + (" (you)" if color in table.people else "")


def field_name(key: str) -> str:
    """A plan field's label: "Strategy", or "Red (you) · needs" for a partner's own part of a structured plan."""
    if ":" in key:
        part, color = key.split(":", 1)
        return f"{who(Color[color])} · {part}"
    return FIELD_NAMES.get(key, key)


def last_roll(state):
    return next((r.result for r in reversed(state.action_records) if r.action.action_type == ActionType.ROLL), None)


def status_text() -> str:
    game = table.view
    state = game.state
    winner = game.winning_color()
    if winner and table.teams:
        team = " + ".join(name(c) for c in table.team(winner))
        return f"Team {team} wins after {state.num_turns} turns: {name(winner)} reached {game.vps_to_win} VP"
    if winner:
        return f"{name(winner)} wins after {state.num_turns} turns · {table.labels[winner]}"
    if state.num_turns >= table.max_turns:
        return f"Stopped at the {table.max_turns}-turn limit"
    roll = last_roll(state)
    dice = f" · last roll {DICE[roll[0] - 1]}{DICE[roll[1] - 1]} {sum(roll)}" if roll else ""
    mover = state.current_color()
    text = f"Turn {state.num_turns + 1} · first to {game.vps_to_win} VP · "
    if table.chat is not None and table.chat.executing:
        return text + f"playing the moves you confirmed for {name(table.chat.person)}{dice}"
    if table.waiting_for_person():
        return text + f"your move, {name(mover)}{dice}"
    paused = " · paused: press Play" if table.people and not table.running else ""
    return text + f"{name(mover)} to move: {table.labels[mover]}{dice}{paused}"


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


def model_options() -> dict:
    """The setup dialog's models: a model without an API key says which keys would let it run."""
    names = dict.fromkeys(MODELS + [table.model])
    return {name: name if available(name) else
            f"{name} (needs {' or '.join(PROVIDERS[p].key for p, _ in candidates(name))})" for name in names}


def person_task(game, color, partner) -> str:
    """What the person is asked to do, in a sentence."""
    state = game.state
    kind = decision_point(game, color)[0]
    if kind == "setup":
        if state.current_prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT:
            which = "first" if not get_player_buildings(state, color, SETTLEMENT) else "second"
            return f"Place your {which} settlement: click a marked spot on the board, or pick one below."
        return "Place the road next to the settlement you just built."
    if kind == "discard":
        count = state.discard_counts[state.color_to_index[color]]
        return f"A 7 was rolled and you hold more than {state.discard_limit} cards: discard {count} more, one at a time."
    if kind == "pre_roll":
        return "Roll the dice, or play a development card first."
    if kind == "turn":
        if state.current_prompt == ActionPrompt.MOVE_ROBBER:
            return "Move the robber, and pick whom to rob."
        if state.is_road_building:
            return f"Road building: place your free roads ({state.free_roads_available} left)."
        roll = last_roll(state)
        return f"Your turn: you rolled {sum(roll) if roll else '?'}. Build, trade, or end your turn."
    offer = state.current_trade
    offerer = state.colors[offer[10]]
    mate = " (your partner)" if offerer == partner else ""
    return f"{name(offerer)}{mate} offers you {cards_text(offer[:5])} for your {cards_text(offer[5:10])}."


def choice_label(game, kind, arg) -> str:
    if kind == "settlement":
        return f"{arg} · {node_pips(game.state.board.map, arg)} pips"
    if kind == "city":
        return str(arg)
    if kind == "road":
        return f"{arg[0]}–{arg[1]}"
    if kind == "robber":
        return f"tile {tile_name(arg[0])}" + (f" · rob {arg[1].title()}" if arg[1] else "")
    if kind == "trade":
        count, give, get = arg
        return f"{count} {give.lower()} → 1 {get.lower()}"
    if kind == "discard":
        return arg.lower()
    if kind == "monopoly":
        return f"Monopoly: {arg.lower()}"
    if kind == "year_of_plenty":
        return "Year of plenty: " + " + ".join(r.lower() for r in arg)
    return {"accept_trade": "Accept", "reject_trade": "Decline", "roll": "Roll the dice", "end_turn": "End turn",
            "knight": "Play knight", "road_building": "Play road building",
            "dev_card": "Buy a development card"}.get(kind, str(kind))


def choice_groups(game, color, partner, choices: dict) -> list:
    """A person's legal moves for the buttons: [(group title, [(id, label, description)])]."""
    parsed = {aid: parse_id(aid) for aid in choices}
    grouped = {kind for _, kinds in GROUPS for kind in kinds}
    groups = []
    for title, kinds in GROUPS + [("Other", None)]:
        ids = [aid for aid, (kind, _) in parsed.items() if (kind in kinds if kinds else kind not in grouped)]
        if kinds == ("settlement",):
            ids.sort(key=lambda aid: -node_pips(game.state.board.map, parsed[aid][1]))
        if ids:
            groups.append((title, [(aid, choice_label(game, *parsed[aid]), describe(game, color, choices[aid], partner))
                                   for aid in ids]))
    return groups


def dev_card_moves(game, color, choices: dict) -> list[dict]:
    """The development cards part of a person's turn: buying one, then each card they hold, with the ids that
    play it now (a monopoly or a year of plenty has one per pick of resources), or why it can't be played."""
    state = game.state
    ps, key = state.player_state, player_key(state, color)
    kinds = {aid: parse_id(aid)[0] for aid in choices}
    if "buy_dev_card" in choices:
        why = ""
    elif not state.development_listdeck:
        why = "the deck is empty"
    elif not player_has_rolled(state, color):
        why = "roll first"
    else:
        have = hand(game, color)
        short = [f"{n - have[r]} more {r}" for r, n in COSTS["dev_card"].items() if have[r] < n]
        why = "you need " + ", ".join(short) if short else "not now"
    rows = [{"card": None, "label": "Buy a development card", "count": None,
             "ids": [] if why else ["buy_dev_card"], "why": why}]
    for card, kind, label in DEV_CARDS:
        count = ps[f"{key}_{card}_IN_HAND"]
        if not count:
            continue
        ids = [aid for aid, k in kinds.items() if k == kind] if kind else []
        if kind is None:
            why = "counts toward your points; it's never played"
        elif ids:
            why = ""
        elif ps[f"{key}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"]:
            why = "you've already played a development card this turn"
        elif not ps[f"{key}_{card}_OWNED_AT_START"]:
            why = "bought this turn: you can play it from your next turn"
        elif kind == "road_building":
            why = "there's no room for a road"
        else:
            why = "not now"
        rows.append({"card": card, "label": label, "count": count, "ids": ids, "why": why})
    return rows


def headline(text: str) -> str:
    words = text.split()
    return " ".join(words[:HEADLINE_WORDS]) + ("…" if len(words) > HEADLINE_WORDS else "")


def plan_summary(chat) -> tuple[str, list[tuple[str, str]], str]:
    """The plan at the top of the chat: its headline (at most 10 words), each part of it, and its latest
    change. With a teammate it is the team plan; with a coach, the coach's own plan."""
    agent = chat.agent
    if chat.mate is not None:
        saved = agent.saved
        with saved.lock:
            fields, changes, by, turn = dict(saved.fields), saved.changes, saved.by, saved.turn
        parts = [(field_name(k), v) for k, v in fields.items() if v]
        main = fields.get("strategy") or fields.get("objective") or (parts[0][1] if parts else "")
        meta = f"change {changes} · {name(by)}, turn {turn}" if changes and by is not None else ""
    else:
        plan, log = agent.plan, agent.plan_log
        parts = [(label, plan[k]) for k, label in (("objective", "Objective"), ("why", "Why"),
                                                   ("reconsider_if", "Rethink if")) if plan.get(k)]
        main = plan["objective"]
        meta = f"version {len(log)} · turn {log[-1]['turn']}" if log else ""
    return (headline(main) if main else "No plan yet"), parts, meta


def chip(color, text: str) -> None:
    """A label in a player's color: whose message, or whose seat a proposal is for."""
    ink = "#111" if color.value in ("WHITE", "ORANGE") else "#fff"
    ui.label(text).classes("cv-chip").style(f"background:{PLAYER_FILL[color.value]};color:{ink}")


def chat_marks(chat) -> list:
    """What the chat draws on the main board: the latest reply's marks until the person moves, plus the
    numbered pieces of a proposal that is still pending (or being played)."""
    if chat is None:
        return []
    latest = next((e for e in reversed(chat.feed) if e["role"] == "partner"), None)
    marks = list(latest.get("marks") or []) if latest and latest.get("person_moves") == chat.person_moves else []
    p = chat.proposal
    if p is not None and p.status in ("pending", "running"):
        marks += p.marks
    return marks


def legend_text(chat, marks) -> str:
    """What the chat's marks on the board mean, so the person's proposal and the teammate's own plan can't
    be mixed up."""
    styles = {m.get("style") for m in marks}
    parts = []
    if "proposal" in styles:
        parts.append(f"1 2 3 = proposed for your seat ({name(chat.person)}), played only when you press Confirm")
    if "mine" in styles and chat.mate is not None:
        parts.append(f"{chat.mate.value[0]} = {name(chat.mate)}'s own plan for its seat")
    if "suggest" in styles:
        parts.append("cyan = pointed out")
    if "warn" in styles:
        parts.append("red = warning")
    return " · ".join(parts)


def main() -> None:
    ui.add_css(CSS)
    ui.page_title("Catan viewer")
    local = {"version": None, "reveal": False, "ids": True, "thinking_drawn": 0.0,
             "generation": None, "plans": {}, "drawn": {}, "editing": None, "suggesting": None, "history_open": {},
             "board_key": None, "move_key": None, "chat_ui": None, "headline_open": False}

    # ---- setup dialog ----
    seat_kinds = {s.color: s.kind for s in table.seats}  # the dialog's choices until New game
    team_tags = []  # (the "your team" tag, the team's colors), shown on the team with the person

    def update_team_tags():
        for tag, pair in team_tags:
            tag.set_visibility(any(seat_kinds[c] == HUMAN for c in pair))

    def pick_kind(color, kind):
        seat_kinds[color] = kind
        update_team_tags()

    def seat_row(i, color):
        with ui.row().classes("items-center no-wrap gap-3 w-full"):
            dot(color)
            ui.label(f"{name(color)} · seat {i + 1}").classes("w-32")
            ui.select(list(SEAT_TYPES), value=seat_kinds[color],
                      on_change=lambda e, color=color: pick_kind(color, e.value)) \
                .props("outlined dense").classes("grow")

    with ui.dialog() as setup, ui.card().classes("cv-dialog"):
        ui.label("Table setup").classes("text-lg font-bold")
        ui.label("Seat 1 plays first. LLM seats call the chosen model's API; the offline stand-ins and the bots are "
                 "free.") \
            .classes("cv-muted")
        ui.label(f"Pick “{HUMAN}” to play a seat yourself. Seated alone, you get a chat with your partner: your LLM "
                 "teammate in 2 vs 2, which also sets up your moves when you ask, or else a coach.").classes("cv-muted")
        teams = ui.switch("2 vs 2 teams", value=table.teams, on_change=lambda: (seat_list.refresh(), lock_chat_in_teams())) \
            .tooltip("A team wins when either partner reaches the points to win. Partners can trade with each "
                     "other; the bots never offer trades, and the ValueFunction bot never accepts them.")

        @ui.refreshable
        def seat_list():
            colors = [s.color for s in table.seats]
            team_tags.clear()
            if not teams.value:
                for i, color in enumerate(colors):
                    seat_row(i, color)
                return
            for t in (0, 1):
                pair = (colors[t], colors[t + 2])
                with ui.element("div").classes(f"cv-team cv-team-{t}"):
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.label(f"TEAM {t + 1}").classes("cv-team-title")
                        ui.label(f"{name(pair[0])} + {name(pair[1])}").classes("cv-small")
                        team_tags.append((ui.label("your team").classes("cv-tag"), pair))
                    for color in pair:
                        seat_row(colors.index(color), color)
            ui.label(f"Turns go {', '.join(name(c) for c in colors)}: partners sit across the table from each "
                     "other, so the two teams take turns.").classes("cv-muted")
            update_team_tags()

        seat_list()
        with ui.row().classes("w-full gap-3 no-wrap"):
            seed = ui.number("Seed", value=table.seed, precision=0, min=0).props("outlined dense").classes("w-32")
            vps = ui.number("Points to win", value=table.vps_to_win, precision=0, min=3, max=20) \
                .props("outlined dense").classes("w-32").tooltip("6 makes games about 40% shorter")
            turns = ui.number("Turn limit", value=table.max_turns, precision=0, min=10).props("outlined dense") \
                .classes("w-32")
        with ui.row().classes("w-full gap-3 no-wrap"):
            model = ui.select(model_options(), value=table.model, label="Model").props("outlined dense") \
                .classes("grow").tooltip("python -m catan_agent.models lists the models and where each goes")
            effort = ui.select(EFFORTS, value=table.effort, label="Reasoning effort").props("outlined dense") \
                .classes("w-40")
        with ui.row().classes("w-full gap-3 no-wrap items-center"):
            chat_switch = ui.switch("Chat with a partner", value=table.chat_kind != "Off") \
                .tooltip("For a game with exactly one person: in 2 vs 2 you chat with your teammate (always on); "
                         "otherwise with a coach on your side. The chat uses the model above.")
            check_ins = ui.switch("Check in at my decisions", value=table.check_ins) \
                .tooltip("The chat partner speaks up at the start of each of your decisions (one model message each)")
        with ui.row().classes("w-full gap-3 no-wrap items-center") as sharing_row:
            share_hand = ui.switch("Teammate sees my cards", value=table.share_hand) \
                .tooltip("On: your LLM teammate sees your cards and legal moves, so it can set up moves for your "
                         "seat (played only when you Confirm). Off: it sees only what every player sees, and "
                         "advises while you make the moves. You can change this during the game, in the chat.")
            see_mate = ui.switch("I see my teammate's cards", value=table.see_partner_hand) \
                .tooltip("Show your teammate's cards in PLAYERS. Your LLM teammate is told whether you see them.")
        chat_note = ui.label().classes("cv-muted")

        def lock_chat_in_teams():
            """In 2 vs 2 the chat is how a person plays with their teammate, so it stays on."""
            if teams.value:
                chat_switch.value = True
                chat_switch.disable()
            else:
                chat_switch.enable()
            sharing_row.set_visibility(bool(teams.value))

        def open_setup():
            seat_kinds.update({s.color: s.kind for s in table.seats})
            seed.value, turns.value, model.value, effort.value = table.seed, table.max_turns, table.model, table.effort
            vps.value, teams.value = table.vps_to_win, table.teams
            chat_switch.value, check_ins.value = table.chat_kind != "Off", table.check_ins
            share_hand.value, see_mate.value = table.share_hand, table.see_partner_hand
            chat_note.set_text("Offline (play --offline): the chat is the free scripted stand-in, no model calls."
                               if table.chat_kind == OFFLINE_CHAT else
                               chat_route(table.model))
            seat_list.refresh()
            lock_chat_in_teams()
            setup.open()

        def apply_setup():
            for seat in table.seats:
                seat.kind = seat_kinds[seat.color]
            table.seed, table.max_turns = int(seed.value or 0), int(turns.value or 250)
            table.vps_to_win, table.teams = int(vps.value or 10), bool(teams.value)
            table.model, table.effort = model.value, effort.value
            on = OFFLINE_CHAT if table.chat_kind == OFFLINE_CHAT else "LLM"
            table.chat_kind = on if chat_switch.value or table.teams else "Off"
            table.check_ins = bool(check_ins.value)
            table.share_hand, table.see_partner_hand = bool(share_hand.value), bool(see_mate.value)
            if table.chat_kind != "Off" and not table.chat_on() and any(s.kind == HUMAN for s in table.seats):
                ui.notify("Chat needs exactly one seat for you; this game has no chat.", type="warning")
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

    def set_flag(flag, value):
        local[flag] = value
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
        ui.switch("Show hidden cards", value=local["reveal"], on_change=lambda e: set_flag("reveal", e.value)) \
            .tooltip("Everyone's cards, as a spectator sees them. Off by default, so a person playing here sees "
                     "only their own cards (and their teammate's, if that's switched on).")
        ui.switch("Show ids", value=True, on_change=lambda e: set_flag("ids", e.value))
        api_note = ui.label("LLM seats call the OpenAI API").classes("cv-muted")

    # ---- a person's moves ----
    def play(aid: str):
        color = table.person_to_move()
        error = table.person_move(color, aid) if color is not None else "It isn't your move."
        if error:
            ui.notify(error, type="warning")
        update()

    def pick(event):  # a click on a move drawn on the board
        aid = event.args[0] if isinstance(event.args, list) and event.args else event.args
        if isinstance(aid, str):
            play(aid)

    ui.on(PICK_EVENT, pick)

    def offer(color, counts):
        give, get = counts["give"], counts["get"]
        error = table.person_offer(color, give, get)
        if error:
            ui.notify(error, type="warning")
        else:
            ui.notify(f"You offered {cards_text(give)} for {cards_text(get)}")
        update()

    def offer_form(color, partner):
        left = table.people[color].offers_left(table.view)
        counts = {"give": [0] * 5, "get": [0] * 5}
        ui.label(f"Offer {name(partner)} a trade · {left} offer{'s' if left != 1 else ''} left this turn") \
            .classes("cv-group")
        with ui.grid(columns="auto repeat(5, minmax(0, 1fr))").classes("items-center gap-1 w-full"):
            ui.label("")
            for r in RESOURCES:
                resource_card(r, f'<span class="cv-rname">{r.lower()}</span>')
            for side, text in (("give", "You give"), ("get", "You get")):
                ui.label(text).classes("cv-muted")
                for i in range(5):
                    ui.number(value=0, min=0, max=19, precision=0, step=1,
                              on_change=lambda e, side=side, i=i: counts[side].__setitem__(i, int(e.value or 0))) \
                        .props("dense outlined").classes("cv-count")
        ui.button(f"Offer to {name(partner)}", on_click=lambda: offer(color, counts)) \
            .props("dense unelevated no-caps color=amber-8").classes("mt-1")

    def dev_section(game, color, partner, choices):
        """Buying a development card and playing the ones held, always shown on the person's turn, with the
        reason when one can't be done now."""
        ui.label(f"Development cards · {len(game.state.development_listdeck)} left in the deck").classes("cv-group")
        for row in dev_card_moves(game, color, choices):
            ids = row["ids"]
            with ui.row().classes("items-center gap-x-2 gap-y-0"):
                if row["card"] == "VICTORY_POINT":  # held, never played
                    ui.label(f"Victory point ×{row['count']}").classes("cv-badge")
                    ui.label(row["why"]).classes("cv-muted")
                    continue
                if row["card"] is None:
                    text = row["label"]
                else:
                    text = f"Play {row['label'].lower()}" + (f" ×{row['count']}" if row["count"] > 1 else "")
                props = "dense no-caps outline color=" + ("purple-3" if ids else "grey-6")
                if len(ids) > 1:  # a monopoly or a year of plenty: pick the resources
                    with ui.button(text).props(props + " icon-right=arrow_drop_down"):
                        with ui.menu():
                            for aid in ids:  # "ore", "wood + brick": the button already names the card
                                ui.menu_item(choice_label(game, *parse_id(aid)).split(": ", 1)[-1],
                                             on_click=lambda aid=aid: play(aid)).mark(aid)
                else:
                    button = ui.button(text, icon="style", on_click=lambda ids=ids: ids and play(ids[0])).props(props)
                    if ids:
                        button.tooltip(f"{ids[0]}: {describe(game, color, choices[ids[0]], partner)}")
                    else:
                        button.disable()
                if row["card"] is None:
                    ui.label("1 sheep, 1 wheat, 1 ore" + (f" · {row['why']}" if row["why"] else "")).classes("cv-muted")
                elif row["why"]:
                    ui.label(row["why"]).classes("cv-muted")

    @ui.refreshable
    def move_panel():
        chat = table.chat
        if chat is not None and chat.executing:
            with ui.element("div").classes("cv-card cv-move"):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.spinner("dots", size="1.2rem", color="lime")
                    ui.label(f"Playing the moves you confirmed for {name(chat.person)}…").classes("cv-task")
            return
        color = table.person_to_move() if table.waiting_for_person() else None
        if color is None:
            return
        game, partner = table.view, table.people[color].partner
        with ui.element("div").classes("cv-card cv-move"):
            with ui.row().classes("items-center gap-2 no-wrap"):
                dot(color)
                ui.label(f"YOUR MOVE · {name(color).upper()}").classes("cv-section")
            ui.label(person_task(game, color, partner)).classes("cv-task")
            choices = table.person_choices()
            state = game.state
            dev_turn = (decision_point(game, color)[0] in ("pre_roll", "turn")
                        and state.current_prompt == ActionPrompt.PLAY_TURN and not state.is_road_building)
            for title, options in choice_groups(game, color, partner, choices):
                if title == "Development cards":
                    continue  # dev_section shows them
                if dev_turn and (title == "Trade with the bank" or options[0][0] == "end_turn"):
                    dev_section(game, color, partner, choices)
                    dev_turn = False
                if title:
                    ui.label(title).classes("cv-group")
                shown = options[:MANY] if game.state.is_initial_build_phase else options
                with ui.row().classes("gap-1"):
                    for aid, label, text in shown:
                        main_move = aid in ("roll", "end_turn", "accept_trade")
                        style = "unelevated color=amber-8" if main_move else "outline color=grey-4"
                        ui.button(label, on_click=lambda aid=aid: play(aid)) \
                            .props(f"dense no-caps {style}").tooltip(f"{aid}: {text}")
                if len(shown) < len(options):
                    ui.label(f"…and {len(options) - len(shown)} more spots, marked on the board.").classes("cv-muted")
            if dev_turn:
                dev_section(game, color, partner, choices)
            if table.can_offer(color):
                offer_form(color, partner)
            if not table.running:
                ui.label("The game is paused: press Play so the others move after you.").classes("cv-muted mt-1")

    # ---- the team plan ----
    def plan_state() -> dict:
        """What the plan cards show: each plan's changes, and its suggestions with their answers."""
        return {id(saved): (saved.changes, tuple((s["id"], s["status"]) for s in saved.suggestions))
                for _, saved in table.team_plans()}

    def partner_llm(colors, person) -> object:
        """The LLM partner of a person on this team, if it has one (then the person suggests, not edits)."""
        mate = next(c for c in colors if c != person)
        return mate if mate in table.llm else None

    def chatting_with(mate) -> bool:
        """Whether the person talks to this LLM partner in the chat (then there's no Suggest button)."""
        return mate is not None and table.chat is not None and table.chat.mate == mate

    def start_suggestion(saved, person):
        local["suggesting"] = {"saved": saved, "person": person, "text": ""}
        plan_panel.refresh()

    def cancel_suggestion():
        local["suggesting"] = None
        plan_panel.refresh()

    def send_suggestion():
        suggesting, local["suggesting"] = local["suggesting"], None
        error = table.suggest(suggesting["person"], suggesting["text"]) if suggesting else "Nothing to send."
        local["plans"] = plan_state()  # this tab draws the suggestion now
        plan_panel.refresh()
        ui.notify(error or "Suggestion sent: your partner answers it at its next decision.",
                  type="warning" if error else "positive")

    def start_edit(saved, person):
        base = saved.snapshot()
        local["editing"] = {"saved": saved, "person": person, "base": base, "drafts": dict(base),
                            "changes": saved.changes}
        plan_panel.refresh()

    def cancel_edit():
        local["editing"] = None
        plan_panel.refresh()

    def save_edit():
        editing = local["editing"]
        local["editing"] = None
        person = table.people.get(editing["person"]) if editing else None
        if person is None or person.saved is not editing["saved"]:
            ui.notify("This plan belongs to a game that has ended.", type="warning")
            plan_panel.refresh()
            return
        changed = table.edit_plan(editing["person"], editing["drafts"], editing["base"])
        local["plans"] = plan_state()  # this tab draws the change now; no announcement for it
        plan_panel.refresh()
        if changed:
            ui.notify("Team plan saved: " + ", ".join(field_name(k) for k in changed), type="positive")
        else:
            ui.notify("Nothing in the plan changed.")

    @ui.refreshable
    def plan_body(saved, colors):
        with saved.lock:
            fields, history, changes = dict(saved.fields), list(saved.history), saved.changes
        key = id(saved)
        fresh = changes > local["drawn"].setdefault(key, changes)
        local["drawn"][key] = changes
        last = history[-1] if history else None
        person = next((c for c in colors if c in table.people), None)
        if last is None:
            if person is None:
                hint = "Either partner can write one at any of its decisions."
            elif chatting_with(partner_llm(colors, person)):
                hint = f"Ask {name(partner_llm(colors, person))} in the chat, or wait for it to write one."
            elif partner_llm(colors, person):
                hint = "Suggest a change, or wait for your partner to write one."
            else:
                hint = "Write one with Edit."
            ui.label(f"No plan yet. {hint}").classes("cv-muted")
        else:
            text = f"Change {changes}: {who(last['by'])}, turn {last['turn']}" + \
                (" · from your chat" if last.get("via") == "chat" else "")
            if last["kept"]:
                other = next(c for c in colors if c != last["by"])
                text += f" · kept {who(other)}'s newer " + " and ".join(field_name(k) for k in last["kept"])
            ui.label(text).classes("cv-muted")
            for k in fields:
                changed = k in last["changed"]
                classes = "cv-field" + (" cv-changed" if changed else "") + (" cv-fresh" if changed and fresh else "")
                with ui.element("div").classes(classes):
                    ui.label(field_name(k)).classes("cv-field-name")
                    ui.label(fields[k] or "—").classes("cv-field-text")
        editing = local["editing"]
        if editing and editing["saved"] is saved and changes > editing["changes"]:
            ui.label(f"{who(saved.by)} changed the plan while you were editing. Saving writes only the fields "
                     "you edited.").classes("cv-warn")
        with saved.lock:
            suggestions = [dict(s) for s in saved.suggestions]
        if suggestions:
            ui.label("Suggestions").classes("cv-field-name mt-1")
            for s in reversed(suggestions[-5:]):
                with ui.element("div").classes("cv-suggestion w-full"):
                    ui.label(f"Turn {s['turn']} · {who(s['by'])}: “{s['text']}”")
                    if s["status"] == "pending":
                        mate = next(c for c in colors if c != s["by"])
                        ui.label(f"Waiting for {name(mate)}'s next decision").classes("cv-muted")
                    else:
                        tone = {"adopted": "adopted", "partly adopted": "partly"}.get(s["status"], "declined")
                        reply = f": “{s['reply']}”" if s["reply"] else ""
                        ui.label(f"{name(s['answered_by'])} {s['status']} it on turn {s['answered_turn']}{reply}") \
                            .classes(f"cv-answer-{tone}")
        if history:
            label = f"History · {len(history)} change" + ("s" if len(history) != 1 else "")
            with ui.expansion(label, value=local["history_open"].get(key, False),
                              on_value_change=lambda e: local["history_open"].__setitem__(key, e.value)) \
                    .props("dense").classes("w-full cv-small"):
                for n in range(len(history), max(0, len(history) - 30), -1):
                    entry, before = history[n - 1], history[n - 2]["fields"] if n > 1 else {}
                    ui.label(f"#{n} · {who(entry['by'])} · turn {entry['turn']}"
                             + (" · in the chat" if entry.get("via") == "chat" else "")).classes("cv-small font-bold mt-1")
                    for k in entry["changed"]:
                        ui.label(f"{field_name(k)}: {entry['fields'][k] or '(cleared)'}").classes("cv-small")
                        if before.get(k):
                            ui.label(f"was: {before[k]}").classes("cv-was")

    def plan_editor(editing):
        """The fields a person can rewrite: all of a free-text plan; of a structured one, the team parts and
        their own part (their partner's part shows above)."""
        drafts, mine = editing["drafts"], f":{editing['person'].value}"
        for k in [k for k in drafts if ":" not in k or k.endswith(mine)]:
            ui.textarea(field_name(k), value=drafts[k],
                        on_change=lambda e, k=k: drafts.__setitem__(k, e.value or "")) \
                .props("outlined dense autogrow maxlength=400").classes("w-full")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=cancel_edit).props("flat dense no-caps color=grey")
            ui.button("Save plan", on_click=save_edit).props("unelevated dense no-caps color=amber-8")

    def suggestion_form(suggesting, mate):
        ui.textarea(f"Your suggestion for {name(mate)}", value=suggesting["text"],
                    on_change=lambda e: suggesting.__setitem__("text", e.value or "")) \
            .props("outlined dense autogrow maxlength=400").classes("w-full")
        ui.label(f"{name(mate)} answers it at its next decision, and changes the plan if it agrees.").classes("cv-muted")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=cancel_suggestion).props("flat dense no-caps color=grey")
            ui.button("Send suggestion", on_click=send_suggestion).props("unelevated dense no-caps color=amber-8")

    @ui.refreshable
    def plan_panel():
        for colors, saved in table.team_plans():
            person = next((c for c in colors if c in table.people), None)
            mate = partner_llm(colors, person) if person is not None else None
            editing = local["editing"] is not None and local["editing"]["saved"] is saved
            suggesting = local["suggesting"] is not None and local["suggesting"]["saved"] is saved
            with ui.element("div").classes("cv-card cv-plan"):
                with ui.row().classes("w-full items-center justify-between no-wrap"):
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.label("TEAM PLAN").classes("cv-section")
                        for c in colors:
                            dot(c)
                            ui.label(who(c)).classes("cv-small")
                    if person is not None and chatting_with(mate):
                        ui.label(f"{name(mate)} updates it from your chat").classes("cv-muted")
                    elif person is not None and mate is not None and not suggesting:
                        ui.button("Suggest a change", icon="lightbulb",
                                  on_click=lambda saved=saved, person=person: start_suggestion(saved, person)) \
                            .props("flat dense no-caps size=sm color=amber")
                    elif person is not None and mate is None and not editing:
                        ui.button("Edit", icon="edit", on_click=lambda saved=saved, person=person: start_edit(saved, person)) \
                            .props("flat dense no-caps size=sm color=amber")
                plan_body(saved, colors)
                if editing:
                    plan_editor(local["editing"])
                if suggesting:
                    suggestion_form(local["suggesting"], mate)

    # ---- the chat with a partner (table.chat) ----
    def partner_name(chat) -> str:
        return name(chat.mate) if chat.mate is not None else "Your coach"

    async def send(text: str | None = None):
        chat, parts = table.chat, local["chat_ui"]
        if chat is None or parts is None:
            return
        text = (text if text is not None else parts["box"].value or "").strip()
        if not text:
            return
        if chat.thinking:
            ui.notify(f"{partner_name(chat)} is still answering.", type="info")
            return
        parts["box"].value = ""
        await chat.ask(text)

    async def confirm(pid: int):
        if table.chat is None:
            return
        result = await table.chat.confirm(pid)
        if not result.startswith("Played") or ";" in result:
            ui.notify(result, type="warning")
        update()

    def reject(pid: int):
        if table.chat is not None:
            table.chat.reject(pid)
        update()

    def set_check_ins(value: bool):
        table.check_ins = value
        if table.chat is not None:
            table.chat.check_ins = value

    def proposal_status(box, p):
        box.clear()
        with box:
            if p.status == "pending":
                ui.button("Confirm", icon="check", on_click=lambda: confirm(p.id)).props("unelevated dense color=green-8")
                ui.button("Reject", icon="close", on_click=lambda: reject(p.id)).props("outline dense color=grey-4")
                ui.label("Nothing is played until you confirm.").classes("cv-muted")
            else:
                ui.label(PROPOSAL_STATUS.get(p.status, p.result)).classes("cv-small")

    def render_entry(entry: dict, chat, parts: dict):
        role, person, mate = entry["role"], chat.person, chat.mate
        if role == "you":
            with ui.column().classes("cv-you gap-0 items-end"):
                chip(person, f"You ({name(person)})")
                ui.label(entry["text"]).classes("cv-you-text")
            return
        if role == "system":
            ui.label(entry["text"]).classes("cv-system")
            return
        if role == "mate":  # the teammate's own decision at its seat, outside the chat
            with ui.row().classes("cv-mate-line items-center gap-2 no-wrap"):
                dot(mate)
                ui.label(entry["text"]).tooltip(f"{name(mate)} played this at its own seat")
            return
        with ui.element("div").classes("cv-partner"):
            with ui.row().classes("items-center gap-2 no-wrap"):
                if mate is not None:
                    chip(mate, f"{name(mate)} · your partner")
                else:
                    ui.label("Coach").classes("font-bold text-cyan-300")
                if entry.get("auto"):
                    ui.label("check-in").classes("cv-share")
                if entry.get("plan_changed"):
                    ui.label("plan updated").classes("cv-tag")
                ui.label(f"turn {entry['turn']}").classes("cv-muted")
            ui.markdown(entry["text"])  # sanitized: model text
            if entry.get("ask_share") and mate is not None:
                button = ui.button(f"Let {name(mate)} see my cards", icon="visibility",
                                   on_click=lambda: set_sharing(share_hand=True)) \
                    .props("outline dense no-caps size=sm color=amber-4") \
                    .tooltip(f"Turns on \"{name(mate)} sees my cards\": it can then set up moves for you to confirm")
                button.set_visibility(chat.agent.advises_only)
                parts["share_buttons"].append(button)
            if entry.get("marks"):
                ui.label("Marked on the board").classes("cv-onboard")
            if entry.get("error"):
                ui.label(entry["error"]).classes("cv-warn")
            tools = [t.removeprefix("analyze_") for t in entry.get("tools", [])]
            usage = entry.get("usage") or {}
            ui.label(" · ".join(filter(None, [
                ", ".join(tools) if tools else "no tools",
                f"{entry.get('seconds', 0)}s",
                f"{int(usage.get('input_tokens', 0)):,} in / {int(usage.get('output_tokens', 0)):,} out tokens"
                if usage.get("calls") else "",
            ]))).classes("cv-muted")
        p = entry.get("proposal")
        if p:
            with ui.element("div").classes("cv-proposal"):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.label(f"PROPOSED MOVES #{p.id}").classes("cv-section").style("color:#a3e635")
                    chip(person, f"For your seat ({name(person)})")
                    ui.label("needs your Confirm").classes("cv-muted")
                if p.summary:
                    ui.label(p.summary).classes("cv-small")
                for i, (aid, line) in enumerate(zip(p.steps, p.lines), 1):
                    ui.html(f"<span class='cv-pstep'>{i}. <b>{aid}</b></span>", sanitize=True)
                    ui.label(line).classes("cv-muted").style("margin:-2px 0 2px 18px")
                ui.label("Drawn on the board as numbered pieces in your color.").classes("cv-onboard")
                box = ui.row().classes("items-center gap-2 mt-1")
                proposal_status(box, p)
                parts["cards"][p.id] = (box, p, p.status)

    def set_sharing(share_hand=None, see_partner_hand=None):
        """The chat's switches: what the person and their LLM teammate see of each other's cards."""
        chat = table.chat
        if chat is None or chat.mate is None:
            return
        agent = chat.agent
        if share_hand in (None, agent.sees_person_hand) and see_partner_hand in (None, agent.person_sees_partner):
            return  # e.g. another tab's change, drawn here
        table.set_hand_sharing(share_hand, see_partner_hand)
        update()

    def change_plan():
        parts = local["chat_ui"]
        if parts is not None:
            parts["box"].value = CHANGE_PLAN
            parts["box"].run_method("focus")

    def headline_card(chat):
        """The plan's headline at the top of the chat; open it for the whole plan, then ask about it or change it."""
        with ui.expansion(value=local["headline_open"],
                          on_value_change=lambda e: local.__setitem__("headline_open", e.value)) \
                .props("dense").classes("cv-headline") as card:
            with card.add_slot("header"):
                with ui.row().classes("items-center gap-2 no-wrap w-full"):
                    ui.icon("flag", color="amber-4").classes("text-lg")
                    with ui.column().classes("gap-0"):
                        ui.label("TEAM PLAN" if chat.mate is not None else "OUR PLAN").classes("cv-field-name")
                        title = ui.row().classes("gap-0")
            body = ui.column().classes("w-full gap-0")
            with ui.row().classes("gap-1 mt-1"):
                ui.button("Ask about the plan", icon="help_outline", on_click=lambda: send(ASK_PLAN)) \
                    .props("outline dense no-caps size=sm color=amber-4")
                ui.button("Change the plan", icon="edit", on_click=change_plan) \
                    .props("outline dense no-caps size=sm color=amber-4") \
                    .tooltip("Tell your partner what to change; it updates the plan if it agrees")
        return title, body

    def draw_plan(parts, fresh: bool):
        text, fields, meta = plan_summary(parts["chat"])
        parts["title"].clear()
        with parts["title"]:
            ui.label(text).classes("cv-headline-text" + (" cv-fresh" if fresh else ""))
        parts["plan"].clear()
        with parts["plan"]:
            if meta:
                ui.label(meta).classes("cv-muted")
            if not fields:
                ui.label("Ask your partner what to aim for, or tell it.").classes("cv-muted")
            for label, value in fields:
                with ui.element("div").classes("cv-field"):
                    ui.label(label).classes("cv-field-name")
                    ui.label(value).classes("cv-field-text")

    def chat_hint(chat) -> str:
        if chat.mate is None:
            return "Ask your coach, or tell it what you want to do…"
        if chat.agent.advises_only:
            return f"Message {name(chat.mate)}: plans, threats, what you're thinking of playing…"
        return f"Message {name(chat.mate)}, or ask it to set up your moves…"

    @ui.refreshable
    def chat_panel():
        chat = table.chat
        local["chat_ui"] = None
        if chat is None:
            return
        mate = chat.mate
        with ui.element("div").classes("cv-card cv-chatcard"):
            with ui.row().classes("w-full items-center justify-between no-wrap"):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.label("CHAT").classes("cv-section")
                    if mate is not None:
                        chip(mate, f"{name(mate)} · your partner")
                    else:
                        ui.label("a coach on your side").classes("cv-small")
                ui.switch("Check-ins", value=chat.check_ins, on_change=lambda e: set_check_ins(e.value)) \
                    .props("dense").tooltip(f"{partner_name(chat)} speaks up at the start of each of your decisions "
                                            "(one model message each)")
            usage = ui.label().classes("cv-muted")
            title, plan = headline_card(chat)
            share = see = None
            if mate is not None:
                with ui.row().classes("w-full items-center gap-x-3 gap-y-0"):
                    share = ui.switch(f"{name(mate)} sees my cards", value=chat.agent.sees_person_hand,
                                      on_change=lambda e: set_sharing(share_hand=bool(e.value))).props("dense") \
                        .tooltip(f"On: {name(mate)} sees your cards and legal moves and can set up moves for your "
                                 "seat (played only when you Confirm). Off: it sees only what every player sees, "
                                 "and advises while you make the moves.")
                    see = ui.switch(f"I see {name(mate)}'s cards", value=chat.agent.person_sees_partner,
                                    on_change=lambda e: set_sharing(see_partner_hand=bool(e.value))).props("dense") \
                        .tooltip(f"Show {name(mate)}'s cards in PLAYERS. {name(mate)} is told whether you see them.")
            with ui.scroll_area().classes("cv-chat") as scroller:
                column = ui.column().classes("w-full gap-2")
            thinking = ui.row().classes("items-center gap-2 no-wrap")
            quick = {}
            with ui.row().classes("gap-1 w-full"):
                for q in QUICK["teammate" if mate is not None else "coach"]:
                    quick[q] = ui.button(q, on_click=lambda q=q: send(q)) \
                        .props("outline dense rounded no-caps size=sm color=cyan-4")
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                box = ui.input(placeholder=chat_hint(chat)).props("outlined dense").classes("grow")
                box.on("keydown.enter", lambda: send())
                ui.button(icon="send", on_click=lambda: send()).props("unelevated color=cyan-8")
        local["chat_ui"] = {"chat": chat, "column": column, "scroller": scroller, "thinking": thinking, "usage": usage,
                            "title": title, "plan": plan, "share": share, "see": see, "quick": quick, "box": box,
                            "rendered": set(), "cards": {}, "share_buttons": [], "thinking_key": None,
                            "plan_key": None, "share_key": None}

    def sync_chat():
        """Draw the chat's new entries, proposal states, thinking line, plan headline and card sharing."""
        parts = local["chat_ui"]
        if (parts["chat"] if parts else None) is not table.chat:  # a new game: a new chat, or none
            chat_panel.refresh()
            parts = local["chat_ui"]
        if parts is None:
            return
        chat = parts["chat"]
        agent = chat.agent
        new = False
        for entry in list(chat.feed):
            if entry["id"] not in parts["rendered"]:
                with parts["column"]:
                    render_entry(entry, chat, parts)
                parts["rendered"].add(entry["id"])
                new = True
        for pid, (box, p, drawn) in list(parts["cards"].items()):
            if p.status != drawn:
                proposal_status(box, p)
                parts["cards"][pid] = (box, p, p.status)
        if new:
            ui.timer(0.15, lambda: parts["scroller"].scroll_to(percent=1.0), once=True)
        thinking = (chat.thinking, tuple(agent.current or ()))
        if thinking != parts["thinking_key"]:
            parts["thinking_key"] = thinking
            parts["thinking"].clear()
            if chat.thinking:
                with parts["thinking"]:
                    ui.spinner("dots", size="1.4rem", color="cyan")
                    steps = ", ".join(t.removeprefix("analyze_") for t in thinking[1])
                    ui.label(f"{partner_name(chat)} is thinking" + (f": {steps}" if steps else "…")).classes("cv-small")
        plan_key = agent.saved.changes if chat.mate is not None else len(agent.plan_log)
        if plan_key != parts["plan_key"]:
            draw_plan(parts, fresh=parts["plan_key"] is not None)
            parts["plan_key"] = plan_key
        share_key = (agent.sees_person_hand, agent.person_sees_partner)
        if share_key != parts["share_key"]:
            parts["share_key"] = share_key
            if parts["share"] is not None:  # another tab, or Setup, may have changed it
                parts["share"].value, parts["see"].value = share_key
            setup = parts["quick"].get("Set up my moves for this turn")
            if setup is not None:
                setup.set_visibility(not agent.advises_only)
            for button in parts["share_buttons"]:
                button.set_visibility(agent.advises_only)
            parts["box"].props["placeholder"] = chat_hint(chat)
            parts["box"].update()
        u = agent.meter
        parts["usage"].set_text(f"{agent.model} · {u.calls} calls · {u.input_tokens + u.output_tokens:,} tokens")

    # ---- panels ----
    @ui.refreshable
    def players_panel():
        state = table.view.state
        road_holder = get_longest_road_color(state)
        army_holder, _ = get_largest_army(state)
        to_move = None if table.finished else state.current_color()
        colors = list(state.colors)

        def player_row(color):
            key, ps = player_key(state, color), state.player_state
            # a person always sees their own cards, and their teammate's if that's switched on
            shown = local["reveal"] or color in table.people or table.shown_partner(color)
            chat = table.chat
            mate = chat.mate if chat is not None else None
            vp = get_actual_victory_points(state, color) if shown else get_visible_victory_points(state, color)
            with ui.element("div").classes("cv-player w-full" + (" cv-current" if color == to_move else "")):
                with ui.row().classes("w-full items-center justify-between no-wrap"):
                    with ui.row().classes("items-center gap-x-2 gap-y-0"):
                        dot(color)
                        ui.label(name(color)).classes("font-bold")
                        ui.label(table.labels[color]).classes("cv-muted")
                        if mate is not None and color == chat.person:
                            if chat.agent.sees_person_hand:
                                ui.label(f"{name(mate)} sees your cards").classes("cv-share") \
                                    .tooltip(f"{name(mate)} sees your cards and legal moves, to plan with you and "
                                             "set up moves for your seat. Switch it off in the chat.")
                            else:
                                ui.label(f"cards hidden from {name(mate)}").classes("cv-hidden-tag") \
                                    .tooltip(f"{name(mate)} sees only what every player sees, so it advises while "
                                             "you make the moves. Switch it on in the chat.")
                        if mate is not None and color == mate and table.shown_partner(color):
                            ui.label("you see its cards").classes("cv-share")
                    ui.label(f"{vp} VP").classes("cv-vp")
                with ui.row().classes("items-center gap-1 cv-small"):
                    if shown:
                        for r in RESOURCES:
                            n = ps[f"{key}_{r}_IN_HAND"]
                            resource_card(r, str(n), dim=not n)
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
                if shown and devs:
                    ui.label("Development cards: " + ", ".join(devs)).classes("cv-muted")

        with ui.element("div").classes("cv-card"):
            ui.label("PLAYERS").classes("cv-section")
            if not table.teams:
                for color in colors:
                    player_row(color)
                return
            for t in (0, 1):
                pair = table.team(colors[t])
                with ui.element("div").classes(f"cv-team cv-team-{t}"):
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.label(f"TEAM {t + 1}").classes("cv-team-title")
                        ui.label(f"{name(pair[0])} + {name(pair[1])} · play "
                                 f"{' & '.join(ORDINALS[colors.index(c)] for c in pair)}").classes("cv-small") \
                            .tooltip("Partners sit across the table, so the turns alternate between the teams.")
                        if any(c in table.people for c in pair):
                            ui.label("your team").classes("cv-tag")
                    for color in pair:
                        player_row(color)

    @ui.refreshable
    def agents_panel():
        for color, player in table.llm.items():
            usage = player.meter.snapshot()
            with ui.element("div").classes("cv-card"):
                with ui.row().classes("w-full items-center justify-between no-wrap"):
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        dot(color)
                        ui.label(f"{name(color)} · {table.labels[color]}").classes("font-bold")
                    ui.label(player.model).classes("cv-muted")
                ui.label(f"{usage['calls']} model calls · {usage['input_tokens']:,} tokens in, "
                         f"{usage['output_tokens']:,} out · {player.stats['fallbacks']} fallbacks").classes("cv-muted")
                current = player.current
                if current is not None:
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.spinner("dots", size="1.4rem", color="amber")
                        ui.label(f"Thinking about the {current['point'][0].replace('_', ' ')} decision, "
                                 f"{time.time() - current['started']:.0f}s").classes("cv-small")
                    for step_ in list(current["steps"]):
                        ui.label("· " + step_text(step_)).classes("cv-muted")
                elif player.trace:
                    last = player.trace[-1]
                    plan = last.get("plan") or []
                    remaining = len(player.queue) if player.point == tuple(last["point"]) else 0
                    with ui.row().classes("items-center gap-2"):
                        ui.label(f"Last decision: {last['point'][0].replace('_', ' ')}, {last['seconds']}s") \
                            .classes("cv-small")
                        if player.shares_plan and last.get("plan_change"):
                            ui.label("rewrote the team plan").classes("cv-tag")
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
                if memory and not player.shares_plan:  # a team plan has its own card
                    with ui.element("div").classes("cv-memory w-full"):
                        for k, v in memory.items():
                            ui.label(f"{k.replace('_', ' ').capitalize()}: {v}")

    @ui.refreshable
    def log_panel():
        state = table.view.state
        land_tiles = state.board.map.land_tiles
        viewer = next(iter(table.people)) if len(table.people) == 1 else None  # "you" in the log
        lines = []
        for record in reversed(state.action_records):
            text = event_text(record, land_tiles, viewer=viewer, reveal=local["reveal"], colors=state.colors)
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

    with ui.element("div").classes("cv-layout") as layout:
        with ui.column().classes("w-full gap-3"):  # left: the players, your moves, the plans, the log
            players_panel()
            move_panel()
            plan_panel()
            agents_panel()
            log_panel()
        with ui.column().classes("w-full gap-1"):
            board = ui.html("", sanitize=False).classes("cv-board w-full")  # our own SVG of game data; no model text
            legend = ui.label().classes("cv-legend w-full")
        with ui.column().classes("w-full gap-3 cv-side") as side:  # right: the chat, always in view
            chat_panel()

    def update():
        thinking = any(p.current is not None for p in table.llm.values())
        chat = table.chat
        if (chat is not None) != ("cv-with-chat" in layout.classes):
            layout.classes(add="cv-with-chat") if chat is not None else layout.classes(remove="cv-with-chat")
            side.set_visibility(chat is not None)
        executing = chat is not None and chat.executing
        board_key = (table.version, local["ids"], id(chat), chat.feed_version if chat else 0, executing)
        if board_key != local["board_key"]:
            local["board_key"] = board_key
            choices = None
            if table.waiting_for_person() and not executing:
                color = table.person_to_move()
                partner = table.people[color].partner
                choices = {aid: describe(table.view, color, action, partner)
                           for aid, action in table.person_choices().items()}
            marks = chat_marks(chat)
            board.content = render_board(table.view, highlight=table.last_action, show_ids=local["ids"],
                                         choices=choices, marks=marks, me=chat.person if chat else None,
                                         mate=chat.mate if chat else None)
            text = legend_text(chat, marks) if chat else ""
            legend.set_text(text)
            legend.set_visibility(bool(text))
        if (table.version, executing) != local["move_key"]:
            local["move_key"] = (table.version, executing)
            move_panel.refresh()
        if table.version != local["version"]:
            local["version"] = table.version
            players_panel.refresh()
            log_panel.refresh()
            agents_panel.refresh()
            local["thinking_drawn"] = time.time()
        elif thinking and time.time() - local["thinking_drawn"] > 1:
            agents_panel.refresh()  # the elapsed time and the analyses as they happen
            local["thinking_drawn"] = time.time()
        sync_chat()
        plans = plan_state()
        if table.generation != local["generation"]:  # a new game: new plans, and any edit in progress is dropped
            local.update(generation=table.generation, plans=plans, drawn={}, editing=None, suggesting=None,
                         history_open={})
            plan_panel.refresh()
        elif plans != local["plans"]:
            for colors, saved in table.team_plans():  # tell a person what their LLM partner did
                before, now = local["plans"].get(id(saved)), plans[id(saved)]
                if before is None or not any(c in table.people for c in colors):
                    continue
                if now[0] > before[0] and saved.by not in table.people:
                    ui.notify(f"{name(saved.by)} updated the team plan", position="top-right")
                answered = {i for i, status in now[1] if status != "pending"} - \
                    {i for i, status in before[1] if status != "pending"}
                for s in [s for s in saved.suggestions if s["id"] in answered]:
                    ui.notify(f"{name(s['answered_by'])} {s['status']} your suggestion"
                              + (f": {s['reply']}" if s["reply"] else ""), position="top-right", multi_line=True)
            local["plans"] = plans
            plan_body.refresh()  # the plan, live; an edit in progress stays as it is
        if table.error:
            status.set_text(f"Stopped: {table.error}")
            status.classes(replace="cv-error")
        else:
            status.set_text(status_text())
            status.classes(replace="cv-status")
        play_button.set_text("Pause" if table.running else "Play")
        play_button.set_icon("pause" if table.running else "play_arrow")
        play_button.set_enabled(not table.finished and not table.error)
        step_button.set_enabled(not table.running and not table.busy and not table.finished and not table.error
                                and not table.waiting_for_person())
        api_note.set_visibility(table.uses_api())

    update()
    ui.timer(0.3, update)


# ---- the password page ----
# Set CATAN_PASSWORD (on a host, as a secret) and the page asks for it before showing the game. Hosted, everyone
# with the link shares the one table, and its LLM seats spend the OpenAI key, so serving beyond this computer
# needs a password unless --no-password says otherwise.
PASSWORD_ENV = "CATAN_PASSWORD"
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def signed_in_as(password: str) -> str:
    """What a signed-in browser keeps: a hash of the password, so changing the password signs everyone out."""
    return hashlib.sha256(password.encode()).hexdigest()


def gated(root):
    """`root` behind the password page when CATAN_PASSWORD is set, else `root` itself. A browser that enters the
    password sees the game from then on (app.storage.user, signed with the storage secret); a wrong one waits a
    second before it can try again, which slows guessing."""
    def page() -> None:
        password = os.environ.get(PASSWORD_ENV, "")
        if not password or app.storage.user.get("signed_in") == signed_in_as(password):
            root()
            return
        ui.page_title("Catan viewer")
        with ui.column().classes("absolute-center items-center gap-3"):
            ui.label("Catan viewer").classes("text-2xl font-bold")
            box = ui.input("Password", password=True, password_toggle_button=True) \
                .props("outlined autofocus").classes("w-72")
            wrong = ui.label().classes("text-red-400")

            async def enter() -> None:
                if hmac.compare_digest((box.value or "").encode(), password.encode()):
                    app.storage.user["signed_in"] = signed_in_as(password)
                    ui.navigate.reload()
                    return
                box.value = ""
                await asyncio.sleep(1)
                wrong.text = "Wrong password."

            box.on("keydown.enter", enter)
            ui.button("Enter", on_click=enter).classes("w-72")
    return page


def require_password(host: str, open_without_password: bool = False) -> None:
    """Stop before serving beyond this computer without a password, unless asked to."""
    if host not in LOCAL_HOSTS and not os.environ.get(PASSWORD_ENV) and not open_without_password:
        raise SystemExit(f"Set {PASSWORD_ENV} to serve on {host}: anyone who can reach the page shares this game, "
                         "and its LLM seats spend the OpenAI key. (--no-password serves it without one.)")


def run(host: str = "127.0.0.1", port: int = 8502, show: bool = False, open_without_password: bool = False) -> None:
    require_password(host, open_without_password)
    # STORAGE_SECRET signs the browser's sign-in; without it, a new one each start (everyone signs in again).
    ui.run(gated(main), title="Catan viewer", dark=True, favicon="🎲", host=host, port=port, reload=False, show=show,
           storage_secret=os.environ.get("STORAGE_SECRET") or secrets.token_urlsafe(32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch Catan games live in the browser, or play in them.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8502)
    parser.add_argument("--open", action="store_true", help="open a browser tab")
    parser.add_argument("--no-password", action="store_true",
                        help=f"serve beyond this computer without {PASSWORD_ENV} (anyone with the link can play)")
    args = parser.parse_args()
    run(args.host, args.port, args.open, args.no_password)
