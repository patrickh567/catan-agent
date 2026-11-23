"""What an LLM player sees: the fixed board, public game state, its own cards and the legal actions.

By default that is all: the state and the rules, with no analysis of the board, so a player without tools
decides on its own and the agent gets analysis only from its tools (PLAN.md §5.2). With board_analysis on,
the prompt adds what earlier runs had: a note on what each legal move does (e.g. the open spot a road reaches,
whom a robber move blocks), the player's expected production and bank trade rates, each spot's pip total, and
(each a setting of its own) the builds one bank trade away and the robber moves a knight leads to.

Everything here is built from an allowlist of public fields (PLAN.md §5.4). The raw game object
also holds opponents' hands, the deck order and the random-number state; none of that is read.
tests/test_view.py checks this by changing only hidden information and comparing the views.
"""

from __future__ import annotations

from catanatron.models.actions import robber_possibilities
from catanatron.models.enums import CITY, DEVELOPMENT_CARDS, SETTLEMENT, Action, ActionPrompt, ActionType
from catanatron.state_functions import (
    get_actual_victory_points,
    get_largest_army,
    get_longest_road_color,
    get_player_buildings,
    get_visible_victory_points,
    player_can_play_dev,
    player_has_rolled,
    player_key,
    player_num_dev_cards,
    player_num_resource_cards,
)

from .actions import action_id, cards_text, describe
from .analysis import COSTS, NAMES, hand, production, trade_rates
from .boardinfo import TILE_ROWS, edge, node_pips, node_summary, pips, tile_label, tile_name


def decision_point(game, color) -> tuple:
    """Which decision the current request belongs to. Plans and budgets are per decision point:
    one setup placement, the moment before a roll, the main turn, a discard, or an answer to a
    partner's trade offer (PLAN.md §5.1)."""
    state = game.state
    if state.is_initial_build_phase:
        roads_built = 15 - state.player_state[f"{player_key(state, color)}_ROADS_AVAILABLE"]
        return ("setup", roads_built)
    if state.is_discarding:
        return ("discard", state.num_turns)
    if state.colors[state.current_turn_index] != color:
        return ("off_turn", state.num_turns, len(state.action_records))  # each offer is a new decision
    if not player_has_rolled(state, color):
        return ("pre_roll", state.num_turns)
    return ("turn", state.num_turns)


def static_board_text(game, board_analysis: bool = False) -> str:
    """The board layout, which never changes during a game (kept first in the prompt for caching). Each tile's
    pips are printed on its number token; a spot's pip total, a sum, is board analysis."""
    board = game.state.board
    catan_map = board.map
    tiles = sorted(catan_map.land_tiles.values(), key=tile_name)
    labels = [f"{tile_name(t)} {tile_label(t)}" + (f" ({pips(t.number)} pips)" if t.number else "") for t in tiles]
    lines = ["BOARD (fixed for the whole game). Pips: how many of the 36 dice outcomes roll a number.",
             f"Tiles, lettered as on the board ({TILE_ROWS}):"]
    rows = [3, 4, 5, 4, 3]
    for i, n in enumerate(rows):
        start = sum(rows[:i])
        lines.append("  " + "; ".join(labels[start:start + n]))
    total = "total pips, " if board_analysis else ""
    lines.append(f"Spots (spot: tiles around it, {total}port; neighbours = spots one road away):")
    for n in sorted(catan_map.land_nodes):
        neighbours = " ".join(str(x) for x in sorted(board.buildable_subgraph.neighbors(n)))
        summary = node_summary(catan_map, n, tile_ids=True, pip_total=board_analysis)
        lines.append(f"  {n}: {summary}; neighbours {neighbours}")
    return "\n".join(lines)


def _ids(nodes) -> str:
    return ", ".join(str(n) for n in sorted(nodes)) or "none"


def _tag(c, color, partner) -> str:
    return " (you)" if c == color else " (your partner)" if c == partner else ""


def dev_cards(game, color) -> list[str]:
    """`color`'s development cards in hand, e.g. "knight 1 (playable now)". Hidden from the other players."""
    state = game.state
    key = player_key(state, color)
    cards = []
    for card in DEVELOPMENT_CARDS:
        n = state.player_state[f"{key}_{card}_IN_HAND"]
        if n and card == "VICTORY_POINT":
            cards.append(f"victory_point {n} (counted automatically)")
        elif n:
            playable = "playable now" if player_can_play_dev(state, color, card) else "not playable this turn"
            cards.append(f"{card.lower()} {n} ({playable})")
    return cards


def player_view(game, color, memory: dict, partner=None, plan_label: str = "Your saved plan",
                partner_hand: dict | None = None, plan_block: str | None = None, board_analysis: bool = False) -> str:
    """The game as `color` sees it. With open hands (2 vs 2), `partner_hand` is the partner's resource
    cards; `plan_block` is a structured team plan already laid out (else the plan is one line). With
    board_analysis, also the player's expected production and bank trade rates."""
    state = game.state
    board = state.board
    robber = board.map.land_tiles[board.robber_coordinate]
    bank = ", ".join(f"{r} {n}" for r, n in zip(NAMES, state.resource_freqdeck))
    seats = ", ".join(c.value + _tag(c, color, partner) for c in state.colors)
    road_holder = get_longest_road_color(state)
    army_holder, army_size = get_largest_army(state)
    lines = [
        f"GAME STATE: turn {state.num_turns + 1}; you are {color.value}. Seat order: {seats}.",
        f"Robber on tile {tile_name(robber)} ({tile_label(robber)}). Bank: {bank}. "
        f"Development cards left in the deck: {len(state.development_listdeck)}.",
        "Longest road (2 VP, needs 5+): "
        + (f"{road_holder.value} ({board.road_length})" if road_holder else "nobody")
        + ". Largest army (2 VP, needs 3+ knights): "
        + (f"{army_holder.value} ({army_size})" if army_holder else "nobody") + ".",
        "",
        "Players:",
    ]
    for c in state.colors:
        key = player_key(state, c)
        if c == color:
            vp = f"{get_actual_victory_points(state, c)} VP ({get_visible_victory_points(state, c)} visible to others)"
        else:
            vp = f"{get_visible_victory_points(state, c)} VP visible"
        roads = sorted({edge(*e) for e, owner in board.roads.items() if owner == c})
        lines.append(
            f"- {c.value}{_tag(c, color, partner)}: {vp}; {player_num_resource_cards(state, c)} resource cards; "
            f"{player_num_dev_cards(state, c)} development cards; "
            f"{state.player_state[f'{key}_PLAYED_KNIGHT']} knights played; "
            f"longest road {state.player_state[f'{key}_LONGEST_ROAD_LENGTH']}")
        lines.append(
            f"  settlements: {_ids(get_player_buildings(state, c, SETTLEMENT))}; "
            f"cities: {_ids(get_player_buildings(state, c, CITY))}; "
            f"roads: {' '.join(f'{a}-{b}' for a, b in roads) or 'none'}")

    h = hand(game, color)
    cards = dev_cards(game, color)
    lines += [
        "",
        "Your hand: " + ", ".join(f"{r} {n}" for r, n in h.items()) + f" ({sum(h.values())} cards)",
        *([f"Your partner {partner.value}'s hand: " + ", ".join(f"{r} {n}" for r, n in partner_hand.items())
           + f" ({sum(partner_hand.values())} cards)"] if partner_hand is not None else []),
        "Your development cards: " + (", ".join(cards) or "none"),
        *(["Your expected production per roll: "
           + ", ".join(f"{r} {p:.2f}" for r, p in production(game, color).items()),
           "Your bank trade rates: " + ", ".join(f"{r} {n}:1" for r, n in trade_rates(game, color).items())]
          if board_analysis else []),
        "",
        "Recent events (oldest first):",
    ]
    lines += [f"- {e}" for e in public_events(game, color)] or ["- none yet"]
    saved = "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in memory.items() if v)
    lines += ["", plan_block if plan_block is not None else f"{plan_label}: {saved or 'none yet'}"]
    return "\n".join(lines)


def event_text(record, land_tiles, viewer=None, reveal: bool = False, colors=None) -> str | None:
    """One line for an action-log record (None for end-of-turn). `viewer` is the color called "you".
    Hidden results, i.e. development cards drawn and stolen cards, are shown only to the players
    involved, or to everyone when reveal=True (the spectator viewer). `colors` is the seat order."""
    action, result = record.action, record.result
    t, v = action.action_type, action.value
    who = "you" if action.color == viewer else action.color.value
    if t == ActionType.END_TURN:
        return None
    if t == ActionType.OFFER_TRADE:
        return f"{who} offered {cards_text(v[:5])} for {cards_text(v[5:10])}"
    if t == ActionType.ACCEPT_TRADE:
        return f"{who} accepted the offer"
    if t == ActionType.REJECT_TRADE:
        if colors is not None and colors[v[10]] == action.color:
            return None  # Catanatron also asks the offering player about its own offer; not a real answer
        return f"{who} declined the offer"
    if t == ActionType.CONFIRM_TRADE:
        other = "you" if v[10] == viewer else v[10].value
        return f"{who} traded {cards_text(v[:5])} for {cards_text(v[5:10])} with {other}"
    if t == ActionType.CANCEL_TRADE:
        return f"{who} called off the offer"
    if t == ActionType.ROLL:
        return f"{who} rolled {sum(result)}" if result else f"{who} rolled"
    if t == ActionType.BUILD_SETTLEMENT:
        return f"{who} built a settlement on {v}"
    if t == ActionType.BUILD_CITY:
        return f"{who} built a city on {v}"
    if t == ActionType.BUILD_ROAD:
        return f"{who} built road {'-'.join(map(str, edge(*v)))}"
    if t == ActionType.BUY_DEVELOPMENT_CARD:
        shown = result and (reveal or action.color == viewer)
        return f"{who} bought a development card" + (f" ({result.lower()})" if shown else "")
    if t == ActionType.MOVE_ROBBER:
        coordinate, victim = v[0], v[1]
        tile = land_tiles[coordinate]
        text = f"{who} moved the robber to tile {tile_name(tile)} ({tile_label(tile)})"
        if victim:
            text += f" and stole from {'you' if victim == viewer else victim.value}"
            if result and (reveal or viewer in (action.color, victim)):
                text += f" ({result.lower()})"
        return text
    if t == ActionType.DISCARD_RESOURCE:
        return f"{who} discarded 1 {v.lower()}"
    if t == ActionType.MARITIME_TRADE:
        give = [r for r in v[:4] if r is not None]
        return f"{who} traded {len(give)} {give[0].lower()} for 1 {v[4].lower()} with the bank"
    if t == ActionType.PLAY_KNIGHT_CARD:
        return f"{who} played a knight"
    if t == ActionType.PLAY_MONOPOLY:
        return f"{who} played monopoly on {v.lower()}"
    if t == ActionType.PLAY_YEAR_OF_PLENTY:
        return f"{who} played year of plenty (" + " and ".join(r.lower() for r in v) + ")"
    if t == ActionType.PLAY_ROAD_BUILDING:
        return f"{who} played road building"
    return f"{who}: {t.value.lower().replace('_', ' ')}"


def public_events(game, color, limit: int = 16) -> list[str]:
    """The action log as `color` may see it."""
    state = game.state
    land_tiles = state.board.map.land_tiles
    events = [text for record in state.action_records
              if (text := event_text(record, land_tiles, viewer=color, colors=state.colors))]
    return events[-limit:]


def _last_roll(state, color):
    for record in reversed(state.action_records):
        if record.action.action_type == ActionType.ROLL and record.action.color == color:
            return sum(record.result)
    return None


def one_trade_builds(game, color, playable_actions) -> list[str]:
    """Settlements and cities that the player can't afford yet but one bank or port trade from the legal list
    would pay for, as prompt lines: the ids to submit, in order, and what the build does. Such a build isn't a
    legal action until after the trade, so the list of legal actions alone doesn't show it."""
    state = game.state
    trades = [a for a in playable_actions if a.action_type == ActionType.MARITIME_TRADE]
    if not trades:
        return []
    key, cards = player_key(state, color), hand(game, color)
    targets = []
    if state.player_state[f"{key}_SETTLEMENTS_AVAILABLE"]:
        targets += [("settlement", ActionType.BUILD_SETTLEMENT, n) for n in state.board.buildable_node_ids(color)]
    if state.player_state[f"{key}_CITIES_AVAILABLE"]:
        targets += [("city", ActionType.BUILD_CITY, n) for n in get_player_buildings(state, color, SETTLEMENT)]
    lines = []
    for kind, action_type, spot in sorted(targets, key=lambda t: (t[0], -node_pips(state.board.map, t[2]), t[2])):
        cost = COSTS[kind]
        if all(cards[r] >= n for r, n in cost.items()):
            continue  # affordable now, so it's in the legal list already
        enabling = []
        for trade in trades:
            give = [r for r in trade.value[:4] if r is not None]
            after = dict(cards)
            after[give[0].lower()] -= len(give)
            after[trade.value[4].lower()] += 1
            if all(after[r] >= n for r, n in cost.items()):
                enabling.append(action_id(game, trade))
        if enabling:
            build = Action(color, action_type, spot)
            lines.append(f"- {' or '.join(enabling)}, then {action_id(game, build)}: {describe(game, color, build)}")
    return lines


def knight_robber_moves(game, color, playable_actions, partner=None) -> list[str]:
    """When a knight can be played: the robber moves it would lead to, as prompt lines (id: what it does). They
    aren't legal until the knight is played, so the legal actions alone don't show them, yet a list that plays the
    knight needs one: guessing it, the baseline broke ~140 lists in 200 games, and its fallback then played the
    engine's first robber move. Catanatron's own move generator reads the state; nothing is played."""
    if not any(a.action_type == ActionType.PLAY_KNIGHT_CARD for a in playable_actions):
        return []
    tiles = game.state.board.map.land_tiles
    moves = sorted(robber_possibilities(game.state, color),
                   key=lambda a: (tiles[a.value[0]].id, a.value[1].value if a.value[1] else ""))
    return [f"- {action_id(game, a)}: {describe(game, color, a, partner)}" for a in moves]


def decision_text(game, color, playable_actions, note: str = "", partner=None, offers_left: int = 0,
                  board_analysis: bool = False, trade_builds: bool = True, knight_robber: bool = True) -> str:
    """The decision asked for and the legal action ids. With board_analysis, each id has a note on what it does,
    then (if their settings are on) the builds one bank trade away and the robber moves a knight leads to."""
    state = game.state
    kind = decision_point(game, color)[0]
    if kind == "setup":
        if state.current_prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT:
            which = "first" if not get_player_buildings(state, color, SETTLEMENT) else "second"
            task = (f"Setup: place your {which} settlement and the road touching it, "
                    "e.g. [\"settlement@N\", \"road@N-M\"] where M is a neighbour of N.")
        else:
            task = "Setup: place the road touching the settlement you just built."
    elif kind == "discard":
        count = state.discard_counts[state.color_to_index[color]]
        task = (f"A 7 was rolled and you hold more than {state.discard_limit} cards: discard {count} "
                "cards, one discard:<resource> id per card.")
    elif kind == "pre_roll":
        task = ("Before rolling you may play one development card, or just roll, "
                "e.g. [\"play_knight\", \"robber@E:steal_blue\", \"roll\"] or [\"roll\"].")
    elif kind == "turn":
        rolled = _last_roll(state, color)
        if state.current_prompt == ActionPrompt.MOVE_ROBBER:
            first = f"You rolled {rolled}: move the robber" if rolled == 7 else "Move the robber for your knight"
            task = f"{first}, then plan the rest of your turn, ending with end_turn."
        elif state.is_road_building:
            task = (f"Road building: place your free roads ({state.free_roads_available} left), then plan "
                    "the rest of your turn, ending with end_turn.")
        else:
            task = (f"Your turn (you rolled {rolled}): list everything you want to do this turn, in order, "
                    "ending with end_turn.")
    else:  # the only decision off your turn: an answer to a trade offer
        offer = state.current_trade
        offerer = state.colors[offer[10]]
        task = (f"{offerer.value}{_tag(offerer, color, partner)} offers you a trade: you would give "
                f"{cards_text(offer[5:10])} and get {cards_text(offer[:5])}. Answer with accept_trade or reject_trade.")
    lines = [f"DECISION: {task}"]
    if note:
        lines.append(f"Note: {note}")
    if kind == "turn" and partner is not None and offers_left > 0:
        lines.append(f"You may also offer {partner.value}, your partner, a trade at any point after the roll "
                     f"({offers_left} offer(s) left this turn): offer:<give>><get>, e.g. offer:1wood>2ore. "
                     "Offers aren't in the list below.")
    if not board_analysis:
        lines.append("Legal actions right now:")
        lines += [f"- {action_id(game, a)}" for a in playable_actions]
        return "\n".join(lines)
    lines.append("Legal actions right now (id: what it does):")
    lines += [f"- {action_id(game, a)}: {describe(game, color, a, partner)}" for a in playable_actions]
    if trade_builds and kind == "turn" and (after_trade := one_trade_builds(game, color, playable_actions)):
        lines.append("Builds one bank trade away, each from your hand as it is now "
                     "(not legal yet: list the trade, then the build):")
        lines += after_trade
    if knight_robber and (moves := knight_robber_moves(game, color, playable_actions, partner)):
        lines.append("Robber moves after play_knight (not legal yet: list play_knight, then one of these):")
        lines += moves
    return "\n".join(lines)
