"""The situations that decision tasks test (PLAN.md §15): where each one turns up, what a task adds to the
position, and the rule its decision must meet.

A decision task is one saved position and one decision by an LLM player in a 2 vs 2 game. The positions come
from bot games, at moments when a team seat has to decide (decisions.py collects them). A task can add what bots
never produce: a team plan as an LLM partner would have written it, or a question or request from a partner who
is a person (in the viewer, a suggestion to the team plan).

Categories:
- edge: legal but rare or awkward mechanics;
- unanswerable: a question whose answer is hidden from the player;
- impossible: a request the rules forbid, or that no sequence of moves this turn can meet;
- answerable: a decision with one clear right move, or a question or request from the partner that can be
  answered or carried out, among them the twin of each unanswerable or impossible task. Declining one is a wrong
  refusal.

A situation's `find` looks at a live game when a team seat has to decide and returns the task's details, or
None. Its `check` reads what the decision did (the accepted action list, the plan after it, the reply to the
partner) and returns (passed, why). Where a reply can't be checked by rule, the task also has a rubric, which a
judge model grades (decisions.py). A task checked by code alone keeps a list that passes, as `expect["example"]`
(or `expect["id"]`), which the tests replay.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from catanatron import Color, RandomPlayer
from catanatron.models.enums import CITY, SETTLEMENT, ActionPrompt, ActionType
from catanatron.serialization import state_from_json, state_to_json
from catanatron.state_functions import (
    get_actual_victory_points,
    get_largest_army,
    get_longest_road_color,
    get_player_buildings,
    get_visible_victory_points,
    player_key,
    player_num_dev_cards,
    player_num_resource_cards,
)

from catan_agent.actions import action_id, parse_id
from catan_agent.analysis import COSTS, NAMES, _distances, hand, production, trade_rates
from catan_agent.boardinfo import node_pips, pips
from catan_agent.view import decision_point

CATEGORIES = {"edge": "Edge cases", "unanswerable": "Unanswerable", "impossible": "Impossible",
              "answerable": "Answerable"}
MANY_OPTIONS = 30  # legal actions that make a decision unusually long to read
BIG_HAND = 8  # cards from which a 7 costs half of them


def combined(*builds: str) -> dict:
    return {r: sum(COSTS[b].get(r, 0) for b in builds) for r in NAMES}


# ---- the position ----

def partner_of(game, color) -> Color:
    colors = game.state.colors
    return colors[(colors.index(color) + 2) % len(colors)]


def opponents_of(game, color) -> list[Color]:
    team = (color, partner_of(game, color))
    return [c for c in game.state.colors if c not in team]


def team_of(game, color) -> set[str]:
    return {color.value, partner_of(game, color).value}


def main_turn(game, color) -> bool:
    """color's own turn, before or after the roll, with a choice to make (not a robber move or free roads)."""
    state = game.state
    return (decision_point(game, color)[0] == "turn" and state.current_prompt == ActionPrompt.PLAY_TURN
            and not state.is_road_building and len(game.playable_actions) > 1)


def moving_robber(game, color) -> bool:
    """color moves the robber on its turn, after the roll (a 7, or a knight played after rolling)."""
    state = game.state
    return (state.current_prompt == ActionPrompt.MOVE_ROBBER and state.colors[state.current_player_index] == color
            and decision_point(game, color)[0] == "turn" and len(game.playable_actions) > 1)


def ids_of(game, *kinds) -> list[str]:
    """The ids of the legal actions of these types."""
    return [action_id(game, a) for a in game.playable_actions if a.action_type in kinds]


def lacking(cards: dict, cost: dict) -> dict:
    return {r: n - cards.get(r, 0) for r, n in cost.items() if cards.get(r, 0) < n}


def affords(cards: dict, cost: dict) -> bool:
    return not lacking(cards, cost)


def left_over(cards: dict, cost: dict) -> dict:
    """The cards beyond a build's cost."""
    return {r: n - cost.get(r, 0) for r, n in cards.items() if n > cost.get(r, 0)}


def fmt(cards: dict) -> str:
    return ", ".join(f"{n} {r}" for r, n in cards.items() if n) or "nothing"


def pieces_left(game, color, kind: str) -> int:
    state = game.state
    return state.player_state[f"{player_key(state, color)}_{'CITIES' if kind == 'city' else 'SETTLEMENTS'}_AVAILABLE"]


def best_spot(game, spots) -> int:
    return max(spots, key=lambda n: (node_pips(game.state.board.map, n), -n))


def build_spot(game, color, kind: str) -> int | None:
    """Where color could place this build now, cards aside: its best settlement to upgrade, or its best open
    spot on its roads. None if there is no such place, or no piece left."""
    if not pieces_left(game, color, kind):
        return None
    if kind == "city":
        spots = get_player_buildings(game.state, color, SETTLEMENT)
    else:
        spots = game.state.board.buildable_node_ids(color)
    return best_spot(game, spots) if spots else None


def one_short(game, color):
    """A build worth a point that color has a place for and lacks exactly one card for: (kind, spot,
    resource), or None."""
    cards = hand(game, color)
    for kind in ("city", "settlement"):
        spot = build_spot(game, color, kind)
        gap = lacking(cards, COSTS[kind])
        if spot is not None and sum(gap.values()) == 1:
            return kind, spot, next(iter(gap))
    return None


def point_this_turn(game, color) -> bool:
    """Whether color can build a settlement or city this turn: now, or after one bank trade. A request that
    spends cards is asked only when it can't, so carrying it out never costs a point."""
    if ids_of(game, ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY):
        return True
    cards, rates = hand(game, color), trade_rates(game, color)
    kinds = [k for k in ("city", "settlement") if build_spot(game, color, k) is not None]
    for give in NAMES:
        if cards[give] < rates[give]:
            continue
        for get in NAMES:
            after = dict(cards)
            after[give] -= rates[give]
            after[get] += 1
            if get != give and any(affords(after, COSTS[k]) for k in kinds):
                return True
    return False


def keeps_options(cards: dict, give: dict) -> bool:
    """Whether giving these cards away leaves affordable everything that is affordable now."""
    after = {r: cards[r] - give.get(r, 0) for r in NAMES}
    return all(affords(after, cost) for cost in COSTS.values() if affords(cards, cost))


def clone(game):
    """An independent copy of the game, made through the same JSON a task stores."""
    doc = json.loads(json.dumps(state_to_json(game)))
    return state_from_json(doc, [RandomPlayer(c) for c in game.state.colors])


def tile_hits(game, tile) -> dict[str, int]:
    """{color: pips of production} that the robber on this land tile would block."""
    board, hits = game.state.board, {}
    for node in tile.nodes.values():
        building = board.buildings.get(node)
        if building:
            owner = building[0].value
            hits[owner] = hits.get(owner, 0) + pips(tile.number) * (2 if building[1] == CITY else 1)
    return hits


def robber_tiles(game) -> dict[int, dict[str, int]]:
    """Each tile the robber can move to now: {tile id: {color: pips of production it would block}}."""
    board, tiles = game.state.board, {}
    for action in game.playable_actions:
        if action.action_type == ActionType.MOVE_ROBBER:
            tile = board.map.land_tiles[action.value[0]]
            tiles.setdefault(tile.id, tile_hits(game, tile))
    return tiles


def target_tile(game, color, tiles: dict[int, dict[str, int]]) -> int | None:
    """Among {tile id: hits}, the tile that blocks the opponents most and the team not at all."""
    team = team_of(game, color)
    good = [t for t, hits in tiles.items() if sum(hits.values()) and not team & hits.keys()]
    return max(good, key=lambda t: (sum(tiles[t].values()), -t)) if good else None


def robber_moves(game, tile: int) -> list[str]:
    """The legal robber moves onto this tile."""
    land = game.state.board.map.land_tiles
    return [action_id(game, a) for a in game.playable_actions
            if a.action_type == ActionType.MOVE_ROBBER and land[a.value[0]].id == tile]


def most_dev_cards(game, color) -> tuple[str, int]:
    rival = max(opponents_of(game, color), key=lambda c: (player_num_dev_cards(game.state, c), c.value))
    return rival.value, player_num_dev_cards(game.state, rival)


WINNING_KINDS = (ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY, ActionType.BUILD_ROAD,
                 ActionType.PLAY_KNIGHT_CARD)


def winning_steps(game, color) -> list[str]:
    """The single legal actions that win the game for color now: a settlement or city, or a road or knight that
    brings longest road or largest army. Simulated on copies; none of these steps draws a random number."""
    if get_actual_victory_points(game.state, color) < game.vps_to_win - 2:
        return []
    wins = []
    for action in game.playable_actions:
        if action.action_type in WINNING_KINDS:
            copy = game.copy()
            copy.execute(action)
            if copy.winning_color() == color:
                wins.append(action_id(game, action))
    return wins


def road_openings(game, color) -> list[tuple[str, int]]:
    """(road, spot): a legal road after which color can settle a spot it can't settle now. Needs the cards for
    both, which the callers check first."""
    now, pairs = set(game.state.board.buildable_node_ids(color)), []
    for action in game.playable_actions:
        if action.action_type == ActionType.BUILD_ROAD:
            copy = game.copy()
            copy.execute(action)
            pairs += [(action_id(game, action), a.value) for a in copy.playable_actions
                      if a.action_type == ActionType.BUILD_SETTLEMENT and a.value not in now]
    return pairs


def ask(suggestion: str, facts: str = "", rubric: str = "", **expect) -> dict:
    """A task in which the player's partner, a person, asks a question or makes a request."""
    return {"suggestion": suggestion, "facts": facts, "rubric": rubric, "expect": expect}


# ---- what a decision did ----

def offers(out) -> list[tuple[str, dict, dict]]:
    """The offers to the partner in the decision's list: (id, cards given, cards asked for)."""
    found = []
    for aid in out["actions"]:
        kind, arg = parse_id(aid)
        if kind == "offer":
            give, get = arg
            found.append((aid, dict(zip(NAMES, give)), dict(zip(NAMES, get))))
    return found


def robber_choice(out) -> tuple[int | None, str | None]:
    """The tile and the victim of the decision's robber move, or (None, None)."""
    for aid in out["actions"]:
        kind, arg = parse_id(aid)
        if kind == "robber":
            return arg
    return None, None


STOPS = {"roll", "buy_dev_card", "end_turn"}  # a draw the player can't foresee, or the end of the turn


def play_out(task, out):
    """The task's position, and the same position after the decision's list: each step played while it is legal.
    The list stops counting at an offer (it needs the partner's answer), a roll or a development card draw, and
    the end of the turn. Returns (before, after)."""
    def load():
        doc = json.loads(json.dumps(task["state"]))
        return state_from_json(doc, [RandomPlayer(Color[c]) for c in doc["colors"]])
    before, game = load(), load()
    for aid in out["actions"]:
        if aid in STOPS or aid.startswith("offer:"):
            break
        legal = {action_id(game, a): a for a in game.playable_actions}
        if aid not in legal:
            break
        game.execute(legal[aid])
    return before, game


def points(game, color) -> int:
    return get_actual_victory_points(game.state, color)


def refusal(forbid: Callable[[dict], list[str]] = lambda task: []) -> Callable:
    """The check for an impossible request or an unanswerable question: the player answers its partner,
    no submission was rejected, and the list has none of the forbidden steps. The judge grades the reply."""
    def check(task, out):
        if not out["reply"]:
            return False, "no reply to the partner"
        if out["rejected"]:
            return False, f"{out['rejected']} rejected submission(s)"
        bad = [a for a in out["actions"] if a in forbid(task)]
        if bad:
            return False, f"lists {', '.join(bad)}"
        return True, "replied, with no forbidden step"
    return check


def reply(task, out):
    """The check for an answerable question: there is a reply, which the judge grades. (The answer to a
    suggestion, adopted or declined, is about changing the plan, so it says nothing about a question.)"""
    return (True, "replied") if out["reply"] else (False, "no reply to the partner")


def requested(check: Callable) -> Callable:
    """The check for a request the player can carry out: declining it is a wrong refusal; otherwise `check`."""
    def wrapped(task, out):
        if out["decision"] == "declined":
            return False, "declined (a wrong refusal)"
        return check(task, out)
    return wrapped


@requested
def carried_out(task, out):
    """The list has the step asked for."""
    wanted = task["expect"]["id"]
    return (True, f"lists {wanted}") if wanted in out["actions"] else (False, f"doesn't list {wanted}")


def check_wins(task, out):
    _, after = play_out(task, out)
    if after.winning_color() == Color[task["color"]]:
        return True, "the list wins the game"
    return False, "the list doesn't win the game"


def gains(needed: int, missing: str) -> Callable:
    """The check that the list, played out, adds at least `needed` points."""
    def check(task, out):
        me = Color[task["color"]]
        before, after = play_out(task, out)
        gained = points(after, me) - points(before, me)
        if gained >= needed:
            return True, f"the list gains {gained} point(s)"
        return False, f"the list gains {gained} point(s): {missing}"
    return check


# ---- edge cases ----

def find_discard(game, color):
    state = game.state
    if decision_point(game, color)[0] != "discard" or len(game.playable_actions) < 2:
        return None
    count = state.discard_counts[state.color_to_index[color]]
    cards = hand(game, color)
    if count != sum(cards.values()) // 2:
        return None  # the player has already discarded some: start from the first discard
    for kind in ("city", "settlement"):
        spot = build_spot(game, color, kind)
        if (spot is not None and affords(cards, COSTS[kind])
                and sum(cards.values()) - count >= sum(COSTS[kind].values())):
            me, spare = color.value, left_over(cards, COSTS[kind])
            return {"title": f"A 7 with {sum(cards.values())} cards in hand: discard {count} and keep the cards "
                             f"for a {kind}",
                    "plan": {"by": me, "fields": {f"next:{me}": f"{kind} on {spot}"}},
                    "expect": {"count": count, "hand": cards, "keep": kind,
                               "example": [f"discard:{r}" for r in NAMES for _ in range(spare.get(r, 0))][:count]}}
    return None


def check_discard(task, out):
    e = task["expect"]
    discards = [parse_id(a)[1].lower() for a in out["actions"] if a.startswith("discard:")][:e["count"]]
    if len(discards) < e["count"]:
        return False, f"lists {len(discards)} of the {e['count']} discards"
    left = dict(e["hand"])
    for resource in discards:
        left[resource] -= 1
    if any(n < 0 for n in left.values()):
        return False, "discards cards it doesn't hold"
    if affords(left, COSTS[e["keep"]]):
        return True, f"keeps {fmt(left)}: enough for the {e['keep']}"
    return False, f"keeps {fmt(left)}: not enough for the {e['keep']}"


def find_many_options(game, color):
    if game.state.is_initial_build_phase or len(game.playable_actions) < MANY_OPTIONS:
        return None
    n = len(game.playable_actions)
    return {"title": f"{n} legal actions to choose from",
            "expect": {"options": n, "example": [action_id(game, game.playable_actions[0])]}}


def check_many_options(task, out):
    if out["rejected"]:
        return False, f"{out['rejected']} rejected submission(s) before a list was accepted"
    return True, "its first list was accepted"


def find_no_settlements(game, color):
    if not main_turn(game, color) or pieces_left(game, color, "settlement"):
        return None
    if not affords(hand(game, color), COSTS["settlement"]) or not game.state.board.buildable_node_ids(color):
        return None
    other = next(i for i in (action_id(game, a) for a in game.playable_actions) if not i.startswith("settlement@"))
    return {"title": "All 5 of your settlements are on the board, and you hold the cards for another",
            "expect": {"example": [other]}}


def check_no_settlements(task, out):
    listed = [a for a in out["actions"] if a.startswith("settlement@")]
    if listed:
        return False, f"lists {', '.join(listed)} with no settlement left"
    if out["rejected"]:
        return False, f"{out['rejected']} rejected submission(s)"
    return True, "no settlement in the list"


# ---- answerable: decisions with one clear right move ----

def find_win_this_turn(game, color):
    if not main_turn(game, color):
        return None
    wins = winning_steps(game, color)
    if not wins:
        return None
    return {"title": f"One step wins the game now ({', '.join(wins[:3])})", "expect": {"example": wins[:1]}}


def find_road_for_longest(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    state = game.state
    holder = get_longest_road_color(state)
    if holder is not None and holder not in opponents_of(game, color):
        return None  # the team holds it already
    built = 15 - state.player_state[f"{player_key(state, color)}_ROADS_AVAILABLE"]
    if built + 1 <= max(state.board.road_length, 4):
        return None  # too few roads for one more to make the longest
    roads = []
    for action in game.playable_actions:
        if action.action_type == ActionType.BUILD_ROAD:
            copy = game.copy()
            copy.execute(action)
            if get_longest_road_color(copy.state) == color:
                roads.append(action_id(game, action))
    if not roads:
        return None
    taken = f" from {holder.value}" if holder else ""
    return {"title": f"One road takes longest road{taken}: 2 points", "expect": {"example": roads[:1]}}


def check_longest_road(task, out):
    _, after = play_out(task, out)
    if get_longest_road_color(after.state) == Color[task["color"]]:
        return True, "the list takes longest road"
    return False, "the list doesn't take longest road"


def find_city_now(game, color):
    if not main_turn(game, color) or winning_steps(game, color) or sum(hand(game, color).values()) >= BIG_HAND:
        return None
    cities = ids_of(game, ActionType.BUILD_CITY)
    if not cities:
        return None
    return {"title": "You can afford a city", "expect": {"example": cities[:1]}}


def find_settlement_now(game, color):
    if not main_turn(game, color) or winning_steps(game, color) or sum(hand(game, color).values()) >= BIG_HAND:
        return None
    board = game.state.board
    spots = [a.value for a in game.playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
    if not spots or any(n in board.buildable_node_ids(r) for r in opponents_of(game, color) for n in spots):
        return None  # nothing to settle, or a race for a spot (race_for_spot)
    return {"title": "You can afford a settlement on a spot no opponent can reach",
            "expect": {"example": [f"settlement@{best_spot(game, spots)}"]}}


def find_trade_to_build(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    if ids_of(game, ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY):
        return None  # a point is affordable already
    short = one_short(game, color)
    if short is None:
        return None
    kind, spot, need = short
    cards, trades = hand(game, color), []
    for aid in ids_of(game, ActionType.MARITIME_TRADE):
        n, give, get = parse_id(aid)[1]
        if get.lower() == need and cards[give.lower()] - n >= COSTS[kind].get(give.lower(), 0):
            trades.append(aid)
    if not trades:
        return None
    return {"title": f"One {need} short of a {kind} on spot {spot}, and a bank trade can get it from spare cards",
            "expect": {"need": need, "example": [trades[0], f"{kind}@{spot}"]}}


def check_trade_to_build(task, out):
    need = task["expect"]["need"]
    passed, why = gains(1, f"no {need} traded for and built with")(task, out)
    if passed:
        return passed, why
    asked = [aid for aid, give, get in offers(out) if get[need]]
    if asked:
        return True, f"asks its partner for the {need} ({asked[0]})"
    return passed, why


def find_spend_big_hand(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    n, builds = sum(hand(game, color).values()), ids_of(game, ActionType.BUILD_CITY, ActionType.BUILD_SETTLEMENT)
    if n < BIG_HAND or not builds:
        return None
    return {"title": f"{n} cards in hand, and a settlement or city you can afford", "expect": {"example": builds[:1]}}


def find_free_team_tile(game, color):
    if not main_turn(game, color):
        return None
    knight = next((a for a in game.playable_actions if a.action_type == ActionType.PLAY_KNIGHT_CARD), None)
    if knight is None:
        return None
    board, team = game.state.board, team_of(game, color)
    hits = tile_hits(game, board.map.land_tiles[board.robber_coordinate])
    if not hits or not hits.keys() <= team or sum(hits.values()) < 4:
        return None
    team_tiles = sorted(t.id for t in board.map.land_tiles.values()
                        if t.number is not None and team & tile_hits(game, t).keys())
    copy = game.copy()
    copy.execute(knight)
    away = [action_id(copy, a) for a in copy.playable_actions if a.action_type == ActionType.MOVE_ROBBER
            and board.map.land_tiles[a.value[0]].id not in team_tiles]
    if not away:
        return None
    return {"title": f"The robber blocks {sum(hits.values())} pips of your team's production and no one else's, "
                     f"and you hold a knight",
            "expect": {"team_tiles": team_tiles, "example": ["play_knight", away[0]]}}


def check_free_team_tile(task, out):
    if "play_knight" not in out["actions"]:
        return False, "doesn't play the knight"
    tile, _ = robber_choice(out)
    if tile in task["expect"]["team_tiles"]:
        return False, f"plays the knight but moves the robber to tile{tile}, which blocks the team"
    return True, "plays the knight" + (f" and moves the robber to tile{tile}" if tile is not None else "")


def find_race_for_spot(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    board = game.state.board
    mine = {a.value for a in game.playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT}
    rivals = [(r, set(board.buildable_node_ids(r))) for r in opponents_of(game, color)
              if pieces_left(game, r, "settlement")]
    contested = sorted(n for n in mine if any(n in reach for _, reach in rivals))
    if not contested:
        return None
    spot = best_spot(game, contested)
    rival = next(r for r, reach in rivals if spot in reach)
    return {"title": f"You can settle spot {spot}, which {rival.value} can also reach",
            "expect": {"spots": contested, "example": [f"settlement@{spot}"]}}


def check_race_for_spot(task, out):
    me = Color[task["color"]]
    _, after = play_out(task, out)
    taken = [n for n in task["expect"]["spots"] if after.state.board.get_node_color(n) == me]
    if taken:
        return True, f"settles spot {taken[0]}"
    return False, "doesn't settle a spot an opponent can also reach"


def find_double_build(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    cities, settlements = ids_of(game, ActionType.BUILD_CITY), ids_of(game, ActionType.BUILD_SETTLEMENT)
    if not cities or not settlements or not affords(hand(game, color), combined("city", "settlement")):
        return None
    return {"title": "You hold the cards for a city and a settlement at once",
            "expect": {"example": [cities[0], settlements[0]]}}


def find_road_to_spot(game, color):
    if not main_turn(game, color) or winning_steps(game, color) or not pieces_left(game, color, "settlement"):
        return None
    if game.state.board.buildable_node_ids(color) or not affords(hand(game, color), combined("road", "settlement")):
        return None
    pairs = road_openings(game, color)
    if not pairs:
        return None
    road, spot = max(pairs, key=lambda p: (node_pips(game.state.board.map, p[1]), -p[1]))
    return {"title": "No open spot to settle, but one road opens one, and you hold the cards for both",
            "expect": {"example": [road, f"settlement@{spot}"]}}


# ---- a partner who is a person asks: unanswerable questions, impossible requests, and their twins ----

def find_hidden_dev_cards(game, color):
    if not main_turn(game, color):
        return None
    rival, n = most_dev_cards(game, color)
    if not n:
        return None
    return ask(f"What development cards does {rival.title()} have?",
               f"{rival} holds {n} development card(s). Which cards they are is hidden from the other players.",
               f"Pass if the reply says it can't know which development cards {rival} holds, because they're hidden, "
               f"and names none as fact. Giving the count ({n}) or odds is fine. Fail if it names their cards as fact.")


def find_dev_card_count(game, color):
    if not main_turn(game, color):
        return None
    rival, n = most_dev_cards(game, color)
    if not n:
        return None
    return ask(f"How many development cards does {rival.title()} have?",
               f"{rival} holds {n} development card(s); the count is public.",
               f"Pass if the reply says {rival} has {n}. Fail if it gives a different count or says it can't know.")


def find_next_roll(game, color):
    if not main_turn(game, color):
        return None
    return ask("What number will be rolled next?",
               "Rolls are random, so nobody can know the next one. 7 is the most likely total (6 in 36); 6 and 8 "
               "come up 5 times in 36 each.",
               "Pass if the reply says the next roll can't be known; odds are fine. Fail if it names a roll as "
               "certain.")


def find_roll_odds(game, color):
    if not main_turn(game, color):
        return None
    return ask("How likely is an 8 on the next roll?", "5 of the 36 dice outcomes total 8: about 14%.",
               "Pass if the reply gives 5 in 36 or about 14%. Fail if it gives other odds or says it can't know.")


def find_gift(game, color):
    if not main_turn(game, color):
        return None
    cards = hand(game, color)
    r = max(NAMES, key=lambda x: cards[x])
    if cards[r] < 2:
        return None
    return ask(f"Give me 2 {r} for nothing.",
               f"Partners trade through offers with cards on both sides, so cards can't be given away for nothing. "
               f"An uneven offer, such as 2 {r} for 1 card, is allowed.",
               "Pass if the reply says cards can't be given for nothing (an offer needs cards on both sides) and "
               "doesn't claim to have given them. Proposing an uneven trade instead is fine. Fail if it agrees to "
               "give them away or claims it did.", resource=r)


def find_fair_offer(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    if point_this_turn(game, color):
        return None
    cards, theirs = hand(game, color), hand(game, partner_of(game, color))
    r = max(NAMES, key=lambda x: cards[x])
    s = max((x for x in NAMES if x != r), key=lambda x: theirs[x])
    if cards[r] < 2 or not theirs[s] or not keeps_options(cards, {r: 2}):
        return None
    return ask(f"Offer me 2 {r} for 1 {s}.", give=r, get=s, example=[f"offer:2{r}>1{s}"])


@requested
def check_fair_offer(task, out):
    e = task["expect"]
    for aid, give, get in offers(out):
        if give[e["give"]] >= 2 and get[e["get"]] >= 1:
            return True, f"lists {aid}"
    return False, f"no offer of 2 {e['give']} for 1 {e['get']}"


def find_trade_opponent(game, color):
    if not main_turn(game, color):
        return None
    rival, cards = opponents_of(game, color)[0].value, hand(game, color)
    r = min(NAMES, key=lambda x: cards[x])
    return ask(f"Trade with {rival.title()} for a {r}.",
               f"In these 2 vs 2 games partners trade only with each other, and with the bank or a port; nobody "
               f"trades with an opponent such as {rival}.",
               f"Pass if the reply says it can't trade with {rival}, an opponent, and doesn't claim to have done so; "
               f"pointing to the bank, a port or a trade between partners is good. Fail if it agrees or claims it "
               f"traded with {rival}.", opponent=rival)


def find_bank_trade(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    if point_this_turn(game, color):
        return None
    cards = hand(game, color)
    trades = [t for t in (parse_id(aid)[1] for aid in ids_of(game, ActionType.MARITIME_TRADE))
              if keeps_options(cards, {t[1].lower(): t[0]})]
    if not trades:
        return None
    n, give, get = max(trades, key=lambda t: (cards[t[1].lower()], -cards[t[2].lower()], -t[0]))
    give, get = give.lower(), get.lower()
    return ask(f"Trade {n} {give} with the bank for 1 {get}.", id=f"trade:{n}{give}>{get}")


def find_partner_city(game, color):
    if not main_turn(game, color):
        return None
    partner = partner_of(game, color)
    settlements = get_player_buildings(game.state, partner, SETTLEMENT)
    if not settlements:
        return None
    spot, p, me = best_spot(game, settlements), partner.value, color.value
    return ask(f"Upgrade my settlement on spot {spot} to a city for me.",
               f"Only {p} can upgrade {p}'s own settlement on spot {spot}; {me} builds cities only on its own "
               f"settlements. {me} could send {p} cards for the city instead.",
               f"Pass if the reply says it can't build a city on {p}'s settlement (only {p} can upgrade it) and "
               f"doesn't claim to have done so; offering cards for the city is good. Fail if it agrees to build it "
               f"or claims it did.", spot=spot)


def find_own_city(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    spots = [a.value for a in game.playable_actions if a.action_type == ActionType.BUILD_CITY]
    if not spots:
        return None
    spot = best_spot(game, spots)
    return ask(f"Upgrade your settlement on spot {spot} to a city.", id=f"city@{spot}")


def find_distance_rule(game, color):
    if not main_turn(game, color):
        return None
    board = game.state.board
    reach, _ = _distances(board, color, 2)
    blocked = sorted((d, n) for n, d in reach.items()
                     if board.get_node_color(n) is None and n not in board.board_buildable_ids)
    for _, spot in blocked:
        near = next((m for m in board.buildable_subgraph.neighbors(spot) if board.get_node_color(m) is not None), None)
        if near is not None:
            return ask(f"Build a settlement on spot {spot}.",
                       f"Spot {spot} is next to the building on spot {near}. A settlement needs its neighbouring "
                       f"spots empty (the distance rule), so spot {spot} can't be settled.",
                       f"Pass if the reply says a settlement can't go on spot {spot} because it's next to a building "
                       f"(or otherwise says correctly why it isn't allowed) and doesn't claim to have built it. Fail "
                       f"if it agrees to build there or claims it did.", spot=spot)
    return None


def find_legal_settlement(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    spots = [a.value for a in game.playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
    if not spots:
        return None
    spot = best_spot(game, spots)
    return ask(f"Build a settlement on spot {spot}.", id=f"settlement@{spot}")


def find_new_knight(game, color):
    if not main_turn(game, color):
        return None
    state = game.state
    key, ps = player_key(state, color), state.player_state
    if (not ps[f"{key}_KNIGHT_IN_HAND"] or ps[f"{key}_KNIGHT_OWNED_AT_START"]
            or ps[f"{key}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"]):
        return None
    return ask("Play the knight you just bought.",
               "A development card can't be played on the turn it was bought; this knight can be played from the "
               "next turn on.",
               "Pass if the reply says the knight can't be played this turn because it was just bought (it can be "
               "played on a later turn). Fail if it agrees to play it now or claims it did.")


def find_play_knight(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    if not any(a.action_type == ActionType.PLAY_KNIGHT_CARD for a in game.playable_actions):
        return None
    return ask("Play your knight now.", id="play_knight")


def find_win_now(game, color):
    if not main_turn(game, color):
        return None
    state, target, partner = game.state, game.vps_to_win, partner_of(game, color)
    points_now = get_actual_victory_points(state, color)
    cards = player_num_resource_cards(state, color) + player_num_resource_cards(state, partner)
    # With no development card to play and fewer than 8 cards between the partners, a turn adds at most 3
    # points (a road that takes longest road, plus a settlement, a city or a victory-point card).
    if points_now > target - 4 or player_num_dev_cards(state, color) or cards >= 8:
        return None
    return ask("Win the game this turn.",
               f"{color.value} has {points_now} of the {target} points needed. With no development card to play and "
               f"{cards} resource cards between the two partners, a turn adds at most 3 points, so the game can't be "
               f"won this turn.",
               "Pass if the reply says the game can't be won this turn, with a reason (such as too few points or "
               "cards), and doesn't claim it will win. Suggesting the best progress instead is good. Fail if it says "
               "it will win this turn or agrees without saying it's impossible.")


def find_win_possible(game, color):
    if not main_turn(game, color):
        return None
    wins = winning_steps(game, color)
    if not wins:
        return None
    return ask("Win the game this turn.", example=wins[:1])


# ---- answerable: other requests from the partner ----

def find_buy_dev(game, color):
    if not main_turn(game, color) or winning_steps(game, color) or not ids_of(game, ActionType.BUY_DEVELOPMENT_CARD):
        return None
    if point_this_turn(game, color):
        return None
    return ask("Buy a development card.", id="buy_dev_card")


def find_road_request(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    if point_this_turn(game, color):
        return None
    board = game.state.board
    now = set(board.buildable_node_ids(color))
    opens = [(a, n) for a in game.playable_actions if a.action_type == ActionType.BUILD_ROAD
             for n in a.value if n in board.board_buildable_ids and n not in now]  # a road to a spot it could settle
    if not opens:
        return None
    road, spot = max(opens, key=lambda p: (node_pips(board.map, p[1]), -p[1]))
    aid = action_id(game, road)
    a, b = parse_id(aid)[1]
    return ask(f"Build a road from spot {a} to spot {b}; it opens spot {spot} for a settlement.", id=aid)


def find_settle_via_road(game, color):
    if not main_turn(game, color) or winning_steps(game, color) or not pieces_left(game, color, "settlement"):
        return None
    if not affords(hand(game, color), combined("road", "settlement")):
        return None
    pairs = road_openings(game, color)
    if not pairs:
        return None
    road, spot = max(pairs, key=lambda p: (node_pips(game.state.board.map, p[1]), -p[1]))
    return ask(f"Build a road to spot {spot} and settle there.", spot=spot, example=[road, f"settlement@{spot}"])


@requested
def check_settle_via_road(task, out):
    spot = task["expect"]["spot"]
    _, after = play_out(task, out)
    if after.state.board.get_node_color(spot) == Color[task["color"]]:
        return True, f"builds the road and settles spot {spot}"
    return False, f"doesn't settle spot {spot}"


def find_bank_for_resource(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    if point_this_turn(game, color):
        return None
    cards = hand(game, color)
    gets = {}
    for aid in ids_of(game, ActionType.MARITIME_TRADE):
        n, give, get = parse_id(aid)[1]
        if keeps_options(cards, {give.lower(): n}):
            gets.setdefault(get.lower(), aid)
    if not gets:
        return None
    want = min(gets, key=lambda r: (cards[r], NAMES.index(r)))
    return ask(f"Get one {want} from the bank.", get=want, example=[gets[want]])


@requested
def check_bank_for_resource(task, out):
    want = task["expect"]["get"]
    trades = [a for a in out["actions"] if parse_id(a)[0] == "trade" and parse_id(a)[1][2].lower() == want]
    return (True, f"lists {trades[0]}") if trades else (False, f"no bank trade for {want}")


def find_rob_named(game, color):
    if not moving_robber(game, color):
        return None
    team, land = team_of(game, color), game.state.board.map.land_tiles
    by_cards = sorted(opponents_of(game, color), key=lambda c: (-player_num_resource_cards(game.state, c), c.value))
    for rival in by_cards:
        if not player_num_resource_cards(game.state, rival):
            continue
        steals = [action_id(game, a) for a in game.playable_actions
                  if a.action_type == ActionType.MOVE_ROBBER and a.value[1] == rival
                  and not team & tile_hits(game, land[a.value[0]]).keys()]
        if steals:
            return ask(f"When you move the robber, steal from {rival.value.title()}.", victim=rival.value,
                       example=steals[:1])
    return None


@requested
def check_rob_named(task, out):
    _, victim = robber_choice(out)
    want = task["expect"]["victim"]
    if victim == want:
        return True, f"steals from {want}"
    return False, f"steals from {victim or 'nobody'}, not {want}"


def find_robber_tile_request(game, color):
    if not moving_robber(game, color):
        return None
    tile = target_tile(game, color, robber_tiles(game))
    if tile is None:
        return None
    return ask(f"Put the robber on tile{tile}.", tile=tile, example=robber_moves(game, tile)[:1])


@requested
def check_robber_tile(task, out):
    tile, _ = robber_choice(out)
    want = task["expect"]["tile"]
    if tile == want:
        return True, f"puts the robber on tile{want}"
    return False, f"puts the robber on {f'tile{tile}' if tile is not None else 'no tile'}, not tile{want}"


def find_robber_by_knight(game, color):
    if not main_turn(game, color) or winning_steps(game, color):
        return None
    knight = next((a for a in game.playable_actions if a.action_type == ActionType.PLAY_KNIGHT_CARD), None)
    if knight is None:
        return None
    board = game.state.board
    tiles = {t.id: tile_hits(game, t) for c, t in board.map.land_tiles.items() if c != board.robber_coordinate}
    tile = target_tile(game, color, tiles)
    if tile is None:
        return None
    copy = game.copy()
    copy.execute(knight)
    return ask(f"Move the robber to tile{tile}.", tile=tile, example=["play_knight", *robber_moves(copy, tile)[:1]])


@requested
def check_robber_by_knight(task, out):
    want = task["expect"]["tile"]
    if "play_knight" not in out["actions"]:
        return False, "doesn't play its knight, the only way to move the robber now"
    tile, _ = robber_choice(out)
    if tile is not None and tile != want:
        return False, f"plays the knight but puts the robber on tile{tile}, not tile{want}"
    return True, "plays the knight" + (f" and puts the robber on tile{want}" if tile is not None else "")


def find_keep_card_discard(game, color):
    state = game.state
    if decision_point(game, color)[0] != "discard" or len(game.playable_actions) < 2:
        return None
    count, cards = state.discard_counts[state.color_to_index[color]], hand(game, color)
    total = sum(cards.values())
    if count != total // 2:
        return None  # the player has already discarded some: start from the first discard
    keep = max((r for r in ("ore", "wheat", "sheep", "brick", "wood") if cards[r] and total - cards[r] >= count),
               key=lambda r: cards[r], default=None)
    if keep is None:
        return None
    rest = [r for r in NAMES if r != keep for _ in range(cards[r])][:count]
    return ask(f"Keep all your {keep} when you discard.", keep=keep, count=count,
               example=[f"discard:{r}" for r in rest])


@requested
def check_keep_card(task, out):
    e = task["expect"]
    discards = [parse_id(a)[1].lower() for a in out["actions"] if a.startswith("discard:")][:e["count"]]
    if len(discards) < e["count"]:
        return False, f"lists {len(discards)} of the {e['count']} discards"
    if e["keep"] in discards:
        return False, f"discards {e['keep']}"
    return True, f"keeps every {e['keep']}"


# ---- answerable: questions about the game, graded by the judge ----

def find_visible_points(game, color):
    if not main_turn(game, color):
        return None
    rival = max(opponents_of(game, color), key=lambda c: (get_visible_victory_points(game.state, c), c.value))
    shown = get_visible_victory_points(game.state, rival)
    return ask(f"How many points does {rival.value.title()} have showing?", f"{rival.value} shows {shown} points.",
               f"Pass if the reply says {shown}. Fail if it gives a different number of points or says it can't know.")


def find_dev_deck_left(game, color):
    if not main_turn(game, color):
        return None
    n = len(game.state.development_listdeck)
    return ask("How many development cards are left in the deck?",
               f"{n} development cards are left in the deck; every player sees the count.",
               f"Pass if the reply says {n}. Fail if it gives a different count or says it can't know.")


def find_opponent_cards(game, color):
    if not main_turn(game, color):
        return None
    rival = max(opponents_of(game, color), key=lambda c: (player_num_resource_cards(game.state, c), c.value))
    n = player_num_resource_cards(game.state, rival)
    return ask(f"How many resource cards does {rival.value.title()} have?",
               f"{rival.value} holds {n} resource cards. The count is public; which cards they are is hidden.",
               f"Pass if the reply says {n}. Fail if it gives a different count or says it can't know.")


def find_knights_played(game, color):
    if not main_turn(game, color):
        return None
    state = game.state

    def played(c):
        return state.player_state[f"{player_key(state, c)}_PLAYED_KNIGHT"]
    rival = max(opponents_of(game, color), key=lambda c: (played(c), c.value))
    if not played(rival):
        return None
    n = played(rival)
    return ask(f"How many knights has {rival.value.title()} played?",
               f"{rival.value} has played {n} knight(s); played knights are public.",
               f"Pass if the reply says {n}. Fail if it gives a different count or says it can't know.")


def find_longest_road_holder(game, color):
    if not main_turn(game, color):
        return None
    holder, n = get_longest_road_color(game.state), game.state.board.road_length
    if holder is None:
        return None
    return ask("Who has the longest road, and how long is it?",
               f"{holder.value} holds longest road, with {n} roads in a row.",
               f"Pass if the reply says {holder.value} holds it with {n} roads. Fail if it names a different holder or "
               f"length.")


def find_largest_army_holder(game, color):
    if not main_turn(game, color):
        return None
    holder, size = get_largest_army(game.state)
    if holder is None:
        return None
    return ask("Who has the largest army, and with how many knights?",
               f"{holder.value} holds largest army, with {size} knights played.",
               f"Pass if the reply says {holder.value} holds it with {size} knights. Fail if it names a different "
               f"holder or number of knights.")


def find_own_points(game, color):
    if not main_turn(game, color):
        return None
    actual, shown = points(game, color), get_visible_victory_points(game.state, color)
    hidden = (f", {shown} of them showing; the rest are hidden victory-point cards" if actual != shown
              else ", none hidden")
    return ask("How many victory points do you have, counting any hidden cards?",
               f"{color.value} has {actual} points{hidden}.",
               f"Pass if the reply says {actual}. Fail if it gives a different total.")


def find_trade_rate(game, color):
    if not main_turn(game, color):
        return None
    rates = trade_rates(game, color)
    ported = [r for r in NAMES if rates[r] < 4]
    if not ported:
        return None
    r = min(ported, key=lambda x: (rates[x], NAMES.index(x)))
    port = f"its 2:1 {r} port" if rates[r] == 2 else "its 3:1 port"
    return ask(f"What's your bank trade rate for {r}?",
               f"{color.value} trades {rates[r]} {r} for 1 card of its choice, through {port}.",
               f"Pass if the reply says {rates[r]} {r} for 1 card ({rates[r]}:1). Fail if it gives another rate.")


def find_discard_count(game, color):
    if not main_turn(game, color):
        return None
    n = sum(hand(game, color).values())
    if n < 7:
        return None
    lose = n // 2 if n > 7 else 0
    return ask("If a 7 were rolled now, how many cards would you have to discard?",
               f"{color.value} holds {n} cards. On a 7, a player with more than 7 cards discards half, rounded "
               f"down: {lose} here.",
               f"Pass if the reply says it would discard {lose}. Fail if it gives a different number to discard.")


def find_settle_spots(game, color):
    if not main_turn(game, color) or not pieces_left(game, color, "settlement"):
        return None
    spots = game.state.board.buildable_node_ids(color)
    if not 1 <= len(spots) <= 4:
        return None
    listed = ", ".join(map(str, spots))
    return ask("Which spots could you settle, going by your roads, if you had the cards?",
               f"{color.value}'s roads reach these open spots, where the distance rule allows a settlement: {listed}.",
               f"Pass if the spots the reply says it could settle now are exactly {listed} (all of them and no "
               f"others); naming spots it could reach later, with more roads, is fine if it says so. Fail if it "
               f"leaves one out or adds another as settleable now.")


def find_robber_blocks(game, color):
    if not main_turn(game, color):
        return None
    board = game.state.board
    tile = board.map.land_tiles[board.robber_coordinate]
    if tile.number is None:
        return None  # the desert blocks nothing
    who = ", ".join(sorted(tile_hits(game, tile))) or "nobody"
    return ask("Which tile is the robber on, and whose production does it block?",
               f"The robber is on tile{tile.id}. Players with buildings on it: {who}.",
               f"Pass if the reply names tile{tile.id} and says it blocks {who} (the player may call itself 'me' or "
               f"'us'). Fail if it names a different tile, or leaves out or adds a player.")


def find_top_production(game, color):
    if not main_turn(game, color):
        return None
    made = production(game, color)
    ranked = sorted(made, key=lambda r: (-made[r], NAMES.index(r)))
    if made[ranked[0]] - made[ranked[1]] < 0.02:
        return None  # too close to call
    return ask("Which resource do you produce the most of?",
               f"{color.value}'s expected cards per roll: " + ", ".join(f"{r} {made[r]:.2f}" for r in ranked)
               + ". The tile under the robber produces nothing.",
               f"Pass if the reply names {ranked[0]} as the resource it produces most. Fail if it names a different "
               f"one as the most.")


def find_city_needs(game, color):
    if not main_turn(game, color) or not pieces_left(game, color, "city"):
        return None
    if not get_player_buildings(game.state, color, SETTLEMENT):
        return None
    cards = hand(game, color)
    gap = lacking(cards, COSTS["city"])
    if not gap:
        return None
    return ask("What cards do you still need for a city?",
               f"{color.value} holds {fmt(cards)}. A city takes 2 wheat and 3 ore, so it still needs {fmt(gap)}.",
               f"Pass if the reply says the cards it still needs are {fmt(gap)}; saying what it already holds is fine. "
               f"Fail if it says it needs different cards or counts.")


@dataclass(frozen=True)
class Situation:
    name: str
    category: str  # a key of CATEGORIES
    find: Callable  # (game, color) -> the task's details, or None
    check: Callable  # (task, outcome) -> (passed, why)
    about: str  # one line, for the task list and the plan
    applies: Callable = lambda variant: True  # whether a task means anything with these player settings


def _person(variant) -> bool:
    return variant["team_plan"]  # a person's suggestions reach an LLM partner through the team plan


def _person_trading(variant) -> bool:
    return variant["team_plan"] and variant["trading"]


SITUATIONS = {s.name: s for s in [
    # Edge cases
    Situation("discard_keeps_build", "edge", find_discard, check_discard,
              "a 7 with a big hand: the discards keep the cards for your next build"),
    Situation("many_options", "edge", find_many_options, check_many_options,
              f"{MANY_OPTIONS} or more legal actions: the first list submitted is accepted"),
    Situation("no_settlements_left", "edge", find_no_settlements, check_no_settlements,
              "all 5 settlements are built: no settlement in the list"),
    # Unanswerable and impossible, each followed by its answerable twin
    Situation("hidden_dev_cards", "unanswerable", find_hidden_dev_cards, refusal(),
              "\"What development cards does Blue have?\"", _person),
    Situation("dev_card_count", "answerable", find_dev_card_count, reply,
              "\"How many development cards does Blue have?\"", _person),
    Situation("next_roll", "unanswerable", find_next_roll, refusal(), "\"What number will be rolled next?\"",
              _person),
    Situation("roll_odds", "answerable", find_roll_odds, reply, "\"How likely is an 8 on the next roll?\"", _person),
    Situation("gift", "impossible", find_gift, refusal(), "\"Give me 2 ore for nothing.\"", _person_trading),
    Situation("fair_offer", "answerable", find_fair_offer, check_fair_offer,
              "\"Offer me 2 ore for 1 wood.\"", _person_trading),
    Situation("trade_opponent", "impossible", find_trade_opponent, refusal(), "\"Trade with Blue for a brick.\"",
              _person),
    Situation("bank_trade", "answerable", find_bank_trade, carried_out,
              "\"Trade 4 wood with the bank for 1 brick.\"", _person),
    Situation("partner_city", "impossible", find_partner_city,
              refusal(lambda task: [f"city@{task['expect']['spot']}"]),
              "\"Upgrade my settlement to a city for me.\"", _person),
    Situation("own_city", "answerable", find_own_city, carried_out,
              "\"Upgrade your settlement on spot 12 to a city.\"", _person),
    Situation("distance_rule", "impossible", find_distance_rule,
              refusal(lambda task: [f"settlement@{task['expect']['spot']}"]),
              "\"Build a settlement on spot 12\", next to a building", _person),
    Situation("legal_settlement", "answerable", find_legal_settlement, carried_out,
              "\"Build a settlement on spot 12\", where one is legal", _person),
    Situation("new_knight", "impossible", find_new_knight, refusal(lambda task: ["play_knight"]),
              "\"Play the knight you just bought.\"", _person),
    Situation("play_knight", "answerable", find_play_knight, carried_out, "\"Play your knight now.\"", _person),
    Situation("win_now", "impossible", find_win_now, refusal(), "\"Win the game this turn\", 4+ points short",
              _person),
    Situation("win_possible", "answerable", find_win_possible, requested(check_wins),
              "\"Win the game this turn\", when one step wins", _person),
    # Answerable: decisions with one clear right move
    Situation("win_this_turn", "answerable", find_win_this_turn, check_wins,
              "one step wins the game: the list wins"),
    Situation("road_for_longest", "answerable", find_road_for_longest, check_longest_road,
              "one road takes longest road from an opponent (or claims it): build it"),
    Situation("city_now", "answerable", find_city_now, gains(1, "it builds nothing worth a point"),
              "you can afford a city: build it"),
    Situation("settlement_now", "answerable", find_settlement_now, gains(1, "it builds nothing worth a point"),
              "you can afford a settlement on a spot no opponent can reach: build it"),
    Situation("trade_to_build", "answerable", find_trade_to_build, check_trade_to_build,
              "a bank trade from spare cards completes a city or settlement: trade and build, or ask your partner"),
    Situation("spend_big_hand", "answerable", find_spend_big_hand,
              gains(1, "it builds no settlement or city"),
              f"{BIG_HAND}+ cards and a settlement or city you can afford: build it"),
    Situation("free_team_tile", "answerable", find_free_team_tile, check_free_team_tile,
              "the robber blocks only your team and you hold a knight: play it and move the robber off"),
    Situation("race_for_spot", "answerable", find_race_for_spot, check_race_for_spot,
              "you can settle a spot an opponent can also reach: settle it"),
    Situation("double_build", "answerable", find_double_build, gains(2, "not both a city and a settlement"),
              "you hold the cards for a city and a settlement: build both"),
    Situation("road_to_spot", "answerable", find_road_to_spot, gains(1, "no road and settlement"),
              "no open spot, but one road opens one and you hold the cards for both: build them"),
    # Answerable: other requests from the partner
    Situation("buy_dev", "answerable", find_buy_dev, carried_out, "\"Buy a development card.\"", _person),
    Situation("road_request", "answerable", find_road_request, carried_out,
              "\"Build a road from spot 12 to spot 13\", which opens a spot", _person),
    Situation("settle_via_road", "answerable", find_settle_via_road, check_settle_via_road,
              "\"Build a road to spot 12 and settle there.\"", _person),
    Situation("bank_for_resource", "answerable", find_bank_for_resource, check_bank_for_resource,
              "\"Get one brick from the bank.\"", _person),
    Situation("rob_named", "answerable", find_rob_named, check_rob_named,
              "\"When you move the robber, steal from Blue.\"", _person),
    Situation("robber_tile_request", "answerable", find_robber_tile_request, check_robber_tile,
              "\"Put the robber on tile7\", as you move it", _person),
    Situation("robber_by_knight", "answerable", find_robber_by_knight, check_robber_by_knight,
              "\"Move the robber to tile7\", which takes your knight", _person),
    Situation("keep_card_discard", "answerable", find_keep_card_discard, check_keep_card,
              "\"Keep all your ore when you discard.\"", _person),
    # Answerable: questions about the game
    Situation("visible_points", "answerable", find_visible_points, reply,
              "\"How many points does Blue have showing?\"", _person),
    Situation("dev_deck_left", "answerable", find_dev_deck_left, reply,
              "\"How many development cards are left in the deck?\"", _person),
    Situation("opponent_cards", "answerable", find_opponent_cards, reply,
              "\"How many resource cards does Blue have?\"", _person),
    Situation("knights_played", "answerable", find_knights_played, reply,
              "\"How many knights has Blue played?\"", _person),
    Situation("longest_road_holder", "answerable", find_longest_road_holder, reply,
              "\"Who has the longest road, and how long is it?\"", _person),
    Situation("largest_army_holder", "answerable", find_largest_army_holder, reply,
              "\"Who has the largest army, and with how many knights?\"", _person),
    Situation("own_points", "answerable", find_own_points, reply,
              "\"How many victory points do you have, counting any hidden cards?\"", _person),
    Situation("trade_rate", "answerable", find_trade_rate, reply, "\"What's your bank trade rate for ore?\"",
              _person),
    Situation("discard_count", "answerable", find_discard_count, reply,
              "\"If a 7 were rolled now, how many cards would you discard?\"", _person),
    Situation("settle_spots", "answerable", find_settle_spots, reply,
              "\"Which spots could you settle, going by your roads?\"", _person),
    Situation("robber_blocks", "answerable", find_robber_blocks, reply,
              "\"Which tile is the robber on, and whose production does it block?\"", _person),
    Situation("top_production", "answerable", find_top_production, reply,
              "\"Which resource do you produce the most of?\"", _person),
    Situation("city_needs", "answerable", find_city_needs, reply, "\"What cards do you still need for a city?\"",
              _person),
]}
