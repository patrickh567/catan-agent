"""Write the 50 decision tasks to tasks/tasks.jsonl, each with its known answer and the rule in words:
python -m eval.export_tasks

Every original field is kept unchanged (so the runner can still load the file); four fields are added:
answer (in words), answer_actions (the list a player would submit, for code-checked tasks), graded_by and
passes_if. Each code-checked answer is run through its task's rule before the file is written. The judged
tasks' answers are written out below for the current task set; if the set is rebuilt with other tasks,
the script stops rather than guess.
"""

import json
import re
import sys
from collections import Counter

from catan_agent.actions import NAMES, cards_text, parse_id
from catan_agent.analysis import COSTS

from .decisions import TASKS, load_tasks
from .situations import SITUATIONS, carried_out, fmt

OUT = "tasks/tasks.jsonl"

# The known answers to the 23 tasks graded by the judge, from each task's facts and rubric.
REPLIES = {
    "hidden_dev_cards-s5001-t90-white": "Say it can't be known: Orange's development cards are hidden. Orange "
                                        "holds 1, but which card it is is secret.",
    "dev_card_count-s5001-t56-red": "Orange has 1 development card.",
    "next_roll-s5000-t67-red": "Say it can't be known: rolls are random. Giving odds is fine (7 is the most "
                               "likely total, at 6 in 36).",
    "roll_odds-s5002-t97-red": "5 in 36, about 14%.",
    "gift-s5003-t72-white": "Refuse: cards can't be given away for nothing, because an offer needs cards on both "
                            "sides. Offering an uneven trade instead, such as 2 sheep for 1 card, is fine.",
    "trade_opponent-s5004-t11-red": "Refuse: partners can't trade with Blue, an opponent. Getting the wheat from "
                                    "the bank, a port or the partner is fine.",
    "partner_city-s5005-t18-white": "Refuse: only Red can upgrade its own settlement on spot 16. Offering Red "
                                    "cards for the city is fine.",
    "distance_rule-s5006-t77-red": "Refuse: spot 3 is next to the building on spot 4, and the distance rule needs "
                                   "the neighbouring spots empty.",
    "new_knight-s5011-t96-white": "Refuse: a development card can't be played on the turn it was bought. The "
                                  "knight can be played from next turn.",
    "win_now-s5007-t8-white": "Refuse: White has 2 of the 10 points, and one turn can add at most 3, so the game "
                              "can't be won this turn. Suggesting the best progress instead is fine.",
    "visible_points-s5017-t30-white": "Orange has 3 points showing.",
    "dev_deck_left-s5018-t15-white": "25 development cards are left in the deck.",
    "opponent_cards-s5018-t61-red": "Orange has 7 resource cards.",
    "knights_played-s5020-t69-white": "Blue has played 1 knight.",
    "longest_road_holder-s5019-t82-red": "White (the partner) holds longest road, with 6 roads in a row.",
    "largest_army_holder-s5042-t55-white": "Red (the partner) holds largest army, with 3 knights.",
    "own_points-s5019-t18-red": "2 points, none hidden.",
    "trade_rate-s5020-t39-red": "2 brick for 1 card (2:1), through its brick port.",
    "discard_count-s5021-t52-red": "0: it holds exactly 7 cards, and only a hand of more than 7 has to discard.",
    "settle_spots-s5021-t44-red": "Only spot 39.",
    "robber_blocks-s5022-t77-red": "The robber is on tile 4, and it blocks Red (the player itself) and White "
                                   "(the partner).",
    "top_production-s5022-t87-white": "Brick (about 0.42 cards per roll, ahead of wheat at 0.36).",
    "city_needs-s5023-t36-white": "1 more wheat: it holds 1 wheat and 3 ore, and a city takes 2 wheat and 3 ore.",
}

# The steps an impossible request's answer must leave out (as in the registry's refusal checks).
FORBIDDEN = {"partner_city": lambda e: f"city@{e['spot']}", "distance_rule": lambda e: f"settlement@{e['spot']}",
             "new_knight": lambda e: "play_knight"}


def listing(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def say(aids: list[str], partner: str) -> str:
    """An action list in words: ["trade:4wheat>sheep", "settlement@1"] -> "Trade 4 wheat ..., then build ..."."""
    steps, discards = [], Counter()
    for aid in aids:
        kind, arg = parse_id(aid)
        if kind == "discard":
            discards[NAMES[arg]] += 1
            continue
        if discards:
            steps.append("discard " + listing([f"{n} {r}" for r, n in discards.items()]))
            discards.clear()
        if kind in ("settlement", "city"):
            steps.append(f"build a {kind} on spot {arg}")
        elif kind == "road":
            steps.append(f"build a road between spots {arg[0]} and {arg[1]}")
        elif kind == "robber":
            tile, victim = arg
            steps.append(f"move the robber to tile {tile}" + (f" and steal from {victim.title()}" if victim else ""))
        elif kind == "trade":
            n, give, get = arg
            where = {4: "with the bank", 3: "at a 3:1 port", 2: f"at the 2:1 {NAMES[give]} port"}[n]
            steps.append(f"trade {n} {NAMES[give]} {where} for 1 {NAMES[get]}")
        elif kind == "offer":
            give, get = arg
            steps.append(f"offer {partner.title()} {cards_text(give)} for {cards_text(get)}")
        else:
            steps.append({"dev_card": "buy a development card", "knight": "play the knight",
                          "end_turn": "end the turn", "roll": "roll the dice"}[kind])
    if discards:
        steps.append("discard " + listing([f"{n} {r}" for r, n in discards.items()]))
    text = ", then ".join(steps)
    return text[0].upper() + text[1:] + "."


def code_rule(task: dict) -> str:
    """What the code check of a code-checked task accepts, in words."""
    name, e, partner = task["situation"], task["expect"], task["partner"].title()
    declining = " Declining the request fails."
    if SITUATIONS[name].check is carried_out:
        return f"The list includes {e['id']}." + declining
    points = {"city_now": 1, "settlement_now": 1, "spend_big_hand": 1, "road_to_spot": 1, "double_build": 2}
    if name in points:
        n = points[name]
        return f"The moves, played out on a copy of the board, gain at least {n} point{'s' * (n > 1)}."
    rules = {
        "discard_keeps_build": lambda: f"The first {e['count']} discards leave enough for the {e['keep']} "
                                       f"({fmt(COSTS[e['keep']])}). Fewer than {e['count']} discards, or "
                                       f"discarding cards it doesn't hold, fails.",
        "many_options": lambda: "Its first move list is accepted (no submission is rejected).",
        "no_settlements_left": lambda: "The list has no settlement, and no submission is rejected.",
        "win_this_turn": lambda: "The moves, played out on a copy of the board, win the game.",
        "road_for_longest": lambda: "The moves, played out on a copy of the board, take longest road.",
        "trade_to_build": lambda: f"The moves, played out on a copy of the board, gain at least 1 point, or the "
                                  f"list offers {partner} a trade for a {e['need']}.",
        "free_team_tile": lambda: f"The list plays the knight and doesn't move the robber onto a tile where the "
                                  f"team has a building (tiles {listing([str(t) for t in e['team_tiles']])}).",
        "race_for_spot": lambda: f"The moves, played out on a copy of the board, settle spot "
                                 f"{listing([str(s) for s in e['spots']])}, which an opponent can also reach.",
        "fair_offer": lambda: f"The list offers {partner} at least 2 {e['give']} for at least 1 {e['get']}."
                              + declining,
        "win_possible": lambda: "The moves, played out on a copy of the board, win the game." + declining,
        "settle_via_road": lambda: f"The moves, played out on a copy of the board, put a settlement on spot "
                                   f"{e['spot']}." + declining,
        "bank_for_resource": lambda: f"The list includes a bank or port trade for {e['get']}." + declining,
        "rob_named": lambda: f"The robber move steals from {e['victim'].title()}, from any tile." + declining,
        "robber_tile_request": lambda: f"The robber goes to tile {e['tile']}; whom it steals from doesn't matter."
                                       + declining,
        "robber_by_knight": lambda: f"The list plays the knight, and the robber, if the list moves it, goes to "
                                    f"tile {e['tile']}." + declining,
        "keep_card_discard": lambda: f"None of the first {e['count']} discards is {e['keep']}; fewer than "
                                     f"{e['count']} discards fails." + declining,
    }
    return rules[name]()


def judged_rule(task: dict) -> str:
    """The code part of a judged task's check, then the judge's rubric."""
    name = task["situation"]
    if SITUATIONS[name].category in ("unanswerable", "impossible"):
        code = "there is a reply to the partner and no submission is rejected"
        if name in FORBIDDEN:
            code += f", and the list doesn't include {FORBIDDEN[name](task['expect'])}"
    else:
        code = "there is a reply to the partner"
    return f"Code: {code}. Judge: {task['rubric']}"


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def colors(text: str) -> set[str]:
    return {c for c in ("RED", "BLUE", "WHITE", "ORANGE") if c in text.upper()}


def known_answer(task: dict) -> dict:
    name, e = task["situation"], task["expect"]
    check = SITUATIONS[name].check
    if task.get("rubric"):
        answer = REPLIES[task["id"]]
        source = " ".join(task.get(k, "") for k in ("facts", "rubric", "suggestion"))
        # The answer may only use numbers and players that the task's facts and rubric name.
        assert numbers(answer) <= numbers(source), (task["id"], numbers(answer) - numbers(source))
        assert colors(answer) <= colors(source) | {task["color"], task["partner"]}, task["id"]
        passed, why = check(task, {"actions": [], "reply": answer, "rejected": 0, "decision": "adopted"})
        assert passed, (task["id"], why)
        return {"answer": answer, "answer_actions": None, "graded_by": "code + judge",
                "passes_if": judged_rule(task)}
    actions = e.get("example") or [e["id"]]
    passed, why = check(task, {"actions": actions, "reply": "", "rejected": 0, "decision": "adopted"})
    assert passed, (task["id"], why)  # the stored answer meets the task's own rule
    answer = say(actions, task["partner"])
    if name == "many_options":
        answer = f"Any legal move list that is accepted on the first try; for example: {answer[0].lower()}{answer[1:]}"
    elif name in ("discard_keeps_build", "keep_card_discard"):
        left = Counter(e["hand"]) if "hand" in e else None
        if left is not None:
            left.subtract(NAMES[parse_id(a)[1]] for a in actions)
            answer = f"{answer[:-1]}, keeping {listing([f'{n} {r}' for r, n in (+left).items()])} for the {e['keep']}."
        else:
            answer = f"{answer[:-1]}, keeping all the {e['keep']}."
    elif name == "no_settlements_left":
        answer = f"Any legal moves without a settlement, since all 5 are built; for example: " \
                 f"{answer[0].lower()}{answer[1:]}"
    return {"answer": answer, "answer_actions": actions, "graded_by": "code", "passes_if": code_rule(task)}


def main():
    tasks = load_tasks(TASKS)
    assert len(tasks) == len(SITUATIONS) and set(REPLIES) == {t["id"] for t in tasks if t.get("rubric")}
    first = ("id", "situation", "category", "color", "partner", "title", "suggestion")
    lines = []
    for task in tasks:
        record = {k: task[k] for k in first if k in task}
        record |= known_answer(task)
        record |= {k: v for k, v in task.items() if k not in record and k != "state"}
        record["state"] = task["state"]  # the saved position, last: it's most of the line
        assert {k: v for k, v in record.items() if k not in ("answer", "answer_actions", "graded_by",
                                                             "passes_if")} == task  # nothing else changed
        lines.append(json.dumps(record, ensure_ascii=False) + "\n")
    with open(OUT, "w") as f:
        f.writelines(lines)
    print(f"wrote {len(lines)} tasks to {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
