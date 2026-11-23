"""LLM players for Catanatron: a one-call baseline and a simple tool-using agent (PLAN.md §5-6).

Both act once per decision point (a setup placement, the moment before a roll when a development
card could be played, the main turn, a discard, an answer to a partner's trade offer) and return an
ordered list of action ids. An executor plays the list one engine action at a time, and asks again
only when a step is no longer legal or the list runs out before the decision is finished.

In 2 vs 2 games (teams=True) the partner is the player in the opposite seat, and partners may trade
with each other. The trade steps that need no choice are taken by rule, without a model call. When
both partners can read a plan (LLM players, or a person playing in the viewer) they share one team
plan: an LLM player rewrites it at any of its decisions. A person with an LLM partner suggests changes,
which the LLM player answers at its next decision; two people edit the plan directly. By default the team
plan is structured (team parts, and each partner's next build, needs and spares); with open hands,
each partner also sees the other's resource cards.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field

import openai
from catanatron import Color, Player
from catanatron.models.enums import ActionPrompt, ActionType
from catanatron.state_functions import get_player_freqdeck, player_has_rolled

from .actions import action_id, cards_text, is_action_id, normalize, offer_action, parse_id
from .analysis import (analyze_actions, analyze_discards, analyze_expansion, analyze_hands, analyze_partner_offers,
                       analyze_resources, analyze_threats, analyze_turns_to_win, close_race, compare_lists, hand)
from .llm import MODELS, Meter, as_input, call_args, force, function_calls, recoverable, respond, tool_output
from .models import effort_for
from .view import decision_point, decision_text, player_view, static_board_text

MAX_OFFERS = 2  # trade offers per turn, in 2 vs 2 games

RULES = """{header}

Scoring: settlement 1 VP; city 2 VP (replaces your settlement); longest road of 5+ segments 2 VP; largest army of 3+ played knights 2 VP; victory-point development card 1 VP.
Costs: road = wood + brick; settlement = wood + brick + sheep + wheat; city = 2 wheat + 3 ore; development card = sheep + wheat + ore.
Production: each roll of a tile's number gives every settlement on that tile 1 card and every city 2, except on the tile under the robber.
Building: a settlement needs an open spot (no building on it or on a neighbouring spot) connected to your roads, except during setup. Roads extend from your own roads and buildings and cannot pass {blocking}. Each player has 15 roads, 5 settlements and 4 cities to build; a city puts its settlement back in your supply.
Setup: in seat order, each player places a settlement and a road touching it; then, in reverse seat order, a second settlement and road, so the last player places twice in a row. Your second settlement gives you one card from each tile around it (none from the desert).
Robber: on a roll of 7, everyone holding more than 7 cards discards half, and the roller moves the robber onto a tile, blocking it, and steals a random card from a player with a building there. A knight does the same, without the discards.
Development cards: knight (see Robber; played knights count toward largest army), road building (build 2 roads for free), year of plenty (take any 2 resource cards from the bank), monopoly (name a resource: {monopoly_from} gives you all their cards of it), victory point (1 VP, counted automatically). Play at most one per turn, never on the turn you bought it.
{bank} 4:1; 3:1 with a 3:1 port; 2:1 for that resource with a 2:1 port. You use a port by having a settlement or city on one of its spots.

How you play: at each decision you submit an ordered list of action ids, and they are played in order. The first id must be one of the legal actions listed. Later ids may be actions that only become legal after the earlier steps (e.g. road@12-13 and then settlement@13), so plan the whole decision; on your turn, list everything you want to do, ending with end_turn. {step_fails}
Action ids: roll, end_turn, settlement@<spot>, city@<spot>, road@<spot>-<spot>, buy_dev_card, play_knight, play_road_building, play_monopoly:<resource>, play_year_of_plenty:<resource>+<resource>, robber@<tile letter>:steal_<color> (or robber@<tile letter> if nobody can be robbed, e.g. robber@E), discard:<resource>, trade:<count><give>><get> (e.g. trade:4wood>brick). Resources: wood, brick, sheep, wheat, ore.
You see public information and {seen}; {hidden}, the deck order and future rolls are hidden.
{plan}"""

SOLO = {
    "header": "You are playing Settlers of Catan as {color} against three computer opponents. The first player to "
              "{vps_to_win} victory points wins.",
    "blocking": "an opponent's building",
    "bank": "Trading: with the bank only,",
    "seen": "your own cards only",
    "hidden": "opponents' hands",
    "monopoly_from": "every other player",
}
TEAM = {
    "header": "You are playing Settlers of Catan 2 vs 2, as {color}. You and {partner}, sitting opposite you, are a "
              "team against {opponents}. Your team wins as soon as either of you reaches {vps_to_win} victory "
              "points, so {partner} winning is as good as you winning: help whichever of you is closer, and don't "
              "rob or block {partner}.",
    "blocking": "another player's building, even your partner's",
    "bank": "Trading with the bank:",
    "seen": "your own cards only",
    "hidden": "the other players' hands (your partner's included)",
    "monopoly_from": "every other player, {partner} included,",  # Catanatron's monopoly takes from all three
}
OPEN_HANDS = {  # 2 vs 2 with open hands: partners see each other's resource cards
    "seen": "your own cards, plus {partner}'s resource cards (shown after yours)",
    "hidden": "the opponents' hands, {partner}'s development cards",
}
CHAT_HANDS = {  # a person partner who chats with this player shares their resource cards with it
    "seen": "your own cards, plus {partner}'s resource cards (shown after yours; {partner} shares them with you while "
            "you chat, {mine})",
    "hidden": "the opponents' hands, {partner}'s development cards",
}
CHAT_HIDDEN_HANDS = {  # a person partner who chats with this player but keeps their cards to themselves
    "seen": "your own cards{mine}",
    "hidden": "the other players' hands ({partner}'s included: they keep their cards to themselves, though they may "
              "tell you about them in the chat)",
}
CHAT_MINE = {  # whether the person sees this player's cards on their screen, by whether it sees theirs
    (True, False): "but can't see yours", (True, True): "and sees yours on their screen",
    (False, False): " only", (False, True): " (and {partner} sees yours on their screen)",
}


def chat_hands(sees: bool, shown: bool) -> dict:
    """What a player whose person partner chats with it sees: the person's resource cards if they share them
    (`sees`); `shown`: the person sees this player's cards on their screen."""
    parts = CHAT_HANDS if sees else CHAT_HIDDEN_HANDS
    return {**parts, "seen": parts["seen"].replace("{mine}", CHAT_MINE[sees, shown])}
OPEN_HANDS_TRADING = " You see {partner}'s cards, so ask only for cards they hold."
TRADING = ("Trading with your partner: on your turn, after rolling, you may offer {partner} a trade with "
           "offer:<give>><get>, e.g. offer:1wood>2ore or offer:1wood+1brick>1wheat. Cards can't be given away for "
           "nothing, but a lopsided offer is allowed. {after_offer} At most {max_offers} offers per turn. When "
           "{partner} offers you a trade, answer with accept_trade or reject_trade. You can't trade with your "
           "opponents.")
LIST_GOES_ON = ("If {partner} accepts, the trade happens at once and your list goes on; if not, your list goes on "
                "anyway, and a later step that needed the cards won't be legal.")
ASKED_AFTER_ANSWER = ("If {partner} accepts, the trade happens at once; either way you are then asked again, with "
                      "the answer, to plan the rest of your turn.")
# What happens when a step of a list can't be played, by the player's calls per decision: the baseline has one, so
# the fallback (LLMPlayer.fallback) plays the rest; a player with more calls is asked again while they last.
DEFAULT_MOVES = "default moves (end_turn when it is legal, otherwise the first legal action listed)"
ONE_CALL = ("You get one model call per decision: if a step turns out not to be legal when its turn comes, or your "
            "list ends before the decision is finished, the rest of the decision is played by " + DEFAULT_MOVES + ".")
MORE_CALLS = ("If a step turns out not to be legal when its turn comes, or your list ends before the decision is "
              "finished, you will be asked again, up to {model_calls} model calls per decision{close_race}; after "
              "that, the rest of the decision is played by " + DEFAULT_MOVES + ".")
CLOSE_RACE_CALLS = " ({close_calls} once a player is within 2 points of winning)"
NEW_INFO = (" You are also asked again after your partner answers a trade offer and after your robber steals a "
            "card, with what happened, while calls last.")
OWN_PLAN = ("You can keep a short plan between decisions: when you submit, fill objective, observations and "
            "reconsider_if to change it, or leave them empty to keep the saved plan.")
TEAM_PLAN = ("You and {partner} keep one team plan, which you both see: when you submit, fill objective, observations "
             "and reconsider_if to rewrite it, or leave them empty to keep it. Either of you can rewrite it at any of "
             "your decisions{when_offered}, so use it to coordinate: who is going for what{trade_cards} and which of "
             "you to push toward the win. A rewrite replaces the whole plan, so keep {partner}'s part unless it is "
             "out of date.")
PLAN_TRADE_PARTS = {"when_offered": ", including when you answer an offer",
                    "trade_cards": ", which cards you could trade each other,"}
STRUCTURED_PLAN = (
    "You and {partner} keep one team plan, which you both see. It has two team parts, strategy (which of you goes for "
    "the win, and how the other helps) and threats (the opponent closest to winning, and how you slow them), and a "
    "part for each of you: next (your next build or goal), needs (the cards it takes that you lack) and spares (cards "
    "you could give away). When you submit, fill only the fields whose content has changed, in a few words each, and "
    "leave the others empty to keep them; my_next, my_needs and my_spares are your part. Either of you can change "
    "the team parts at any of your decisions{when_offered}.{read_before_offering}")
STRUCTURED_TRADE_PARTS = {
    "when_offered": ", including when you answer an offer",
    "read_before_offering": " Before offering {partner} a trade, read their needs and spares: ask for cards they "
                            "can spare, and offer cards they need.",
}
TEAM_PARTS = ("strategy", "threats")  # a structured team plan's parts for the whole team
OWN_PARTS = ("next", "needs", "spares")  # and each partner's own part, stored as next:RED and so on
PERSON_PARTNER = (" {partner} is a person, not a program. They read the team plan on their screen but don't edit it: "
                  "they suggest changes, which your prompt shows until you answer them. Answer each suggestion the next "
                  "time you submit: adopt it unless it would clearly cost your team the game, change the plan to "
                  "match{their_part}, and tell {partner} what you did, or why not, in suggestion_reply.")
THEIR_PART = ", including {partner}'s part (partner_next, partner_needs, partner_spares) when they tell you about it"
CHAT_PARTNER = (" {partner} is a person, not a program, and chats with you in a side panel instead of suggesting "
                "changes. There you answer them right away, draw on the board, {chat_help} and change the team plan "
                "with them; your prompt shows the team plan and your latest chat lines. At your own decisions you "
                "play your own seat: follow what you agreed in the chat unless the board has changed{their_part}.")
CHAT_HELP = {True: "propose moves for their seat (played only if they press Confirm)",
             False: "advise them on their moves (their cards are hidden from you, so they make the moves themselves)"}
CHAT_PART = ", and keep {partner}'s part (partner_next, partner_needs, partner_spares) up to date with what they tell you"
SUGGESTION_DECISIONS = ("adopted", "partly adopted", "declined")


def system_prompt(game, color, partner=None, shared_plan: bool = False, partner_is_person: bool = False,
                  trading: bool = True, structured: bool = False, open_hands: bool = False,
                  model_calls: int = 1, board_analysis: bool = False, asked_after_new_info: bool = False,
                  close_race_calls: int | None = None, chat: bool = False, chat_sees_hand: bool = True,
                  chat_shows_hand: bool = False) -> str:
    """Rules, then the board. Fixed for the whole game, so the API can cache it. In 2 vs 2 games with
    trading off, the prompt says nothing about trading with the partner. `model_calls` (per decision) decides
    what the rules say happens when a step can't be played; board_analysis adds each spot's pip total. `chat`: the
    person partner chats with this player instead of suggesting plan changes; `chat_sees_hand`: they share their
    cards with it (else it only advises them); `chat_shows_hand`: they see this player's cards on their screen."""
    values = {"color": color.value, "vps_to_win": game.vps_to_win}
    parts = SOLO
    chat = chat and partner is not None and partner_is_person
    if partner is not None:
        others = [c.value for c in game.state.colors if c not in (color, partner)]
        values |= {"partner": partner.value, "opponents": " and ".join(others), "max_offers": MAX_OFFERS}
        parts = TEAM if trading else {**TEAM, "bank": SOLO["bank"]}
        if open_hands:
            parts = {**parts, **OPEN_HANDS}
        elif chat:
            parts = {**parts, **chat_hands(chat_sees_hand, chat_shows_hand)}
    if shared_plan and structured:
        extra = STRUCTURED_TRADE_PARTS if trading else dict.fromkeys(STRUCTURED_TRADE_PARTS, "")
        plan = STRUCTURED_PLAN.format(**values, **{key: part.format(**values) for key, part in extra.items()})
    elif shared_plan:
        plan = TEAM_PLAN.format(**values, **(PLAN_TRADE_PARTS if trading else dict.fromkeys(PLAN_TRADE_PARTS, "")))
    else:
        plan = OWN_PLAN
    if shared_plan and chat:
        plan += CHAT_PARTNER.format(**values, chat_help=CHAT_HELP[chat_sees_hand],
                                    their_part=CHAT_PART.format(**values) if structured else "")
    elif shared_plan and partner_is_person:
        plan += PERSON_PARTNER.format(**values, their_part=THEIR_PART.format(**values) if structured else "")
    close_race = CLOSE_RACE_CALLS.format(close_calls=close_race_calls) if close_race_calls else ""
    step_fails = ONE_CALL if model_calls <= 1 else MORE_CALLS.format(model_calls=model_calls, close_race=close_race)
    asked_after_new_info = asked_after_new_info and model_calls > 1
    if asked_after_new_info:
        step_fails += NEW_INFO
    text = RULES.format(**{key: part.format(**values) for key, part in parts.items()}, plan=plan,
                        step_fails=step_fails)
    if partner is not None and trading:
        sees = open_hands or (chat and chat_sees_hand)
        after_offer = (ASKED_AFTER_ANSWER if asked_after_new_info else LIST_GOES_ON).format(**values)
        text += "\n" + TRADING.format(**values, after_offer=after_offer) + (
            OPEN_HANDS_TRADING.format(**values) if sees else "")
    return text + "\n\n" + static_board_text(game, board_analysis)


def team_plan_fields(colors) -> dict:
    """The empty fields of a structured team plan: the team parts, then each partner's part."""
    return dict.fromkeys([*TEAM_PARTS, *(f"{part}:{c.value}" for c in colors for part in OWN_PARTS)], "")


def structured_plan_text(label: str, fields: dict, color, partner) -> str:
    """A structured team plan as the prompt shows it: one line per team part, one per partner."""
    if not any(fields.values()):
        return f"{label}: none yet"
    lines = [f"{label}:"] + [f"- {part}: {fields.get(part) or 'not set'}" for part in TEAM_PARTS]
    for c, tag in ((color, "you"), (partner, "your partner")):
        lines.append(f"- {c.value} ({tag}): " + "; ".join(
            f"{part}: {fields.get(f'{part}:{c.value}') or 'not set'}" for part in OWN_PARTS))
    return "\n".join(lines)


def _tool(name: str, description: str, properties: dict | None = None) -> dict:
    """A strict function tool: every field required, no extra fields."""
    properties = properties or {}
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "properties": properties, "required": list(properties),
                           "additionalProperties": False}}


SUBMIT_ACTIONS = _tool(
    "submit_actions",
    "Submit your list for this decision. Final: the actions are played in order.",
    {
        "actions": {"type": "array", "items": {"type": "string"},
                    "description": "Action ids in order, e.g. [\"trade:4wood>brick\", \"road@12-13\", "
                                   "\"settlement@13\", \"end_turn\"]. The first must be legal right now."},
        "explanation": {"type": "string", "description": "One or two sentences: why this list."},
        "objective": {"type": "string", "description": "Your objective for the coming turns, or \"\" to keep the saved one."},
        "observations": {"type": "string", "description": "The facts behind that objective, or \"\" to keep the saved ones."},
        "reconsider_if": {"type": "string", "description": "What would make you change the objective, or \"\" to keep the saved one."},
    },
)
STRUCTURED_SUBMIT = _tool(  # submit_actions for a player that keeps a structured team plan
    "submit_actions",
    "Submit your list for this decision. Final: the actions are played in order.",
    {
        "actions": SUBMIT_ACTIONS["parameters"]["properties"]["actions"],
        "explanation": SUBMIT_ACTIONS["parameters"]["properties"]["explanation"],
        "strategy": {"type": "string", "description": "Team part: which of you goes for the win, and how the other "
                                                      "helps; \"\" to keep it."},
        "threats": {"type": "string", "description": "Team part: the opponent closest to winning, and how you slow "
                                                     "them; \"\" to keep it."},
        "my_next": {"type": "string", "description": "Your next build or goal, e.g. \"city on 12\"; \"\" to keep it."},
        "my_needs": {"type": "string", "description": "The cards your next build takes that you lack, e.g. "
                                                      "\"1 ore, 1 wheat\"; \"\" to keep it."},
        "my_spares": {"type": "string", "description": "Cards you could give your partner, e.g. \"2 wood\" or "
                                                       "\"none\"; \"\" to keep it."},
    },
)
PARTNER_PART = {  # with a person as partner, the LLM player also records the person's part of a structured plan
    "partner_next": {"type": "string", "description": "Your partner's next build or goal, as they told you; \"\" to "
                                                      "keep it."},
    "partner_needs": {"type": "string", "description": "The cards your partner says they need; \"\" to keep it."},
    "partner_spares": {"type": "string", "description": "The cards your partner says they can spare; \"\" to keep "
                                                        "it."},
}
SUGGESTION_ANSWER = {  # and answers the person's suggestions
    "suggestion_decision": {"type": "string", "enum": [*SUGGESTION_DECISIONS, ""],
                            "description": "Your answer to your partner's unanswered suggestions, or \"\" if there "
                                           "are none."},
    "suggestion_reply": {"type": "string", "description": "A sentence for your partner: what you changed in the plan, "
                                                          "or why not; \"\" if there are no suggestions."},
}


def submit_tool(structured: bool, person_partner: bool, suggestions: bool = True) -> dict:
    """submit_actions for this player: the plan fields it can fill, and with a person as partner, the fields to
    record the person's part and (unless they chat instead) answer their suggestions."""
    base = STRUCTURED_SUBMIT if structured else SUBMIT_ACTIONS
    if not person_partner:
        return base
    properties = {**base["parameters"]["properties"], **(PARTNER_PART if structured else {}),
                  **(SUGGESTION_ANSWER if suggestions else {})}
    return _tool("submit_actions", base["description"], properties)


ANALYZE_RESOURCES = _tool(
    "analyze_resources",
    "Your hand, expected production per resource, what each build still needs and roughly how many rounds "
    "that takes, your bank trade rates, your risk of discarding on a 7, where the robber is and whose "
    "production it blocks, and on your turn after rolling, "
    "points_this_turn: the lists of builds that score the most victory points this turn (cities, settlements, "
    "the roads that take longest road, a knight that takes largest army), with the bank trades each needs and "
    "whether it wins. No side effects.",
)
ANALYZE_EXPANSION = _tool(
    "analyze_expansion",
    "Open settlement spots you can reach within 3 roads, ranked, with the road ids to build and whether an "
    "opponent is as close. During setup: the best open spots. No side effects.",
)
ANALYZE_THREATS = _tool(
    "analyze_threats",
    "Who is closest to winning and how to slow them: every player's visible victory points and how far each is "
    "from winning, the longest-road and largest-army races, where the robber is now and whom it blocks, the "
    "robber moves that hurt the leading opponent most without blocking your team, and the open spots that "
    "opponent can reach soonest. No side effects.",
)
ANALYZE_ACTIONS = _tool(
    "analyze_actions",
    "Check a candidate list before submitting: walks the action ids in order and reports for each step its "
    "cost, any problem (not affordable, not legal, not connected, no pieces left) and its effect (production, "
    "VP, longest road and largest army, spots reached, robber impact, development-card odds), then the VP "
    "total and whether the hand left could be hit by a 7. No side effects.",
    {"actions": {"type": "array", "items": {"type": "string"}, "description": "Candidate action ids, in order."}},
)
COMPARE_LISTS_WITH_CHANCE = _tool(
    "compare_lists",
    "Compare 2 or 3 candidate lists for this decision side by side: whether each plays as written, the points it "
    "scores, the cards it leaves and the risk on a 7, the rounds to win after it for you and for the fastest "
    "opponent (analyze_turns_to_win's estimate, run on the position each list leaves), and, for any opponent "
    "within 3 points of winning, the chance it wins on its next turn after the list; with the same for ending "
    "your turn now. No side effects.",
    {"lists": {"type": "array", "items": {"type": "array", "items": {"type": "string"}},
               "description": "2 or 3 candidate lists of action ids, each as you would submit it."}},
)
COMPARE_LISTS = _tool(
    "compare_lists",
    "Compare 2 or 3 candidate lists for this decision side by side: whether each plays as written, the points it "
    "scores, the cards it leaves and the risk on a 7, and the rounds to win after it for you and for the fastest "
    "opponent (analyze_turns_to_win's estimate, run on the position each list leaves), with the race if you end "
    "your turn now. No side effects.",
    {"lists": {"type": "array", "items": {"type": "array", "items": {"type": "string"}},
               "description": "2 or 3 candidate lists of action ids, each as you would submit it."}},
)
ANALYZE_TURNS_TO_WIN = _tool(
    "analyze_turns_to_win",
    "How many rounds of rolls (one turn each) every player needs to reach the points to win, at their expected "
    "production with bank trades, and the builds that get them there, cheapest points first; then, for the "
    "opponent who needs the fewest, their next build, what they're short of, the robber move that blocks it "
    "without blocking your team, and the spot they plan to settle. Estimates from public information. No side "
    "effects.",
)
ANALYZE_HANDS = _tool(
    "analyze_hands",
    "Every other player's resource cards as public events show them (production, builds, trades, discards and "
    "the steals you took part in): exactly, or the cards they surely hold and the expected count of each; the "
    "chance each can pay for a road, settlement, city or development card now; and what a steal from each would "
    "likely get. For choosing whom to rob, whether a monopoly pays, or whether an opponent can build now. No "
    "side effects.",
)
ANALYZE_PARTNER_OFFERS = _tool(
    "analyze_partner_offers",
    "On your turn after rolling, in 2 vs 2: offers to your partner that would let either of you build. For you, "
    "the 1 or 2 cards a city, settlement or development card lacks, asked for cards that build doesn't use, with "
    "the build ids to list after the offer; for your partner, the cards the team plan says they need, if you can "
    "spare them. Each says whether your partner listed the cards asked for among their spares. No side effects.",
)
ANALYZE_DISCARDS = _tool(
    "analyze_discards",
    "When you must discard after a 7: the ways to discard the cards asked that keep your next builds closest, "
    "best first, each as the discard ids to submit, with the hand left and roughly how many rounds of rolls it "
    "needs for a city, a settlement, a development card and a road. At other times, what a 7 would cost you. "
    "No side effects.",
)


@dataclass(frozen=True)
class Budget:
    """Ceilings per decision point (PLAN.md §5.5). Re-plans within the same decision share them."""
    model_calls: int = 4
    analysis_calls: int = 6
    output_tokens: int = 4000  # includes reasoning tokens


MIN_CALL_TOKENS = 500  # don't start a model call with less output room than this
PLAN_FIELDS = ("objective", "observations", "reconsider_if")


@dataclass
class SavedPlan:
    """The plan a player keeps between decisions. In 2 vs 2 games where both partners can read it (LLM
    players and people, not bots), the two hold the same SavedPlan: one team plan, which either rewrites.
    A person can rewrite it from the viewer while their LLM partner is deciding, hence the lock."""
    game_id: str | None = None  # the game it belongs to
    fields: dict = field(default_factory=lambda: dict.fromkeys(PLAN_FIELDS, ""))
    by: Color | None = None  # who changed it last
    turn: int = 0  # the turn of that change, numbered as in the prompts
    changes: int = 0
    history: list[dict] = field(default_factory=list)  # each change: who, turn, the plan after it, what changed
    suggestions: list[dict] = field(default_factory=list)  # a person's suggested changes, and the answers
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.fields)

    def suggest(self, by: Color, turn: int, text: str) -> dict:
        """A person suggests a change; their LLM partner answers it at its next decision."""
        with self.lock:
            suggestion = {"id": len(self.suggestions) + 1, "by": by, "turn": turn, "text": text, "status": "pending",
                          "reply": "", "answered_by": None, "answered_turn": None}
            self.suggestions.append(suggestion)
            return dict(suggestion)

    def pending_for(self, color: Color) -> list[dict]:
        """The suggestions waiting for `color`'s answer: its partner's, not yet answered."""
        with self.lock:
            return [dict(s) for s in self.suggestions if s["status"] == "pending" and s["by"] != color]

    def answer(self, ids, by: Color, turn: int, decision: str, reply: str) -> None:
        with self.lock:
            for suggestion in self.suggestions:
                if suggestion["id"] in ids and suggestion["status"] == "pending":
                    suggestion.update(status=decision, reply=reply, answered_by=by, answered_turn=turn)

    def rewrite(self, by: Color, turn: int, values: dict, base: dict | None = None,
                via: str = "") -> tuple[list[str], list[str]]:
        """Set the given fields. `base` is the plan as the writer last saw it: a field that someone else
        changed since then keeps their version. `via` says where a change came from ("chat": an LLM player
        changed it while chatting with its partner). Returns (the fields changed, the fields kept)."""
        changed, kept = [], []
        with self.lock:
            for key, value in values.items():
                if key not in self.fields or value == self.fields[key]:
                    continue
                if base is not None and self.fields[key] != base.get(key):
                    kept.append(key)
                    continue
                self.fields[key] = value
                changed.append(key)
            if changed:
                self.by, self.turn, self.changes = by, turn, self.changes + 1
                self.history.append({"by": by, "turn": turn, "fields": dict(self.fields), "changed": changed,
                                     "kept": kept, "time": time.time(), **({"via": via} if via else {})})
        return changed, kept


class TeamMember:
    """What LLM players and people playing in the viewer have in common in 2 vs 2 games: the partner in
    the opposite seat, the team plan they share, the limit on trade offers, and the trade steps taken by
    rule. Bots aren't team members: they can't read a plan, so a partner of a bot keeps its plan to itself."""

    teams = False  # 2 vs 2: the partner is the player in the opposite seat
    team_plan = True  # 2 vs 2: share one plan with a partner who can read it (turn off to compare)
    trading = True  # 2 vs 2: partners may trade with each other (turn off to compare)
    structured_plan = True  # 2 vs 2: the team plan has fixed parts (off: free text, as a solo player's plan)
    open_hands = False  # 2 vs 2: partners see each other's resource cards

    def join_team(self, game) -> None:
        """Find the partner and the plan. Catanatron calls before() for each player in seat order, so the
        partner seated first starts the game's team plan and the other one joins it."""
        self.partner = None
        self.saved = SavedPlan(game.id if game is not None else None)
        self.shares_plan = False
        self.partner_is_person = False
        self.offers = Counter()  # trade offers made, per turn
        if game is None or not self.teams:
            return
        colors = game.state.colors
        self.partner = colors[(colors.index(self.color) + 2) % len(colors)]
        mate = next(p for p in game.state.players if p.color == self.partner)
        self.shares_plan = (self.team_plan and isinstance(mate, TeamMember) and mate.teams and mate.team_plan
                            and mate.structured_plan == self.structured_plan)
        self.partner_is_person = isinstance(mate, PersonPlayer)
        if self.shares_plan and mate.saved.game_id == game.id:
            self.saved = mate.saved  # the partner, seated earlier, already started this game's team plan
        elif self.shares_plan and self.structured_plan:
            self.saved = SavedPlan(game.id, team_plan_fields(sorted((self.color, self.partner), key=colors.index)))

    @property
    def structured(self) -> bool:
        """Whether this player keeps a structured team plan in this game."""
        return self.shares_plan and self.structured_plan

    def offers_left(self, game) -> int:
        """Trade offers this player may still make this turn: only in 2 vs 2 games, on its own turn."""
        state = game.state
        if self.partner is None or not self.trading or state.colors[state.current_turn_index] != self.color:
            return 0
        return max(0, MAX_OFFERS - self.offers[state.num_turns])

    def offer_closed(self, game) -> str:
        """Why this player can't offer its partner any trade right now, or "" if it can."""
        state = game.state
        if self.partner is None:
            return "Only partners trade, in 2 vs 2 games."
        if not self.trading:
            return "Trading between partners is off in this game."
        if (state.colors[state.current_turn_index] != self.color or state.current_prompt != ActionPrompt.PLAY_TURN
                or not player_has_rolled(state, self.color)):
            return "You can offer a trade on your turn, after rolling."
        if not self.offers_left(game):
            return f"No offers left this turn (at most {MAX_OFFERS})."
        return ""

    def offer_problem(self, game, give, get) -> str:
        """Why this player can't offer its partner these cards right now, or "" if it can. Catanatron
        never lists offers among the legal actions, so they are checked here."""
        state = game.state
        closed = self.offer_closed(game)
        if closed:
            return closed
        if not any(give) or not any(get):
            return "An offer needs cards on both sides."
        if any(g and w for g, w in zip(give, get)):
            return "You can't give and ask for the same resource."  # Catanatron refuses such an offer
        if any(have < n for have, n in zip(get_player_freqdeck(state, self.color), give)):
            return "You don't hold the cards you offer."
        return ""

    def team_trade_rule(self, game, playable_actions):
        """The trade steps that need no choice, or None. Catanatron also asks the offering player to
        answer its own offer; offers from anyone but the partner are declined (only partners trade);
        and once everyone has answered, an offer the partner accepted is confirmed with the partner,
        and any other is called off."""
        state = game.state
        if state.current_prompt == ActionPrompt.DECIDE_TRADE:
            if state.colors[state.current_trade[10]] == self.partner and self.trading:
                return None  # the partner's offer: this player decides
            return next(a for a in playable_actions if a.action_type == ActionType.REJECT_TRADE)
        if state.current_prompt == ActionPrompt.DECIDE_ACCEPTEES:
            for action in playable_actions:
                if action.action_type == ActionType.CONFIRM_TRADE and action.value[10] == self.partner:
                    return action
            return next(a for a in playable_actions if a.action_type == ActionType.CANCEL_TRADE)
        return None


NEEDS_A_LIST = ("analyze_actions", "compare_lists")  # analyses of candidate lists: none run before there are some
# The agent used compare_lists about once a game, and submitted the list it ranked best 96% of the times it did
COMPARE_POINTER = (" On your turn after rolling, when more than one list makes sense, compare them with "
                   "compare_lists before you submit.")
# The agent's lead over baseline_analyses on seeds 3000-3199 came from close races: 81 wins to 67 where a team
# leader and an opponent reached 8+ points, 88 each elsewhere
CLOSE_RACE_POINTER = (" A player is within 2 points of winning. Before you submit, compare with compare_lists the "
                      "lists that could win now and the lists that slow the opponent closest to winning: the "
                      "robber on the tile they need most, the spot they're heading for, longest road.")


class LLMPlayer(TeamMember, Player):
    """Shared machinery: decision points, the plan executor, budgets, the fallback and the trace."""

    LABEL = "LLM player"
    DEFAULT_BUDGET = Budget()
    TASK = ""
    STOPS_FOR_NEW_INFO = False  # whether the stop_after_new_info setting applies (the agent's)
    GROWS_IN_CLOSE_RACES = False  # whether the close_race_budget setting applies (the agent's)

    @property
    def race_budget(self) -> Budget | None:
        """The budget of a decision in a close race, if larger: two more model calls, four more analyses and
        twice the generated tokens (6, 10 and 8,000 for the agent's default)."""
        if not (self.GROWS_IN_CLOSE_RACES and self.close_race_budget):
            return None
        b = self.budget
        return Budget(b.model_calls + 2, b.analysis_calls + 4, b.output_tokens * 2)

    def __init__(self, color, model: str | None = None, effort: str = "low", budget: Budget | None = None,
                 responder=respond, teams: bool = False, team_plan: bool = True, trading: bool = True,
                 structured_plan: bool = True, open_hands: bool = False, threats: bool = True,
                 board_analysis: bool = False, trade_builds: bool = True, knight_robber: bool = True,
                 discards: bool = True, partner_offers: bool = True, hands: bool = True,
                 turns_to_win: bool = True, prompt_analyses: bool = True, compare_lists: bool = True,
                 stop_after_new_info: bool = True, compare_pointer: bool = False,
                 close_race_pointer: bool = False, win_chance: bool = False, close_race_budget: bool = False):
        super().__init__(color)
        self.model = model or MODELS[0]
        self.effort = effort_for(self.model, effort)  # "" for a model that sets its own (Kimi, Claude via Anthropic)
        self.budget = budget or self.DEFAULT_BUDGET
        self.responder = responder  # respond(meter, **kwargs); tests pass an offline stand-in
        self.teams = teams  # 2 vs 2: the partner is the player in the opposite seat
        self.team_plan, self.trading = team_plan, trading
        self.structured_plan, self.open_hands = structured_plan, open_hands
        self.threats = threats  # the agent's analyze_threats tool
        self.discards = discards  # and its analyze_discards tool
        self.partner_offers = partner_offers  # and analyze_partner_offers (2 vs 2, with trading)
        self.hands = hands  # and analyze_hands
        self.turns_to_win = turns_to_win  # and analyze_turns_to_win
        self.prompt_analyses = prompt_analyses  # the agent: the analyses that need no input, in its prompt
        self.compare_lists = compare_lists  # and its compare_lists tool
        self.stop_after_new_info = stop_after_new_info  # and asking it again after an answered offer or a steal
        self.compare_pointer = compare_pointer  # and its task text sending it to compare_lists on main turns
        self.close_race_pointer = close_race_pointer  # and, in a close race, to lists that win or slow the leader
        self.win_chance = win_chance  # and compare_lists' chance that an opponent wins on its next turn
        self.close_race_budget = close_race_budget  # and a larger budget in close races
        self.board_analysis = board_analysis  # the prompt's analysis of the board (view.py); off: state only
        self.trade_builds = trade_builds  # with it: the prompt lists the builds one bank trade away
        self.knight_robber = knight_robber  # and, with a knight to play, the robber moves it leads to
        self.before(None)

    def before(self, game):
        """Catanatron calls this once per game, before the first action, for each player in seat order."""
        self.queue: list[str] = []
        self.point = None
        self.news_since: tuple | None = None  # (what, record index) of a step whose result is news
        self.in_close_race = False  # whether some player was within 2 points of winning when this decision began
        self.point_budget = self.budget  # this decision's budget: larger in a close race (race_budget)
        self.used = Counter()
        self.stats = Counter()
        self.trace: list[dict] = []
        self.current: dict | None = None  # the decision being worked on right now (read by the viewer)
        self.latencies: list[float] = []
        self.meter = Meter()
        self.served = Counter()  # the model names in the replies, per call: what actually answered
        self.join_team(game)
        self.memory = self.saved.fields  # the plan's fields: one dict for both partners when they share it
        self.plan_seen = 0  # changes to the plan already shown to this player
        self.plan_base = dict(self.memory)  # the plan as this player last saw it
        self.shown_suggestions: list[dict] = []  # the partner's suggestions in this decision's prompt
        self.chat_partner = False  # the person in the partner seat chats with this player (attach_chat)
        self.chat_sees_hand, self.chat_shows_hand = True, False  # what that person shares (attach_chat)
        self.chat_lines: list[str] = []  # that chat, as "RED: ..." lines (written by the viewer's chat)
        self.submit_tool = submit_tool(self.structured, self.shares_plan and self.partner_is_person)
        self.system_prompt = self._system_prompt(game) if game is not None else ""
        self.cache_key = f"catan-{game.seed}-{self.color.value}" if game is not None else None

    def decide(self, game, playable_actions):
        ruled = self._trade_by_rule(game, playable_actions)
        if ruled is not None:
            self.stats["forced"] += 1
            return ruled
        if len(playable_actions) == 1:
            self.stats["forced"] += 1
            return playable_actions[0]
        legal = {action_id(game, a): a for a in playable_actions}
        point = decision_point(game, self.color)
        if point != self.point:
            self.point, self.queue, self.used = point, [], Counter()
            self.news_since = None
            self.in_close_race = close_race(game, self.color)
            self.point_budget = (self.race_budget or self.budget) if self.in_close_race else self.budget
            self.stats["decision_points"] += 1
            self.stats["close_race_decisions"] += self.in_close_race
        note = self._new_info_note(game)
        if note:
            pass  # the queue was dropped: plan again, with what happened
        elif self.queue:
            step = self.queue.pop(0)
            action = self._resolve(game, legal, step)
            if action is not None:
                self.stats["planned_steps"] += 1
                return self._take(game, action)
            note = f"The next step of your list, {step}, is not legal now. Plan the rest of this decision again."
            self.queue = []
            self.stats["replans"] += 1
        elif self.used["accepted"]:
            note = "Your list ran out before this decision was finished. Continue from here."
            self.stats["replans"] += 1

        started = time.perf_counter()
        entry = {"point": list(point), "turn": game.state.num_turns + 1,  # numbered as in the prompts
                 "note": note, "steps": [], "started": time.time()}
        self.current = entry
        try:
            plan = self.plan(game, playable_actions, legal, note, entry) if self._can_call() else None
        finally:
            self.current = None
        if plan:
            self.queue = plan[1:]
            entry["plan"] = plan
            action = self._take(game, self._resolve(game, legal, plan[0]))
            self.stats["planned_steps"] += 1
        else:
            action = self.fallback(playable_actions)
            entry["fallback"] = action_id(game, action)
            self.stats["fallbacks"] += 1
        entry["seconds"] = round(time.perf_counter() - started, 2)
        self.latencies.append(entry["seconds"])
        self.trace.append(entry)
        return action

    @staticmethod
    def fallback(playable_actions):
        """Weak and deterministic (PLAN.md §5.6): end the turn if possible, else the engine's first option."""
        for action in playable_actions:
            if action.action_type == ActionType.END_TURN:
                return action
        return playable_actions[0]

    def plan(self, game, playable_actions, legal: dict, note: str, entry: dict) -> list[str] | None:
        raise NotImplementedError

    # ---- trades between partners (2 vs 2) ----

    def _trade_by_rule(self, game, playable_actions):
        """The trade steps that need no model call (see TeamMember.team_trade_rule), or None."""
        if (game.state.current_prompt == ActionPrompt.DECIDE_ACCEPTEES and self.queue
                and self.queue[0].startswith(("confirm_trade", "cancel_trade"))):
            self.queue.pop(0)  # the list named the step the rule takes
        return self.team_trade_rule(game, playable_actions)

    def _offer(self, game, aid: str):
        """The engine action for an offer id, if this player can make that offer right now; else None."""
        kind, arg = parse_id(aid)
        if kind != "offer" or self.offer_problem(game, *arg):
            return None
        return offer_action(self.color, *arg)

    def _resolve(self, game, legal: dict, aid: str):
        """The engine action for an id: a legal action, or an offer that can be made now. None if neither."""
        return legal.get(aid) or self._offer(game, aid)

    def _new_info_note(self, game) -> str:
        """If an offer this player made has been answered, or its robber has stolen, since its last step: the
        queue is dropped and the note says what happened, so the model plans the rest with it ("" otherwise). Only
        for a player that stops for new information, with calls left, and with more to do than roll."""
        if self.news_since is None:
            return ""
        kind, index = self.news_since
        records = game.state.action_records[index:]
        if not records or (kind == "offer" and game.state.is_resolving_trade):
            return ""  # not played, or not answered yet
        self.news_since = None
        if (not (self.STOPS_FOR_NEW_INFO and self.stop_after_new_info) or not self.queue
                or [normalize(s) for s in self.queue] == ["roll"] or not self._can_call()):
            return ""
        if kind == "steal":
            victim, stolen = records[0].action.value[1], records[0].result
            text = (f"You stole 1 {stolen.lower()} from {victim.value}." if stolen
                    else f"Your robber stole nothing from {victim.value}.")
        else:
            confirmed = next((r for r in records if r.action.action_type == ActionType.CONFIRM_TRADE
                              and r.action.color == self.color), None)
            if confirmed is not None:
                give, get = confirmed.action.value[:5], confirmed.action.value[5:10]
                text = (f"{confirmed.action.value[10].value} accepted your offer: you gave {cards_text(give)} and "
                        f"got {cards_text(get)}.")
            else:
                text = f"{self.partner.value if self.partner else 'Nobody'} declined your offer."
        self.queue = []
        self.stats["replans"] += 1
        self.stats["stops_for_new_info"] += 1
        return f"{text} Plan the rest of this decision again."

    def _take(self, game, action):
        if action.action_type == ActionType.OFFER_TRADE:
            self.offers[game.state.num_turns] += 1
            self.stats["offers"] += 1
            self.news_since = ("offer", len(game.state.action_records))  # its answer is news
        elif action.action_type == ActionType.MOVE_ROBBER and action.value[1] is not None:
            self.news_since = ("steal", len(game.state.action_records))  # so is the card it steals
        return action

    def _legal_ids(self, game, legal: dict, ids) -> set[str]:
        """The legal ids, plus the list's first step if it is an offer that can be made now."""
        first = normalize(ids[0]) if ids else ""
        return set(legal) | ({first} if self._offer(game, first) is not None else set())

    def plan_label(self) -> str:
        """How the prompt introduces the saved plan. A team plan says who changed it last and when, and
        points out a change the partner made after this player's last decision."""
        if not self.shares_plan:
            return "Your saved plan"
        saved, label = self.saved, f"Team plan (shared with {self.partner.value}, your partner"
        news = [change for change in saved.history[self.plan_seen:]
                if change["by"] != self.color or change.get("via") == "chat"]
        if news and news[-1]["by"] == self.color:  # changed in this player's chat with its partner
            label += (f"; you changed it in your chat with {self.partner.value} on turn {news[-1]['turn']}, after "
                      "your last decision")
        elif news:
            label += f"; {news[-1]['by'].value} changed it on turn {news[-1]['turn']}, after your last decision"
        elif saved.by == self.color:
            label += f"; you last changed it on turn {saved.turn}"
        elif saved.by is not None:
            label += f"; {saved.by.value} last changed it on turn {saved.turn}"
        return label + ")"

    @property
    def sees_partner_hand(self) -> bool:
        """Open hands, or a person partner who chats with this player and shares their cards with it."""
        return (self.open_hands or (self.chat_partner and self.chat_sees_hand)) and self.partner is not None

    def attach_chat(self, game, sees_hand: bool = True, shown_hand: bool = False) -> None:
        """The person in the partner seat chats with this player (partner.py's teammate mode). Its prompt
        says so and shows the latest chat lines. `sees_hand`: the person shares their resource cards with
        it, one way; `shown_hand`: the person sees this player's cards on their screen. Call once the game
        has started, and again when the person changes what they share."""
        self.chat_partner, self.chat_sees_hand, self.chat_shows_hand = True, sees_hand, shown_hand
        self.submit_tool = submit_tool(self.structured, self.shares_plan and self.partner_is_person, suggestions=False)
        self.system_prompt = self._system_prompt(game, chat=True, chat_sees_hand=sees_hand, chat_shows_hand=shown_hand)

    def _system_prompt(self, game, **chat) -> str:
        """The system prompt with this player's settings; `chat`: system_prompt's chat arguments."""
        return system_prompt(game, self.color, self.partner, self.shares_plan, self.partner_is_person,
                             self.trading, self.structured, self.open_hands and self.partner is not None,
                             model_calls=self.budget.model_calls, board_analysis=self.board_analysis,
                             close_race_calls=self.race_budget and self.race_budget.model_calls,
                             asked_after_new_info=self.STOPS_FOR_NEW_INFO and self.stop_after_new_info, **chat)

    def chat_text(self, limit: int = 6) -> str:
        lines = list(self.chat_lines)[-limit:]
        return (f"Your latest chat with {self.partner.value} (oldest first):\n"
                + "\n".join(f"- {line}" for line in lines))

    def suggestions_text(self) -> str:
        """The person's unanswered suggestions, as the prompt shows them after the team plan."""
        partner = self.partner.value
        lines = [f"Suggestions from {partner} (your partner, a person) that you haven't answered:"]
        lines += [f'- turn {s["turn"]}: "{s["text"]}"' for s in self.shown_suggestions]
        their_part = f", and use partner_next, partner_needs and partner_spares for what {partner} tells you about " \
                     "themselves" if self.structured else ""
        lines.append(f"Answer them when you submit: set suggestion_decision ({', '.join(SUGGESTION_DECISIONS)}) and "
                     f"write suggestion_reply. To adopt one, change the plan to match{their_part}.")
        return "\n".join(lines)

    @property
    def offers_partner_tool(self) -> bool:
        """Whether analyze_partner_offers is on: its setting, in a 2 vs 2 game with trading."""
        return self.partner_offers and self.partner is not None and self.trading

    def analysis_tools(self) -> list[dict]:
        """The analysis tools this player's settings turn on, in the order the agent is offered them."""
        optional = [ANALYZE_THREATS] if self.threats else []
        optional += [ANALYZE_HANDS] if self.hands else []
        optional += [ANALYZE_TURNS_TO_WIN] if self.turns_to_win else []
        optional += [ANALYZE_DISCARDS] if self.discards else []
        optional += [ANALYZE_PARTNER_OFFERS] if self.offers_partner_tool else []
        return [ANALYZE_RESOURCES, ANALYZE_EXPANSION, *optional, ANALYZE_ACTIONS,
                *([COMPARE_LISTS_WITH_CHANCE if self.win_chance else COMPARE_LISTS] if self.compare_lists else [])]

    def analyses(self, game, legal: dict | None) -> dict:
        """Each analysis tool that is on, as a function of a call's arguments, for this decision."""
        offers = self.offers_left(game)
        shown = hand(game, self.partner) if self.sees_partner_hand else None
        functions = {
            "analyze_resources": lambda args: analyze_resources(game, self.color, partner=self.partner),
            "analyze_expansion": lambda args: analyze_expansion(game, self.color, partner=self.partner),
            "analyze_threats": lambda args: analyze_threats(game, self.color, partner=self.partner),
            "analyze_hands": lambda args: analyze_hands(game, self.color, partner=self.partner, partner_hand=shown),
            "analyze_turns_to_win": lambda args: analyze_turns_to_win(game, self.color, partner=self.partner,
                                                                 partner_hand=shown),
            "analyze_discards": lambda args: analyze_discards(game, self.color, partner=self.partner),
            "analyze_partner_offers": lambda args: analyze_partner_offers(
                game, self.color, self.partner, plan=dict(self.memory), offers_left=offers, partner_hand=shown),
            "analyze_actions": lambda args: analyze_actions(
                game, self.color, args.get("actions") or [],
                self._legal_ids(game, legal or {}, args.get("actions") or []), partner=self.partner,
                offers_left=offers, partner_hand=shown),
            "compare_lists": lambda args: compare_lists(
                game, self.color, args.get("lists") or [],
                [self._legal_ids(game, legal or {}, ids) for ids in args.get("lists") or []],
                partner=self.partner, offers_left=offers, partner_hand=shown, win_chance=self.win_chance),
        }
        return {tool["name"]: functions[tool["name"]] for tool in self.analysis_tools()}

    @property
    def shows_analyses(self) -> bool:
        """Whether the prompt shows the analyses that need no input: always for AnalysesBaselinePlayer, and for the
        agent with its prompt_analyses setting."""
        return False

    def analyses_section(self, game) -> str:
        """The analyses that need no input, run for this decision, as the prompt shows them after the decision, or
        "" if this player doesn't show them. A result that only says the analysis doesn't apply now (a discard
        ranking when not discarding, offers off the player's turn) is left out."""
        if not self.shows_analyses:
            return ""
        entry, shown, lines = self.current, [], []
        for name, run in self.analyses(game, None).items():
            if name in NEEDS_A_LIST:
                continue
            try:
                result = run({})
            except Exception as error:  # a bug in one analysis shouldn't end the game: counted, traced
                self.stats["tool_errors"] += 1
                if entry is not None:
                    entry["steps"].append({"type": "tool_error", "name": name,
                                           "error": traceback.format_exc(limit=-4)[-1500:]})
                result = {"error": f"{name} failed ({type(error).__name__}); decide without it."}
            if result.get("discarding_now") is False or set(result) <= {"note", "partner"}:
                continue  # it only says it doesn't apply now
            shown.append(name)
            lines.append(f"{name}: {json.dumps(result)}")
        self.stats["analyses_in_prompt"] += len(shown)
        if entry is not None:
            entry["analyses_in_prompt"] = shown
        return "ANALYSES of this position (from public information and your own cards):\n" + "\n".join(lines)

    def messages(self, game, playable_actions, note: str) -> list[dict]:
        with self.saved.lock:  # a person may be suggesting a change from the viewer
            label = self.plan_label()
            self.plan_base, self.plan_seen = dict(self.memory), self.saved.changes
        self.shown_suggestions = self.saved.pending_for(self.color) if self.partner_is_person else []
        block = (structured_plan_text(label, self.plan_base, self.color, self.partner)
                 if self.structured else None)
        view = player_view(game, self.color, self.plan_base, self.partner, label, plan_block=block,
                           partner_hand=hand(game, self.partner) if self.sees_partner_hand else None,
                           board_analysis=self.board_analysis)
        if self.shown_suggestions:
            view += "\n" + self.suggestions_text()
        if self.chat_partner and self.chat_lines:
            view += "\n" + self.chat_text()
        decision = decision_text(game, self.color, playable_actions, note, self.partner, self.offers_left(game),
                                 board_analysis=self.board_analysis, trade_builds=self.trade_builds,
                                 knight_robber=self.knight_robber)
        analyses = self.analyses_section(game)
        user = "\n\n".join([view, decision, *([analyses] if analyses else []), self.TASK])
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}]

    def _can_call(self) -> bool:
        return (self.used["model_calls"] < self.point_budget.model_calls
                and self.point_budget.output_tokens - self.used["output_tokens"] >= MIN_CALL_TOKENS)

    def _call(self, entry: dict, **kwargs):
        """One metered model call inside this decision point's budget. None if over budget or the API failed."""
        if not self._can_call():
            return None
        room = self.point_budget.output_tokens - self.used["output_tokens"]
        extra = {"reasoning": {"effort": self.effort}} if self.effort else {}
        before = self.meter.snapshot()
        self.used["model_calls"] += 1
        try:
            resp = self.responder(self.meter, model=self.model, max_output_tokens=room,
                                  prompt_cache_key=self.cache_key, **extra, **kwargs)
        except openai.APIError as error:
            if not recoverable(error):  # configuration errors (bad key or model) still raise
                raise
            self.stats["api_errors"] += 1
            entry["steps"].append({"type": "api_error", "error": f"{type(error).__name__}: {error}"[:300]})
            return None
        spent = self.meter.since(before)
        if getattr(resp, "model", None):
            self.served[str(resp.model)] += 1
        self.used["output_tokens"] += spent["output_tokens"]
        entry["steps"].append({"type": "model_call", **{k: spent[k] for k in (
            "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "seconds")}})
        text = (getattr(resp, "output_text", "") or "").strip()
        if text:
            entry["steps"].append({"type": "text", "text": text[:600]})
        return resp

    def accept(self, args: dict, legal: dict, entry: dict, game):
        """Check a submitted list. Returns (ids, "") if usable, else (None, reason)."""
        ids = [normalize(a) for a in (args.get("actions") or []) if str(a).strip()]
        if not ids:
            return None, "The list is empty."
        if ids[0] not in legal and self._offer(game, ids[0]) is None:
            offers = ", or an offer to your partner that you hold the cards for" if self.offers_left(game) else ""
            return None, f"{ids[0]} is not legal right now; the first action must be one of the legal actions listed{offers}."
        bad = [a for a in ids if a not in legal and not is_action_id(a)]
        if bad:
            return None, "Not valid action ids: " + ", ".join(bad[:5])
        if self.structured:  # my_next, my_needs and my_spares fill this player's own part
            limit, fields = 160, {**{part: part for part in TEAM_PARTS},
                                  **{f"my_{part}": f"{part}:{self.color.value}" for part in OWN_PARTS}}
            if self.partner_is_person:  # and partner_next, ... the person's part, as they told it
                fields |= {f"partner_{part}": f"{part}:{self.partner.value}" for part in OWN_PARTS}
        else:
            limit, fields = 400, {key: key for key in PLAN_FIELDS}
        values = {field: str(args.get(arg) or "").strip()[:limit] for arg, field in fields.items()}
        changed, kept = self.saved.rewrite(self.color, game.state.num_turns + 1,
                                           {key: value for key, value in values.items() if value}, base=self.plan_base)
        if changed:
            self.plan_base.update((key, values[key]) for key in changed)  # this player has seen its own change
            self.stats["plan_changes"] += 1
            entry["plan_change"] = self.saved.snapshot()
        if kept:  # someone else rewrote these while this player was deciding: theirs stay
            entry["plan_kept"] = kept
        decision = str(args.get("suggestion_decision") or "").strip().lower()
        if self.shown_suggestions and decision in SUGGESTION_DECISIONS:
            reply = str(args.get("suggestion_reply") or "").strip()[:400]
            answered = [s["id"] for s in self.shown_suggestions]
            self.saved.answer(answered, self.color, game.state.num_turns + 1, decision, reply)
            entry["suggestion_answer"] = {"ids": answered, "decision": decision, "reply": reply}
            self.shown_suggestions = []
        entry["explanation"] = str(args.get("explanation") or "")[:600]
        self.used["accepted"] += 1
        return ids[:30], ""


class BaselinePlayer(LLMPlayer):
    """Direct LLM baseline: one model call per decision point and no analysis tools (PLAN.md §6)."""

    LABEL = "Baseline (one call)"
    DEFAULT_BUDGET = Budget(model_calls=1, analysis_calls=0)
    TASK = "Decide, then call submit_actions with your list."

    def plan(self, game, playable_actions, legal, note, entry):
        resp = self._call(entry, input=self.messages(game, playable_actions, note),
                          tools=[self.submit_tool], tool_choice=force("submit_actions"))
        if resp is None:
            return None
        calls = [c for c in function_calls(resp) if c.name == "submit_actions"]
        args = call_args(calls[0]) if calls else {}
        ids, error = self.accept(args, legal, entry, game) if calls else (None, "No submit_actions call.")
        entry["steps"].append({"type": "submit", "actions": args.get("actions"), "error": error, "args": args})
        if error:
            self.stats["rejected_submissions"] += 1
        return ids


class ReplanPlayer(BaselinePlayer):
    """The baseline with the agent's call budget and no tools, a control for the agent (not one of PLAN.md §6's
    conditions). Every call is the baseline's one call: the prompt, and a forced submit_actions. The extra calls go
    only to planning again: when a list is rejected (the error goes back to the model), or when a later step of an
    accepted list isn't legal or the list runs out (the executor's note says which). The baseline falls back in
    both cases. So this player minus the baseline is the value of a second chance, and the agent minus this player
    is the value of the tools and of choosing when to use them."""

    LABEL = "Baseline + re-plans"
    DEFAULT_BUDGET = Budget(model_calls=Budget().model_calls, analysis_calls=0)

    def plan(self, game, playable_actions, legal, note, entry):
        items = self.messages(game, playable_actions, note)
        while self._can_call():
            resp = self._call(entry, input=items, tools=[self.submit_tool], tool_choice=force("submit_actions"))
            if resp is None:
                return None
            calls = [c for c in function_calls(resp) if c.name == "submit_actions"]
            args = call_args(calls[0]) if calls else {}
            ids, error = self.accept(args, legal, entry, game) if calls else (None, "No submit_actions call.")
            entry["steps"].append({"type": "submit", "actions": args.get("actions"), "error": error, "args": args})
            if not error:
                return ids
            self.stats["rejected_submissions"] += 1
            items += as_input(resp.output)
            items.append(tool_output(calls[0].call_id, {"accepted": False, "error": error}) if calls
                         else {"role": "user", "content": "Call submit_actions with your list."})
        return None


class AnalysesBaselinePlayer(BaselinePlayer):
    """The baseline with the agent's analyses in its prompt, a control for the agent (not one of PLAN.md §6's
    conditions). Before its one call, every analysis the agent could call without input is run and its result
    shown after the decision; analyze_actions, which checks a list, can't be (there is no list yet). A result that
    only says the analysis doesn't apply now (a discard ranking when not discarding, offers off its turn) is left
    out. The agent's settings turn the same analyses on and off. So this player minus the baseline is what the
    information is worth, and the agent minus this player what choosing analyses, checking a list and calling
    again add."""

    LABEL = "Baseline + analyses in prompt"
    DEFAULT_BUDGET = Budget(model_calls=1, analysis_calls=0)

    def before(self, game):
        super().before(game)
        if game is not None:  # what each analysis reports, once per game, beside the rules
            lines = ["ANALYSES: after the decision, your prompt shows these analyses of the position, computed from "
                     "public information and your own cards:"]
            lines += [f"- {tool['name']}: {tool['description'].removesuffix(' No side effects.')}"
                      for tool in self.analysis_tools() if tool["name"] not in NEEDS_A_LIST]
            self.system_prompt += "\n\n" + "\n".join(lines)

    @property
    def shows_analyses(self) -> bool:
        return True


class AgentPlayer(LLMPlayer):
    """A simple adaptive agent: it chooses which analyses to run, then submits (PLAN.md §6)."""

    LABEL = "Agent (tools)"
    DEFAULT_BUDGET = Budget()
    STOPS_FOR_NEW_INFO = True
    GROWS_IN_CLOSE_RACES = True

    @property
    def tools(self) -> list[dict]:
        """The analysis tools, then submit_actions. With the analyses that need no input in the prompt, only the
        ones that do (they check a list)."""
        tools = self.analysis_tools()
        if self.prompt_analyses:
            tools = [t for t in tools if t["name"] in NEEDS_A_LIST]
        return [*tools, self.submit_tool]

    @property
    def shows_analyses(self) -> bool:
        return self.prompt_analyses

    @property
    def compares_in_close_race(self) -> bool:
        """Whether this decision's task text sends the agent to compare lists that win or slow the leader: in a
        close race, before or after its roll, with the tool and the close_race_pointer setting on."""
        return (self.compare_lists and self.close_race_pointer and self.in_close_race and bool(self.point)
                and self.point[0] in ("turn", "pre_roll"))

    @property
    def compares_on_main_turns(self) -> bool:
        """Whether this decision's task text sends the agent to compare_lists: on its main turns, with the tool and
        the compare_pointer setting on."""
        return self.compare_lists and self.compare_pointer and bool(self.point) and self.point[0] == "turn"

    @property
    def TASK(self) -> str:
        budget = (f"they have no side effects; this decision allows {self.point_budget.model_calls} model calls "
                  f"and {self.point_budget.analysis_calls} analyses")
        if self.prompt_analyses:
            compare = (", and compare_lists compares 2 or 3 candidate lists by the points each scores and the "
                       "rounds to win after it") if self.compare_lists else ""
            text = (f"The analyses above are already run for this decision. Use the tools for what they don't cover "
                    f"({budget}): analyze_actions checks a list step by step{compare}. Then call submit_actions. "
                    "Simple decisions can be submitted right away.")
            if self.compares_in_close_race:
                text += CLOSE_RACE_POINTER
            elif self.compares_on_main_turns:
                text += COMPARE_POINTER
        else:
            text = (f"Use the analysis tools when they would help ({budget}), then call submit_actions. Simple "
                    "decisions can be submitted right away. On your turn after rolling, analyze_resources lists the "
                    "builds that score the most points this turn.")
            if self.discards and self.point and self.point[0] == "discard":
                text += " To choose your discards, analyze_discards ranks the cards to keep."
            if self.offers_partner_tool and self.point and self.point[0] == "turn":
                text += (f" analyze_partner_offers lists offers to {self.partner.value} that would let either of you "
                         "build.")
            if self.compares_in_close_race:
                text += CLOSE_RACE_POINTER
            elif self.compares_on_main_turns:
                text += COMPARE_POINTER
            elif self.compare_lists and self.point and self.point[0] == "turn":  # as before the pointer
                text += (" To choose between candidate lists, compare_lists scores each by the points and the "
                         "rounds to win after it.")
        if self.shown_suggestions:  # set by messages() before it reads this
            facts = ("the analyses above give" if self.prompt_analyses
                     else "analyze_resources and analyze_threats give" if self.threats else "analyze_resources gives")
            text += (f" {self.partner.value} has asked you something: check it with the tools before you answer. "
                     f"analyze_actions on the moves they ask for names any rule that forbids them; {facts} the facts "
                     "about the board. If the moves are legal and you can pay for them, do them and answer adopted, "
                     "unless they would clearly cost your team the game: preferring another move is not a reason to "
                     "decline. If a rule forbids them, answer declined and name that rule in suggestion_reply.")
        return text

    def plan(self, game, playable_actions, legal, note, entry):
        offered = {t["name"] for t in self.tools}
        analyses = {name: run for name, run in self.analyses(game, legal).items() if name in offered}
        items = self.messages(game, playable_actions, note)
        while self._can_call():
            last = self.used["model_calls"] == self.point_budget.model_calls - 1
            resp = self._call(entry, input=items, tools=self.tools,
                              tool_choice=force("submit_actions") if last else "auto")
            if resp is None:
                return None
            items += as_input(resp.output)
            calls = function_calls(resp)
            if not calls:
                items.append({"role": "user", "content": "Call a tool: an analysis, or submit_actions with your list."})
                continue
            plan = None
            for call in calls:
                args = call_args(call)
                if plan is not None:
                    result = {"error": "Your list was already accepted."}
                elif call.name == "submit_actions":
                    ids, error = self.accept(args, legal, entry, game)
                    result = {"accepted": True} if not error else {"accepted": False, "error": error}
                    if error:
                        self.stats["rejected_submissions"] += 1
                    plan = ids
                elif call.name in analyses:
                    if self.used["analysis_calls"] >= self.point_budget.analysis_calls:
                        result = {"error": "No analyses left for this decision. Call submit_actions now."}
                    else:
                        self.used["analysis_calls"] += 1
                        self.stats["analysis_calls"] += 1
                        try:
                            result = analyses[call.name](args)
                        except Exception as error:  # a bug in one tool shouldn't end the game: counted, traced
                            self.stats["tool_errors"] += 1
                            entry["steps"].append({"type": "tool_error", "name": call.name,
                                                  "error": traceback.format_exc(limit=-4)[-1500:]})
                            result = {"error": f"{call.name} failed ({type(error).__name__}); decide without it."}
                else:
                    result = {"error": f"Unknown tool {call.name}."}
                entry["steps"].append({"type": "tool", "name": call.name, "args": args, "result": result})
                items.append(tool_output(call.call_id, result))
            if plan:
                return plan
        return None


class PersonPlayer(TeamMember, Player):
    """A person playing in the viewer. The viewer's table plays their moves from the page and never
    calls decide(). In 2 vs 2 games they share the team plan with their partner, and can rewrite it at
    any time."""

    LABEL = "Person (viewer)"
    IS_BOT = False

    def __init__(self, color, teams: bool = False):
        super().__init__(color)
        self.teams = teams
        self.before(None)

    def before(self, game):
        self.join_team(game)

    def decide(self, game, playable_actions):
        raise RuntimeError("A person's moves come from the viewer's page, not from decide().")
