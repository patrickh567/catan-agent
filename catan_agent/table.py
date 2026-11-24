"""A live game for the viewer: any mix of LLM players, bots and people, played one move at a time.

Moves run in a worker thread so the page stays responsive while an LLM thinks. After each move the
table keeps a frozen copy of the game (`view`) for drawing, so the page never reads the engine's
state while a move is being applied. A person's moves come from the page (person_move, person_offer);
the game waits for them, except for steps with no real choice, which the table takes for them. With one
person at the table the chat is on by default: the person chats with a partner agent (table.chat, see
partner_table.py), which can propose moves for their seat that are played only when they confirm. In 2 vs 2
with an LLM teammate, share_hand and see_partner_hand set what the two see of each other's cards. With
the chat off, a person with an LLM partner suggests changes to the team plan instead (suggest); two
people edit it directly (edit_plan).
No NiceGUI here, so tests can drive it with plain asyncio.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from catanatron import Color, Game, RandomPlayer
from catanatron.models.enums import ActionPrompt, ActionType
from catanatron.players.mcts import MCTSPlayer
from catanatron.players.minimax import AlphaBetaPlayer
from catanatron.players.playouts import GreedyPlayoutsPlayer
from catanatron.players.search import VictoryPointPlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.state_functions import get_player_freqdeck, player_has_rolled

from .actions import action_id, offer_action
from .fake_llm import FakeModel, FakePartner
from .llm import MODELS, respond
from .partner import PartnerAgent
from .partner_table import PartnerChat
from .players import AgentPlayer, BaselinePlayer, LLMPlayer, PersonPlayer, SavedPlan, TeamMember
from .seating import seat_in_order

HUMAN = "You (human)"
SEAT_TYPES = {
    HUMAN: lambda color, *_: PersonPlayer(color),
    "Agent (LLM)": lambda color, model, effort: AgentPlayer(color, model=model, effort=effort),
    "Baseline (LLM)": lambda color, model, effort: BaselinePlayer(color, model=model, effort=effort),
    "Agent (offline stand-in)": lambda color, *_: AgentPlayer(color, model="offline", responder=FakeModel()),
    "Baseline (offline stand-in)": lambda color, *_: BaselinePlayer(color, model="offline", responder=FakeModel()),
    "WeightedRandom bot": lambda color, *_: WeightedRandomPlayer(color),
    "ValueFunction bot": lambda color, *_: ValueFunctionPlayer(color),
    "AlphaBeta bot": lambda color, *_: AlphaBetaPlayer(color),
    "VictoryPoint bot": lambda color, *_: VictoryPointPlayer(color),
    "GreedyPlayouts bot": lambda color, *_: GreedyPlayoutsPlayer(color),
    "MCTS bot": lambda color, *_: MCTSPlayer(color),
    "Random bot": lambda color, *_: RandomPlayer(color),
}
USES_API = {"Agent (LLM)", "Baseline (LLM)"}
# The chat with a partner, for a game with exactly one person (partner_table.py). Auto: the LLM if any seat
# already uses the API, else the free offline stand-in. Setup's switch picks LLM or Off (OFFLINE_CHAT stays
# offline: it's for tests and play --offline).
OFFLINE_CHAT = "Offline stand-in (free)"
CHAT_KINDS = ("Off", "Auto", "LLM", OFFLINE_CHAT)
STAND_IN = ValueFunctionPlayer  # plays the LLM players' and people's seats for the turns before Table.from_turn


@dataclass
class Seat:
    color: Color
    kind: str


class Table:
    def __init__(self):
        self.seats = [Seat(Color.RED, "Agent (LLM)"), Seat(Color.BLUE, "WeightedRandom bot"),
                      Seat(Color.WHITE, "WeightedRandom bot"), Seat(Color.ORANGE, "ValueFunction bot")]
        self.seed, self.model, self.effort, self.max_turns = 0, MODELS[0], "low", 250
        self.vps_to_win = 10
        self.from_turn = 0  # bots play every seat until this turn of each new game (play_to_turn), then the seats do
        self.teams = False  # 2 vs 2: seats 1 and 3 against seats 2 and 4
        self.delay = 0.6  # seconds between moves
        self.game = self.view = None
        self.labels: dict[Color, str] = {}
        self.llm: dict[Color, LLMPlayer] = {}
        self.people: dict[Color, PersonPlayer] = {}
        self.running = False
        self.version = 0  # bumped whenever there is something new to draw
        self.generation = 0  # bumped by new_game, so a move still running for an old game is discarded
        self.last_action = None
        self.error: str | None = None
        self.task: asyncio.Task | None = None
        self._ticking = None
        self.chat_kind = "Auto"  # one of CHAT_KINDS: a person seated alone gets the chat unless it's turned off
        self.check_ins = True  # the chat partner speaks up at the start of each of the person's decisions
        # 2 vs 2, a person with an LLM teammate: what each sees of the other's cards (set_hand_sharing)
        self.share_hand = True  # the teammate sees the person's cards and legal moves (else it only advises)
        self.see_partner_hand = False  # the person sees their teammate's cards
        self.chat: PartnerChat | None = None

    def new_game(self) -> None:
        self.running = False
        self.generation += 1
        self.chat = None
        players = [SEAT_TYPES[s.kind](s.color, self.model, self.effort) for s in self.seats]
        for player in players:
            if isinstance(player, TeamMember):
                player.teams = self.teams  # read when the game starts, to find the partner
        self.game = Game(seat_in_order(self.seed, players), seed=self.seed, vps_to_win=self.vps_to_win)
        if list(self.game.state.colors) != [s.color for s in self.seats]:
            raise RuntimeError("Seat placement failed: Catanatron's seat shuffle has changed.")
        if self.from_turn:
            play_to_turn(self.game, self.from_turn, players)
        self.labels = {s.color: s.kind for s in self.seats}
        self.llm = {p.color: p for p in players if isinstance(p, LLMPlayer)}
        self.people = {p.color: p for p in players if isinstance(p, PersonPlayer)}
        self.last_action, self.error = None, None
        self.view = self.game.copy()
        self.chat = self._new_chat()
        self.version += 1

    def chat_on(self) -> bool:
        """Whether new games get a chat partner: chat isn't off and exactly one seat is a person."""
        return self.chat_kind != "Off" and sum(s.kind == HUMAN for s in self.seats) == 1

    def chat_offline(self) -> bool:
        return self.chat_kind == OFFLINE_CHAT or (
            self.chat_kind == "Auto" and not any(s.kind in USES_API for s in self.seats))

    def _new_chat(self) -> PartnerChat | None:
        """The person's chat partner. With an LLM player as their 2 vs 2 partner (sharing the team plan), the
        chat speaks as that player (teammate mode), which then sees the person's cards if share_hand is on;
        otherwise it's a coach on the person's side."""
        if not self.chat_on():
            return None
        (person, member), = self.people.items()
        mate = member.partner  # None unless 2 vs 2
        teammate = self.llm.get(mate) if member.shares_plan else None
        offline = self.chat_offline()
        agent = PartnerAgent(person, model="offline" if offline else self.model, effort=self.effort,
                             responder=FakePartner() if offline else respond, vps_to_win=self.vps_to_win,
                             partner=mate, member=member if mate is not None else None, teammate=teammate,
                             sees_person_hand=self.share_hand, person_sees_partner=self.see_partner_hand)
        if teammate is not None:
            teammate.attach_chat(self.game, sees_hand=self.share_hand, shown_hand=self.see_partner_hand)
        return PartnerChat(self, person, agent, self.check_ins)

    def set_hand_sharing(self, share_hand: bool | None = None, see_partner_hand: bool | None = None) -> None:
        """Change what a person and their LLM teammate see of each other's cards, in this game (from the
        teammate's next message or decision on) and in new ones. None keeps a setting."""
        if share_hand is not None:
            self.share_hand = bool(share_hand)
        if see_partner_hand is not None:
            self.see_partner_hand = bool(see_partner_hand)
        if self.chat is not None:
            self.chat.set_sharing(self.share_hand, self.see_partner_hand)
        self.version += 1

    def shown_partner(self, color) -> bool:
        """Whether `color`'s cards show on the page because they belong to a person's teammate who shares them."""
        return self.see_partner_hand and any(p.partner == color for p in self.people.values())

    def team(self, color) -> list[Color]:
        """In 2 vs 2 games, the colors of `color`'s team (seats 1 and 3, or 2 and 4)."""
        colors = [s.color for s in self.seats]
        i = colors.index(color)
        return [colors[i % 2], colors[i % 2 + 2]]

    def team_plans(self) -> list[tuple[list[Color], SavedPlan]]:
        """Each team that shares a plan (2 vs 2, both partners LLM players or people): its colors, in
        seat order, and the plan."""
        members = {**self.llm, **self.people}
        plans = {}
        for seat in self.seats:
            member = members.get(seat.color)
            if member is not None and member.shares_plan and id(member.saved) not in plans:
                plans[id(member.saved)] = (self.team(seat.color), member.saved)
        return list(plans.values())

    @property
    def finished(self) -> bool:
        return self.view is not None and (self.view.winning_color() is not None
                                          or self.view.state.num_turns >= self.max_turns)

    @property
    def busy(self) -> bool:
        return self._ticking is not None and self._ticking is self.game

    # ---- people ----

    def person_to_move(self) -> Color | None:
        """The person the game is waiting on, if any. Reads the frozen view, so it is safe at any time."""
        if self.view is None or self.finished or self.error:
            return None
        color = self.view.state.current_color()
        return color if color in self.people else None

    def automatic_move(self, color, game=None):
        """The move the table makes for a person without asking: a trade step taken by rule, or the only
        legal move (unless that ends the turn while an offer to the partner is still possible). None if
        the person has a choice to make."""
        game = game or self.view
        person, playable = self.people[color], game.playable_actions
        ruled = person.team_trade_rule(game, playable)
        if ruled is not None:
            return ruled
        if len(playable) == 1:
            only = playable[0]
            if only.action_type == ActionType.END_TURN and self.can_offer(color, game):
                return None
            return only
        return None

    def waiting_for_person(self) -> bool:
        color = self.person_to_move()
        return color is not None and not self.busy and self.automatic_move(color) is None

    def person_choices(self) -> dict:
        """The legal moves of the person the game is waiting on, by id (empty if it isn't waiting on one)."""
        if not self.waiting_for_person():
            return {}
        return {action_id(self.view, a): a for a in self.view.playable_actions}

    def can_offer(self, color, game=None) -> bool:
        """Whether a person could offer their partner a trade right now: on their turn, after the roll,
        with offers left and cards in hand."""
        game = game or self.view
        person = self.people.get(color)
        return (person is not None and not person.offer_closed(game)
                and any(get_player_freqdeck(game.state, color)))

    def person_move(self, color, aid: str, by_chat: bool = False) -> str:
        """Play one of a person's legal moves, by id. Returns what went wrong, or "" if it was played.
        `by_chat`: a step of a chat proposal the person confirmed (other moves wait until it's played)."""
        if self.busy or self.person_to_move() != color:
            return "It isn't your move."
        if self.chat is not None and self.chat.executing and not by_chat:
            return "Your partner's proposal is being played."
        legal = {action_id(self.game, a): a for a in self.game.playable_actions}
        if aid not in legal:
            return f"{aid} isn't legal right now."
        self._apply(legal[aid])
        return ""

    def person_offer(self, color, give, get, by_chat: bool = False) -> str:
        """A person offers their partner a trade: give these cards (counts per resource), get those.
        Returns what went wrong, or "" if the offer was made."""
        if self.busy or self.person_to_move() != color:
            return "It isn't your move."
        if self.chat is not None and self.chat.executing and not by_chat:
            return "Your partner's proposal is being played."
        person, give, get = self.people[color], tuple(int(n) for n in give), tuple(int(n) for n in get)
        if len(give) != 5 or len(get) != 5 or min(give + get) < 0:
            return "Give a card count (0 or more) for each of the five resources."
        problem = person.offer_problem(self.game, give, get)
        if problem:
            return problem
        person.offers[self.game.state.num_turns] += 1
        self._apply(offer_action(color, give, get))
        return ""

    def suggest(self, color, text: str) -> str:
        """A person suggests a change to the team plan they share with an LLM partner, who answers it (and
        changes the plan if it agrees) at its next decision. Returns what went wrong, or "" if it was sent."""
        person = self.people.get(color)
        if person is None or not person.shares_plan or person.partner not in self.llm or self.view is None:
            return "Suggestions go to an LLM partner, in 2 vs 2 games."
        if self.chat is not None and self.chat.mate is not None:
            return f"Chat with {person.partner.value.title()} instead: it answers right away and can change the plan."
        text = " ".join(str(text or "").split())[:400]
        if not text:
            return "Write a suggestion first."
        person.saved.suggest(color, self.view.state.num_turns + 1, text)
        return ""

    def edit_plan(self, color, values: dict, base: dict) -> list[str]:
        """Two people partnered together edit their team plan directly (with an LLM partner, a person
        suggests changes instead). Only the fields they edited (those that differ from `base`, the plan
        when they started editing) are written, so a field the partner changed in the meantime keeps the
        partner's version. Returns the fields changed."""
        person = self.people.get(color)
        if person is None or not person.shares_plan or person.partner in self.llm or self.view is None:
            return []
        edits = {}
        for key in person.saved.snapshot():
            value = str(values.get(key) or "").strip()[:400]
            if value != base.get(key, ""):
                edits[key] = value
        changed, _ = person.saved.rewrite(color, self.view.state.num_turns + 1, edits)
        return changed

    def _apply(self, action) -> None:
        """Play a person's move, or a step the table takes for them. Only when no move is running."""
        record = self.game.execute(action)
        self.last_action = record.action if record is not None else action
        self.view = self.game.copy()
        self.version += 1
        if self.chat is not None:
            self.chat.person_moves += action.color == self.chat.person
            self.chat.expire_proposal()

    # ---- the loop ----

    async def tick(self) -> bool:
        """Play one move. False if nothing was played (the game is waiting on a person) or the game is over."""
        if self.game is None or self.finished or self.busy or self.error:
            return False
        person = self.person_to_move()
        if person is not None:
            action = self.automatic_move(person, self.game)
            if action is None:
                return False  # the person decides, on the page
            self._apply(action)
            return not self.finished
        game, generation = self.game, self.generation
        self._ticking = game
        try:
            record = await asyncio.to_thread(game.play_tick)
        except Exception as error:  # e.g. a bad API key or model name
            if generation == self.generation:
                self.error = f"{type(error).__name__}: {error}"
                self.running = False
                self.version += 1
            return False
        finally:
            if self._ticking is game:
                self._ticking = None
        if generation != self.generation:
            return False  # a new game started while this move was being decided
        self.last_action = record.action if record is not None else None
        self.view = game.copy()  # safe: the worker thread is done with the game
        self.version += 1
        if self.chat is not None:
            self.chat.after_move()
        return not self.finished

    async def play(self) -> None:
        generation = self.generation
        while self.running and generation == self.generation and not self.finished and not self.error:
            if self.busy or self.waiting_for_person():  # a single step still being decided, or a person's turn
                if self.chat is not None:
                    self.chat.maybe_check_in()
                await asyncio.sleep(0.05)
                continue
            for_person = self.person_to_move() is not None
            if await self.tick() and not for_person:  # a person's automatic steps (a roll, a trade step) don't wait
                await asyncio.sleep(self.delay)
        if generation == self.generation:
            self.running = False
            self.version += 1

    def start(self) -> None:
        """Play moves until paused or the game ends. Call from inside a running event loop."""
        if self.running or self.finished or self.game is None or self.error:
            return
        self.running = True
        self.version += 1
        self.task = asyncio.get_running_loop().create_task(self.play())

    def pause(self) -> None:
        self.running = False
        self.version += 1

    def uses_api(self) -> bool:
        return any(s.kind in USES_API for s in self.seats) or (self.chat_on() and not self.chat_offline())


def play_to_turn(game: Game, turn: int, players: list) -> None:
    """Play `game` with bots until `turn`: each bot seat as itself, each LLM player's or person's seat by a
    STAND_IN bot. With a person at the table it goes on to the start of a person's turn, before their roll, so
    they take over with a whole turn to play. It stops early if someone wins. The moves go through the game's
    own loop, with the seats' players watching, as in any game."""
    stand_ins = {p.color: STAND_IN(p.color) for p in players if isinstance(p, (LLMPlayer, PersonPlayer))}
    people = {p.color for p in players if isinstance(p, PersonPlayer)}

    def decide(player, game, playable):
        return stand_ins.get(player.color, player).decide(game, playable)

    def handed_over(state) -> bool:
        if state.num_turns < turn:
            return False
        color = state.colors[state.current_turn_index]
        return not people or (color in people and state.current_prompt == ActionPrompt.PLAY_TURN
                              and not player_has_rolled(state, color))

    while game.winning_color() is None and not handed_over(game.state):
        game.play_tick(decide_fn=decide)
