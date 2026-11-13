"""The partner page's table: one human seat, computer opponents, and the partner agent.

Bots move on their own, with a delay. The game waits on the human's decisions; a decision with a
single legal move (e.g. a roll with no development card to play) is played automatically. The
human moves either directly (human_move) or by confirming the partner's proposal (confirm), which
plays the steps in order and stops at the first one that is no longer legal. No NiceGUI here.
"""

from __future__ import annotations

import asyncio
import itertools

from catanatron import Color, Player

from .actions import action_id
from .boardsvg import render_board
from .fake_llm import FakePartner
from .llm import respond
from .partner import PartnerAgent, my_decision
from .table import SEAT_TYPES, Seat, Table
from .view import decision_point

HUMAN = "You (human)"
PARTNERS = {"LLM partner": None, "Offline stand-in (free)": FakePartner}
OPPONENTS = [k for k in SEAT_TYPES if "LLM" not in k and "offline" not in k]  # bots only: no API spend
CHECK_IN_POINTS = ("setup", "pre_roll", "turn", "discard")


class HumanSeat(Player):
    """Placeholder for the human. The table never asks it to decide."""

    def decide(self, game, playable_actions):
        raise RuntimeError("The human's moves come from the page, not from decide().")


class PartnerTable(Table):
    seat_types = {**SEAT_TYPES, HUMAN: lambda color, *_: HumanSeat(color)}

    def __init__(self):
        super().__init__()
        self.seats = [Seat(Color.RED, HUMAN), Seat(Color.BLUE, "WeightedRandom bot"),
                      Seat(Color.WHITE, "WeightedRandom bot"), Seat(Color.ORANGE, "ValueFunction bot")]
        self.delay = 0.5
        self.partner_kind = "LLM partner"
        self.check_ins = True  # the partner speaks up at the start of each of the human's decisions
        self.partner: PartnerAgent | None = None
        self.human: Color | None = None
        self.feed: list[dict] = []  # the chat as the page shows it
        self.feed_version = 0
        self.human_moves = 0  # the page drops the partner's board marks once the human moves
        self.thinking = False
        self.executing = False
        self.checked: set[tuple] = set()
        self._tasks: set[asyncio.Task] = set()
        self._ids = itertools.count(1)

    # ---- game lifecycle ----
    def new_game(self) -> None:
        super().new_game()
        self.human = next(s.color for s in self.seats if s.kind == HUMAN)
        fake = PARTNERS[self.partner_kind]
        self.partner = PartnerAgent(self.human, model="offline" if fake else self.model, effort=self.effort,
                                    responder=fake() if fake else respond, vps_to_win=self.vps_to_win)
        self.feed, self.checked = [], set()
        self.thinking = self.executing = False
        self.human_moves = 0
        self._post("system", f"New game. You are {self.human.value.title()} (seat "
                             f"{[s.color for s in self.seats].index(self.human) + 1}); first to {self.vps_to_win} "
                             "points wins. Ask your partner anything, or click a highlighted spot to move.")

    def _post(self, role: str, text: str, **extra) -> dict:
        entry = {"id": next(self._ids), "role": role, "text": text, **extra}
        self.feed.append(entry)
        self.feed_version += 1
        return entry

    def human_to_move(self) -> bool:
        """True when the live game waits on the human. Only read it when no bot move is running."""
        return (not self.busy and self.game is not None and not self.finished and not self.error
                and my_decision(self.game, self.human))

    def waiting_for_human(self) -> bool:
        return self.human_to_move() and len(self.game.playable_actions) > 1

    def legal_ids(self) -> dict:
        """The human's legal moves right now, by id (empty when it's not their decision)."""
        if not self.human_to_move():
            return {}
        return {action_id(self.game, a): a for a in self.game.playable_actions}

    def _apply(self, action) -> None:
        record = self.game.execute(action)
        self.last_action = record.action if record is not None else action
        self.human_moves += action.color == self.human
        self.view = self.game.copy()
        self.version += 1

    # ---- the loop: bots move, the human's forced moves are played, real decisions wait ----
    async def tick(self) -> bool:
        if self.busy or self.executing:
            return False
        if self.human_to_move():
            if len(self.game.playable_actions) == 1:
                self._apply(self.game.playable_actions[0])
                return not self.finished
            return False
        return await super().tick()

    async def play(self) -> None:
        generation = self.generation
        while self.running and generation == self.generation and not self.finished and not self.error:
            if self.busy or self.executing or self.waiting_for_human():
                self._maybe_check_in()
                await asyncio.sleep(0.1)
                continue
            await self.tick()
            await asyncio.sleep(0 if self.human_to_move() else self.delay)
        if generation == self.generation:
            self.running = False
            self.version += 1

    def _check_in_key(self) -> tuple:
        point = decision_point(self.game, self.human)
        if point[0] == "setup":  # the settlement and its road get separate check-ins
            legal = self.legal_ids()
            point += (bool(legal) and all(a.startswith("road@") for a in legal),)
        return point

    def _maybe_check_in(self) -> None:
        if not (self.check_ins and not self.executing and self.waiting_for_human() and not self.thinking):
            return
        point = self._check_in_key()
        if point[0] in CHECK_IN_POINTS and point not in self.checked:
            self.checked.add(point)
            task = asyncio.get_running_loop().create_task(self.ask(None))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    # ---- the human's own moves ----
    def human_move(self, aid: str) -> str:
        """Play one of the human's legal moves. Returns an error message, or "" on success."""
        if self.executing:
            return "Your partner's moves are being played."
        legal = self.legal_ids()
        if not legal:
            return "It's not your move."
        if aid not in legal:
            return f"{aid} isn't legal right now."
        self._apply(legal[aid])
        self.expire_proposal()
        return ""

    def expire_proposal(self) -> None:
        """A pending proposal expires once its decision is over or its first step is no longer legal."""
        p = self.partner.proposal if self.partner else None
        if p and p.status == "pending" and (not self.human_to_move()
                                            or decision_point(self.game, self.human) != p.point
                                            or p.steps[0] not in self.legal_ids()):
            p.status = "expired"
            self.feed_version += 1

    # ---- the partner ----
    async def ask(self, message: str | None) -> dict | None:
        """Send a message to the partner (None: an automatic check-in). Returns the partner's feed entry."""
        if self.thinking or self.partner is None:
            return None
        generation, partner, snapshot = self.generation, self.partner, self.view
        if message:
            self._post("you", message)
            if self.waiting_for_human():  # the player is already asking: no separate check-in for this decision
                self.checked.add(self._check_in_key())
        self.thinking = True
        self.feed_version += 1
        try:
            reply = await asyncio.to_thread(partner.respond, snapshot, message or "", message is None)
        finally:
            if generation == self.generation:
                self.thinking = False
                self.feed_version += 1
        if generation != self.generation:
            return None  # the game was replaced while the partner was thinking
        svg = None
        if reply.marks:
            svg = render_board(snapshot, marks=reply.marks, show_ids=True, me=self.human)
        entry = self._post("partner", reply.text, svg=svg, marks=reply.marks, auto=message is None,
                           point=decision_point(snapshot, self.human), plan_changed=reply.plan_changed,
                           tools=reply.tools, usage=reply.usage, seconds=reply.seconds, error=reply.error,
                           human_moves=self.human_moves, turn=snapshot.state.num_turns + 1)
        if reply.proposal:
            p = reply.proposal
            entry["proposal"] = p
            entry["proposal_svg"] = render_board(snapshot, marks=p.marks, show_ids=True, me=self.human)
            self.expire_proposal()  # the human may have moved on while the partner was thinking
        return entry

    async def confirm(self, proposal_id: int) -> str:
        """Play the partner's pending proposal, step by step. Returns what happened."""
        p = self.partner.proposal if self.partner else None
        if p is None or p.id != proposal_id or p.status != "pending":
            return "That proposal is no longer pending."
        self.expire_proposal()
        if p.status != "pending":
            return "That proposal expired: the decision it was made for is over."
        p.status, self.executing = "running", True
        self.feed_version += 1
        played, problem = [], ""
        try:
            for i, aid in enumerate(p.steps):
                legal = {action_id(self.game, a): a for a in self.game.playable_actions} \
                    if my_decision(self.game, self.human) and not self.finished else {}
                if not legal:
                    problem = f"stopped before {aid}: it's no longer your decision"
                    break
                if aid not in legal:
                    problem = f"stopped at {aid}: not legal now"
                    break
                self._apply(legal[aid])
                played.append(aid)
                if i < len(p.steps) - 1:
                    await asyncio.sleep(0.45)  # let the page draw each step
        finally:
            self.executing = False
        p.status = "stopped" if problem else "played"
        p.result = ("Played " + ", ".join(played) if played else "Nothing played") + (f"; {problem}" if problem else "")
        self.partner.note(f"The player confirmed proposal #{p.id}. {p.result}.")
        self._post("system", ("✓ " if not problem else "⚠ ") + p.result)
        return p.result

    def reject(self, proposal_id: int) -> None:
        p = self.partner.proposal if self.partner else None
        if p is None or p.id != proposal_id or p.status != "pending":
            return
        p.status = "rejected"
        self.partner.note(f"The player rejected proposal #{p.id} ({', '.join(p.steps)}). "
                          "Don't propose it again unless they ask.")
        self._post("system", f"Rejected proposal #{p.id}.")
