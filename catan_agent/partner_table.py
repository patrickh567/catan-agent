"""The viewer's chat between the person playing a seat and their LLM partner (table.chat).

The partner (partner.py) answers right away, in a worker thread, so the game keeps going while it
thinks, and it checks in on its own at the start of each of the person's real decisions. It never moves
pieces: a proposal for the person's seat is played (confirm) only when the person presses Confirm, step
by step through the table's person_move and person_offer, stopping at the first step that is no longer
legal (or at an offer the partner declines). In teammate mode (2 vs 2 with an LLM player as the person's
partner) the feed also shows the teammate's own decisions, and the chat goes into the teammate's
decision prompts. No NiceGUI here, so tests can drive it with plain asyncio.
"""

from __future__ import annotations

import asyncio
import itertools

from catanatron.models.enums import ActionPrompt

from .actions import action_id, parse_id
from .analysis import hand
from .partner import POINT_NAMES, PartnerAgent
from .view import decision_point

CHECK_IN_POINTS = ("setup", "pre_roll", "turn", "discard")
STEP_GAP = 0.45  # seconds between a proposal's steps, so the page draws each one
TRADE_PROMPTS = (ActionPrompt.DECIDE_TRADE, ActionPrompt.DECIDE_ACCEPTEES)


class PartnerChat:
    def __init__(self, table, person, agent: PartnerAgent, check_ins: bool = True):
        self.table, self.person, self.agent = table, person, agent
        self.teammate = agent.teammate if agent.teammate_mode else None  # the LLM player in the partner seat
        self.mate = agent.partner if agent.teammate_mode else None
        self.check_ins = check_ins  # the partner speaks up at the start of each of the person's decisions
        self.feed: list[dict] = []  # the chat as the page shows it
        self.feed_version = 0
        self.person_moves = 0  # the page drops the partner's board marks once the person moves
        self.thinking = False
        self.executing = False  # a confirmed proposal is being played
        self.checked: set[tuple] = set()
        self.mate_seen = 0  # the teammate's decisions already shown in the feed
        self._tasks: set[asyncio.Task] = set()
        self._ids = itertools.count(1)
        self._intro()

    def _intro(self) -> None:
        colors = [s.color for s in self.table.seats]
        seat = lambda c: f"{c.value.title()} (seat {colors.index(c) + 1})"  # noqa: E731
        points = f"first to {self.table.vps_to_win} points wins"
        turns = self.table.game.state.num_turns  # past 0 when bots played the turns before table.from_turn
        new = "New game." if not turns else f"Bots played every seat for the first {turns} turns; it's yours from here."
        if self.mate is not None:
            mate = self.mate.value.title()
            text = (f"{new} You are {seat(self.person)}; your partner is {seat(self.mate)}, an LLM agent that "
                    f"plays its own seat. Your team wins when either of you reaches {self.table.vps_to_win} points. "
                    + self._sharing_text())
        elif self.agent.partner is not None:
            text = (f"{new} You are {seat(self.person)}, {points} for your team. Your teammate "
                    f"{seat(self.agent.partner)} plays on its own and can't read this chat; the chat partner here is "
                    "a coach on your side. Ask it anything, or let it propose moves (nothing runs until you Confirm).")
        else:
            text = (f"{new} You are {seat(self.person)}; {points}. Ask your partner anything, or click a "
                    "highlighted spot to move.")
        self.post("system", text)

    def _sharing_text(self) -> str:
        """Teammate mode: what the person and their teammate see of each other's cards, and what that allows."""
        mate, agent = self.mate.value.title(), self.agent
        if agent.sees_person_hand:
            return (f"Chat with {mate} about the plan, or ask it to propose moves for your seat: they're drawn in "
                    f"your color and played only when you press Confirm. While chat is on, {mate} sees your cards"
                    + (", and you see theirs." if agent.person_sees_partner else "; you don't see theirs."))
        return (f"Chat with {mate} about the plan and your moves. Your cards are hidden from {mate}, so it advises "
                "and you make the moves; " + ("you see its cards." if agent.person_sees_partner
                                              else "its cards are hidden from you too."))

    def set_sharing(self, sees_hand: bool, shown_hand: bool) -> None:
        """Teammate mode: the person changed what they and their teammate see of each other's cards. It holds
        from the teammate's next message or decision on (one already in progress keeps what it read), and
        earlier chat lines may still mention cards."""
        agent = self.agent
        if not agent.teammate_mode or (sees_hand, shown_hand) == (agent.sees_person_hand, agent.person_sees_partner):
            return
        person, mate = self.person.value, self.mate.value.title()
        if sees_hand != agent.sees_person_hand:
            if sees_hand:
                agent.note(f"{person} now shares their cards and legal moves with you, so you can propose moves for "
                           "their seat again.")
            else:
                p = agent.proposal
                if p is not None and p.status == "pending":
                    p.status = "expired"
                agent.note(f"{person} now keeps their cards and legal moves hidden from you: advise them, but you "
                           "can't propose moves for their seat.")
        if shown_hand != agent.person_sees_partner:
            agent.note(f"{person} now {'sees' if shown_hand else 'no longer sees'} your cards.")
        agent.sees_person_hand, agent.person_sees_partner = sees_hand, shown_hand
        self.teammate.attach_chat(self.table.view, sees_hand=sees_hand, shown_hand=shown_hand)
        self.post("system", "Card sharing changed. " + self._sharing_text())

    def post(self, role: str, text: str, **extra) -> dict:
        entry = {"id": next(self._ids), "role": role, "text": text, **extra}
        self.feed.append(entry)
        self.feed_version += 1
        return entry

    @property
    def proposal(self):
        return self.agent.proposal

    def _whom(self) -> str:
        whom = self.agent.whom
        return whom[0].upper() + whom[1:]

    def live(self) -> bool:
        return self.table.chat is self

    def deciding(self) -> bool:
        """True when the game waits on the person's real decision (not a step the table takes for them)."""
        return self.table.waiting_for_person() and self.table.person_to_move() == self.person

    def legal_now(self) -> dict:
        """The person's legal moves by id while it's their move (including a move the table would take
        for them), else empty."""
        table = self.table
        if table.busy or table.person_to_move() != self.person:
            return {}
        return {action_id(table.view, a): a for a in table.view.playable_actions}

    # ---- hooks called by the table ----
    def after_move(self) -> None:
        """After every move: show the teammate's new decisions, and expire a proposal that's out of date."""
        if self.teammate is not None:
            trace = list(self.teammate.trace)
            for entry in trace[self.mate_seen:]:
                did = ", ".join(entry["plan"][:12]) if entry.get("plan") else f"{entry.get('fallback')} (fallback)"
                why = entry.get("explanation") or ""
                self.post("mate", f"{self.mate.value.title()} ({POINT_NAMES.get(entry['point'][0], '')}, turn "
                                  f"{entry['turn']}): {did}" + (f". {why}" if why else ""))
            self.mate_seen = len(trace)
        self.expire_proposal()

    def expire_proposal(self) -> None:
        """A pending proposal expires once its decision is over or its first step is no longer possible."""
        p = self.agent.proposal
        if p is None or p.status != "pending":
            return
        view = self.table.view
        first_ok = p.steps[0] in self.legal_now() or self.agent._makeable_offer(view, p.steps[0])
        if not self.deciding() or decision_point(view, self.person) != p.point or not first_ok:
            p.status = "expired"
            self.feed_version += 1

    def _check_in_key(self) -> tuple:
        point = decision_point(self.table.view, self.person)
        if point[0] == "setup":  # the settlement and its road get separate check-ins
            legal = self.table.person_choices()
            point += (bool(legal) and all(a.startswith("road@") for a in legal),)
        return point

    def maybe_check_in(self) -> None:
        """Called by the table's loop while it waits on the person."""
        if not (self.check_ins and self.live() and not self.executing and not self.thinking and self.deciding()):
            return
        point = self._check_in_key()
        if point[0] in CHECK_IN_POINTS and point not in self.checked:
            self.checked.add(point)
            task = asyncio.get_running_loop().create_task(self.ask(None))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    # ---- the person's side ----
    async def ask(self, message: str | None) -> dict | None:
        """Send a message to the partner (None: an automatic check-in). Returns the partner's feed entry."""
        if self.thinking or not self.live() or self.table.view is None:
            return None
        message = (message or "").strip() or None
        snapshot = self.table.view
        if message:
            self.post("you", message)
            if self.deciding():  # the person is already asking: no separate check-in for this decision
                self.checked.add(self._check_in_key())
        self.thinking = True
        self.feed_version += 1
        try:
            reply = await asyncio.to_thread(self.agent.respond, snapshot, message or "", message is None)
        finally:
            self.thinking = False
            self.feed_version += 1
        if not self.live():
            return None  # the game was replaced while the partner was thinking
        entry = self.post("partner", reply.text, marks=reply.marks, auto=message is None,
                          point=decision_point(snapshot, self.person), plan_changed=reply.plan_changed,
                          ask_share=reply.ask_share,
                          tools=reply.tools, usage=reply.usage, seconds=reply.seconds, error=reply.error,
                          person_moves=self.person_moves, turn=snapshot.state.num_turns + 1)
        if reply.proposal:
            entry["proposal"] = reply.proposal  # drawn on the main board (the page's chat_marks)
            self.expire_proposal()  # the person may have moved on while the partner was thinking
        if self.teammate is not None:  # the teammate reads the chat at its own decisions
            if message:
                self.teammate.chat_lines.append(f"{self.person.value}: {message[:300]}")
            self.teammate.chat_lines.append(f"you{' (checking in)' if message is None else ''}: {reply.text[:300]}"
                                            + (f" [proposed {reply.proposal.steps}]" if reply.proposal else ""))
        return entry

    async def confirm(self, proposal_id: int) -> str:
        """Play the partner's pending proposal for the person's seat, step by step. Returns what happened."""
        p = self.agent.proposal
        if p is None or p.id != proposal_id or p.status != "pending":
            return "That proposal is no longer pending."
        self.expire_proposal()
        if p.status != "pending":
            return "That proposal expired: the decision it was made for is over."
        table, generation = self.table, self.table.generation
        p.status, self.executing = "running", True
        self.feed_version += 1
        played, problem = [], ""
        try:
            for i, aid in enumerate(p.steps):
                if table.generation != generation or not self.live():
                    problem = "the game was replaced"
                    break
                kind, arg = parse_id(aid)
                if kind == "offer":
                    before = hand(table.view, self.person)
                    error = table.person_offer(self.person, *arg, by_chat=True)
                    if error:
                        problem = f"stopped at {aid}: {error}"
                        break
                    played.append(aid)
                    await self._resolve_trade(generation)
                    if hand(table.view, self.person) == before:
                        problem = f"{self.agent.partner.value} declined the offer, so the steps after it weren't played"
                        break
                else:
                    legal = self.legal_now()
                    if not legal:
                        problem = f"stopped before {aid}: it's no longer your decision"
                        break
                    if aid not in legal:
                        problem = f"stopped at {aid}: not legal now"
                        break
                    error = table.person_move(self.person, aid, by_chat=True)
                    if error:
                        problem = f"stopped at {aid}: {error}"
                        break
                    played.append(aid)
                if i < len(p.steps) - 1:
                    await asyncio.sleep(STEP_GAP)
        finally:
            self.executing = False
        p.status = "stopped" if problem else "played"
        p.result = ("Played " + ", ".join(played) if played else "Nothing played") + (f"; {problem}" if problem else "")
        self.agent.note(f"{self._whom()} confirmed proposal #{p.id}. {p.result}.")
        if self.teammate is not None:
            self.teammate.chat_lines.append(f"({self.person.value} confirmed your proposal #{p.id}: {p.result})")
        self.post("system", ("✓ " if not problem else "⚠ ") + p.result)
        self.expire_proposal()
        return p.result

    async def _resolve_trade(self, generation: int) -> None:
        """After the person's offer: play the answers (the partner's, by an LLM call if it is one) until the
        trade is over, even while the table is paused."""
        table = self.table
        for _ in range(10000):
            view = table.view
            if (table.generation != generation or table.finished or table.error
                    or view.state.current_prompt not in TRADE_PROMPTS):
                return
            if table.busy or not await table.tick():
                await asyncio.sleep(0.05)

    def reject(self, proposal_id: int) -> None:
        p = self.agent.proposal
        if p is None or p.id != proposal_id or p.status != "pending":
            return
        p.status = "rejected"
        self.agent.note(f"{self._whom()} rejected proposal #{p.id} ({', '.join(p.steps)}). "
                        "Don't propose it again unless they ask.")
        if self.teammate is not None:
            self.teammate.chat_lines.append(f"({self.person.value} rejected your proposal #{p.id})")
        self.post("system", f"Rejected proposal #{p.id}.")
