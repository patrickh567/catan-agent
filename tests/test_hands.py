"""The public replay behind analyze_hands (catan_agent/hands.py): in bot games, from each player's seat, the bank
it rebuilds is the real one, every player's real hand is among the hands it allows, a hand it knows exactly is
right, and the hands it allows have the player's public card count."""

from catanatron.state_functions import player_num_resource_cards

from catan_agent.analysis import analyze_hands, hand
from catan_agent.hands import PublicReplay

from conftest import snapshots


def test_the_replay_rebuilds_the_bank_and_allows_every_real_hand():
    replays = exact = 0
    for game in snapshots(range(10), every=37):
        for viewer in game.state.colors:
            replay = PublicReplay(game, viewer)
            assert replay.bank == list(game.state.resource_freqdeck), game.state.num_turns
            for c in game.state.colors:
                real, hands = tuple(hand(game, c).values()), replay.hands[c]
                assert hands.get(real, 0) > 0, (c, real, sorted(hands.items(), key=lambda kv: -kv[1])[:3])
                assert all(sum(h) == player_num_resource_cards(game.state, c) for h in hands)
                assert abs(sum(hands.values()) - 1) < 1e-9
                if len(hands) == 1:
                    exact += 1
            assert replay.hands[viewer] == {tuple(hand(game, viewer).values()): 1.0}  # your own hand, exactly
            replays += 1
    assert replays > 200 and exact > replays  # most hands are known exactly


def test_analyze_hands_reports_each_other_player_once_with_their_card_count():
    game = next(g for g in snapshots([3], every=11) if g.state.num_turns > 40)
    me = game.state.colors[0]
    report = analyze_hands(game, me)
    assert [p["player"] for p in report["players"]] == [c.value for c in game.state.colors if c != me]
    for entry, c in zip(report["players"], [c for c in game.state.colors if c != me]):
        assert entry["cards"] == player_num_resource_cards(game.state, c)
        known = entry.get("hand") or entry["expected"]
        assert abs(sum(known.values()) - entry["cards"]) < 0.11 * 5  # expected counts, rounded to 0.1 each
        assert all(0 <= p <= 1 for p in entry["can_pay_now"].values())
        if entry["cards"]:
            assert abs(sum(entry["a_steal_gets"].values()) - 1) < 0.03
    # With open hands, the partner's hand is shown exactly
    partner = game.state.colors[2]
    shown = analyze_hands(game, me, partner=partner, partner_hand=hand(game, partner))
    assert next(p for p in shown["players"] if p["player"].startswith(partner.value))["hand"] == hand(game, partner)
