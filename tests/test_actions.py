from catan_agent.actions import action_id, describe, is_action_id, normalize, parse_id

from conftest import snapshots


def test_ids_are_unique_valid_and_parseable():
    seen_kinds = set()
    for game in snapshots(range(6), every=3):
        ids = [action_id(game, a) for a in game.playable_actions]
        assert len(ids) == len(set(ids)), ids
        for action, aid in zip(game.playable_actions, ids):
            assert normalize(aid) == aid
            assert is_action_id(aid), aid
            kind, _ = parse_id(aid)
            assert kind is not None, aid
            seen_kinds.add(kind)
            assert describe(game, action.color, action)
    # the snapshots should exercise most action types
    assert {"settlement", "road", "city", "roll", "end_turn", "robber", "trade"} <= seen_kinds


def test_normalize_forgives_case_spacing_and_order():
    assert normalize(" Road@13-12 ") == "road@12-13"
    assert normalize("PLAY_YEAR_OF_PLENTY:ore+wood") == "play_year_of_plenty:wood+ore"
    assert normalize("trade:4Wood>Brick") == "trade:4wood>brick"
    assert not is_action_id("settle@12")
    assert parse_id("robber@tile7:steal_blue") == ("robber", (7, "BLUE"))
    assert parse_id("trade:2ore>wheat") == ("trade", (2, "ORE", "WHEAT"))
