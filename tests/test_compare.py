from eval.compare import bootstrap_difference, report


def record(arm, seed, won, vp, calls=10, decisions=10):
    return {
        "arm": arm, "player": {"baseline": "Baseline (one call)", "agent": "Agent (tools)"}[arm],
        "seed": seed, "seat": seed % 4, "opponents": "W,W,F", "max_turns": 250, "model": "m", "effort": "low",
        "won": won, "victory_points": vp, "turns": 80, "capped": False, "decision_points": decisions,
        "model_calls": calls, "analysis_calls": 0, "input_tokens": 1000 * calls, "cached_input_tokens": 0,
        "output_tokens": 100 * calls, "reasoning_tokens": 0, "decision_seconds_mean": 5.0,
        "decision_seconds_p95": 8.0, "fallbacks": 0, "rejected_submissions": 0,
        "by_decision_type": {"turn": {"decisions": decisions, "model_calls": calls, "analysis_calls": 0}},
    }


def test_report_pairs_games_and_reports_differences():
    baseline = [record("baseline", s, won=s < 2, vp=5) for s in range(6)]
    agent = [record("agent", s, won=s < 4, vp=7, calls=20) for s in range(6)]
    unmatched = [record("agent", 99, won=True, vp=10)]  # the baseline never played seed 99
    text = report(baseline + agent + unmatched)
    assert "over 6 paired games" in text
    assert "+33" in text  # win rate: 4/6 - 2/6
    assert "+2.00" in text  # final VP: 7 - 5
    assert "Agent (tools) minus Baseline (one call), over 6 paired games" in text


def test_team_features_are_compared_with_the_run_without_them():
    def team_record(seed, trading, vp):
        r = record("agent", seed, won=False, vp=vp)
        suffix = "" if trading else ", no trades"
        return r | {"arm": "agent" + suffix, "label": "Agent (tools)" + suffix, "partner": "same", "teammate": "WHITE",
                    "teammate_victory_points": vp - 1, "team_plan": True, "trading": trading, "trades": 3 * trading,
                    "plan_changes": 5}

    text = report([team_record(s, True, vp=6) for s in range(4)] + [team_record(s, False, vp=5) for s in range(4)])
    assert "Agent (tools) minus Agent (tools), no trades, over 4 paired games" in text  # with trades minus without
    assert "Team VP, leading partner" in text and "Trades per game" in text
    assert "+1.00" in text


def test_runs_with_different_settings_or_effort_are_told_apart():
    def team(seed, **settings):
        return record("agent", seed, won=False, vp=6) | {"partner": "same", "teammate": "WHITE",
                                                          "teammate_victory_points": 5, **settings}

    earlier = [team(s) for s in range(4)]  # recorded before the structured plan and the threats tool existed
    now = [team(s, team_plan=True, trading=True, structured_plan=True, open_hands=False, threats=True,
                trade_builds=True) for s in range(4)]
    text = report(earlier + now)
    assert ("Agent (tools) minus Agent (tools), free plan, no threats tool, no trade builds, over 4 paired games"
            in text)

    medium = [record("agent", s, won=True, vp=8) | {"effort": "medium"} for s in range(6)]
    text = report([record("agent", s, won=False, vp=6) for s in range(6)] + medium)
    assert "Agent (tools), m medium effort minus Agent (tools), m low effort, over 6 paired games" in text


def test_bootstrap_interval_contains_the_estimate():
    pairs = [({"x": i % 3}, {"x": i % 3 + 1}) for i in range(30)]
    estimate, low, high = bootstrap_difference(pairs, lambda rs: sum(r["x"] for r in rs) / len(rs))
    assert estimate == 1 and low <= estimate <= high
