from catan_agent.compare import bootstrap_difference, report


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
    assert "Agent (tools)" in text and "Baseline (one call)" in text


def test_bootstrap_interval_contains_the_estimate():
    pairs = [({"x": i % 3}, {"x": i % 3 + 1}) for i in range(30)]
    estimate, low, high = bootstrap_difference(pairs, lambda rs: sum(r["x"] for r in rs) / len(rs))
    assert estimate == 1 and low <= estimate <= high
