from simulator.scenarios import SCENARIO_KEYS, SCENARIOS


def test_order_and_unique_keys() -> None:
    assert SCENARIO_KEYS == ("baseline", "gradual", "sudden", "quality")
    assert len(set(SCENARIO_KEYS)) == 4


def test_baseline_is_healthy_and_gradual_progresses_monotonically() -> None:
    by = {s.key: s for s in SCENARIOS}
    healthy = by["baseline"].regime_at(1.0)
    assert healthy.income_scale == 1.0 and healthy.new_purpose_share == 0.0
    steps = [by["gradual"].regime_at(p / 6) for p in range(1, 7)]
    assert [r.income_scale for r in steps] == sorted((r.income_scale for r in steps), reverse=True)
    assert [r.dti_shift for r in steps] == sorted(r.dti_shift for r in steps)
    assert steps[-1].income_scale == 0.65 and steps[-1].new_purpose_share == 0.0


def test_sudden_and_quality_are_step_changes_that_do_not_inherit_drift() -> None:
    by = {s.key: s for s in SCENARIOS}
    sudden, quality = by["sudden"].regime_at(0.1), by["quality"].regime_at(0.1)
    assert sudden == by["sudden"].regime_at(1.0) and quality == by["quality"].regime_at(1.0)
    assert sudden.new_purpose_share > 0 and sudden.income_scale == 1.0  # reset covariates
    assert quality.income_nan_rate > 0 and quality.new_purpose_share == 0.0


def test_expectations_are_declared() -> None:
    by = {s.key: s for s in SCENARIOS}
    assert by["baseline"].must_stay_below_drift
    assert "loan_purpose" in by["sudden"].must_reach_drift
    assert {"income", "loan_amount"} <= set(by["quality"].must_reach_drift)
