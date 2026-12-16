import numpy as np
import pytest

from simulator.generator import (
    EMPLOYMENT,
    FEATURE_SCHEMA,
    NEW_PURPOSE,
    PURPOSES,
    CreditRiskGenerator,
    Regime,
    latency_ms,
    rows,
    score,
)


def test_schema_and_shapes() -> None:
    cols = CreditRiskGenerator(1).sample(500)
    assert set(cols) == set(FEATURE_SCHEMA)
    assert {len(v) for v in cols.values()} == {500}
    assert set(cols["employment_type"]) <= set(EMPLOYMENT)
    assert set(cols["loan_purpose"]) <= set(PURPOSES)
    assert all(300 <= c <= 850 for c in cols["credit_score"])
    assert all(0 <= d <= 1.5 for d in cols["debt_to_income"])
    assert all(i > 0 for i in cols["income"])


def test_same_seed_is_reproducible_and_seeds_differ() -> None:
    a = CreditRiskGenerator(5).sample(100)
    assert a == CreditRiskGenerator(5).sample(100)
    assert a != CreditRiskGenerator(6).sample(100)


def test_baseline_has_no_anomalies() -> None:
    cols = CreditRiskGenerator(2).sample(4000)
    assert not any(np.isnan(cols["income"]))
    assert NEW_PURPOSE not in cols["loan_purpose"]
    assert max(cols["credit_score"]) <= 850 and min(cols["credit_score"]) >= 300
    assert np.median(cols["loan_amount"]) < 100_000


def test_covariate_regime_moves_the_distributions() -> None:
    g = CreditRiskGenerator(3)
    base = g.sample(4000)
    shifted = g.sample(4000, Regime(income_scale=0.65, dti_shift=0.16, credit_shift=-45))
    assert np.median(shifted["income"]) < 0.75 * np.median(base["income"])
    assert np.mean(shifted["debt_to_income"]) > np.mean(base["debt_to_income"]) + 0.1
    assert np.mean(shifted["credit_score"]) < np.mean(base["credit_score"]) - 30


def test_unseen_category_share_and_missing_and_outliers() -> None:
    cols = CreditRiskGenerator(4).sample(
        6000,
        Regime(
            new_purpose_share=0.3,
            income_nan_rate=0.25,
            credit_sentinel_rate=0.08,
            loan_outlier_rate=0.25,
        ),
    )
    n = 6000
    assert cols["loan_purpose"].count(NEW_PURPOSE) / n == pytest.approx(0.3, abs=0.03)
    assert np.isnan(cols["income"]).mean() == pytest.approx(0.25, abs=0.03)
    sentinels = [c for c in cols["credit_score"] if c in (-1.0, 9999.0)]
    assert len(sentinels) / n == pytest.approx(0.08, abs=0.02)
    assert np.mean(np.array(cols["loan_amount"]) > 1_000_000) == pytest.approx(0.25, abs=0.04)


def test_score_is_probability_and_handles_missing_values() -> None:
    cols = CreditRiskGenerator(7).sample(
        1000, Regime(income_nan_rate=0.3, credit_sentinel_rate=0.1)
    )
    p = score(cols)
    assert p.shape == (1000,) and np.all((p > 0) & (p < 1)) and np.all(np.isfinite(p))


def test_model_responds_sensibly_to_risk_drivers() -> None:
    def one(**over: object) -> float:
        row: dict[str, list[object]] = {
            "income": [52_000.0], "debt_to_income": [0.28], "credit_score": [690.0],
            "loan_amount": [17_000.0], "employment_type": ["salaried"],
            "loan_purpose": ["auto"],
        }  # fmt: skip
        row.update({k: [v] for k, v in over.items()})
        return float(score(row)[0])

    base = one()
    assert one(debt_to_income=0.5) > base
    assert one(credit_score=600.0) > base
    assert one(income=30_000.0) > base
    assert one(employment_type="unemployed") > base
    assert one(loan_purpose=NEW_PURPOSE) > base + 0.1  # unseen purpose is penalised


def test_new_purpose_raises_average_risk() -> None:
    g = CreditRiskGenerator(8)
    assert score(g.sample(4000, Regime(new_purpose_share=0.3))).mean() > (
        score(g.sample(4000)).mean() + 0.03
    )


def test_latency_and_rows_helpers() -> None:
    rng = np.random.default_rng(0)
    lat = latency_ms(rng, 5000)
    assert np.all(lat > 0) and 15 < np.median(lat) < 21
    assert np.median(latency_ms(rng, 5000, 2.0)) > 1.7 * np.median(lat)
    r = rows({"a": [1, 2], "b": ["x", "y"]})
    assert r == [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
