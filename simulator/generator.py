"""Synthetic retail credit-scoring traffic and the "deployed" scoring model.

``CreditRiskGenerator.sample`` draws applicants from a data-generating process described
by a :class:`Regime`; scenarios perturb the regime. :func:`score` is the production model:
a fixed logistic regression that imputes missing numerics with training medians and
treats unseen loan purposes pessimistically.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

NUMERIC_FEATURES = ("income", "debt_to_income", "credit_score", "loan_amount")
CATEGORICAL_FEATURES = ("employment_type", "loan_purpose")
FEATURE_SCHEMA: dict[str, str] = {
    **dict.fromkeys(NUMERIC_FEATURES, "numeric"),
    **dict.fromkeys(CATEGORICAL_FEATURES, "categorical"),
}

EMPLOYMENT = ("salaried", "self_employed", "contractor", "retired", "unemployed")
EMPLOYMENT_P = (0.62, 0.15, 0.10, 0.08, 0.05)
EMPLOYMENT_INCOME = {  # typical annual income by employment type (USD)
    "salaried": 62_000.0,
    "self_employed": 70_000.0,
    "contractor": 58_000.0,
    "retired": 38_000.0,
    "unemployed": 16_000.0,
}
PURPOSES = (
    "debt_consolidation",
    "home_improvement",
    "auto",
    "education",
    "medical",
    "small_business",
)
PURPOSE_P = (0.35, 0.20, 0.20, 0.10, 0.08, 0.07)
NEW_PURPOSE = "crypto_trading"  # never seen during training

# Logit contribution of the loan purpose in the deployed model. Unseen purposes fall back to
# a pessimistic default, which is what turns a new category into higher predicted risk.
PURPOSE_LOGIT = {
    "debt_consolidation": 0.15,
    "home_improvement": -0.25,
    "auto": -0.10,
    "education": 0.0,
    "medical": 0.35,
    "small_business": 0.45,
}
UNSEEN_PURPOSE_LOGIT = 1.6
EMPLOYMENT_LOGIT = {
    "salaried": -0.2,
    "self_employed": 0.15,
    "contractor": 0.1,
    "retired": 0.0,
    "unemployed": 1.0,
}
# Training medians used to impute missing values at inference time.
IMPUTE = {
    "income": 52_000.0,
    "debt_to_income": 0.28,
    "credit_score": 690.0,
    "loan_amount": 17_000.0,
}


@dataclass(frozen=True, slots=True)
class Regime:
    """Parameters of the world; the default is the training-time ("healthy") regime."""

    income_scale: float = 1.0  # multiplies income (and thus loan sizes)
    dti_shift: float = 0.0  # added to debt-to-income
    credit_shift: float = 0.0  # added to credit score
    new_purpose_share: float = 0.0  # share of applications with the unseen purpose
    income_nan_rate: float = 0.0  # share of applications with income missing
    credit_sentinel_rate: float = 0.0  # share with a sentinel credit score (-1 / 9999)
    loan_outlier_rate: float = 0.0  # share with loan_amount inflated x1000 (unit bug)


class CreditRiskGenerator:
    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def sample(self, n: int, regime: Regime | None = None) -> dict[str, list[Any]]:
        """Return ``{column: values}`` (Python lists; NaN where a value is missing)."""
        r = regime or Regime()
        rng = self._rng
        emp = rng.choice(EMPLOYMENT, size=n, p=EMPLOYMENT_P)
        base = np.array([EMPLOYMENT_INCOME[e] for e in emp])
        income = base * rng.lognormal(0.0, 0.35, n) * r.income_scale
        z_income = np.log(np.maximum(income, 1.0) / 52_000.0)
        credit = np.clip(rng.normal(690.0 + 28.0 * z_income, 62.0), 300.0, 850.0) + r.credit_shift
        dti = np.clip(rng.beta(2.4, 6.0, n) + r.dti_shift, 0.0, 1.5)
        loan = np.round(income * rng.lognormal(np.log(0.32), 0.45, n), -1)

        purpose = rng.choice(PURPOSES, size=n, p=PURPOSE_P).astype(object)
        if r.new_purpose_share > 0:
            purpose[rng.random(n) < r.new_purpose_share] = NEW_PURPOSE

        income = income.astype(np.float64)
        if r.income_nan_rate > 0:
            income[rng.random(n) < r.income_nan_rate] = np.nan
        if r.credit_sentinel_rate > 0:
            hit = rng.random(n) < r.credit_sentinel_rate
            credit[hit] = np.where(rng.random(int(hit.sum())) < 0.5, -1.0, 9999.0)
        if r.loan_outlier_rate > 0:
            loan[rng.random(n) < r.loan_outlier_rate] *= 1000.0

        return {
            "income": np.round(income, 2).tolist(),
            "debt_to_income": np.round(dti, 4).tolist(),
            "credit_score": np.round(credit, 0).tolist(),
            "loan_amount": loan.tolist(),
            "employment_type": emp.tolist(),
            "loan_purpose": purpose.tolist(),
        }


def score(columns: dict[str, list[Any]]) -> FloatArray:
    """Probability of default from the deployed logistic model (vectorised)."""

    def num(name: str) -> FloatArray:
        x = np.asarray(columns[name], dtype=np.float64)
        return np.where(np.isfinite(x), x, IMPUTE[name])

    income, dti = num("income"), num("debt_to_income")
    credit, loan = num("credit_score"), num("loan_amount")
    purpose = np.array(
        [PURPOSE_LOGIT.get(p, UNSEEN_PURPOSE_LOGIT) for p in columns["loan_purpose"]]
    )
    employment = np.array([EMPLOYMENT_LOGIT.get(e, 0.5) for e in columns["employment_type"]])
    logit = (
        -2.55
        + 4.2 * (dti - 0.28)
        - 0.0115 * (credit - 690.0)
        - 0.55 * np.log(np.maximum(income, 1_000.0) / 52_000.0)
        + 1.1 * (loan / np.maximum(income, 1_000.0) - 0.32)
        + purpose
        + employment
    )
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))), dtype=np.float64)


def latency_ms(rng: np.random.Generator, n: int, slow_factor: float = 1.0) -> FloatArray:
    """Right-skewed inference latency, median ~18 ms."""
    return np.asarray(rng.lognormal(np.log(18.0 * slow_factor), 0.35, n), dtype=np.float64)


def rows(columns: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Columns -> per-applicant feature dicts."""
    names = list(columns)
    n = len(columns[names[0]])
    return [{name: columns[name][i] for name in names} for i in range(n)]
