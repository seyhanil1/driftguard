"""The four traffic scenarios. Between scenarios the world snaps back to the healthy regime
(think: rollback / data fix), so each scenario's alerts can be attributed unambiguously."""

from collections.abc import Callable
from dataclasses import dataclass

from .generator import Regime


@dataclass(frozen=True, slots=True)
class Scenario:
    key: str
    title: str
    description: str
    # progress in (0, 1] across the scenario's ticks -> the regime of that tick
    regime_at: Callable[[float], Regime]
    # What a healthy monitoring system must report (used by ``--verify``):
    must_reach_drift: tuple[str, ...] = ()  # features that reach DRIFT in some tick
    must_reach_warning: tuple[str, ...] = ()  # features that reach at least WARNING
    must_stay_below_drift: bool = False  # no feature may reach DRIFT in any tick
    latency_factor: float = 1.0


def _baseline(_: float) -> Regime:
    return Regime()


def _gradual(p: float) -> Regime:
    """Economic downturn: incomes erode, indebtedness and weaker credit creep in."""
    return Regime(income_scale=1.0 - 0.35 * p, dti_shift=0.16 * p, credit_shift=-45.0 * p)


def _sudden(_: float) -> Regime:
    """A new product channel brings an unseen loan purpose (30% of applications)."""
    return Regime(new_purpose_share=0.30)


def _quality(_: float) -> Regime:
    """Upstream pipeline bug: missing incomes, sentinel credit scores, unit error on loans."""
    return Regime(income_nan_rate=0.25, credit_sentinel_rate=0.08, loan_outlier_rate=0.25)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        key="baseline",
        title="Stable baseline",
        description="Traffic drawn from the training distribution.",
        regime_at=_baseline,
        must_stay_below_drift=True,
    ),
    Scenario(
        key="gradual",
        title="Gradual covariate drift",
        description="Income falls up to 35%, debt-to-income rises by 0.16, credit scores slip.",
        regime_at=_gradual,
        must_reach_drift=("income", "debt_to_income"),
        must_reach_warning=("credit_score", "__prediction__"),
        latency_factor=1.05,
    ),
    Scenario(
        key="sudden",
        title="Sudden categorical / concept shift",
        description="Unseen loan_purpose 'crypto_trading' appears; predicted risk jumps.",
        regime_at=_sudden,
        must_reach_drift=("loan_purpose",),
        must_reach_warning=("__prediction__",),
        latency_factor=1.1,
    ),
    Scenario(
        key="quality",
        title="Data-quality anomaly",
        description="25% missing incomes, sentinel credit scores, 25% of loan amounts x1000.",
        regime_at=_quality,
        must_reach_drift=("income", "loan_amount"),
        must_reach_warning=("credit_score",),
        latency_factor=1.3,
    ),
)
SCENARIO_KEYS = tuple(s.key for s in SCENARIOS)
