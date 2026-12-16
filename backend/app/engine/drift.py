"""Statistical drift engine.

Pure NumPy/SciPy: no web-framework, ORM or I/O imports, so it is trivially testable and
reusable (e.g. from an offline batch job).

Conventions
-----------
* Low-level statistics (``psi_*``, ``ks_two_sample``, ``wasserstein``, ``chi_square_*``)
  return ``nan`` (never raise, never ``inf``) when the statistic is undefined, e.g. one of
  the samples is empty. Programming errors (mismatched array lengths, invalid thresholds)
  still raise ``ValueError``.
* High-level ``analyze_*`` functions convert ``nan`` to ``None`` and fold everything into
  a :class:`FeatureDriftResult` with a :class:`DriftStatus`.
* Numeric inputs are sanitised first: ``None``, ``NaN``, ``+-inf`` and unparsable values are
  dropped.
* Categorical inputs are stringified; ``None``/``NaN`` become the ``__missing__`` category.

PSI details
-----------
Proportions are floored at ``EPSILON`` so empty buckets never cause a division by zero or
``log(0)``. Numeric PSI uses the reference's (quantile-based) bin edges; values outside the
reference range fall into the first/last bin.
"""

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FloatArray = NDArray[np.float64]

EPSILON: Final[float] = 1e-4
# Add-half (Jeffreys) smoothing used by ``analyze_*``. Without it, a single empty bucket in a
# small window adds ~0.7 to PSI (proportion floored at EPSILON), giving ~6% false drift
# alarms at 50 rows; with it the null exceedance rate matches ``alpha`` (see psi_noise_floor).
DEFAULT_PSI_PSEUDO_COUNT: Final[float] = 0.5
MISSING_CATEGORY: Final[str] = "__missing__"
# Reserved pseudo-feature: the model's output, monitored like any other column.
PREDICTION_FEATURE: Final[str] = "__prediction__"
DEFAULT_BINS: Final[int] = 10
DEFAULT_SAMPLE_SIZE: Final[int] = 1000
_QUANTILE_LABELS: Final[dict[str, float]] = {
    "p01": 0.01,
    "p05": 0.05,
    "p25": 0.25,
    "p50": 0.50,
    "p75": 0.75,
    "p95": 0.95,
    "p99": 0.99,
}


class FeatureType(StrEnum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"


class DriftStatus(StrEnum):
    OK = "ok"
    WARNING = "warning"
    DRIFT = "drift"
    INSUFFICIENT_DATA = "insufficient_data"


# Higher == worse. ``insufficient_data`` ranks lowest so it never masks a real signal.
STATUS_SEVERITY: Final[dict[DriftStatus, int]] = {
    DriftStatus.INSUFFICIENT_DATA: 0,
    DriftStatus.OK: 1,
    DriftStatus.WARNING: 2,
    DriftStatus.DRIFT: 3,
}


def worst_status(statuses: Iterable[DriftStatus]) -> DriftStatus:
    """Most severe status; ``INSUFFICIENT_DATA`` for an empty iterable."""
    return max(statuses, key=lambda s: STATUS_SEVERITY[s], default=DriftStatus.INSUFFICIENT_DATA)


@dataclass(frozen=True, slots=True)
class DriftThresholds:
    psi_warning: float = 0.1
    psi_drift: float = 0.25
    alpha: float = 0.01
    min_samples: int = 30
    # Data quality: absolute increase of the missing-value rate / out-of-reference-range
    # rate over its baseline that counts as a warning / drift (if statistically significant).
    quality_warning: float = 0.05
    quality_drift: float = 0.20

    def __post_init__(self) -> None:
        if not 0 <= self.psi_warning <= self.psi_drift:
            raise ValueError("require 0 <= psi_warning <= psi_drift")
        if not 0 <= self.quality_warning <= self.quality_drift <= 1:
            raise ValueError("require 0 <= quality_warning <= quality_drift <= 1")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if self.min_samples < 1:
            raise ValueError("min_samples must be >= 1")


class KSResult(NamedTuple):
    statistic: float
    pvalue: float


class Chi2Result(NamedTuple):
    statistic: float
    pvalue: float
    dof: int


@dataclass(frozen=True, slots=True)
class FeatureDriftResult:
    feature_type: FeatureType
    status: DriftStatus
    psi: float | None
    ks_stat: float | None
    ks_pvalue: float | None
    wasserstein: float | None
    chi2_stat: float | None
    chi2_pvalue: float | None
    reference_size: int
    current_size: int  # usable (non-missing) observations
    missing_rate: float | None = None  # share of missing/non-finite values in the window
    # Numeric only: share of usable values outside the reference [min, max].
    out_of_range_rate: float | None = None


# --------------------------------------------------------------------------- sanitising


def _try_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan


def clean_numeric(values: Iterable[Any] | None) -> FloatArray:
    """Return a flat float64 array with every non-finite / unparsable entry removed."""
    if values is None:
        return np.empty(0, dtype=np.float64)
    seq: Any = values if isinstance(values, np.ndarray) else list(values)
    try:
        arr = np.asarray(seq, dtype=np.float64)
    except (TypeError, ValueError):
        arr = np.fromiter((_try_float(v) for v in seq), dtype=np.float64)
    flat = arr.ravel()
    return flat[np.isfinite(flat)]


def categorical_counts(values: Iterable[Any] | None) -> dict[str, int]:
    """Count categories after stringification; ``None``/``NaN`` map to ``__missing__``."""
    if values is None:
        return {}
    counter: Counter[str] = Counter()
    for v in values:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            counter[MISSING_CATEGORY] += 1
        else:
            counter[str(v)] += 1
    return dict(counter)


def _finite_or_none(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


# ------------------------------------------------------------------------------- PSI


def psi_from_counts(
    reference_counts: Iterable[float],
    current_counts: Iterable[float],
    eps: float = EPSILON,
    pseudo_count: float = 0.0,
) -> float:
    """PSI between two aligned bucket-count vectors.

    ``PSI = sum((q_i - p_i) * ln(q_i / p_i))`` with proportions floored at ``eps``.
    ``pseudo_count`` (default 0 = textbook PSI) is added to every bucket before normalising.
    Returns ``nan`` if either side has no observations. Always ``>= 0`` and symmetric.
    """
    ref = np.asarray(list(reference_counts), dtype=np.float64)
    cur = np.asarray(list(current_counts), dtype=np.float64)
    if ref.shape != cur.shape:
        raise ValueError("reference and current counts must have the same length")
    if eps <= 0 or pseudo_count < 0:
        raise ValueError("eps must be positive and pseudo_count non-negative")
    if ref.size == 0 or np.any(ref < 0) or np.any(cur < 0):
        return math.nan
    ref_total, cur_total = ref.sum(), cur.sum()
    if ref_total <= 0 or cur_total <= 0:
        return math.nan
    k = ref.size
    p = np.clip((ref + pseudo_count) / (ref_total + pseudo_count * k), eps, None)
    q = np.clip((cur + pseudo_count) / (cur_total + pseudo_count * k), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def bin_counts(values: FloatArray, edges: Iterable[float]) -> list[int]:
    """Histogram ``values`` using ``edges`` (len = bins + 1).

    Only the inner edges matter: values below the first / above the last edge are assigned
    to the first / last bin so no observation is silently dropped.
    """
    edge_arr = np.asarray(list(edges), dtype=np.float64)
    if edge_arr.size < 2:
        raise ValueError("need at least two edges")
    idx = np.searchsorted(edge_arr[1:-1], values, side="right")
    return [int(c) for c in np.bincount(idx, minlength=edge_arr.size - 1)]


def psi_numeric(
    reference: "NumericReference", current: Iterable[Any] | None, pseudo_count: float = 0.0
) -> float:
    """PSI of ``current`` against a numeric reference histogram.

    Values outside the reference range fall into the first/last bin; their *share* is
    reported separately (``out_of_range_rate``) because clamping dilutes outlier bursts.
    """
    data = clean_numeric(current)
    if data.size == 0:
        return math.nan
    return psi_from_counts(
        reference.counts, bin_counts(data, reference.edges), pseudo_count=pseudo_count
    )


def psi_categorical(
    reference_counts: Mapping[str, int],
    current_counts: Mapping[str, int],
    eps: float = EPSILON,
    pseudo_count: float = 0.0,
) -> float:
    """PSI over the union of categories (a category absent on one side counts as 0)."""
    keys = sorted(set(reference_counts) | set(current_counts))
    if not keys:
        return math.nan
    return psi_from_counts(
        [reference_counts.get(k, 0) for k in keys],
        [current_counts.get(k, 0) for k in keys],
        eps,
        pseudo_count,
    )


# --------------------------------------------------------------- KS / Wasserstein / chi²


def ks_two_sample(reference: Iterable[Any] | None, current: Iterable[Any] | None) -> KSResult:
    """Two-sample Kolmogorov-Smirnov test; ``(nan, nan)`` if either sample is empty."""
    ref, cur = clean_numeric(reference), clean_numeric(current)
    if ref.size == 0 or cur.size == 0:
        return KSResult(math.nan, math.nan)
    res = stats.ks_2samp(ref, cur)
    return KSResult(float(res.statistic), float(res.pvalue))


def wasserstein(reference: Iterable[Any] | None, current: Iterable[Any] | None) -> float:
    """1-D Wasserstein / Earth Mover's distance (in the feature's own units)."""
    ref, cur = clean_numeric(reference), clean_numeric(current)
    if ref.size == 0 or cur.size == 0:
        return math.nan
    return float(stats.wasserstein_distance(ref, cur))


def chi_square_homogeneity(
    reference_counts: Mapping[str, int], current_counts: Mapping[str, int]
) -> Chi2Result:
    """Chi-square test of homogeneity on the 2 x K contingency table (reference vs current).

    Treats *both* samples as finite (unlike goodness-of-fit against fixed reference
    proportions), so unseen categories and zero cells never produce a zero expected count.
    Categories with zero total are dropped. A single remaining category means the two
    samples are trivially identical: ``(0.0, 1.0, 0)``. Empty side: ``(nan, nan, 0)``.
    """
    keys = sorted(set(reference_counts) | set(current_counts))
    ref = np.array([reference_counts.get(k, 0) for k in keys], dtype=np.float64)
    cur = np.array([current_counts.get(k, 0) for k in keys], dtype=np.float64)
    if ref.sum() <= 0 or cur.sum() <= 0 or np.any(ref < 0) or np.any(cur < 0):
        return Chi2Result(math.nan, math.nan, 0)
    keep = (ref + cur) > 0
    table = np.vstack([ref[keep], cur[keep]])
    if table.shape[1] < 2:
        return Chi2Result(0.0, 1.0, 0)
    chi2, pvalue, dof, _ = stats.chi2_contingency(table)
    return Chi2Result(float(chi2), float(pvalue), int(dof))


# ------------------------------------------------------------------------- references


@dataclass(frozen=True, slots=True)
class NumericReference:
    """Compact, serialisable summary of a numeric reference sample."""

    edges: tuple[float, ...]
    counts: tuple[int, ...]
    count: int
    mean: float
    std: float
    min: float
    max: float
    quantiles: dict[str, float]
    sample: tuple[float, ...]  # quantile-compressed sample (exact when count <= its size)
    missing_rate: float = 0.0  # share of null/non-finite values in the raw reference data

    def to_storage(self) -> tuple[dict[str, Any], dict[str, Any]]:
        histogram = {
            "type": FeatureType.NUMERIC.value,
            "edges": list(self.edges),
            "counts": list(self.counts),
        }
        summary = {
            "type": FeatureType.NUMERIC.value,
            "count": self.count,
            "mean": self.mean,
            "std": self.std,
            "min": self.min,
            "max": self.max,
            "quantiles": dict(self.quantiles),
            "sample": list(self.sample),
            "missing_rate": self.missing_rate,
        }
        return histogram, summary

    @classmethod
    def from_storage(
        cls, histogram: Mapping[str, Any], summary: Mapping[str, Any]
    ) -> "NumericReference":
        try:
            if histogram["type"] != FeatureType.NUMERIC.value:
                raise ValueError("not a numeric reference")
            return cls(
                edges=tuple(float(e) for e in histogram["edges"]),
                counts=tuple(int(c) for c in histogram["counts"]),
                count=int(summary["count"]),
                mean=float(summary["mean"]),
                std=float(summary["std"]),
                min=float(summary["min"]),
                max=float(summary["max"]),
                quantiles={str(k): float(v) for k, v in summary["quantiles"].items()},
                sample=tuple(float(s) for s in summary["sample"]),
                missing_rate=float(summary.get("missing_rate", 0.0)),
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"malformed numeric reference: {exc!r}") from exc


@dataclass(frozen=True, slots=True)
class CategoricalReference:
    categories: tuple[str, ...]
    counts: tuple[int, ...]
    count: int

    @property
    def counts_by_category(self) -> dict[str, int]:
        return dict(zip(self.categories, self.counts, strict=True))

    @property
    def missing_rate(self) -> float:
        return self.counts_by_category.get(MISSING_CATEGORY, 0) / self.count if self.count else 0.0

    def to_storage(self) -> tuple[dict[str, Any], dict[str, Any]]:
        histogram = {
            "type": FeatureType.CATEGORICAL.value,
            "categories": list(self.categories),
            "counts": list(self.counts),
        }
        top = sorted(self.counts_by_category.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        summary = {
            "type": FeatureType.CATEGORICAL.value,
            "count": self.count,
            "n_categories": len(self.categories),
            "top_categories": [{"category": k, "count": v} for k, v in top],
        }
        return histogram, summary

    @classmethod
    def from_storage(
        cls, histogram: Mapping[str, Any], summary: Mapping[str, Any]
    ) -> "CategoricalReference":
        try:
            if histogram["type"] != FeatureType.CATEGORICAL.value:
                raise ValueError("not a categorical reference")
            return cls(
                categories=tuple(str(c) for c in histogram["categories"]),
                counts=tuple(int(c) for c in histogram["counts"]),
                count=int(summary["count"]),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed categorical reference: {exc!r}") from exc


def _quantile_edges(data: FloatArray, n_bins: int) -> FloatArray:
    edges = np.unique(np.quantile(data, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 2:
        # Constant feature. Out-of-range values are clamped into the end bins, so a single
        # bin would make *any* later change invisible to PSI. Use three bins instead
        # (below / the constant / above): any deviation lands outside the reference bin.
        v = float(edges[0])
        d = max(abs(v), 1.0) * 1e-9
        return np.array([v - 2 * d, v - d, v + d, v + 2 * d], dtype=np.float64)
    return edges.astype(np.float64)


def build_numeric_reference(
    values: Iterable[Any] | None,
    n_bins: int = DEFAULT_BINS,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> NumericReference:
    """Summarise a reference sample into equal-frequency bins plus a compressed sample.

    Raises ``ValueError`` if no finite value is present (a reference cannot be empty).
    Tied values may collapse bins, so fewer than ``n_bins`` bins can result.
    """
    if n_bins < 1 or sample_size < 1:
        raise ValueError("n_bins and sample_size must be >= 1")
    raw: Any = values if isinstance(values, np.ndarray) else list(values or [])
    total = int(np.size(raw)) if isinstance(raw, np.ndarray) else len(raw)
    data = clean_numeric(raw)
    if data.size == 0:
        raise ValueError("reference contains no finite numeric values")
    edges = _quantile_edges(data, n_bins)
    counts = bin_counts(data, edges)
    if data.size <= sample_size:
        sample = np.sort(data)
    else:
        probs = (np.arange(sample_size) + 0.5) / sample_size
        sample = np.quantile(data, probs)
    quantiles = {k: float(np.quantile(data, q)) for k, q in _QUANTILE_LABELS.items()}
    return NumericReference(
        edges=tuple(float(e) for e in edges),
        counts=tuple(counts),
        count=int(data.size),
        mean=float(data.mean()),
        std=float(data.std()),
        min=float(data.min()),
        max=float(data.max()),
        quantiles=quantiles,
        sample=tuple(float(s) for s in sample),
        missing_rate=float((total - data.size) / total),
    )


def build_categorical_reference(values: Iterable[Any] | None) -> CategoricalReference:
    counts = categorical_counts(values)
    if not counts:
        raise ValueError("reference contains no values")
    keys = sorted(counts)
    return CategoricalReference(
        categories=tuple(keys),
        counts=tuple(counts[k] for k in keys),
        count=sum(counts.values()),
    )


# -------------------------------------------------------------------- classification


def psi_noise_floor(
    n_bins: int, reference_size: int, current_size: int, alpha: float = 0.01
) -> float:
    """PSI value that two samples of the *same* distribution exceed with probability ``alpha``.

    Under no drift, ``PSI ~= chi2_{k-1} * (1/n_ref + 1/n_cur)`` (``k`` = number of bins), so
    the floor is that distribution's ``1 - alpha`` quantile. The mean alone is ~0.19 for
    10 bins and 50 current rows — already above the conventional 0.1 "warning" line — so
    without a floor small windows raise false alarms. Returns 0 when it cannot be computed.
    """
    if n_bins < 2 or reference_size < 1 or current_size < 1:
        return 0.0
    scale = 1.0 / reference_size + 1.0 / current_size
    return float(stats.chi2.isf(alpha, n_bins - 1) * scale)


def classify_drift(
    psi: float | None,
    pvalue: float | None,
    current_size: int,
    thresholds: DriftThresholds,
    *,
    n_bins: int = 0,
    reference_size: int = 0,
) -> DriftStatus:
    """Map test outputs to a status.

    * too few current samples, or no usable statistic  -> ``INSUFFICIENT_DATA``
    * PSI >= ``psi_drift``                              -> ``DRIFT``
    * PSI >= ``psi_warning`` or p-value < ``alpha``     -> ``WARNING``
    * otherwise                                         -> ``OK``

    Each PSI threshold is ``max(threshold, psi_noise_floor(...))`` (when ``n_bins`` and
    ``reference_size`` are given), so sampling noise in small windows is not mistaken for
    drift; for large samples the floor is below the thresholds and the conventional PSI
    cut-offs apply unchanged. The reported PSI itself stays raw.

    A significant p-value alone only escalates to ``WARNING``: with large samples, tiny
    (practically irrelevant) shifts are statistically significant, so PSI — an effect-size
    measure — is what decides ``DRIFT``.
    """
    if current_size < thresholds.min_samples:
        return DriftStatus.INSUFFICIENT_DATA
    psi_ok = psi is not None and math.isfinite(psi)
    p_ok = pvalue is not None and math.isfinite(pvalue)
    if not psi_ok and not p_ok:
        return DriftStatus.INSUFFICIENT_DATA
    floor = psi_noise_floor(n_bins, reference_size, current_size, thresholds.alpha)
    if psi_ok and psi >= max(thresholds.psi_drift, floor):  # type: ignore[operator]
        return DriftStatus.DRIFT
    if (psi_ok and psi >= max(thresholds.psi_warning, floor)) or (  # type: ignore[operator]
        p_ok and pvalue < thresholds.alpha  # type: ignore[operator]
    ):
        return DriftStatus.WARNING
    return DriftStatus.OK


# ------------------------------------------------------------------------- analysis


def classify_rate_increase(
    baseline_rate: float,
    current_rate: float | None,
    total: int,
    thresholds: DriftThresholds,
) -> DriftStatus:
    """Data-quality check: did a bad-value rate (missing / out-of-range) rise over baseline?

    Only a *significant* increase (one-sided binomial test at ``alpha``) counts, and its
    size decides severity (``quality_warning`` / ``quality_drift``). Needs at least
    ``min_samples`` rows, otherwise ``INSUFFICIENT_DATA``.
    """
    if current_rate is None or total < thresholds.min_samples:
        return DriftStatus.INSUFFICIENT_DATA
    delta = current_rate - baseline_rate
    if delta < thresholds.quality_warning:
        return DriftStatus.OK
    k = round(current_rate * total)
    p0 = min(max(baseline_rate, 1e-6), 1.0)
    pvalue = float(stats.binomtest(k, total, p0, "greater").pvalue)
    if pvalue >= thresholds.alpha:
        return DriftStatus.OK
    return DriftStatus.DRIFT if delta >= thresholds.quality_drift else DriftStatus.WARNING


def expected_out_of_range_rate(reference_size: int) -> float:
    """P(a fresh draw lies outside the min/max of ``reference_size`` samples) = 2/(n+1)."""
    return 2.0 / (reference_size + 1)


def analyze_numeric(
    reference: NumericReference,
    current: Iterable[Any] | None,
    thresholds: DriftThresholds | None = None,
) -> FeatureDriftResult:
    """PSI + KS + Wasserstein (+ missing-rate check) of ``current`` against ``reference``.

    ``None``/NaN/inf entries are excluded from the distribution tests but counted in
    ``missing_rate``; a surge of missing values is itself reported as drift, even when too
    few usable values remain for the distribution tests.
    """
    th = thresholds or DriftThresholds()
    raw: Any = current if isinstance(current, np.ndarray) else list(current or [])
    total = int(np.size(raw)) if isinstance(raw, np.ndarray) else len(raw)
    data = clean_numeric(raw)
    missing_rate = float((total - data.size) / total) if total else None
    psi = psi_numeric(reference, data, DEFAULT_PSI_PSEUDO_COUNT)
    ks = ks_two_sample(reference.sample, data)
    wd = wasserstein(reference.sample, data)
    dist_status = classify_drift(
        psi,
        ks.pvalue,
        int(data.size),
        th,
        n_bins=len(reference.counts),
        reference_size=reference.count,
    )
    oor_rate = (
        float(((data < reference.edges[0]) | (data > reference.edges[-1])).mean())
        if data.size
        else None
    )
    status = worst_status(
        [
            dist_status,
            classify_rate_increase(reference.missing_rate, missing_rate, total, th),
            classify_rate_increase(
                expected_out_of_range_rate(reference.count), oor_rate, int(data.size), th
            ),
        ]
    )
    return FeatureDriftResult(
        feature_type=FeatureType.NUMERIC,
        status=status,
        psi=_finite_or_none(psi),
        ks_stat=_finite_or_none(ks.statistic),
        ks_pvalue=_finite_or_none(ks.pvalue),
        wasserstein=_finite_or_none(wd),
        chi2_stat=None,
        chi2_pvalue=None,
        reference_size=reference.count,
        current_size=int(data.size),
        missing_rate=missing_rate,
        out_of_range_rate=oor_rate,
    )


def analyze_categorical(
    reference: CategoricalReference,
    current: Iterable[Any] | None,
    thresholds: DriftThresholds | None = None,
) -> FeatureDriftResult:
    """PSI + chi-square (+ missing-rate check) of ``current`` against ``reference``."""
    th = thresholds or DriftThresholds()
    cur_counts = categorical_counts(current)
    cur_size = sum(cur_counts.values())
    ref_counts = reference.counts_by_category
    missing_rate = cur_counts.get(MISSING_CATEGORY, 0) / cur_size if cur_size else None
    psi = psi_categorical(ref_counts, cur_counts, pseudo_count=DEFAULT_PSI_PSEUDO_COUNT)
    chi2 = chi_square_homogeneity(ref_counts, cur_counts)
    dist_status = classify_drift(
        psi,
        chi2.pvalue,
        cur_size,
        th,
        n_bins=len(reference.categories),
        reference_size=reference.count,
    )
    status = worst_status(
        [dist_status, classify_rate_increase(reference.missing_rate, missing_rate, cur_size, th)]
    )
    return FeatureDriftResult(
        feature_type=FeatureType.CATEGORICAL,
        status=status,
        psi=_finite_or_none(psi),
        ks_stat=None,
        ks_pvalue=None,
        wasserstein=None,
        chi2_stat=_finite_or_none(chi2.statistic),
        chi2_pvalue=_finite_or_none(chi2.pvalue),
        reference_size=reference.count,
        current_size=cur_size,
        missing_rate=missing_rate,
    )
