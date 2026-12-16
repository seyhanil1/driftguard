import math

import numpy as np
import pytest
from scipy import stats

from app.engine.drift import (
    CategoricalReference,
    DriftStatus,
    DriftThresholds,
    FeatureType,
    NumericReference,
    analyze_categorical,
    analyze_numeric,
    bin_counts,
    build_categorical_reference,
    build_numeric_reference,
    categorical_counts,
    chi_square_homogeneity,
    classify_drift,
    clean_numeric,
    ks_two_sample,
    psi_categorical,
    psi_from_counts,
    psi_noise_floor,
    psi_numeric,
    wasserstein,
    worst_status,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


# ------------------------------------------------------------------------ sanitising


class TestCleanNumeric:
    def test_drops_nan_inf_none_and_garbage(self) -> None:
        out = clean_numeric([1, None, float("nan"), float("inf"), -math.inf, "x", 2.5, "3"])
        assert out.tolist() == [1.0, 2.5, 3.0]

    def test_none_and_empty(self) -> None:
        assert clean_numeric(None).size == 0
        assert clean_numeric([]).size == 0

    def test_accepts_generators_and_ndarrays(self) -> None:
        assert clean_numeric(x for x in (1, 2)).tolist() == [1.0, 2.0]
        assert clean_numeric(np.array([[1.0, np.nan], [3.0, 4.0]])).tolist() == [1.0, 3.0, 4.0]


class TestCategoricalCounts:
    def test_missing_and_stringification(self) -> None:
        counts = categorical_counts(["a", "a", None, float("nan"), 1, True])
        assert counts == {"a": 2, "__missing__": 2, "1": 1, "True": 1}

    def test_none_input(self) -> None:
        assert categorical_counts(None) == {}


# ---------------------------------------------------------------------------- PSI


class TestPSI:
    def test_known_value(self) -> None:
        # (0.2-0.5)ln(0.4) + 0 + (0.5-0.2)ln(2.5) = 0.6 * ln(2.5)
        assert psi_from_counts([50, 30, 20], [20, 30, 50]) == pytest.approx(0.6 * math.log(2.5))

    def test_identical_is_zero(self) -> None:
        assert psi_from_counts([10, 20, 30], [10, 20, 30]) == 0.0

    def test_scale_invariant(self) -> None:
        assert psi_from_counts([1, 2, 3], [3, 2, 1]) == pytest.approx(
            psi_from_counts([100, 200, 300], [3000, 2000, 1000])
        )

    def test_symmetric_and_non_negative(self, rng: np.random.Generator) -> None:
        for _ in range(50):
            a, b = rng.integers(0, 100, 8), rng.integers(0, 100, 8)
            if a.sum() == 0 or b.sum() == 0:
                continue
            fwd, rev = psi_from_counts(a, b), psi_from_counts(b, a)
            assert fwd >= 0
            assert fwd == pytest.approx(rev)

    def test_zero_bucket_is_finite(self) -> None:
        # Empty bucket on either side must not yield inf / nan / ZeroDivisionError.
        assert math.isfinite(psi_from_counts([100, 0, 50], [0, 100, 50]))
        assert math.isfinite(psi_from_counts([0, 100], [100, 0]))

    def test_empty_inputs_are_nan(self) -> None:
        assert math.isnan(psi_from_counts([], []))
        assert math.isnan(psi_from_counts([0, 0], [1, 2]))
        assert math.isnan(psi_from_counts([1, 2], [0, 0]))

    def test_bad_arguments_raise(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            psi_from_counts([1, 2], [1, 2, 3])
        with pytest.raises(ValueError, match="eps"):
            psi_from_counts([1], [1], eps=0)

    def test_negative_counts_are_nan(self) -> None:
        assert math.isnan(psi_from_counts([-1, 2], [1, 2]))

    def test_pseudo_count_softens_empty_buckets(self) -> None:
        raw = psi_from_counts([10] * 10, [5, 5, 5, 5, 5, 5, 5, 5, 10, 0])  # one empty bucket
        smooth = psi_from_counts([10] * 10, [5, 5, 5, 5, 5, 5, 5, 5, 10, 0], pseudo_count=0.5)
        assert 0 < smooth < raw

    def test_pseudo_count_negligible_for_large_samples(self) -> None:
        a, b = [50_000, 30_000, 20_000], [20_000, 30_000, 50_000]
        assert psi_from_counts(a, b, pseudo_count=0.5) == pytest.approx(
            psi_from_counts(a, b), rel=1e-4
        )

    def test_negative_pseudo_count_raises(self) -> None:
        with pytest.raises(ValueError):
            psi_from_counts([1], [1], pseudo_count=-1)

    def test_numeric_same_distribution_is_small(self, rng: np.random.Generator) -> None:
        ref = build_numeric_reference(rng.normal(0, 1, 5000))
        assert psi_numeric(ref, rng.normal(0, 1, 5000)) < 0.05

    def test_numeric_shift_is_large(self, rng: np.random.Generator) -> None:
        ref = build_numeric_reference(rng.normal(0, 1, 5000))
        assert psi_numeric(ref, rng.normal(2, 1, 5000)) > 0.25

    def test_numeric_empty_current(self, rng: np.random.Generator) -> None:
        ref = build_numeric_reference(rng.normal(0, 1, 100))
        assert math.isnan(psi_numeric(ref, []))
        assert math.isnan(psi_numeric(ref, [None, float("nan")]))

    def test_categorical_known_value(self) -> None:
        got = psi_categorical({"a": 50, "b": 30, "c": 20}, {"a": 20, "b": 30, "c": 50})
        assert got == pytest.approx(0.6 * math.log(2.5))

    def test_categorical_unseen_and_vanished_categories(self) -> None:
        got = psi_categorical({"a": 100}, {"b": 100})
        assert math.isfinite(got)
        assert got > 0.25

    def test_categorical_empty(self) -> None:
        assert math.isnan(psi_categorical({}, {}))
        assert math.isnan(psi_categorical({"a": 5}, {}))


class TestBinCounts:
    def test_out_of_range_goes_to_end_bins(self) -> None:
        edges = [0.0, 1.0, 2.0, 3.0]
        counts = bin_counts(np.array([-100.0, 0.5, 1.5, 2.5, 100.0]), edges)
        assert counts == [2, 1, 2]

    def test_total_preserved(self, rng: np.random.Generator) -> None:
        data = rng.normal(size=1000)
        assert sum(bin_counts(data, [-1.0, 0.0, 1.0])) == 1000

    def test_needs_two_edges(self) -> None:
        with pytest.raises(ValueError):
            bin_counts(np.array([1.0]), [0.0])


# ---------------------------------------------------------------------------- KS


class TestKS:
    def test_matches_scipy(self, rng: np.random.Generator) -> None:
        a, b = rng.normal(0, 1, 300), rng.normal(0.3, 1.2, 200)
        res = ks_two_sample(a, b)
        expected = stats.ks_2samp(a, b)
        assert res.statistic == pytest.approx(expected.statistic)
        assert res.pvalue == pytest.approx(expected.pvalue)

    def test_identical_samples(self, rng: np.random.Generator) -> None:
        a = rng.normal(size=100)
        res = ks_two_sample(a, a.copy())
        assert res.statistic == 0.0
        assert res.pvalue == pytest.approx(1.0)

    def test_disjoint_samples(self) -> None:
        res = ks_two_sample(np.arange(100.0), np.arange(1000.0, 1100.0))
        assert res.statistic == 1.0
        assert res.pvalue < 1e-10

    def test_empty_is_nan(self) -> None:
        for a, b in (([], [1.0, 2.0]), ([1.0], []), (None, None), ([float("nan")], [1.0])):
            res = ks_two_sample(a, b)
            assert math.isnan(res.statistic) and math.isnan(res.pvalue)

    def test_single_observations(self) -> None:
        res = ks_two_sample([1.0], [2.0])
        assert math.isfinite(res.statistic)

    def test_nans_are_ignored(self) -> None:
        clean = ks_two_sample([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
        dirty = ks_two_sample([1.0, float("nan"), 2.0, 3.0], [2.0, None, 3.0, 4.0])
        assert dirty == clean


# ----------------------------------------------------------------------- Wasserstein


class TestWasserstein:
    def test_known_values(self) -> None:
        assert wasserstein([0.0, 1.0], [1.0, 2.0]) == pytest.approx(1.0)
        assert wasserstein([0.0, 0.0], [3.0, 3.0]) == pytest.approx(3.0)

    def test_identical_is_zero(self) -> None:
        assert wasserstein([1, 2, 3], [1, 2, 3]) == 0.0

    def test_pure_shift_equals_shift(self, rng: np.random.Generator) -> None:
        a = rng.normal(size=500)
        assert wasserstein(a, a + 2.5) == pytest.approx(2.5)

    def test_symmetric(self, rng: np.random.Generator) -> None:
        a, b = rng.normal(size=100), rng.exponential(size=80)
        assert wasserstein(a, b) == pytest.approx(wasserstein(b, a))

    def test_empty_is_nan(self) -> None:
        assert math.isnan(wasserstein([], [1.0]))
        assert math.isnan(wasserstein([1.0], None))
        assert math.isnan(wasserstein([float("inf")], [1.0]))


# --------------------------------------------------------------------------- Chi²


class TestChiSquare:
    def test_matches_scipy(self) -> None:
        ref, cur = {"a": 50, "b": 30, "c": 20}, {"a": 20, "b": 35, "c": 45}
        res = chi_square_homogeneity(ref, cur)
        chi2, p, dof, _ = stats.chi2_contingency([[50, 30, 20], [20, 35, 45]])
        assert res.statistic == pytest.approx(chi2)
        assert res.pvalue == pytest.approx(p)
        assert res.dof == dof
        assert res.pvalue < 0.001

    def test_same_distribution_not_significant(self) -> None:
        res = chi_square_homogeneity({"a": 500, "b": 300}, {"a": 250, "b": 150})
        assert res.statistic == pytest.approx(0.0)
        assert res.pvalue == pytest.approx(1.0)

    def test_unseen_category_is_handled(self) -> None:
        res = chi_square_homogeneity({"a": 100, "b": 100}, {"a": 50, "b": 50, "zzz": 100})
        assert math.isfinite(res.statistic)
        assert res.pvalue < 0.001

    def test_single_category_is_trivially_identical(self) -> None:
        assert chi_square_homogeneity({"a": 10}, {"a": 20}) == (0.0, 1.0, 0)

    def test_zero_total_columns_dropped(self) -> None:
        res = chi_square_homogeneity({"a": 10, "b": 0}, {"a": 5, "b": 0})
        assert res == (0.0, 1.0, 0)

    def test_empty_side_is_nan(self) -> None:
        for ref, cur in (({}, {"a": 1}), ({"a": 1}, {}), ({}, {})):
            res = chi_square_homogeneity(ref, cur)
            assert math.isnan(res.statistic) and math.isnan(res.pvalue)

    def test_negative_counts_are_nan(self) -> None:
        assert math.isnan(chi_square_homogeneity({"a": -1, "b": 5}, {"a": 1, "b": 5}).pvalue)


# ----------------------------------------------------------------------- references


class TestNumericReference:
    def test_basic_summary(self, rng: np.random.Generator) -> None:
        data = rng.normal(10, 2, 5000)
        ref = build_numeric_reference(data)
        assert ref.count == 5000
        assert sum(ref.counts) == 5000
        assert len(ref.edges) == len(ref.counts) + 1
        assert list(ref.edges) == sorted(set(ref.edges))
        assert ref.mean == pytest.approx(data.mean())
        assert ref.min == data.min() and ref.max == data.max()
        assert ref.quantiles["p50"] == pytest.approx(np.median(data))
        # Equal-frequency bins: roughly uniform counts.
        assert max(ref.counts) - min(ref.counts) <= 5000 * 0.02

    def test_sample_is_bounded_and_preserves_distribution(self, rng: np.random.Generator) -> None:
        data = rng.normal(0, 1, 20_000)
        ref = build_numeric_reference(data, sample_size=500)
        assert len(ref.sample) == 500
        assert stats.ks_2samp(data, np.array(ref.sample)).statistic < 0.01

    def test_small_sample_is_exact(self) -> None:
        ref = build_numeric_reference([3.0, 1.0, 2.0])
        assert ref.sample == (1.0, 2.0, 3.0)

    def test_constant_feature(self) -> None:
        ref = build_numeric_reference([5.0] * 50)
        assert ref.counts == (0, 50, 0)
        assert ref.std == 0.0
        assert psi_numeric(ref, [5.0] * 40) == 0.0

    def test_single_value(self) -> None:
        assert build_numeric_reference([7]).count == 1

    def test_ties_collapse_bins_without_crashing(self) -> None:
        ref = build_numeric_reference([0.0] * 90 + [1.0] * 10)
        assert sum(ref.counts) == 100
        assert len(ref.counts) >= 1

    def test_non_finite_values_ignored(self) -> None:
        ref = build_numeric_reference([1.0, 2.0, None, float("nan"), float("inf")])
        assert ref.count == 2

    @pytest.mark.parametrize("bad", [[], None, [float("nan")], [None, None]])
    def test_empty_raises(self, bad: object) -> None:
        with pytest.raises(ValueError, match="no finite"):
            build_numeric_reference(bad)  # type: ignore[arg-type]

    def test_invalid_parameters(self) -> None:
        with pytest.raises(ValueError):
            build_numeric_reference([1.0], n_bins=0)

    def test_storage_roundtrip_is_json_safe(self, rng: np.random.Generator) -> None:
        import json

        ref = build_numeric_reference(rng.normal(size=300))
        hist, summ = ref.to_storage()
        restored = NumericReference.from_storage(*json.loads(json.dumps([hist, summ])))
        assert restored == ref

    def test_malformed_storage_raises(self) -> None:
        with pytest.raises(ValueError, match="malformed"):
            NumericReference.from_storage({"type": "numeric"}, {})
        with pytest.raises(ValueError):
            NumericReference.from_storage({"type": "categorical"}, {})


class TestCategoricalReference:
    def test_build_and_roundtrip(self) -> None:
        ref = build_categorical_reference(["a"] * 5 + ["b"] * 3 + [None])
        assert ref.categories == ("__missing__", "a", "b")
        assert ref.count == 9
        assert CategoricalReference.from_storage(*ref.to_storage()) == ref

    def test_summary_lists_top_categories(self) -> None:
        _, summary = build_categorical_reference(["a"] * 5 + ["b"] * 3).to_storage()
        assert summary["top_categories"][0] == {"category": "a", "count": 5}
        assert summary["n_categories"] == 2

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            build_categorical_reference([])
        with pytest.raises(ValueError):
            build_categorical_reference(None)

    def test_malformed_storage(self) -> None:
        with pytest.raises(ValueError, match="malformed"):
            CategoricalReference.from_storage({"type": "categorical"}, {})


# ------------------------------------------------------------------ classification


class TestThresholds:
    def test_defaults_valid(self) -> None:
        DriftThresholds()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"psi_warning": 0.3, "psi_drift": 0.2},
            {"psi_warning": -0.1},
            {"alpha": 0.0},
            {"alpha": 1.0},
            {"min_samples": 0},
        ],
    )
    def test_invalid(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            DriftThresholds(**kwargs)  # type: ignore[arg-type]


class TestClassify:
    th = DriftThresholds(psi_warning=0.1, psi_drift=0.25, alpha=0.01, min_samples=30)

    @pytest.mark.parametrize(
        ("psi", "p", "n", "expected"),
        [
            (0.0, 0.5, 100, DriftStatus.OK),
            (0.099, 0.5, 100, DriftStatus.OK),
            (0.1, 0.5, 100, DriftStatus.WARNING),
            (0.249, 0.5, 100, DriftStatus.WARNING),
            (0.25, 0.5, 100, DriftStatus.DRIFT),
            (5.0, 0.0, 100, DriftStatus.DRIFT),
            (0.01, 0.009, 100, DriftStatus.WARNING),  # significant but tiny effect
            (0.01, 0.01, 100, DriftStatus.OK),
            (0.9, 0.0, 29, DriftStatus.INSUFFICIENT_DATA),
            (0.9, 0.0, 0, DriftStatus.INSUFFICIENT_DATA),
            (None, None, 100, DriftStatus.INSUFFICIENT_DATA),
            (math.nan, math.nan, 100, DriftStatus.INSUFFICIENT_DATA),
            (None, 0.5, 100, DriftStatus.OK),
            (None, 0.001, 100, DriftStatus.WARNING),
            (0.0, None, 100, DriftStatus.OK),
        ],
    )
    def test_matrix(
        self, psi: float | None, p: float | None, n: int, expected: DriftStatus
    ) -> None:
        assert classify_drift(psi, p, n, self.th) is expected

    def test_noise_floor_formula(self) -> None:
        assert psi_noise_floor(10, 1000, 50) == pytest.approx(
            stats.chi2.isf(0.01, 9) * (1 / 1000 + 1 / 50)
        )
        assert psi_noise_floor(10, 1000, 50) > 0.4  # far above the 0.1 / 0.25 conventions
        assert psi_noise_floor(10, 10**9, 10**9) < 1e-6  # vanishes for large samples
        assert psi_noise_floor(10, 5000, 5000) < 0.1  # large windows: conventions apply
        assert psi_noise_floor(1, 100, 100) == 0.0
        assert psi_noise_floor(10, 0, 100) == 0.0

    def test_noise_floor_raises_thresholds_for_small_windows(self) -> None:
        # PSI 0.15 is a "warning" on a big window but just sampling noise on 50 rows.
        assert (
            classify_drift(0.15, 0.5, 5000, self.th, n_bins=10, reference_size=5000)
            is DriftStatus.WARNING
        )
        assert (
            classify_drift(0.15, 0.5, 50, self.th, n_bins=10, reference_size=1000) is DriftStatus.OK
        )
        # ...but a huge shift is still caught on the small window.
        assert (
            classify_drift(2.0, 0.5, 50, self.th, n_bins=10, reference_size=1000)
            is DriftStatus.DRIFT
        )

    def test_small_window_same_distribution_rarely_alarms(self, rng: np.random.Generator) -> None:
        ref = build_numeric_reference(rng.normal(size=2000))
        runs = 500
        statuses = [analyze_numeric(ref, rng.normal(size=50)).status for _ in range(runs)]
        false_drift = sum(s is DriftStatus.DRIFT for s in statuses)
        # Nominal rate is alpha = 1%. Without the noise floor + smoothing this was ~6-7%
        # (empty buckets at ~5 rows/bucket), so a 3% cap guards the regression with slack.
        assert false_drift / runs <= 0.03

    def test_worst_status(self) -> None:
        assert worst_status([]) is DriftStatus.INSUFFICIENT_DATA
        assert worst_status([DriftStatus.OK, DriftStatus.INSUFFICIENT_DATA]) is DriftStatus.OK
        assert (
            worst_status([DriftStatus.OK, DriftStatus.DRIFT, DriftStatus.WARNING])
            is DriftStatus.DRIFT
        )


# ----------------------------------------------------------------------- analysis


class TestAnalyzeNumeric:
    def test_no_drift(self, rng: np.random.Generator) -> None:
        ref = build_numeric_reference(rng.normal(0, 1, 2000))
        res = analyze_numeric(ref, rng.normal(0, 1, 1000))
        assert res.status is DriftStatus.OK
        assert res.feature_type is FeatureType.NUMERIC
        assert res.chi2_stat is None and res.chi2_pvalue is None
        assert res.reference_size == 2000 and res.current_size == 1000

    def test_drift(self, rng: np.random.Generator) -> None:
        ref = build_numeric_reference(rng.normal(0, 1, 2000))
        res = analyze_numeric(ref, rng.normal(1.5, 1, 1000))
        assert res.status is DriftStatus.DRIFT
        assert res.psi is not None and res.psi > 0.25
        assert res.ks_pvalue is not None and res.ks_pvalue < 1e-6
        assert res.wasserstein == pytest.approx(1.5, abs=0.15)

    def test_too_few_samples(self, rng: np.random.Generator) -> None:
        ref = build_numeric_reference(rng.normal(0, 1, 500))
        res = analyze_numeric(ref, [10.0, 11.0, 12.0])
        assert res.status is DriftStatus.INSUFFICIENT_DATA
        assert res.current_size == 3

    @pytest.mark.parametrize("empty", [[], None, [None, float("nan")]])
    def test_empty_current(self, rng: np.random.Generator, empty: object) -> None:
        ref = build_numeric_reference(rng.normal(0, 1, 500))
        res = analyze_numeric(ref, empty)  # type: ignore[arg-type]
        assert res.status is DriftStatus.INSUFFICIENT_DATA
        assert res.psi is None and res.ks_stat is None and res.wasserstein is None
        assert res.current_size == 0

    def test_constant_reference_and_constant_current(self) -> None:
        ref = build_numeric_reference([5.0] * 100)
        assert analyze_numeric(ref, [5.0] * 100).status is DriftStatus.OK

    def test_constant_reference_moved_current(self) -> None:
        ref = build_numeric_reference([5.0] * 100)
        res = analyze_numeric(ref, [9.0] * 100)
        assert res.status is DriftStatus.DRIFT
        assert res.wasserstein == pytest.approx(4.0)

    def test_results_are_json_finite(self, rng: np.random.Generator) -> None:
        ref = build_numeric_reference(rng.normal(size=100))
        res = analyze_numeric(ref, rng.normal(size=50))
        for v in (res.psi, res.ks_stat, res.ks_pvalue, res.wasserstein):
            assert v is not None and math.isfinite(v)


class TestAnalyzeCategorical:
    def test_no_drift(self, rng: np.random.Generator) -> None:
        ref = build_categorical_reference(rng.choice(["a", "b", "c"], 2000, p=[0.5, 0.3, 0.2]))
        res = analyze_categorical(ref, rng.choice(["a", "b", "c"], 1000, p=[0.5, 0.3, 0.2]))
        assert res.status is DriftStatus.OK
        assert res.feature_type is FeatureType.CATEGORICAL
        assert res.ks_stat is None and res.wasserstein is None
        assert res.chi2_pvalue is not None and res.chi2_pvalue > 0.01

    def test_drift(self, rng: np.random.Generator) -> None:
        ref = build_categorical_reference(rng.choice(["a", "b", "c"], 2000, p=[0.5, 0.3, 0.2]))
        res = analyze_categorical(ref, rng.choice(["a", "b", "c"], 1000, p=[0.1, 0.2, 0.7]))
        assert res.status is DriftStatus.DRIFT
        assert res.chi2_pvalue is not None and res.chi2_pvalue < 1e-6

    def test_unseen_category_flags_drift(self) -> None:
        ref = build_categorical_reference(["a"] * 100 + ["b"] * 100)
        res = analyze_categorical(ref, ["a"] * 40 + ["b"] * 40 + ["new"] * 120)
        assert res.status is DriftStatus.DRIFT

    def test_missing_values_are_a_category(self) -> None:
        ref = build_categorical_reference(["a"] * 100)
        res = analyze_categorical(ref, [None] * 100)
        assert res.status is DriftStatus.DRIFT
        assert res.current_size == 100

    def test_empty_current(self) -> None:
        ref = build_categorical_reference(["a"] * 50)
        empties: list[list[object] | None] = [[], None]
        for empty in empties:
            res = analyze_categorical(ref, empty)
            assert res.status is DriftStatus.INSUFFICIENT_DATA
            assert res.psi is None and res.chi2_pvalue is None

    def test_too_few_samples(self) -> None:
        ref = build_categorical_reference(["a"] * 50 + ["b"] * 50)
        assert analyze_categorical(ref, ["b"] * 5).status is DriftStatus.INSUFFICIENT_DATA

    def test_single_category_everywhere(self) -> None:
        ref = build_categorical_reference(["a"] * 100)
        assert analyze_categorical(ref, ["a"] * 100).status is DriftStatus.OK

    def test_custom_thresholds(self) -> None:
        ref = build_categorical_reference(["a"] * 500 + ["b"] * 500)
        cur = ["a"] * 650 + ["b"] * 350  # PSI ~= 0.093
        strict = DriftThresholds(psi_warning=0.01, psi_drift=0.05)
        assert analyze_categorical(ref, cur, strict).status is DriftStatus.DRIFT
        assert analyze_categorical(ref, cur).status is not DriftStatus.DRIFT
