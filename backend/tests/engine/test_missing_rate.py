import math

import numpy as np
import pytest

from app.engine.drift import (
    DriftStatus,
    DriftThresholds,
    NumericReference,
    analyze_categorical,
    analyze_numeric,
    build_categorical_reference,
    build_numeric_reference,
    classify_rate_increase,
)

TH = DriftThresholds()


@pytest.fixture
def ref() -> NumericReference:
    return build_numeric_reference(np.random.default_rng(0).normal(size=1000))


class TestClassifyMissing:
    @pytest.mark.parametrize(
        ("ref_rate", "cur_rate", "total", "expected"),
        [
            (0.0, 0.0, 200, DriftStatus.OK),
            (0.0, 0.04, 200, DriftStatus.OK),  # below warning delta
            (0.0, 0.10, 200, DriftStatus.WARNING),
            (0.0, 0.25, 200, DriftStatus.DRIFT),
            (0.0, 1.0, 200, DriftStatus.DRIFT),
            (0.30, 0.30, 200, DriftStatus.OK),  # naturally sparse feature stays quiet
            (0.30, 0.20, 200, DriftStatus.OK),  # fewer missing values is not a problem
            (0.30, 0.60, 200, DriftStatus.DRIFT),
            (0.0, 0.10, 20, DriftStatus.INSUFFICIENT_DATA),  # below min_samples
            (0.0, None, 0, DriftStatus.INSUFFICIENT_DATA),
        ],
    )
    def test_matrix(
        self, ref_rate: float, cur_rate: float | None, total: int, expected: DriftStatus
    ) -> None:
        assert classify_rate_increase(ref_rate, cur_rate, total, TH) is expected

    def test_not_significant_increase_is_ok(self) -> None:
        # +6 points but on 40 rows with a 5% baseline: 4/40 vs p0=0.05 is not significant.
        assert classify_rate_increase(0.05, 0.10, 40, TH) is DriftStatus.OK

    def test_thresholds_validation(self) -> None:
        with pytest.raises(ValueError):
            DriftThresholds(quality_warning=0.5, quality_drift=0.1)
        with pytest.raises(ValueError):
            DriftThresholds(quality_drift=1.5)


class TestNumericMissing:
    def test_reference_records_missing_rate(self) -> None:
        r = build_numeric_reference([1.0, 2.0, None, float("nan")] * 25)
        assert r.missing_rate == 0.5
        assert r.count == 50
        hist, summ = r.to_storage()
        assert NumericReference.from_storage(hist, summ).missing_rate == 0.5

    def test_old_storage_without_missing_rate_loads(self, ref: NumericReference) -> None:
        hist, summ = ref.to_storage()
        summ.pop("missing_rate")
        assert NumericReference.from_storage(hist, summ).missing_rate == 0.0

    def test_nan_burst_is_drift_even_if_values_look_normal(self, ref: NumericReference) -> None:
        rng = np.random.default_rng(1)
        cur = [None if i % 3 == 0 else float(x) for i, x in enumerate(rng.normal(size=300))]
        res = analyze_numeric(ref, cur)
        assert res.missing_rate == pytest.approx(0.3333, abs=0.01)
        assert res.status is DriftStatus.DRIFT
        assert res.current_size == 200  # usable values only

    def test_all_missing_is_drift_not_insufficient(self, ref: NumericReference) -> None:
        res = analyze_numeric(ref, [None] * 100)
        assert res.status is DriftStatus.DRIFT
        assert res.missing_rate == 1.0
        assert res.current_size == 0
        assert res.psi is None

    def test_few_rows_all_missing_is_insufficient(self, ref: NumericReference) -> None:
        assert analyze_numeric(ref, [None] * 5).status is DriftStatus.INSUFFICIENT_DATA

    def test_no_rows(self, ref: NumericReference) -> None:
        res = analyze_numeric(ref, [])
        assert res.missing_rate is None and res.status is DriftStatus.INSUFFICIENT_DATA

    def test_clean_data_has_zero_missing_rate(self, ref: NumericReference) -> None:
        res = analyze_numeric(ref, np.random.default_rng(2).normal(size=500))
        assert res.missing_rate == 0.0 and res.status is DriftStatus.OK

    def test_sparse_reference_does_not_alarm(self) -> None:
        rng = np.random.default_rng(3)
        vals = [None if rng.random() < 0.3 else float(rng.normal()) for _ in range(2000)]
        ref = build_numeric_reference(vals)
        cur = [None if rng.random() < 0.3 else float(rng.normal()) for _ in range(500)]
        assert analyze_numeric(ref, cur).status is DriftStatus.OK

    def test_extreme_values_are_drift(self, ref: NumericReference) -> None:
        rng = np.random.default_rng(4)
        cur = rng.normal(size=300) * np.where(rng.random(300) < 0.2, 1e6, 1.0)
        res = analyze_numeric(ref, cur)
        assert res.status is DriftStatus.DRIFT
        assert res.wasserstein is not None and math.isfinite(res.wasserstein)


class TestCategoricalMissing:
    def test_reference_missing_rate_property(self) -> None:
        assert build_categorical_reference(["a", None, "a", "b"]).missing_rate == 0.25

    def test_missing_surge_reported(self) -> None:
        ref = build_categorical_reference(["a"] * 500 + ["b"] * 500)
        res = analyze_categorical(ref, ["a"] * 350 + ["b"] * 350 + [None] * 300)
        assert res.missing_rate == pytest.approx(0.3)
        assert res.status is DriftStatus.DRIFT
