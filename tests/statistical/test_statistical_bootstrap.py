"""Tests for shared/statistical/bootstrap.py."""
import numpy as np
import pytest
from shared.statistical.bootstrap import patient_block_bootstrap, bootstrap_rate, bootstrap_scalar


def _make_data(n=24, n_patients=4, seed=0):
    rng = np.random.default_rng(seed)
    patient_ids = np.repeat(np.arange(n_patients), n // n_patients)
    values = rng.random(n)
    return values, patient_ids


def test_patient_block_bootstrap_returns_tuple():
    vals, pids = _make_data()
    fn = lambda idx: float(np.mean(vals[idx]))
    lo, hi = patient_block_bootstrap(fn, pids, n_resamples=200)
    assert lo <= hi
    assert not np.isnan(lo)
    assert not np.isnan(hi)


def test_patient_block_bootstrap_too_few_patients():
    vals = np.array([0.5, 0.3, 0.7])
    pids = np.array([1, 1, 1])  # only 1 unique patient
    fn = lambda idx: float(np.mean(vals[idx]))
    lo, hi = patient_block_bootstrap(fn, pids, n_resamples=100)
    assert np.isnan(lo) and np.isnan(hi)


def test_bootstrap_rate_point_estimate():
    indicator = np.array([1, 1, 0, 1, 0, 1], dtype=float)
    pids = np.array([1, 1, 2, 2, 3, 3])
    point, lo, hi = bootstrap_rate(indicator, pids, n_resamples=200)
    assert abs(point - 4 / 6) < 1e-6
    assert lo <= point <= hi


def test_bootstrap_scalar_ci_coverage():
    rng = np.random.default_rng(42)
    n_patients = 6
    n_per_patient = 10
    n = n_patients * n_per_patient
    pids = np.repeat(np.arange(n_patients), n_per_patient)
    # True mean = 0.5
    values = rng.beta(2, 2, size=n)
    point, lo, hi = bootstrap_scalar(values, pids, n_resamples=500, rng=rng)
    assert lo <= point <= hi
    # CI should be reasonably narrow
    assert (hi - lo) < 0.5


def test_bootstrap_scalar_deterministic_with_seed():
    vals, pids = _make_data()
    rng1 = np.random.default_rng(99)
    rng2 = np.random.default_rng(99)
    fn = np.mean
    _, lo1, hi1 = bootstrap_scalar(vals, pids, agg_fn=fn, n_resamples=100, rng=rng1)
    _, lo2, hi2 = bootstrap_scalar(vals, pids, agg_fn=fn, n_resamples=100, rng=rng2)
    assert lo1 == lo2
    assert hi1 == hi2


# ---------------------------------------------------------------------------
# t-interval with the bootstrap SE (#41)
# ---------------------------------------------------------------------------


def test_interval_is_t_with_inflated_bootstrap_se():
    """estimate -/+ t_{P-1} * SD(resamples) * sqrt(P / (P - 1)), from the same draws."""
    from scipy import stats

    vals, pids = _make_data(n=30, n_patients=6, seed=3)
    fn = lambda idx: float(np.mean(vals[idx]))  # noqa: E731
    lo, hi = patient_block_bootstrap(fn, pids, n_resamples=300, rng=np.random.default_rng(7))

    rng = np.random.default_rng(7)
    unique = np.unique(pids)
    boot = [np.mean(np.concatenate([vals[pids == p] for p in rng.choice(unique, size=6, replace=True)]))
            for _ in range(300)]
    half = stats.t.ppf(0.975, 5) * np.std(boot, ddof=1) * np.sqrt(6 / 5)
    assert lo == pytest.approx(np.mean(vals) - half)
    assert hi == pytest.approx(np.mean(vals) + half)


def test_bounds_clip_the_interval():
    indicator = np.array([1, 1, 1, 1, 1, 0, 1, 1], dtype=float)
    pids = np.repeat(np.arange(4), 2)
    fn = lambda idx: float(np.mean(indicator[idx]))  # noqa: E731
    lo, hi = patient_block_bootstrap(fn, pids, 200, np.random.default_rng(0))
    assert hi > 1.0
    lo_b, hi_b = patient_block_bootstrap(fn, pids, 200, np.random.default_rng(0), bounds=(0.0, 1.0))
    assert (lo_b, hi_b) == (lo, 1.0)
    assert bootstrap_rate(indicator, pids, 200, np.random.default_rng(0))[2] == 1.0


def test_undefined_estimate_gives_nan():
    vals, pids = _make_data()
    lo, hi = patient_block_bootstrap(lambda idx: float("nan"), pids, n_resamples=50)
    assert np.isnan(lo) and np.isnan(hi)


def test_coverage_with_six_patients():
    """The percentile interval covered about 87% here; this one about 95% (#41)."""
    rng = np.random.default_rng(2026)
    pids = np.repeat(np.arange(6), 10)
    covered = 0
    reps = 400
    for _ in range(reps):
        values = rng.normal(0.0, 1.0, size=6)[pids] + rng.normal(0.0, 1.0, size=60)
        lo, hi = patient_block_bootstrap(lambda idx: float(np.mean(values[idx])), pids, 200, rng)
        covered += lo <= 0.0 <= hi
    assert 0.92 <= covered / reps <= 0.98
