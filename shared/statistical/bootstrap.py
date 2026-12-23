"""Patient-level cluster bootstrap confidence intervals.

Resamples whole patient blocks with replacement so that CIs reflect
between-patient variability rather than within-patient noise.

The interval is a t-interval with the bootstrap standard error: the estimate
plus or minus ``t_{n-1, 1 - alpha/2}`` times the SD of the resampled values,
inflated by ``sqrt(n / (n - 1))``, where n is the number of patients.  The
percentile interval used before #41 is too narrow with few patients: in
simulation, a nominal 95% interval covered 85-91% of the time with 6-10
patients.  This one covers 93-97% at 6-40 patients
(``scripts/compare_ci_methods.py``, ``docs/simulation.md``).  It is symmetric, so
a statistic with a natural range passes ``bounds`` to clip to it.
"""
from __future__ import annotations

import logging
from typing import Callable

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def patient_block_bootstrap(
    metric_fn: Callable[[np.ndarray], float],
    patient_ids: np.ndarray,
    n_resamples: int = 1000,
    rng: np.random.Generator | None = None,
    ci_level: float = 0.95,
    bounds: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Patient-level cluster bootstrap CI for any scalar metric.

    Args:
        metric_fn: Callable that takes an index array (subset of 0..n-1)
                   and returns a scalar metric value.  Called once on every
                   patient for the estimate, then once per resample.
        patient_ids: (n,) array of patient IDs, one per observation.
        n_resamples: Number of bootstrap resamples.
        rng: Optional numpy Generator; created fresh if None.
        ci_level: Coverage level, default 0.95.
        bounds: Optional (low, high) range of the metric, such as (0, 1) for
                a rate; the interval is clipped to it.

    Returns:
        (ci_lower, ci_upper): ``estimate -/+ t_{P-1} * SD(resamples) *
        sqrt(P / (P - 1))`` with P patients (see the module docstring).
        Returns (nan, nan) if fewer than 2 unique patients are present or the
        estimate is undefined.  A resample whose metric is undefined (no cells
        to count) is left out; (nan, nan) if fewer than two are defined.
    """
    patient_ids = np.asarray(patient_ids)
    unique_pts = np.unique(patient_ids)

    if len(unique_pts) < 2:
        logger.warning(
            "Bootstrap CI skipped: fewer than 2 unique patients. Returning (nan, nan)."
        )
        return (float("nan"), float("nan"))

    if rng is None:
        rng = np.random.default_rng()

    pt_to_ix: dict[object, np.ndarray] = {
        pt: np.where(patient_ids == pt)[0] for pt in unique_pts
    }

    alpha = 1.0 - ci_level
    estimate = float(metric_fn(np.concatenate([pt_to_ix[pt] for pt in unique_pts])))
    boot_vals = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        sampled = rng.choice(unique_pts, size=len(unique_pts), replace=True)
        idx = np.concatenate([pt_to_ix[pt] for pt in sampled])
        boot_vals[i] = metric_fn(idx)

    defined = boot_vals[~np.isnan(boot_vals)]
    if np.isnan(estimate) or defined.size < 2:
        return (float("nan"), float("nan"))
    n_patients = len(unique_pts)
    se = float(np.std(defined, ddof=1)) * np.sqrt(n_patients / (n_patients - 1))
    half_width = float(stats.t.ppf(1.0 - alpha / 2, n_patients - 1)) * se
    lo, hi = estimate - half_width, estimate + half_width
    if bounds is not None:
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return float(lo), float(hi)


def bootstrap_rate(
    indicator: np.ndarray,
    patient_ids: np.ndarray,
    n_resamples: int = 1000,
    rng: np.random.Generator | None = None,
    ci_level: float = 0.95,
) -> tuple[float, float, float]:
    """Point estimate + CI for a binary indicator (sign agreement, etc.).

    Args:
        indicator: (n,) boolean or 0/1 float array restricted to the
                   observations of interest (e.g. non-zero Δ_p rows only).
        patient_ids: (n,) patient IDs parallel to indicator.

    Returns:
        (point_estimate, ci_lower, ci_upper).
    """
    indicator = np.asarray(indicator, dtype=float)
    point = float(np.mean(indicator))

    def _rate(idx: np.ndarray) -> float:
        return float(np.mean(indicator[idx]))

    lo, hi = patient_block_bootstrap(_rate, patient_ids, n_resamples, rng, ci_level, bounds=(0.0, 1.0))
    return point, lo, hi


def bootstrap_scalar(
    values: np.ndarray,
    patient_ids: np.ndarray,
    agg_fn: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 1000,
    rng: np.random.Generator | None = None,
    ci_level: float = 0.95,
) -> tuple[float, float, float]:
    """Point estimate + CI for a scalar aggregate over an array of values.

    Args:
        values: (n,) float array.
        patient_ids: (n,) patient IDs parallel to values.
        agg_fn: Aggregation function applied to resampled values array.

    Returns:
        (point_estimate, ci_lower, ci_upper).
    """
    values = np.asarray(values, dtype=float)
    point = float(agg_fn(values))

    def _agg(idx: np.ndarray) -> float:
        return float(agg_fn(values[idx]))

    lo, hi = patient_block_bootstrap(_agg, patient_ids, n_resamples, rng, ci_level)
    return point, lo, hi
