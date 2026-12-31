"""Compare the endpoints of several runs on the same dataset (#12).

The runs score the same patients and items, for example one model used frozen
(Track 1), fine-tuned (Track 2) and prompted (Track 3). For each endpoint this
module gives every run's estimate and, for every pair of runs, the difference
B − A with a 95% CI and a two-sided p-value for "the endpoint is the same in
both runs".

Rows. Only rows that every run scored under all three conditions are used, so
the runs are compared on the same cells. Estimates can therefore differ from
the ones in a run's own report.

Statistics. Track 3's definitions, from per-patient totals (see
:mod:`shared.evaluation.dataset_comparison`), for every run whatever its track.

CI. Patients are resampled once per replicate for all runs, which keeps the
pairing. Intervals are the estimate ± t × SE with P − 1 degrees of freedom,
where the SE is the bootstrap SD inflated by √(P / (P − 1)), as
``shared.statistical.bootstrap.patient_block_bootstrap`` does.

Test. A studentized swap test. Each null replicate swaps the two runs' totals
for a random subset of patients, and the difference divided by its jackknife SE
is compared with the observed one. Swapping whole patients keeps the pairing
and the correlation within a patient. Two runs can agree on an endpoint and
still differ in how many scores they move or how far, so their totals are not
exchangeable; studentizing keeps the test close to its level then. All
``2 ** P`` patterns are enumerated when that is at most ``n_permutations``. A
pattern and its complement give the same absolute difference, so the smallest
p-value is ``2 ** (1 − P)``: 1/32 with six patients.

Multiplicity. ``p_holm`` is Holm-adjusted over the pairs of runs, separately
for each endpoint.

Canonical path: shared/evaluation/run_comparison.py
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from scipy import stats

from shared.evaluation.dataset_comparison import (
    _DIFFERENCE_BOUNDS,
    _N_SCALAR,
    ENDPOINTS,
    EndpointData,
    evaluate,
    patient_totals,
)
from shared.evaluation.hypothesis_analyzer import HypothesisAnalyzer

_ESTIMATE_BOUNDS = {
    "context_sensitivity": (-1.0, 1.0),
    "directional_alignment": (0.0, 1.0),
    "class_correspondence": (-1.0, 1.0),
    "context_specificity": (-1.0, 1.0),
}
_BATCH = 500


def scored_rows(data: EndpointData) -> np.ndarray:
    """Which rows have every score of all three conditions."""
    scores = np.hstack([data.context_free, data.correct_context, data.shuffled_context])
    return ~np.isnan(np.asarray(scores, dtype=float)).any(axis=1)


def common_rows(runs: Mapping[str, EndpointData]) -> dict[str, EndpointData]:
    """The runs restricted to the rows all of them scored.

    Raises:
        ValueError: If the runs are not aligned on the same rows, reference
            deltas and classes, or share no scored row.
    """
    first = next(iter(runs.values()))
    for label, data in runs.items():
        if (
            not np.array_equal(data.patient_ids, first.patient_ids)
            or not np.array_equal(data.delta_reference, first.delta_reference)
            or list(data.category_keys) != list(first.category_keys)
        ):
            raise ValueError(f"Run {label!r} does not have the same rows and classes as the others.")
    keep = np.logical_and.reduce([scored_rows(data) for data in runs.values()])
    if not keep.any():
        raise ValueError("No row was scored under all three conditions by every run.")
    return {
        label: replace(
            data,
            patient_ids=np.asarray(data.patient_ids)[keep],
            context_free=np.asarray(data.context_free)[keep],
            correct_context=np.asarray(data.correct_context)[keep],
            shuffled_context=np.asarray(data.shuffled_context)[keep],
            delta_reference=np.asarray(data.delta_reference)[keep],
        )
        for label, data in runs.items()
    }


def _paired_t(a: np.ndarray, b: np.ndarray, n_classes: int) -> dict[str, np.ndarray]:
    """Studentized differences B − A for a batch of ``(R, P, K)`` totals."""
    n = a.shape[1]
    sum_a, sum_b = a.sum(axis=1), b.sum(axis=1)
    est_a, est_b = evaluate(sum_a, n_classes), evaluate(sum_b, n_classes)
    loo_a = evaluate(sum_a[:, None] - a, n_classes)
    loo_b = evaluate(sum_b[:, None] - b, n_classes)
    out = {}
    for name in ENDPOINTS:
        diff = est_b[name] - est_a[name]
        loo = loo_b[name] - loo_a[name]
        ok = ~np.isnan(loo)
        count = ok.sum(axis=1)
        values = np.where(ok, loo, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = values.sum(axis=1) / count
            squares = (np.where(ok, loo - mean[:, None], 0.0) ** 2).sum(axis=1)
            se = np.sqrt((n - 1) / n * squares)
            t = diff / se
        # Rounding errors of the sums must not decide a zero difference or SE.
        no_diff = np.abs(diff) < 1e-12
        t = np.where((se < 1e-12) & ~no_diff, np.copysign(np.inf, diff), t)
        t = np.where(no_diff, 0.0, t)
        out[name] = np.where(np.isnan(diff) | (count < 2), np.nan, t)
    return out


def _swap_p_values(
    a: np.ndarray, b: np.ndarray, n_classes: int, n_permutations: int, rng: np.random.Generator
) -> dict[str, float]:
    """Two-sided p-values of the studentized swap test (see the module docstring)."""
    n = a.shape[0]
    if n < 2:
        return dict.fromkeys(ENDPOINTS, float("nan"))
    # Class correspondence ignores a run's scale, but swapping would mix the two
    # scales, so bring both runs' summed deltas to a common one first.
    a, b = a.copy(), b.copy()
    for totals in (a, b):
        model = totals[:, _N_SCALAR + n_classes:]
        scale = np.sqrt(np.mean(model ** 2))
        if scale > 0:
            model /= scale

    exact = 2 ** n <= n_permutations
    if exact:
        swaps = np.array(list(itertools.product((False, True), repeat=n)))
    else:
        swaps = rng.integers(0, 2, size=(n_permutations, n)).astype(bool)
    observed = {k: float(v[0]) for k, v in _paired_t(a[None], b[None], n_classes).items()}
    extreme = dict.fromkeys(ENDPOINTS, 0)
    for start in range(0, len(swaps), _BATCH):
        swap = swaps[start:start + _BATCH, :, None]
        null = _paired_t(np.where(swap, b, a), np.where(swap, a, b), n_classes)
        for name in ENDPOINTS:
            # An undefined replicate counts as extreme, which can only raise p.
            t = np.abs(null[name])
            extreme[name] += int(np.sum(np.isnan(t) | (t >= abs(observed[name]) - 1e-9)))
    return {
        name: float("nan") if np.isnan(observed[name])
        else extreme[name] / len(swaps) if exact
        else (1 + extreme[name]) / (1 + len(swaps))
        for name in ENDPOINTS
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values; NaNs are left out of the family and stay NaN."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    order = [i for i in np.argsort(p) if not np.isnan(p[i])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        out[i] = running
    return out.tolist()


def _interval(
    estimate: float, resampled: np.ndarray, n: int, bounds: tuple[float, float], alpha: float
) -> tuple[float, float]:
    values = resampled[~np.isnan(resampled)]
    if n < 2 or values.size < 2 or not np.isfinite(estimate):
        return float("nan"), float("nan")
    se = np.std(values, ddof=1) * np.sqrt(n / (n - 1))
    half = float(stats.t.ppf(1 - alpha / 2, n - 1) * se)
    return max(estimate - half, bounds[0]), min(estimate + half, bounds[1])


def endpoint_p_values(
    data: EndpointData, *, n_permutations: int = 10_000, seed: int = 42
) -> dict[str, float]:
    """One run's own one-sided endpoint tests (Track 3's), on the given rows."""

    class _Rows:
        patient_ids = data.patient_ids
        category_names = data.category_keys

    analyzer = HypothesisAnalyzer(_Rows, {
        "n_bootstrap_resamples": 2, "n_permutations": n_permutations,
        "bootstrap_seed": seed, "permutation_seed": seed,
    })
    cf, cc, sc = data.context_free, data.correct_context, data.shuffled_context
    ref = data.delta_reference
    return {
        "context_sensitivity": float(analyzer.compute_h1(cf, cc, sc)["p_value"]),
        "directional_alignment": float(analyzer.compute_h2(cf, cc, ref, sc)["p_value"]),
        "class_correspondence": float(analyzer.compute_h3(cf, cc, ref)["p_value"]),
        "context_specificity": float(analyzer.compute_h4(cf, cc, sc, ref)["p_value"]),
    }


def compare_runs(
    runs: Mapping[str, EndpointData],
    *,
    n_bootstrap: int = 1000,
    n_permutations: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Every run's endpoints and the paired differences between runs.

    Args:
        runs: ``{label: data}`` for at least two runs, all aligned on the same
            rows of one dataset.

    Returns:
        ``n_rows`` and ``n_patients`` compared; ``estimates``, one record per
        endpoint and run (``estimate``, ``ci_lower``, ``ci_upper``); and
        ``differences``, one record per endpoint and pair of runs (``a``, ``b``,
        ``difference`` = B − A, ``ci_lower``, ``ci_upper``, ``p_value``,
        ``p_holm``).
    """
    if len(runs) < 2:
        raise ValueError("Comparing runs needs at least two of them.")
    data = common_rows(runs)
    first = next(iter(data.values()))
    n_classes = np.asarray(first.delta_reference).shape[1]
    totals = {label: patient_totals(d) for label, d in data.items()}
    n = next(iter(totals.values())).shape[0]
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_bootstrap)
    estimate = {label: evaluate(t.sum(axis=0), n_classes) for label, t in totals.items()}
    resampled = {label: evaluate(counts @ t, n_classes) for label, t in totals.items()}

    pairs = list(itertools.combinations(runs, 2))
    p_values = {
        (a, b): _swap_p_values(totals[a], totals[b], n_classes, n_permutations, rng)
        for a, b in pairs
    }
    estimates, differences = [], []
    for name in ENDPOINTS:
        for label in runs:
            value = float(estimate[label][name])
            lo, hi = _interval(value, resampled[label][name], n, _ESTIMATE_BOUNDS[name], alpha)
            estimates.append({
                "endpoint": name, "run": label, "estimate": value, "ci_lower": lo, "ci_upper": hi,
            })
        adjusted = holm([p_values[pair][name] for pair in pairs])
        for (a, b), p_holm in zip(pairs, adjusted, strict=True):
            diff = float(estimate[b][name] - estimate[a][name])
            lo, hi = _interval(
                diff, resampled[b][name] - resampled[a][name], n, _DIFFERENCE_BOUNDS[name], alpha
            )
            differences.append({
                "endpoint": name, "a": a, "b": b, "difference": diff,
                "ci_lower": lo, "ci_upper": hi,
                "p_value": p_values[(a, b)][name], "p_holm": p_holm,
            })
    return {
        "n_rows": len(first.patient_ids),
        "n_patients": n,
        "estimates": estimates,
        "differences": differences,
    }
