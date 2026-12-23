#!/usr/bin/env python3
"""
Compare patient-cluster CI methods on simulated studies (#41).

With 6-10 patients the percentile patient-cluster bootstrap undercovers
(``docs/simulation.md``).  This script computes several intervals from the
same bootstrap resamples of each simulated study and reports their coverage
of the true value, how often the truth falls below or above, and their
width.  Every method below needs only a statistic computed on a set of
patients, so whichever is chosen can replace the percentile interval in
``shared.statistical.bootstrap.patient_block_bootstrap`` for every CI.

Methods:

* ``percentile``: the current interval.
* ``bca``: bias-corrected and accelerated; acceleration from the
  leave-one-patient-out jackknife.
* ``expanded_percentile``: percentile interval at a widened level,
  ``alpha' / 2 = Phi(-sqrt(n / (n - 1)) * t_{n-1, 1 - alpha/2})`` (Hesterberg,
  2015), which corrects the bootstrap's narrowness for small n.
* ``jackknife_t``: estimate +/- ``t_{n-1}`` times the jackknife SE.
* ``bootstrap_se_t``: estimate +/- ``t_{n-1}`` times the bootstrap SD,
  inflated by ``sqrt(n / (n - 1))``.
* ``bootstrap_t``: studentized bootstrap, with a jackknife SE inside every
  resample.

Quantities (each a ratio of sums over cells, so a resample's value comes from
per-patient totals):

* ``context_specificity_difference``: sign-agreement rate with correct
  context minus with shuffled context, each on its own moved cells.
* ``context_sensitivity_difference``: mean over cells of
  ``|delta_model| - |delta_shuffled|``.
* ``sign_agreement_rate``: Track 3's directional-alignment rate.
* ``brier_improvement``: Track 1's macro Brier improvement over cells and
  classes.

Outputs (``--out``, default ``output/ci_methods``): ``coverage.csv`` (one row
per design, quantity and method) and ``summary.csv`` (averaged over
scenarios).

Usage:
    python scripts/compare_ci_methods.py
    python scripts/compare_ci_methods.py --reps 100 --n-bootstrap 500   # quicker
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from shared.simulation import SimulationDesign, simulate_study

ALPHA = 0.05
METHODS = ("percentile", "bca", "expanded_percentile", "jackknife_t", "bootstrap_se_t", "bootstrap_t")
# Each quantity: indices of its numerator and denominator totals, for one or
# two rates (a difference of rates when two).
QUANTITIES = {
    "context_specificity_difference": ((0, 1), (2, 3)),
    "context_sensitivity_difference": ((4, 5), None),
    "sign_agreement_rate": ((6, 7), None),
    "brier_improvement": ((8, 9), None),
}


def patient_totals(study) -> np.ndarray:
    """(n_patients, 10) per-patient sums behind every quantity."""
    dp = study.delta_reference
    cf = study.context_free_scores
    dm = study.correct_context_scores - cf
    ds = study.shuffled_context_scores - cf
    ref = study.reference_correct_context

    def agree_moved(delta):
        moved = (dp != 0) & (delta != 0)
        return (np.sign(dp) == np.sign(delta)) & moved, moved

    agree_c, moved_c = agree_moved(dm)
    agree_s, moved_s = agree_moved(ds)
    sens = np.abs(dm) - np.abs(ds)
    brier = (cf - ref) ** 2 - (study.correct_context_scores - ref) ** 2
    cells = np.ones_like(dp)
    columns = [agree_c, moved_c, agree_s, moved_s, sens, cells, agree_c, moved_c, brier, cells]
    _, cluster = np.unique(study.patient_ids, return_inverse=True)
    return np.stack([np.bincount(cluster, weights=c.sum(axis=1).astype(float)) for c in columns], axis=1)


def evaluate(totals: np.ndarray, quantity: str) -> np.ndarray:
    """Value of ``quantity`` for totals summed over patients (last axis: columns)."""
    first, second = QUANTITIES[quantity]
    with np.errstate(divide="ignore", invalid="ignore"):
        value = totals[..., first[0]] / totals[..., first[1]]
        if second is not None:
            value = value - totals[..., second[0]] / totals[..., second[1]]
    return value


def intervals(per_patient: np.ndarray, quantity: str, draws: np.ndarray) -> dict[str, tuple[float, float]]:
    """Every method's interval for one quantity, from the same resamples ``draws`` (B, n)."""
    n = per_patient.shape[0]
    total = per_patient.sum(axis=0)
    theta = float(evaluate(total, quantity))
    nan = (float("nan"), float("nan"))
    if np.isnan(theta):
        return dict.fromkeys(METHODS, nan)

    boot_totals = per_patient[draws].sum(axis=1)  # (B, k)
    boot = evaluate(boot_totals, quantity)  # (B,)
    jack = evaluate(total - per_patient, quantity)  # (n,)
    ok = ~np.isnan(boot)
    boot_ok = boot[ok]
    out: dict[str, tuple[float, float]] = {}
    if boot_ok.size < 2:
        return dict.fromkeys(METHODS, nan)

    lo_q, hi_q = ALPHA / 2, 1 - ALPHA / 2
    out["percentile"] = tuple(np.quantile(boot_ok, [lo_q, hi_q]))

    # BCa.  Ties at theta count half, which matters for discrete rates.
    p_below = (np.sum(boot_ok < theta) + 0.5 * np.sum(boot_ok == theta)) / boot_ok.size
    p_below = min(max(p_below, 1.0 / (boot_ok.size + 1)), boot_ok.size / (boot_ok.size + 1))
    z0 = stats.norm.ppf(p_below)
    jack_ok = jack[~np.isnan(jack)]
    dev = jack_ok.mean() - jack_ok if jack_ok.size else np.array([0.0])
    denom = 6.0 * (dev ** 2).sum() ** 1.5
    accel = float((dev ** 3).sum() / denom) if denom > 0 else 0.0

    def _bca(q):
        z = stats.norm.ppf(q)
        return stats.norm.cdf(z0 + (z0 + z) / (1 - accel * (z0 + z)))

    out["bca"] = tuple(np.quantile(boot_ok, [_bca(lo_q), _bca(hi_q)]))

    t_crit = stats.t.ppf(hi_q, n - 1)
    widened = stats.norm.cdf(-np.sqrt(n / (n - 1)) * t_crit)
    out["expanded_percentile"] = tuple(np.quantile(boot_ok, [widened, 1 - widened]))

    if jack_ok.size == n:
        se_jack = float(np.sqrt((n - 1) / n * ((jack - jack.mean()) ** 2).sum()))
        out["jackknife_t"] = (theta - t_crit * se_jack, theta + t_crit * se_jack)
    else:
        se_jack = float("nan")
        out["jackknife_t"] = nan

    se_boot = float(boot_ok.std(ddof=1) * np.sqrt(n / (n - 1)))
    out["bootstrap_se_t"] = (theta - t_crit * se_boot, theta + t_crit * se_boot)

    # Bootstrap-t: jackknife SE inside every resample, leaving out each drawn slot.
    loo = boot_totals[:, None, :] - per_patient[draws]  # (B, n, k)
    loo_vals = evaluate(loo, quantity)  # (B, n)
    with np.errstate(invalid="ignore"):
        se_star = np.sqrt((n - 1) / n * ((loo_vals - loo_vals.mean(axis=1, keepdims=True)) ** 2).sum(axis=1))
        t_star = (boot - theta) / se_star
    t_star = t_star[np.isfinite(t_star)]
    if t_star.size >= 2 and np.isfinite(se_jack) and se_jack > 0:
        q_lo, q_hi = np.quantile(t_star, [lo_q, hi_q])
        out["bootstrap_t"] = (theta - q_hi * se_jack, theta - q_lo * se_jack)
    else:
        out["bootstrap_t"] = nan
    return out


def truth(design: SimulationDesign, n_patients: int = 4000, seed: int = 12345) -> dict[str, float]:
    """Monte Carlo value of each quantity, as ``simulate_endpoints.population_value``."""
    exchangeable = design.scenario in ("unrelated", "nonspecific")
    big = simulate_study(replace(design, n_patients=n_patients), np.random.default_rng(seed))
    total = patient_totals(big).sum(axis=0)
    out = {q: float(evaluate(total, q)) for q in QUANTITIES}
    if exchangeable:
        out["context_specificity_difference"] = 0.0
        out["context_sensitivity_difference"] = 0.0
    return out


def run_job(job: tuple) -> list[dict]:
    design, seeds, n_bootstrap, truths = job
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        study = simulate_study(design, rng)
        per_patient = patient_totals(study)
        n = per_patient.shape[0]
        draws = rng.integers(0, n, size=(n_bootstrap, n))
        for quantity in QUANTITIES:
            target = truths[quantity]
            if np.isnan(target):
                continue
            for method, (lo, hi) in intervals(per_patient, quantity, draws).items():
                rows.append({
                    "quantity": quantity, "method": method,
                    "defined": bool(np.isfinite(lo) and np.isfinite(hi)),
                    "below": bool(hi < target), "above": bool(lo > target),
                    "width": hi - lo,
                })
    df = pd.DataFrame(rows)
    df = df[df["defined"]]
    agg = df.groupby(["quantity", "method"]).agg(
        n_reps=("width", "size"),
        miss_low=("above", "mean"),  # the interval lies above the truth
        miss_high=("below", "mean"),
        mean_width=("width", "mean"),
    ).reset_index()
    agg["coverage"] = 1 - agg["miss_low"] - agg["miss_high"]
    for key in ("scenario", "effect", "n_patients", "items_per_patient", "model_patient_sd"):
        agg[key] = getattr(design, key)
    return agg.to_dict("records")


def build_designs() -> list[SimulationDesign]:
    designs = []
    for n_p in (6, 10, 20, 40):
        for n_i in (10, 30):
            base = SimulationDesign(n_patients=n_p, items_per_patient=n_i)
            designs.append(base)
            for scenario, effect in (("aligned", 0.5), ("nonspecific", 0.5), ("partial", 0.5),
                                     ("attenuated", 0.25), ("attenuated_nonspecific", 0.25)):
                designs.append(replace(base, scenario=scenario, effect=effect))
            for sd in (2.0,):
                designs.append(replace(base, model_patient_sd=sd))
                designs.append(replace(base, scenario="aligned", effect=0.5, model_patient_sd=sd))
    return designs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="output/ci_methods")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    designs = build_designs()
    seeds = np.random.SeedSequence(args.seed).spawn(len(designs))
    jobs = []
    chunk = 50
    for design, ss in zip(designs, seeds):
        rep_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(args.reps)]
        truths = truth(design)
        for start in range(0, args.reps, chunk):
            jobs.append((design, rep_seeds[start:start + chunk], args.n_bootstrap, truths))
    print(f"{len(designs)} designs, {args.reps} replicates each, {len(jobs)} jobs", flush=True)
    if args.workers > 1:
        with Pool(args.workers) as pool:
            parts = pool.map(run_job, jobs)
    else:
        parts = [run_job(j) for j in jobs]

    df = pd.DataFrame([r for part in parts for r in part])
    keys = ["scenario", "effect", "n_patients", "items_per_patient", "model_patient_sd", "quantity", "method"]
    df["n_low"], df["n_high"] = df["miss_low"] * df["n_reps"], df["miss_high"] * df["n_reps"]
    df["w_sum"] = df["mean_width"] * df["n_reps"]
    cov = df.groupby(keys, sort=False)[["n_reps", "n_low", "n_high", "w_sum"]].sum().reset_index()
    cov["miss_low"] = cov["n_low"] / cov["n_reps"]
    cov["miss_high"] = cov["n_high"] / cov["n_reps"]
    cov["coverage"] = 1 - cov["miss_low"] - cov["miss_high"]
    cov["mean_width"] = cov["w_sum"] / cov["n_reps"]
    cov = cov.drop(columns=["n_low", "n_high", "w_sum"])
    cov.to_csv(out / "coverage.csv", index=False)

    summary = (cov.groupby(["model_patient_sd", "quantity", "method", "n_patients", "items_per_patient"])
               [["coverage", "miss_low", "miss_high", "mean_width"]].mean().reset_index())
    summary.to_csv(out / "summary.csv", index=False)
    print(f"wrote {out / 'coverage.csv'} and {out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
