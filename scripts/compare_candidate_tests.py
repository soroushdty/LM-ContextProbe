#!/usr/bin/env python3
"""
Compare candidate tests behind the choices recorded in docs/simulation.md.

``scripts/simulate_endpoints.py`` reports the tests the endpoints use.  This
script reports the alternatives that were tried and not adopted, so the reasons
can be checked and rerun:

* ``decomposition``: why the within-patient permutation test of sign agreement
  rejects less often under a strong model patient effect (#45).  Splits the
  observed rate minus the null mean into a composition part (how many counted
  cells fall in blocks where the model moves down) and a within-block part.
* ``alignment``: nulls for the sign-agreement rate and for the Mantel-Haenszel
  common odds ratio (#44, #45), with raw and size-adjusted power.
* ``specificity``: statistics for ``context_specificity`` (#42).

Outputs (``--out``, default ``output/candidate_tests``):
    decomposition.csv, alignment.csv, specificity.csv

Usage:
    python scripts/compare_candidate_tests.py                       # all three
    python scripts/compare_candidate_tests.py --part specificity --reps 200
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from shared.simulation import SimulationDesign, simulate_study
from shared.simulation.generator import _round, _sigmoid
from shared.statistical.cluster_tests import cluster_sign_flip_test, cluster_swap_test

ALPHA = 0.05


def _rate_and_count(dp: np.ndarray, dm: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, int]:
    counted = (dp != 0) & (dm != 0)
    if mask is not None:
        counted &= mask
    k = int(counted.sum())
    agree = int(((np.sign(dp) == np.sign(dm)) & counted).sum())
    return (agree / k if k else float("nan")), k


def _studentized_p(observed: float, k: float, null: np.ndarray, sizes: np.ndarray) -> float:
    """As in ``within_cluster_permutation_test`` with ``size_fn``."""
    center = np.nanmean(null)
    z_null = (null - center) * np.sqrt(sizes)
    z_obs = (observed - center) * np.sqrt(k)
    return float((1 + np.nansum(z_null >= z_obs - 1e-12)) / (null.size + 1))


def _row_perm(pids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    perm = np.arange(pids.size)
    for p in np.unique(pids):
        idx = np.flatnonzero(pids == p)
        perm[idx] = rng.permutation(idx)
    return perm


# ---------------------------------------------------------------------------
# Decomposition (#45)
# ---------------------------------------------------------------------------


def _decompose(job: tuple) -> dict:
    variant, sd, seed, n_perm = job
    step = None if variant == "continuous" else 0.05
    design = SimulationDesign(n_patients=40, items_per_patient=30, model_patient_sd=sd, score_round=step)
    rng = np.random.default_rng(seed)
    study = simulate_study(design, rng)
    dp, pids = study.delta_reference, study.patient_ids
    cf, cc = study.context_free_scores, study.correct_context_scores
    if variant == "independent_base":
        n, c = dp.shape
        logit = rng.normal(design.base_logit_mean, design.base_logit_sd, size=(n, c))
        m = rng.normal(0.0, sd, size=(design.n_patients, c))
        shift = m[pids] + rng.normal(0.0, design.model_noise_sd, size=(n, c))
        cf = _round(_sigmoid(logit), step)
        cc = _round(_sigmoid(logit + shift), step)
    dm = cc - cf

    # A block is one (patient, category); its direction does not change when
    # its rows are permuted.
    down = np.zeros_like(dm, dtype=bool)
    for p in np.unique(pids):
        rows = pids == p
        down[rows] = dm[rows].sum(axis=0) < 0

    def parts(delta: np.ndarray) -> tuple[float, float, float, float, int]:
        rate, k = _rate_and_count(dp, delta)
        counted = (dp != 0) & (delta != 0)
        agree = (np.sign(dp) == np.sign(delta)) & counted
        n_down = (counted & down).sum()
        n_up = (counted & ~down).sum()
        return (rate, n_down / k, (agree & down).sum() / max(1, n_down),
                (agree & ~down).sum() / max(1, n_up), k)

    obs = parts(dm)
    null = np.array([parts(dm[_row_perm(pids, rng)]) for _ in range(n_perm)])
    center = null.mean(axis=0)
    p = _studentized_p(obs[0], obs[4], null[:, 0], null[:, 4])
    composition = (obs[1] - center[1]) * (center[2] - center[3])
    within = center[1] * (obs[2] - center[2]) + (1 - center[1]) * (obs[3] - center[3])
    return {
        "variant": variant, "model_patient_sd": sd, "p_value": p, "gap": obs[0] - center[0],
        "composition": composition, "within_block": within,
        "share_down_observed": obs[1], "share_down_null": center[1],
        "k_observed": obs[4], "k_null": center[4],
    }


# ---------------------------------------------------------------------------
# Nulls for directional alignment (#44, #45)
# ---------------------------------------------------------------------------


def _mh(dp: np.ndarray, dm: np.ndarray) -> tuple[float, float, float, float]:
    """MH common odds ratio, its continuity-corrected log, RBG variance, moved cells."""
    pos, neg, up, dn = dp > 0, dp < 0, dm > 0, dm < 0
    a, b = (pos & up).sum(0).astype(float), (pos & dn).sum(0).astype(float)
    c, d = (neg & up).sum(0).astype(float), (neg & dn).sum(0).astype(float)
    keep = (a + b > 0) & (c + d > 0) & (a + c > 0) & (b + d > 0)
    a, b, c, d = a[keep], b[keep], c[keep], d[keep]
    n = a + b + c + d
    if n.size == 0:
        return float("nan"), float("nan"), float("nan"), 0.0
    r, s = a * d / n, b * c / n
    pi, qi = (a + d) / n, (b + c) / n
    rs, ss = r.sum(), s.sum()
    odds = rs / ss if ss > 0 else (float("inf") if rs > 0 else float("nan"))
    var = float("nan")
    if rs > 0 and ss > 0:
        var = ((pi * r).sum() / (2 * rs ** 2) + (pi * s + qi * r).sum() / (2 * rs * ss)
               + (qi * s).sum() / (2 * ss ** 2))
    return odds, float(np.log((rs + 0.5) / (ss + 0.5))), var, float(n.sum())


def _band(cf: np.ndarray) -> np.ndarray:
    """0: floor; 1-5: interior bands; 6: ceiling."""
    band = np.digitize(cf, [0.1, 0.3, 0.7, 0.9], right=True) + 1
    band[cf <= 0] = 0
    band[cf >= 1] = 6
    return band


def _alignment_job(job: tuple) -> dict:
    name, design, seed, n_perm = job
    rng = np.random.default_rng(seed)
    study = simulate_study(design, rng)
    dp, pids = study.delta_reference, study.patient_ids
    cf = study.context_free_scores
    dm = study.correct_context_scores - cf
    n, c = dm.shape
    interior = (cf > 0) & (cf < 1)
    strata = [(pids * 10 + _band(cf[:, j])) for j in range(c)]
    order = [np.argsort(g, kind="stable") for g in strata]

    obs_r, obs_k = _rate_and_count(dp, dm)
    obs_ri, obs_ki = _rate_and_count(dp, dm, interior)
    obs_or, obs_log, obs_var, obs_n = _mh(dp, dm)
    keys = ("r", "k", "ri", "ki", "or", "log", "var", "n", "br", "bk")
    null = {k: np.full(n_perm, np.nan) for k in keys}
    for i in range(n_perm):
        perm = _row_perm(pids, rng)
        moved = dm[perm]
        null["r"][i], null["k"][i] = _rate_and_count(dp, moved)
        null["ri"][i], null["ki"][i] = _rate_and_count(dp, moved, interior[perm])
        null["or"][i], null["log"][i], null["var"][i], null["n"][i] = _mh(dp, moved)
        banded = np.empty_like(dm)
        for j in range(c):
            shuffled = np.lexsort((rng.random(n), strata[j]))
            banded[order[j], j] = dm[shuffled, j]
        null["br"][i], null["bk"][i] = _rate_and_count(dp, banded)
    size = np.where(null["var"] > 0, 1.0 / null["var"], 0.0)
    return {
        "design": name,
        "da_row_permutation": _studentized_p(obs_r, obs_k, null["r"], null["k"]),
        "da_moveable_cells": _studentized_p(obs_ri, obs_ki, null["ri"], null["ki"]),
        "da_score_band_strata": _studentized_p(obs_r, obs_k, null["br"], null["bk"]),
        "cmh_raw": float((1 + np.nansum(null["or"] >= obs_or - 1e-12)) / (n_perm + 1)),
        "cmh_log_or_sqrt_k": _studentized_p(obs_log, obs_n, null["log"], null["n"]),
        "cmh_log_or_rbg": _studentized_p(obs_log, 1.0 / obs_var if obs_var > 0 else 0.0, null["log"], size),
    }


# ---------------------------------------------------------------------------
# Statistics for context_specificity (#42)
# ---------------------------------------------------------------------------


def _specificity_job(job: tuple) -> dict:
    name, design, seed, n_perm = job
    rng = np.random.default_rng(seed)
    study = simulate_study(design, rng)
    dp, pids = study.delta_reference, study.patient_ids
    cf = study.context_free_scores
    dm, ds = study.correct_context_scores - cf, study.shuffled_context_scores - cf
    cell_pids = np.broadcast_to(pids[:, None], dp.shape)
    nz, sign_ref = dp != 0, np.sign(dp)

    both = nz & (dm != 0) & (ds != 0)
    eps = 0.01
    clipped = lambda x: np.clip(x, eps, 1 - eps)  # noqa: E731
    logit = lambda x: np.log(clipped(x) / (1 - clipped(x)))  # noqa: E731
    logit_diff = sign_ref * (logit(study.correct_context_scores) - logit(study.shuffled_context_scores))

    diff = sign_ref * (dm - ds)
    observed = diff[nz].mean()
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = (sign_ref * (dm - ds)[_row_perm(pids, rng)])[nz].mean()

    patients = np.unique(pids)
    counts = np.zeros((4, patients.size))
    for i, p in enumerate(patients):
        rows = pids == p
        for offset, delta in enumerate((dm, ds)):
            counted = (dp[rows] != 0) & (delta[rows] != 0)
            counts[2 * offset, i] = ((np.sign(dp[rows]) == np.sign(delta[rows])) & counted).sum()
            counts[2 * offset + 1, i] = counted.sum()

    return {
        "design": name,
        "sign_agreement_difference_swap": cluster_swap_test(*counts, n_perm, rng),
        "mean_alignment_sign_flip": cluster_sign_flip_test(diff[nz], cell_pids[nz], n_perm, rng),
        "signs_both_moved_sign_flip": (
            cluster_sign_flip_test((sign_ref * (np.sign(dm) - np.sign(ds)))[both], cell_pids[both], n_perm, rng)
            if both.any() else float("nan")
        ),
        "signs_zero_counted_sign_flip": cluster_sign_flip_test(
            (sign_ref * (np.sign(dm) - np.sign(ds)))[nz], cell_pids[nz], n_perm, rng),
        "logit_alignment_sign_flip": cluster_sign_flip_test(logit_diff[nz], cell_pids[nz], n_perm, rng),
        "mean_alignment_row_permutation": float((1 + (null >= observed - 1e-12).sum()) / (n_perm + 1)),
    }


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------


def _alignment_grid() -> list[tuple[str, SimulationDesign]]:
    grid = []
    for p, i in ((6, 10), (10, 10), (20, 10), (40, 10), (10, 30), (40, 30)):
        for sd in (0.3, 1.0, 2.0):
            base = SimulationDesign(n_patients=p, items_per_patient=i, model_patient_sd=sd)
            grid.append((f"unrelated|{p}|{i}|{sd}|0", base))
            for d in (0.25, 0.5):
                grid.append((f"aligned_{d}|{p}|{i}|{sd}|0", replace(base, scenario="aligned", effect=d)))
    for p, i in ((20, 10), (40, 30)):
        for sd in (0.3, 2.0):
            grid.append((f"unrelated|{p}|{i}|{sd}|1", SimulationDesign(
                n_patients=p, items_per_patient=i, model_patient_sd=sd, row_sd=1.0)))
    return grid


def _specificity_grid() -> list[tuple[str, SimulationDesign]]:
    grid = []
    for step in (0.05, None):
        for p, i in ((10, 10), (40, 10), (40, 30)):
            for sd in (0.3, 2.0):
                base = SimulationDesign(n_patients=p, items_per_patient=i, model_patient_sd=sd, score_round=step)
                tag = f"{p}|{i}|{sd}|{step}"
                grid.append((f"unrelated|{tag}", base))
                grid.append((f"nonspecific_0.5|{tag}", replace(base, scenario="nonspecific", effect=0.5)))
                for a in (0.25, 1.0):
                    grid.append((f"attenuated_{a}|{tag}", replace(base, scenario="attenuated", effect=a)))
                for a in (0.25, 0.5):
                    grid.append((f"attenuated_nonspecific_{a}|{tag}",
                                 replace(base, scenario="attenuated_nonspecific", effect=a)))
                for d in (0.25, 0.5):
                    grid.append((f"aligned_{d}|{tag}", replace(base, scenario="aligned", effect=d)))
    return grid


def _rejections(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    pvals = df[df.columns.difference(["design"])]
    reject = (pvals.fillna(1.0) < ALPHA).assign(design=df["design"])
    return reject.groupby("design", sort=False).mean().reset_index()[columns]


def _size_adjusted(rows: list[dict], tests: list[str]) -> pd.DataFrame:
    """Power at the p-value threshold that gives exactly 5% under that design's null."""
    df = pd.DataFrame(rows)
    parts = df["design"].str.split("|", expand=True)
    df["scenario"], df["cell"] = parts[0], parts[1] + "|" + parts[2] + "|" + parts[3] + "|" + parts[4]
    out = []
    for cell, sub in df.groupby("cell", sort=False):
        null = sub[sub["scenario"] == "unrelated"]
        for scenario, s in sub.groupby("scenario", sort=False):
            if scenario == "unrelated":
                continue
            row = {"design": f"{scenario}|{cell}"}
            for t in tests:
                threshold = np.nanquantile(null[t].to_numpy(dtype=float), ALPHA)
                row[f"{t}_size_adjusted"] = float(np.mean(s[t].to_numpy(dtype=float) <= threshold))
            out.append(row)
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="output/candidate_tests")
    ap.add_argument("--part", choices=("decomposition", "alignment", "specificity", "all"), default="all")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--n-permutations", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(args.seed).spawn(3)

    def jobs_for(grid, ss):
        children = iter(ss.spawn(len(grid) * args.reps))
        return [(name, design, int(next(children).generate_state(1)[0]), args.n_permutations)
                for name, design in grid for _ in range(args.reps)]

    with Pool(args.workers) as pool:
        if args.part in ("decomposition", "all"):
            cells = [(v, sd) for sd in (0.3, 1.0, 2.0) for v in ("as_is", "continuous", "independent_base")]
            children = iter(seeds[0].spawn(len(cells) * args.reps))
            jobs = [(v, sd, int(next(children).generate_state(1)[0]), args.n_permutations)
                    for v, sd in cells for _ in range(args.reps)]
            df = pd.DataFrame(pool.map(_decompose, jobs, chunksize=2))
            df["reject"] = df["p_value"] < ALPHA
            summary = df.groupby(["variant", "model_patient_sd"], sort=False).agg(
                rejection_rate=("reject", "mean"), median_p=("p_value", "median"),
                gap=("gap", "mean"), composition=("composition", "mean"), within_block=("within_block", "mean"),
                share_down_observed=("share_down_observed", "mean"), share_down_null=("share_down_null", "mean"),
                k_observed=("k_observed", "mean"), k_null=("k_null", "mean"),
            ).reset_index()
            summary.to_csv(out / "decomposition.csv", index=False)
            print(summary.round(4).to_string())

        if args.part in ("alignment", "all"):
            rows = pool.map(_alignment_job, jobs_for(_alignment_grid(), seeds[1]), chunksize=2)
            tests = [c for c in rows[0] if c != "design"]
            table = _rejections(rows, ["design", *tests]).merge(_size_adjusted(rows, tests), on="design", how="left")
            table.to_csv(out / "alignment.csv", index=False)
            print(table.round(3).to_string())

        if args.part in ("specificity", "all"):
            rows = pool.map(_specificity_job, jobs_for(_specificity_grid(), seeds[2]), chunksize=2)
            tests = [c for c in rows[0] if c != "design"]
            table = _rejections(rows, ["design", *tests])
            table.to_csv(out / "specificity.csv", index=False)
            print(table.round(3).to_string())

    (out / "settings.txt").write_text(
        f"seed={args.seed} reps={args.reps} n_permutations={args.n_permutations}\n"
        f"defaults={asdict(SimulationDesign())}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
