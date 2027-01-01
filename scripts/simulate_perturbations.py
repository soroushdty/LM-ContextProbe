#!/usr/bin/env python3
"""
Simulate the analysis of perturbed contexts (#2).

A simulated model (``shared.simulation``) scores a dataset without context and
with the correct one. A third set of scores, for a perturbed context, is made by
changing the shift that the correct context caused, on the logit scale. Both are
compared with ``shared.evaluation.perturbation_analysis.analyze_perturbations``.

``movement``: the perturbation adds noise to the scores, set so that the true
movement ratio is ``--ratios``. Reports how often "no change" is shown (at a
ratio of 0.2, the default margin, this is the false-positive rate) and the
coverage of the ratio's 95% CI. The noise is spread in one of four ways:

* ``even``: the same for every patient.
* ``uneven``, ``very_uneven``: each patient's noise has its own size,
  log-normal with SD 0.5 or 1 on the log scale. At SD 1, one patient in six
  moves more than 2.7 times as far as the median patient.
* ``few_items``: only 10% of the items move.

``alignment``: reports how often the test of the change in directional alignment
rejects at 0.05, and the coverage of its 95% CI.

* ``redrawn``: the correct and the perturbed scores are the same shift plus
  independent noise of the same size, so their alignment is equal and the
  rejection rate is the false-positive rate. For a model whose shifts are
  aligned with the reference, for one whose shifts are not, and with noise of
  uneven size.
* ``reworded``: the same for a paraphrased item, whose context-free scores differ
  from the original item's too. All four sets of scores have independent noise.
* ``weakened``: a share ``w`` of the shift is replaced by noise of the same
  size, as if the perturbation removed part of what the model used.

Outputs (``--out``, default ``output/perturbations``): ``movement.csv`` and
``alignment.csv``.

Usage:
    python scripts/simulate_perturbations.py
    python scripts/simulate_perturbations.py --reps 100   # quicker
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
from scipy.special import expit, logit

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from shared.evaluation.perturbation_analysis import DEFAULT_MARGIN, analyze_perturbations
from shared.simulation import SimulationDesign, simulate_study

ROUND = 0.05
ALIGNED = SimulationDesign(scenario="aligned", effect=0.5, score_round=None)
UNRELATED = SimulationDesign(scenario="unrelated", score_round=None)

# How the noise is spread: (SD of its log size over patients, share of items).
SPREADS = {"even": (0.0, 1.0), "uneven": (0.5, 1.0), "very_uneven": (1.0, 1.0), "few_items": (0.0, 0.1)}

# name: (design, kind, amount, spread)
ALIGNMENT = {
    "redrawn_aligned": (ALIGNED, "redrawn", 0.3, "even"),
    "redrawn_aligned_uneven": (ALIGNED, "redrawn", 0.3, "very_uneven"),
    "redrawn_unrelated": (UNRELATED, "redrawn", 0.3, "even"),
    "reworded_aligned": (ALIGNED, "reworded", 0.3, "even"),
    "reworded_aligned_uneven": (ALIGNED, "reworded", 0.3, "very_uneven"),
    "reworded_unrelated": (UNRELATED, "reworded", 0.3, "even"),
    "weakened_0.25": (ALIGNED, "weakened", 0.25, "even"),
    "weakened_0.5": (ALIGNED, "weakened", 0.5, "even"),
    "weakened_1": (ALIGNED, "weakened", 1.0, "even"),
}


def draw(
    design: SimulationDesign, kind: str, amount: float, spread: str, rng: np.random.Generator,
    balanced: bool = False,
) -> tuple[np.ndarray, ...]:
    """One dataset: patients, the sets of scores and the reference delta.

    The scores are context-free, correct, perturbed, and those the perturbed
    ones shift from: the context-free ones again unless the item is reworded.

    ``balanced`` gives the patients' noise sizes the exact quantiles of their
    distribution, for the true value of a statistic.
    """
    study = simulate_study(design, rng)
    pids, n_patients = study.patient_ids, design.n_patients
    free = logit(study.context_free_scores)
    correct = logit(study.correct_context_scores)
    log_sd, share = SPREADS[spread]
    ranks = (np.arange(n_patients) + 0.5) / n_patients
    size = np.exp(log_sd * (stats.norm.ppf(ranks) if balanced else rng.normal(size=n_patients)))

    def noise() -> np.ndarray:
        moved = rng.random((len(pids), 1)) < share
        return size[pids][:, None] * moved * rng.normal(size=correct.shape)

    shift, perturbed_free = correct - free, free
    if kind == "jitter":
        perturbed = correct + amount * noise()
    elif kind == "redrawn":
        correct, perturbed = correct + amount * noise(), correct + amount * noise()
    elif kind == "reworded":
        free, perturbed_free = free + amount * noise(), free + amount * noise()
        correct, perturbed = correct + amount * noise(), correct + amount * noise()
    else:
        perturbed = free + (1 - amount) * shift + amount * shift.std() * noise()
    scores = [np.round(expit(x) / ROUND) * ROUND for x in (free, correct, perturbed, perturbed_free)]
    return pids, *scores, study.delta_reference


def analyze(data: tuple, n_bootstrap: int, n_permutations: int, seed: int = 0) -> dict:
    pids, free, correct, perturbed, perturbed_free, reference = data
    return analyze_perturbations(
        pids, free, correct, {"p": perturbed, "p_free": perturbed_free}, reference,
        no_change_expected=["p"], own_context_free={"p": "p_free"},
        n_bootstrap=n_bootstrap, n_permutations=n_permutations, seed=seed,
    )[0]


def noise_for(ratio: float, spread: str, n_patients: int) -> float:
    """The noise SD whose true movement ratio is ``ratio``."""
    design = replace(ALIGNED, n_patients=n_patients)
    low, high = 0.0, 8.0
    for _ in range(16):
        mid = (low + high) / 2
        _, free, correct, perturbed, _, _ = draw(
            design, "jitter", mid, spread, np.random.default_rng(12345), balanced=True
        )
        if np.abs(perturbed - correct).mean() < ratio * np.abs(correct - free).mean():
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _one(job: tuple) -> dict:
    labels, design, kind, amount, spread, rep, seed, n_bootstrap, n_permutations = job
    rng = np.random.default_rng([seed, design.n_patients, rep])
    data = draw(design, kind, amount, spread, rng)
    result = analyze(data, n_bootstrap, n_permutations, int(rng.integers(2**31)))
    return {**labels, "n_patients": design.n_patients, **{
        k: result[k] for k in (
            "ratio_ci_lower", "ratio_ci_upper", "within_margin", "alignment_ci_lower",
            "alignment_ci_upper", "alignment_p_value",
        )
    }}


def _covered(df: pd.DataFrame, prefix: str) -> pd.Series:
    return (df[f"{prefix}_ci_lower"] <= df["truth"]) & (df["truth"] <= df[f"{prefix}_ci_upper"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default="output/perturbations")
    parser.add_argument("--patients", type=int, nargs="+", default=[6, 10, 20, 40])
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.05, 0.1, 0.15, DEFAULT_MARGIN])
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--truth-patients", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with Pool(args.workers) as pool:

        def simulate(cases: list[tuple], n_bootstrap: int, n_permutations: int) -> pd.DataFrame:
            jobs = [
                (labels, replace(design, n_patients=n), kind, amount, spread, rep, args.seed,
                 n_bootstrap, n_permutations)
                for labels, design, kind, amount, spread in cases
                for n in args.patients
                for rep in range(args.reps)
            ]
            return pd.DataFrame(pool.map(_one, jobs, chunksize=16))

        grid = [(spread, ratio) for spread in SPREADS for ratio in args.ratios]
        sds = pool.starmap(noise_for, [(r, s, args.truth_patients) for s, r in grid], chunksize=1)
        # The ratio's interval needs no resampling.
        df = simulate(
            [({"spread": s, "truth": r}, ALIGNED, "jitter", sd, s)
             for (s, r), sd in zip(grid, sds, strict=True)],
            2, 2,
        )
        df["coverage"] = _covered(df, "ratio")
        df["no_change_shown"] = df["within_margin"].eq(True)
        movement = (
            df.groupby(["spread", "truth", "n_patients"], sort=False)
            .agg(no_change_shown=("no_change_shown", "mean"), coverage=("coverage", "mean"),
                 n_reps=("coverage", "size"))
            .reset_index()
        )

        cases = []
        for name, (design, kind, amount, spread) in ALIGNMENT.items():
            large = draw(
                replace(design, n_patients=args.truth_patients), kind, amount, spread,
                np.random.default_rng(12345), balanced=True,
            )
            truth = 0.0 if kind in ("redrawn", "reworded") else analyze(large, 2, 2)["alignment_difference"]
            cases.append(({"case": name, "truth": truth}, design, kind, amount, spread))
        df = simulate(cases, args.n_bootstrap, args.n_permutations)
        df["coverage"] = _covered(df, "alignment")
        df["reject"] = df["alignment_p_value"] < 0.05
        alignment = (
            df.groupby(["case", "truth", "n_patients"], sort=False)
            .agg(reject=("reject", "mean"), coverage=("coverage", "mean"), n_reps=("reject", "size"))
            .reset_index()
        )

    for name, table in (("movement", movement), ("alignment", alignment)):
        table.to_csv(out / f"{name}.csv", index=False)
        print(table.round(3).to_string(index=False))
        print(f"wrote {out / name}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
