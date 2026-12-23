#!/usr/bin/env python3
"""
Simulate the cross-dataset comparison of the endpoints (#6).

Two datasets are simulated with ``shared.simulation`` and compared with
``shared.evaluation.dataset_comparison.compare_datasets``. Reports, per pair
of designs and endpoint, the rejection rate of the two-sided test at
alpha = 0.05 and the coverage and mean width of the 95% CI of the difference
B − A.

The true difference is each design's statistic on one study of
``--truth-patients`` patients (default 4,000), B minus A.

Pairs (A vs B):

* ``N1`` same design, 10 vs 10 patients (null).
* ``N2`` same design, 10 vs 30 patients (null, unequal sizes).
* ``N3`` same design, 8 patients × 10 items vs 40 × 30 (null, unequal sizes
  and per-patient variance: the case a raw permutation test gets wrong).
* ``S1`` unrelated vs aligned (d = 0.5), 20 vs 20 patients.
* ``S2`` aligned vs non-specific (d = 0.5), 20 vs 20 patients: only
  context specificity differs in direction.
* ``S3`` aligned d = 0.25 vs d = 1.0, 20 vs 20 patients.
* ``S4`` attenuated a = 0.05 vs a = 0.5, 20 vs 20 patients: the model's shift
  with another patient's context is 95% of its shift with the correct one in A
  and 50% in B, so context sensitivity rises. (Context specificity is
  undefined at a = 1, where the shuffled context moves nothing.)

N1 and N2 are run for the unrelated and aligned scenarios.

Outputs (``--out``, default ``output/dataset_comparison``): ``results.csv``.

Usage:
    python scripts/simulate_dataset_comparison.py
    python scripts/simulate_dataset_comparison.py --reps 100 --n-permutations 200   # quicker
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from shared.evaluation.dataset_comparison import (  # noqa: E402
    ENDPOINTS,
    EndpointData,
    compare_datasets,
    evaluate,
    patient_totals,
)
from shared.simulation import SimulationDesign, simulate_study  # noqa: E402

ALPHA = 0.05


def _design(scenario: str, effect: float, n_patients: int, items: int = 20) -> SimulationDesign:
    return SimulationDesign(
        scenario=scenario, effect=effect, n_patients=n_patients, items_per_patient=items
    )


def pairs() -> list[tuple[str, SimulationDesign, SimulationDesign]]:
    out = []
    for scenario, effect in (("unrelated", 0.0), ("aligned", 0.5)):
        out.append((f"N1_{scenario}", _design(scenario, effect, 10), _design(scenario, effect, 10)))
        out.append((f"N2_{scenario}", _design(scenario, effect, 10), _design(scenario, effect, 30)))
    out.append(("N3_aligned", _design("aligned", 0.5, 8, 10), _design("aligned", 0.5, 40, 30)))
    out.append(("S1", _design("unrelated", 0.0, 20), _design("aligned", 0.5, 20)))
    out.append(("S2", _design("aligned", 0.5, 20), _design("nonspecific", 0.5, 20)))
    out.append(("S3", _design("aligned", 0.25, 20), _design("aligned", 1.0, 20)))
    out.append(("S4", _design("attenuated", 0.05, 20), _design("attenuated", 0.5, 20)))
    return out


def as_data(study) -> EndpointData:
    return EndpointData(
        patient_ids=study.patient_ids,
        context_free=study.context_free_scores,
        correct_context=study.correct_context_scores,
        shuffled_context=study.shuffled_context_scores,
        delta_reference=study.delta_reference,
        category_keys=list(study.category_names),
    )


def truth(design: SimulationDesign, n_patients: int, seed: int) -> dict[str, float]:
    big = SimulationDesign(**{**design.to_dict(), "n_patients": n_patients})
    study = simulate_study(big, np.random.default_rng(seed))
    values = evaluate(patient_totals(as_data(study)).sum(axis=0), len(study.category_names))
    return {k: float(v) for k, v in values.items()}


def _one(job: tuple) -> list[dict]:
    name, design_a, design_b, rep, seed, n_boot, n_perm = job
    rng = np.random.default_rng([seed, rep])
    a = as_data(simulate_study(design_a, rng))
    b = as_data(simulate_study(design_b, rng))
    res = compare_datasets(a, b, n_bootstrap=n_boot, n_permutations=n_perm, seed=int(rng.integers(2**31)))
    return [{"pair": name, "rep": rep, "endpoint": k, **{f: res[k][f] for f in
             ("difference", "ci_lower", "ci_upper", "p_value")}} for k in ENDPOINTS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="output/dataset_comparison")
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--truth-patients", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)

    designs = pairs()
    truths = {}
    for name, design_a, design_b in designs:
        ta = truth(design_a, args.truth_patients, 12345)
        tb = truth(design_b, args.truth_patients, 12345)
        truths[name] = {k: tb[k] - ta[k] for k in ENDPOINTS}

    jobs = [
        (name, da, db, rep, args.seed, args.n_bootstrap, args.n_permutations)
        for name, da, db in designs
        for rep in range(args.reps)
    ]
    with Pool(args.workers) as pool:
        rows = [row for chunk in pool.imap_unordered(_one, jobs, chunksize=4) for row in chunk]

    df = pd.DataFrame(rows)
    df["truth"] = [truths[p][e] for p, e in zip(df["pair"], df["endpoint"])]
    df["covered"] = (df["ci_lower"] <= df["truth"]) & (df["truth"] <= df["ci_upper"])
    df["reject"] = df["p_value"] < ALPHA
    summary = (
        df.groupby(["pair", "endpoint"], sort=False)
        .agg(truth=("truth", "first"), reject=("reject", "mean"), coverage=("covered", "mean"),
             n_reps=("rep", "size"))
        .reset_index()
    )
    width = (df["ci_upper"] - df["ci_lower"]).groupby([df["pair"], df["endpoint"]], sort=False).mean()
    summary["mean_width"] = width.values
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "results.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 100):
        print(summary.round(3).to_string(index=False))
    print(f"wrote {out / 'results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
