#!/usr/bin/env python3
"""
Simulate the paired comparison of two runs on one dataset (#12).

Two candidate models score the same simulated dataset
(``shared.simulation.simulate_candidates``) and are compared with
``shared.evaluation.run_comparison.compare_runs``. Reports, per pair of models
and endpoint, the rejection rate of the two-sided test at alpha = 0.05 and the
coverage and mean width of the 95% CI of the difference B − A.

The true difference is each pair's difference on one dataset of
``--truth-patients`` patients (default 4,000). ``null`` marks the endpoints
that are equal in both models by construction, where the rejection rate is the
false-positive rate.

Pairs (A vs B), at each number of ``--patients``:

* ``N1`` the same kind of model twice (unrelated; aligned, d = 0.5): every
  endpoint is equal.
* ``N2`` unrelated models that move little (scores rounded to 0.2) and a lot:
  every endpoint is equal, but the models move different numbers of scores by
  different amounts, so the runs are not exchangeable.
* ``N3`` unrelated vs non-specific (d = 0.5): B aligns with the reference, but
  whatever context it is given, so context sensitivity and context specificity
  are equal.
* ``S1`` unrelated vs aligned (d = 0.5); context sensitivity is equal.
* ``S2`` aligned vs non-specific (d = 0.5); context sensitivity is equal.
* ``S3`` aligned d = 0.25 vs d = 1.0; context sensitivity is equal.
* ``S4`` attenuated a = 0.05 vs a = 0.5: only context sensitivity differs.

Class correspondence has no true value for a model whose shifts are unrelated
to the classes (a correlation with a constant), so pairs with an unrelated or
attenuated model have no ``truth`` and ``coverage`` for it.

Outputs (``--out``, default ``output/run_comparison``): ``results.csv``.

Usage:
    python scripts/simulate_run_comparison.py
    python scripts/simulate_run_comparison.py --reps 100 --n-permutations 200   # quicker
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

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from shared.evaluation.dataset_comparison import (
    ENDPOINTS,
    EndpointData,
    evaluate,
    patient_totals,
)
from shared.evaluation.run_comparison import compare_runs
from shared.simulation import SimulationDesign, simulate_candidates

ALPHA = 0.05
_ALL = frozenset(ENDPOINTS)


def pairs() -> list[tuple[str, SimulationDesign, SimulationDesign, frozenset[str]]]:
    """``(name, model A, model B, endpoints equal by construction)``."""

    def model(scenario: str, effect: float = 0.0, **kwargs) -> SimulationDesign:
        return SimulationDesign(scenario=scenario, effect=effect, **kwargs)

    sensitivity = frozenset({"context_sensitivity"})
    return [
        ("N1_unrelated", model("unrelated"), model("unrelated"), _ALL),
        ("N1_aligned", model("aligned", 0.5), model("aligned", 0.5), _ALL),
        (
            "N2",
            model("unrelated", model_patient_sd=0.1, model_noise_sd=0.3, score_round=0.2),
            model("unrelated", model_patient_sd=0.8, model_noise_sd=1.0),
            _ALL,
        ),
        (
            "N3", model("unrelated"), model("nonspecific", 0.5),
            frozenset({"context_sensitivity", "context_specificity"}),
        ),
        ("S1", model("unrelated"), model("aligned", 0.5), sensitivity),
        ("S2", model("aligned", 0.5), model("nonspecific", 0.5), sensitivity),
        ("S3", model("aligned", 0.25), model("aligned", 1.0), sensitivity),
        ("S4", model("attenuated", 0.05), model("attenuated", 0.5), _ALL - sensitivity),
    ]


def as_data(study) -> EndpointData:
    return EndpointData(
        patient_ids=study.patient_ids,
        context_free=study.context_free_scores,
        correct_context=study.correct_context_scores,
        shuffled_context=study.shuffled_context_scores,
        delta_reference=study.delta_reference,
        category_keys=list(study.category_names),
    )


def truth(a: SimulationDesign, b: SimulationDesign, n_patients: int, seed: int) -> dict[str, float]:
    studies = simulate_candidates(
        [replace(d, n_patients=n_patients) for d in (a, b)], np.random.default_rng(seed)
    )
    va, vb = (
        evaluate(patient_totals(as_data(s)).sum(axis=0), len(s.category_names)) for s in studies
    )
    return {k: float(vb[k] - va[k]) for k in ENDPOINTS}


def _one(job: tuple) -> list[dict]:
    name, a, b, rep, seed, n_boot, n_perm = job
    rng = np.random.default_rng([seed, a.n_patients, rep])
    runs = dict(zip("AB", (as_data(s) for s in simulate_candidates([a, b], rng)), strict=True))
    result = compare_runs(
        runs, n_bootstrap=n_boot, n_permutations=n_perm, seed=int(rng.integers(2**31))
    )
    return [
        {"pair": name, "n_patients": a.n_patients, "rep": rep,
         **{k: r[k] for k in ("endpoint", "difference", "ci_lower", "ci_upper", "p_value")}}
        for r in result["differences"]
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default="output/run_comparison")
    parser.add_argument("--patients", type=int, nargs="+", default=[6, 10, 20, 40])
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--truth-patients", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)

    designs = pairs()
    truths = {}
    for name, a, b, equal in designs:
        values = truth(a, b, args.truth_patients, 12345)
        truths[name] = {k: 0.0 if k in equal else v for k, v in values.items()}
        if {a.scenario, b.scenario} & {"unrelated", "attenuated"}:
            truths[name]["class_correspondence"] = np.nan
    jobs = [
        (name, replace(a, n_patients=n), replace(b, n_patients=n), rep, args.seed,
         args.n_bootstrap, args.n_permutations)
        for name, a, b, _ in designs
        for n in args.patients
        for rep in range(args.reps)
    ]
    with Pool(args.workers) as pool:
        rows = [row for chunk in pool.imap_unordered(_one, jobs, chunksize=8) for row in chunk]

    df = pd.DataFrame(rows)
    df["truth"] = [truths[p][e] for p, e in zip(df["pair"], df["endpoint"], strict=True)]
    covered = (df["ci_lower"] <= df["truth"]) & (df["truth"] <= df["ci_upper"])
    df["covered"] = covered.astype(float).where(df["truth"].notna())
    df["reject"] = df["p_value"] < ALPHA
    df["width"] = df["ci_upper"] - df["ci_lower"]
    order = {name: i for i, (name, *_) in enumerate(designs)}
    summary = (
        df.groupby(["pair", "endpoint", "n_patients"])
        .agg(truth=("truth", "first"), reject=("reject", "mean"), coverage=("covered", "mean"),
             mean_width=("width", "mean"), n_reps=("rep", "size"))
        .reset_index()
        .sort_values(
            ["pair", "endpoint", "n_patients"],
            key=lambda c: c.map(order) if c.name == "pair"
            else c.map(ENDPOINTS.index) if c.name == "endpoint" else c,
        )
    )
    equal_in = {name: equal for name, _, _, equal in designs}
    summary.insert(3, "null", [e in equal_in[p] for p, e in zip(summary["pair"], summary["endpoint"], strict=True)])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "results.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(summary.round(3).to_string(index=False))
    print(f"wrote {out / 'results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
