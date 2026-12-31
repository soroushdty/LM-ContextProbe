#!/usr/bin/env python3
"""False-positive rate of four ways to test pooled directional alignment.

Every study comes from the ``unrelated`` scenario, in which the model's
shifts carry no information about the reference's, so each test should reject
in 5% of studies.  The variants add one protocol decision at a time:

    zeros_as_disagreement   all cells with a reference shift count; a model
                            delta of zero is a disagreement; permutation null
    moved_vs_half           only cells where the model moved; patient sign-flip
                            test of the rate against 0.5
    moved_permutation       only cells where the model moved; permutation null
    moved_studentized       the same, studentized by the number of cells
                            (the protocol v1 test)

The permutation null shuffles a patient's model-delta rows among that
patient's items.  It is written in vectorised form here and does not call the
package's permutation code, so ``moved_studentized`` is also an independent
check of ``within_cluster_permutation_test``.

    python paper/scripts/ablate_alignment_test.py     # about a minute
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.simulation import SimulationDesign, simulate_study  # noqa: E402
from shared.statistical.cluster_tests import cluster_sign_flip_test  # noqa: E402

SEED, REPS, N_PERM, ALPHA = 20261223, 500, 500, 0.05
DESIGNS = [(p, 10, 0.3) for p in (6, 10, 20, 40)]


def _p(null: np.ndarray, observed: float) -> float:
    return (1 + np.sum(null >= observed - 1e-12)) / (null.size + 1)


def one_study(job):
    (n_patients, n_items, sd), seed = job
    rng = np.random.default_rng(seed)
    st = simulate_study(SimulationDesign(n_patients=n_patients, items_per_patient=n_items,
                                         model_patient_sd=sd), rng)
    # Rounding first makes "the score did not change" exact.
    sign_m = np.sign(np.round(st.correct_context_scores - st.context_free_scores, 6)).astype(np.int8)
    sign_r = np.sign(st.delta_reference).astype(np.int8)

    # Rows are ordered by patient, n_items each: permute inside each block.
    keys = rng.random((N_PERM, n_patients, n_items)).argsort(axis=2)
    order = (keys + np.arange(n_patients)[None, :, None] * n_items).reshape(N_PERM, -1)
    rows = np.concatenate([np.arange(sign_m.shape[0])[None], order])  # row 0: observed
    product = sign_m[rows] * sign_r[None]
    agree = (product > 0).sum(axis=(1, 2)).astype(float)
    moved = (product != 0).sum(axis=(1, 2)).astype(float)
    n_ref = float((sign_r != 0).sum())

    all_cells, rate = agree / n_ref, agree / moved
    z = (rate - rate[1:].mean()) * np.sqrt(moved)
    cell = sign_m * sign_r
    pids = np.broadcast_to(st.patient_ids[:, None], cell.shape)[cell != 0]
    return {
        "n_patients": n_patients, "items_per_patient": n_items, "model_patient_sd": sd,
        "zeros_as_disagreement": _p(all_cells[1:], all_cells[0]),
        "moved_vs_half": cluster_sign_flip_test((cell[cell != 0] > 0) - 0.5, pids, 1000, rng),
        "moved_permutation": _p(rate[1:], rate[0]),
        "moved_studentized": _p(z[1:], z[0]),
    }


def main() -> None:
    seeds = np.random.SeedSequence(SEED).spawn(len(DESIGNS) * REPS)
    jobs = [(d, seeds[i * REPS + r]) for i, d in enumerate(DESIGNS) for r in range(REPS)]
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one_study, jobs, chunksize=8))
    keys = ["n_patients", "items_per_patient", "model_patient_sd"]
    out = (df.set_index(keys) < ALPHA).groupby(keys).mean().reset_index()
    out.insert(3, "n_reps", REPS)
    path = ROOT / "paper" / "generated" / "alignment_ablation.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
