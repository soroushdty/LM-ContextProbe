"""How far perturbed contexts move a model's scores (#2).

A perturbation is the patient's own context changed in one way (see
``tracks/reasoning/perturbations.py``). For each one this module compares the
scores with the correct-context scores and answers two questions.

How far do the scores move? ``movement`` is the mean over cells of
|perturbed − correct|. Almost any change to a prompt moves some score, so it is
read against the ``context_effect``, the mean of |correct − context-free| on the same cells:
``movement_ratio`` = movement / context effect. A ratio of 0.1 means that the
perturbation moves the scores a tenth as far as adding the context did.

Its 95% CI is computed on the log scale: log ratio ± t × SE with P − 1 degrees
of freedom, where the SE is the linearized one over patients. Where a
perturbation is expected to change nothing, ``within_margin`` says whether the
whole CI lies below ``margin``: an equivalence test at level 0.025. With too few
patients the CI is wide and the claim is not made. Simulated error rates are in ``docs/simulation.md``.

Do the scores still agree with the reference? ``alignment_difference`` is the
directional alignment with the perturbed context minus the one with the correct
context, with the CI and the studentized swap test of
:mod:`shared.evaluation.run_comparison`. ``alignment_p_holm`` is Holm-adjusted
over the perturbations.

Rows. Only rows scored context-free, with the correct and with the perturbed
context. Items whose context a perturbation leaves as it was are not scored, so
each perturbation is analysed on the patients whose context it changed.

Canonical path: shared/evaluation/perturbation_analysis.py
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
from scipy import stats

from shared.evaluation.dataset_comparison import EndpointData
from shared.evaluation.run_comparison import compare_runs, holm

DEFAULT_MARGIN = 0.2

_NAN = float("nan")


def movement_ratio(
    movement: np.ndarray, context_effect: np.ndarray, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Ratio of two totals over patients, with its CI on the log scale.

    Args:
        movement: ``(P,)`` summed |perturbed − correct| of each patient.
        context_effect: ``(P,)`` summed |correct − context-free| of each patient.

    Returns:
        ``(ratio, ci_lower, ci_upper)``. NaN if the context moved no score, and
        a NaN interval with fewer than two patients. If the perturbation moved
        no score at all, the ratio and both ends are 0.
    """
    a, b = np.asarray(movement, dtype=float), np.asarray(context_effect, dtype=float)
    n = a.size
    if n == 0 or b.sum() <= 0:
        return _NAN, _NAN, _NAN
    ratio = float(a.sum() / b.sum())
    if n < 2:
        return ratio, _NAN, _NAN
    if ratio == 0:
        return 0.0, 0.0, 0.0
    se = np.sqrt(n / (n - 1) * np.sum((a - ratio * b) ** 2)) / a.sum()
    # Two patients can give an interval too wide for a float.
    with np.errstate(over="ignore"):
        factor = float(np.exp(stats.t.ppf(1 - alpha / 2, n - 1) * se))
    return ratio, ratio / factor, ratio * factor


def _analyze_one(
    patient_ids: np.ndarray,
    cf: np.ndarray,
    cc: np.ndarray,
    perturbed: np.ndarray,
    delta_reference: np.ndarray,
    alpha: float,
    **resampling: int,
) -> dict[str, Any]:
    """One perturbation, on the rows scored in all three conditions."""
    keep = ~np.isnan(np.hstack([cf, cc, perturbed])).any(axis=1)
    if not keep.any():
        return {
            "n_patients": 0, "n_rows": 0,
            **dict.fromkeys((
                "movement", "context_effect", "movement_ratio", "ratio_ci_lower", "ratio_ci_upper",
                "alignment_correct", "alignment_perturbed", "alignment_difference",
                "alignment_ci_lower", "alignment_ci_upper", "alignment_p_value",
            ), _NAN),
        }
    cf, cc, perturbed = cf[keep], cc[keep], perturbed[keep]
    pids = patient_ids[keep]
    patients, cluster = np.unique(pids, return_inverse=True)
    moved, effect = np.abs(perturbed - cc), np.abs(cc - cf)
    ratio, lo, hi = movement_ratio(
        np.bincount(cluster, weights=moved.sum(axis=1)),
        np.bincount(cluster, weights=effect.sum(axis=1)),
        alpha,
    )

    # Two runs that differ only in their context. Alignment does not use the
    # shuffled scores; the context-free ones stand in so that every row counts.
    def run(scores: np.ndarray) -> EndpointData:
        return EndpointData(
            patient_ids=pids, context_free=cf, correct_context=scores, shuffled_context=cf,
            delta_reference=delta_reference[keep],
        )

    compared = compare_runs(
        {"correct": run(cc), "perturbed": run(perturbed)}, alpha=alpha, **resampling
    )
    name = "directional_alignment"
    rate = {r["run"]: r["estimate"] for r in compared["estimates"] if r["endpoint"] == name}
    diff = next(r for r in compared["differences"] if r["endpoint"] == name)
    return {
        "n_patients": len(patients),
        "n_rows": len(pids),
        "movement": float(moved.mean()),
        "context_effect": float(effect.mean()),
        "movement_ratio": ratio,
        "ratio_ci_lower": lo,
        "ratio_ci_upper": hi,
        "alignment_correct": rate["correct"],
        "alignment_perturbed": rate["perturbed"],
        "alignment_difference": diff["difference"],
        "alignment_ci_lower": diff["ci_lower"],
        "alignment_ci_upper": diff["ci_upper"],
        "alignment_p_value": diff["p_value"],
    }


def analyze_perturbations(
    patient_ids: np.ndarray,
    context_free: np.ndarray,
    correct_context: np.ndarray,
    perturbed: Mapping[str, np.ndarray],
    delta_reference: np.ndarray,
    *,
    no_change_expected: Collection[str] = (),
    margin: float = DEFAULT_MARGIN,
    n_bootstrap: int = 1000,
    n_permutations: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare every perturbed condition with the correct context.

    Args:
        context_free, correct_context, delta_reference: ``(N, C)`` arrays.
        perturbed: ``{condition: (N, C) scores}``, NaN where not scored.
        no_change_expected: The conditions that should leave the scores as they
            are; only these get a ``within_margin``.
        margin: The largest movement ratio that counts as no change.

    Returns:
        One record per condition, in the given order (see the module
        docstring). ``within_margin`` is None where no such claim is tested or
        the CI is undefined.
    """
    pids = np.asarray(patient_ids).astype(str)
    cf, cc, reference = (
        np.asarray(x, dtype=float) for x in (context_free, correct_context, delta_reference)
    )
    records = []
    for condition, scores in perturbed.items():
        result = _analyze_one(
            pids, cf, cc, np.asarray(scores, dtype=float), reference, alpha,
            n_bootstrap=n_bootstrap, n_permutations=n_permutations, seed=seed,
        )
        expected_none = condition in no_change_expected
        upper = result["ratio_ci_upper"]
        records.append({
            "condition": condition,
            "expected": "no change" if expected_none else "change",
            **result,
            "margin": margin if expected_none else _NAN,
            "within_margin": bool(upper < margin) if expected_none and not np.isnan(upper) else None,
        })
    for record, p in zip(records, holm([r["alignment_p_value"] for r in records]), strict=True):
        record["alignment_p_holm"] = p
    return records
