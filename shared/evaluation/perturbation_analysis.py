"""How far perturbed contexts and paraphrased items move a model's scores (#2).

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

Paraphrased items. Here the item changes and not the context, and there are two
conditions: one without context and one with the correct patient's. Each is
compared with the standard condition that differs from it only in the wording
(``compared_with``), and both are read against the same context effect. The one
without context is no shift, so it has no alignment. For the other, the shift is
taken from the paraphrased item without context (``own_context_free``), so that
what the wording alone does is not counted as an effect of the context.

Rows. Only rows scored context-free, with the correct and with the perturbed
context. Items whose context a perturbation leaves as it was are not scored, so
each perturbation is analysed on the patients whose context it changed. Rows of
a paraphrased item with context must also be scored without.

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
_ALIGNMENT = (
    "alignment_correct", "alignment_perturbed", "alignment_difference",
    "alignment_ci_lower", "alignment_ci_upper", "alignment_p_value",
)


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
    perturbed_cf: np.ndarray | None,
    delta_reference: np.ndarray,
    alpha: float,
    **resampling: int,
) -> dict[str, Any]:
    """One perturbation, on the rows scored in all its conditions.

    ``perturbed_cf`` is what the perturbed scores shift from. None means that
    they have no context themselves and are compared with ``cf``.
    """
    used = [cf, cc, perturbed] + ([] if perturbed_cf is None else [perturbed_cf])
    keep = ~np.isnan(np.hstack(used)).any(axis=1)
    if not keep.any():
        return {
            "n_patients": 0, "n_rows": 0,
            **dict.fromkeys((
                "movement", "context_effect", "movement_ratio", "ratio_ci_lower", "ratio_ci_upper",
                *_ALIGNMENT,
            ), _NAN),
        }
    cf, cc, perturbed = cf[keep], cc[keep], perturbed[keep]
    pids = patient_ids[keep]
    patients, cluster = np.unique(pids, return_inverse=True)
    moved, effect = np.abs(perturbed - (cf if perturbed_cf is None else cc)), np.abs(cc - cf)
    ratio, lo, hi = movement_ratio(
        np.bincount(cluster, weights=moved.sum(axis=1)),
        np.bincount(cluster, weights=effect.sum(axis=1)),
        alpha,
    )

    result = {
        "n_patients": len(patients),
        "n_rows": len(pids),
        "movement": float(moved.mean()),
        "context_effect": float(effect.mean()),
        "movement_ratio": ratio,
        "ratio_ci_lower": lo,
        "ratio_ci_upper": hi,
        **dict.fromkeys(_ALIGNMENT, _NAN),
    }
    if perturbed_cf is None:
        return result

    # Two runs that differ only in their input. Alignment does not use the
    # shuffled scores; the context-free ones stand in so that every row counts.
    def run(free: np.ndarray, scores: np.ndarray) -> EndpointData:
        return EndpointData(
            patient_ids=pids, context_free=free, correct_context=scores, shuffled_context=free,
            delta_reference=delta_reference[keep],
        )

    compared = compare_runs(
        {"correct": run(cf, cc), "perturbed": run(perturbed_cf[keep], perturbed)},
        alpha=alpha, **resampling,
    )
    name = "directional_alignment"
    rate = {r["run"]: r["estimate"] for r in compared["estimates"] if r["endpoint"] == name}
    diff = next(r for r in compared["differences"] if r["endpoint"] == name)
    return result | dict(zip(_ALIGNMENT, (
        rate["correct"], rate["perturbed"], diff["difference"],
        diff["ci_lower"], diff["ci_upper"], diff["p_value"],
    ), strict=True))


def analyze_perturbations(
    patient_ids: np.ndarray,
    context_free: np.ndarray,
    correct_context: np.ndarray,
    perturbed: Mapping[str, np.ndarray],
    delta_reference: np.ndarray,
    *,
    no_change_expected: Collection[str] = (),
    own_context_free: Mapping[str, str] | None = None,
    margin: float = DEFAULT_MARGIN,
    n_bootstrap: int = 1000,
    n_permutations: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare every perturbed condition with the standard one it was made from.

    Args:
        context_free, correct_context, delta_reference: ``(N, C)`` arrays.
        perturbed: ``{condition: (N, C) scores}``, NaN where not scored.
        no_change_expected: The conditions that should leave the scores as they
            are; only these get a ``within_margin``.
        own_context_free: ``{condition: context-free condition}`` for conditions
            that change the item. Both are keys of ``perturbed``. The second is
            compared with ``context_free``; every other condition is compared
            with ``correct_context``.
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
    own = dict(own_context_free or {})
    records = []
    for condition, scores in perturbed.items():
        without_context = condition in own.values()
        if without_context:
            perturbed_cf = None
        elif condition in own:
            perturbed_cf = np.asarray(perturbed[own[condition]], dtype=float)
        else:
            perturbed_cf = cf
        result = _analyze_one(
            pids, cf, cc, np.asarray(scores, dtype=float), perturbed_cf, reference, alpha,
            n_bootstrap=n_bootstrap, n_permutations=n_permutations, seed=seed,
        )
        expected_none = condition in no_change_expected
        upper = result["ratio_ci_upper"]
        records.append({
            "condition": condition,
            "compared_with": "context_free" if without_context else "correct_context",
            "expected": "no change" if expected_none else "change",
            **result,
            "margin": margin if expected_none else _NAN,
            "within_margin": bool(upper < margin) if expected_none and not np.isnan(upper) else None,
        })
    for record, p in zip(records, holm([r["alignment_p_value"] for r in records]), strict=True):
        record["alignment_p_holm"] = p
    return records
