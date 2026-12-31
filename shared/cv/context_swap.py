"""Patient groups for the shuffled-context condition of a trained model.

A model trained on some patients' contexts must not have seen the context it
is given in the shuffled condition: if it had seen the partner's context but
not the patient's own, the two conditions would differ in familiarity as well
as in content, and ``context_specificity`` would be biased (Track 1 found this
in simulation; see ``docs/methodology.md``).

Patients are therefore dealt into small groups, each patient takes the next
group member's context, and cross-validation holds out whole groups
(:func:`group_splits`). Every held-out patient's shuffled context then
belongs to another held-out patient.

Every track that pairs patients uses :func:`context_swap_groups`, so the same
patients and seed give each patient the same shuffled context in every track.

Canonical path: shared/cv/context_swap.py
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from shared.cv.patient_splits import CVScheme, Splits, patient_splits

_WHOLE_NUMBER = re.compile(r"(\d+)(?:\.0+)?")


def _order_key(patient: Any) -> tuple[str, str]:
    """Sort key that does not depend on how a patient ID is stored.

    Tracks hold the same ID as ``7``, ``7.0``, ``"7"`` or ``"07"``. All four
    sort as the text ``"7"``.
    """
    text = str(patient)
    number = _WHOLE_NUMBER.fullmatch(text)
    return (str(int(number.group(1))) if number else text, text)


def context_swap_groups(patient_ids: Any, seed: int) -> list[list[Any]]:
    """Deal patients into groups of two (one group of three if the count is odd).

    The grouping depends only on the set of patients and the seed, not on row
    order or on whether IDs are stored as numbers or text.

    Args:
        patient_ids: Patients to group; duplicates are ignored.
        seed: Seed for the shuffle (``shuffled_context_seed``).

    Returns:
        Groups of patient IDs, in shuffled order. Empty with fewer than two
        patients.
    """
    pool = sorted(np.unique(np.asarray(patient_ids)).tolist(), key=_order_key)
    if len(pool) < 2:
        return []
    order = [pool[i] for i in np.random.default_rng(seed).permutation(len(pool))]
    n_even = len(order) - len(order) % 2
    groups = [order[i:i + 2] for i in range(0, n_even, 2)]
    if len(order) % 2:
        groups[-1].append(order[-1])
    return groups


def context_swap_partners(groups: list[list[Any]]) -> dict[Any, Any]:
    """Map each patient to the patient whose context it is given.

    Within a group each patient takes the next member's context and the last
    takes the first's, so no patient is given its own.
    """
    return {
        patient: group[(i + 1) % len(group)]
        for group in groups
        for i, patient in enumerate(group)
    }


def group_splits(
    patient_ids: np.ndarray, groups: list[list[Any]], cv: CVScheme | None = None
) -> Splits:
    """Cross-validation splits that hold out whole context-swap groups.

    ``cv`` is applied to the groups as if each were one patient: ``lopo``
    leaves one group out per fold, ``group_kfold`` deals the groups into
    ``n_splits`` folds.

    Raises:
        ValueError: If a patient in ``patient_ids`` is in no group.
    """
    patient_ids = np.asarray(patient_ids)
    group_of = {patient: g for g, group in enumerate(groups) for patient in group}
    missing = sorted({p for p in patient_ids.tolist() if p not in group_of})
    if missing:
        raise ValueError(f"Patients in no context-swap group: {missing}")
    group_ids = np.array([group_of[p] for p in patient_ids.tolist()])
    return patient_splits(group_ids, cv)
