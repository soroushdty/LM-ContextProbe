"""Training and evaluation examples for Track 2 (adaptation).

A fold's model learns from training-fold patients only:

- context-free examples: the training sheet's consensus labels (item alone);
- correct-context examples: the paired rows' correct-context consensus labels,
  with the patient's own context.

It is evaluated on the held-out patients' paired rows under Track 3's three
conditions: item alone, item with the patient's own context, and item with
the context of the patient's context-swap partner, who is held out in the
same fold (``shared.cv.context_swap``).

Canonical path: tracks/adaptation/examples.py
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from adapters.paired_context.reasoning_adapter import AdaptationDataset
from shared.cv.patient_splits import Splits

CONDITIONS: tuple[str, ...] = ("context_free", "correct_context", "shuffled_context")

ContextFn = Callable[[str, str], str]
"""``(patient_id, item_text) -> context text`` for that patient."""


class LeakageError(RuntimeError):
    """Raised when a held-out patient reaches a fold's training examples."""


@dataclass(frozen=True)
class Examples:
    """Model inputs, one per row; ``context`` is ``""`` for the item alone.

    ``context_patient_ids`` is the patient whose context was given (``""``
    with no context). ``rows`` indexes the paired dataset (evaluation
    examples only). ``labels`` are the reference consensus labels.
    """

    patient_ids: np.ndarray
    item_texts: np.ndarray
    conditions: np.ndarray
    contexts: np.ndarray
    context_patient_ids: np.ndarray
    labels: np.ndarray
    rows: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.patient_ids)

    def condition(self, name: str) -> Examples:
        """The examples of one condition, in the same order."""
        return self._select(self.conditions == name)

    def of_patients(self, patients: set[str]) -> Examples:
        """The examples of ``patients`` only, in the same order."""
        return self._select(np.isin(self.patient_ids.astype(str), sorted(patients)))

    def _select(self, mask: np.ndarray) -> Examples:
        return Examples(
            patient_ids=self.patient_ids[mask],
            item_texts=self.item_texts[mask],
            conditions=self.conditions[mask],
            contexts=self.contexts[mask],
            context_patient_ids=self.context_patient_ids[mask],
            labels=self.labels[mask],
            rows=None if self.rows is None else self.rows[mask],
        )


@dataclass(frozen=True)
class Fold:
    """One cross-validation fold: its held-out patients and its examples."""

    index: int
    held_out: np.ndarray
    train: Examples
    evaluation: Examples


def _examples(parts: list[dict[str, Any]], n_classes: int) -> Examples:
    def cat(key: str, dtype: Any = object) -> np.ndarray:
        arrays = [np.asarray(p[key], dtype=dtype) for p in parts]
        return np.concatenate(arrays) if arrays else np.empty(0, dtype=dtype)

    labels = (
        np.vstack([p["labels"] for p in parts]) if parts else np.empty((0, n_classes))
    )
    rows = [p["rows"] for p in parts if p.get("rows") is not None]
    return Examples(
        patient_ids=cat("patient_ids"),
        item_texts=cat("item_texts"),
        conditions=cat("conditions"),
        contexts=cat("contexts"),
        context_patient_ids=cat("context_patient_ids"),
        labels=labels.astype(float),
        rows=np.concatenate(rows).astype(int) if rows else None,
    )


def training_examples(
    data: AdaptationDataset, patients: set[str], context_of: ContextFn
) -> Examples:
    """Training examples from ``patients`` only (see the module docstring)."""
    free = data.context_free_training
    paired = data.paired
    n_classes = paired.survey_consensus.shape[1]

    free_pids = free.patient_ids.astype(str)
    keep_free = np.isin(free_pids, list(patients))
    paired_pids = paired.patient_ids.astype(str)
    keep_cc = np.isin(paired_pids, list(patients))

    cc_pids = paired_pids[keep_cc]
    cc_items = paired.item_texts[keep_cc].astype(str)
    n_free = int(keep_free.sum())
    parts = [
        {
            "patient_ids": free_pids[keep_free],
            "item_texts": free.item_texts[keep_free].astype(str),
            "conditions": ["context_free"] * n_free,
            "contexts": [""] * n_free,
            "context_patient_ids": [""] * n_free,
            "labels": free.labels[keep_free],
        },
        {
            "patient_ids": cc_pids,
            "item_texts": cc_items,
            "conditions": ["correct_context"] * len(cc_pids),
            "contexts": [context_of(p, i) for p, i in zip(cc_pids, cc_items)],
            "context_patient_ids": cc_pids,
            "labels": paired.interview_consensus[keep_cc],
        },
    ]
    return _examples(parts, n_classes)


def evaluation_examples(
    data: AdaptationDataset,
    rows: np.ndarray,
    context_of: ContextFn,
    partner_of: Mapping[str, str],
) -> Examples:
    """The paired ``rows`` under the three conditions, in order ``CONDITIONS``."""
    paired = data.paired
    pids = paired.patient_ids[rows].astype(str)
    items = paired.item_texts[rows].astype(str)
    partners = np.array([partner_of[p] for p in pids], dtype=object)
    n = len(rows)
    by_condition = {
        "context_free": ([""] * n, [""] * n, paired.survey_consensus[rows]),
        "correct_context": (
            [context_of(p, i) for p, i in zip(pids, items)],
            pids,
            paired.interview_consensus[rows],
        ),
        # The reference has no label for an item under another patient's
        # context; the context-free label stands in and is not used.
        "shuffled_context": (
            [context_of(q, i) for q, i in zip(partners, items)],
            partners,
            paired.survey_consensus[rows],
        ),
    }
    parts = [
        {
            "patient_ids": pids,
            "item_texts": items,
            "conditions": [condition] * n,
            "contexts": contexts,
            "context_patient_ids": context_pids,
            "labels": labels,
            "rows": rows,
        }
        for condition, (contexts, context_pids, labels) in by_condition.items()
    ]
    return _examples(parts, paired.survey_consensus.shape[1])


def check_no_leakage(fold: Fold) -> None:
    """Raise :class:`LeakageError` if a held-out patient or context is in training."""
    held_out = set(fold.held_out.astype(str).tolist())
    leaked = held_out & set(fold.train.patient_ids.astype(str).tolist())
    leaked |= held_out & set(fold.train.context_patient_ids.astype(str).tolist())
    if leaked:
        raise LeakageError(
            f"Fold {fold.index}: held-out patient(s) {sorted(leaked)} in training examples."
        )
    outside = set(fold.evaluation.context_patient_ids.astype(str).tolist()) - held_out - {""}
    if outside:
        raise LeakageError(
            f"Fold {fold.index}: evaluation uses the context of training patient(s) "
            f"{sorted(outside)}."
        )


def build_folds(
    data: AdaptationDataset,
    splits: Splits,
    context_of: ContextFn,
    partner_of: Mapping[str, str],
) -> list[Fold]:
    """One :class:`Fold` per split of the paired rows, checked for leakage.

    ``splits`` index the paired dataset's rows. Training patients are every
    patient of the paired rows and the training sheet that the fold does not
    hold out.
    """
    paired_pids = data.paired.patient_ids.astype(str)
    everyone = set(paired_pids.tolist()) | set(
        data.context_free_training.patient_ids.astype(str).tolist()
    )
    folds = []
    for index, (_, val_rows) in enumerate(splits):
        held_out = np.unique(paired_pids[val_rows])
        fold = Fold(
            index=index,
            held_out=held_out,
            train=training_examples(data, everyone - set(held_out.tolist()), context_of),
            evaluation=evaluation_examples(data, np.asarray(val_rows), context_of, partner_of),
        )
        check_no_leakage(fold)
        folds.append(fold)
    return folds
