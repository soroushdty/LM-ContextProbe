"""Fit, score and analyse Track 2's folds.

Used by the runner for the main run and by the learning curve for runs on
subsets of each fold's training patients.

Canonical path: tracks/adaptation/pipeline.py
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from adapters.paired_context.reasoning_adapter import AdaptationDataset
from shared.evaluation.hypothesis_analyzer import HypothesisAnalyzer
from tracks.adaptation.examples import CONDITIONS, Fold
from tracks.adaptation.scorers import make_scorer


def score_folds(
    cfg: dict[str, Any],
    data: AdaptationDataset,
    folds: list[Fold],
    run_folder: Path | None = None,
    train_patients: Mapping[int, set[str]] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, list[dict[str, Any]]]:
    """Fit one scorer per fold and score its held-out rows.

    With ``train_patients``, fold *k* learns only from the examples of
    ``train_patients[k]`` (a subset of its training patients).

    Fold *k*'s scorer is seeded with ``global_seed + k``. A scorer that can
    save its weights (LoRA adapters) saves them under
    ``run_folder/adapters/fold_<k>``.

    Returns:
        ``{condition: (N, C) scores}`` aligned with the paired dataset, each
        row's fold index, and one record per fold for the run manifest.
    """
    n, c = data.paired.survey_consensus.shape
    scores = {cond: np.full((n, c), np.nan) for cond in CONDITIONS}
    fold_of_row = np.full(n, -1, dtype=int)
    records: list[dict[str, Any]] = []
    for fold in folds:
        train = fold.train
        if train_patients is not None:
            train = train.of_patients(train_patients[fold.index])
        logging.info(
            f"Fold {fold.index}: held out {fold.held_out.tolist()}, "
            f"{len(train)} training examples, "
            f"{len(fold.evaluation.condition('context_free'))} rows to score"
        )
        scorer = make_scorer(cfg["scorer"], seed=int(cfg["global_seed"]) + fold.index)
        scorer.fit(train)
        for cond in CONDITIONS:
            examples = fold.evaluation.condition(cond)
            scores[cond][examples.rows] = scorer.predict(examples)
        fold_of_row[fold.evaluation.rows] = fold.index
        record: dict[str, Any] = {
            "fold": fold.index,
            "held_out": fold.held_out.tolist(),
            "n_training_patients": len(set(train.patient_ids.astype(str).tolist())),
            "n_training_examples": len(train),
        }
        if hasattr(scorer, "describe"):
            record["scorer"] = scorer.describe()
        if getattr(scorer, "train_losses", None):
            record["train_losses"] = list(scorer.train_losses)
        if run_folder is not None and hasattr(scorer, "save"):
            saved = scorer.save(run_folder / "adapters" / f"fold_{fold.index}")
            if saved is not None:
                record["adapter_path"] = str(saved.relative_to(run_folder))
        if hasattr(scorer, "close"):
            scorer.close()
        records.append(record)
    if np.any(fold_of_row < 0):
        raise RuntimeError("Some paired rows were not held out by any fold.")
    return scores, fold_of_row, records


def compute_endpoints(
    cfg: dict[str, Any], data: AdaptationDataset, scores: dict[str, np.ndarray]
) -> dict[str, dict[str, Any]]:
    """Track 3's endpoint analysis on the cross-fitted scores."""

    class _Subset:
        def __init__(self, pids: np.ndarray, cats: list[str]) -> None:
            self.patient_ids = pids
            self.category_names = cats

    paired = data.paired
    analyzer = HypothesisAnalyzer(
        _Subset(paired.patient_ids, list(paired.canonical_category_names)), cfg
    )
    cf = scores["context_free"]
    cc = scores["correct_context"]
    sc = scores["shuffled_context"]
    delta = paired.delta_physician
    return {
        "context_sensitivity": analyzer.compute_h1(cf, cc, sc),
        "directional_alignment": analyzer.compute_h2(cf, cc, delta, sc),
        "class_correspondence": analyzer.compute_h3(cf, cc, delta),
        "context_specificity": analyzer.compute_h4(cf, cc, sc, delta),
    }
