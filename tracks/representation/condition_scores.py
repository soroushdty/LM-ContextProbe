"""Track 1's scores in the format of Tracks 2 and 3.

One file per condition, one row per (patient, item) of the paired sheets::

    scores/context_free_scores.csv
    scores/correct_context_scores.csv
    scores/shuffled_context_scores.csv

The context-free scores are the fold-pure Stage 1 predictions. The other two
come from the leave-pair-out Stage 2 heads, which saw neither the patient's own
context nor its partner's, so all three are what ``context_specificity`` is
computed from. The correct-context scores are therefore not the fold-pure
Stage 2 predictions behind Track 1's other endpoints.

Track 1 scores standardized item texts, but the files give the texts of the
workbook, so rows match those of the other tracks. If several workbook items
of a patient were standardized to one, each gets that row's scores. (If their
ratings differ, preprocessing has already dropped them.)

Canonical path: tracks/representation/condition_scores.py
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shared.adapters.base import RepresentationDataset

logger = logging.getLogger(__name__)

# Condition -> key of its predictions in the training pipeline's result.
_PREDICTIONS = {
    "context_free": "test_probs_cf_fold_pure",
    "correct_context": "test_probs_ca_leave_pair_out",
    "shuffled_context": "test_probs_shuffled_leave_pair_out",
}


def _class_keys(dataset: RepresentationDataset) -> list[str]:
    """The canonical key of each output dimension (its own name if it has none)."""
    label_space = (dataset.metadata or {}).get("label_space") or {}
    key_of = {display: key for key, display in label_space.items()}
    return [key_of.get(name, name) for name in dataset.output_dimensions]


def write_condition_scores(
    scores_dir: Path, dataset: RepresentationDataset, result: dict[str, Any], model_id: str
) -> dict[str, Path]:
    """Write the three score files.

    Rows a condition has no prediction for (for example a patient without a
    context record) are written with empty scores.

    Returns:
        ``{condition: path}``. Empty, with nothing written, when the run has no
        shuffled-context predictions or the dataset has no item texts.
    """
    predictions = {cond: result.get(key) for cond, key in _PREDICTIONS.items()}
    missing = [cond for cond, values in predictions.items() if values is None]
    if missing or dataset.item_strings_test is None:
        logger.info(
            "Condition score files not written: %s.",
            f"no predictions for {', '.join(missing)}" if missing else "no item texts",
        )
        return {}

    sources = dataset.item_source_texts_test
    if sources is None:
        sources = [(item,) for item in dataset.item_strings_test]
    row_items = [(row, text) for row, texts in enumerate(sources) for text in texts]
    rows = np.array([row for row, _ in row_items], dtype=int)

    pids = np.asarray(dataset.patient_ids_test).astype(str)
    # The pipeline holds patient IDs as integers; give the partner's ID as the
    # dataset writes it.
    id_text = {int(float(pid)): pid for pid in pids}
    donors = [id_text.get(int(donor), "") for donor in result["shuffled_context_donors"]]

    scores_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S") + "Z"
    paths: dict[str, Path] = {}
    for cond, values in predictions.items():
        df = pd.DataFrame(np.asarray(values)[rows], columns=_class_keys(dataset))
        df.insert(0, "item_text", [text for _, text in row_items])
        df.insert(0, "patient_id", pids[rows])
        df["model_id"] = model_id
        df["timestamp"] = timestamp
        if cond == "shuffled_context":
            df["context_patient_id"] = [donors[row] for row in rows]
        paths[cond] = scores_dir / f"{cond}_scores.csv"
        df.to_csv(paths[cond], index=False)
    logger.info("Condition scores written to %s (%d rows each).", scores_dir, len(rows))
    return paths
