"""A run's score files, aligned with the dataset's reference deltas.

Every track writes the same three files, ``{condition}_scores.csv``, with a row
per (``patient_id``, ``item_text``) and a column per class key.

Canonical path: adapters/paired_context/endpoint_data.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from adapters.paired_context.column_map import PairedContextColumnMap
from adapters.paired_context.reasoning_adapter import PairedContextReasoningAdapter
from shared.evaluation.dataset_comparison import EndpointData

CONDITIONS = ("context_free", "correct_context", "shuffled_context")


def load_endpoint_data(config_path: Path, scores_dir: Path) -> EndpointData:
    """Reference deltas from the config's dataset, aligned with a run's scores.

    Args:
        config_path: A Track 2 or Track 3 config; only its ``data`` section is read.
        scores_dir: Folder with the three score files. Dataset rows without a
            score row are NaN.
    """
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    adapter = PairedContextReasoningAdapter(
        dataset_path=Path(data_cfg["dataset_path"]),
        patient_summaries_path=None,
        class_cols=list(data_cfg["classes"]),
        column_map=PairedContextColumnMap.from_config(data_cfg),
        mismatch_error=bool(data_cfg.get("mismatch_error", False)),
        class_definitions=data_cfg.get("class_definitions"),
    )
    paired = adapter.load_reasoning_dataset()
    keys = list(paired.canonical_category_names)
    index = pd.MultiIndex.from_arrays(
        [paired.patient_ids.astype(str), paired.item_texts.astype(str)],
        names=["patient_id", "item_text"],
    )
    arrays = {}
    for cond in CONDITIONS:
        path = Path(scores_dir) / f"{cond}_scores.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing score file: {path}")
        df = pd.read_csv(path, dtype={"patient_id": str, "item_text": str})
        missing = [k for k in keys if k not in df.columns]
        if missing:
            raise ValueError(f"{path} lacks class column(s) {missing}.")
        df = df.drop_duplicates(["patient_id", "item_text"]).set_index(["patient_id", "item_text"])
        arrays[cond] = df.reindex(index)[keys].to_numpy(dtype=float)
    return EndpointData(
        patient_ids=paired.patient_ids.astype(str),
        context_free=arrays["context_free"],
        correct_context=arrays["correct_context"],
        shuffled_context=arrays["shuffled_context"],
        delta_reference=paired.delta_physician,
        category_keys=keys,
    )
