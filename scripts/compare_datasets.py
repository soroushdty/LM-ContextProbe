#!/usr/bin/env python3
"""
Compare the endpoints of one model between two datasets (distribution shift, #6).

Each dataset is given as a config (for its ``data`` section: workbook, sheets,
columns, classes) and a folder with a run's three score files::

    {scores}/context_free_scores.csv
    {scores}/correct_context_scores.csv
    {scores}/shuffled_context_scores.csv

That is ``scores/<model_slug>/`` of a Track 3 run, or ``scores/`` of a Track 1
or Track 2 run. Score rows are matched to the dataset's paired rows by
(``patient_id``, ``item_text``); unmatched rows are NaN and left out as in
Track 3.

For each endpoint it reports the estimate in each dataset, the difference
B − A with a 95% CI, and a two-sided p-value
(``shared.evaluation.dataset_comparison``). The p-values are per endpoint and
not corrected across the four.

Outputs (``--out``): ``dataset_comparison.json`` and ``dataset_comparison.csv``.

Usage:
    python scripts/compare_datasets.py \\
        --config-a configs/reasoning_config.yaml --scores-a output/reasoning/run_A/scores/MODEL \\
        --config-b configs/reasoning_config_b.yaml --scores-b output/reasoning/run_B/scores/MODEL \\
        --out output/dataset_comparison/MODEL
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from adapters.paired_context.column_map import PairedContextColumnMap  # noqa: E402
from adapters.paired_context.reasoning_adapter import PairedContextReasoningAdapter  # noqa: E402
from shared.endpoints import PROTOCOL_VERSION  # noqa: E402
from shared.evaluation.dataset_comparison import (  # noqa: E402
    ENDPOINTS,
    EndpointData,
    compare_datasets,
)

CONDITIONS = ("context_free", "correct_context", "shuffled_context")


def load_endpoint_data(config_path: Path, scores_dir: Path) -> EndpointData:
    """Reference deltas from the config's dataset, aligned with a run's scores."""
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


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-a", required=True, type=Path)
    parser.add_argument("--scores-a", required=True, type=Path)
    parser.add_argument("--config-b", required=True, type=Path)
    parser.add_argument("--scores-b", required=True, type=Path)
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-permutations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    a = load_endpoint_data(args.config_a, args.scores_a)
    b = load_endpoint_data(args.config_b, args.scores_b)
    results = compare_datasets(
        a, b, n_bootstrap=args.n_bootstrap, n_permutations=args.n_permutations, seed=args.seed
    )
    meta = {
        "protocol_version": PROTOCOL_VERSION,
        "datasets": {
            args.label_a: {"config": str(args.config_a), "scores": str(args.scores_a)},
            args.label_b: {"config": str(args.config_b), "scores": str(args.scores_b)},
        },
        "difference": f"{args.label_b} - {args.label_a}",
        "n_bootstrap": args.n_bootstrap,
        "n_permutations": args.n_permutations,
        "seed": args.seed,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dataset_comparison.json").write_text(
        json.dumps({"meta": meta, "endpoints": results}, indent=2, default=_json_default),
        encoding="utf-8",
    )
    table = pd.DataFrame([{"endpoint": k, **results[k]} for k in ENDPOINTS]).rename(
        columns={"a": args.label_a, "b": args.label_b}
    )
    table.to_csv(args.out / "dataset_comparison.csv", index=False)
    with pd.option_context("display.width", 160):
        print(table.round(4).to_string(index=False))
    print(f"wrote {args.out / 'dataset_comparison.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
