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

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from adapters.paired_context.endpoint_data import load_endpoint_data  # noqa: E402
from shared.endpoints import PROTOCOL_VERSION  # noqa: E402
from shared.evaluation.dataset_comparison import (  # noqa: E402
    ENDPOINTS,
    compare_datasets,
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
