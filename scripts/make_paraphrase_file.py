#!/usr/bin/env python3
"""
Write a file with the items of a Track 3 config, to fill in their paraphrases (#2).

The file has one row per distinct item, with an empty ``paraphrase`` and an empty
``comment`` column. Fill in the paraphrases, have a clinician check that each one
means the same as its item, and give the file's path in the config as
``perturbations.paraphrase_file``. An item whose paraphrase stays empty is left
out of the paraphrased conditions. The comments are for the reviewer and are not
read. See docs/data_format.md#paraphrases.

Usage:
    python scripts/make_paraphrase_file.py --config configs/reasoning_config.yaml \\
        --out paraphrases.xlsx
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tracks.reasoning.config_loader import load_config
from tracks.reasoning.dataset_loader import DatasetLoader
from tracks.reasoning.paraphrases import ITEM_COLUMN, PARAPHRASE_COLUMN


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/reasoning_config.yaml")
    parser.add_argument("--out", required=True, help="the file to write, .csv or .xlsx")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.suffix.lower() not in (".csv", ".xlsx"):
        parser.error("--out must end in .csv or .xlsx")
    if out.exists():
        parser.error(f"{out} exists already; its paraphrases would be lost")

    dataset = DatasetLoader(load_config(args.config)).load()
    items = sorted(set(map(str, dataset.item_texts)), key=str.casefold)
    table = pd.DataFrame({ITEM_COLUMN: items, PARAPHRASE_COLUMN: "", "comment": ""})
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".xlsx":
        table.to_excel(out, index=False)
    else:
        table.to_csv(out, index=False, encoding="utf-8-sig")  # so that Excel reads it as UTF-8
    print(f"wrote {len(items)} items to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
