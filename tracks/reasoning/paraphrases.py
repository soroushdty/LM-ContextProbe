"""Items in other words, read from a file that a person wrote or checked (#2).

The file is a table (``.csv`` in UTF-8, or ``.xlsx``) with the columns
``item_text``, the item as it is in the dataset, and ``paraphrase``. Other
columns, such as a reviewer's comments, are ignored. An item whose paraphrase is
empty, or that is not in the file, is left out of the paraphrased conditions.
``scripts/make_paraphrase_file.py`` writes a file with the items filled in.

Nothing here can tell whether a paraphrase keeps the item's meaning.

Canonical path: tracks/reasoning/paraphrases.py
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

ITEM_COLUMN = "item_text"
PARAPHRASE_COLUMN = "paraphrase"

_LOG = logging.getLogger(__name__)


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _examples(texts: list[str], limit: int = 5) -> str:
    shown = ", ".join(repr(t) for t in texts[:limit])
    return shown + (f" and {len(texts) - limit} more" if len(texts) > limit else "")


def read_paraphrases(path: str | Path) -> dict[str, str]:
    """``{item: paraphrase}`` of every row, with runs of whitespace made one space.

    Raises:
        FileNotFoundError: If there is no such file.
        ValueError: If a column is missing, an item is listed twice, or a
            paraphrase is the item itself.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Paraphrase file not found: {path}")
    # An item can be the text "None" or "NA", so only empty cells count as empty.
    options = {"dtype": str, "keep_default_na": False}
    if path.suffix.lower() == ".xlsx":
        table = pd.read_excel(path, **options)
    else:
        try:
            table = pd.read_csv(path, encoding="utf-8-sig", **options)
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path} is not in UTF-8. In Excel, save it as 'CSV UTF-8'.") from exc
    missing = [c for c in (ITEM_COLUMN, PARAPHRASE_COLUMN) if c not in table.columns]
    if missing:
        raise ValueError(f"{path} has no column {' or '.join(map(repr, missing))}.")

    table = table.fillna("")
    items = table[ITEM_COLUMN].map(_one_line)
    texts = table[PARAPHRASE_COLUMN].map(_one_line)
    if (orphans := texts[(items == "") & (texts != "")]).size:
        raise ValueError(f"{path} has paraphrases without an item: {_examples(orphans.tolist())}.")
    items, texts = items[items != ""], texts[items != ""]
    if (twice := items[items.duplicated()].unique().tolist()):
        raise ValueError(f"{path} lists items more than once: {_examples(twice)}.")
    if (same := items[items.str.casefold() == texts.str.casefold()].tolist()):
        raise ValueError(
            f"{path} has paraphrases that are the item itself: {_examples(same)}. "
            "Leave the paraphrase empty to leave an item out."
        )
    return dict(zip(items, texts, strict=True))


def paraphrases_for(path: str | Path, item_texts: Iterable[str]) -> dict[str, str]:
    """``{item_text: paraphrase}`` for a dataset's items, "" for those without one.

    Raises:
        FileNotFoundError, ValueError: As :func:`read_paraphrases`, and if no
            item has a paraphrase.
    """
    listed = read_paraphrases(path)
    items = list(dict.fromkeys(map(str, item_texts)))
    found = {item: listed.get(_one_line(item), "") for item in items}
    without = [item for item, text in found.items() if not text]
    if len(without) == len(items):
        raise ValueError(f"{path} has no paraphrase for any item of the dataset.")
    if without:
        _LOG.warning(
            f"{len(without)} of {len(items)} items have no paraphrase and are left out of the "
            f"paraphrased conditions: {_examples(without)}"
        )
    unknown = sorted(set(listed) - set(map(_one_line, items)))
    if unknown:
        _LOG.warning(
            f"{len(unknown)} item(s) in {path} are not in the dataset: {_examples(unknown)}"
        )
    texts = pd.Series([text for text in found.values() if text])
    if (shared := texts[texts.duplicated()].unique().tolist()):
        _LOG.warning(f"Different items have the same paraphrase: {_examples(shared)}")
    return found
