"""Scorers for Track 2 (adaptation): learn from a fold's examples, score new ones.

A scorer is fitted once per fold on that fold's training examples and then
scores the held-out patients' examples. Scores are probabilities in [0, 1],
one column per output dimension, as in Track 3.

Available scorers (``scorer.name`` in the config):

- ``item_mean``: a baseline that needs no model. It scores an item with the
  mean training label of that item, separately with and without context, and
  ignores what the context says. It therefore shifts with context in the
  same way for every patient: a non-specific model, whose
  ``context_specificity`` should be null. Also used to test the pipeline.
- ``fine_tune``: fine-tunes a language model with a classification head
  (LoRA or full); see :mod:`tracks.adaptation.fine_tune`.

Canonical path: tracks/adaptation/scorers.py
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from tracks.adaptation.examples import Examples
from tracks.adaptation.fine_tune import FineTuneScorer


class Scorer(Protocol):
    """What the runner needs from a scorer."""

    name: str

    def fit(self, train: Examples) -> None:
        """Learn from one fold's training examples."""
        ...

    def predict(self, examples: Examples) -> np.ndarray:
        """Return an ``(n, C)`` array of probabilities, one row per example."""
        ...


class ItemMeanScorer:
    """Mean training label per (item, with or without context); see the module docstring."""

    name = "item_mean"

    def __init__(self) -> None:
        self._means: dict[tuple[str, bool], np.ndarray] = {}
        self._fallback: dict[bool, np.ndarray] = {}
        self._overall: np.ndarray | None = None

    def fit(self, train: Examples) -> None:
        if len(train) == 0:
            raise ValueError("No training examples.")
        has_context = train.contexts.astype(str) != ""
        items = train.item_texts.astype(str)
        self._overall = train.labels.mean(axis=0)
        self._fallback = {
            flag: train.labels[has_context == flag].mean(axis=0)
            for flag in (False, True)
            if np.any(has_context == flag)
        }
        self._means = {}
        for key in set(zip(items.tolist(), has_context.tolist())):
            mask = (items == key[0]) & (has_context == key[1])
            self._means[key] = train.labels[mask].mean(axis=0)

    def predict(self, examples: Examples) -> np.ndarray:
        if self._overall is None:
            raise RuntimeError("fit() must be called before predict().")
        out = np.empty((len(examples), self._overall.size))
        for i, (item, context) in enumerate(
            zip(examples.item_texts.astype(str), examples.contexts.astype(str))
        ):
            flag = context != ""
            out[i] = self._means.get(
                (item, flag), self._fallback.get(flag, self._overall)
            )
        return out


SCORERS: dict[str, type] = {"item_mean": ItemMeanScorer, "fine_tune": FineTuneScorer}


def make_scorer(scorer_cfg: dict[str, Any], seed: int = 0) -> Scorer:
    """Build the scorer named in ``scorer_cfg["name"]``; ``seed`` seeds its training."""
    name = scorer_cfg.get("name")
    if name not in SCORERS:
        raise ValueError(
            f"Unknown scorer {name!r}. Available: {', '.join(sorted(SCORERS))}."
        )
    if name == "fine_tune":
        return FineTuneScorer(scorer_cfg, seed=seed)
    return SCORERS[name]()


def scorer_label(scorer_cfg: dict[str, Any]) -> str:
    """What the score files' ``model_id`` column names: the base model, or the scorer."""
    return str(scorer_cfg.get("model") or scorer_cfg["name"])
