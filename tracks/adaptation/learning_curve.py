"""Learning curve for Track 2 (adaptation).

How does alignment with the physicians grow with the number of patients the
model learned from? This is the analogue of gaining expertise from cases.

For each requested size *m*, every fold's scorer is trained on *m* of that
fold's training patients (all their examples) and scores the same held-out
patients as the main run. The endpoints are then computed on the cross-fitted
scores, as in the main run. Each fold draws its patients in a random order
(seeded per repeat and fold) and takes the first *m*, so the sets are nested:
a larger size adds patients to a smaller one. ``repeats`` draws new orders.

Config::

    learning_curve:
      n_patients: [2, 4, 8]   # training patients per fold; omit the block to skip
      repeats: 1              # new random patient orders
      seed: null              # null: global_seed

Sizes larger than the smallest fold's number of training patients are
dropped with a warning. The main run, with all training patients, is the
curve's last point.

Canonical path: tracks/adaptation/learning_curve.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adapters.paired_context.reasoning_adapter import AdaptationDataset
from tracks.adaptation.examples import Fold
from tracks.adaptation.pipeline import compute_endpoints, score_folds

# (column, endpoint, field) for the summary table, in output order.
SUMMARY_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("sensitivity_difference", "context_sensitivity", "mean_abs_delta_difference"),
    ("sensitivity_difference_ci_lower", "context_sensitivity", "ci_lower_difference"),
    ("sensitivity_difference_ci_upper", "context_sensitivity", "ci_upper_difference"),
    ("sensitivity_p", "context_sensitivity", "p_value"),
    ("sign_agreement_rate", "directional_alignment", "sign_agreement_rate"),
    ("sign_agreement_ci_lower", "directional_alignment", "ci_lower_sign_agree"),
    ("sign_agreement_ci_upper", "directional_alignment", "ci_upper_sign_agree"),
    ("sign_agreement_null", "directional_alignment", "null_sign_agreement_rate"),
    ("alignment_p", "directional_alignment", "p_value"),
    ("class_correspondence_r", "class_correspondence", "pearson_r"),
    ("class_correspondence_p", "class_correspondence", "p_value"),
    ("specificity_difference", "context_specificity", "sign_agreement_difference"),
    ("specificity_ci_lower", "context_specificity", "ci_lower"),
    ("specificity_ci_upper", "context_specificity", "ci_upper"),
    ("specificity_p", "context_specificity", "p_value"),
)


def validate_learning_curve(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Check ``cfg["learning_curve"]`` and fill defaults; ``None`` when absent.

    Raises:
        ValueError: On an invalid setting.
    """
    block = cfg.get("learning_curve")
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ValueError("learning_curve must be a mapping.")
    unknown = set(block) - {"n_patients", "repeats", "seed"}
    if unknown:
        raise ValueError(f"Unknown learning_curve setting(s): {sorted(unknown)}")
    sizes = block.get("n_patients")
    if (
        not isinstance(sizes, list)
        or not sizes
        or any(isinstance(m, bool) or not isinstance(m, int) or m < 1 for m in sizes)
    ):
        raise ValueError(
            f"learning_curve.n_patients must be a non-empty list of positive integers, got {sizes!r}."
        )
    repeats = block.get("repeats", 1)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"learning_curve.repeats must be a positive integer, got {repeats!r}.")
    seed = block.get("seed")
    if seed is None:
        seed = cfg.get("global_seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"learning_curve.seed must be an integer, got {seed!r}.")
    return {"n_patients": sorted(set(sizes)), "repeats": repeats, "seed": seed}


def training_patients(fold: Fold) -> list[str]:
    """A fold's training patients, sorted."""
    return sorted(set(fold.train.patient_ids.astype(str).tolist()))


def patient_order(fold: Fold, seed: int, repeat: int) -> list[str]:
    """The fold's training patients in the random order for ``repeat``."""
    rng = np.random.default_rng([seed, repeat, fold.index])
    return [str(p) for p in rng.permutation(training_patients(fold))]


def summarize(endpoints: dict[str, dict[str, Any]]) -> dict[str, float]:
    """One row of :data:`SUMMARY_FIELDS` from an endpoint result."""
    row = {}
    for column, endpoint, field in SUMMARY_FIELDS:
        value = endpoints.get(endpoint, {}).get(field)
        row[column] = float(value) if value is not None else np.nan
    return row


def run_learning_curve(
    cfg: dict[str, Any],
    data: AdaptationDataset,
    folds: list[Fold],
    curve: dict[str, Any],
    full_endpoints: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Train on subsets of each fold's training patients and summarize the endpoints.

    Returns one row per (repeat, size), plus a row for the main run
    (``full`` true) when ``full_endpoints`` is given.
    """
    available = min(len(training_patients(f)) for f in folds)
    sizes = [m for m in curve["n_patients"] if m <= available]
    dropped = sorted(set(curve["n_patients"]) - set(sizes))
    if dropped:
        logging.warning(
            f"Learning curve: dropped size(s) {dropped}; the smallest fold has "
            f"{available} training patients."
        )
    rows = []
    for repeat in range(curve["repeats"]):
        orders = {f.index: patient_order(f, curve["seed"], repeat) for f in folds}
        for m in sizes:
            logging.info(f"Learning curve: repeat {repeat}, {m} training patients per fold")
            subsets = {k: set(order[:m]) for k, order in orders.items()}
            scores, _, records = score_folds(cfg, data, folds, train_patients=subsets)
            rows.append({
                "repeat": repeat,
                "n_training_patients": m,
                "full": False,
                "mean_training_examples": float(np.mean([r["n_training_examples"] for r in records])),
                **summarize(compute_endpoints(cfg, data, scores)),
            })
    if full_endpoints is not None:
        rows.append({
            "repeat": np.nan,
            "n_training_patients": float(np.mean([len(training_patients(f)) for f in folds])),
            "full": True,
            "mean_training_examples": float(np.mean([len(f.train) for f in folds])),
            **summarize(full_endpoints),
        })
    return pd.DataFrame(rows)


# Figure: the reference palette's first categorical slot on a white surface,
# text and grid in recessive grays (one series per panel, so no legend).
_SERIES = "#257de0"
_TEXT = "#191919"
_TEXT_2 = "#666666"
_GRID = "#e5e5e5"

_PANELS = (
    ("Context sensitivity\n(mean |Δ| correct − shuffled)", "sensitivity_difference",
     "sensitivity_difference_ci_lower", "sensitivity_difference_ci_upper", 0.0),
    ("Directional alignment\n(sign-agreement rate)", "sign_agreement_rate",
     "sign_agreement_ci_lower", "sign_agreement_ci_upper", "sign_agreement_null"),
    ("Class correspondence\n(Pearson r)", "class_correspondence_r", None, None, 0.0),
    ("Context specificity\n(sign agreement, correct − shuffled)", "specificity_difference",
     "specificity_ci_lower", "specificity_ci_upper", 0.0),
)


def plot_learning_curve(df: pd.DataFrame, path: Path, title: str = "") -> Path:
    """Four small multiples: each endpoint's estimate and 95% CI against training patients.

    Dashed gray lines mark the null value (the permutation null mean for the
    sign-agreement rate). The main run's point is labelled "all".
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Spread the repeats of a size sideways so their intervals do not overlap.
    sizes = np.unique(df["n_training_patients"])
    gap = np.min(np.diff(sizes)) if sizes.size > 1 else 1.0
    repeat = df["repeat"].fillna(0)
    n_repeats = int(repeat.max()) + 1
    x = df["n_training_patients"] + (repeat - (n_repeats - 1) / 2) * 0.12 * gap / max(n_repeats - 1, 1)
    x = x.where(~df["full"], df["n_training_patients"])

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharex=True)
    for ax, (label, col, lo, hi, null) in zip(axes, _PANELS):
        by_size = df.groupby("n_training_patients", sort=True)[col].mean()
        ax.plot(by_size.index, by_size.values, color=_SERIES, linewidth=2, zorder=2)
        yerr = None
        if lo and hi:
            yerr = np.vstack([df[col] - df[lo], df[hi] - df[col]]).clip(min=0)
        ax.errorbar(
            x, df[col], yerr=yerr, fmt="o", markersize=8,
            color=_SERIES, ecolor=_SERIES, elinewidth=1.5, capsize=0,
            markeredgecolor="white", markeredgewidth=2, zorder=3,
        )
        null_value = df[null].mean() if isinstance(null, str) else null
        if null_value is not None and np.isfinite(null_value):
            ax.axhline(null_value, color=_TEXT_2, linewidth=1, linestyle="--", zorder=1)
        for _, row in df[df["full"]].iterrows():
            ax.annotate("all", (row["n_training_patients"], row[col]), xytext=(6, 6),
                        textcoords="offset points", color=_TEXT_2, fontsize=9)
        ax.set_title(label, color=_TEXT, fontsize=10)
        ax.set_xlabel("training patients per fold", color=_TEXT_2)
        ax.grid(True, color=_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=_TEXT_2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_GRID)
    if title:
        fig.suptitle(title, color=_TEXT, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
