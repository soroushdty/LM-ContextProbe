"""Track 2 (adaptation) runner.

Entry point::

    python main.py --track adaptation -- [--config PATH] [--scorer NAME]

Steps:

1. Create a timestamped run folder and configure logging.
2. Load and validate the config; load the paired dataset and the training sheet.
3. Deal patients into context-swap pairs and split the pairs into folds
   (``shared.cv.context_swap``).
4. For each fold, fit the scorer on training-fold patients and score the
   held-out patients under the three conditions. Every paired row is scored
   by the one fold that held its patient out.
5. Write the scores in Track 3's format and compute the endpoints with
   Track 3's analysis (``shared.evaluation.hypothesis_analyzer``).
6. Write the manifests.

Canonical path: tracks/adaptation/runner.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from adapters.paired_context.column_map import PairedContextColumnMap
from adapters.paired_context.reasoning_adapter import (
    AdaptationDataset,
    PairedContextReasoningAdapter,
)
from shared.cv import (
    context_swap_groups,
    context_swap_partners,
    group_splits,
    resolve_cv,
)
from shared.evaluation.hypothesis_analyzer import HypothesisAnalyzer
from tracks.adaptation.examples import CONDITIONS, Fold, build_folds
from tracks.adaptation.fine_tune import validate_fine_tune_config
from tracks.adaptation.scorers import SCORERS, make_scorer, scorer_label
from tracks.reasoning.config_loader import (
    REQUIRED_DATA_KEYS,
    ConfigError,
    validate_label_space_config,
)
from tracks.reasoning.context_builder import ContextBuilder
from tracks.reasoning.run_reasoning import _create_run_folder, _setup_logging

_DEFAULT_CONFIG_PATH = "configs/adaptation_config.yaml"
_DEFAULT_OUTPUT_DIR = "output/adaptation"

_DEFAULTS: dict[str, Any] = {
    "global_seed": 42,
    "shuffled_context_seed": 123,
    "bootstrap_seed": 42,
    "permutation_seed": 42,
    "n_bootstrap_resamples": 1000,
    "n_permutations": 10_000,
    "skip_label_leakage_check": False,
    "output_dir": _DEFAULT_OUTPUT_DIR,
}

# Endpoint name -> the analyzer method's legacy number, in report order.
_ENDPOINT_KEYS = {
    "context_sensitivity": "h1",
    "directional_alignment": "h2",
    "class_correspondence": "h3",
    "context_specificity": "h4",
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Track 2 (adaptation).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --track adaptation\n"
            "  python main.py --track adaptation -- --config configs/adaptation_config.yaml\n"
            "  python main.py --track adaptation -- --scorer item_mean\n"
        ),
    )
    parser.add_argument(
        "--config",
        default=_DEFAULT_CONFIG_PATH,
        metavar="PATH",
        help=f"Path to the adaptation config (default: {_DEFAULT_CONFIG_PATH!r})",
    )
    parser.add_argument(
        "--scorer",
        default=None,
        choices=sorted(SCORERS),
        help="Override scorer.name in the config.",
    )
    return parser.parse_args(argv)


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate an adaptation config in place and fill in defaults.

    Raises:
        ConfigError: On a missing or invalid setting.
    """
    for key, value in _DEFAULTS.items():
        cfg.setdefault(key, value)

    scorer = cfg.get("scorer")
    if not isinstance(scorer, dict) or "name" not in scorer:
        raise ConfigError("'scorer' must be a mapping with a 'name'.")
    if scorer["name"] not in SCORERS:
        raise ConfigError(
            f"Unknown scorer {scorer['name']!r}. Available: {', '.join(sorted(SCORERS))}."
        )
    if scorer["name"] == "fine_tune":
        try:
            cfg["scorer"] = validate_fine_tune_config(scorer)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc

    data = cfg.get("data")
    if not isinstance(data, dict):
        raise ConfigError("The 'data' configuration key must be a mapping.")
    missing = [k for k in REQUIRED_DATA_KEYS if k not in data]
    if missing:
        raise ConfigError(
            f"Missing required 'data' configuration parameter(s): {', '.join(missing)}"
        )
    validate_label_space_config(data)

    if "inner" in (cfg.get("cv") or {}):
        raise ConfigError("Track 2 has no inner cross-validation loop; remove cv.inner.")
    try:
        resolve_cv(cfg, "outer")
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return cfg


def load_data(cfg: dict[str, Any]) -> tuple[AdaptationDataset, PairedContextReasoningAdapter]:
    """Load the paired dataset and the training sheet through the adapter."""
    data_cfg = cfg["data"]
    adapter = PairedContextReasoningAdapter(
        dataset_path=Path(data_cfg["dataset_path"]).resolve(),
        patient_summaries_path=Path(data_cfg["patient_summaries_path"]).resolve(),
        class_cols=list(data_cfg["classes"]),
        column_map=PairedContextColumnMap.from_config(data_cfg),
        mismatch_error=bool(data_cfg.get("mismatch_error", False)),
        class_definitions=data_cfg.get("class_definitions"),
    )
    return adapter.load_adaptation_dataset(), adapter


def make_folds(
    cfg: dict[str, Any], data: AdaptationDataset
) -> tuple[list[Fold], dict[str, str]]:
    """Context-swap pairs, their folds, and each patient's partner."""
    pids = data.paired.patient_ids.astype(str)
    groups = context_swap_groups(pids, cfg["shuffled_context_seed"])
    if not groups:
        raise ValueError("Track 2 needs at least two patients.")
    partner_of = context_swap_partners(groups)
    splits = group_splits(pids, groups, resolve_cv(cfg, "outer"))
    builder = ContextBuilder(
        cfg["data"]["patient_summaries_path"],
        patient_ids=sorted(set(pids.tolist())),
        skip_label_leakage_check=cfg["skip_label_leakage_check"],
    )
    folds = build_folds(data, splits, builder.build_correct_context, partner_of)
    return folds, partner_of


def score_folds(
    cfg: dict[str, Any],
    data: AdaptationDataset,
    folds: list[Fold],
    run_folder: Path | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, list[dict[str, Any]]]:
    """Fit one scorer per fold and score its held-out rows.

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
        logging.info(
            f"Fold {fold.index}: held out {fold.held_out.tolist()}, "
            f"{len(fold.train)} training examples, "
            f"{len(fold.evaluation.condition('context_free'))} rows to score"
        )
        scorer = make_scorer(cfg["scorer"], seed=int(cfg["global_seed"]) + fold.index)
        scorer.fit(fold.train)
        for cond in CONDITIONS:
            examples = fold.evaluation.condition(cond)
            scores[cond][examples.rows] = scorer.predict(examples)
        fold_of_row[fold.evaluation.rows] = fold.index
        record: dict[str, Any] = {
            "fold": fold.index,
            "held_out": fold.held_out.tolist(),
            "n_training_examples": len(fold.train),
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


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def write_outputs(
    run_folder: Path,
    data: AdaptationDataset,
    scores: dict[str, np.ndarray],
    fold_of_row: np.ndarray,
    partner_of: dict[str, str],
    endpoints: dict[str, dict[str, Any]],
    scorer_name: str,
    run_timestamp: str,
) -> dict[str, str]:
    """Write score CSVs, the fold table and the endpoint results.

    Returns the artifact index (role -> path relative to ``run_folder``).
    """
    paired = data.paired
    keys = list(paired.canonical_category_names)
    pids = paired.patient_ids.astype(str)
    scores_dir = run_folder / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    index: dict[str, str] = {}
    for cond in CONDITIONS:
        df = pd.DataFrame(scores[cond], columns=keys)
        df.insert(0, "item_text", paired.item_texts)
        df.insert(0, "patient_id", pids)
        df["model_id"] = scorer_name
        df["timestamp"] = run_timestamp
        df["fold"] = fold_of_row
        if cond == "shuffled_context":
            df["context_patient_id"] = [partner_of[p] for p in pids]
        path = scores_dir / f"{cond}_scores.csv"
        df.to_csv(path, index=False)
        index[f"track2.scores.{cond}"] = str(path.relative_to(run_folder))

    folds = (
        pd.DataFrame({"patient_id": pids, "fold": fold_of_row})
        .drop_duplicates()
        .assign(context_partner=lambda d: d["patient_id"].map(partner_of))
        .sort_values(["fold", "patient_id"])
    )
    folds_path = run_folder / "folds.csv"
    folds.to_csv(folds_path, index=False)
    index["track2.folds"] = folds_path.name

    endpoints_path = run_folder / "endpoints.json"
    endpoints_path.write_text(
        json.dumps(endpoints, indent=2, default=_json_default), encoding="utf-8"
    )
    index["track2.endpoints"] = endpoints_path.name
    return index


def main(argv: list[str] | None = None) -> int:
    """Run Track 2; return the exit code."""
    args = _parse_args(argv)
    config_path = Path(args.config)
    try:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"Configuration file not found: {config_path}", file=sys.stderr)
        return 1
    if not isinstance(cfg, dict):
        print("Configuration file must contain a YAML mapping.", file=sys.stderr)
        return 1
    if args.scorer:
        cfg["scorer"] = {**(cfg.get("scorer") or {}), "name": args.scorer}

    run_folder = _create_run_folder(cfg.get("output_dir") or _DEFAULT_OUTPUT_DIR)
    _setup_logging(run_folder, log_level="INFO")
    logging.info(f"Run folder: {run_folder}")

    try:
        cfg = validate_config(cfg)
    except ConfigError as exc:
        logging.error(f"Configuration validation failed: {exc}")
        return 1
    cfg["_config_path"] = str(config_path)

    try:
        data, adapter = load_data(cfg)
        folds, partner_of = make_folds(cfg, data)
    except Exception as exc:
        logging.error(f"Failed to prepare the data: {exc}")
        return 1
    logging.info(
        f"{len(data.paired.patient_ids)} paired rows, "
        f"{len(data.context_free_training.patient_ids)} training-sheet rows, "
        f"{len(folds)} folds"
    )

    run_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + "Z"
    scorer_name = scorer_label(cfg["scorer"])
    try:
        scores, fold_of_row, fold_records = score_folds(cfg, data, folds, run_folder)
    except Exception as exc:
        logging.error(f"Scoring failed: {exc}")
        return 1
    endpoints = compute_endpoints(cfg, data, scores)
    for name, result in endpoints.items():
        p = result.get("p_value")
        logging.info(f"{name}: p = {p}" if p is not None else f"{name}: done")

    index = write_outputs(
        run_folder, data, scores, fold_of_row, partner_of, endpoints,
        scorer_name, run_timestamp,
    )
    for record in fold_records:
        if "adapter_path" in record:
            index[f"track2.adapters.fold_{record['fold']}"] = record["adapter_path"]
    _emit_manifests(run_folder, cfg, adapter, index, fold_records)
    logging.info("Track 2 run complete.")
    return 0


def _emit_manifests(
    run_folder: Path,
    cfg: dict[str, Any],
    adapter: PairedContextReasoningAdapter,
    index: dict[str, str],
    fold_records: list[dict[str, Any]],
) -> None:
    from shared.prerequisites.manifests import (
        write_adapter_manifest,
        write_artifact_index,
        write_resolved_config,
        write_run_manifest,
    )

    write_run_manifest(
        run_folder,
        run_id=run_folder.name,
        track="adaptation",
        entry_command="python main.py --track adaptation",
        config_path=cfg.get("_config_path"),
        extra={
            "scorer": cfg["scorer"],
            "cv_outer": resolve_cv(cfg, "outer").to_dict(),
            "shuffled_context_seed": cfg["shuffled_context_seed"],
            "global_seed": cfg["global_seed"],
            "folds": fold_records,
        },
    )
    data_section = cfg["data"]
    write_adapter_manifest(
        run_folder,
        adapter_name=adapter.name,
        adapter_class=f"{type(adapter).__module__}.{type(adapter).__qualname__}",
        label_space=adapter.manifest()["label_mapping"],
        dataset_path=data_section.get("dataset_path"),
        patient_summaries_path=data_section.get("patient_summaries_path"),
        mapping_file_path=data_section.get("mapping_file_path"),
    )
    write_artifact_index(run_folder, index)
    write_resolved_config(run_folder, cfg)


if __name__ == "__main__":
    sys.exit(main())
