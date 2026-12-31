#!/usr/bin/env python3
"""Write matching configs that run one model in all three tracks (#12).

Reads a file like ``configs/backbone_config.yaml``, which names the model, its
revision and the dataset once, and writes to ``{output_dir}/configs/``::

    main_config.yaml, training_config.yaml   Track 1 (frozen embeddings)
    adaptation_config.yaml                   Track 2 (fine-tuned)
    reasoning_config.yaml                    Track 3 (prompted)

Each starts from the track's own file in ``configs/``, takes the backbone file's
``overrides`` for that track, and then gets the settings that have to match:

- the model, its revision and number format, and the input length of Tracks 1
  and 2;
- the dataset, classes and item texts. Track 1's item standardization is turned
  off, so that every track reads the workbook's wording;
- the seeds, the resample counts, and one context partner per patient.

``--check-model`` downloads the model's config and tokenizer (not its weights)
and checks that all tracks can use it and that no input would be cut.

Usage::

    python scripts/make_backbone_configs.py --config configs/backbone_config.yaml --check-model
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tracks.adaptation import runner as adaptation_runner  # noqa: E402
from tracks.adaptation.fine_tune import CONTEXT_HEADER, DTYPES  # noqa: E402
from tracks.reasoning.config_loader import (  # noqa: E402
    REQUIRED_DATA_KEYS,
    ConfigError,
    _validate_config_dict,
    validate_label_space_config,
)

BASE_CONFIGS = Path(_PROJECT_ROOT) / "configs"
TRACKS = ("representation", "adaptation", "reasoning")

DEFAULTS: dict[str, Any] = {
    "revision": "main",
    "torch_dtype": "bfloat16",
    "max_length": 4096,
    "output_dir": "output/same_model",
    "global_seed": 42,
    "shuffled_context_seed": 123,
    "n_bootstrap_resamples": 1000,
    "n_permutations": 10_000,
    "overrides": {},
}


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")
    return data


def _merge(base: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """``base`` updated with ``new``, merging nested mappings."""
    out = copy.deepcopy(base)
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _conflicts(override: dict[str, Any], managed: dict[str, Any], prefix: str = "") -> list[str]:
    """Dotted names of settings in ``override`` that ``managed`` sets."""
    found = []
    for key in override.keys() & managed.keys():
        if isinstance(override[key], dict) and isinstance(managed[key], dict):
            found += _conflicts(override[key], managed[key], f"{prefix}{key}.")
        else:
            found.append(f"{prefix}{key}")
    return sorted(found)


def validate_backbone(cfg: dict[str, Any]) -> dict[str, Any]:
    """Check a backbone config and fill in defaults.

    Raises:
        ValueError: On a missing, unknown or invalid setting.
    """
    unknown = sorted(set(cfg) - set(DEFAULTS) - {"model", "data"})
    if unknown:
        raise ValueError(f"Unknown backbone setting(s): {', '.join(unknown)}.")
    cfg = {**copy.deepcopy(DEFAULTS), **cfg}
    for key in ("model", "revision", "output_dir"):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError(f"'{key}' must be a non-empty string.")
    if cfg["torch_dtype"] not in DTYPES:
        raise ValueError(f"'torch_dtype' must be one of {DTYPES}, got {cfg['torch_dtype']!r}.")
    for key in ("max_length", "n_bootstrap_resamples", "n_permutations"):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"'{key}' must be a positive integer, got {cfg[key]!r}.")
    for key in ("global_seed", "shuffled_context_seed"):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], int) or cfg[key] < 0:
            raise ValueError(f"'{key}' must be a non-negative integer, got {cfg[key]!r}.")

    data = cfg.get("data")
    if not isinstance(data, dict):
        raise ValueError("'data' must be a mapping.")
    missing = [key for key in REQUIRED_DATA_KEYS if key not in data]
    if missing:
        raise ValueError(f"'data' lacks: {', '.join(missing)}.")
    validate_label_space_config(data)

    overrides = cfg["overrides"] or {}
    if not isinstance(overrides, dict) or set(overrides) - set(TRACKS):
        raise ValueError(f"'overrides' must be a mapping with keys among {', '.join(TRACKS)}.")
    cfg["overrides"] = {track: overrides.get(track) or {} for track in TRACKS}
    for track, override in cfg["overrides"].items():
        if not isinstance(override, dict):
            raise ValueError(f"'overrides.{track}' must be a mapping.")
    return cfg


def build_configs(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The contents of each file to write, from a validated backbone config.

    Raises:
        ValueError: If an override touches a setting that has to match, or a
            track rejects its config.
    """
    out = Path(cfg["output_dir"]).resolve()
    configs_dir = out / "configs"
    data = copy.deepcopy(cfg["data"])
    for key in ("dataset_path", "patient_summaries_path"):
        data[key] = str(Path(data[key]).resolve())

    # Settings the tracks share. Overrides may not touch them.
    representation = {
        "training_config": str(configs_dir / "training_config.yaml"),
        "summary_config": str(BASE_CONFIGS / "summary_config.yaml"),
        "DIR_DATASET": data["dataset_path"],
        "DIR_CONTEXT": data["patient_summaries_path"],
        "DIR_JSON_MAP": str(configs_dir / "no_item_mapping.json"),
        "fuzzy_threshold": None,
        "DIR_OUTPUT": str(out / "representation"),
        "TRAIN_SHEET": data["train_sheet"],
        "TEST_SHEET": data["test_sheet"],
        "INTERVIEW_SHEET": data["interview_sheet"],
        "patient_col": data["patient_col"],
        "physician_col": data["physician_col"],
        "item_col": data["item_col"],
        "physician_count": data.get("physician_count", 2),
        "mismatch_error": bool(data.get("mismatch_error", False)),
        "classes": data["classes"],
        "class_definitions": data.get("class_definitions"),
        "llm": cfg["model"],
        "llm_revision": cfg["revision"],
        "embedding_dtype": cfg["torch_dtype"],
        "tokenizer_model_max_length": cfg["max_length"],
    }
    training = {
        "global_seed": cfg["global_seed"],
        "shuffled_context_seed": cfg["shuffled_context_seed"],
        "statistical_analysis": {
            "n_resamples": cfg["n_bootstrap_resamples"],
            "n_permutations": cfg["n_permutations"],
        },
    }
    shared = {
        "shuffled_context_seed": cfg["shuffled_context_seed"],
        "n_bootstrap_resamples": cfg["n_bootstrap_resamples"],
        "n_permutations": cfg["n_permutations"],
        "data": data,
    }
    adaptation = {
        **shared,
        "global_seed": cfg["global_seed"],
        "output_dir": str(out / "adaptation"),
        "scorer": {
            "name": "fine_tune",
            "model": cfg["model"],
            "revision": cfg["revision"],
            "torch_dtype": cfg["torch_dtype"],
            "max_length": cfg["max_length"],
        },
    }
    reasoning = {
        **shared,
        "seed": cfg["global_seed"],
        "backend": "local_transformers",
        "model_ids": [cfg["model"]],
        "model_revision": cfg["revision"],
        "local_torch_dtype": cfg["torch_dtype"],
        "shuffled_context_assignment": "paired",
        "output_dir": str(out / "reasoning"),
        "cache_dir": str(out / "reasoning" / "cache"),
        "scores_dir": str(out / "reasoning" / "scores"),
        "reports_dir": str(out / "reasoning" / "reports"),
    }

    overrides = cfg["overrides"]
    conflicts = {
        "representation": _conflicts(overrides["representation"], {**representation, **training}),
        "adaptation": _conflicts(overrides["adaptation"], adaptation),
        "reasoning": _conflicts(overrides["reasoning"], reasoning),
    }
    for track, names in conflicts.items():
        if names:
            raise ValueError(
                f"overrides.{track} sets {', '.join(names)}, which this script sets so that "
                "the tracks match. Use the backbone file's own settings instead."
            )

    # Track 1 reads two files; a setting belongs to the one that already has it.
    base_main = _read_yaml(BASE_CONFIGS / "main_config.yaml")
    base_training = _read_yaml(BASE_CONFIGS / "training_config.yaml")
    # Suited to decoder LLMs, and open to overrides.
    base_main.update(
        pooling="last_token", embedding_backend="transformers", embedding_batch_size=8
    )
    to_training = {k: v for k, v in overrides["representation"].items() if k in base_training}
    to_main = {k: v for k, v in overrides["representation"].items() if k not in base_training}

    files = {
        "main_config.yaml": _merge(_merge(base_main, to_main), representation),
        "training_config.yaml": _merge(_merge(base_training, to_training), training),
        "adaptation_config.yaml": _merge(
            _merge(_read_yaml(BASE_CONFIGS / "adaptation_config.yaml"), overrides["adaptation"]),
            adaptation,
        ),
        "reasoning_config.yaml": _merge(
            _merge(_read_yaml(BASE_CONFIGS / "reasoning_config.yaml"), overrides["reasoning"]),
            reasoning,
        ),
    }
    if data.get("class_definitions") is None:
        del files["main_config.yaml"]["class_definitions"]
    # The dataset is the backbone file's alone, not merged with a base config's.
    files["adaptation_config.yaml"]["data"] = data
    files["reasoning_config.yaml"]["data"] = data

    # Fail here rather than after hours of another track's run.
    adaptation_runner.validate_config(copy.deepcopy(files["adaptation_config.yaml"]))
    _validate_config_dict(copy.deepcopy(files["reasoning_config.yaml"]))
    return files


def check_model(cfg: dict[str, Any]) -> list[str]:
    """Problems with using the model in all tracks; empty if there are none.

    Loads the model's config and tokenizer, not its weights.
    """
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_CAUSAL_LM_MAPPING,
        MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING,
    )

    from tracks.reasoning.context_builder import ContextBuilder
    from tracks.representation.training.stage2.stage2_context import (
        build_context_string,
    )

    model, revision, max_length = cfg["model"], cfg["revision"], cfg["max_length"]
    config = AutoConfig.from_pretrained(model, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    problems = []
    if type(config) not in MODEL_FOR_CAUSAL_LM_MAPPING:
        problems.append("Track 3 cannot use it: it has no text-generation head in transformers.")
    if type(config) not in MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING:
        problems.append("Track 2 cannot use it: it has no classification head in transformers.")
    if not tokenizer.chat_template:
        problems.append("Track 3 cannot use it: its tokenizer has no chat template.")
    if tokenizer.pad_token is None and tokenizer.eos_token is None:
        problems.append("Its tokenizer has neither a padding nor an end-of-sequence token.")
    limit = getattr(config, "max_position_embeddings", None)
    if limit is not None and max_length > limit:
        problems.append(f"max_length is {max_length}, but the model reads at most {limit} tokens.")

    data, _ = adaptation_runner.load_data(cfg)
    paired = data.paired
    summaries_path = cfg["data"]["patient_summaries_path"]
    pids = paired.patient_ids.astype(str)
    builder = ContextBuilder(
        summaries_path, patient_ids=sorted(set(pids)), skip_label_leakage_check=True
    )
    # Any patient's context can meet any item, so take the longest of each.
    items = [str(t) for t in {*paired.item_texts, *data.context_free_training.item_texts}]
    contexts = [builder.build_correct_context(pid, "") for pid in sorted(set(pids))]
    records = json.loads(Path(summaries_path).read_text(encoding="utf-8"))

    def longest(texts: list[str]) -> int:
        return max(len(ids) for ids in tokenizer(texts)["input_ids"])

    track1 = longest(items + [build_context_string(records[pid]) for pid in sorted(set(pids))])
    track2 = longest(items) + longest([CONTEXT_HEADER + c for c in contexts])
    for track, needed in (("Track 1", track1), ("Track 2", track2)):
        if needed > max_length:
            problems.append(
                f"{track} would cut its longest input (up to {needed} tokens) at max_length "
                f"{max_length}, while Track 3 reads all of it."
            )
    return problems


def write_configs(files: dict[str, dict[str, Any]], configs_dir: Path, source: Path) -> None:
    configs_dir.mkdir(parents=True, exist_ok=True)
    header = f"# Written by scripts/make_backbone_configs.py from {source}. Change that file instead.\n"
    for name, content in files.items():
        (configs_dir / name).write_text(
            header + yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    # Track 1 requires a mapping file; an empty one leaves every item as it is.
    (configs_dir / "no_item_mapping.json").write_text("{}\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=BASE_CONFIGS / "backbone_config.yaml")
    parser.add_argument(
        "--check-model", action="store_true",
        help="Also check the model's config and tokenizer (downloads them if needed).",
    )
    args = parser.parse_args(argv)

    try:
        cfg = validate_backbone(_read_yaml(args.config))
        files = build_configs(cfg)
    except (ConfigError, ValueError, OSError, yaml.YAMLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.check_model:
        problems = check_model(cfg)
        if problems:
            print(f"{cfg['model']} does not fit all tracks:", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 1
        print(f"{cfg['model']}: usable in all tracks; no input is cut.")

    configs_dir = Path(cfg["output_dir"]) / "configs"
    write_configs(files, configs_dir, args.config)
    print(f"Wrote {configs_dir}. Run the tracks from the repository root:")
    for track, name in zip(TRACKS, ("main", "adaptation", "reasoning")):
        print(f"  python main.py --track {track} -- --config {configs_dir / f'{name}_config.yaml'}")
    print("Then compare them:")
    print(f"  python scripts/compare_runs.py --same-model {cfg['output_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
