#!/usr/bin/env python3
"""
Compare the endpoints of several runs on the same dataset (#12).

The usual case is one model run in all three tracks with the configs that
``scripts/make_backbone_configs.py`` wrote. Give its output folder::

    python scripts/compare_runs.py --same-model output/same_model

This takes the newest run of each track that has scores (dry runs are skipped)
and writes to ``{folder}/comparison/``. To choose the runs, or to compare any
other runs on one dataset, name them::

    python scripts/compare_runs.py --config configs/reasoning_config.yaml \\
        --run frozen=output/run_X --run prompted=output/reasoning/run_Y \\
        --out output/comparison

``--config`` is a Track 2 or Track 3 config; only its ``data`` section is read.
A Track 3 run of several models has a score folder per model: give
``run_Y/scores/<model>``.

Differences are "second − first", in the order of the runs. Every run is
analysed with Track 3's statistics on the rows that all runs scored, so
estimates can differ from those in a run's own report. The method is described
in ``shared/evaluation/run_comparison.py`` and ``docs/methodology.md``.

Writes ``report.md``, ``endpoints.csv``, ``differences.csv`` and
``run_comparison.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from adapters.paired_context.endpoint_data import CONDITIONS, load_endpoint_data
from shared import endpoints as endpoint_names
from shared.evaluation.dataset_comparison import ENDPOINTS
from shared.evaluation.run_comparison import (
    common_rows,
    compare_runs,
    endpoint_p_values,
    scored_rows,
)

TRACKS = ("representation", "adaptation", "reasoning")
_SCORE_FILES = [f"{cond}_scores.csv" for cond in CONDITIONS]


@dataclass
class Run:
    """One run: where its scores are and what its manifests say about it."""

    label: str
    folder: Path
    scores: Path
    track: str | None
    model: str | None
    revision: str | None
    protocol_version: str | None
    dry_run: bool
    partners: dict[tuple[str, str], str] | None


def _read(path: Path) -> dict[str, Any]:
    # JSON is YAML, so this reads manifests too.
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}


def find_scores(path: Path) -> Path:
    """The folder with the three score files, from a run or score folder.

    Raises:
        ValueError: If there is none, or a run has several (one per model).
    """
    def complete(folder: Path) -> bool:
        return all((folder / name).exists() for name in _SCORE_FILES)

    for folder in (path, path / "scores"):
        if complete(folder):
            return folder
    found = sorted(p for p in (path / "scores").glob("*") if complete(p))
    if len(found) == 1:
        return found[0]
    if found:
        raise ValueError(f"{path} has scores of several models; give one of: "
                         + ", ".join(str(p) for p in found))
    raise ValueError(f"No score files in {path}.")


def _partners(scores: Path, folder: Path) -> dict[tuple[str, str], str] | None:
    """Whose context each row was given in the shuffled condition, if recorded."""
    for path in (scores / "shuffled_context_scores.csv", folder / "shuffled_context_map.csv"):
        if path.exists():
            df = pd.read_csv(path, dtype=str)
            if "context_patient_id" in df.columns:
                keys = zip(df["patient_id"], df["item_text"], strict=True)
                return dict(zip(keys, df["context_patient_id"], strict=True))
    return None


def read_run(label: str, path: Path) -> Run:
    scores = find_scores(path)
    folder = next((p for p in (scores, *scores.parents) if (p / "run_manifest.json").exists()), scores)
    manifest, cfg = _read(folder / "run_manifest.json"), _read(folder / "resolved_config.yaml")
    head = pd.read_csv(scores / _SCORE_FILES[0], nrows=1, dtype=str)
    model = str(head["model_id"].iloc[0]) if "model_id" in head and len(head) else None
    scorer = cfg.get("scorer") if isinstance(cfg.get("scorer"), dict) else {}
    return Run(
        label=label, folder=folder, scores=scores,
        track=manifest.get("track"),
        model=model,
        revision=cfg.get("llm_revision") or scorer.get("revision") or cfg.get("model_revision"),
        protocol_version=manifest.get("protocol_version"),
        dry_run=cfg.get("backend") == "dry_run",
        partners=_partners(scores, folder),
    )


def newest_runs(root: Path) -> list[Run]:
    """Each track's newest run with scores, skipping dry runs.

    Raises:
        ValueError: If fewer than two tracks have one.
    """
    runs = []
    for track in TRACKS:
        for folder in sorted((root / track).glob("run_*"), key=lambda p: p.name, reverse=True):
            try:
                run = read_run(track, folder)
            except ValueError:
                continue
            if not run.dry_run:
                runs.append(run)
                break
        else:
            print(f"No {track} run with scores in {root / track}; left out.", file=sys.stderr)
    if len(runs) < 2:
        raise ValueError(f"Fewer than two tracks have a run with scores in {root}.")
    return runs


def setup_differences(runs: list[Run]) -> list[str]:
    """What differs between the runs besides how the model is used."""
    notes = []
    for what, values in (
        ("models", {r.label: r.model for r in runs}),
        ("model revisions", {r.label: r.revision for r in runs}),
        ("protocol versions", {r.label: r.protocol_version for r in runs}),
    ):
        if len(set(values.values())) > 1:
            listed = ", ".join(f"{k}: {v or 'not recorded'}" for k, v in values.items())
            notes.append(f"Different {what} ({listed}).")
    known = [r for r in runs if r.partners is not None]
    unknown = [r.label for r in runs if r.partners is None]
    if unknown:
        notes.append(f"No record of whose context was shuffled in for: {', '.join(unknown)}.")
    for run in known[1:]:
        shared = known[0].partners.keys() & run.partners.keys()
        n = sum(known[0].partners[k] != run.partners[k] for k in shared)
        if n:
            notes.append(
                f"{known[0].label} and {run.label} gave {n} of {len(shared)} shared rows a different "
                "patient's context in the shuffled condition. For Track 3, set "
                "shuffled_context_assignment: paired and the same shuffled_context_seed."
            )
    return notes


def _number(value: float, signed: bool = False) -> str:
    if value is None or math.isnan(value):
        return "–"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def _p(value: float) -> str:
    if value is None or math.isnan(value):
        return "–"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def _p_text(value: float) -> str:
    text = _p(value)
    return f"p {text}" if text.startswith("<") else f"p = {text}"


def _with_ci(value: float, lo: float, hi: float, signed: bool = False) -> str:
    text = _number(value, signed)
    return text if text == "–" else f"{text} ({_number(lo, signed)} to {_number(hi, signed)})"


def render_report(meta: dict[str, Any], result: dict[str, Any]) -> str:
    runs = meta["runs"]
    n_patients, n_pairs = result["n_patients"], len(runs) * (len(runs) - 1) // 2
    floor = 2.0 ** (1 - n_patients)
    lines = [
        "# Run comparison", "",
        (
            f"{result['n_rows']} of {meta['n_dataset_rows']} dataset rows, {n_patients} patients: "
            "the rows that every run scored under all three conditions. Protocol version "
            f"{meta['protocol_version']}."
        ), "",
        "| Run | Track | Model | Revision | Rows scored | Folder |", "|---|---|---|---|---|---|",
        *(
            f"| {r['label']} | {r['track'] or '–'} | {r['model'] or '–'} | {r['revision'] or '–'} "
            f"| {r['n_rows_scored']} | `{r['folder']}` |"
            for r in runs
        ), "",
    ]
    if meta["setup_differences"]:
        lines += ["**The runs differ in more than how the model is used:**", "",
                  *(f"- {note}" for note in meta["setup_differences"]), ""]
    lines += [
        "## Endpoints", "",
        "Estimate (95% CI); one-sided p-value of the run's own test.", "",
        "| Endpoint | " + " | ".join(r["label"] for r in runs) + " |",
        "|---" * (len(runs) + 1) + "|",
    ]
    for name in ENDPOINTS:
        cells = [
            "–" if math.isnan(e["estimate"])
            else f"{_with_ci(e['estimate'], e['ci_lower'], e['ci_upper'])}, {_p_text(e['p_value'])}"
            for e in result["estimates"] if e["endpoint"] == name
        ]
        lines.append(f"| {endpoint_names.ENDPOINTS[name].title} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Paired differences", "",
        "Difference (95% CI) on the same patients and items; two-sided p-value"
        + (f", and Holm-adjusted over the {n_pairs} pairs of runs within each endpoint" if n_pairs > 1 else "")
        + ".", "",
        "| Endpoint | Comparison | Difference (95% CI) | p |" + (" p (Holm) |" if n_pairs > 1 else ""),
        "|---|---|---|---|" + ("---|" if n_pairs > 1 else ""),
    ]
    for d in result["differences"]:
        lines.append(
            f"| {endpoint_names.ENDPOINTS[d['endpoint']].title} | {d['b']} − {d['a']} "
            f"| {_with_ci(d['difference'], d['ci_lower'], d['ci_upper'], signed=True)} | {_p(d['p_value'])} |"
            + (f" {_p(d['p_holm'])} |" if n_pairs > 1 else "")
        )
    lines += [
        "", "## Reading the numbers", "",
        f"- With {n_patients} patients the smallest p-value a paired difference can have is {floor:.2g}"
        + (f", or {min(1.0, n_pairs * floor):.2g} after the Holm adjustment" if n_pairs > 1 else "")
        + "." + (" No difference can be significant at 0.05." if floor >= 0.05 else ""),
        "- A difference that is not significant does not show that the runs are equal; read its CI.",
        (
            "- Class-level correspondence is a correlation over a few classes. Its differences are "
            "descriptive: the CI is unreliable when a run's shifts have no pattern over the classes."
        ),
        (
            "- Context sensitivity is in units of the scores, so it also reflects how widely a run "
            "spreads its scores."
        ),
        (
            "- Rows a run could not score (for example unparsed answers in Track 3) are left out for "
            "every run. If they are many or unusual, the compared rows are a selected sample."
        ),
        "",
    ]
    return "\n".join(lines)


def _clean(value: Any) -> Any:
    """NaN as null, so the JSON is valid."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return None if isinstance(value, float) and math.isnan(value) else value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--same-model", type=Path, metavar="FOLDER",
                        help="output_dir of the backbone config")
    source.add_argument("--run", action="append", metavar="LABEL=FOLDER",
                        help="a run to compare; repeat for each")
    parser.add_argument("--config", type=Path, help="config with the dataset (needed with --run)")
    parser.add_argument("--out", type=Path, help="output folder (needed with --run)")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-permutations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.run and (args.config is None or args.out is None):
        parser.error("--run needs --config and --out")
    try:
        if args.same_model:
            runs = newest_runs(args.same_model)
        else:
            named = [item.partition("=") for item in args.run]
            if any(not label or not folder for label, _, folder in named):
                raise ValueError("--run takes LABEL=FOLDER.")
            if len({label for label, _, _ in named}) < len(named):
                raise ValueError("Each --run needs its own label.")
            runs = [read_run(label, Path(folder)) for label, _, folder in named]
        if len(runs) < 2:
            raise ValueError("Comparing runs needs at least two of them.")
        for run in runs:
            if run.dry_run:
                raise ValueError(f"{run.folder} is a dry run: its scores are mock answers.")
        config = args.config or args.same_model / "configs" / "reasoning_config.yaml"
        out = args.out or args.same_model / "comparison"
        data = {run.label: load_endpoint_data(config, run.scores) for run in runs}
        n_scored = {label: int(scored_rows(d).sum()) for label, d in data.items()}
        for label, n in n_scored.items():
            if n == 0:
                raise ValueError(f"Run {label!r} has no complete scores for the rows of this dataset. "
                                 "To leave it out, name the other runs with --run.")
        result = compare_runs(
            data, n_bootstrap=args.n_bootstrap, n_permutations=args.n_permutations, seed=args.seed
        )
    except (ValueError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    own = {
        label: endpoint_p_values(d, n_permutations=args.n_permutations, seed=args.seed)
        for label, d in common_rows(data).items()
    }
    for record in result["estimates"]:
        record["p_value"] = own[record["run"]][record["endpoint"]]

    meta = {
        "protocol_version": endpoint_names.PROTOCOL_VERSION,
        "config": str(config),
        "n_dataset_rows": len(next(iter(data.values())).patient_ids),
        "runs": [
            {"label": r.label, "track": r.track, "model": r.model, "revision": r.revision,
             "protocol_version": r.protocol_version, "folder": str(r.folder),
             "scores": str(r.scores), "n_rows_scored": n_scored[r.label]}
            for r in runs
        ],
        "setup_differences": setup_differences(runs),
        "n_bootstrap": args.n_bootstrap,
        "n_permutations": args.n_permutations,
        "seed": args.seed,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_comparison.json").write_text(
        json.dumps(_clean({"meta": meta, **result}), indent=2), encoding="utf-8"
    )
    pd.DataFrame(result["estimates"]).to_csv(out / "endpoints.csv", index=False)
    pd.DataFrame(result["differences"]).to_csv(out / "differences.csv", index=False)
    report = render_report(meta, result)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"wrote {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
