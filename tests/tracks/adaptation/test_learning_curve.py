"""Tests for Track 2's learning curve."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pytest
import yaml

from tracks.adaptation.learning_curve import (
    patient_order,
    run_learning_curve,
    training_patients,
    validate_learning_curve,
)
from tracks.adaptation.pipeline import compute_endpoints, score_folds
from tracks.adaptation.runner import load_data, main, make_folds, validate_config
from tracks.reasoning.config_loader import ConfigError

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _base_cfg() -> dict:
    cfg = yaml.safe_load((_REPO_ROOT / "configs" / "adaptation_config.yaml").read_text())
    for key in ("dataset_path", "patient_summaries_path"):
        cfg["data"][key] = str(_REPO_ROOT / cfg["data"][key])
    cfg.update(n_bootstrap_resamples=100, n_permutations=200)
    return cfg


@pytest.fixture(scope="module")
def prepared():
    cfg = validate_config(_base_cfg())
    data, _ = load_data(cfg)
    folds, _ = make_folds(cfg, data)
    return cfg, data, folds


class TestValidate:
    def test_absent_means_off(self):
        assert validate_learning_curve({}) is None

    def test_defaults_and_sorting(self):
        curve = validate_learning_curve({"global_seed": 9, "learning_curve": {"n_patients": [4, 2, 4]}})
        assert curve == {"n_patients": [2, 4], "repeats": 1, "seed": 9}

    @pytest.mark.parametrize("block, match", [
        ({"n_patients": []}, "n_patients"),
        ({"n_patients": [0, 2]}, "n_patients"),
        ({"n_patients": [2], "repeats": 0}, "repeats"),
        ({"n_patients": [2], "seed": "x"}, "seed"),
        ({"n_patients": [2], "sizes": [3]}, "Unknown"),
    ])
    def test_rejects(self, block, match):
        with pytest.raises(ValueError, match=match):
            validate_learning_curve({"learning_curve": block})

    def test_runner_reports_config_error(self):
        cfg = _base_cfg()
        cfg["learning_curve"] = {"n_patients": "all"}
        with pytest.raises(ConfigError, match="n_patients"):
            validate_config(cfg)


def test_patient_order_is_seeded_and_covers_training_patients(prepared):
    _, _, folds = prepared
    fold = folds[0]
    order = patient_order(fold, seed=1, repeat=0)
    assert order == patient_order(fold, seed=1, repeat=0)
    assert sorted(order) == training_patients(fold)
    assert not set(order) & set(fold.held_out.tolist())


def test_score_folds_trains_on_the_subset(prepared):
    cfg, data, folds = prepared
    subsets = {f.index: set(patient_order(f, 0, 0)[:2]) for f in folds}
    _, _, records = score_folds(cfg, data, folds, train_patients=subsets)
    assert [r["n_training_patients"] for r in records] == [2] * len(folds)
    assert all(r["n_training_examples"] < len(f.train) for r, f in zip(records, folds))


def test_curve_rows_and_dropped_sizes(prepared, caplog):
    cfg, data, folds = prepared
    scores, _, _ = score_folds(cfg, data, folds)
    full = compute_endpoints(cfg, data, scores)
    curve = {"n_patients": [1, 3, 99], "repeats": 2, "seed": 0}
    with caplog.at_level(logging.WARNING):
        df = run_learning_curve(cfg, data, folds, curve, full)
    assert "dropped size(s) [99]" in caplog.text
    assert len(df) == 2 * 2 + 1
    assert df["full"].tolist() == [False] * 4 + [True]
    last = df.iloc[-1]
    assert last["specificity_difference"] == full["context_specificity"]["sign_agreement_difference"]
    assert last["class_correspondence_r"] == pytest.approx(full["class_correspondence"]["pearson_r"])
    # More training patients, more training examples.
    first = df[df["repeat"] == 0].set_index("n_training_patients")["mean_training_examples"]
    assert first[1] < first[3] < last["mean_training_examples"]


def test_runner_writes_curve(tmp_path):
    cfg = _base_cfg()
    cfg.update(output_dir=str(tmp_path), learning_curve={"n_patients": [1, 2]})
    path = tmp_path / "adaptation.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["--config", str(path)]) == 0
    (run,) = list(tmp_path.glob("run_*"))
    df = pd.read_csv(run / "learning_curve.csv")
    assert df["n_training_patients"].tolist()[:2] == [1, 2]
    assert (run / "learning_curve.png").stat().st_size > 0
    index = json.loads((run / "artifact_index.json").read_text())
    assert index["track2.learning_curve"] == "learning_curve.csv"
    manifest = json.loads((run / "run_manifest.json").read_text())
    assert manifest["learning_curve"]["n_patients"] == [1, 2]
