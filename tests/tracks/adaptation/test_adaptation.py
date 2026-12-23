"""Tests for Track 2 (adaptation): fold examples, leakage, scorer and runner."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tracks.adaptation.examples import (
    CONDITIONS,
    Examples,
    Fold,
    LeakageError,
    check_no_leakage,
)
from tracks.adaptation.runner import (
    load_data,
    main,
    make_folds,
    score_folds,
    validate_config,
)
from tracks.adaptation.scorers import ItemMeanScorer, make_scorer
from tracks.reasoning.config_loader import ConfigError

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIG = _REPO_ROOT / "configs" / "adaptation_config.yaml"


@pytest.fixture(scope="module")
def cfg():
    raw = yaml.safe_load(_CONFIG.read_text(encoding="utf-8"))
    for key in ("dataset_path", "patient_summaries_path"):
        raw["data"][key] = str(_REPO_ROOT / raw["data"][key])
    raw["n_bootstrap_resamples"] = 200
    raw["n_permutations"] = 500
    return validate_config(raw)


@pytest.fixture(scope="module")
def prepared(cfg):
    data, _ = load_data(cfg)
    folds, partner_of = make_folds(cfg, data)
    return data, folds, partner_of


class TestFolds:
    def test_every_paired_row_held_out_once(self, prepared):
        data, folds, _ = prepared
        rows = np.concatenate([f.evaluation.condition("context_free").rows for f in folds])
        assert sorted(rows.tolist()) == list(range(len(data.paired.patient_ids)))

    def test_no_held_out_patient_or_context_in_training(self, prepared):
        _, folds, _ = prepared
        for fold in folds:
            held = set(fold.held_out.tolist())
            assert held.isdisjoint(fold.train.patient_ids.tolist())
            assert held.isdisjoint(fold.train.context_patient_ids.tolist())

    def test_shuffled_context_is_held_out_partner(self, prepared):
        _, folds, partner_of = prepared
        for fold in folds:
            shuffled = fold.evaluation.condition("shuffled_context")
            for pid, ctx_pid in zip(shuffled.patient_ids, shuffled.context_patient_ids):
                assert ctx_pid == partner_of[pid] != pid
                assert ctx_pid in fold.held_out

    def test_three_conditions_with_matching_contexts(self, prepared):
        _, folds, _ = prepared
        ev = folds[0].evaluation
        cf, cc, sc = (ev.condition(c) for c in CONDITIONS)
        assert len(cf) == len(cc) == len(sc)
        assert (cf.contexts == "").all()
        assert (cc.contexts != "").all() and (sc.contexts != "").all()
        assert (cc.context_patient_ids == cc.patient_ids).all()
        assert not np.array_equal(cc.contexts, sc.contexts)

    def test_training_labels(self, prepared):
        data, folds, _ = prepared
        train = folds[0].train
        cc = train.condition("correct_context")
        paired = data.paired
        pids = paired.patient_ids.astype(str)
        for pid, item, label in zip(cc.patient_ids, cc.item_texts, cc.labels):
            row = np.where((pids == pid) & (paired.item_texts == item))[0][0]
            np.testing.assert_array_equal(label, paired.interview_consensus[row])
        cf = train.condition("context_free")
        free = data.context_free_training
        expected = ~np.isin(free.patient_ids.astype(str), folds[0].held_out)
        assert len(cf) == int(expected.sum())

    def test_leakage_check_raises(self, prepared):
        _, folds, _ = prepared
        fold = folds[0]
        leaked = copy.copy(fold.train.patient_ids)
        leaked[0] = fold.held_out[0]
        bad = Fold(
            index=0,
            held_out=fold.held_out,
            train=Examples(
                patient_ids=leaked,
                item_texts=fold.train.item_texts,
                conditions=fold.train.conditions,
                contexts=fold.train.contexts,
                context_patient_ids=fold.train.context_patient_ids,
                labels=fold.train.labels,
            ),
            evaluation=fold.evaluation,
        )
        with pytest.raises(LeakageError):
            check_no_leakage(bad)


class TestItemMeanScorer:
    def _examples(self, items, contexts, labels):
        n = len(items)
        return Examples(
            patient_ids=np.array(["p"] * n, dtype=object),
            item_texts=np.array(items, dtype=object),
            conditions=np.array(["x"] * n, dtype=object),
            contexts=np.array(contexts, dtype=object),
            context_patient_ids=np.array([""] * n, dtype=object),
            labels=np.array(labels, dtype=float),
        )

    def test_means_by_item_and_context_presence(self):
        s = ItemMeanScorer()
        s.fit(self._examples(
            ["a", "a", "a", "b"], ["", "", "ctx", ""], [[0, 1], [1, 1], [1, 0], [0, 0]]
        ))
        out = s.predict(self._examples(["a", "a", "a", "c"], ["", "ctx", "other", ""], [[0, 0]] * 4))
        np.testing.assert_allclose(out[0], [0.5, 1.0])
        # Context presence matters; its content does not.
        np.testing.assert_allclose(out[1], [1.0, 0.0])
        np.testing.assert_allclose(out[2], out[1])
        # Unseen item: mean of the context-free training labels.
        np.testing.assert_allclose(out[3], [1 / 3, 2 / 3])

    def test_unknown_scorer(self):
        with pytest.raises(ValueError, match="Unknown scorer"):
            make_scorer({"name": "nope"})


class TestConfig:
    def test_rejects_inner_loop(self, cfg):
        bad = copy.deepcopy(cfg)
        bad["cv"] = {"outer": {"scheme": "lopo"}, "inner": {"scheme": "lopo"}}
        with pytest.raises(ConfigError, match="inner"):
            validate_config(bad)

    def test_rejects_unknown_scorer(self, cfg):
        bad = copy.deepcopy(cfg)
        bad["scorer"] = {"name": "nope"}
        with pytest.raises(ConfigError, match="Unknown scorer"):
            validate_config(bad)


def test_scores_have_no_gaps(cfg, prepared):
    data, folds, _ = prepared
    scores, fold_of_row, records = score_folds(cfg, data, folds)
    assert [r["fold"] for r in records] == [f.index for f in folds]
    for cond in CONDITIONS:
        assert not np.isnan(scores[cond]).any()
    assert (fold_of_row >= 0).all()


def test_runner_end_to_end(cfg, tmp_path):
    run_cfg = copy.deepcopy(cfg)
    run_cfg["output_dir"] = str(tmp_path)
    config_path = tmp_path / "adaptation.yaml"
    config_path.write_text(yaml.safe_dump(run_cfg), encoding="utf-8")

    assert main(["--config", str(config_path)]) == 0
    (run,) = list(tmp_path.glob("run_*"))
    for name in ("endpoints.json", "folds.csv", "run_manifest.json",
                 "adapter_manifest.json", "artifact_index.json"):
        assert (run / name).exists(), name
    manifest = json.loads((run / "run_manifest.json").read_text())
    assert manifest["track"] == "adaptation"
    assert manifest["scorer"] == {"name": "item_mean"}

    endpoints = json.loads((run / "endpoints.json").read_text())
    assert set(endpoints) == {
        "context_sensitivity", "directional_alignment",
        "class_correspondence", "context_specificity",
    }
    # The item-mean baseline ignores what the context says.
    assert endpoints["context_specificity"]["sign_agreement_difference"] == 0.0
    assert endpoints["context_sensitivity"]["mean_abs_delta"] == pytest.approx(
        endpoints["context_sensitivity"]["mean_abs_delta_shuffled"]
    )

    sc = pd.read_csv(run / "scores" / "shuffled_context_scores.csv", dtype={"patient_id": str, "context_patient_id": str})
    folds = pd.read_csv(run / "folds.csv", dtype=str)
    fold_of = dict(zip(folds.patient_id, folds.fold))
    assert (sc.patient_id != sc.context_patient_id).all()
    assert (sc.patient_id.map(fold_of) == sc.context_patient_id.map(fold_of)).all()
