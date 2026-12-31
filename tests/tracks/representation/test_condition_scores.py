"""Track 1's score files match the rows and format of Tracks 2 and 3 (#12)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from shared.adapters.base import RepresentationDataset
from shared.evaluation.hypothesis_analyzer import context_specificity_test
from shared.preprocessing.preprocessing import preprocessing
from tracks.representation.condition_scores import write_condition_scores

_REPO_ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ("context_free", "correct_context", "shuffled_context")


def _fake_compute_embeddings(model_id, data, *, schema, batch_size=32, cfg=None):
    out = {}
    for text in data.dropna().astype(str).unique():
        seed = sum(text.casefold().encode())
        out[text.casefold()] = np.random.default_rng(seed).random(6).astype(np.float32)
    return out


@pytest.fixture
def example_cfg(tmp_path: Path, monkeypatch) -> dict[str, Any]:
    """The synthetic example with stub embeddings and a very small Stage 1/2 fit."""
    import shared.embeddings.compute_embeddings as ce

    monkeypatch.setattr(ce, "compute_embeddings", _fake_compute_embeddings)
    cfg = yaml.safe_load((_REPO_ROOT / "configs/main_config.yaml").read_text(encoding="utf-8"))
    cfg.update({
        "PROJECT_ROOT": str(_REPO_ROOT), "ENABLE_SUMMARY": False,
        "DIR_SUMMARY": str(tmp_path / "input_summary"), "fuzzy_threshold": None,
        "output_dir": str(tmp_path / "run"), "DIR_MODEL": str(tmp_path / "run" / "model"),
        "global_seed": 0, "lr": 0.001, "weight_decay": 0.0, "batch_size": 32,
        "weight_cap": 10.0, "pca_n_components": 4, "pca_whiten": False,
        "class_weight_mode": "cui", "class_weight_beta": 0.999, "num_epochs": 1,
        "early_stopping_patience": 1, "hidden_dims": [], "dropout": 0.0,
        "activation": "gelu", "primary_threshold": "tau", "tau": 0.5, "objective": "F1",
        "calibration_method": "isotonic", "calibration_min_samples": 3,
        "GPU_MONITOR": {"enabled": False}, "log_hp_search_grid": False,
        "stage2_alpha_options": [0.1], "stage2_lr": 0.05, "stage2_num_epochs": 5,
        "stage2_early_stopping_patience": 3, "fusion_strategy": "2d",
        "shuffled_context_seed": 123,
    })
    return cfg


def _paired_dataset():
    from tracks.reasoning.dataset_loader import DatasetLoader

    cfg = yaml.safe_load((_REPO_ROOT / "configs/reasoning_config.yaml").read_text())
    cfg["data"]["dataset_path"] = str(_REPO_ROOT / cfg["data"]["dataset_path"])
    cfg["data"]["patient_summaries_path"] = str(
        _REPO_ROOT / cfg["data"]["patient_summaries_path"]
    )
    return DatasetLoader(cfg).load(), cfg


def _dataset(**overrides) -> RepresentationDataset:
    fields: dict[str, Any] = {
        "X_train": np.zeros((2, 3)), "Y_train": np.zeros((2, 2)),
        "patient_ids_train": np.array(["07", "8"], dtype=object),
        "X_test": np.zeros((3, 3)), "Y_test": np.zeros((3, 2)),
        "patient_ids_test": np.array(["07", "07", "8"], dtype=object),
        "output_dimensions": ["Drug therapy", "other"],
        "item_strings_test": np.array(["aspirin", "mri", "x-ray"], dtype=object),
        "metadata": {"label_space": {"medications": "Drug therapy", "other": "other"}},
    }
    fields.update(overrides)
    return RepresentationDataset(**fields)


def _result() -> dict[str, Any]:
    base = np.arange(6, dtype=np.float32).reshape(3, 2) / 10
    correct = base + 0.01
    correct[2] = np.nan
    return {
        "test_probs_cf_fold_pure": base,
        "test_probs_ca_leave_pair_out": correct,
        "test_probs_shuffled_leave_pair_out": base + 0.02,
        "shuffled_context_donors": np.array([8, 8, 7]),
    }


def test_files_use_source_texts_canonical_keys_and_dataset_ids(tmp_path):
    sources = np.empty(3, dtype=object)
    sources[:] = [("Aspirin 81", "ASA 81"), ("MRI",), ("X-ray",)]
    paths = write_condition_scores(
        tmp_path / "scores", _dataset(item_source_texts_test=sources), _result(), "enc"
    )
    assert list(paths) == list(CONDITIONS)
    frames = {c: pd.read_csv(p, dtype={"patient_id": str, "context_patient_id": str})
              for c, p in paths.items()}
    for df in frames.values():
        assert df.patient_id.tolist() == ["07", "07", "07", "8"]
        assert df.item_text.tolist() == ["Aspirin 81", "ASA 81", "MRI", "X-ray"]
        assert (df.model_id == "enc").all()
    # Two source items standardized to one share its scores.
    np.testing.assert_allclose(frames["context_free"].medications, [0.0, 0.0, 0.2, 0.4], atol=1e-6)
    np.testing.assert_allclose(frames["shuffled_context"].other, [0.12, 0.12, 0.32, 0.52], atol=1e-6)
    assert frames["correct_context"].medications.isna().tolist() == [False, False, False, True]
    assert frames["shuffled_context"].context_patient_id.tolist() == ["8", "8", "8", "07"]


def test_item_strings_are_used_without_source_texts(tmp_path):
    paths = write_condition_scores(tmp_path, _dataset(), _result(), "enc")
    assert pd.read_csv(paths["context_free"]).item_text.tolist() == ["aspirin", "mri", "x-ray"]


@pytest.mark.parametrize("key", ["test_probs_cf_fold_pure", "test_probs_shuffled_leave_pair_out"])
def test_nothing_is_written_without_all_three_conditions(tmp_path, key):
    result = {**_result(), key: None}
    assert write_condition_scores(tmp_path / "scores", _dataset(), result, "enc") == {}
    assert not (tmp_path / "scores").exists()


def test_preprocessing_keeps_every_source_text(tmp_path):
    """Two spellings of one item, with identical ratings, become one row."""
    def sheet(items):
        rows = [(p, doc, item, 1.0) for p in ("1", "2") for item in items for doc in ("1", "2")]
        df = pd.DataFrame(rows, columns=["Patient", "Physician", "Item", "c"])
        return df.astype({"Patient": "string", "Physician": "string", "Item": "string"})

    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"aspirin": ["Aspirin", "ASA"]}))
    cfg = {
        "DIR_JSON_MAP": str(mapping), "TRAIN_SHEET": "tr", "TEST_SHEET": "te",
        "INTERVIEW_SHEET": "in", "patient_col": "Patient", "physician_col": "Physician",
        "item_col": "Item", "classes": ["c"], "physician_count": 2,
        "PROJECT_ROOT": str(tmp_path),
    }
    paired = ["Aspirin", "ASA", "MRI Brain"]
    df = preprocessing(
        cfg, dfs={"tr": sheet(["X-ray"]), "te": sheet(paired), "in": sheet(paired)}
    ).df
    test = df[df["split"] == "test"]
    by_item = dict(zip(zip(test["Patient"], test["Item"]), test["item_source_texts"]))
    assert by_item[("1", "aspirin")] == ("Aspirin", "ASA")
    assert by_item[("2", "MRI Brain")] == ("MRI Brain",)


def test_items_with_capitals_load_without_a_mapping(example_cfg, monkeypatch, tmp_path):
    """The embedding map is keyed by the text as embedded, not lowercased."""
    import shared.embeddings.compute_embeddings as ce
    from adapters.paired_context.representation_adapter import (
        PairedContextRepresentationAdapter,
    )

    batch_sizes = []

    def embed(model_id, data, *, schema, batch_size=32, cfg=None):
        batch_sizes.append(batch_size)
        texts = data.dropna().astype(str).str.strip().unique()
        return {text: np.full(3, i, dtype=np.float32) for i, text in enumerate(texts)}

    monkeypatch.setattr(ce, "compute_embeddings", embed)
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    example_cfg.update(DIR_JSON_MAP=str(empty), embedding_batch_size=4)
    ds = PairedContextRepresentationAdapter().load_representation_dataset(example_cfg)
    assert any(item != item.lower() for item in ds.item_strings_test)
    assert [(item,) for item in ds.item_strings_test] == list(ds.item_source_texts_test)
    assert batch_sizes == [4]


def test_run_files_line_up_with_track3_and_reproduce_context_specificity(example_cfg):
    from adapters.paired_context.representation_adapter import (
        PairedContextRepresentationAdapter,
    )
    from tracks.representation.framework import RepresentationTrack
    from tracks.representation.strategies.existing_ensemble import (
        ExistingEnsembleTrainingStrategy,
    )

    dataset = PairedContextRepresentationAdapter().load_representation_dataset(example_cfg)
    rng = np.random.default_rng(0)
    vectors = {int(p): rng.standard_normal(6).astype(np.float32) for p in range(1, 7)}

    class Adapter:
        name = "example"

        def load_representation_dataset(self, config):
            from dataclasses import replace

            return replace(dataset, context_vectors=vectors)

    result = RepresentationTrack(Adapter(), ExistingEnsembleTrainingStrategy()).run(example_cfg)
    run_dir = Path(example_cfg["output_dir"])
    index = json.loads((run_dir / "artifact_index.json").read_text())
    assert {index[f"track1.scores.{c}"] for c in CONDITIONS} == {
        str(Path("scores") / f"{c}_scores.csv") for c in CONDITIONS
    }

    # Read the files as scripts/compare_datasets.py reads Track 2 and 3 runs.
    spec = importlib.util.spec_from_file_location(
        "compare_datasets", _REPO_ROOT / "scripts" / "compare_datasets.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    paired, reasoning_cfg = _paired_dataset()
    cfg_path = run_dir / "reasoning.yaml"
    cfg_path.write_text(yaml.safe_dump(reasoning_cfg))
    loaded = module.load_endpoint_data(cfg_path, run_dir / "scores")
    assert loaded.patient_ids.size == len(paired.patient_ids) == 30
    for name in CONDITIONS:
        assert not np.isnan(getattr(loaded, name)).any(), name

    def specificity(cf, cc, sc, reference, pids):
        return context_specificity_test(
            delta_model=cc - cf, delta_shuffled=sc - cf, delta_reference=reference,
            patient_ids=pids, n_bootstrap=50, n_permutations=50,
            bootstrap_rng=np.random.default_rng(0), permutation_rng=np.random.default_rng(0),
        )

    from_files = specificity(
        loaded.context_free, loaded.correct_context, loaded.shuffled_context,
        loaded.delta_reference, loaded.patient_ids,
    )
    direct = specificity(
        *(np.asarray(result[k], dtype=float) for k in (
            "test_probs_cf_fold_pure", "test_probs_ca_leave_pair_out",
            "test_probs_shuffled_leave_pair_out",
        )),
        dataset.Y_test_correct_context.astype(float) - dataset.Y_test_context_free,
        dataset.patient_ids_test,
    )
    for key in ("sign_agreement_correct", "sign_agreement_shuffled", "n_moved_correct"):
        assert from_files[key] == pytest.approx(direct[key], nan_ok=True), key
    assert from_files["mean_diff"] == pytest.approx(direct["mean_diff"], abs=1e-6)
