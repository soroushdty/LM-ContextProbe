"""Tests for Track 2's fine-tuning scorer, with a tiny random model (no downloads)."""
from __future__ import annotations

import json
import string
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tracks.adaptation.examples import Examples  # noqa: E402
from tracks.adaptation.fine_tune import (  # noqa: E402
    FineTuneScorer,
    input_texts,
    validate_fine_tune_config,
)
from tracks.adaptation.runner import main, validate_config  # noqa: E402
from tracks.reasoning.config_loader import ConfigError  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> str:
    """A 2-layer BERT with a character vocabulary, saved to a local folder."""
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    path = tmp_path_factory.mktemp("tiny_bert")
    chars = list(string.ascii_lowercase + string.digits + string.punctuation)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *chars, *(f"##{c}" for c in chars)]
    (path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizerFast(str(path / "vocab.txt")).save_pretrained(path)
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=256, num_labels=2,
    )
    torch.manual_seed(0)
    BertForSequenceClassification(config).save_pretrained(path)
    return str(path)


def _examples(items, contexts, labels) -> Examples:
    n = len(items)
    return Examples(
        patient_ids=np.array(["p"] * n, dtype=object),
        item_texts=np.array(items, dtype=object),
        conditions=np.array(["x"] * n, dtype=object),
        contexts=np.array(contexts, dtype=object),
        context_patient_ids=np.array([""] * n, dtype=object),
        labels=np.array(labels, dtype=float),
    )


def _context_signal(n_items: int = 12) -> Examples:
    """Class 0 is 1 with the context "risk" and 0 without; class 1 is always 0.5."""
    items = [f"item {i}" for i in range(n_items)]
    return _examples(
        items * 2,
        [""] * n_items + ["risk"] * n_items,
        [[0.0, 0.5]] * n_items + [[1.0, 0.5]] * n_items,
    )


class TestConfig:
    def test_defaults(self):
        cfg = validate_fine_tune_config({"name": "fine_tune", "model": "m", "lora": {"r": 4}})
        assert cfg["method"] == "lora" and cfg["epochs"] == 3
        assert cfg["lora"] == {"r": 4, "alpha": 16, "dropout": 0.05, "target_modules": None}

    @pytest.mark.parametrize("bad, match", [
        ({}, "model is required"),
        ({"model": "m", "method": "prefix"}, "method"),
        ({"model": "m", "epochs": 0}, "epochs"),
        ({"model": "m", "learning_rate": 0}, "learning_rate"),
        ({"model": "m", "torch_dtype": "int8"}, "torch_dtype"),
        ({"model": "m", "lr": 1e-3}, "Unknown"),
    ])
    def test_rejects(self, bad, match):
        with pytest.raises(ValueError, match=match):
            validate_fine_tune_config({"name": "fine_tune", **bad})

    def test_runner_reports_config_error(self):
        cfg = yaml.safe_load((_REPO_ROOT / "configs" / "adaptation_config.yaml").read_text())
        cfg["scorer"] = {"name": "fine_tune"}
        with pytest.raises(ConfigError, match="model is required"):
            validate_config(cfg)


def test_input_text_keeps_item_first():
    texts = input_texts(_examples(["fever", "cough"], ["", "smoker"], [[0, 0], [0, 0]]))
    assert texts[0] == "fever"
    assert texts[1].startswith("cough") and texts[1].endswith("smoker")


def test_full_fine_tune_learns_a_context_effect(tiny_model):
    scorer = FineTuneScorer(
        {"name": "fine_tune", "model": tiny_model, "method": "full", "epochs": 30,
         "batch_size": 8, "learning_rate": 1e-3, "max_length": 32},
        seed=0,
    )
    scorer.fit(_context_signal())
    assert scorer.train_losses[-1] < scorer.train_losses[0]
    new = _examples(["item 99", "item 99"], ["", "risk"], [[0, 0], [0, 0]])
    p = scorer.predict(new)
    assert p.shape == (2, 2) and ((p > 0) & (p < 1)).all()
    assert p[1, 0] - p[0, 0] > 0.3
    assert abs(p[0, 1] - 0.5) < 0.2


def test_same_seed_same_predictions(tiny_model):
    cfg = {"name": "fine_tune", "model": tiny_model, "method": "full", "epochs": 2,
           "batch_size": 4, "learning_rate": 1e-3, "max_length": 32}
    preds = []
    for _ in range(2):
        scorer = FineTuneScorer(cfg, seed=7)
        scorer.fit(_context_signal(4))
        preds.append(scorer.predict(_context_signal(4)))
    np.testing.assert_array_equal(preds[0], preds[1])


def test_lora_trains_adapters_only_and_saves_them(tiny_model, tmp_path):
    pytest.importorskip("peft")
    scorer = FineTuneScorer(
        {"name": "fine_tune", "model": tiny_model, "method": "lora", "epochs": 2,
         "batch_size": 8, "learning_rate": 1e-2, "max_length": 32,
         "lora": {"r": 2, "alpha": 4, "target_modules": ["query", "value"]}},
        seed=0,
    )
    scorer.fit(_context_signal(4))
    base = transformers.AutoModelForSequenceClassification.from_pretrained(tiny_model, num_labels=2)
    tuned = scorer._model.get_base_model()
    np.testing.assert_array_equal(
        base.bert.encoder.layer[0].attention.self.query.weight.detach().numpy(),
        tuned.bert.encoder.layer[0].attention.self.query.base_layer.weight.detach().numpy(),
    )
    info = scorer.describe()
    assert 0 < info["n_trainable_parameters"] < info["n_parameters"]
    saved = scorer.save(tmp_path / "fold_0")
    assert (saved / "adapter_config.json").exists()


def test_lora_without_peft_says_how_to_install(tiny_model, monkeypatch):
    monkeypatch.setitem(sys.modules, "peft", None)
    scorer = FineTuneScorer({"name": "fine_tune", "model": tiny_model}, seed=0)
    with pytest.raises(ImportError, match=r"lm-contextprobe\[adaptation\]"):
        scorer.fit(_context_signal(2))


def test_runner_end_to_end_with_lora(tiny_model, tmp_path):
    pytest.importorskip("peft")
    cfg = yaml.safe_load((_REPO_ROOT / "configs" / "adaptation_config.yaml").read_text())
    for key in ("dataset_path", "patient_summaries_path"):
        cfg["data"][key] = str(_REPO_ROOT / cfg["data"][key])
    cfg.update(output_dir=str(tmp_path), n_bootstrap_resamples=100, n_permutations=200)
    cfg["scorer"] = {
        "name": "fine_tune", "model": tiny_model, "method": "lora", "epochs": 1,
        "batch_size": 16, "max_length": 64,
        "lora": {"r": 2, "alpha": 4, "target_modules": ["query", "value"]},
    }
    config_path = tmp_path / "adaptation.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert main(["--config", str(config_path)]) == 0
    (run,) = list(tmp_path.glob("run_*"))
    manifest = json.loads((run / "run_manifest.json").read_text())
    folds = manifest["folds"]
    assert len(folds) == 3
    for record in folds:
        assert len(record["train_losses"]) == 1
        assert (run / record["adapter_path"] / "adapter_config.json").exists()
        assert record["scorer"]["n_parameters"] > record["scorer"]["n_trainable_parameters"] > 0
    index = json.loads((run / "artifact_index.json").read_text())
    assert "track2.adapters.fold_0" in index
    scores = pd.read_csv(run / "scores" / "correct_context_scores.csv")
    assert (scores["model_id"] == tiny_model).all()
    assert scores.iloc[:, 2:12].notna().all().all()
    endpoints = json.loads((run / "endpoints.json").read_text())
    assert "p_value" in endpoints["context_specificity"]
