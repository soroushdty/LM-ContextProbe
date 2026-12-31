"""One backbone file gives three track configs that match (#12)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "make_backbone_configs", _REPO_ROOT / "scripts" / "make_backbone_configs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


@pytest.fixture
def backbone(tmp_path: Path) -> dict:
    cfg = yaml.safe_load((_REPO_ROOT / "configs" / "backbone_config.yaml").read_text())
    for key in ("dataset_path", "patient_summaries_path"):
        cfg["data"][key] = str(_REPO_ROOT / cfg["data"][key])
    cfg.update(
        model="org/model", revision="abc123", torch_dtype="float16", max_length=777,
        global_seed=5, shuffled_context_seed=6, n_bootstrap_resamples=7, n_permutations=8,
        output_dir=str(tmp_path / "same model"),
    )
    return cfg


def _run(cfg: dict, tmp_path: Path, *extra: str) -> tuple[int, Path]:
    path = tmp_path / "backbone.yaml"
    path.write_text(yaml.safe_dump(cfg))
    code = script.main(["--config", str(path), *extra])
    return code, Path(cfg["output_dir"]) / "configs"


def test_written_configs_match(backbone, tmp_path, capsys):
    backbone["data"]["class_definitions"] = {"Medications": "Any drug"}
    code, out = _run(backbone, tmp_path)
    assert code == 0
    main, training, adaptation, reasoning = (
        yaml.safe_load((out / f"{name}_config.yaml").read_text())
        for name in ("main", "training", "adaptation", "reasoning")
    )
    scorer = adaptation["scorer"]
    assert main["llm"] == scorer["model"] == "org/model"
    assert reasoning["model_ids"] == ["org/model"]
    assert main["llm_revision"] == scorer["revision"] == reasoning["model_revision"] == "abc123"
    assert main["embedding_dtype"] == scorer["torch_dtype"] == reasoning["local_torch_dtype"] == "float16"
    assert main["tokenizer_model_max_length"] == scorer["max_length"] == 777
    assert training["global_seed"] == adaptation["global_seed"] == reasoning["seed"] == 5
    for cfg in (training, adaptation, reasoning):
        assert cfg["shuffled_context_seed"] == 6
    stats = training["statistical_analysis"]
    assert (stats["n_resamples"], stats["n_permutations"]) == (7, 8)
    for cfg in (adaptation, reasoning):
        assert (cfg["n_bootstrap_resamples"], cfg["n_permutations"]) == (7, 8)
    assert reasoning["shuffled_context_assignment"] == "paired"

    data = reasoning["data"]
    assert data == adaptation["data"]
    assert main["DIR_DATASET"] == data["dataset_path"]
    assert main["DIR_CONTEXT"] == data["patient_summaries_path"]
    assert main["classes"] == data["classes"]
    assert main["class_definitions"] == data["class_definitions"]
    # Track 1 reads the workbook's item texts, as the other tracks do.
    assert main["fuzzy_threshold"] is None
    assert Path(main["DIR_JSON_MAP"]).read_text().strip() == "{}"
    assert Path(main["training_config"]) == out / "training_config.yaml"
    # Untouched settings come from the tracks' own files.
    assert training["lr"] == 0.001 and reasoning["temperature"] == 0.0
    assert capsys.readouterr().out.count("python main.py --track") == 3


def test_overrides_reach_their_track(backbone):
    backbone["overrides"] = {
        "representation": {"pooling": "mean", "num_epochs": 3},
        "adaptation": {"scorer": {"epochs": 9}},
        "reasoning": {"local_batch_size": 2},
    }
    files = script.build_configs(script.validate_backbone(backbone))
    assert files["main_config.yaml"]["pooling"] == "mean"
    assert files["training_config.yaml"]["num_epochs"] == 3
    assert "num_epochs" not in files["main_config.yaml"]
    assert files["adaptation_config.yaml"]["scorer"]["epochs"] == 9
    assert files["adaptation_config.yaml"]["scorer"]["model"] == "org/model"
    assert files["reasoning_config.yaml"]["local_batch_size"] == 2


@pytest.mark.parametrize("track, override, name", [
    ("representation", {"llm": "other"}, "llm"),
    ("representation", {"class_definitions": {}}, "class_definitions"),
    ("representation", {"statistical_analysis": {"n_permutations": 1}}, "statistical_analysis.n_permutations"),
    ("adaptation", {"scorer": {"max_length": 1}}, "scorer.max_length"),
    ("adaptation", {"scorer": "item_mean"}, "scorer"),
    ("reasoning", {"shuffled_context_assignment": "per_item"}, "shuffled_context_assignment"),
])
def test_overrides_cannot_break_the_match(backbone, tmp_path, capsys, track, override, name):
    backbone["overrides"] = {track: override}
    code, out = _run(backbone, tmp_path)
    assert code == 1 and not out.exists()
    assert f"overrides.{track} sets {name}," in capsys.readouterr().err


@pytest.mark.parametrize("change, match", [
    ({"model": ""}, "'model'"),
    ({"torch_dtype": "int8"}, "torch_dtype"),
    ({"max_length": 0}, "max_length"),
    ({"maxlength": 5}, "Unknown"),
    ({"data": {}}, "'data' lacks"),
    ({"overrides": {"track1": {}}}, "overrides"),
])
def test_rejects(backbone, change, match):
    with pytest.raises(ValueError, match=match):
        script.validate_backbone({**copy.deepcopy(backbone), **change})


class TestCheckModel:
    @pytest.fixture
    def tiny_model(self, tmp_path):
        """Config and tokenizer of a decoder; one token per word, no weights."""
        pytest.importorskip("transformers")
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import BertConfig, LlamaConfig, PreTrainedTokenizerFast

        def build(chat: bool = True, encoder: bool = False) -> str:
            path = tmp_path / "model"
            tok = Tokenizer(models.WordLevel({"[UNK]": 0, "</s>": 1}, unk_token="[UNK]"))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", eos_token="</s>")
            if chat:
                fast.chat_template = "{{ messages[0]['content'] }}"
            fast.save_pretrained(path)
            config = BertConfig if encoder else LlamaConfig
            config(max_position_embeddings=1000, vocab_size=2).save_pretrained(path)
            return str(path)

        return build

    def test_usable_model(self, backbone, tiny_model, tmp_path, capsys):
        backbone["model"] = tiny_model()
        code, out = _run(backbone, tmp_path, "--check-model")
        assert code == 0 and out.exists()
        assert "no input is cut" in capsys.readouterr().out

    def test_no_chat_template(self, backbone, tiny_model, tmp_path, capsys):
        backbone["model"] = tiny_model(chat=False, encoder=True)
        code, out = _run(backbone, tmp_path, "--check-model")
        assert code == 1 and not out.exists()
        assert "no chat template" in capsys.readouterr().err

    @pytest.mark.parametrize("max_length, match", [(20, "would cut"), (1001, "at most 1000")])
    def test_input_length(self, backbone, tiny_model, max_length, match):
        backbone.update(model=tiny_model(), max_length=max_length)
        problems = script.check_model(script.validate_backbone(backbone))
        assert any(match in p for p in problems), problems


def test_manifest_accepts_a_config_outside_the_repository(tmp_path):
    from shared.prerequisites.reproducibility_manifest import (
        write_reproducibility_manifest,
    )

    config = tmp_path / "elsewhere" / "main_config.yaml"
    config.parent.mkdir()
    config.write_text("llm: m\n")
    requirements = tmp_path / "repo" / "requirements.txt"
    requirements.parent.mkdir()
    requirements.write_text("numpy\n")
    out = write_reproducibility_manifest(
        config_path=config, requirements_path=requirements, manifest_path=tmp_path / "m.json"
    )
    assert yaml.safe_load(out.read_text())["requirements"]["path"] == str(requirements)
