"""Track 3 can pin the model's revision (#12)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tracks.reasoning import run_reasoning
from tracks.reasoning.config_loader import ConfigError, _validate_config_dict
from tracks.reasoning.llm_client import LLMClient

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _cfg(**changes) -> dict:
    cfg = yaml.safe_load((_REPO_ROOT / "configs/reasoning_config.yaml").read_text())
    for key in ("dataset_path", "patient_summaries_path"):
        cfg["data"][key] = str(_REPO_ROOT / cfg["data"][key])
    return {**cfg, "model_ids": ["some/model"], **changes}


@pytest.mark.parametrize("changes, match", [
    ({"model_revision": ""}, "non-empty"),
    ({"model_revision": "v1", "model_ids": ["a", "b"]}, "exactly one"),
    ({"model_revision": "v1", "backend": "huggingface"}, "huggingface"),
])
@pytest.mark.parametrize("validate", [_validate_config_dict, run_reasoning._validate_config_dict])
def test_rejects(validate, changes, match):
    with pytest.raises(ConfigError, match=match):
        validate(_cfg(**changes))


def test_revision_reaches_the_model_and_tokenizer(monkeypatch):
    transformers = pytest.importorskip("transformers")
    seen = []

    class Loaded:
        pad_token = "x"

        def eval(self):
            return self

    def from_pretrained(model_id, **kwargs):
        seen.append((model_id, kwargs["revision"]))
        return Loaded()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", from_pretrained)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", from_pretrained)
    LLMClient(_cfg(model_revision="v1"))._ensure_local_model_loaded("some/model")
    assert seen == [("some/model", "v1")] * 2


def test_revisions_do_not_share_a_cache(tmp_path):
    path = tmp_path / "c.yaml"
    for revision in (None, "v1", "refs/pr/2"):
        path.write_text(yaml.safe_dump(_cfg(
            model_revision=revision, output_dir=str(tmp_path / "out"),
            cache_dir=str(tmp_path / "cache"), n_bootstrap_resamples=20, n_permutations=20,
        )))
        assert run_reasoning.main(["--config", str(path), "--dry_run"]) == 0
    folders = {str(p.relative_to(tmp_path / "cache")) for p in (tmp_path / "cache").rglob("dry_run")}
    assert folders == {"dry_run", "revision_v1/dry_run", "revision_refs__pr__2/dry_run"}


def test_model_option_cannot_replace_a_pinned_model(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(_cfg(model_revision="v1", output_dir=str(tmp_path / "out"))))
    assert run_reasoning.main(["--config", str(path), "--dry_run", "--model", "other/model"]) == 1
