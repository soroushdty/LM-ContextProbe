"""A dry run's mock answers are never used as a model's answers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tracks.reasoning import run_reasoning
from tracks.reasoning.llm_client import LLMClient

_REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL = "some/model"


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    cfg = yaml.safe_load((_REPO_ROOT / "configs/reasoning_config.yaml").read_text())
    for key in ("dataset_path", "patient_summaries_path"):
        cfg["data"][key] = str(_REPO_ROOT / cfg["data"][key])
    cfg.update(
        model_ids=[MODEL], output_dir=str(tmp_path / "out"), cache_dir=str(tmp_path / "cache"),
        n_bootstrap_resamples=20, n_permutations=20,
    )
    path = tmp_path / "reasoning_config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture
def model_calls(monkeypatch) -> list[dict]:
    """Stand in for the model: answer as the mock does, but as a real backend."""
    calls: list[dict] = []
    mock_call = LLMClient._call_dry_run

    def batch_call(self, items):
        if self._cfg["backend"] != "dry_run":
            calls.extend(items)
        out = []
        for item in items:
            response = mock_call(
                self, run_reasoning.PromptTemplate.get_prompt_hash(item["prompt"]), item["model_id"],
                item["condition"], item["patient_id"], item["item_text"], "2026-01-01T00:00:00Z",
            )
            response.backend = self._cfg["backend"]
            out.append(response)
        return out

    monkeypatch.setattr(LLMClient, "batch_call", batch_call)
    return calls


def test_real_run_after_dry_run_calls_the_model(config_path, model_calls, tmp_path):
    assert run_reasoning.main(["--config", str(config_path), "--dry_run"]) == 0
    assert model_calls == []
    assert run_reasoning.main(["--config", str(config_path)]) == 0
    assert len(model_calls) == 90
    # A second real run reuses the real answers, also after another dry run.
    assert run_reasoning.main(["--config", str(config_path), "--dry_run"]) == 0
    assert run_reasoning.main(["--config", str(config_path)]) == 0
    assert len(model_calls) == 90


def test_mock_answers_in_an_older_cache_are_run_again(config_path, model_calls, tmp_path):
    """Before, dry runs wrote to the same folder as real runs."""
    assert run_reasoning.main(["--config", str(config_path), "--dry_run"]) == 0
    (tmp_path / "cache" / "dry_run").rename(tmp_path / "old")
    (tmp_path / "cache").rmdir()
    (tmp_path / "old").rename(tmp_path / "cache")
    assert run_reasoning.main(["--config", str(config_path)]) == 0
    assert len(model_calls) == 90
    backends = {json.loads(p.read_text())["backend"] for p in (tmp_path / "cache").rglob("*.json")}
    assert backends == {"local_transformers"}
