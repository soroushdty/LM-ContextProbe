"""Runs with several models: every model is in the index, and a failure shows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tracks.reasoning import run_reasoning

_REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS = ["org/first", "org/second"]
CONDITIONS = ("context_free", "correct_context", "shuffled_context", "drop_labs")


@pytest.fixture
def run(tmp_path: Path):
    """Do a dry run; return the exit code, the run folder, its index and manifest."""

    def _run(model_ids: list[str]):
        cfg = yaml.safe_load((_REPO_ROOT / "configs/reasoning_config.yaml").read_text())
        for key in ("dataset_path", "patient_summaries_path"):
            cfg["data"][key] = str(_REPO_ROOT / cfg["data"][key])
        cfg.update(
            model_ids=model_ids, output_dir=str(tmp_path / "out"),
            cache_dir=str(tmp_path / "cache"), n_bootstrap_resamples=20, n_permutations=20,
            perturbations={"drop_fields": ["labs"]},
        )
        path = tmp_path / "reasoning_config.yaml"
        path.write_text(yaml.safe_dump(cfg))
        code = run_reasoning.main(["--config", str(path), "--dry_run"])
        (folder,) = (tmp_path / "out").iterdir()
        index = json.loads((folder / "artifact_index.json").read_text())
        manifest = json.loads((folder / "run_manifest.json").read_text())
        return code, folder, index, manifest

    return _run


@pytest.fixture
def fail(monkeypatch):
    """Make the pipeline of the given models raise."""
    original = run_reasoning._run_model

    def _fail(*failing: str) -> None:
        def _run_model(model_id, **kwargs):
            if model_id in failing:
                raise RuntimeError("out of memory")
            return original(model_id=model_id, **kwargs)

        monkeypatch.setattr(run_reasoning, "_run_model", _run_model)

    return _fail


def _model_roles(suffix: str = "") -> set[str]:
    roles = [f"track3.scores.{c}" for c in CONDITIONS]
    roles += ["track3.perturbation_analysis", "track3.hypothesis_summary"]
    return {role + suffix for role in roles}


SHARED_ROLES = {"track3.shuffled_context_map", "track3.perturbation_map"}


def test_every_model_is_in_the_index(run):
    code, folder, index, manifest = run(MODELS)
    assert code == 0
    assert manifest["failed_model_ids"] == []
    assert set(index) == (
        SHARED_ROLES | _model_roles("@org__first") | _model_roles("@org__second")
    )
    for role, path in index.items():
        assert (folder / path).exists()
        if "@" in role:
            assert Path(path).parent.name == role.split("@")[1]


def test_one_model_keeps_the_plain_role_names(run):
    code, _, index, _ = run(MODELS[:1])
    assert code == 0
    assert set(index) == SHARED_ROLES | _model_roles()


@pytest.mark.parametrize("failing", MODELS)
def test_a_failed_model_gives_exit_code_1_and_the_other_still_runs(run, fail, failing):
    fail(failing)
    code, _, index, manifest = run(MODELS)
    (other,) = set(MODELS) - {failing}
    assert code == 1
    assert manifest["failed_model_ids"] == [failing]
    assert set(index) == SHARED_ROLES | _model_roles("@" + other.replace("/", "__"))


def test_a_run_whose_only_model_fails_gives_exit_code_1(run, fail):
    fail(MODELS[0])
    code, _, index, manifest = run(MODELS[:1])
    assert code == 1
    assert manifest["failed_model_ids"] == MODELS[:1]
    assert set(index) == SHARED_ROLES
