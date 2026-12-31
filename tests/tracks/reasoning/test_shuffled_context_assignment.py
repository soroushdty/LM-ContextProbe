"""How Track 3 assigns shuffled contexts: per item, or by context-swap pair (#12)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from shared.cv import context_swap_groups, context_swap_partners
from tracks.reasoning.config_loader import ConfigError, load_config
from tracks.reasoning.context_builder import ContextBuilder
from tracks.reasoning.run_reasoning import _build_shuffled_context_map, main

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PATIENTS = [str(i) for i in range(1, 13)]


def _builder() -> ContextBuilder:
    return ContextBuilder(
        context_records={p: {"summary": f"Snapshot of {p}."} for p in _PATIENTS},
        patient_ids=_PATIENTS,
    )


def _rows() -> tuple[np.ndarray, np.ndarray]:
    pids = np.repeat(np.array(_PATIENTS, dtype=object), 3)
    items = np.array([f"item {i}" for i in range(pids.size)], dtype=object)
    return pids, items


def _config(tmp_path: Path, **overrides) -> Path:
    cfg = yaml.safe_load((_REPO_ROOT / "configs/reasoning_config.yaml").read_text())
    cfg["backend"] = "dry_run"
    for key in ("output_dir", "cache_dir", "scores_dir", "reports_dir"):
        cfg[key] = str(tmp_path / key)
    cfg.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_paired_gives_every_item_the_partner_of_the_other_tracks():
    builder = _builder()
    pids, items = _rows()
    texts = _build_shuffled_context_map(builder, pids, items, seed=123, assignment="paired")
    partner = context_swap_partners(context_swap_groups(range(1, 13), seed=123))
    donors = builder.get_shuffled_id_map()
    assert len(donors) == len(pids)
    for pid, item in zip(pids, items):
        assert donors[(pid, item)] == str(partner[int(pid)])
        assert f"Snapshot of {partner[int(pid)]}." in texts[(pid, item)]


def test_per_item_is_the_default_and_draws_for_every_item():
    pids, items = _rows()
    default, explicit = _builder(), _builder()
    _build_shuffled_context_map(default, pids, items, seed=123)
    _build_shuffled_context_map(explicit, pids, items, seed=123, assignment="per_item")
    donors = default.get_shuffled_id_map()
    assert donors == explicit.get_shuffled_id_map()
    assert max(len({d for (p, _), d in donors.items() if p == pid}) for pid in _PATIENTS) > 1


def test_unknown_assignment_is_rejected(tmp_path):
    pids, items = _rows()
    with pytest.raises(ValueError, match="assignment"):
        _build_shuffled_context_map(_builder(), pids, items, seed=1, assignment="pair")
    with pytest.raises(ConfigError, match="shuffled_context_assignment"):
        load_config(_config(tmp_path, shuffled_context_assignment="pair"))


def test_config_without_the_key_uses_per_item(tmp_path):
    path = _config(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    del cfg["shuffled_context_assignment"]
    path.write_text(yaml.safe_dump(cfg))
    assert load_config(path)["shuffled_context_assignment"] == "per_item"


def test_own_context_is_rejected():
    with pytest.raises(ValueError, match="own shuffled context"):
        _builder().build_context_from("1", "item", 1)


@pytest.mark.parametrize("assignment", ["per_item", "paired"])
def test_run_saves_the_map(tmp_path, monkeypatch, assignment):
    monkeypatch.chdir(_REPO_ROOT)
    path = _config(tmp_path, shuffled_context_assignment=assignment)
    assert main(["--config", str(path), "--dry_run", "--model", "dry_run_example"]) == 0

    (run,) = (tmp_path / "output_dir").iterdir()
    manifest = json.loads((run / "run_manifest.json").read_text())
    assert manifest["shuffled_context_assignment"] == assignment
    assert manifest["shuffled_context_seed"] == 123
    index = json.loads((run / "artifact_index.json").read_text())
    saved = pd.read_csv(run / index["track3.shuffled_context_map"], dtype=str)
    scores = pd.read_csv(next(run.rglob("shuffled_context_scores.csv")), dtype=str)
    assert set(zip(saved.patient_id, saved.item_text)) == set(zip(scores.patient_id, scores.item_text))
    assert (saved.patient_id != saved.context_patient_id).all()
    if assignment == "paired":
        partner = context_swap_partners(context_swap_groups(saved.patient_id.tolist(), seed=123))
        assert saved.context_patient_id.tolist() == [partner[p] for p in saved.patient_id]
