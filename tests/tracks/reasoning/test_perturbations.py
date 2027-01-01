"""Perturbed versions of the correct context (#2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from adapters.paired_context.context_adapter import (
    CONTEXT_FIELDS,
    PairedContextContextAdapter,
)
from shared.label_space import DEFAULT_LABEL_SPACE
from tracks.reasoning import run_reasoning
from tracks.reasoning.config_loader import ConfigError, load_config
from tracks.reasoning.context_builder import ContextBuilder, LabelLeakageError
from tracks.reasoning.llm_client import LLMClient
from tracks.reasoning.paraphrases import read_paraphrases
from tracks.reasoning.perturbations import (
    ALL_PERTURBATIONS,
    CONTEXT_PERTURBATIONS,
    DEFAULT_IRRELEVANT_LINES,
    IRRELEVANT_HEADING,
    Perturbations,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL = "some/model"
ALL_ON = {"drop_fields": "all", "reorder_fields": True, "irrelevant_text": True}
PARAPHRASED = ("paraphrased_context_free", "paraphrased_correct_context")

RECORD = {field: [f"{field} one", f"{field} two"] for field in CONTEXT_FIELDS}
SECTIONS = PairedContextContextAdapter.context_sections(RECORD)


# --- the perturbations -------------------------------------------------------


def test_all_perturbations_are_known_conditions():
    assert Perturbations.from_config(ALL_ON).conditions == CONTEXT_PERTURBATIONS
    with_items = Perturbations.from_config({**ALL_ON, "paraphrase_file": "p.csv"})
    assert with_items.conditions == ALL_PERTURBATIONS == (*CONTEXT_PERTURBATIONS, *PARAPHRASED)
    assert Perturbations.from_config(None).conditions == ()
    assert Perturbations.from_config({}).conditions == ()


def test_dropping_a_field_empties_it_and_changes_nothing_else():
    p = Perturbations.from_config({"drop_fields": ["labs"]})
    out = p.apply("drop_labs", "1", SECTIONS)
    assert dict(out)["LABS"] == ""
    assert [h for h, _ in out] == [h for h, _ in SECTIONS]
    assert [s for s in out if s[0] != "LABS"] == [s for s in SECTIONS if s[0] != "LABS"]
    # The same text as for a patient with nothing recorded there.
    without = {k: v for k, v in RECORD.items() if k != "labs"}
    assert PairedContextContextAdapter.render_sections(out) == (
        PairedContextContextAdapter.format_context(without)
    )


def test_reordering_keeps_every_section_and_always_moves_one():
    for patient in map(str, range(200)):
        two = SECTIONS[:2]
        p = Perturbations.from_config({"reorder_fields": True})
        assert p.apply("reorder_fields", patient, two) == two[::-1]
        out = p.apply("reorder_fields", patient, SECTIONS)
        assert out != SECTIONS and sorted(out) == sorted(SECTIONS)


def test_irrelevant_text_is_added_at_varying_places():
    p = Perturbations.from_config({"irrelevant_text": ["  Mind the step "]})
    places = set()
    for patient in map(str, range(200)):
        out = p.apply("irrelevant_text", patient, SECTIONS)
        added = (IRRELEVANT_HEADING, "- Mind the step")
        places.add(out.index(added))
        assert [s for s in out if s != added] == SECTIONS
    assert places == set(range(len(SECTIONS) + 1))


@pytest.mark.parametrize("condition", ["reorder_fields", "irrelevant_text"])
def test_draws_depend_on_the_seed_and_patient_only(condition):
    full = Perturbations.from_config(ALL_ON)
    alone = Perturbations.from_config({condition: True})
    other_seed = Perturbations.from_config({**ALL_ON, "seed": 7})
    patients = [str(i) for i in range(20)]
    draws = [full.apply(condition, i, SECTIONS) for i in patients]
    assert draws == [alone.apply(condition, i, SECTIONS) for i in patients]
    assert draws != [other_seed.apply(condition, i, SECTIONS) for i in patients]
    assert any(draw != draws[0] for draw in draws)


def test_apply_refuses_a_condition_the_run_does_not_have():
    with pytest.raises(ValueError, match="drop_labs"):
        Perturbations.from_config({"reorder_fields": True}).apply("drop_labs", "1", SECTIONS)
    with pytest.raises(ValueError, match="paraphrased_correct_context"):
        Perturbations.from_config({"paraphrase_file": "p.csv"}).apply(PARAPHRASED[1], "1", SECTIONS)


def test_added_text_is_checked_for_the_item():
    builder = ContextBuilder(context_records={"1": RECORD, "2": RECORD})
    p = Perturbations.from_config({"irrelevant_text": ["Ask about aspirin"]})
    with pytest.raises(LabelLeakageError, match="irrelevant_text"):
        builder.build_perturbed_sections("1", "Aspirin", "irrelevant_text", p)
    builder = ContextBuilder(context_records={"1": RECORD}, skip_label_leakage_check=True)
    assert builder.build_perturbed_sections("1", "Aspirin", "irrelevant_text", p)


def test_default_lines_do_not_name_a_class():
    text = " ".join(DEFAULT_IRRELEVANT_LINES).lower()
    for dim in DEFAULT_LABEL_SPACE:
        assert dim.display_name.lower() not in text


@pytest.mark.parametrize("section, message", [
    (["labs"], "mapping"),
    ({"drop": ["labs"]}, "Unknown 'perturbations' key"),
    ({"drop_fields": "labs"}, "list of fields"),
    ({"drop_fields": ["lab"]}, "Unknown context field.*lab"),
    ({"drop_fields": [["labs"]]}, "Unknown context field"),
    ({"reorder_fields": "yes please"}, "true or false"),
    ({"irrelevant_text": []}, "non-empty lines"),
    ({"irrelevant_text": ["ok", " "]}, "non-empty lines"),
    ({"seed": -1}, "seed"),
    ({"seed": True}, "seed"),
    ({"paraphrase_file": ""}, "path of a file"),
    ({"paraphrase_file": True}, "path of a file"),
    ({"equivalence_margin": 0}, "between 0 and 1"),
    ({"equivalence_margin": 20}, "between 0 and 1"),
    ({"equivalence_margin": True}, "between 0 and 1"),
    ({"equivalence_margin": "0.2"}, "between 0 and 1"),
])
def test_wrong_config_is_refused(section, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        Perturbations.from_config(section)
    cfg = yaml.safe_load((_REPO_ROOT / "configs/reasoning_config.yaml").read_text())
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump({**cfg, "perturbations": section}))
    with pytest.raises(ConfigError, match=message):
        load_config(path)


# --- a whole run -------------------------------------------------------------


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run Track 3 with a stand-in model; returns the run folder and the calls."""
    calls: list[dict] = []
    mock_call = LLMClient._call_dry_run

    def batch_call(self, items):
        calls.extend(items)
        out = []
        for item in items:
            response = mock_call(
                self, run_reasoning.PromptTemplate.get_prompt_hash(item["prompt"]), item["model_id"],
                item["condition"], item["patient_id"], item["item_text"], "2026-01-01T00:00:00Z",
            )
            response.backend = self._cfg["backend"]
            # Scores that differ between prompts, always the same for one prompt.
            draws = np.random.default_rng(int(response.prompt_hash[:8], 16)).integers(0, 21, 10)
            response.raw_text = json.dumps(
                {k: d / 20 for k, d in zip(DEFAULT_LABEL_SPACE.keys(), draws, strict=True)})
            out.append(response)
        return out

    monkeypatch.setattr(LLMClient, "batch_call", batch_call)
    base = yaml.safe_load((_REPO_ROOT / "configs/reasoning_config.yaml").read_text())
    summaries = json.loads((_REPO_ROOT / base["data"]["patient_summaries_path"]).read_text())

    def _run(perturbations, records=summaries, expect=0):
        calls.clear()
        context_path = tmp_path / "summaries.json"
        context_path.write_text(json.dumps(records))
        cfg = json.loads(json.dumps(base))
        cfg["data"]["dataset_path"] = str(_REPO_ROOT / cfg["data"]["dataset_path"])
        cfg["data"]["patient_summaries_path"] = str(context_path)
        cfg.update(
            model_ids=[MODEL], output_dir=str(tmp_path / "out"), cache_dir=str(tmp_path / "cache"),
            n_bootstrap_resamples=20, n_permutations=20, perturbations=perturbations,
        )
        path = tmp_path / "cfg.yaml"
        path.write_text(yaml.safe_dump(cfg))
        before = set((tmp_path / "out").glob("run_*"))
        assert run_reasoning.main(["--config", str(path)]) == expect
        (folder,) = set((tmp_path / "out").glob("run_*")) - before
        return folder, list(calls)

    _run.summaries = summaries
    return _run


def _scores(folder: Path) -> dict[str, pd.DataFrame]:
    paths = (folder / "scores" / LLMClient.model_id_slug(MODEL)).glob("*_scores.csv")
    return {p.name.removesuffix("_scores.csv"): pd.read_csv(p, dtype=str) for p in paths}


def test_run_scores_every_perturbed_context(run):
    folder, calls = run(ALL_ON)
    assert len(calls) == 30 * 13
    scores = _scores(folder)
    assert set(scores) == {"context_free", "correct_context", "shuffled_context", *CONTEXT_PERTURBATIONS}
    for df in scores.values():
        pd.testing.assert_frame_equal(
            df[["patient_id", "item_text"]], scores["correct_context"][["patient_id", "item_text"]])

    prompts = {(c["condition"], c["patient_id"], c["item_text"]): c["prompt"] for c in calls}
    for (condition, pid, item), prompt in prompts.items():
        correct = prompts[("correct_context", pid, item)]
        if condition == "drop_summary":
            assert prompt == correct.replace(run.summaries[pid]["summary"], "")
        if condition in CONTEXT_PERTURBATIONS:
            assert prompt != correct and f"ITEM: {item}\n" in prompt

    index = json.loads((folder / "artifact_index.json").read_text())
    for condition in CONTEXT_PERTURBATIONS:
        assert (folder / index[f"track3.scores.{condition}"]).exists()
    manifest = json.loads((folder / "run_manifest.json").read_text())
    assert manifest["perturbed_conditions"] == list(CONTEXT_PERTURBATIONS)
    table = pd.read_csv(folder / index["track3.perturbation_map"])
    assert len(table) == 6 * 10 and table["changed"].all()
    row = table[table["condition"] == "drop_labs"].iloc[0]
    assert row["sections"].split() == [f for f in CONTEXT_FIELDS if f != "labs"]


def test_run_compares_the_perturbed_scores_with_the_correct_context(run):
    folder, _ = run({**ALL_ON, "equivalence_margin": 0.3})
    index = json.loads((folder / "artifact_index.json").read_text())
    table = pd.read_csv(folder / index["track3.perturbation_analysis"]).set_index("condition")
    assert list(table.index) == list(CONTEXT_PERTURBATIONS)
    assert set(table.index[table["expected"] == "no change"]) == {"reorder_fields", "irrelevant_text"}
    assert set(table["margin"].dropna()) == {0.3}
    assert (table["n_rows"] == 30).all() and (table["n_patients"] == 6).all()

    scores = _scores(folder)
    values = {c: df[DEFAULT_LABEL_SPACE.keys()].astype(float) for c, df in scores.items()}
    moved = (values["drop_labs"] - values["correct_context"]).abs().to_numpy().mean()
    effect = (values["correct_context"] - values["context_free"]).abs().to_numpy().mean()
    assert table.loc["drop_labs", "movement_ratio"] == pytest.approx(moved / effect)

    report = (folder / index["track3.hypothesis_summary"]).read_text()
    assert "### Perturbations" in report and "lies below 0.3" in report


def test_answers_are_cached_and_left_out_when_not_asked_for(run):
    run(ALL_ON)
    folder, calls = run({"reorder_fields": True})
    assert calls == []
    assert set(_scores(folder)) == {
        "context_free", "correct_context", "shuffled_context", "reorder_fields"}

    folder, calls = run(None)
    assert calls == []
    assert set(_scores(folder)) == {"context_free", "correct_context", "shuffled_context"}
    slug = LLMClient.model_id_slug(MODEL)
    assert pd.read_csv(folder / "scores" / slug / "errors.csv").empty
    assert not (folder / "perturbation_map.csv").exists()
    assert not (folder / "reports" / slug / "perturbation_analysis.csv").exists()
    assert "Perturbed" not in (folder / "reports" / slug / "analysis_report.md").read_text()

    # Another seed changes the prompt, so the cached answer is not used.
    _, calls = run({"irrelevant_text": True, "seed": 9})
    assert {c["condition"] for c in calls} == {"irrelevant_text"}


def test_empty_field_is_not_scored_again(run):
    run({"drop_fields": ["labs"]})
    records = json.loads(json.dumps(run.summaries))
    records["2"]["labs"] = []
    folder, calls = run({"drop_fields": ["labs"]}, records)
    # The answer cached when the patient still had labs is not reported either.
    assert "2" not in {c["patient_id"] for c in calls if c["condition"] == "drop_labs"}
    scores = _scores(folder)
    assert set(scores["drop_labs"]["patient_id"]) == {"1", "3", "4", "5", "6"}
    assert "2" in set(scores["correct_context"]["patient_id"])
    analysis = pd.read_csv(next((folder / "reports").rglob("perturbation_analysis.csv")))
    assert analysis["n_patients"].tolist() == [5]
    table = pd.read_csv(folder / "perturbation_map.csv", dtype={"patient_id": str})
    assert table.set_index("patient_id")["changed"].to_dict() == {
        str(i): i != 2 for i in range(1, 7)}


def test_leaking_text_stops_the_run_before_any_call(run):
    folder, _ = run(None)
    item = _scores(folder)["context_free"]["item_text"].iloc[0]
    _, calls = run({"irrelevant_text": [f"Ask about {item}"]}, expect=1)
    assert calls == []


# --- paraphrased items -------------------------------------------------------

EXAMPLE = _REPO_ROOT / "examples/synthetic/paraphrases.csv"


def _write(path: Path, rows: dict[str, str]) -> Path:
    pd.DataFrame(rows.items(), columns=["item_text", "paraphrase"]).to_csv(path, index=False)
    return path


def _log(folder: Path) -> str:
    return (folder / "log.txt").read_text()


def test_run_scores_the_paraphrased_items(run):
    folder, calls = run({**ALL_ON, "paraphrase_file": str(EXAMPLE)})
    assert len(calls) == 30 * 15
    texts = read_paraphrases(EXAMPLE)
    prompts = {(c["condition"], c["patient_id"], c["item_text"]): c["prompt"] for c in calls}
    for (condition, pid, item), prompt in prompts.items():
        if condition in PARAPHRASED:
            original = prompts[(condition.removeprefix("paraphrased_"), pid, item)]
            assert prompt == original.replace(f"ITEM: {item}\n", f"ITEM: {texts[item]}\n") != original

    scores = _scores(folder)
    for condition in PARAPHRASED:
        # Rows keep the dataset's item, so they match the other files.
        pd.testing.assert_frame_equal(
            scores[condition][["patient_id", "item_text"]],
            scores["correct_context"][["patient_id", "item_text"]])

    index = json.loads((folder / "artifact_index.json").read_text())
    used = pd.read_csv(folder / index["track3.paraphrases"]).set_index("item_text")["paraphrase"]
    assert used.to_dict() == texts
    manifest = json.loads((folder / "run_manifest.json").read_text())
    assert manifest["perturbed_conditions"] == list(ALL_PERTURBATIONS)
    # The map is about contexts, which a paraphrase leaves as they are.
    contexts = pd.read_csv(folder / index["track3.perturbation_map"])
    assert set(contexts["condition"]) == set(CONTEXT_PERTURBATIONS)

    table = pd.read_csv(folder / index["track3.perturbation_analysis"]).set_index("condition")
    assert list(table.index) == list(ALL_PERTURBATIONS)
    assert (table.loc[list(PARAPHRASED), "expected"] == "no change").all()
    assert table["compared_with"].to_dict() == {
        c: "context_free" if c == PARAPHRASED[0] else "correct_context" for c in ALL_PERTURBATIONS}
    values = {c: df[DEFAULT_LABEL_SPACE.keys()].astype(float) for c, df in scores.items()}
    effect = (values["correct_context"] - values["context_free"]).abs().to_numpy().mean()
    for condition in PARAPHRASED:
        original = values[condition.removeprefix("paraphrased_")]
        moved = (values[condition] - original).abs().to_numpy().mean()
        assert table.loc[condition, "movement_ratio"] == pytest.approx(moved / effect)


def test_an_item_without_a_paraphrase_is_left_out(run, tmp_path):
    path = _write(tmp_path / "p.csv", {
        "Insomnia disorder": "Trouble sleeping", "Lives alone": "", "Not in the data": "Absent"})
    folder, calls = run({"paraphrase_file": str(path)})
    asked = {(c["patient_id"], c["item_text"]) for c in calls if c["condition"] in PARAPHRASED}
    assert asked == {("3", "Insomnia disorder"), ("6", "Insomnia disorder")}
    assert len(calls) == 30 * 3 + 4
    log = _log(folder)
    assert "28 of 29 items have no paraphrase" in log and "'Not in the data'" in log
    assert not (folder / "perturbation_map.csv").exists()
    analysis = pd.read_csv(next((folder / "reports").rglob("perturbation_analysis.csv")))
    assert analysis["n_rows"].tolist() == [2, 2]

    # Only a changed paraphrase is asked again.
    _write(path, {"Insomnia disorder": "Poor sleep", "Lives alone": "Nobody else at home"})
    _, calls = run({"paraphrase_file": str(path)})
    assert len(calls) == 6
    # Without the file, the cached answers are not reported.
    folder, calls = run(None)
    assert calls == [] and not set(_scores(folder)) & set(PARAPHRASED)
    assert not (folder / "paraphrases.csv").exists()


@pytest.mark.parametrize("rows, message", [
    (None, "not found"),
    ({"Not in the data": "Absent"}, "no paraphrase for any item"),
    # Patient 1's context says this, so it would give the item away.
    ({"Lives alone": "peer support"}, "peer support"),
])
def test_an_unusable_file_stops_the_run_before_any_call(run, tmp_path, rows, message):
    path = tmp_path / "p.csv"
    if rows is not None:
        _write(path, rows)
    folder, calls = run({"paraphrase_file": str(path)}, expect=1)
    assert calls == [] and message in _log(folder)
