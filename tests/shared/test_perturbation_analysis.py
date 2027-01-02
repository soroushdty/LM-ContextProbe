"""Tests for shared.evaluation.perturbation_analysis and its simulation (#2)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from shared.evaluation.perturbation_analysis import (
    analyze_perturbations,
    movement_ratio,
)
from shared.evaluation.report_generator import ReportGenerator
from shared.simulation import SimulationDesign, simulate_study

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "simulate_perturbations.py"
FAST = {"n_bootstrap": 50, "n_permutations": 200}


@pytest.fixture(scope="module")
def study():
    design = SimulationDesign(scenario="aligned", effect=1.0, n_patients=8, items_per_patient=20)
    return simulate_study(design, np.random.default_rng(0))


def _analyze(study, perturbed, **kwargs):
    return analyze_perturbations(
        study.patient_ids, study.context_free_scores, study.correct_context_scores, perturbed,
        study.delta_reference, **{**FAST, **kwargs},
    )


# --- movement_ratio ----------------------------------------------------------


def test_ratio_and_interval_match_the_formula():
    a, b = np.array([1.0, 2.0, 4.0]), np.array([10.0, 12.0, 11.0])
    ratio, lo, hi = movement_ratio(a, b)
    assert ratio == pytest.approx(7 / 33)
    se = np.sqrt(3 / 2 * sum((x - ratio * y) ** 2 for x, y in zip(a, b, strict=True))) / 7
    assert np.log(hi / ratio) == pytest.approx(stats.t.ppf(0.975, 2) * se)
    assert lo * hi == pytest.approx(ratio ** 2)


def test_ratio_edge_cases():
    assert np.isnan(movement_ratio(np.ones(3), np.zeros(3))).all()
    assert np.isnan(movement_ratio(np.array([]), np.array([]))).all()
    assert movement_ratio(np.zeros(3), np.ones(3)) == (0.0, 0.0, 0.0)
    ratio, lo, hi = movement_ratio(np.ones(1), np.full(1, 4.0))
    assert ratio == 0.25 and np.isnan([lo, hi]).all()


# --- analyze_perturbations ---------------------------------------------------


def test_identical_scores_show_no_change(study):
    (r,) = _analyze(study, {"same": study.correct_context_scores}, no_change_expected=["same"])
    assert r["movement_ratio"] == 0 and r["within_margin"] is True
    assert r["alignment_difference"] == 0 and r["alignment_p_value"] == 1


def test_losing_the_context_is_a_movement_of_one_and_less_alignment(study):
    records = _analyze(
        study, {"none": study.context_free_scores, "other": study.shuffled_context_scores},
        no_change_expected=["none"],
    )
    none, other = records
    assert none["movement_ratio"] == pytest.approx(1)
    assert none["within_margin"] is False and none["margin"] == 0.2
    # Scores that never move have no direction.
    assert np.isnan(none["alignment_perturbed"]) and np.isnan(none["alignment_p_holm"])
    # No claim is tested where a change is expected.
    assert other["within_margin"] is None and np.isnan(other["margin"])
    assert other["alignment_difference"] < 0 and other["alignment_ci_upper"] < 0
    assert other["alignment_p_value"] < 0.05


def test_margin_decides_on_the_whole_interval(study):
    scores = study.correct_context_scores.copy()
    scores[::4] = study.shuffled_context_scores[::4]
    (r,) = _analyze(study, {"p": scores}, no_change_expected=["p"])
    assert r["ratio_ci_lower"] < r["movement_ratio"] < r["ratio_ci_upper"]
    middle = (r["movement_ratio"] + r["ratio_ci_upper"]) / 2
    for margin, shown in ((middle, False), (r["ratio_ci_upper"] + 1e-6, True)):
        (again,) = _analyze(study, {"p": scores}, no_change_expected=["p"], margin=margin)
        assert again["within_margin"] is shown


def test_only_rows_scored_in_all_conditions_count(study):
    scores = study.shuffled_context_scores.copy()
    scores[study.patient_ids == 3] = np.nan
    scores[0, 2] = np.nan
    keep = ~np.isnan(scores).any(axis=1)
    (r,) = _analyze(study, {"p": scores})
    assert (r["n_patients"], r["n_rows"]) == (7, keep.sum()) == (7, 139)
    cf, cc = study.context_free_scores[keep], study.correct_context_scores[keep]
    assert r["context_effect"] == pytest.approx(np.abs(cc - cf).mean())
    assert r["movement"] == pytest.approx(np.abs(scores[keep] - cc).mean())
    moved = (study.delta_reference[keep] != 0) & (np.abs(cc - cf) > 1e-9)
    agree = np.sign(cc - cf) == np.sign(study.delta_reference[keep])
    assert r["alignment_correct"] == pytest.approx(agree[moved].mean())


def test_a_condition_without_scores_is_reported_empty(study):
    nothing = np.full_like(study.correct_context_scores, np.nan)
    empty, other = _analyze(
        study, {"p": nothing, "q": study.shuffled_context_scores}, no_change_expected=["p"]
    )
    assert empty["n_rows"] == 0 and np.isnan(empty["movement_ratio"])
    assert empty["within_margin"] is None
    # It does not count in the adjustment of the others.
    assert other["alignment_p_holm"] == other["alignment_p_value"]


def test_a_paraphrased_item_is_compared_with_the_same_condition(study):
    cf, cc = study.context_free_scores, study.correct_context_scores
    own = {"cc2": "cf2"}
    # Wording that adds the same amount with and without context changes no shift.
    free, correct = _analyze(study, {"cf2": cf + 0.01, "cc2": cc + 0.01}, own_context_free=own)
    assert (free["compared_with"], correct["compared_with"]) == ("context_free", "correct_context")
    assert free["movement"] == pytest.approx(0.01) and correct["movement"] == pytest.approx(0.01)
    assert free["context_effect"] == correct["context_effect"] == pytest.approx(np.abs(cc - cf).mean())
    assert correct["alignment_perturbed"] == correct["alignment_correct"]
    assert correct["alignment_difference"] == 0
    # Measured from the original item, every cell would have moved up.
    (wrong,) = _analyze(study, {"cc2": cc + 0.01})
    assert wrong["alignment_perturbed"] != wrong["alignment_correct"]
    # Scores without context have no alignment and do not count in the adjustment.
    assert all(np.isnan(v) for k, v in free.items() if k.startswith("alignment"))
    assert correct["alignment_p_holm"] == correct["alignment_p_value"]


def test_a_paraphrased_item_needs_both_its_conditions(study):
    cf, cc = study.context_free_scores.copy(), study.correct_context_scores
    cf[study.patient_ids == 3] = np.nan
    free, correct = _analyze(study, {"cf2": cf, "cc2": cc}, own_context_free={"cc2": "cf2"})
    assert free["n_patients"] == correct["n_patients"] == 7


# --- the report --------------------------------------------------------------


def test_report_section_only_with_perturbations(study):
    records = _analyze(
        study,
        {"reorder_fields": study.correct_context_scores, "drop_labs": study.shuffled_context_scores},
        no_change_expected=["reorder_fields"],
    )

    def report(**kwargs):
        return ReportGenerator({}, {}, {}, {}, "m", "t", **kwargs)._build_report()

    assert report() == report(perturbation_results=None)
    assert "Perturbations" not in report()
    text = report(perturbation_results=records)
    rows = [line for line in text.splitlines() if line.startswith("| reorder_fields |")]
    assert rows[0].endswith("| no change | 0.0000 | [0.0000, 0.0000] | yes |")
    dropped = next(line for line in text.splitlines() if line.startswith("| drop_labs |"))
    assert dropped.endswith("| — |")
    assert "lies below 0.2" in text
    assert "paraphrased" not in text


def test_report_gives_no_agreement_for_an_item_without_context(study):
    records = _analyze(
        study, {"cf2": study.context_free_scores, "cc2": study.correct_context_scores},
        no_change_expected=["cf2", "cc2"], own_context_free={"cc2": "cf2"},
    )
    text = ReportGenerator({}, {}, {}, {}, "m", "t", perturbation_results=records)._build_report()
    lines = text.splitlines()
    assert sum(line.startswith("| cf2 |") for line in lines) == 1
    assert sum(line.startswith("| cc2 |") for line in lines) == 2
    assert "the shift is measured from the paraphrased item without context" in text


# --- the simulation ----------------------------------------------------------


def test_simulation_script_writes_its_tables(tmp_path):
    spec = importlib.util.spec_from_file_location("simulate_perturbations", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    amount = module.noise_for(0.2, "even", 200)
    data = module.draw(
        module.replace(module.ALIGNED, n_patients=200), "jitter", amount, "even",
        np.random.default_rng(1),
    )
    assert module.analyze(data, 2, 2)["movement_ratio"] == pytest.approx(0.2, rel=0.05)

    # In this process: a pool could not import the module loaded above.
    class Serial:
        def __init__(self, _): ...
        def __enter__(self): return self
        def __exit__(self, *_): ...
        def map(self, f, jobs, chunksize): return [f(j) for j in jobs]
        def starmap(self, f, jobs, chunksize): return [f(*j) for j in jobs]

    module.Pool = Serial
    assert module.main([
        "--out", str(tmp_path), "--patients", "6", "--ratios", "0.1", "--reps", "3",
        "--n-bootstrap", "10", "--n-permutations", "10", "--truth-patients", "20",
    ]) == 0
    movement = pd.read_csv(tmp_path / "movement.csv")
    alignment = pd.read_csv(tmp_path / "alignment.csv")
    assert set(movement["spread"]) == set(module.SPREADS) and (movement["n_reps"] == 3).all()
    assert set(alignment["case"]) == set(module.ALIGNMENT)
