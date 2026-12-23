"""Tests for shared.evaluation.dataset_comparison and scripts/compare_datasets.py (#6)."""
from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from shared.evaluation.dataset_comparison import (
    ENDPOINTS,
    EndpointData,
    compare_datasets,
    evaluate,
    patient_totals,
)
from shared.evaluation.hypothesis_analyzer import HypothesisAnalyzer
from shared.simulation import SimulationDesign, simulate_study

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _data(scenario="aligned", effect=0.5, n_patients=12, items=15, seed=0) -> EndpointData:
    s = simulate_study(
        SimulationDesign(scenario=scenario, effect=effect, n_patients=n_patients, items_per_patient=items),
        np.random.default_rng(seed),
    )
    return EndpointData(
        patient_ids=s.patient_ids,
        context_free=s.context_free_scores,
        correct_context=s.correct_context_scores,
        shuffled_context=s.shuffled_context_scores,
        delta_reference=s.delta_reference,
        category_keys=list(s.category_names),
    )


@pytest.mark.parametrize("scenario, effect", [("aligned", 0.5), ("unrelated", 0.0), ("attenuated", 0.25)])
def test_statistics_match_the_endpoint_analysis(scenario, effect):
    d = _data(scenario, effect, seed=3)
    sc = d.shuffled_context.copy()
    sc[[2, 7, 30]] = np.nan  # Track 3 leaves rows without shuffled scores out of some statistics
    d = replace(d, shuffled_context=sc)
    est = evaluate(patient_totals(d).sum(axis=0), len(d.category_keys))

    class Subset:
        def __init__(self, pids):
            self.patient_ids = pids
            self.category_names = d.category_keys

    cfg = {"n_bootstrap_resamples": 20, "n_permutations": 20}
    analyzer = HypothesisAnalyzer(Subset(d.patient_ids), cfg)
    h1 = analyzer.compute_h1(d.context_free, d.correct_context, sc)
    h2 = analyzer.compute_h2(d.context_free, d.correct_context, d.delta_reference, sc)
    h3 = analyzer.compute_h3(d.context_free, d.correct_context, d.delta_reference)
    keep = ~np.isnan(sc).any(axis=1)
    h4 = HypothesisAnalyzer(Subset(d.patient_ids[keep]), cfg).compute_h4(
        d.context_free[keep], d.correct_context[keep], sc[keep], d.delta_reference[keep]
    )
    assert est["context_sensitivity"] == pytest.approx(h1["mean_abs_delta_difference"], abs=1e-12)
    assert est["directional_alignment"] == pytest.approx(h2["sign_agreement_rate"], abs=1e-12)
    assert est["class_correspondence"] == pytest.approx(h3["pearson_r"], abs=1e-12)
    assert est["context_specificity"] == pytest.approx(h4["sign_agreement_difference"], abs=1e-12)


def test_identical_datasets_show_no_difference():
    d = _data()
    res = compare_datasets(d, d, n_bootstrap=200, n_permutations=200, seed=1)
    for name in ENDPOINTS:
        assert res[name]["difference"] == 0.0
        assert res[name]["p_value"] == 1.0
        assert res[name]["ci_lower"] <= 0.0 <= res[name]["ci_upper"]


def test_detects_a_planted_shift_in_alignment():
    a = _data("unrelated", 0.0, n_patients=20, seed=1)
    b = _data("aligned", 1.0, n_patients=20, seed=2)
    res = compare_datasets(a, b, n_bootstrap=300, n_permutations=500, seed=1)
    da = res["directional_alignment"]
    assert da["difference"] > 0.15
    assert da["ci_lower"] > 0
    assert da["p_value"] < 0.01
    assert res["directional_alignment"]["n_patients_b"] == 20


def test_different_classes_skip_class_correspondence():
    a = _data(seed=1)
    b = replace(_data(seed=2), category_keys=[f"k{i}" for i in range(len(a.category_keys))])
    res = compare_datasets(a, b, n_bootstrap=100, n_permutations=100, seed=0)
    assert np.isnan(res["class_correspondence"]["difference"])
    assert res["class_correspondence"]["note"] == "datasets have different classes"
    assert np.isfinite(res["directional_alignment"]["difference"])


def test_test_holds_its_level_with_unequal_datasets():
    """Same design, 8 patients x 10 items vs 30 x 30: the null holds."""
    p_values = []
    for rep in range(40):
        a = _data("aligned", 0.5, n_patients=8, items=10, seed=100 + rep)
        b = _data("aligned", 0.5, n_patients=30, items=30, seed=200 + rep)
        res = compare_datasets(a, b, n_bootstrap=100, n_permutations=200, seed=rep)
        p_values.append(res["directional_alignment"]["p_value"])
    assert np.mean(np.array(p_values) < 0.05) <= 0.15


def test_no_valid_rows_is_an_error():
    d = _data()
    bad = replace(d, correct_context=np.full_like(d.correct_context, np.nan))
    with pytest.raises(ValueError, match="No rows"):
        patient_totals(bad)


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "compare_datasets", _REPO_ROOT / "scripts" / "compare_datasets.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_on_the_example_dataset(tmp_path):
    """Two runs on the example dataset: one with scores near the reference, one unrelated."""
    from adapters.paired_context.column_map import PairedContextColumnMap
    from adapters.paired_context.reasoning_adapter import PairedContextReasoningAdapter

    cfg = yaml.safe_load((_REPO_ROOT / "configs" / "adaptation_config.yaml").read_text())
    cfg["data"]["dataset_path"] = str(_REPO_ROOT / cfg["data"]["dataset_path"])
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    paired = PairedContextReasoningAdapter(
        cfg["data"]["dataset_path"], None, cfg["data"]["classes"],
        PairedContextColumnMap.from_config(cfg["data"]),
    ).load_reasoning_dataset()
    keys = list(paired.canonical_category_names)
    rng = np.random.default_rng(0)

    def write(folder: Path, cf, cc, sc):
        folder.mkdir()
        for name, scores in (("context_free", cf), ("correct_context", cc), ("shuffled_context", sc)):
            df = pd.DataFrame(scores, columns=keys)
            df.insert(0, "item_text", paired.item_texts)
            df.insert(0, "patient_id", paired.patient_ids.astype(str))
            # Shuffle the rows: the script matches by (patient_id, item_text).
            df.sample(frac=1, random_state=1).to_csv(folder / f"{name}_scores.csv", index=False)

    n, c = paired.survey_consensus.shape
    noise = lambda: rng.normal(0, 0.02, (n, c))  # noqa: E731
    write(tmp_path / "close", paired.survey_consensus, paired.interview_consensus + noise(),
          paired.survey_consensus + noise())
    write(tmp_path / "unrelated", paired.survey_consensus, paired.survey_consensus + noise(),
          paired.survey_consensus + noise())

    script = _load_script()
    out = tmp_path / "out"
    assert script.main([
        "--config-a", str(config_path), "--scores-a", str(tmp_path / "close"),
        "--config-b", str(config_path), "--scores-b", str(tmp_path / "unrelated"),
        "--out", str(out), "--n-bootstrap", "200", "--n-permutations", "300",
        "--label-a", "close", "--label-b", "unrelated",
    ]) == 0
    result = json.loads((out / "dataset_comparison.json").read_text())
    da = result["endpoints"]["directional_alignment"]
    assert da["a"] > 0.9 and da["b"] < da["a"]
    assert result["meta"]["difference"] == "unrelated - close"
    table = pd.read_csv(out / "dataset_comparison.csv")
    assert list(table["endpoint"]) == list(ENDPOINTS)
    assert {"close", "unrelated"} <= set(table.columns)
