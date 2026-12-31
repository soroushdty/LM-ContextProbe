"""Tests for shared.evaluation.run_comparison and scripts/compare_runs.py (#12)."""
from __future__ import annotations

import importlib.util
import itertools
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
    evaluate,
    patient_totals,
)
from shared.evaluation.run_comparison import (
    _swap_p_values,
    common_rows,
    compare_runs,
    endpoint_p_values,
    holm,
)
from shared.simulation import SimulationDesign, simulate_candidates

_REPO_ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ("context_free", "correct_context", "shuffled_context")


def _runs(*models, n_patients=8, items=12, seed=0) -> dict[str, EndpointData]:
    designs = [
        SimulationDesign(scenario=s, effect=e, n_patients=n_patients, items_per_patient=items)
        for s, e in models
    ]
    studies = simulate_candidates(designs, np.random.default_rng(seed))
    return {
        f"run{i}": EndpointData(
            patient_ids=s.patient_ids,
            context_free=s.context_free_scores,
            correct_context=s.correct_context_scores,
            shuffled_context=s.shuffled_context_scores,
            delta_reference=s.delta_reference,
            category_keys=list(s.category_names),
        )
        for i, s in enumerate(studies)
    }


def _by(records, endpoint):
    return [r for r in records if r["endpoint"] == endpoint]


# --- simulate_candidates -----------------------------------------------------


def test_candidates_share_the_dataset_but_not_the_scores():
    a, b = simulate_candidates(
        [SimulationDesign(scenario="aligned", effect=0.5, n_patients=7)] * 2,
        np.random.default_rng(1),
    )
    for name in ("patient_ids", "reference_context_free", "reference_correct_context",
                 "shuffled_patient_ids"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.context_free_scores, b.context_free_scores)
    # One partner per patient, never the patient itself.
    pairs = set(zip(a.patient_ids.tolist(), a.shuffled_patient_ids.tolist(), strict=True))
    assert len(pairs) == 7 and all(p != q for p, q in pairs)


def test_candidates_must_describe_one_dataset():
    with pytest.raises(ValueError, match="n_patients"):
        simulate_candidates(
            [SimulationDesign(n_patients=6), SimulationDesign(n_patients=8)],
            np.random.default_rng(0),
        )


# --- compare_runs ------------------------------------------------------------


def test_only_rows_scored_by_every_run_are_compared():
    runs = _runs(("aligned", 0.5), ("unrelated", 0.0))
    shuffled = runs["run0"].shuffled_context.copy()
    shuffled[3, 0] = np.nan
    free = runs["run1"].context_free.copy()
    free[[3, 40]] = np.nan
    runs["run0"] = replace(runs["run0"], shuffled_context=shuffled)
    runs["run1"] = replace(runs["run1"], context_free=free)

    n = len(shuffled)
    for data in common_rows(runs).values():
        assert len(data.patient_ids) == len(data.delta_reference) == n - 2
    result = compare_runs(runs, n_bootstrap=20, n_permutations=20)
    assert result["n_rows"] == n - 2
    keep = np.setdiff1d(np.arange(n), [3, 40])
    subset = {
        label: replace(d, **{f: np.asarray(getattr(d, f))[keep] for f in
                             ("patient_ids", "delta_reference", *CONDITIONS)})
        for label, d in runs.items()
    }
    assert compare_runs(subset, n_bootstrap=20, n_permutations=20) == result


def test_misaligned_or_disjoint_runs_are_refused():
    runs = _runs(("aligned", 0.5), ("unrelated", 0.0))
    with pytest.raises(ValueError, match="at least two"):
        compare_runs({"a": runs["run0"]})
    other = replace(runs["run1"], delta_reference=runs["run1"].delta_reference + 0.1)
    with pytest.raises(ValueError, match="same rows"):
        compare_runs({"a": runs["run0"], "b": other})
    empty = replace(runs["run1"], context_free=np.full_like(runs["run1"].context_free, np.nan))
    with pytest.raises(ValueError, match="No row"):
        compare_runs({"a": runs["run0"], "b": empty})


def test_estimates_and_differences_agree_with_the_endpoint_statistics():
    runs = _runs(("aligned", 0.5), ("unrelated", 0.0), ("nonspecific", 0.5))
    result = compare_runs(runs, n_bootstrap=100, n_permutations=100)
    expected = {k: evaluate(patient_totals(d).sum(axis=0), len(d.category_keys))
                for k, d in runs.items()}
    for name in ENDPOINTS:
        for r in _by(result["estimates"], name):
            assert r["estimate"] == pytest.approx(float(expected[r["run"]][name]))
            assert r["ci_lower"] <= r["estimate"] <= r["ci_upper"]
        diffs = _by(result["differences"], name)
        assert [(d["a"], d["b"]) for d in diffs] == list(itertools.combinations(runs, 2))
        for d in diffs:
            assert d["difference"] == pytest.approx(
                float(expected[d["b"]][name] - expected[d["a"]][name]))
            assert d["p_holm"] >= d["p_value"]


def test_identical_runs_do_not_differ():
    run = _runs(("aligned", 0.5))["run0"]
    for d in compare_runs({"a": run, "b": run}, n_bootstrap=50, n_permutations=300)["differences"]:
        assert (d["difference"], d["ci_lower"], d["ci_upper"]) == (0.0, 0.0, 0.0)
        assert d["p_value"] == 1.0


def test_order_of_the_runs_only_changes_the_sign():
    runs = _runs(("aligned", 0.5), ("unrelated", 0.0))
    ab = compare_runs(runs, n_bootstrap=50, n_permutations=256)["differences"]
    ba = compare_runs(dict(reversed(runs.items())), n_bootstrap=50, n_permutations=256)["differences"]
    for x, y in zip(ab, ba, strict=True):
        assert x["difference"] == pytest.approx(-y["difference"])
        assert x["p_value"] == y["p_value"]  # 8 patients: exact


def test_pairing_narrows_the_interval():
    """Runs that share their errors differ less than their separate CIs suggest."""
    base = _runs(("aligned", 0.5), n_patients=10)["run0"]
    rng = np.random.default_rng(0)
    other = replace(base, correct_context=np.where(
        rng.random(base.correct_context.shape) < 0.05, base.context_free, base.correct_context))
    result = compare_runs({"a": base, "b": other}, n_bootstrap=300, n_permutations=50)
    diff = _by(result["differences"], "directional_alignment")[0]
    own = _by(result["estimates"], "directional_alignment")[0]
    assert diff["ci_upper"] - diff["ci_lower"] < 0.6 * (own["ci_upper"] - own["ci_lower"])


def test_large_difference_reaches_the_smallest_exact_p_value():
    runs = _runs(("unrelated", 0.0), ("aligned", 2.0), n_patients=6, items=40)
    d = _by(compare_runs(runs, n_bootstrap=50, n_permutations=64)["differences"],
            "directional_alignment")[0]
    assert d["p_value"] == 2 / 2 ** 6


def test_class_correspondence_test_ignores_a_runs_scale():
    runs = _runs(("aligned", 0.5), ("unrelated", 0.0))
    a, b = (patient_totals(d) for d in runs.values())
    n_classes = len(runs["run0"].category_keys)
    scaled = b.copy()
    scaled[:, -n_classes:] *= 0.1
    p, q = (
        _swap_p_values(a, x, n_classes, 256, np.random.default_rng(0))["class_correspondence"]
        for x in (b, scaled)
    )
    assert p == q


def test_undefined_endpoints_have_no_interval_or_p_value():
    runs = _runs(("aligned", 0.5), ("unrelated", 0.0))
    still = replace(runs["run1"], correct_context=runs["run1"].context_free,
                    shuffled_context=runs["run1"].context_free)
    result = compare_runs({"a": runs["run0"], "b": still}, n_bootstrap=50, n_permutations=50)
    d = _by(result["differences"], "directional_alignment")[0]
    assert all(np.isnan(d[k]) for k in ("difference", "ci_lower", "ci_upper", "p_value", "p_holm"))


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    adjusted = holm([0.02, float("nan"), 0.5])
    assert adjusted[0] == pytest.approx(0.04) and np.isnan(adjusted[1])
    assert adjusted[2] == pytest.approx(0.5)


# --- scripts/compare_runs.py -------------------------------------------------


@pytest.fixture(scope="module")
def script():
    import sys

    spec = importlib.util.spec_from_file_location(
        "compare_runs_script", _REPO_ROOT / "scripts" / "compare_runs.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def _write_scores(folder: Path, rows: pd.DataFrame, keys, seed, model, partner=None):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for cond in CONDITIONS:
        df = rows.copy()
        df[keys] = np.round(rng.random((len(df), len(keys))), 2)
        df["model_id"] = model
        if partner and cond == "shuffled_context":
            df["context_patient_id"] = df["patient_id"].map(partner)
        df.to_csv(folder / f"{cond}_scores.csv", index=False)


@pytest.fixture
def same_model(tmp_path):
    """The folders of one model run in all three tracks, with random scores."""
    from adapters.paired_context.column_map import PairedContextColumnMap
    from adapters.paired_context.reasoning_adapter import PairedContextReasoningAdapter

    example = _REPO_ROOT / "configs" / "reasoning_config.yaml"
    cfg = yaml.safe_load(example.read_text(encoding="utf-8"))
    data = cfg["data"]
    if not Path(data["dataset_path"]).is_absolute():
        data["dataset_path"] = str(_REPO_ROOT / data["dataset_path"])
    paired = PairedContextReasoningAdapter(
        dataset_path=Path(data["dataset_path"]), patient_summaries_path=None,
        class_cols=list(data["classes"]), column_map=PairedContextColumnMap.from_config(data),
        mismatch_error=False, class_definitions=data.get("class_definitions"),
    ).load_reasoning_dataset()
    keys = list(paired.canonical_category_names)
    rows = pd.DataFrame({"patient_id": paired.patient_ids.astype(str),
                         "item_text": paired.item_texts.astype(str)})
    patients = sorted(rows["patient_id"].unique())
    partner = dict(zip(patients, patients[1:] + patients[:1], strict=True))

    root = tmp_path / "same_model"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "reasoning_config.yaml").write_text(yaml.safe_dump({"data": data}))

    def add(track, name, seed, resolved, sub="scores", version="2"):
        run = root / track / name
        in_file = track != "reasoning"
        _write_scores(run / sub, rows, keys, seed, "org/model", partner if in_file else None)
        if not in_file:
            rows.assign(context_patient_id=rows["patient_id"].map(partner)).to_csv(
                run / "shuffled_context_map.csv", index=False)
        (run / "run_manifest.json").write_text(
            json.dumps({"track": track, "protocol_version": version}))
        (run / "resolved_config.yaml").write_text(yaml.safe_dump(resolved))
        return run

    add("representation", "run_1", 1, {"llm_revision": "abc"})
    add("adaptation", "run_1", 2, {"scorer": {"revision": "abc"}})
    add("reasoning", "run_1", 3, {"model_revision": "abc", "backend": "local_transformers"},
        sub="scores/org_model")
    return root, add


def test_same_model_report(script, same_model, capsys):
    root, add = same_model
    # A newer dry run, and a newer run that stopped before writing scores.
    add("reasoning", "run_2", 4, {"model_revision": "abc", "backend": "dry_run"},
        sub="scores/org_model")
    (root / "adaptation" / "run_2").mkdir()

    args = ["--same-model", str(root), "--n-bootstrap", "50", "--n-permutations", "64"]
    assert script.main(args) == 0
    out = root / "comparison"
    result = json.loads((out / "run_comparison.json").read_text())
    assert [Path(r["folder"]).name for r in result["meta"]["runs"]] == ["run_1"] * 3
    assert [r["revision"] for r in result["meta"]["runs"]] == ["abc"] * 3
    assert result["meta"]["setup_differences"] == []
    assert result["n_rows"] == result["meta"]["n_dataset_rows"]
    assert len(pd.read_csv(out / "endpoints.csv")) == 4 * 3
    assert len(pd.read_csv(out / "differences.csv")) == 4 * 3
    report = (out / "report.md").read_text()
    assert "adaptation − representation" in report and "p (Holm)" in report
    assert "differ in more than" not in report
    assert report in capsys.readouterr().out


def test_own_p_values_are_the_endpoint_analysis(script, same_model):
    root, _ = same_model
    args = ["--same-model", str(root), "--n-bootstrap", "20", "--n-permutations", "64"]
    assert script.main(args) == 0
    data = script.load_endpoint_data(
        root / "configs" / "reasoning_config.yaml", root / "adaptation" / "run_1" / "scores")
    expected = endpoint_p_values(data, n_permutations=64)
    table = pd.read_csv(root / "comparison" / "endpoints.csv")
    table = table[table["run"] == "adaptation"].set_index("endpoint")["p_value"]
    for name in ENDPOINTS:
        assert table[name] == pytest.approx(expected[name])


def test_differences_in_setup_are_reported(script, same_model, tmp_path):
    root, add = same_model
    run = add("adaptation", "run_9", 5, {"scorer": {"revision": "other"}}, version="1")
    path = run / "scores" / "shuffled_context_scores.csv"
    df = pd.read_csv(path, dtype=str)
    df.loc[0, "context_patient_id"] = "someone else"
    df.to_csv(path, index=False)
    assert script.main([
        "--config", str(root / "configs" / "reasoning_config.yaml"),
        "--run", f"frozen={root / 'representation' / 'run_1'}", "--run", f"tuned={run}",
        "--out", str(tmp_path / "cmp"), "--n-bootstrap", "20", "--n-permutations", "20",
    ]) == 0
    notes = json.loads((tmp_path / "cmp" / "run_comparison.json").read_text())["meta"][
        "setup_differences"]
    assert len(notes) == 3
    assert "revisions" in notes[0] and "protocol versions" in notes[1]
    assert "1 of" in notes[2]
    report = (tmp_path / "cmp" / "report.md").read_text()
    assert "differ in more than" in report and "p (Holm)" not in report


def test_unusable_runs_are_refused(script, same_model, tmp_path, capsys):
    root, add = same_model
    config = ["--config", str(root / "configs" / "reasoning_config.yaml"),
              "--out", str(tmp_path / "cmp")]
    good = f"a={root / 'representation' / 'run_1'}"
    dry = add("reasoning", "run_2", 4, {"backend": "dry_run"}, sub="scores/org_model")
    several = add("reasoning", "run_3", 5, {}, sub="scores/m1")
    (several / "scores" / "m2").mkdir()
    for name in script._SCORE_FILES:
        (several / "scores" / "m2" / name).write_bytes((several / "scores" / "m1" / name).read_bytes())
    for run, message in [
        (f"b={dry}", "dry run"), (f"b={several}", "several models"),
        (f"b={tmp_path}", "No score files"), (f"a={dry}", "own label"),
    ]:
        assert script.main([*config, "--run", good, "--run", run]) == 1
        assert message in capsys.readouterr().err
    assert not (tmp_path / "cmp").exists()
