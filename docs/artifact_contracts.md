# Artifact Contracts

This document defines the required output artifacts for representation and reasoning runs. Every contract is machine-checkable via `tests/artifact_contracts/`.

## Common Artifacts (Required by All Runs)

| File | Format | Required keys / contents |
|------|--------|--------------------------|
| `run_manifest.json` | JSON | `run_id`, `timestamp_utc`, `track`, `protocol_version`, `python_version`, `config_path`, `output_dir`, `entry_command` |
| `resolved_config.yaml` | YAML | Full resolved config as used (after overlays and defaults) |
| `adapter_manifest.json` | JSON | `adapter_name`, `adapter_class`, `label_space`, `reference_aggregation_policy` |
| `artifact_index.json` | JSON | Object mapping canonical artifact roles to actual file paths |

## Adapter Manifest Contents

The `adapter_manifest.json` provides reproducibility metadata about the adapter:

```json
{
  "adapter_name": "paired_context_reasoning",
  "adapter_class": "adapters.paired_context.reasoning_adapter.PairedContextReasoningAdapter",
  "dataset_path": "examples/synthetic/dataset.xlsx",
  "patient_summaries_path": "examples/synthetic/patient_summaries.json",
  "mapping_file_path": "examples/synthetic/mapping.json",
  "label_space": {
    "behavioral_health": "Behavioral health",
    "diagnoses": "Diagnoses",
    "disabilities": "Disabilities",
    "infectious_diseases": "Infectious diseases",
    "genetics": "Genetics",
    "medications": "Medications",
    "sexual_reproductive_health": "Sexual and reproductive health",
    "social_determinants_of_health": "Social determinants of health",
    "violence": "Violence",
    "other": "Other"
  },
  "reference_aggregation_policy": "paired_physician_consensus",
  "row_counts": {
    "n_patients": 6,
    "n_items": 51,
    "n_patient_item_pairs": 126
  }
}
```

### Required Fields

| Field | Type | Description |
|-------|------|-------------|
| `adapter_name` | string | Human-readable adapter identifier |
| `adapter_class` | string | Fully qualified class path |
| `label_space` | object | `{canonical_key: display_label}` for all output dimensions |
| `reference_aggregation_policy` | string | How reference labels are aggregated |

### Optional Fields

| Field | Type | Description |
|-------|------|-------------|
| `dataset_path` | string | Path to primary dataset file |
| `patient_summaries_path` | string | Path to patient summaries JSON |
| `mapping_file_path` | string | Path to item mapping JSON |
| `row_counts` | object | Dataset size metadata |

## Track 1 Artifact Contract

| Canonical role | Expected path | Required | Contents |
|---------------|---------------|----------|----------|
| `track1.scores.context_free` | `scores/context_free_scores.csv` | if Stage 2 ran and at least two test patients have a context record | Same schema as Track 3's score files |
| `track1.scores.correct_context` | `scores/correct_context_scores.csv` | as above | Same schema |
| `track1.scores.shuffled_context` | `scores/shuffled_context_scores.csv` | as above | Same schema, plus `context_patient_id` |
| `track1.predictions.context_free` | `predictions/context_free_*.npy` or CSV | if produced (the built-in strategy does not) | (n_test, n_output_dim) float array |
| `track1.predictions.correct_context` | `predictions/correct_context_*.npy` or CSV | if produced (the built-in strategy does not) | (n_test, n_output_dim) float array |
| `track1.metrics.per_dimension` | `metrics/per_class_metrics.csv` or equivalent | yes | Columns: `output_dimension`, `metric_name`, `value` |
| `track1.run_summary` | `run_summary.json` | yes | Top-level metrics, thresholds |
| `track1.bundle` | `model/ensemble_bundle.joblib` | if produced | Serialized model ensemble |
| `track1.checkpoints` | `model/checkpoints/` | if produced | Per-fold training checkpoints |

Track 1's score files hold the predictions `context_specificity` is computed from: fold-pure Stage 1 scores without context, and the leave-pair-out heads' scores with the patient's own and the partner's context. The correct-context scores are therefore not the fold-pure Stage 2 predictions behind Track 1's other endpoints. `item_text` is the workbook's text, not the standardized one, so rows match those of Tracks 2 and 3. If several items of a patient were standardized to one, each has a row with the same scores, provided their ratings agree; if the ratings differ, preprocessing drops the items with a warning, and the files have no row for them. Rows without a prediction have empty scores.

Track 1's `run_manifest.json` also has a `cv` object recording the cross-validation splits: the `outer` and `inner` schemes (`scheme`, `n_splits`, `seed`), `n_outer_folds`, and per outer fold its `held_out_patient_ids`, `n_train`, `n_val`, and `inner_held_out_patient_ids` (the patients each Stage 1 inner fold holds out). `model/fold_manifest.json` lists each fold's `held_out_patient_ids` and `val_ix`, and maps every patient to the fold that held it out (`patient_to_fold`); `held_out_patient_id` is that fold's single patient under leave-one-patient-out and `null` when a fold holds out several.

## Track 3 Artifact Contract

| Canonical role | Expected path | Required | Contents |
|---------------|---------------|----------|----------|
| `track3.scores.context_free` | `scores/<slug>/context_free_scores.csv` | yes | Columns: `patient_id`, `item_text`, + one per output dimension |
| `track3.scores.correct_context` | `scores/<slug>/correct_context_scores.csv` | yes | Same schema |
| `track3.scores.shuffled_context` | `scores/<slug>/shuffled_context_scores.csv` | yes | Same schema |
| `track3.shuffled_context_map` | `shuffled_context_map.csv` | yes | Columns: `patient_id`, `item_text`, `context_patient_id` (whose context the pair got in the shuffled condition) |
| `track3.scores.<perturbation>` | `scores/<slug>/<perturbation>_scores.csv` | if configured | Same schema, for each perturbed context (`drop_<field>`, `reorder_fields`, `irrelevant_text`) and for paraphrased items (`paraphrased_context_free`, `paraphrased_correct_context`), whose `item_text` is still the dataset's. Pairs whose context the perturbation leaves unchanged, and items without a paraphrase, have no row |
| `track3.paraphrases` | `paraphrases.csv` | if configured | Columns: `item_text`, `paraphrase` (empty if the item has none). One row per distinct item |
| `track3.perturbation_map` | `perturbation_map.csv` | if the context is perturbed | One row per `condition` and `patient_id`: `changed` (was the context different from the correct one) and the non-empty `sections` in the order shown |
| `track3.perturbation_analysis` | `reports/<slug>/perturbation_analysis.csv` | if configured | One row per perturbation: `condition`, `compared_with` (`correct_context`, or `context_free` for `paraphrased_context_free`, whose alignment columns are empty), `expected` (`change` or `no change`), `n_patients`, `n_rows`; `movement`, `context_effect`, `movement_ratio` with `ratio_ci_lower`/`_upper`; `alignment_correct`, `alignment_perturbed`, `alignment_difference` with its CI, `alignment_p_value` and `alignment_p_holm`; `margin` and `within_margin` (empty where no change is not expected). Also a section of the report |
| `track3.hypothesis_summary` | `reports/<slug>/analysis_report.md` | yes | Endpoint results in markdown, under the names in `shared/endpoints.py` |
| `track3.run_summary` | `run_manifest.json` | yes | Includes `model_ids`, `failed_model_ids` (models whose run stopped with an error) and, for a dry run, `dry_run: true` |

If a run has several models in `model_ids`, every role whose path contains `<slug>` ends in `@<slug>`, for example `track3.scores.correct_context@org__model`, and there is no entry without the suffix. The slug is the model ID with `/` replaced by `__`. Roles shared by all models (`track3.shuffled_context_map`, `track3.perturbation_map`) have no suffix. If a model fails, the other models still run, the index lists the files that exist, and the run ends with exit code 1.

## Run Comparison (`scripts/compare_runs.py`)

| File | Contents |
|------|----------|
| `report.md` | The comparison as tables, with the runs, what differs in their setup, and how to read it |
| `endpoints.csv` | One row per `endpoint` and `run`: `estimate`, `ci_lower`, `ci_upper`, `p_value` (one-sided, the run's own test) |
| `differences.csv` | One row per `endpoint` and pair of runs `a`, `b`: `difference` (b − a), `ci_lower`, `ci_upper`, `p_value` (two-sided), `p_holm` |
| `run_comparison.json` | All of the above, with each run's folder, model, revision and number of scored rows |

## Column Constraints

Score CSVs and metric files MUST:

- Include output-dimension identifiers using **canonical machine keys** (e.g., `behavioral_health`), never display labels (e.g., `Behavioral Health`).
- Align with the `label_space` declared in `adapter_manifest.json`.

Display labels are surfaced through:
- The `label_space` mapping in `adapter_manifest.json`
- Report markdown files (human-readable)

## artifact_index.json

When existing filenames differ from canonical semantic roles, `artifact_index.json` provides the mapping:

```json
{
  "track3.scores.context_free": "scores/dry_run_example/context_free_scores.csv",
  "track3.scores.correct_context": "scores/dry_run_example/correct_context_scores.csv",
  "track3.scores.shuffled_context": "scores/dry_run_example/shuffled_context_scores.csv",
  "track3.hypothesis_summary": "reports/dry_run_example/analysis_report.md"
}
```

This allows downstream tools to locate artifacts by semantic role without hardcoding filenames.
