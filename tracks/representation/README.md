# tracks/representation/

Track 1: Representation learning pipeline.

This track covers the full representation learning workflow for clinical context-shift evaluation, including:

- **`training/`** — Ensemble training pipeline (LOPO-CV, stage1/stage2 models, calibration, threshold tuning)
- **`models/`** — Model class definitions (`EnsemblePredictor`, `MultiLabelModel`, `ModelRegistry`, `Preprocessor`, `ConstantCalibrator`)
- **`statistical/`** — Statistical analysis pipeline (`directional_alignment` and `brier_improvement` tests, reporting, metrics)
- **`condition_scores.py`** — Writes `scores/{context_free,correct_context,shuffled_context}_scores.csv` in the format of Tracks 2 and 3 (see [`docs/artifact_contracts.md`](../../docs/artifact_contracts.md#track-1-artifact-contract))

## Canonical path

`tracks/representation/`
