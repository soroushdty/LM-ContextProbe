# shared/evaluation/

**Canonical path:** `shared/evaluation/`

Shared evaluation logic usable by all evaluation tracks.

## Intended Contents

- `calibration.py` — Brier score and ECE calibration metrics
- `hypothesis_analyzer.py` — Track 3's endpoints (context sensitivity, directional alignment, class-level correspondence, context specificity)
- `dataset_comparison.py` — compares one model's endpoints between two datasets (distribution shift, [#6](https://github.com/soroushdty/LM-ContextProbe/issues/6)): difference B − A with a two-sample patient-cluster CI and a studentized permutation test; `scripts/compare_datasets.py` runs it on two runs' score files
- `report_generator.py` — evaluation report generation
