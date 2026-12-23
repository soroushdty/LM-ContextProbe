# tracks/adaptation/

Track 2: can the context shift be learned from labelled cases and carried over to new patients? This is the analogue of a physician learning from supervised case experience ([#13](https://github.com/soroushdty/LM-ContextProbe/issues/13)).

```bash
python main.py --track adaptation -- --config configs/adaptation_config.yaml
```

**Status:** the pipeline runs end to end with the `item_mean` baseline. Fine-tuning a language model and the learning curve are planned.

## What it does

1. Loads the paired rows and the training sheet through the paired-context adapter (`load_adaptation_dataset`).
2. Deals patients into random pairs, with one group of three if the count is odd (`shuffled_context_seed`). Each patient's shuffled context is its partner's. Cross-validation (`cv.outer`) holds out whole pairs (`shared/cv/context_swap.py`).
3. For each fold, fits a scorer on training-fold patients only:
   - context-free examples: the training sheet's consensus labels (item alone);
   - correct-context examples: the paired rows' correct-context labels, with the patient's own context.
4. Scores the held-out patients' paired rows under Track 3's three conditions: item alone, own context, and the partner's context. Since the partner is held out too, the model has seen neither context. `check_no_leakage` enforces both rules for every fold.
5. Computes the endpoints with Track 3's analysis (`shared/evaluation/`).

## Scorers

| `scorer.name` | What it learns |
|---|---|
| `item_mean` | Each item's mean training label, separately with and without context. It ignores what the context says, so it is a non-specific model: `context_specificity` is null by construction. A baseline, and a pipeline check that needs no model. |

## Outputs (in `output/adaptation/run_*/`)

- `scores/{context_free,correct_context,shuffled_context}_scores.csv`: Track 3's score format, plus `fold`, and `context_patient_id` for the shuffled condition.
- `folds.csv`: each patient's fold and context partner.
- `endpoints.json`: the four endpoint results.
- `run_manifest.json`, `adapter_manifest.json`, `artifact_index.json`, `resolved_config.yaml`, `log.txt`.

## Modules

- `examples.py`: training and evaluation examples per fold, and the leakage check.
- `scorers.py`: the `Scorer` protocol and the scorers.
- `runner.py`: the CLI.
