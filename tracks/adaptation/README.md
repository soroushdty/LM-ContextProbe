# tracks/adaptation/

Track 2: can the context shift be learned from labelled cases and carried over to new patients? This is the analogue of a physician learning from supervised case experience ([#13](https://github.com/soroushdty/LM-ContextProbe/issues/13)).

```bash
python main.py --track adaptation -- --config configs/adaptation_config.yaml
```

**Status:** available: the `item_mean` baseline, fine-tuning (`fine_tune`) and the learning curve.

## What it does

1. Loads the paired rows and the training sheet through the paired-context adapter (`load_adaptation_dataset`).
2. Deals patients into random pairs, with one group of three if the count is odd (`shuffled_context_seed`). Each patient's shuffled context is its partner's. Cross-validation (`cv.outer`) holds out whole pairs (`shared/cv/context_swap.py`).
3. For each fold, fits a scorer on training-fold patients only:
   - context-free examples: the training sheet's consensus labels (item alone);
   - correct-context examples: the paired rows' correct-context labels, with the patient's own context.
4. Scores the held-out patients' paired rows under Track 3's three conditions: item alone, own context, and the partner's context. Since the partner is held out too, the model has seen neither context. `check_no_leakage` enforces both rules for every fold.
5. Computes the endpoints with Track 3's analysis (`shared/evaluation/`).
6. Optionally, the learning curve (below).

## Learning curve

How does alignment with the physicians grow with the number of patients the model learned from? With

```yaml
learning_curve:
  n_patients: [2, 4, 8]   # training patients per fold
  repeats: 1              # new random patient orders
  seed: null              # null: global_seed
```

every fold's scorer is retrained on *m* of that fold's training patients, for each *m*, and scores the same held-out patients as the main run. The endpoints are computed on those scores as in the main run. Each fold takes its patients in a random order, seeded per repeat and fold, so a larger *m* adds patients to a smaller one. Sizes above the smallest fold's number of training patients are dropped with a warning. The main run, with all training patients, is the last point, labelled "all".

Each point costs one fine-tune per fold, so the curve multiplies the run time by about the number of sizes × repeats. Its p-values are not corrected for the number of points; read it as a description. The main run's endpoints are the confirmatory results.

## Scorers

| `scorer.name` | What it learns |
|---|---|
| `item_mean` | Each item's mean training label, separately with and without context. It ignores what the context says, so it is a non-specific model: `context_specificity` is null by construction. A baseline, and a pipeline check that needs no model. |
| `fine_tune` | A Hugging Face model (encoder or decoder) with one sigmoid output per class, fine-tuned on the fold's examples with binary cross-entropy against the consensus labels. Every fold starts from the same base model and is seeded with `global_seed` + fold. `method: lora` trains low-rank adapters and the head (`pip install 'lm-contextprobe[adaptation]'`); `method: full` trains every weight. The input is the item, then `Patient context:` and the context; long inputs lose the end of the context, never the item. Settings are listed in `configs/adaptation_config.yaml`. |

**Saved adapters are trained on patient data.** With `save_adapters: true` (the default for LoRA), each fold's adapters are written to `adapters/fold_<k>/`. A fine-tuned model can memorize parts of its training data, so treat them with the same care as the patient contexts.

## Outputs (in `output/adaptation/run_*/`)

- `scores/{context_free,correct_context,shuffled_context}_scores.csv`: Track 3's score format, plus `fold`, and `context_patient_id` for the shuffled condition.
- `folds.csv`: each patient's fold and context partner.
- `endpoints.json`: the four endpoint results.
- `learning_curve.csv` and `learning_curve.png`: one row per repeat and size (estimates, 95% CIs, p-values of the four endpoints) and the main run (`full`), with the figure.
- `adapters/fold_<k>/`: LoRA adapters and head per fold (`fine_tune` with `method: lora`).
- `run_manifest.json` (with each fold's held-out patients, training size, losses and the model's parameter counts), `adapter_manifest.json`, `artifact_index.json`, `resolved_config.yaml`, `log.txt`.

## Modules

- `examples.py`: training and evaluation examples per fold, and the leakage check.
- `scorers.py`: the `Scorer` protocol, the `item_mean` baseline, and the registry.
- `fine_tune.py`: the `fine_tune` scorer.
- `pipeline.py`: fit and score the folds, and compute the endpoints.
- `learning_curve.py`: the learning curve and its figure.
- `runner.py`: the CLI.
