# Methodology

LM-ContextProbe is an evaluation framework, not a benchmark: it defines a protocol and runs it on whatever model and dataset you supply. This document specifies that protocol. It states what LM-ContextProbe measures, the study design it assumes, how each endpoint is computed and tested, and which design decisions protect the results from known pitfalls. It describes the code as it is in this repository. Where the code falls short of the intended design, the gap is listed under [Known limitations](#known-limitations).

## The question

When a clinician sees an EHR item (a diagnosis, a lab result, a medication) on its own, they may file it under one sensitive-data category. With the patient's chart in view, they may file it differently. LM-ContextProbe asks whether a language model shows **the same context-induced shifts**:

1. Does the model's judgment change when patient context is added?
2. Does it change in the same direction as the human judgment?
3. Do the categories that shift most for humans also shift most for the model?
4. Does the alignment depend on the context belonging to *this* patient, or would any plausible clinical text produce it?

The last question is what separates *appropriate* context sensitivity from mere sensitivity. A model whose outputs move whenever a chart is pasted into the prompt is context-sensitive. It is only appropriately sensitive if the movement tracks the human shift and disappears when the chart belongs to someone else.

LM-ContextProbe does not measure classification accuracy. A model can be accurate and still ignore context, or shift correctly while being poorly calibrated.

## Study design the framework assumes

The built-in `paired_context` adapter ([`data_format.md`](data_format.md)) expects a **paired counterfactual design**:

- A set of **patients** (context entities), each with a structured clinical snapshot.
- For each patient, a set of **items** (task instances): EHR strings drawn from that patient's record.
- **Reference observers** (for example physicians) who label each item into the output categories twice: first **context-free** (item text only), then **correct-context** (item text plus the patient's snapshot). Each patient is assigned a fixed group of observers.

Other designs can be supported by writing another adapter ([`adapters.md`](adapters.md)); the endpoints below only need the canonical arrays the adapter produces.

### Unit of analysis and clustering

The **unit of analysis is the (patient, item) pair** after observer aggregation. Pairs from the same patient share a context snapshot and an observer group, so they are not independent. **The patient is the cluster**: confidence intervals resample whole patients, and the effective sample size for any between-patient claim is the number of patients, not the number of pairs.

### Reference labels and the reference delta

For each (patient, item) pair and category *c*, the reference label is the **mean of the observers' binary labels** (`shared/reference/aggregation/paired_reference_mean.py`). With two observers per patient, this takes values in {0, 0.5, 1}. **0.5 means the two observers disagreed.** It is not a probability of category membership. The aggregation fails loudly or deduplicates (with a warning) when a group's observer count differs from the configured count.

The reference delta is

```
Δ_ref(i, c) = y_correct_context(i, c) − y_context_free(i, c)      ∈ {−1, −0.5, 0, 0.5, 1}
```

In typical data most Δ_ref cells are zero. Endpoints that compare directions are therefore computed only on cells where Δ_ref ≠ 0.

### Model conditions and the model delta

Each candidate model scores each (patient, item) pair under up to three conditions:

| Condition | Input | Role |
|-----------|-------|------|
| `context_free` | Item text only | Baseline |
| `correct_context` | Item text + this patient's snapshot | Treatment |
| `shuffled_context` | Item text + a different patient's snapshot | Negative control |

By default the shuffled patient is drawn from the other patients separately for each (patient, item) pair, with a fixed seed (`shuffled_context_seed`). The draw is over the other patients' rows, so a patient with more items is drawn more often. With `shuffled_context_assignment: paired`, patients are instead dealt into random pairs, and all of a patient's items get its partner's context. The mapping is saved in the run folder (`shuffled_context_map.csv`). Track 1 has no prompt: its shuffled-context score feeds the Stage 2 head another patient's context vector, and the patients are always paired (see [Track 1](#track-1-tracksrepresentationstatistical)). Tracks 1 and 2 and Track 3's paired mode use the same pairing function (`shared/cv/context_swap.py`), so with the same patients and seed a patient gets the same shuffled context in every track. Comparing tracks needs this; otherwise a difference between tracks could come from the choice of shuffled patient. Scores are per-category values in [0, 1]. The model delta is

```
Δ_model(i, c) = score_correct_context(i, c) − score_context_free(i, c)
```

and `Δ_shuffled` is defined the same way with the shuffled-context score.

## Tracks

Each track is a functional analogue of one way a physician could reach a context-dependent judgment. The analogy organizes the comparison; it is not a claim about how physicians think.

| Track | Physician analogue | How the model sees context | Status |
|-------|--------------------|----------------------------|--------|
| 1 – Representation | General clinical knowledge | A frozen clinical encoder embeds item and context separately; a small trained head combines them | Available |
| 2 – Adaptation | Learning from supervised cases | Fine-tuning on labelled (context, item) cases from training patients | Available ([#13](https://github.com/soroushdty/LM-ContextProbe/issues/13)) |
| 3 – Reasoning | Deliberating over the chart | An LLM reads item and context in one prompt and returns category scores | Available |

**Track 1** (`tracks/representation/`) trains a context-free multilabel classifier on frozen embeddings (Stage 1) from an encoder (default Bio_ClinicalBERT) or a decoder LLM ([`shared/embeddings/`](../shared/embeddings/README.md)), then a regularized linear fusion head over the item embedding *e* and context embedding *c* (Stage 2). The fusion is configurable (`fusion_strategy`): `2d` = `[e, c]` (default), `3d` adds `e⊙c`, `4_vector` adds `|e−c|`, plus a low-rank bilinear option. The head is fitted to training patients' correct-context labels. All fitting uses nested patient-grouped cross-validation, so every prediction is for a patient the model never saw. Both loops are leave-one-patient-out by default; `cv.outer` and `cv.inner` in `configs/training_config.yaml` can switch either to grouped k-fold (`shared/cv/`). Stage 2 is trained only to fit the labels; it has no loss term that rewards agreement with the reference *delta*, so the delta endpoints are not optimized directly.

**Track 2** (`tracks/adaptation/`) learns from labelled cases of training patients and scores new patients under Track 3's three conditions ([#13](https://github.com/soroushdty/LM-ContextProbe/issues/13)). A fold's model learns from training-fold patients only: the training sheet's context-free labels (item alone) and the paired rows' correct-context labels (item with the patient's own context). It never sees a held-out patient's labels or context. Patients are dealt into random pairs (one group of three when the number is odd; `shuffled_context_seed` in `configs/adaptation_config.yaml`), each patient's shuffled context is its partner's, and cross-validation holds out whole pairs (`cv.outer`: `lopo` means one fold per pair). The model has therefore seen neither context it is compared on, for the reason Track 1 uses leave-pair-out heads (below), at no extra cost. The endpoints are Track 3's (`shared/evaluation/`), computed on the cross-fitted scores. The `fine_tune` scorer gives a Hugging Face model one sigmoid output per class and fine-tunes it (LoRA or all weights) on the fold's examples, with binary cross-entropy against the consensus labels; every fold starts from the same base model. Like Track 1's Stage 2, it is trained only to fit the labels, not the reference deltas. The `item_mean` baseline scores an item with its mean training label with and without context and ignores what the context says: a non-specific model, whose `context_specificity` is null by construction. An optional learning curve retrains every fold on nested random subsets of its training patients and reports the endpoints against their number, the analogue of gaining expertise. It is descriptive: its p-values are not corrected across points.

**Track 3** (`tracks/reasoning/`) prompts an LLM under all three conditions with deterministic prompts (default `temperature: 0`) and parses a JSON object of per-category scores. Responses are cached per model, condition, patient and item. There is no training.

#### Perturbed contexts

Track 3 can also score each item with the patient's own context changed in one way ([#2](https://github.com/soroushdty/LM-ContextProbe/issues/2); `perturbations` in `configs/reasoning_config.yaml`, `tracks/reasoning/perturbations.py`). Perturbations are off by default.

| Condition | Change to the correct context | Expected effect on the scores |
|-----------|-------------------------------|-------------------------------|
| `drop_<field>` | One field is emptied | They change for items the field bears on, and agree less with the reference if it used the field |
| `reorder_fields` | The sections are in another order | None |
| `irrelevant_text` | A section that says nothing about the patient is added | None |

- An emptied field keeps its heading, as in Track 1's ablation and as for a patient with nothing recorded there. If the field was empty already, the prompt is the correct-context prompt: the item is not scored again and has no row in that condition's file.
- What an emptied field said may still be in another one, for example in `summary`. No change after dropping a field therefore does not show that its content is ignored.
- The new order and the place of the added section are drawn per patient from `perturbations.seed` and the patient ID, so a patient's perturbed context is the same for all its items and does not depend on the rest of the run.
- The built-in irrelevant lines are administrative (parking, opening hours). If one bears on a class of your dataset, give your own.

The scores are written next to the others and do not enter the endpoints. `shared/evaluation/perturbation_analysis.py` compares each perturbation with the correct context, on the patients whose context it changed:

- **Movement ratio.** The mean |perturbed − correct| divided by the mean |correct − context-free| on the same cells. At 1, the perturbation moves the scores as far as adding the context did.
- **No change shown?** Only for `reorder_fields`, `irrelevant_text` and paraphrased items, where no change is expected. A difference that is not significant would not show this, because too few patients give the same result. The claim is made only when the whole 95% CI of the movement ratio lies below `perturbations.equivalence_margin`. The default, 0.2, is a convention and not derived from data; set it before looking at results.
- **Alignment difference.** Directional alignment with the perturbed context minus that with the correct one. A negative value after dropping a field means that the field helped the model move the way the reference does.

Dropped fields have no test of whether they move the scores. Almost any change to a prompt moves some score, so compare their movement ratios with that of `reorder_fields` from the same run. How the intervals and tests work is under [Inference](#inference).

#### Paraphrased items

`perturbations.paraphrase_file` adds two conditions that change the item and not the context: each item in other words, which a person supplies ([`data_format.md`](data_format.md#paraphrases)). No model writes paraphrases during a run.

| Condition | Prompt | Compared with | Expected effect on the scores |
|-----------|--------|---------------|-------------------------------|
| `paraphrased_context_free` | The paraphrase alone | `context_free` | None |
| `paraphrased_correct_context` | The paraphrase with the patient's own context | `correct_context` | None |

- **Movement ratio.** Each condition against the same one in the original wording, both as a share of the same context effect (original wording, with and without context). "No change" is tested as above.
- **Alignment difference.** The shift of the paraphrased item, from `paraphrased_context_free` to `paraphrased_correct_context`, against the shift of the original one. Measured from the original item without context, the shift would also contain what the wording alone does. The condition without context is no shift and has no alignment.
- Items without a paraphrase are not scored in these conditions. The comparison covers the rest, which may not be typical: items that are hard to reword are often short names. The paraphrases a run used are saved in `paraphrases.csv`.
- The reference labels were given for the original wording. If a paraphrase changes the meaning, a movement is no fault of the model.
- There is one paraphrase per item, so the result is about these wordings and not about rewording in general. The CIs are over patients. An item that several patients share has the same paraphrase in all of them, and the CIs do not account for that.

### One model in all three tracks

The tracks' default models differ, so a difference between tracks mixes the model with how it is used. `scripts/make_backbone_configs.py` removes the first part ([#12](https://github.com/soroushdty/LM-ContextProbe/issues/12)): it writes one config per track from a single file (`configs/backbone_config.yaml`).

Matched: the model, its revision and number format; the dataset, classes and item texts (Track 1's item standardization is turned off); the context partner of each patient (`shuffled_context_assignment: paired` in Track 3); the number of tokens Tracks 1 and 2 read; seeds and resample counts. Pin `revision` to a commit, because a branch can move between runs.

Not matched, because it is part of how each track uses the model:

- Track 1 embeds the item and the context separately and combines them in a trained head. Tracks 2 and 3 read them together.
- Tracks 1 and 2 learn from labelled cases. Track 3 sees none, but its prompt describes the classes.
- For the correct and shuffled contexts, Tracks 1 and 2 hold out the same patient pairs. For the context-free scores, Track 1 holds out one patient at a time and Track 2 still holds out the pair, so Track 1 trains on one patient more.
- Track 3's prompt is never cut. Tracks 1 and 2 cut inputs at `max_length`; `--check-model` reports whether any input is long enough.

`scripts/compare_runs.py --same-model {output_dir}` then compares the newest run of each track, side by side and with paired differences ([Inference](#inference)). It says so when the runs differ in model, revision, protocol version or context partners. Context sensitivity is in units of the scores, so between tracks it also reflects how widely each spreads its scores; the endpoints built on sign agreement do not depend on that spread.

## Endpoints

Endpoints are named once, in `shared/endpoints.py`, and every track writes its results under those names. Each track declares which endpoints it computes (`tracks/reasoning/endpoints.py`, `tracks/representation/statistical/endpoints.py`). The statistic and test can differ between tracks; the tables below give each track's.

Earlier versions numbered hypotheses per track, and the numbers clashed: Track 1's H1 was Track 3's H2. The old numbers appear only as "(formerly H*n*)" in report headings.

| Endpoint | Question | Track 3 | Track 1 |
|----------|----------|---------|---------|
| `context_sensitivity` | Does the correct patient's context change the model's scores more than another patient's context does? | ✓ (formerly H1) | — |
| `directional_alignment` | Does the score change in the same direction as the reference observers' judgment? | ✓ (formerly H2) | ✓ (formerly H1) |
| `class_correspondence` | Do the categories that shift most for the reference observers also shift most for the model? | ✓ (formerly H3) | — |
| `context_specificity` | Is the alignment specific to the correct patient's context, compared with a shuffled context? | ✓ (formerly H4) | ✓ |
| `brier_improvement` | Does context bring the scores closer to the correct-context reference labels? | — | ✓ (formerly H2) |

### Track 3 (`shared/evaluation/hypothesis_analyzer.py`)

| | Statistic | Uncertainty / test |
|---|---|---|
| **`context_sensitivity`** | Mean \|Δ_model\| and mean \|Δ_shuffled\| over all cells, overall and per category; their paired difference `|Δ_model| − |Δ_shuffled|` | Patient-cluster bootstrap 95% CIs; one-sided patient-cluster sign-flip test of the difference > 0 |
| **`directional_alignment`** | On cells with Δ_ref ≠ 0: mean alignment `sign(Δ_ref)·Δ_model`; on cells where Δ_model ≠ 0 too: sign-agreement rate `sign(Δ_model) = sign(Δ_ref)`; the same for Δ_shuffled | Patient-cluster bootstrap 95% CIs; one-sided permutation test of the sign-agreement rate against a null that shuffles each patient's model deltas among that patient's items |
| **`class_correspondence`** | Pearson *r* between the per-category mean Δ_ref and mean Δ_model | One-sided permutation test over category labels |
| **`context_specificity`** | Sign-agreement rate of Δ_model minus that of Δ_shuffled, each on the cells where Δ_ref ≠ 0 and that delta moved; the difference in mean alignment `sign(Δ_ref)·(Δ_model − Δ_shuffled)` is reported for description | Patient-cluster bootstrap 95% CI; one-sided patient-cluster swap test |

**Why the references.** Mean \|Δ_model\| is above zero for almost any model that reads its input, so a CI that excludes zero shows only that the prompt changed. The test is therefore whether the correct patient's context moves the scores more than another patient's does.

The sign-agreement rate counts only cells where the model moved (Δ_model ≠ 0, or `|Δ_model| ≥ epsilon` in the post-hoc bundle). Models and reference observers both tend to move on the same items, the ambiguous ones whose score is not pinned near 0 or 1. When a zero model delta counted as disagreement, a model that moved exactly where the reference moved, in random directions, beat the permutation null below almost every time: in simulation with scores rounded to 0.05, the false-positive rate was 100% ([#36](https://github.com/soroushdty/LM-ContextProbe/issues/36)). How often the model does not move is reported separately: the share of Δ_ref ≠ 0 cells with a zero model delta (`zero_delta_rate`), or below `epsilon` in the bundle (`unchanged_rate_*`).

Chance agreement is still not 0.5: it depends on which direction the model and the reference each tend to move in. The permutation null keeps that, because it moves each item's whole row of model deltas to another item of the same patient, and breaks only the match between the model's and the reference's shift on the same item. Its mean is reported as the chance agreement rate.

### Track 1 (`tracks/representation/statistical/`)

Confirmatory analyses are restricted to categories with at least `confirmatory_min_nonzero` (default 15) non-zero reference deltas. Other categories are reported descriptively.

| | Statistic | Uncertainty / test |
|---|---|---|
| **`directional_alignment`, per class** | Sign-agreement rate on cells with Δ_ref ≠ 0 and Δ_model ≠ 0 (`n_moved`) | One-sided within-patient permutation test of the rate against its chance level (`perm_p`; the null mean is `null_rate`); Benjamini–Hochberg across eligible classes; patient-cluster bootstrap CI. The sign-flip test of rate > 0.5 (`cluster_p`) and the exact binomial p-value (`binom_p`) are kept for reference only |
| **`directional_alignment`, pooled** | Sign-agreement rate pooled over eligible classes, on the same cells | Permutation test that shuffles model deltas among the items of the same patient (tests item-level specificity within patients); patient-cluster bootstrap CI |
| **`directional_alignment`, across classes** | Mantel–Haenszel common odds ratio of model up vs down by reference up vs down, stratified by class; cells with Δ_model = 0 are left out | Descriptive: Mantel–Haenszel CI, which does not allow for clustering within patients. No confirmatory test: a within-patient permutation test of the odds ratio did not hold its level when an item's categories move together ([#44](https://github.com/soroushdty/LM-ContextProbe/issues/44)); the pooled test above is the inference across classes. The CMH p-value (`p_cmh`) and the sign-flip test of pooled agreement > 0.5 (`p_cluster`) are kept for reference only |
| **`brier_improvement`** | Per-class Brier improvement `Brier(context_free) − Brier(correct_context)` against correct-context labels | One-sided patient-cluster sign-flip test (`cluster_p`); Benjamini–Hochberg; patient-cluster bootstrap CI; macro summary. The Wilcoxon signed-rank p-value (`wilcoxon_p`) is kept for reference only |
| **`context_specificity`** | Track 3's statistic (the same function, `context_specificity_test`): sign-agreement rate of Δ_model minus that of Δ_shuffled, each on its own moved cells, with both deltas from the leave-pair-out heads described below; pooled over eligible classes (confirmatory) and per class | One-sided patient-cluster swap test; patient-cluster bootstrap CI; Benjamini–Hochberg across eligible classes for the per-class p-values |

**Track 1's shuffled-context condition.** Track 1's Stage 2 head is trained, so a shuffled context cannot simply be fed to the fold-pure head. That head was fitted on every patient except the one it scores, so another patient's context would be one it was trained on, while the patient's own context is new to it. In a simulation with eight patients (the real Stage 2 training code, 150 datasets per scenario), that asymmetry biased `context_specificity` in a direction that depended on the geometry of the context vectors. It gave 8.7% false positives at α = 0.05 when the context vectors shared a common direction, as BERT embeddings do, and it halved the power to detect real specificity (about 9% against 21%).

Track 1 therefore uses **leave-pair-out** heads. Test patients are grouped in random pairs (one group of three when the number is odd; `shuffled_context_seed` in `configs/training_config.yaml`). For each pair, a Stage 2 head is fitted, with the same procedure as a fold head, on all other patients, using fold-pure Stage 1 predictions as ŷ_cf. It scores each patient's items twice: with the patient's own context vector and with the partner's. Both scores come from one head that has seen neither patient, so their difference is due to the context alone. In the same simulation this design had no detectable bias and 4.7% false positives. `context_specificity` compares these two scores; the other Track 1 endpoints still use the fold-pure predictions. This costs one extra Stage 2 fit per pair. Each row's partner is written to `model/test_shuffled_context_map.csv`.

Secondary and descriptive outputs: Wasserstein distance to the label distribution, ICC(2,1) and Lin's CCC of the model against each observer compared with observer–observer agreement, expected calibration error, context-induced entropy change, repeated vs novel item strata, per-field context ablation, and fusion-architecture comparison.

## Inference

- **Bootstrap.** All confidence intervals but one (the movement ratio of perturbed contexts, below) come from a patient-cluster bootstrap (`shared/statistical/bootstrap.py`): whole patients are resampled with replacement, default 1,000 resamples. The interval is the estimate ± `t_{P−1, 0.975}` × the SD of the resampled values × `√(P / (P − 1))`, with P patients. The percentile interval used before [#41](https://github.com/soroushdty/LM-ContextProbe/issues/41) covered only 86–91% with 6–10 patients; in simulation this one covers 95% on average at 6–40 patients ([`simulation.md`](simulation.md#choice-of-interval)). It is symmetric, so intervals of rates, mean |Δ|, ECE and Brier scores are clipped to their natural range. With fewer than two patients, or an undefined estimate, the CI is reported as NaN.
- **Permutation tests.** Default 10,000 permutations. p-values are one-sided, in the direction of the hypothesis.
- **Within-patient permutation test** (`within_cluster_permutation_test` in `shared/statistical/cluster_tests.py`). Used for every `directional_alignment` test in both tracks. A test against 0.5 would be fooled by a model whose deltas mostly go the way most reference deltas go. Model delta rows are shuffled among the items of each patient while the reference deltas stay in place, so the test asks whether the model matches the reference on *the same item*, not only on the patient's items in general. Patients with a single item contribute nothing to the null.
  - The sign-agreement tests are **studentized** by the number of cells counted. A rate is computed on the K cells where both the reference and the model moved, and models move most where the reference moves, so a shuffled model row lands on fewer counted cells. The raw rate's null was then too wide and the tests too conservative. Each rate, observed or permuted, is compared as `(rate − null mean) · √K`, with its own K ([#39](https://github.com/soroushdty/LM-ContextProbe/issues/39)). When every cell moves, K is constant and the p-value is the same as the raw test's. With rounded scores and a strong model patient effect these tests are conservative ([#45](https://github.com/soroushdty/LM-ContextProbe/issues/45), [`simulation.md`](simulation.md#directional-alignment-under-a-strong-model-patient-effect)).
- **Patient-cluster sign-flip test** (`shared/statistical/cluster_tests.py`). Used wherever a test compares cell-level values with zero (`context_sensitivity` in Track 3; `brier_improvement` in Track 1, and the reference-only `cluster_p` / `p_cluster` of Track 1's `directional_alignment`). Under the null, each patient's summed contribution is symmetric about zero, so its sign is flipped as a block; the statistic is the mean over cells. When `2^(number of patients)` is at most the permutation count, all sign patterns are enumerated and the test is exact. **The smallest attainable p-value is then `2^−(number of patients)`**: 1/64 with six patients, 1/1024 with ten. This floor is the real limit of a design with that many patients, not an artifact of the test. Tests that treat cells as independent (`binom_p`, `p_cmh`, `wilcoxon_p`) are still written to the outputs for comparison but are not used for decisions.
- **Patient-cluster swap test** (`cluster_swap_test` in `shared/statistical/cluster_tests.py`). Used for `context_specificity` in both tracks. It compares two rates measured on the same patients, here sign agreement with correct and with shuffled context, which may be counted on different cells and different numbers of cells. Under the null the two conditions are exchangeable for a patient, so each null replicate swaps them for a random subset of patients; the statistic is the difference of the pooled rates. As with the sign-flip test, all `2^(number of patients)` patterns are enumerated when that is at most the permutation count, and the smallest attainable p-value is `2^−(number of patients)`. A sign-agreement rate depends on the direction of the model's moves, not their size, so a model that moves further with the correct context but is no better aligned does not pass ([#42](https://github.com/soroushdty/LM-ContextProbe/issues/42)).
- **Comparing datasets** (distribution shift, [#6](https://github.com/soroushdty/LM-ContextProbe/issues/6); `shared/evaluation/dataset_comparison.py`, `scripts/compare_datasets.py`). The same model is run on two paired-context datasets, A and B, and each endpoint's statistic (Track 3's definitions, computed from per-patient totals) is compared as B − A. The CI is a t-interval: patients are resampled independently within each dataset, each dataset's bootstrap SD is inflated by `√(P / (P − 1))` as above, and the degrees of freedom are Welch–Satterthwaite. The two-sided test permutes the dataset labels of the pooled patients and compares the difference divided by its jackknife SE. Studentizing keeps the test valid when the datasets differ in size and per-patient variance, where a permutation of the raw difference is not. In simulation the test rejects in 0–6.2% of null replicates for context sensitivity, directional alignment and context specificity, and their CIs cover 0.93–1.0 ([`simulation.md`](simulation.md#comparing-datasets)). Class correspondence, a correlation over the classes' mean deltas, is weaker: up to 8.4% false positives and 0.87–0.99 coverage. Read it as a description. The four p-values are not corrected for multiplicity.
- **Comparing runs on one dataset** ([#12](https://github.com/soroushdty/LM-ContextProbe/issues/12); `shared/evaluation/run_comparison.py`, `scripts/compare_runs.py`), for example one model in all three tracks. Every run is analysed with Track 3's statistics on the rows that all runs scored under all three conditions, and each pair of runs is compared as B − A. The CI is a t-interval with P − 1 degrees of freedom from a bootstrap that resamples the same patients for all runs. The two-sided test swaps the two runs' per-patient totals for random subsets of patients and compares the difference divided by its jackknife SE. The runs are not exchangeable when one moves more scores than the other, even if an endpoint is equal in both, and a swap test of the raw difference then rejects too often (about 10% for directional alignment in simulation). The studentized test rejects in 0–6% of null replicates at 6–40 patients, and the CIs of context sensitivity, directional alignment and context specificity cover 0.94–1.0 ([`simulation.md`](simulation.md#comparing-runs-on-one-dataset)). The smallest attainable p-value is `2^(1 − P)`: 1/32 with six patients, and with five no difference can reach 0.05. p-values are also given Holm-adjusted over the pairs of runs within an endpoint, not across endpoints. Class correspondence is descriptive here too.
- **Perturbed contexts** ([#2](https://github.com/soroushdty/LM-ContextProbe/issues/2); `shared/evaluation/perturbation_analysis.py`). The movement ratio is the only interval here that is not a bootstrap. It is a t-interval with P − 1 degrees of freedom for the log of the ratio, with the linearized patient-cluster SE, because a few patients who move far make the ratio's distribution skewed. Requiring all of it to lie below the margin is an equivalence test at level 0.025. In simulation at 6–40 patients it wrongly shows "no change" in 1–6% of replicates when the true ratio equals the margin, and in 7–10% when patients differ extremely in how far they move ([`simulation.md`](simulation.md#perturbed-contexts)). If no score moves at all, the ratio and its CI are 0. The change in directional alignment has the CI and the studentized swap test used to compare runs, above, so its smallest p-value is also `2^(1 − P)`. Its p-values are also given Holm-adjusted over the run's perturbations (not `paraphrased_context_free`, which has none): with all eleven, no adjusted p-value can reach 0.05 with fewer than nine patients. The "no change" claims are not adjusted; each is its own prediction.
- **Multiplicity.** Track 1 applies Benjamini–Hochberg (q = 0.05) across classes. Track 3 reports per-category results descriptively and does not correct them.
- **Seeds.** Bootstrap, permutation, shuffled-context and generation seeds are set in config and recorded in the run manifest. `PYTHONHASHSEED` must be set before Python starts (see the README).

## Protocol version

The evaluation protocol (the endpoints, their statistics and tests, and the defaults that change reported values) is versioned separately from the code, as `PROTOCOL_VERSION` in `shared/endpoints.py`. Every `run_manifest.json` records it as `protocol_version`, and the Track 3 run report and the post-hoc bundle report print it. Results can then say "LM-ContextProbe protocol v1", and a code release that leaves the numbers unchanged does not invalidate them. The version is bumped whenever a change would alter reported values for the same data and model.

| Protocol | First release | Changes |
|----------|---------------|---------|
| 1 | 0.2.0 | First versioned protocol: the endpoints and tests described on this page, including the shuffled-context reference for `context_sensitivity`, the within-patient permutation null for `directional_alignment` ([#17](https://github.com/soroushdty/LM-ContextProbe/issues/17)), Track 1's shuffled-context condition and `context_specificity` ([#11](https://github.com/soroushdty/LM-ContextProbe/issues/11)), sign agreement computed only on cells where the model moved ([#36](https://github.com/soroushdty/LM-ContextProbe/issues/36)), its permutation tests studentized by the number of moved cells ([#39](https://github.com/soroushdty/LM-ContextProbe/issues/39)), `context_specificity` as a difference in sign-agreement rates with a patient-cluster swap test ([#42](https://github.com/soroushdty/LM-ContextProbe/issues/42)), no confirmatory test of Track 1's CMH odds ratio ([#44](https://github.com/soroushdty/LM-ContextProbe/issues/44)), and patient-cluster CIs as t-intervals with the bootstrap SE ([#41](https://github.com/soroushdty/LM-ContextProbe/issues/41)) |
| 2 | unreleased | Track 1 pairs patients for the shuffled-context condition with the function Track 2 uses, so the tracks give a patient the same shuffled context ([#12](https://github.com/soroushdty/LM-ContextProbe/issues/12)). No endpoint, statistic or test changes. Track 1's `context_specificity` changes when patient IDs differ in length (for example 1 to 10), because the random pairs differ. Track 2 can change only if patient IDs are zero-padded text; Track 3 does not change. `class_correspondence` has no p-value (before: 0) when its correlation is undefined, as for a model whose scores never change |

## Design decisions and what they guard against

Most of the machinery in LM-ContextProbe exists because a simpler version gave a misleading answer during development. Each row names the pitfall and the safeguard.

| Pitfall | Safeguard |
|---------|-----------|
| Treating (patient, item) pairs as independent understates uncertainty, because pairs from one patient share context and observers | Patient-cluster bootstrap for every CI; patient-grouped cross-validation in Track 1 |
| Training a model on the quantity you then test it on (for example, a loss that rewards matching the reference delta direction) makes the endpoint circular | Track 1's Stage 2 fits labels only; Track 3 involves no training |
| Mistaking any response to extra text for a response to *this patient's* context | Shuffled-context control and `context_specificity` |
| The item's own text appearing in the context snapshot, so the "context" effect is really the item being repeated | `LabelLeakageError`: a context build fails if the item text appears in any context field, unless the check is explicitly disabled |
| Text-standardization rules learned from evaluation items leak information into training | Fuzzy item matching is built from training items only (`build_fuzzy_matcher_from_train`) |
| An item string seen during training (under a different patient) is easier than a novel one | Track 1 reports results separately for repeated and novel items |
| Reading an aggregated 0.5 label as a calibrated probability | 0.5 is documented and handled as observer disagreement; delta endpoints compare directions, not magnitudes |
| Mismatched or duplicated observer rows silently distorting the reference | The adapter checks that context-free and correct-context (patient, observer, item) triplets correspond and that each pair has the configured observer count. With `mismatch_error: true` a mismatch stops the run; otherwise the rows are reported and skipped |
| Claiming a model is "indistinguishable from a physician" because its agreement falls inside the human range | ICC is reported descriptively next to the observer–observer distribution; no equivalence claim is made |
| Over-reading categories with very few shifts | Track 1's confirmatory eligibility threshold |

## Scope of claims

Results are claims about **the patients and reference observers in the evaluated dataset**. With few patients, between-patient generalization is weak by construction, and the cluster bootstrap makes that visible in the interval widths. A null result is informative: the framework is designed to show the absence of appropriate context sensitivity as readily as its presence.

## Known limitations

These are known gaps between the intended design and the current code.

- **`class_correspondence` is a correlation over the number of categories** (ten by default), so it has little power and is best read descriptively.
- **Small studies.** In simulation ([`simulation.md`](simulation.md)), every confirmatory test keeps its false-positive rate and the 95% patient-cluster CIs cover about 95%, but with 6 patients they are about 1.5 times as wide as the percentile intervals they replace, and the per-class tests (Benjamini–Hochberg across classes) need three to four times as many patients as the pooled ones for the same power.
- **`directional_alignment` is conservative under a strong model patient effect.** With scores rounded like LLM outputs and a model whose shifts depend strongly on the patient, the within-patient permutation tests reject less often than nominal under the null and lose power. They err toward missing alignment, not toward finding it ([`simulation.md`](simulation.md#directional-alignment-under-a-strong-model-patient-effect), [#45](https://github.com/soroushdty/LM-ContextProbe/issues/45)).
- **`context_specificity` is undefined when the model never moves with shuffled context** (no shuffled-context cell to count). The statistic, CI and p-value are then NaN; `context_sensitivity` reports such a model.
- **One dataset format so far** (the paired-context workbook; [#6](https://github.com/soroushdty/LM-ContextProbe/issues/6)). The label taxonomy is configurable ([`docs/adapters.md`](adapters.md#label-space-sharedlabel_spacepy)).
