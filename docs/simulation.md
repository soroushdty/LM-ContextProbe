# Simulation study of the endpoints

How often does each endpoint test reject when nothing is there, how much power does it have when something is, and do its confidence intervals cover the truth? None of this can be read off one study, so this page reports a simulation in which the truth is planted. It describes protocol v1 as of [#42](https://github.com/soroushdty/LM-ContextProbe/issues/42), [#44](https://github.com/soroushdty/LM-ContextProbe/issues/44) and [#41](https://github.com/soroushdty/LM-ContextProbe/issues/41).

The study feeds simulated scores straight to the endpoint code: Track 3's `HypothesisAnalyzer` and Track 1's `statistical/hypotheses`. It validates the statistics and tests, not the pipelines that produce the scores. In particular it says nothing about Track 1's Stage 2 training, apart from the separate leave-pair-out simulation described under Track 1's shuffled-context condition in [`methodology.md`](methodology.md).

## How to reproduce

```bash
python scripts/simulate_endpoints.py --out output/simulation          # full study, ~130 min on 16 cores
python scripts/simulate_endpoints.py --quick --out /tmp/sim            # smoke test, seconds
python scripts/simulate_endpoints.py --figures-only --out output/simulation
python scripts/compare_candidate_tests.py --out output/candidate_tests # alternatives not adopted, ~27 min on 16 cores
python scripts/compare_ci_methods.py --out output/ci_methods           # CI methods compared for #41, ~2 min on 16 cores
python scripts/simulate_dataset_comparison.py --out output/dataset_comparison  # comparing two datasets (#6), ~2 min on 16 cores
python scripts/simulate_perturbations.py --out output/perturbations    # perturbed contexts (#2), ~6 min on 16 cores
```

The run on this page used seed 2026 and took 117 minutes on 16 cores. New designs are added at the end of the grid, so every design of an earlier version of this page has the same replicates, and every test that did not change gives exactly the same rejection rates. Compared with the run for #40, only these changed:
- `context_specificity`'s statistic and test (#42).
- The removal of Track 1's CMH permutation test (#44).
- The cell-level t-test of `context_specificity`, which now compares sign agreement.
- The patient-cluster CIs (#41). Their resamples are the same; only the interval computed from them changed. The rejection rates are identical to the run before #41.

The settings, the generator's parameters and the Monte Carlo truths used for coverage are in [`simulation/design.json`](simulation/design.json). The summary tables are [`simulation/rejection_rates.csv`](simulation/rejection_rates.csv) and [`simulation/ci_coverage.csv`](simulation/ci_coverage.csv). The per-replicate file (`replicates.csv`, 99 MB) is not committed; the command above recreates it exactly. The alternatives compared in `scripts/compare_candidate_tests.py` are in [`simulation/candidate_tests/`](simulation/candidate_tests/) (500 replicates and 500 permutations per design).

## Design

The generator is [`shared/simulation/`](../shared/simulation/README.md).

- **Reference labels.** Two observers label each item without and with context. A context shift has a fixed direction per category (most observers shift up), a patient effect, an item effect and a patient-context × item effect. With the defaults, about a third of reference deltas are non-zero, about two thirds of those are upward, and 80% of them are half-steps from observer disagreement.
- **Model scores.** Context-free, correct-context and shuffled-context scores are rounded to 0.05, like LLM outputs, so many model deltas are exactly zero.
- **Scenarios:**

  | Scenario | The model's context shift | Should reject |
  |----------|---------------------------|---------------|
  | `unrelated` | Unrelated to the reference (its own patient effect plus noise) | Nothing |
  | `aligned` | Follows the shift that the context it is given implies, with effect size *d* | `directional_alignment`, `class_correspondence`, `context_specificity`, `brier_improvement` |
  | `nonspecific` | The same whatever the context: it has learned which items move and in which direction | `directional_alignment`, `class_correspondence`; **not** `context_specificity` |
  | `partial` | As `aligned`, but reversed in half the categories | Per-class tests, not pooled ones |
  | `attenuated` | Unrelated to the reference, as in `unrelated`, but with another patient's context the whole shift is shrunk by a fraction *a* | `context_sensitivity` only |
  | `attenuated_nonspecific` | As `nonspecific` (at *d* = 0.5), and with another patient's context the whole shift is shrunk by a fraction *a*: the same direction under any context, only further with the correct one | `directional_alignment`, `class_correspondence`, `context_sensitivity`; **not** `context_specificity` |

- **Grid.** 6, 10, 20 and 40 patients; 10 and 30 items per patient; *d* = 0.25, 0.5 and 1.0; and for the two attenuated scenarios, *a* = 0.05, 0.1, 0.25 and 1.0 (1.0: the model does not move at all with another patient's context). There are 500 replicates per null design and 200 per other design, and each test uses 1,000 permutations and 500 bootstrap resamples. At a true rate of 5%, the Monte Carlo standard error of a rejection rate is 1.0 percentage point with 500 replicates.
- **Clustering sub-study.** The `unrelated` scenario is repeated with 30 items per patient and a stronger model patient effect (SD 1.0 and 2.0 instead of 0.3), so a patient's cells are more correlated. The `aligned` scenario is repeated at SD 1.0 and 2.0 over the whole grid, to measure power there ([#45](https://github.com/soroushdty/LM-ContextProbe/issues/45)).
- **Row factor.** The `unrelated` designs of the clustering sub-study are repeated with a factor shared by all categories of a row (`row_sd` = 1.0), added both to the reference's item shift and to the model's noise. An item that moves in one category then tends to move in the others, as real items do ([#44](https://github.com/soroushdty/LM-ContextProbe/issues/44)).

## Results

### False-positive rate

![Rejection rate of every test in the unrelated scenario](simulation/figures/false_positive_rate.png)

Across the eight designs at α = 0.05:

| Test | Range |
|------|-------|
| Track 3 `context_sensitivity` (sign-flip vs shuffled) | 1.0–4.2% |
| Track 3 `directional_alignment` (within-patient permutation) | 3.6–5.0% |
| Track 3 `class_correspondence` (category permutation) | 3.4–7.0% |
| `context_specificity`, Track 3 / Track 1 (patient swap) | 2.8–8.0% / 2.6–7.8% |
| Track 1 `directional_alignment`, pooled | 4.0–5.2% |
| Track 1 `directional_alignment`, per class (any class after BH) | 1.8–4.0% |
| Track 1 `brier_improvement`, per class (any class after BH) | 0–1.0% |

The two highest `context_specificity` rates, 8.0% and 7.8%, are both in one design, 10 patients × 10 items. Every version of the statistic runs high on that design's replicates: the earlier mean-alignment test reached 6.2% there, and the cell-level t-test 8.2%. Across the 24 null designs of the clustering and row-factor sub-studies, both swap tests stay between 2.0% and 6.0%.

The Brier test is conservative. A model whose shift is unrelated to the reference makes the Brier score *worse*, so this scenario sits inside the test's one-sided null rather than on its boundary.

**Directional alignment:** the sign-agreement permutation tests are studentized by the number of cells they count ([#39](https://github.com/soroushdty/LM-ContextProbe/issues/39)). The rate is computed on the cells where both the reference and the model moved, and the model moves most where the reference moves. A permuted model row therefore lands on fewer counted cells (175 on average instead of 239 with 10 patients × 10 items), and the null distribution of the raw rate was too wide. Before #39 these tests rejected in 1.6–2.8% of null replicates (Track 1 per class: 0.4–1.4%). Under a strong model patient effect they become conservative again ([below](#directional-alignment-under-a-strong-model-patient-effect)).

The reference tests are the ones the outputs keep for comparison, and several exceed the nominal rate:
- **Track 1 per-class binomial test:** up to 19.4%.
- **CMH asymptotic test:** up to 11.0%.
- **Sign-flip tests of agreement against 0.5:** up to 12.4%.
- **Cell-level t-test of `context_specificity`:** up to 8.2%.

Both effects that the confirmatory tests were designed around are visible here. The reference deltas mostly go one way, so agreement above 0.5 is expected by chance. And cells from one patient are not independent.

**Before #36** the directional-alignment tests counted a zero model delta as disagreement. They then rejected in 96–100% of these null replicates (Track 1 per class: 40–100%), because models and observers both move on the same ambiguous items. See [#36](https://github.com/soroushdty/LM-ContextProbe/issues/36) for the before-and-after table.

### Power

![Power of the confirmatory tests, aligned scenario](simulation/figures/power_aligned.png)

Rejection rates for the aligned scenario with 10 items per patient. Track 1's pooled permutation test of directional alignment is within 0.02 of the Track 3 test in every design.

| Test | *d* | 6 patients | 10 | 20 | 40 |
|------|-----|-----------|----|----|----|
| Track 3 `directional_alignment` | 0.25 | 0.57 | 0.74 | 0.96 | 1.00 |
| | 0.5 | 0.88 | 0.98 | 1.00 | 1.00 |
| `context_specificity` (Track 3) | 0.25 | 0.27 | 0.52 | 0.81 | 0.96 |
| | 0.5 | 0.59 | 0.87 | 0.98 | 1.00 |
| `class_correspondence` | 0.5 | 0.74 | 0.88 | 0.98 | 1.00 |
| Track 1 `directional_alignment`, per class (BH) | 0.5 | 0.36 | 0.51 | 0.88 | 1.00 |
| Track 1 `brier_improvement`, per class (BH) | 0.5 | 0.06 | 0.84 | 1.00 | 1.00 |

Before #42, `context_specificity` (a difference in mean alignment) had power 0.29, 0.51, 0.80 and 0.96 at *d* = 0.25, and 0.62, 0.90, 0.99 and 1.00 at *d* = 0.5. Comparing signs instead of sizes costs up to 0.03 here. Before #39, Track 3's directional-alignment test had power 0.48, 0.62, 0.92 and 1.00 at *d* = 0.25, and Track 1's per-class test 0.09, 0.22, 0.66 and 0.98 at *d* = 0.5.

With 30 items per patient, the pooled tests of directional alignment, `class_correspondence` and `context_specificity` all have power ≥ 0.90 at *d* = 0.5, even with 6 patients.

The per-class tests split the data ten ways and correct for multiplicity, so they need three to four times as many patients as the pooled tests. With 6 patients, Brier improvement has essentially no power. Its sign-flip test cannot go below p = 1/64 ≈ 0.016, so after BH across ten classes a class can be rejected only when at least four classes reach that floor.

### `context_specificity` separates aligned from non-specific models

![Power of the confirmatory tests, non-specific scenario](simulation/figures/power_nonspecific.png)

A non-specific model shifts every item the way observers tend to shift it, whatever context it is given. It passes directional alignment: at *d* = 0.5 with 20 patients and 10 items, the Track 3 test rejects in 91% of replicates and the Track 1 pooled test in 92%. It also passes class correspondence. That is correct, because it does agree with the observers item by item. `context_specificity` stays near its nominal rate for this model (2.0–7.5% in every design, 200 replicates each). It has power 0.59–1.00 for the aligned model at *d* = 0.5. So `context_specificity` is the endpoint that tells "uses *this* patient's context" apart from "reacts to having context", as [#18](https://github.com/soroushdty/LM-ContextProbe/issues/18) asked.

### `context_specificity` and models that move further with the correct context

![Power of the confirmatory tests, attenuated non-specific scenario](simulation/figures/power_attenuated_nonspecific.png)

The `attenuated_nonspecific` model moves every item the reference's way under any context, but less with another patient's context: the harder version of `nonspecific`. Its correct context is no better aligned, only stronger, so `context_specificity` must not reject ([#42](https://github.com/soroushdty/LM-ContextProbe/issues/42)).

Before #42, `context_specificity` was the mean over cells with Δ_ref ≠ 0 of `sign(Δ_ref) · (Δ_model − Δ_shuffled)`. That difference grows with how far the correct context moves the scores. Its patient-cluster sign-flip test, still reported for reference, rejects for this model:

| Items per patient | *a* | 6 patients | 10 | 20 | 40 |
|-------------------|-----|-----------|----|----|----|
| 10 | 0.1 | 0.09 | 0.08 | 0.15 | 0.21 |
| | 0.25 | 0.21 | 0.29 | 0.51 | 0.78 |
| | 1.0 | 0.93 | 0.99 | 1.00 | 1.00 |
| 30 | 0.1 | 0.12 | 0.19 | 0.27 | 0.47 |
| | 0.25 | 0.34 | 0.56 | 0.85 | 0.98 |

The statistic is now the **sign-agreement rate with the correct context minus the rate with shuffled context**. Each rate is computed on its own cells, where both the reference and that model delta moved, so it depends on the direction of the model's moves and not on their size. It is tested with a **patient-cluster swap test**, which swaps the two conditions for whole patients (see [`methodology.md`](methodology.md#inference)). For this model it rejects in 1.5–7.5% of replicates (Track 1 pooled: 2.5–7.5%) at every *a* < 1, with no trend in *a* or in the number of patients. Its true value is close to zero (−0.002 to +0.001). In the `attenuated` scenario, where the directions are unrelated to the reference, it rejects in at most 6.5% (Track 1: 7.0%). The old statistic rejected there too, in up to 23.5% of replicates at *a* = 1.0 with 40 patients × 30 items.

At *a* = 1.0 the model never moves with another patient's context. The shuffled rate is then undefined, so the endpoint, its CI and its p-value are NaN, and a NaN p-value never rejects. `context_sensitivity` reports this model.

**Why the mean alignment responds to size.** A zero-mean shift on the logit scale still raises the expected score of a low-probability item, and reference shifts mostly go up. So `sign(Δ_ref) · Δ_model` is slightly positive for any model that moves. When correct and shuffled context move the scores equally the bias cancels; when the correct context moves them more, it does not. A model that moves the reference's way under any context makes this much larger.

**Alternatives** (`simulation/candidate_tests/specificity.csv`; rejection rates with scores rounded to 0.05):

| Statistic (test) | `attenuated_nonspecific`, *a* = 0.5, 40 × 30 (must not reject) | `attenuated`, *a* = 1.0, 40 × 30, model patient SD 2.0 (must not reject) | `aligned`, *d* = 0.5, 10 × 10 (power) |
|---|---|---|---|
| **Sign-agreement difference (patient swap)** | **0.010** | **0.000** | **0.838** |
| Difference in `sign(Δ_ref)·sign(Δ)` on cells where both deltas moved (sign-flip) | 0.020 | 0.000 | 0.678 |
| The same on all Δ_ref ≠ 0 cells, zero deltas counted as 0 (sign-flip) | 0.640 | 0.150 | 0.844 |
| Mean alignment, the statistic before #42 (sign-flip) | 1.000 | 0.752 | 0.882 |
| Mean alignment on the logit scale (sign-flip) | 1.000 | 0.234 | 0.926 |
| Mean alignment (within-patient row permutation) | 1.000 | 0.936 | 0.860 |

Every statistic that responds to size fails the first column. Counting a zero delta as 0 brings the size back in, through how often the model moves. Restricting to cells where both deltas moved holds the level but loses power, because it discards every cell where only one of them moved. The sign-agreement difference uses each condition's own moved cells, which is why its rates can be counted on different cells and need the swap test rather than a sign-flip test of cell-level differences.

### Partial alignment

![Power of the confirmatory tests, partial scenario](simulation/figures/power_partial.png)

When the model is aligned in half the categories and anti-aligned in the rest, the pooled tests average the two halves away:
- Track 3 directional alignment and Track 1 pooled reject in at most 11.5% of replicates.
- Class correspondence rejects in ≤ 2.5%.

Only the per-class tests find it. Track 1's per-class directional alignment reaches 0.96 with 40 patients × 10 items at *d* = 0.5, and 1.00 with 20 patients × 30 items. A pooled null result does not mean "no alignment in any category".

### `context_sensitivity` and models that move more with the correct context

![Power of the confirmatory tests, attenuated scenario](simulation/figures/power_attenuated.png)

In the `attenuated` scenario the model's shifts are unrelated to the reference in direction, but with another patient's context they are smaller by a fraction *a* ([#40](https://github.com/soroushdty/LM-ContextProbe/issues/40)). Power of Track 3's `context_sensitivity`:

| Items per patient | *a* | 6 patients | 10 | 20 | 40 |
|-------------------|-----|-----------|----|----|----|
| 10 | 0.05 | 0.10 | 0.24 | 0.37 | 0.60 |
| | 0.1 | 0.29 | 0.51 | 0.85 | 0.99 |
| | 0.25 | 0.96 | 1.00 | 1.00 | 1.00 |
| 30 | 0.05 | 0.15 | 0.36 | 0.66 | 0.91 |
| | 0.1 | 0.58 | 0.89 | 1.00 | 1.00 |

From *a* = 0.25 on, power is 1.00 everywhere (0.96 with 6 patients × 10 items). The test pools every cell, so with 20 patients even a 10% smaller response to a mismatched context gives power ≥ 0.85. Power is similar for `attenuated_nonspecific`.

Directional alignment, class correspondence, Brier improvement and `context_specificity` stay at or below 8.5% in every `attenuated` design, with no trend in *a*, as they should, since the directions are unrelated. With 200 replicates a single design's rate has a Monte Carlo SE of about 2 points.

### Confidence-interval coverage

![Coverage of nominal 95% CIs](simulation/figures/ci_coverage.png)

The context-specificity difference (in sign agreement) has a known true value. It is 0 when correct and shuffled context are exchangeable, and otherwise a Monte Carlo estimate from 4,000 patients. It is undefined at *a* = 1.0, so those designs are left out. Coverage of its nominal 95% patient-cluster bootstrap CI, averaged over scenarios (model patient SD 0.3):

| Items per patient | Interval | 6 patients | 10 | 20 | 40 |
|-------------------|----------|-----------|----|----|----|
| 10 | **t-interval with the bootstrap SE** | **0.950** | **0.947** | **0.948** | **0.949** |
| 10 | Percentile (before #41) | 0.863 | 0.893 | 0.922 | 0.934 |
| 30 | **t-interval with the bootstrap SE** | **0.954** | **0.955** | **0.949** | **0.948** |
| 30 | Percentile (before #41) | 0.862 | 0.906 | 0.923 | 0.933 |

The percentile bootstrap over patients undercovered, most with fewer than about 20 patients; with 6–10, a "95%" interval was roughly a 90% interval. The interval adopted in #41 (next section) covers at the nominal rate from 6 patients on. Across single designs it covers 0.905–0.985. With 200 replicates per design the Monte Carlo SE is about 0.015, and 7 of 212 designs fall more than two SEs below 0.95, close to the 5 expected by chance. The price is width: with 6 patients the intervals are 1.47 times as wide as the percentile intervals, with 10 patients 1.23, with 40 patients 1.05.

The context-sensitivity difference's CI is conservative. Averaged over scenarios it covers 0.97–0.99 (0.91–0.98 with the percentile interval), and 0.925–1.0 across designs. Every interval method in the next section overcovers it, with 40 patients as with 6. The likely reason is that the patients are not independent. A patient's shuffled-context shift comes from another patient's context, which also drives that patient's correct-context shift, and the two enter the difference with opposite signs. Patients' contributions are therefore negatively correlated, and the difference varies less than resampling independent patients assumes.

### Choice of interval

`scripts/compare_ci_methods.py` ([#41](https://github.com/soroushdty/LM-ContextProbe/issues/41)) computes six 95% intervals from the same patient-cluster resamples of each simulated study. It uses 80 designs (the six scenarios and the strong-patient-effect designs, at 6–40 patients and 10 or 30 items), 1,000 replicates per design and 1,000 resamples. Each method needs only the statistic computed on a set of patients, so it applies to every CI in the code. Results are in [`simulation/ci_methods/`](simulation/ci_methods/).

Coverage of the context-specificity difference, averaged over scenarios (10 items per patient, model patient SD 0.3), and width relative to the percentile interval:

| Interval | 6 patients | 10 | 20 | 40 | Width, 6 patients | 40 |
|---|---|---|---|---|---|---|
| Percentile (before #41) | 0.871 | 0.907 | 0.922 | 0.935 | 1 | 1 |
| BCa | 0.869 | 0.899 | 0.921 | 0.935 | 1.03 | 1.00 |
| Expanded percentile (Hesterberg) | 0.935 | 0.942 | 0.945 | 0.947 | 1.36 | 1.04 |
| Jackknife SE, t(P−1) | 0.953 | 0.950 | 0.950 | 0.949 | 1.46 | 1.05 |
| **Bootstrap SE × √(P/(P−1)), t(P−1)** | **0.953** | **0.950** | **0.948** | **0.949** | **1.46** | **1.05** |
| Bootstrap-t (jackknife SE in each resample) | 0.949 | 0.947 | 0.945 | 0.948 | 1.83 | 1.05 |

The pattern is the same for the sign-agreement rate and Track 1's Brier improvement, and at model patient SD 2.0. Over every design, excluding the context-sensitivity difference (above), the percentile interval covers 0.82–0.97 and BCa 0.83–0.96. The expanded percentile covers 0.91–0.98, and the two t-intervals with a jackknife or bootstrap SE 0.93–0.98. With 6 patients the bootstrap-SE interval misses on either side about equally often (2.7% and 2.3%).

- BCa corrects bias and skewness, but the percentile interval's problem here is that it is too narrow: the bootstrap underestimates the spread with few clusters.
- The bootstrap-t interval covers as well as the t-intervals but is up to 1.8 times as wide, and it is unstable. With 6 patients, a resample can repeat one patient so often that its standard error is near zero.
- The two t-intervals perform alike. The bootstrap SE is used because it reuses the resamples and stays valid for the non-smooth statistics that also go through `patient_block_bootstrap` (ECE, F1, Wasserstein distance), where the jackknife SE is known to fail.

The chosen interval is symmetric, so for a rate it can extend past 0 or 1. Such intervals are clipped to the statistic's range, which cannot change coverage.

### Why the patient clustering matters

![Clustering sub-study](simulation/figures/clustering.png)

With the default, weak model patient effect, ignoring the clustering costs little here. As a patient's cells become more correlated (model patient-effect SD 1.0 and 2.0; 30 items per patient), the tests that treat cells as independent stop holding their level:

| Test (unrelated scenario, 30 items, 40 patients) | SD 0.3 | SD 1.0 | SD 2.0 |
|-------------------------------------|--------|--------|--------|
| Track 1 per-class binomial (BH) | 0.194 | 0.450 | 0.538 |
| CMH asymptotic | 0.110 | 0.128 | 0.150 |
| Cell-level t-test of `context_specificity` | 0.040 | 0.080 | 0.102 |
| **Patient-cluster swap test of `context_specificity`** | 0.038 | 0.042 | 0.038 |
| **Track 3 `directional_alignment` (within-patient permutation)** | 0.050 | 0.020 | 0.000 |

The swap test holds its level with 6–40 patients at every SD (2.0–5.0%). The studentized sign-agreement permutation tests become conservative as the model's patient effect grows. Track 1's pooled and per-class tests do the same (40 patients: 0.046 → 0.000 and 0.036 → 0.004); see [below](#directional-alignment-under-a-strong-model-patient-effect).

At SD 1.0 and 2.0 with 30 items per patient, item-level coverage of the context-specificity difference falls to 0.90–0.93, while patient-cluster coverage is 0.95–0.97 at every number of patients (0.89–0.95 with the percentile interval before #41).

### A factor shared by a row's categories

When an item that moves in one category tends to move in the others (`row_sd` = 1.0), every confirmatory test still holds its level, over 6–40 patients and model patient SD 0.3, 1.0 and 2.0:
- `context_sensitivity`: 0–5.6%.
- Directional alignment, Track 3: 0.6–5.4%.
- Directional alignment, Track 1 pooled: 0.4–5.0%.
- Directional alignment, Track 1 per class: 1.6–6.0%.
- `class_correspondence`: 3.6–7.2%.
- `context_specificity`: 2.8–6.0%.

The tests that treat cells as independent do worse: CMH asymptotic up to 19.0%, the sign-flip test of pooled agreement against 0.5 up to 19.6%, and the per-class binomial up to 44%. Item-level CIs of the context-sensitivity difference cover only 0.69–0.73 at SD 0.3.

**Track 1's CMH permutation test ([#44](https://github.com/soroushdty/LM-ContextProbe/issues/44)).** Until #44, the Mantel–Haenszel common odds ratio across classes had a confirmatory within-patient permutation test. Without the row factor it held its level (1.0–6.0%), but with it, it rejected in up to 15.6% of null replicates (40 patients × 30 items, SD 2.0). Studentizing it does not help (`simulation/candidate_tests/alignment.csv`):

| CMH null (unrelated scenario) | No row factor | Row factor |
|---|---|---|
| Odds ratio, within-patient permutation (the test before #44) | 1.0–6.0% | 4.6–15.6% |
| Log odds ratio, studentized by √(moved cells) | 2.8–11.2% | 7.2–19.6% |
| Log odds ratio, studentized by its Robins–Breslow–Greenland variance | 3.0–11.4% | 7.4–20.8% |

The odds ratio is therefore reported as a description, with reference p-values only. Inference across classes in Track 1 uses the pooled sign-agreement permutation test, which holds its level in the same designs.

### Directional alignment under a strong model patient effect

The within-patient permutation tests of directional alignment become conservative when the model has a strong patient effect of its own ([#45](https://github.com/soroushdty/LM-ContextProbe/issues/45)). In the unrelated scenario with 40 patients × 30 items, Track 3's test rejects in 5.0%, 2.0% and 0.0% of replicates at model patient SD 0.3, 1.0 and 2.0. They also lose power. Track 3 `directional_alignment` in the `aligned` scenario at *d* = 0.5:

| Items per patient | Model patient SD | 6 patients | 10 | 20 | 40 |
|---|---|---|---|---|---|
| 10 | 0.3 | 0.88 | 0.98 | 1.00 | 1.00 |
| | 1.0 | 0.73 | 0.90 | 0.99 | 1.00 |
| | 2.0 | 0.39 | 0.59 | 0.81 | 1.00 |
| 30 | 2.0 | 0.84 | 0.97 | 1.00 | 1.00 |

Track 1's pooled test is within 0.03 of these. The per-class test drops further: with 10 items it reaches 0.55 at SD 2.0 with 40 patients, against 1.00 at SD 0.3.

Not all of this loss is the test's conservativeness. A strong model patient effect is noise around the planted shift, so the other endpoints lose power too. At SD 2.0 with 10 items, *d* = 0.5, `context_specificity` has power 0.09–0.61 and `class_correspondence` 0.13–0.48, against 0.59–1.00 and 0.74–1.00 at SD 0.3. In the candidate-test run, setting each test's threshold so that it rejects exactly 5% under that design's null would raise Track 3's power at SD 2.0 and *d* = 0.5, with 10 items: from 0.44 to 0.61 with 6 patients, and from 0.61 to 0.81 with 10. That is what the conservativeness costs.

**Mechanism** (`simulation/candidate_tests/decomposition.csv`; 40 patients × 30 items, unrelated scenario). A block is one (patient, category). Permuting a patient's rows does not change the direction of the model's moves within a block, only which reference cells the moved cells are paired with. The gap between the observed rate and the null mean splits into two parts:
- **Composition:** how many counted cells fall in blocks where the model moves down.
- **Within-block:** agreement inside the blocks.

| Variant | Model patient SD | Rejection rate | Median p | Observed − null mean | Composition | Within-block |
|---|---|---|---|---|---|---|
| As simulated (scores rounded to 0.05) | 0.3 | 0.056 | 0.49 | +0.0001 | −0.0007 | +0.0007 |
| | 1.0 | 0.016 | 0.64 | −0.0021 | −0.0036 | +0.0013 |
| | 2.0 | 0.000 | 0.85 | −0.0048 | −0.0072 | +0.0020 |
| Continuous scores | 2.0 | 0.048 | 0.54 | −0.0001 | 0 | −0.0001 |
| Model's base logit independent of the reference's | 2.0 | 0.052 | 0.49 | +0.0002 | −0.0001 | +0.0003 |

The composition part drives it. At SD 2.0, 48.5% of the observed counted cells lie in blocks where the model moves down, against 45.8% under the null. Reference shifts mostly go up, so those cells agree less, and the observed rate falls below the null.

It needs both rounding and a base logit shared by the model and the reference. With either removed the test holds its level. A rounded score cannot move down from 0, so a downward move is counted only on items away from the floor. Those are also the items the reference moves on. The observed pairing keeps that link and a permutation breaks it, so the observed data count more down-block cells than the null does.

**Alternatives** (`simulation/candidate_tests/alignment.csv`; false-positive rates in the unrelated scenario without the row factor):

| Null for the sign-agreement rate | SD 0.3 | SD 2.0 | Power, *d* = 0.25, 40 × 10, SD 2.0 |
|---|---|---|---|
| **Rows permuted within patient (current)** | **4.0–5.8%** | **0.0–1.2%** | **0.53** |
| The same, counting only cells whose context-free score is not 0 or 1 | 4.0–6.8% | 1.6–2.6% | 0.69 |
| Rows permuted within (patient, context-free score band) | 4.2–9.4% | 5.8–17.6% | 0.87 |

Permuting within score bands rejects too often. Leaving out floor and ceiling cells reduces the conservativeness but does not remove it, and it reaches 6.4–6.8% in three designs at SD 0.3. The row permutation is kept, and its conservativeness under a strong model patient effect is a known limitation: such a test errs toward missing alignment, not toward finding it.

### Comparing datasets

`scripts/simulate_dataset_comparison.py` ([#6](https://github.com/soroushdty/LM-ContextProbe/issues/6)) checks the comparison of one model's endpoints between two datasets (`shared/evaluation/dataset_comparison.py`; see [`methodology.md`](methodology.md#inference)). It simulates both datasets, runs 500 replicates per pair of designs with 1,000 bootstrap resamples and 1,000 permutations, and takes each design's true value from a study of 4,000 patients. Results are in [`simulation/dataset_comparison/results.csv`](simulation/dataset_comparison/results.csv).

The null pairs simulate both datasets from the same design: 10 vs 10 patients and 10 vs 30, in the `unrelated` and `aligned` (*d* = 0.5) scenarios, and 8 patients × 10 items vs 40 × 30, where the datasets differ in size and per-patient variance. Over these pairs:

| Endpoint | False-positive rate (α = 0.05) | CI coverage |
|---|---|---|
| Context sensitivity | 0.000–0.028 | 0.970–1.000 |
| Directional alignment | 0.038–0.054 | 0.948–0.964 |
| Context specificity | 0.028–0.062 | 0.940–0.972 |
| Class correspondence | 0.016–0.084 | 0.874–0.992 |

The context-sensitivity comparison is conservative, as the endpoint's own CI is (above): the shuffled-context partner makes patients dependent. Class correspondence is a Pearson r over ten class means. Its sampling distribution is skewed and depends on the number of patients, so its test exceeds its level when the datasets differ in size (8.4%), and its CI undercovers near r = 0. Treat its comparison as descriptive.

Pairs with a planted difference (20 vs 20 patients):

| Pair (A vs B) | Endpoint | True difference | Power | Coverage |
|---|---|---|---|---|
| `unrelated` vs `aligned` *d* = 0.5 | Directional alignment | 0.216 | 1.000 | 0.958 |
| | Context specificity | 0.106 | 0.940 | 0.956 |
| `aligned` vs `nonspecific`, *d* = 0.5 | Directional alignment | −0.083 | 0.958 | 0.932 |
| | Context specificity | −0.106 | 0.984 | 0.932 |
| `aligned` *d* = 0.25 vs 1.0 | Directional alignment | 0.101 | 0.994 | 0.960 |
| | Context specificity | 0.048 | 0.454 | 0.956 |
| `attenuated` *a* = 0.05 vs 0.5 | Context sensitivity | 0.020 | 1.000 | 0.968 |

### Comparing runs on one dataset

`scripts/simulate_run_comparison.py` ([#12](https://github.com/soroushdty/LM-ContextProbe/issues/12)) checks the paired comparison of two runs on the same patients and items (`shared/evaluation/run_comparison.py`; see [`methodology.md`](methodology.md#inference)). Two simulated models score one dataset: same patients, reference labels and context partners, independent model errors. There are 2,000 replicates per pair of models and number of patients (6, 10, 20, 40; 20 items each), with 1,000 bootstrap resamples and 1,000 permutations. True differences come from a dataset of 4,000 patients. Results are in [`simulation/run_comparison/results.csv`](simulation/run_comparison/results.csv).

False-positive rates are over all pairs in which the endpoint is equal in both models. They include a pair in which one model moves few scores, a little, and the other many, by a lot, and pairs that differ in another endpoint:

| Endpoint | False-positive rate (α = 0.05) | CI coverage |
|---|---|---|
| Context sensitivity | 0.001–0.016 | 0.979–1.000 |
| Directional alignment | 0.023–0.058 | 0.943–0.959 |
| Context specificity | 0.024–0.052 | 0.940–0.969 |
| Class correspondence | 0.026–0.060 | 0.911–0.999 |

The studentizing matters. Without it, the swap test of directional alignment rejected in 10–11% of 400 replicates of the pair that moves different numbers of scores (a one-off check, not in the results file). Context sensitivity is conservative, as in the other comparisons.

Class correspondence has no true value for a model whose shifts are unrelated to the classes, so its coverage is only over the pairs without such a model. Its test also responds to things other than the pattern over the classes: `aligned` models with *d* = 0.25 and 1.0 have almost the same correlation in a large dataset, but the test rejects in up to 25% of replicates, because noise lowers the weaker model's correlation in a small one. Treat it as descriptive.

Power, by number of patients:

| Pair (A vs B) | Endpoint | True difference | 6 | 10 | 20 | 40 |
|---|---|---|---|---|---|---|
| `unrelated` vs `aligned` *d* = 0.5 | Directional alignment | 0.217 | 0.91 | 1.00 | 1.00 | 1.00 |
|  | Context specificity | 0.105 | 0.20 | 0.56 | 0.91 | 1.00 |
| `unrelated` vs `nonspecific` *d* = 0.5 | Directional alignment | 0.134 | 0.49 | 0.92 | 1.00 | 1.00 |
| `aligned` vs `nonspecific`, *d* = 0.5 | Directional alignment | -0.083 | 0.34 | 0.80 | 0.99 | 1.00 |
|  | Context specificity | -0.109 | 0.28 | 0.68 | 0.97 | 1.00 |
| `aligned` *d* = 0.25 vs 1.0 | Directional alignment | 0.103 | 0.58 | 0.96 | 1.00 | 1.00 |
|  | Context specificity | 0.048 | 0.10 | 0.25 | 0.47 | 0.79 |
| `attenuated` *a* = 0.05 vs 0.5 | Context sensitivity | 0.020 | 0.97 | 1.00 | 1.00 | 1.00 |

With six patients, of the differences in directional alignment and context specificity only the largest was found reliably. With three runs the Holm-adjusted p-value cannot go below 0.094 at six patients, so no pair can be significant after adjustment.

Real runs of one model may have correlated errors, which this simulation leaves out.

### Perturbed contexts

`scripts/simulate_perturbations.py` ([#2](https://github.com/soroushdty/LM-ContextProbe/issues/2)) checks the analysis of perturbed contexts (`shared/evaluation/perturbation_analysis.py`; see [`methodology.md`](methodology.md#perturbed-contexts)). A simulated model with `aligned` shifts (*d* = 0.5) scores 20 items per patient, and the perturbed scores are made from its correct-context scores. There are 2,000 replicates per case. Results are in [`simulation/perturbations/`](simulation/perturbations/).

**Showing "no change".** The perturbation adds noise, set so that the true movement ratio is known. The table gives how often "no change" is shown with the default margin of 0.2. At a true ratio of 0.2 that is the false-positive rate; below it, the power.

| How the noise is spread | True ratio | 6 | 10 | 20 | 40 | CI coverage |
|---|---|---|---|---|---|---|
| Same for every patient | 0.20 | 0.020 | 0.026 | 0.027 | 0.024 | 0.944–0.955 |
|  | 0.15 | 0.94 | 1.00 | 1.00 | 1.00 | 0.944–0.953 |
|  | 0.10 | 1.00 | 1.00 | 1.00 | 1.00 | 0.946–0.957 |
| Only 10% of items move | 0.20 | 0.020 | 0.023 | 0.023 | 0.012 | 0.944–0.958 |
|  | 0.15 | 0.09 | 0.15 | 0.34 | 0.66 | 0.946–0.958 |
|  | 0.10 | 0.46 | 0.81 | 0.99 | 1.00 | 0.947–0.962 |
| Uneven over patients (log SD 0.5) | 0.20 | 0.060 | 0.051 | 0.051 | 0.040 | 0.929–0.937 |
|  | 0.15 | 0.27 | 0.40 | 0.64 | 0.88 | 0.928–0.940 |
|  | 0.10 | 0.75 | 0.93 | 1.00 | 1.00 | 0.928–0.942 |
| Very uneven (log SD 1) | 0.20 | 0.104 | 0.092 | 0.085 | 0.072 | 0.890–0.913 |
|  | 0.15 | 0.22 | 0.27 | 0.34 | 0.43 | 0.888–0.914 |
|  | 0.10 | 0.47 | 0.58 | 0.76 | 0.91 | 0.888–0.909 |

The nominal false-positive rate is 0.025. It is exceeded when a few patients move much further than the others, because a small sample can miss them. Look at the patients' own movements before relying on a claim that is close to the margin. Alternatives were compared in the very uneven case, all at a nominal 0.025 (a one-off check with 2,000 replicates, not in the results files). A t-test and a sign-flip test of movement − 0.2 × context effect wrongly showed "no change" in 9–16% of replicates, the log-scale interval in 8–11%, and a bootstrap-t in 6–9%. The bootstrap-t has less power: 0.34–0.77 at a true ratio of 0.1, against 0.44–0.91 for the interval used.

**Change in directional alignment.** When the correct and the perturbed scores are equally aligned, the test rejects in 2–6% of replicates, also with noise that is very uneven over patients. The same holds for a paraphrased item, where the context-free scores differ as well (`reworded` in `alignment.csv`; 2–5%). CI coverage is 0.944–0.960 in every case. Power when a share of the model's shift is replaced by noise:

| Share replaced | True difference | 6 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| 0.25 | -0.006 | 0.03 | 0.08 | 0.10 | 0.17 |
| 0.5 | -0.055 | 0.28 | 0.69 | 0.97 | 1.00 |
| 1 | -0.215 | 0.94 | 1.00 | 1.00 | 1.00 |

These are unadjusted p-values. With several perturbations the adjusted ones have less power.

## Limitations

- **One generative model.** The rates above hold for this model of observers and scores. Different variance components, label rates or score rounding give different numbers; the script's parameters make that easy to explore.
- **Planted effects are not comparable across scenarios.** *d* in `aligned` and *a* in the attenuated scenarios are different scales, and the simulation cannot say what sizes real models show. Its power tables say how large an effect each test needs, not how often real effects are that large.
- **Directional alignment is conservative under a strong model patient effect** with rounded scores (above, [#45](https://github.com/soroushdty/LM-ContextProbe/issues/45)).
- **Small-sample CIs.** With 6–10 patients the patient-cluster CIs cover at the nominal rate only because they are wider (1.2–1.5 times the percentile interval, [#41](https://github.com/soroushdty/LM-ContextProbe/issues/41)). The t-interval assumes the statistic is roughly normal across patients; with fewer than 6 patients, or a statistic dominated by one or two patients, this has not been checked. The context-sensitivity difference's CI is conservative (above).
- **Scores only.** Pipeline effects, such as Track 1's Stage 2 training or LLM parse failures, are outside this study.
