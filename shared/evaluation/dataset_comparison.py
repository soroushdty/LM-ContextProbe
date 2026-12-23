"""Compare the endpoints between two datasets (distribution shift, #6).

The same model is run on two paired-context datasets, A and B. For each
endpoint this module estimates the difference B − A, a 95% CI, and a
two-sided p-value for "the endpoint is the same in both datasets".

Statistics. Each endpoint's statistic is recomputed exactly as Track 3's
:class:`~shared.evaluation.hypothesis_analyzer.HypothesisAnalyzer` computes
it, from per-patient totals so resampling is cheap:

- ``context_sensitivity``: mean over cells of |Δ_correct| − |Δ_shuffled|
  (rows with shuffled scores);
- ``directional_alignment``: sign-agreement rate of Δ_correct on the cells
  where the reference and the model moved;
- ``class_correspondence``: Pearson r across classes between the mean
  reference delta and the mean model delta (only when both datasets have the
  same classes);
- ``context_specificity``: sign-agreement rate with correct context minus
  with shuffled context, each on its own moved cells (rows with all three
  scores).

Rows missing the context-free or correct-context score are left out, as in
Track 3's runner.

CI. Patients are resampled independently within each dataset
(``n_bootstrap`` times). The interval is the difference ± t × SE, where the
SE combines each dataset's bootstrap SD inflated by √(P / (P − 1)) (as
``shared.statistical.bootstrap.patient_block_bootstrap`` does since #41) and
t has Welch–Satterthwaite degrees of freedom.

Test. A studentized permutation test: the dataset labels of the pooled
patients are permuted (group sizes kept), and the difference divided by its
jackknife SE is compared with the observed one. Studentizing keeps the test
valid when the datasets differ in size and variance, which a permutation of
the raw difference does not.

Patient IDs only need to be unique within a dataset.

Canonical path: shared/evaluation/dataset_comparison.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from shared.statistical.delta import sign_agreement_cells, sign_agreement_mask

ENDPOINTS: tuple[str, ...] = (
    "context_sensitivity",
    "directional_alignment",
    "class_correspondence",
    "context_specificity",
)

# Range of each difference B − A, used to clip the symmetric CI.
_DIFFERENCE_BOUNDS = {
    "context_sensitivity": (-1.0, 1.0),
    "directional_alignment": (-1.0, 1.0),
    "class_correspondence": (-2.0, 2.0),
    "context_specificity": (-2.0, 2.0),
}

# Columns of the per-patient totals before the per-class sums.
_SENS, _SENS_N, _AGREE, _MOVED, _AGREE_C4, _MOVED_C4, _AGREE_S4, _MOVED_S4 = range(8)
_N_SCALAR = 8


@dataclass(frozen=True)
class EndpointData:
    """One dataset's scores and reference deltas, rows aligned.

    Score arrays have shape ``(N, C)``; ``shuffled_context`` may contain NaN
    rows. ``category_keys`` names the C classes.
    """

    patient_ids: np.ndarray
    context_free: np.ndarray
    correct_context: np.ndarray
    shuffled_context: np.ndarray
    delta_reference: np.ndarray
    category_keys: list[str] = field(default_factory=list)


def patient_totals(data: EndpointData) -> np.ndarray:
    """``(P, 8 + 2C)`` per-patient sums behind every statistic, patients in sorted ID order."""
    cf = np.asarray(data.context_free, dtype=float)
    cc = np.asarray(data.correct_context, dtype=float)
    sc = np.asarray(data.shuffled_context, dtype=float)
    dp = np.asarray(data.delta_reference, dtype=float)
    keep = ~np.isnan(cf).any(axis=1) & ~np.isnan(cc).any(axis=1)
    cf, cc, sc, dp = cf[keep], cc[keep], sc[keep], dp[keep]
    pids = np.asarray(data.patient_ids)[keep]
    if pids.size == 0:
        raise ValueError("No rows with context-free and correct-context scores.")
    _, cluster = np.unique(pids.astype(str), return_inverse=True)

    dm = cc - cf
    has_sc = ~np.isnan(sc).any(axis=1)
    ds = np.where(has_sc[:, None], sc - cf, 0.0)
    all3 = has_sc[:, None]

    def per_patient(values: np.ndarray) -> np.ndarray:
        return np.bincount(cluster, weights=np.asarray(values, dtype=float).sum(axis=1))

    columns = [
        per_patient(np.where(all3, np.abs(dm) - np.abs(ds), 0.0)),
        per_patient(np.broadcast_to(all3, dm.shape)),
        per_patient(sign_agreement_mask(dp, dm)),
        per_patient(sign_agreement_cells(dp, dm)),
        per_patient(sign_agreement_mask(dp, dm) & all3),
        per_patient(sign_agreement_cells(dp, dm) & all3),
        per_patient(sign_agreement_mask(dp, ds) & all3),
        per_patient(sign_agreement_cells(dp, ds) & all3),
    ]
    n_patients = int(cluster.max()) + 1
    class_dp = np.stack([np.bincount(cluster, weights=dp[:, c], minlength=n_patients)
                         for c in range(dp.shape[1])], axis=1)
    class_dm = np.stack([np.bincount(cluster, weights=dm[:, c], minlength=n_patients)
                         for c in range(dm.shape[1])], axis=1)
    return np.column_stack([*columns, class_dp, class_dm])


def evaluate(totals: np.ndarray, n_classes: int) -> dict[str, np.ndarray]:
    """Every statistic from totals summed over patients (last axis: columns).

    Works on any leading shape, so a batch of resamples is evaluated at once.
    Undefined values (no cells, constant class means) are NaN.
    """
    t = np.asarray(totals, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {
            "context_sensitivity": t[..., _SENS] / t[..., _SENS_N],
            "directional_alignment": t[..., _AGREE] / t[..., _MOVED],
            "context_specificity": (
                t[..., _AGREE_C4] / t[..., _MOVED_C4] - t[..., _AGREE_S4] / t[..., _MOVED_S4]
            ),
        }
        # The class means share one divisor (rows), so r of the sums is r of the means.
        x = t[..., _N_SCALAR:_N_SCALAR + n_classes]
        y = t[..., _N_SCALAR + n_classes:_N_SCALAR + 2 * n_classes]
        x = x - x.mean(axis=-1, keepdims=True)
        y = y - y.mean(axis=-1, keepdims=True)
        denom = np.sqrt((x * x).sum(axis=-1) * (y * y).sum(axis=-1))
        r = (x * y).sum(axis=-1) / denom
        out["class_correspondence"] = np.where(denom > 1e-12, r, np.nan)
    return out


def _jackknife_se(per_patient: np.ndarray, n_classes: int) -> dict[str, float]:
    """Jackknife SE of every statistic over patients (NaN with fewer than 2 defined)."""
    n = per_patient.shape[0]
    loo = evaluate(per_patient.sum(axis=0) - per_patient, n_classes)
    out = {}
    for name, values in loo.items():
        ok = values[~np.isnan(values)]
        out[name] = (
            float(np.sqrt((n - 1) / n * np.sum((ok - ok.mean()) ** 2))) if ok.size >= 2 else np.nan
        )
    return out


def _studentized(a: np.ndarray, b: np.ndarray, n_classes: int) -> dict[str, float]:
    est_a = evaluate(a.sum(axis=0), n_classes)
    est_b = evaluate(b.sum(axis=0), n_classes)
    se_a = _jackknife_se(a, n_classes)
    se_b = _jackknife_se(b, n_classes)
    out = {}
    for name in ENDPOINTS:
        se = np.sqrt(se_a[name] ** 2 + se_b[name] ** 2)
        diff = float(est_b[name] - est_a[name])
        out[name] = diff / se if se > 0 else (0.0 if diff == 0 else np.nan)
    return out


def compare_datasets(
    a: EndpointData,
    b: EndpointData,
    *,
    n_bootstrap: int = 1000,
    n_permutations: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Difference B − A of every endpoint, with a 95% CI and a two-sided p-value.

    Returns ``{endpoint: {"a", "b", "difference", "ci_lower", "ci_upper",
    "p_value", "n_patients_a", "n_patients_b"}}``. Class correspondence is
    NaN unless both datasets have the same ``category_keys``.
    """
    tot_a, tot_b = patient_totals(a), patient_totals(b)
    n_classes = np.asarray(a.delta_reference).shape[1]
    same_classes = (
        list(a.category_keys) == list(b.category_keys)
        and n_classes == np.asarray(b.delta_reference).shape[1]
    )
    if not same_classes:
        # Keep the scalar columns only; the class columns are not comparable.
        tot_a = np.column_stack([tot_a[:, :_N_SCALAR], np.zeros((tot_a.shape[0], 2))])
        tot_b = np.column_stack([tot_b[:, :_N_SCALAR], np.zeros((tot_b.shape[0], 2))])
        n_classes = 1
    p_a, p_b = tot_a.shape[0], tot_b.shape[0]
    rng = np.random.default_rng(seed)

    est_a = evaluate(tot_a.sum(axis=0), n_classes)
    est_b = evaluate(tot_b.sum(axis=0), n_classes)

    # Independent patient-cluster bootstraps: resample counts per patient.
    counts_a = rng.multinomial(p_a, np.full(p_a, 1.0 / p_a), size=n_bootstrap)
    counts_b = rng.multinomial(p_b, np.full(p_b, 1.0 / p_b), size=n_bootstrap)
    boot_a = evaluate(counts_a @ tot_a, n_classes)
    boot_b = evaluate(counts_b @ tot_b, n_classes)

    # Studentized permutation of dataset labels.
    observed_t = _studentized(tot_a, tot_b, n_classes)
    pooled = np.vstack([tot_a, tot_b])
    perm_t = {name: np.empty(n_permutations) for name in ENDPOINTS}
    for i in range(n_permutations):
        order = rng.permutation(p_a + p_b)
        t = _studentized(pooled[order[:p_a]], pooled[order[p_a:]], n_classes)
        for name in ENDPOINTS:
            perm_t[name][i] = t[name]

    results: dict[str, dict[str, Any]] = {}
    for name in ENDPOINTS:
        a_val, b_val = float(est_a[name]), float(est_b[name])
        diff = b_val - a_val
        lo = hi = p_value = np.nan
        if np.isfinite(diff):
            sa, sb = boot_a[name], boot_b[name]
            sa, sb = sa[~np.isnan(sa)], sb[~np.isnan(sb)]
            if sa.size >= 2 and sb.size >= 2 and p_a >= 2 and p_b >= 2:
                var_a = np.var(sa, ddof=1) * p_a / (p_a - 1)
                var_b = np.var(sb, ddof=1) * p_b / (p_b - 1)
                var = var_a + var_b
                df_den = var_a ** 2 / (p_a - 1) + var_b ** 2 / (p_b - 1)
                df = var ** 2 / df_den if df_den > 0 else float(p_a + p_b - 2)
                half = float(stats.t.ppf(1 - alpha / 2, df)) * float(np.sqrt(var))
                lower, upper = _DIFFERENCE_BOUNDS[name]
                lo, hi = max(diff - half, lower), min(diff + half, upper)
            obs = observed_t[name]
            if np.isfinite(obs):
                null = perm_t[name][np.isfinite(perm_t[name])]
                extreme = np.sum(np.abs(null) >= abs(obs) - 1e-12)
                p_value = float((1 + extreme) / (1 + null.size))
        results[name] = {
            "a": a_val,
            "b": b_val,
            "difference": diff,
            "ci_lower": float(lo),
            "ci_upper": float(hi),
            "p_value": p_value,
            "n_patients_a": p_a,
            "n_patients_b": p_b,
        }
    if not same_classes:
        results["class_correspondence"]["note"] = "datasets have different classes"
    return results
