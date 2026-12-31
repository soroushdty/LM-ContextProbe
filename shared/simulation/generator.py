"""Simulate paired-context reference labels and candidate scores with planted effects.

The endpoints' operating characteristics (false-positive rate, power,
confidence-interval coverage) cannot be read off any one study, so this
module generates datasets in which the truth is known.  Everything happens
on the logit scale.

Reference observers
-------------------
Each row is one (patient, item) pair.  Its context-free logit for category c
is ``a[r, c]``.  Adding the patient's context shifts it by

    s[r, c] = mu[c] + b[p, c] + h[r, c] + g[r, c]

``mu`` is the category's common direction (most observers shift up; fixed by
``category_seed``), ``b`` a
patient effect shared by the patient's items (the source of within-patient
correlation), ``h`` how much this item tends to move whenever any context is
added, and ``g`` the part that depends on this patient's context and this
item together.  Each observer labels the item once without context and once
with it, each label Bernoulli with an observer-specific logit perturbation;
labels are averaged over observers, so two observers give {0, 0.5, 1}.

Candidate model
---------------
The context-free score is ``sigmoid(a + model error)``.  Given a context
``k`` (the row's own patient, or another patient for the shuffled
condition), the model shifts the logit by ``delta(k)`` and the score is
rounded to ``score_round`` (LLM-like outputs, which produce zero deltas).
The context ``k`` implies its own shift for the row,
``s_k[r, c] = mu[c] + b[k, c] + h[r, c] + g_k[r, c]``, where ``g_k`` is
redrawn for another patient's context.  Scenarios differ only in
``delta(k)``:

``unrelated`` (the null scenario; not called ``null`` because pandas reads that as missing)
    ``delta = m[k, c] + e``: a model-specific patient effect and noise,
    unrelated to the reference.  Correct and shuffled context are
    exchangeable, so every endpoint is null.
``aligned``
    ``delta = effect · s_k + m[k, c] + e``: the model shifts the way the
    context it is given implies.  Correct context aligns with the reference
    more than shuffled context does.
``nonspecific``
    ``delta = effect · (mu + h) + m[k, c] + e``: the model has learned which
    items tend to move and moves them the same way whatever context it is
    given.  It agrees with the reference item by item, but correct and
    shuffled context are exchangeable, so only ``context_specificity`` (and
    ``context_sensitivity``) should stay null.
``partial``
    As ``aligned`` with the sign of the effect reversed in the second half
    of the categories.
``attenuated``
    As ``unrelated`` given the patient's own context; given another
    patient's context the whole shift is multiplied by ``1 - effect``
    (``effect`` in [0, 1]).  The correct context moves the scores further,
    so ``context_sensitivity`` should reject; the directions are unrelated
    to the reference, so every other endpoint is null (#40).
``attenuated_nonspecific``
    As ``nonspecific`` with effect ``shared_direction``, and given another
    patient's context the whole shift is multiplied by ``1 - effect``.  The
    model moves the reference's way under any context, only further with the
    correct one, so ``context_specificity`` must stay null (#42).

``row_sd`` adds a factor shared by all categories of a row, to the item's
reference shift ``h`` and to the model's noise: an item that moves in one
category tends to move in the others, as real items do.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from shared.cv import context_swap_groups, context_swap_partners

SCENARIOS = ("unrelated", "aligned", "nonspecific", "partial", "attenuated", "attenuated_nonspecific")
_ATTENUATED = ("attenuated", "attenuated_nonspecific")


@dataclass(frozen=True)
class SimulationDesign:
    """Parameters of one simulated study."""

    scenario: str = "unrelated"
    effect: float = 0.0
    n_patients: int = 10
    items_per_patient: int = 20
    n_categories: int = 10
    n_observers: int = 2
    # Reference observers
    base_logit_mean: float = -2.0
    base_logit_sd: float = 3.0
    shift_mean: float = 0.5
    shift_category_sd: float = 0.5
    patient_sd: float = 0.7
    item_sd: float = 0.7
    interaction_sd: float = 0.7
    observer_sd: float = 0.5
    row_sd: float = 0.0
    # The categories' common shift directions ``mu`` are a fixed property of
    # the taxonomy, drawn once from this seed, so that every replicate of a
    # design has the same estimands.
    category_seed: int = 0
    # Candidate model
    model_cf_sd: float = 0.5
    model_patient_sd: float = 0.3
    model_noise_sd: float = 0.5
    score_round: float | None = 0.05
    shared_direction: float = 0.5  # attenuated_nonspecific only

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario {self.scenario!r}; expected one of {SCENARIOS}.")
        if self.n_patients < 2:
            raise ValueError("A shuffled context needs at least two patients.")
        if self.scenario in _ATTENUATED and not 0.0 <= self.effect <= 1.0:
            raise ValueError("The attenuated scenarios need an effect in [0, 1].")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimulatedStudy:
    """One simulated dataset, in the arrays the endpoint code takes.

    All score and label arrays have shape ``(n_rows, n_categories)``.
    """

    patient_ids: np.ndarray
    category_names: list[str]
    reference_context_free: np.ndarray
    reference_correct_context: np.ndarray
    context_free_scores: np.ndarray
    correct_context_scores: np.ndarray
    shuffled_context_scores: np.ndarray
    shuffled_patient_ids: np.ndarray

    @property
    def delta_reference(self) -> np.ndarray:
        return self.reference_correct_context - self.reference_context_free


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _round(scores: np.ndarray, step: float | None) -> np.ndarray:
    if step is None:
        return scores
    return np.clip(np.round(scores / step) * step, 0.0, 1.0)


def _reference(d: SimulationDesign, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """The patients, the shifts their contexts imply, and the observers' labels."""
    P, C = d.n_patients, d.n_categories
    pids = np.repeat(np.arange(P), d.items_per_patient)
    n = pids.size

    mu = np.random.default_rng(d.category_seed).normal(d.shift_mean, d.shift_category_sd, size=C)
    b = rng.normal(0.0, d.patient_sd, size=(P, C))
    # Drawn only when used, so that every other design keeps its random stream.
    row_h = rng.normal(0.0, d.row_sd, size=(n, 1)) if d.row_sd > 0 else 0.0
    h = rng.normal(0.0, d.item_sd, size=(n, C)) + row_h
    g = rng.normal(0.0, d.interaction_sd, size=(n, C))
    a = rng.normal(d.base_logit_mean, d.base_logit_sd, size=(n, C))
    s = mu + b[pids] + h + g

    def _labels(logit: np.ndarray) -> np.ndarray:
        noise = rng.normal(0.0, d.observer_sd, size=(d.n_observers, *logit.shape))
        return (rng.random(noise.shape) < _sigmoid(logit + noise)).mean(axis=0)

    ref_cf = _labels(a)
    ref_cc = _labels(a + s)
    return {"pids": pids, "mu": mu, "b": b, "h": h, "a": a, "s": s, "ref_cf": ref_cf, "ref_cc": ref_cc}


def _implied_shuffled(
    d: SimulationDesign, ref: dict[str, np.ndarray], donors: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """The shift another patient's context implies for each row."""
    noise = rng.normal(0.0, d.interaction_sd, size=ref["h"].shape)
    return ref["mu"] + ref["b"][donors] + ref["h"] + noise


def _candidate(
    d: SimulationDesign,
    ref: dict[str, np.ndarray],
    donors: np.ndarray,
    implied_shuffled: np.ndarray,
    rng: np.random.Generator,
) -> SimulatedStudy:
    """One candidate model's scores for the reference data."""
    C, pids = d.n_categories, ref["pids"]
    n = pids.size
    m = rng.normal(0.0, d.model_patient_sd, size=(d.n_patients, C))  # model's own patient effect
    sign = np.ones(C)
    if d.scenario == "partial":
        sign[C // 2:] = -1.0

    def _model_shift(context_ids: np.ndarray, implied: np.ndarray, shuffled: bool = False) -> np.ndarray:
        base = m[context_ids] + rng.normal(0.0, d.model_noise_sd, size=(n, C))
        if d.row_sd > 0:
            base = base + rng.normal(0.0, d.row_sd, size=(n, 1))
        if d.scenario == "attenuated_nonspecific":
            base = base + d.shared_direction * (ref["mu"] + ref["h"])
        if d.scenario in _ATTENUATED and shuffled:
            return (1.0 - d.effect) * base
        if d.scenario in ("aligned", "partial"):
            return base + d.effect * sign * implied
        if d.scenario == "nonspecific":
            return base + d.effect * (ref["mu"] + ref["h"])
        return base

    logit = ref["a"] + rng.normal(0.0, d.model_cf_sd, size=(n, C))
    cf = _round(_sigmoid(logit), d.score_round)
    cc = _round(_sigmoid(logit + _model_shift(pids, ref["s"])), d.score_round)
    sh = _round(_sigmoid(logit + _model_shift(donors, implied_shuffled, shuffled=True)), d.score_round)

    return SimulatedStudy(
        patient_ids=pids,
        category_names=[f"c{i}" for i in range(C)],
        reference_context_free=ref["ref_cf"],
        reference_correct_context=ref["ref_cc"],
        context_free_scores=cf,
        correct_context_scores=cc,
        shuffled_context_scores=sh,
        shuffled_patient_ids=donors,
    )


def simulate_study(design: SimulationDesign, rng: np.random.Generator) -> SimulatedStudy:
    """Draw one dataset from ``design``."""
    ref = _reference(design, rng)
    # Shuffled context: another patient, drawn per row.
    offsets = rng.integers(1, design.n_patients, size=ref["pids"].size)
    donors = (ref["pids"] + offsets) % design.n_patients
    return _candidate(design, ref, donors, _implied_shuffled(design, ref, donors, rng), rng)


# What a design says about the candidate model; the rest describes the dataset.
_MODEL_FIELDS = frozenset({
    "scenario", "effect", "model_cf_sd", "model_patient_sd", "model_noise_sd", "score_round",
    "shared_direction",
})


def simulate_candidates(
    designs: Sequence[SimulationDesign], rng: np.random.Generator
) -> list[SimulatedStudy]:
    """Several candidate models scoring one dataset, one study per design (#12).

    The studies share patients, items, reference labels and shuffled contexts.
    As when tracks are compared, a patient's shuffled context is its
    context-swap partner's for all its items. The models' own effects and noise
    are independent.

    Raises:
        ValueError: If the designs differ in anything but the model.
    """
    first = designs[0].to_dict()
    for design in designs[1:]:
        differing = [
            k for k, v in design.to_dict().items() if k not in _MODEL_FIELDS and v != first[k]
        ]
        if differing:
            raise ValueError(f"The designs describe different datasets: {', '.join(differing)}.")
    ref = _reference(designs[0], rng)
    groups = context_swap_groups(range(designs[0].n_patients), int(rng.integers(2**31)))
    partner_of = context_swap_partners(groups)
    donors = np.array([partner_of[int(p)] for p in ref["pids"]])
    implied = _implied_shuffled(designs[0], ref, donors, rng)
    return [_candidate(design, ref, donors, implied, rng) for design in designs]
