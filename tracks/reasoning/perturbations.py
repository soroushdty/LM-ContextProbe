"""Perturbed versions of a patient's own context, and paraphrased items (#2).

Each perturbation is an extra condition: the item with the correct patient's
context, changed in one way. Comparing its scores with the ``correct_context``
scores shows what in the context the model responds to.

===================  =====================================================
Condition            Change to the context
===================  =====================================================
``drop_<field>``     The field is emptied. Its heading stays, as it does for
                     a patient with nothing recorded there (and as in Track
                     1's ablation).
``reorder_fields``   The sections are put in another order.
``irrelevant_text``  A section of text that says nothing about the patient is
                     added between two sections or at either end.
===================  =====================================================

The new order and the place of the added section are drawn per patient, from
the seed and the patient ID only, so they do not depend on which other patients
or perturbations are in the run. All items of a patient get the same text.

Two more conditions change the item and not the context. They show the item in
other words, from a file (``paraphrase_file``, see
:mod:`tracks.reasoning.paraphrases`): ``paraphrased_context_free`` without
context and ``paraphrased_correct_context`` with the correct patient's.

Canonical path: tracks/reasoning/perturbations.py
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from adapters.paired_context.context_adapter import CONTEXT_FIELDS
from shared.evaluation.perturbation_analysis import DEFAULT_MARGIN

DROP_PREFIX = "drop_"
REORDER = "reorder_fields"
IRRELEVANT = "irrelevant_text"

PARAPHRASED_FREE = "paraphrased_context_free"
PARAPHRASED_CORRECT = "paraphrased_correct_context"

CONTEXT_PERTURBATIONS: tuple[str, ...] = (
    *(DROP_PREFIX + field for field in CONTEXT_FIELDS), REORDER, IRRELEVANT,
)
# Every condition a run can have besides the standard ones, whatever its config asks for.
ALL_PERTURBATIONS: tuple[str, ...] = (
    *CONTEXT_PERTURBATIONS, PARAPHRASED_FREE, PARAPHRASED_CORRECT,
)

# Say nothing new about the patient or the item, so the scores should stay as they are.
NO_CHANGE_EXPECTED: tuple[str, ...] = (
    REORDER, IRRELEVANT, PARAPHRASED_FREE, PARAPHRASED_CORRECT,
)

# The context-free condition with the same wording of the item, where it is not
# the standard one.
OWN_CONTEXT_FREE: dict[str, str] = {PARAPHRASED_CORRECT: PARAPHRASED_FREE}

IRRELEVANT_HEADING = "ADMINISTRATIVE_NOTES"

# Says nothing about the patient, and avoids the subjects of the default classes.
DEFAULT_IRRELEVANT_LINES: tuple[str, ...] = (
    "Visitor parking is on levels 2 and 3 of the garage",
    "The front desk is open from 8 am to 5 pm on weekdays",
    "Appointment reminders are sent two days ahead",
    "The website was redesigned last spring",
    "Forms can be printed double-sided",
)

_KEYS = {"drop_fields", REORDER, IRRELEVANT, "seed", "equivalence_margin", "paraphrase_file"}
DEFAULT_SEED = 123

Sections = list[tuple[str, str]]


@dataclass(frozen=True)
class Perturbations:
    """The perturbations of one run, from the config's ``perturbations`` section."""

    drop_fields: tuple[str, ...] = ()
    reorder: bool = False
    irrelevant_lines: tuple[str, ...] = ()
    seed: int = DEFAULT_SEED
    # Largest movement, as a share of the context effect, that counts as no change.
    equivalence_margin: float = DEFAULT_MARGIN
    # File with the items in other words; None leaves the paraphrased conditions out.
    paraphrase_file: str | None = None

    @classmethod
    def from_config(cls, section: Any) -> Perturbations:
        """Read and check the section; ``None`` means no perturbations.

        Raises:
            ValueError: If a key or a value is not valid.
        """
        if section is None:
            return cls()
        if not isinstance(section, Mapping):
            raise ValueError("'perturbations' must be a mapping or null.")
        unknown = sorted(set(section) - _KEYS, key=str)
        if unknown:
            raise ValueError(
                f"Unknown 'perturbations' key(s): {', '.join(map(str, unknown))}. "
                f"Allowed: {', '.join(sorted(_KEYS))}."
            )

        fields = section.get("drop_fields")
        if fields == "all":
            fields = CONTEXT_FIELDS
        elif fields is None:
            fields = []
        elif not isinstance(fields, list):
            raise ValueError("'perturbations.drop_fields' must be a list of fields or 'all'.")
        wrong = [str(f) for f in fields if f not in CONTEXT_FIELDS]
        if wrong:
            raise ValueError(
                f"Unknown context field(s) in 'perturbations.drop_fields': {', '.join(wrong)}. "
                f"Allowed: {', '.join(CONTEXT_FIELDS)}."
            )

        reorder = section.get(REORDER, False)
        if not isinstance(reorder, bool):
            raise ValueError(f"'perturbations.{REORDER}' must be true or false.")

        lines = section.get(IRRELEVANT, False)
        if isinstance(lines, bool) or lines is None:
            lines = DEFAULT_IRRELEVANT_LINES if lines else ()
        elif not (
            isinstance(lines, list) and lines
            and all(isinstance(line, str) and line.strip() for line in lines)
        ):
            raise ValueError(
                f"'perturbations.{IRRELEVANT}' must be true, false or a list of non-empty lines."
            )

        seed = section.get("seed", DEFAULT_SEED)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("'perturbations.seed' must be a non-negative integer.")

        margin = section.get("equivalence_margin", DEFAULT_MARGIN)
        if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0 < margin < 1:
            raise ValueError("'perturbations.equivalence_margin' must be a number between 0 and 1.")

        paraphrase_file = section.get("paraphrase_file")
        if paraphrase_file is not None and not (
            isinstance(paraphrase_file, str) and paraphrase_file.strip()
        ):
            raise ValueError("'perturbations.paraphrase_file' must be the path of a file or null.")
        return cls(
            drop_fields=tuple(f for f in CONTEXT_FIELDS if f in fields),
            reorder=reorder,
            irrelevant_lines=tuple(line.strip() for line in lines),
            seed=seed,
            equivalence_margin=float(margin),
            paraphrase_file=paraphrase_file,
        )

    @property
    def conditions(self) -> tuple[str, ...]:
        """The conditions to run, in a fixed order."""
        paraphrased = (PARAPHRASED_FREE, PARAPHRASED_CORRECT) if self.paraphrase_file else ()
        return (*self.context_conditions, *paraphrased)

    @property
    def context_conditions(self) -> tuple[str, ...]:
        """The conditions that change the context, which :meth:`apply` makes."""
        return (
            *(DROP_PREFIX + field for field in self.drop_fields),
            *([REORDER] if self.reorder else []),
            *([IRRELEVANT] if self.irrelevant_lines else []),
        )

    def _rng(self, condition: str, patient_id: str) -> np.random.Generator:
        digest = hashlib.sha256(f"{condition}\n{patient_id}".encode()).digest()
        return np.random.default_rng([self.seed, int.from_bytes(digest[:8], "big")])

    def apply(self, condition: str, patient_id: str, sections: Sections) -> Sections:
        """The patient's ``(heading, text)`` sections, changed as ``condition`` says.

        Raises:
            ValueError: If the run does not have this condition, or if it does
                not change the context.
        """
        if condition not in self.context_conditions:
            raise ValueError(f"Not a context perturbation of this run: {condition!r}")
        if condition == REORDER:
            rng = self._rng(condition, patient_id)
            unchanged = np.arange(len(sections))
            order = rng.permutation(len(sections))
            while len(sections) > 1 and np.array_equal(order, unchanged):
                order = rng.permutation(len(sections))
            return [sections[i] for i in order]
        if condition == IRRELEVANT:
            place = int(self._rng(condition, patient_id).integers(len(sections) + 1))
            added = (IRRELEVANT_HEADING, "\n".join(f"- {line}" for line in self.irrelevant_lines))
            return [*sections[:place], added, *sections[place:]]
        dropped = condition.removeprefix(DROP_PREFIX).upper()
        return [(heading, "" if heading == dropped else text) for heading, text in sections]
