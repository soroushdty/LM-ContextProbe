"""
shared.cv — Patient-grouped cross-validation splits.

Canonical path: shared/cv/
"""

from .context_swap import (  # noqa: F401
    context_swap_groups,
    context_swap_partners,
    group_splits,
)
from .patient_splits import (  # noqa: F401
    CVScheme,
    held_out_patients,
    lopo_splits,
    patient_splits,
    patient_to_fold,
    resolve_cv,
)

__all__ = [
    "CVScheme",
    "context_swap_groups",
    "context_swap_partners",
    "group_splits",
    "held_out_patients",
    "lopo_splits",
    "patient_splits",
    "patient_to_fold",
    "resolve_cv",
]
