"""Tests for shared.cv.context_swap (context-swap groups and their splits)."""
from __future__ import annotations

import numpy as np
import pytest

from shared.cv import (
    CVScheme,
    context_swap_groups,
    context_swap_partners,
    group_splits,
)


def test_pairs_with_one_triple_when_odd():
    groups = context_swap_groups([str(i) for i in range(7)], seed=1)
    assert sorted(len(g) for g in groups) == [2, 2, 3]
    assert sorted(p for g in groups for p in g) == [str(i) for i in range(7)]


def test_groups_ignore_duplicates_and_row_order():
    a = context_swap_groups(["b", "a", "c", "d", "a"], seed=3)
    b = context_swap_groups(["d", "c", "b", "a"], seed=3)
    assert a == b


@pytest.mark.parametrize("n", [9, 10, 12, 25, 101])
def test_groups_do_not_depend_on_how_ids_are_stored(n):
    """Track 1 holds IDs as integers, Tracks 2 and 3 as text (#12)."""
    ids = range(1, n + 1)
    as_int = [[int(p) for p in g] for g in context_swap_groups(ids, seed=123)]
    for stored in (
        [str(i) for i in ids],
        [f"{i}.0" for i in ids],
        [f"{i:03d}" for i in ids],
        [float(i) for i in ids],
    ):
        groups = context_swap_groups(stored, seed=123)
        assert [[int(float(p)) for p in g] for g in groups] == as_int


def test_text_id_groups_are_pinned():
    """Track 2's pairs under protocol v1; a change here changes reported values."""
    groups = context_swap_groups([str(i) for i in range(1, 11)], seed=123)
    assert groups == [["7", "4"], ["1", "2"], ["10", "5"], ["6", "8"], ["3", "9"]]


def test_non_numeric_ids():
    ids = ["P10", "P2", "P1", "a-7"]
    groups = context_swap_groups(ids, seed=1)
    assert sorted(p for g in groups for p in g) == sorted(ids)


def test_fewer_than_two_patients_gives_no_groups():
    assert context_swap_groups(["only"], seed=0) == []


def test_partners_rotate_within_group():
    partners = context_swap_partners([["a", "b"], ["c", "d", "e"]])
    assert partners == {"a": "b", "b": "a", "c": "d", "d": "e", "e": "c"}
    assert all(p != q for p, q in partners.items())


def test_group_splits_hold_out_whole_groups():
    pids = np.repeat([str(i) for i in range(7)], 3)
    groups = context_swap_groups(pids, seed=5)
    partners = context_swap_partners(groups)
    splits = group_splits(pids, groups)
    assert len(splits) == len(groups)
    seen = []
    for train, val in splits:
        held = set(pids[val].tolist())
        assert held.isdisjoint(pids[train].tolist())
        # Every held-out patient's partner is held out too.
        assert {partners[p] for p in held} <= held
        seen.extend(val.tolist())
    assert sorted(seen) == list(range(len(pids)))


def test_group_kfold_over_groups():
    pids = np.array([str(i) for i in range(10)])
    groups = context_swap_groups(pids, seed=0)
    splits = group_splits(pids, groups, CVScheme("group_kfold", n_splits=2, seed=4))
    assert len(splits) == 2
    partners = context_swap_partners(groups)
    for _, val in splits:
        held = set(pids[val].tolist())
        assert {partners[p] for p in held} <= held


def test_patient_without_group_is_rejected():
    with pytest.raises(ValueError, match="no context-swap group"):
        group_splits(np.array(["a", "b", "z"]), [["a", "b"]])
