"""Tests for the duplicate handling and the group-aware split in src.data (no dataset needed)."""

import numpy as np

from src.data import check_disjoint, deduplicate, group_pairs, stratified_group_split


def test_group_pairs_merges_chains():
    assert group_pairs(6, [(0, 1), (1, 2), (4, 5)]) == [[0, 1, 2], [4, 5]]


def test_duplicates_with_the_same_label_keep_one_copy():
    labels = np.array([3, 3, 1, 2])
    keep, dropped, conflicting = deduplicate(labels, [[0, 1]])
    assert keep.tolist() == [0, 2, 3] and dropped.tolist() == [1] and conflicting == 0


def test_duplicates_with_conflicting_labels_are_all_dropped():
    labels = np.array([3, 4, 1, 2])
    keep, dropped, conflicting = deduplicate(labels, [[0, 1]])
    assert keep.tolist() == [2, 3] and dropped.tolist() == [0, 1] and conflicting == 1


def test_group_split_keeps_groups_together_and_parts_disjoint():
    rng = np.random.default_rng(0)
    n = 2000
    labels = rng.integers(0, 4, n)
    indices = np.arange(n)
    groups = [[i, i + 1, i + 2] for i in range(0, 300, 3)]   # 100 groups of neighbours
    train, val, test = stratified_group_split(indices, labels, groups)
    check_disjoint(train, val, test)
    assert len(train) + len(val) + len(test) == n
    part = {int(i): k for k, p in enumerate((train, val, test)) for i in p}
    for g in groups:
        assert len({part[i] for i in g}) == 1
    assert abs(len(test) / n - 0.15) < 0.02 and abs(len(val) / n - 0.15) < 0.02


def test_split_is_reproducible_with_the_seed():
    labels = np.random.default_rng(1).integers(0, 3, 500)
    a = stratified_group_split(np.arange(500), labels, [])
    b = stratified_group_split(np.arange(500), labels, [])
    assert all((x == y).all() for x, y in zip(a, b))
