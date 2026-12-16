import numpy as np
import pytest

from reproduction.metrics import compute_modularity, compute_nf1, evaluate_clustering


def test_nf1_perfect_and_merged():
    y = np.repeat([0, 1], 4)
    assert compute_nf1(y, 1 - y) == pytest.approx(1)
    # Mot cum du doan chua ca hai: F1 = 2*4/(8+4) cho moi cum that, coverage 1, redundancy 1/2.
    assert compute_nf1(y, np.zeros(8, int)) == pytest.approx((2 / 3) / 0.5)


def test_nf1_split_is_penalised():
    y = np.repeat([0, 1], 4)
    pred = np.array([0, 0, 1, 1, 2, 2, 2, 2])
    # F1 = 2/3, 2/3, 1; coverage 1; redundancy 3/2.
    assert compute_nf1(y, pred) == pytest.approx((7 / 9) / 1.5)


def test_modularity_two_cliques():
    A = np.kron(np.eye(2), np.ones((4, 4)) - np.eye(4))
    assert compute_modularity(A, np.repeat([0, 1], 4)) == pytest.approx(0.5)


def test_nodes_without_true_label_are_ignored():
    full = evaluate_clustering([0, 0, 1, 1, -1, -1], [1, 1, 0, 0, 0, 1])
    assert full == evaluate_clustering([0, 0, 1, 1], [1, 1, 0, 0]) and full["NMI"] == 1
