import numpy as np
import pandas as pd

from reproduction.dataset import generate_syn_fix
from reproduction.noise import HIGH, PAIRS, add_active_noise_edges, add_noise_edges, compare, h8_holds


def test_noise_adds_the_right_number_of_new_edges():
    graphs, _ = generate_syn_fix(0, T=3, edges="keep")
    for A, B in zip(graphs, add_noise_edges(graphs, 0.2, 0)):
        edges = np.count_nonzero(A) / 2
        assert np.count_nonzero(B) / 2 == edges + round(0.2 * edges)
        assert (B == B.T).all() and not B.diagonal().any() and (B >= A).all() and set(np.unique(B)) == {0.0, 1.0}


def test_noise_levels_are_nested_and_zero_changes_nothing():
    graphs, _ = generate_syn_fix(0, T=2, edges="keep")
    low, high = add_noise_edges(graphs, 0.05, 7), add_noise_edges(graphs, 0.3, 7)
    assert all((b >= a).all() for a, b in zip(low, high))
    assert all((a == b).all() for a, b in zip(graphs, add_noise_edges(graphs, 0.0, 7)))


def test_noise_differs_between_snapshots_of_the_same_graph():
    A = generate_syn_fix(0, T=1)[0][0]
    first, second = add_noise_edges([A, A], 0.1, 0)
    assert (first != second).any()


def _table(gain):
    rows = [{"Dataset": d, "Method": m, "Noise": x, "Seed": s, "NMI": 0.8 + (gain[d] if m == a else 0.0)}
            for d in gain for a, b in PAIRS for m in (a, b) for x in (0.0, *HIGH) for s in range(10)]
    return pd.DataFrame(rows)


def test_h8_needs_both_main_datasets_and_ties_are_not_wins():
    assert h8_holds(compare(_table({"SYN-FIX": 0.01, "SYN-VAR": 0.01})))
    assert not h8_holds(compare(_table({"SYN-FIX": 0.01, "SYN-VAR": 0.0})))
    assert not h8_holds(compare(_table({"SYN-FIX": 0.01, "SYN-VAR": -0.01})))


def test_active_noise_keeps_isolated_nodes_isolated_and_preserves_dtype():
    A = np.zeros((20, 20), dtype=np.uint8)
    for i in range(10):
        j = (i + 1) % 10
        A[i, j] = A[j, i] = 1
    out = add_active_noise_edges([A], 0.3, 5)[0]
    assert out.dtype == np.uint8 and np.array_equal(out, out.T) and not out.diagonal().any()
    assert np.count_nonzero(out) // 2 == 10 + round(0.3 * 10)
    assert not out[10:].any() and not out[:, 10:].any()
    assert np.array_equal(add_active_noise_edges([A], 0.0, 5)[0], A)
    low = add_active_noise_edges([A], 0.1, 5)[0]
    assert (out >= low).all()


def test_active_noise_large_sparse_branch_is_nested_and_clean():
    n, n_act = 1100, 1050
    A = np.zeros((n, n), dtype=np.uint8)
    idx = np.arange(n_act)
    nxt = (idx + 1) % n_act
    A[idx, nxt] = A[nxt, idx] = 1
    low = add_active_noise_edges([A], 0.05, 3)[0]
    high = add_active_noise_edges([A], 0.20, 3)[0]
    for frac, B in ((0.05, low), (0.20, high)):
        assert B.dtype == np.uint8 and np.array_equal(B, B.T) and not B.diagonal().any()
        assert np.count_nonzero(B) // 2 == n_act + round(frac * n_act)
        assert not B[n_act:].any() and not B[:, n_act:].any()
        assert (B >= A).all()
    assert (high >= low).all()
