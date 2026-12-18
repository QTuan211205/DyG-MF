import numpy as np
import pandas as pd

from reproduction.dataset import generate_syn_fix
from reproduction.noise import HIGH, PAIRS, add_noise_edges, compare, h8_holds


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
