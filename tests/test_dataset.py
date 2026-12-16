import hashlib

import numpy as np
import pytest
from sklearn.metrics import normalized_mutual_info_score as nmi

from reproduction.dataset import generate_syn_fix, generate_syn_var, internal_external_degree, keep_static_edges, load_birthdeath
from reproduction.models import spectral_clustering


@pytest.mark.parametrize("make", [lambda: generate_syn_fix(0), lambda: generate_syn_fix(0, "gen_syn2"), lambda: generate_syn_var(0)])
def test_graphs_are_simple_and_undirected(make):
    graphs, truth = make()
    assert len(graphs) == len(truth) == 10
    for A in graphs:
        assert np.array_equal(A, A.T) and not A.diagonal().any() and set(np.unique(A)) == {0.0, 1.0}


def test_syn_fix_moves_three_nodes_per_community():
    _, truth = generate_syn_fix(1)
    for prev, cur in zip(truth, truth[1:]):
        assert np.bincount(cur).tolist() == [32] * 4
        moved = prev != cur
        assert moved.sum() == 12 and np.bincount(prev[moved]).tolist() == [3] * 4


def test_syn_var_follows_appendix_c():
    graphs, truth = generate_syn_var(1)
    assert [len(np.unique(y)) for y in truth] == [4, 5, 6, 7, 8, 8, 7, 6, 5, 4]
    assert np.bincount(truth[4]).tolist() == [32] * 8
    for t in range(5):
        assert np.array_equal(graphs[t], graphs[9 - t]) and np.array_equal(truth[t], truth[9 - t])


@pytest.mark.parametrize("make,expected", [
    (lambda s: generate_syn_fix(s), (13, 3)),
    (lambda s: generate_syn_fix(s, "gen_syn2"), (9.2, 5.9)),
    (lambda s: generate_syn_var(s), (13, 3)),
])
def test_expected_degrees(make, expected):
    pairs = [internal_external_degree(A, y) for s in range(3) for A, y in zip(*make(s))]
    assert np.allclose(np.mean(pairs, axis=0), expected, atol=0.5)


@pytest.mark.parametrize("make", [generate_syn_fix, generate_syn_var])
def test_newman_level_is_solvable(make):
    scores = [nmi(y, spectral_clustering(A, len(np.unique(y)))) for s in (100, 101, 102) for A, y in zip(*make(s))]
    print("spectral NMI", np.mean(scores))
    assert np.mean(scores) >= 0.95


def test_keep_static_edges_changes_only_moved_nodes():
    graphs, truth = generate_syn_fix(100)
    kept = keep_static_edges(graphs, truth)
    for t in range(1, 10):
        still = truth[t] == truth[t - 1]
        assert np.array_equal(kept[t][np.ix_(still, still)], kept[t - 1][np.ix_(still, still)])
        assert np.array_equal(kept[t], kept[t].T)


def _digest(graphs, truth):
    return hashlib.sha256(np.stack(graphs).astype(np.uint8).tobytes() + np.stack(truth).astype(np.int64).tobytes()).hexdigest()[:16]


def test_defaults_unchanged():
    assert _digest(*generate_syn_fix(0)) == "e1e75efa35efe69c"
    assert _digest(*generate_syn_fix(0, "gen_syn2")) == "a91df63a7eddb552"
    assert _digest(*generate_syn_var(0)) == "18ee8932603bc572"


def test_keep_var_is_mirrored():
    graphs, truth = generate_syn_var(0, edges="keep")
    for t in range(5):
        assert np.array_equal(graphs[t], graphs[9 - t]) and np.array_equal(truth[t], truth[9 - t])


@pytest.mark.parametrize("make", [generate_syn_fix, generate_syn_var])
def test_keep_changes_only_moved_nodes(make):
    graphs, truth = make(0, edges="keep")
    for t in range(1, 5):
        still = np.ix_(*[np.where(truth[t] == truth[t - 1])[0]] * 2)
        assert np.array_equal(graphs[t][still], graphs[t - 1][still]) and not np.array_equal(graphs[t], graphs[t - 1])


def test_moves_two():
    _, truth = generate_syn_fix(0, moves=2)
    for prev, cur in zip(truth, truth[1:]):
        assert (prev != cur).sum() == 24 and np.bincount(cur).tolist() == [32] * 4


def test_unknown_edges_is_rejected():
    with pytest.raises(ValueError):
        generate_syn_fix(0, edges="x")


def test_birthdeath_sample():
    graphs, truth = load_birthdeath()
    assert len(graphs) == len(truth) == 10 and graphs[0].shape == (2394, 2394)
    for A, y in zip(graphs, truth):
        assert np.array_equal(A, A.T) and not A.diagonal().any()
        assert len(np.unique(y[y >= 0])) == 7 and (A.sum(axis=1)[y >= 0] > 0).all()
