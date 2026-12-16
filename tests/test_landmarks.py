import numpy as np

from reproduction.dataset import generate_syn_fix
from reproduction.landmarks import dynamic_scores, select_landmarks, top_dynamic
from reproduction.models import compute_ppmi


def test_landmarks_are_unique_and_balanced():
    graphs, truth = generate_syn_fix(100)
    marks, part = select_landmarks(compute_ppmi(graphs[1]), compute_ppmi(graphs[0]), 4, 64)
    assert len(np.unique(marks)) == 64
    assert np.bincount(part[marks]).tolist() == [16] * 4


def test_small_cluster_still_gives_full_landmark_set():
    X = np.vstack([np.zeros((3, 5)), np.ones((17, 5)) * 9 + np.arange(17)[:, None] * 1e-3])
    marks, part = select_landmarks(X, None, 2, 10)
    assert len(np.unique(marks)) == 10 and set(part[marks]) == {0, 1}


def test_score_matches_eq14_written_out():
    graphs, _ = generate_syn_fix(100, T=3)
    parts = [select_landmarks(compute_ppmi(A), None, 4, 64)[1] for A in graphs]
    a, t = 5, 1
    center = [graphs[s][parts[s] == parts[s][a]].mean(axis=0) for s in range(3)]
    w, w_bar, theta, theta_bar = graphs[t][a], sum(g[a] for g in graphs) / 3, center[t], sum(center) / 3
    expected = np.sum((w - w_bar) ** 2) + np.sum(((w - theta) - (w - theta_bar)) ** 2)
    assert np.isclose(dynamic_scores(graphs, parts, t)[a], expected)


def test_rewired_node_scores_highest_and_single_snapshot_works():
    block = np.kron(np.eye(2), np.ones((10, 10))) - np.eye(20)
    moved = block.copy()
    moved[0, :], moved[:, 0] = 0, 0
    moved[0, 10:], moved[10:, 0] = 1, 1
    before, after = np.repeat([0, 1], 10), np.r_[1, np.zeros(9, int), np.ones(10, int)]
    scores = dynamic_scores([block, moved, moved], [before, after, after], 1)
    assert scores.argmax() == 0 and top_dynamic(scores, 0.05).tolist() == [0]
    assert np.allclose(dynamic_scores([block], [before], 0), 0)


def test_position_past_flags_only_nodes_that_already_moved():
    block = np.kron(np.eye(2), np.ones((10, 10))) - np.eye(20)
    before, after = np.repeat([0, 1], 10), np.r_[1, np.zeros(9, int), np.ones(10, int)]
    graphs, parts = [block] * 3, [before, before, after]
    assert np.allclose(dynamic_scores(graphs, parts, 1, window=(-1, 0), structure=False), 0)  # nut 0 chi doi o t=2
    assert dynamic_scores(graphs, parts, 2, window=(-1, 0), structure=False).argmax() == 0


def test_score_parts_add_up():
    graphs, _ = generate_syn_fix(100, T=3)
    parts = [select_landmarks(compute_ppmi(A), None, 4, 64)[1] for A in graphs]
    structure = ((graphs[1] - sum(graphs) / 3) ** 2).sum(axis=1)
    assert np.allclose(dynamic_scores(graphs, parts, 1), dynamic_scores(graphs, parts, 1, structure=False) + structure)


def test_past_window_never_reads_future():
    graphs, _ = generate_syn_fix(100, T=3)
    parts = [select_landmarks(compute_ppmi(A), None, 4, 64)[1] for A in graphs]
    broken = graphs[:2] + [np.full_like(graphs[2], np.nan)]
    assert np.array_equal(dynamic_scores(graphs, parts, 1, window=(-1, 0)), dynamic_scores(broken, parts[:2], 1, window=(-1, 0)))


def test_normalized_score_gives_both_terms_the_same_mean():
    graphs, _ = generate_syn_fix(100, T=3)
    parts = [select_landmarks(compute_ppmi(A), None, 4, 64)[1] for A in graphs]
    assert np.isclose(dynamic_scores(graphs, parts, 1, normalize=True).mean(), 2)
    assert np.isclose(dynamic_scores(graphs, parts, 1, structure=False, normalize=True).mean(), 1)
