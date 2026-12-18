import numpy as np
import pytest
from sklearn.metrics import normalized_mutual_info_score as nmi

from reproduction import dygmf
from reproduction.dataset import generate_syn_fix, generate_syn_var
from reproduction.dygmf import DyGMF, biclustering, project_simplex, quadratic_gradient, read_clusters
from reproduction.landmarks import dynamic_scores, select_landmarks, top_dynamic
from reproduction.models import compute_ppmi


@pytest.fixture(scope="module")
def fix():
    graphs, truth = generate_syn_fix(100, T=3)
    return graphs, truth, DyGMF(seed=0).fit_predict(graphs, [4] * 3)


def test_project_simplex():
    X = np.random.default_rng(0).normal(size=(50, 7)) * 3
    P = project_simplex(X)
    assert (P >= 0).all() and np.allclose(P.sum(axis=1), 1)
    assert np.allclose(project_simplex(P), P)
    # Dieu kien toi uu cua phep chieu: <x - p, q - p> <= 0 voi moi q trong simplex.
    for q in np.eye(7):
        assert (((X - P) * (q - P)).sum(axis=1) <= 1e-9).all()


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    Z, B, Y, L, A, anchor = (rng.random(s) for s in [(4, 5), (5, 9), (4, 9), (4, 5), (5, 3), (4, 3)])
    f = lambda Z: ((Y - Z @ B) ** 2).sum() + (L * Z).sum() + 0.7 * ((Z @ A - anchor) ** 2).sum()
    numeric = np.zeros_like(Z)
    for i in np.ndindex(Z.shape):
        step = np.zeros_like(Z)
        step[i] = 1e-6
        numeric[i] = (f(Z + step) - f(Z - step)) / 2e-6
    assert np.allclose(quadratic_gradient(Z, B, Y, L, 0.7, A, anchor), numeric, atol=1e-5)


@pytest.mark.parametrize("project", [project_simplex, dygmf._nonneg])
def test_descend_never_increases_objective(project):
    rng = np.random.default_rng(2)
    B, Y, L, A, anchor = rng.random((6, 20)), rng.random((8, 20)), rng.random((8, 6)), rng.random((6, 4)), rng.random((8, 4))
    Z = project(rng.random((8, 6)))
    f = lambda Z: ((Y - Z @ B) ** 2).sum() + (L * Z).sum() + 2.0 * ((Z @ A - anchor) ** 2).sum()
    values = [f(Z)]
    for _ in range(30):
        Z = dygmf._descend(Z, B, Y, project, 1, L, 2.0, A, anchor)
        values.append(f(Z))
    assert (np.diff(values) <= 1e-9).all() and values[-1] < values[0]


def test_bicluster_cost_equals_normalized_laplacian_trace():
    C = project_simplex(np.random.default_rng(3).random((12, 5)))
    S = np.block([[np.zeros((12, 12)), C], [C.T, np.zeros((5, 5))]])
    d = S.sum(axis=1)
    smallest = np.linalg.eigvalsh(np.eye(17) - S / np.sqrt(np.outer(d, d)))[:3].sum()
    assert np.isclose((C * biclustering(C, 3)[0]).sum(), smallest)


def test_components_are_read_directly():
    C = np.zeros((6, 4))
    C[:2, 0], C[2:4, 1], C[4:, 2], C[5, 3] = 1, 1, 0.5, 0.5
    assert nmi(read_clusters(C, 3), [0, 0, 1, 1, 2, 2]) == pytest.approx(1)


def test_constraints_and_static_nodes(fix):
    _, _, out = fix
    for t, (C, H) in enumerate(zip(out["C"], out["H"])):
        assert (C >= 0).all() and (H >= 0).all() and np.allclose(C.sum(axis=1), 1)
        if t:
            static = np.setdiff1d(np.arange(128), out["dynamic"][t])
            assert len(static) == 128 - 21
            assert np.array_equal(C[static], out["C"][t - 1][static])
            assert np.array_equal(H[:, static], out["H"][t - 1][:, static])
            moving_marks = np.intersect1d(out["dynamic"][t], out["landmarks"][t])
            assert len(moving_marks) and not np.allclose(C[moving_marks], out["C"][t - 1][moving_marks])


@pytest.mark.parametrize("variant", ["full", "no_tsmf", "no_br", "no_seu"])
def test_single_snapshot_is_solved(variant):
    graphs, truth = generate_syn_fix(101, T=1)
    assert nmi(truth[0], DyGMF(variant=variant, seed=1).fit_predict(graphs, [4])["labels"][0]) >= 0.95


def test_without_seu_does_not_decay():
    graphs, truth = generate_syn_fix(102)
    scores = [nmi(y, l) for y, l in zip(truth, DyGMF(variant="no_seu", seed=2).fit_predict(graphs, [4] * 10)["labels"])]
    assert min(scores) >= 0.95


@pytest.mark.parametrize("n_subsets", [2, 4])
def test_more_subsets_still_recover_communities(n_subsets):
    graphs, truth = generate_syn_fix(100, T=2)
    out = DyGMF(variant="no_seu", n_subsets=n_subsets, seed=0).fit_predict(graphs, [4, 4])
    assert min(nmi(y, l) for y, l in zip(truth, out["labels"])) >= 0.95


def test_changing_number_of_clusters():
    graphs, truth = generate_syn_var(100)
    ks = [len(np.unique(y)) for y in truth]
    labels = DyGMF(seed=0).fit_predict(graphs, ks)["labels"]
    assert [len(np.unique(l)) for l in labels] == ks


def test_isolated_node_and_no_dynamic_landmark():
    graphs, _ = generate_syn_fix(100, T=2)
    graphs = [A.copy() for A in graphs]
    for A in graphs:
        A[7], A[:, 7] = 0, 0
        assert np.isfinite(compute_ppmi(A)).all()
    out = DyGMF(seed=0).fit_predict(graphs, [4, 4])
    assert np.isfinite(out["C"][1]).all()
    model = DyGMF(seed=0)
    model.rng = np.random.default_rng(0)
    others = np.setdiff1d(np.arange(128), out["landmarks"][1])[:5]
    C, _ = model._factorize(compute_ppmi(graphs[1]), out["C"][0], out["H"][0], out["landmarks"][1], others, 4, 0.0)
    assert np.array_equal(C[out["landmarks"][1]], out["C"][0][out["landmarks"][1]])


def test_same_seed_same_result(fix):
    graphs, _, out = fix
    again = DyGMF(seed=0).fit_predict(graphs, [4] * 3)
    assert all(np.array_equal(a, b) for a, b in zip(out["labels"], again["labels"]))


def test_prev_seu_does_not_use_the_next_snapshot():
    graphs, _ = generate_syn_fix(100, T=3)
    short = DyGMF(variant="prev_seu", seed=0).fit_predict(graphs[:2], [4] * 2)
    full = DyGMF(variant="prev_seu", seed=0).fit_predict(graphs, [4] * 3)
    assert np.array_equal(short["labels"][1], full["labels"][1]) and len(full["dynamic"][1]) == 21


def test_prev_seu_equals_explicit_options():
    graphs, _ = generate_syn_fix(100, T=4)
    a = DyGMF(variant="prev_seu", seed=0).fit_predict(graphs, [4] * 4)["labels"]
    b = DyGMF(seu_window=(-1, 0), seu_structure=False, seed=0).fit_predict(graphs, [4] * 4)["labels"]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_top_singular_matches_svd_on_large_matrices():
    for shape in ((70, 90), (90, 70)):
        B = np.random.default_rng(4).random(shape)
        U, s, Vt = np.linalg.svd(B, full_matrices=False)
        X, Y = dygmf._top_singular(B, 3)
        assert np.allclose(np.abs((X * U[:, :3]).sum(0)), 1) and np.allclose(np.abs((Y * Vt[:3]).sum(1)), 1)


def test_subset_br_changes_result_and_is_off_for_landmarks():
    graphs, _ = generate_syn_fix(100, T=1)
    run = lambda **kw: DyGMF(seed=0, beta=100.0, **kw).fit_predict(graphs, [4])
    subset, full, none = run(), run(br="full"), run(variant="no_br")
    marks = subset["landmarks"][0]
    others = np.setdiff1d(np.arange(128), marks)
    assert np.allclose(subset["C"][0][marks], none["C"][0][marks]) and not np.allclose(full["C"][0][marks], none["C"][0][marks])
    assert not np.allclose(subset["C"][0][others], none["C"][0][others])


def test_nodes_without_edges_are_skipped():
    graphs, _ = generate_syn_fix(100, T=3)
    graphs = [A.copy() for A in graphs]
    gone = np.arange(28)
    for A in graphs[1:]:
        A[gone], A[:, gone] = 0, 0
    for variant in ("full", "no_seu", "random_seu", "prev_seu", "norm_seu", "no_tsmf"):
        out = DyGMF(variant=variant, seed=0).fit_predict(graphs, [4] * 3)
        for t in (1, 2):
            assert (out["labels"][t][gone] == -1).all() and (out["labels"][t][28:] >= 0).all()
            assert not np.isin(gone, out["dynamic"][t]).any() and not np.isin(gone, out["landmarks"][t]).any()
            assert np.array_equal(out["C"][t][gone], out["C"][0][gone])
            if variant == "full":
                assert len(out["dynamic"][t]) == 16 and len(out["landmarks"][t]) == 50


def test_subset_c_regularizes_only_nodes_outside_the_landmarks():
    # Mot tap con, landmark khong co BR: chi nut ngoai landmark bi anh huong.
    graphs, _ = generate_syn_fix(100, T=2)
    out = DyGMF(seed=0, beta=100.0, br="subset_c").fit_predict(graphs, [4, 4])
    none = DyGMF(seed=0, variant="no_br").fit_predict(graphs, [4, 4])
    marks = out["landmarks"][0]
    others = np.setdiff1d(np.arange(128), marks)
    assert np.allclose(out["C"][0][marks], none["C"][0][marks]) and not np.allclose(out["C"][0][others], none["C"][0][others])
    assert np.allclose(out["C"][1].sum(axis=1), 1) and (out["C"][1] >= 0).all()


def test_integer_graphs_give_the_same_result():
    graphs, _ = generate_syn_fix(100, T=3)
    a = DyGMF(seed=0).fit_predict(graphs, [4] * 3)
    b = DyGMF(seed=0).fit_predict([A.astype(np.uint8) for A in graphs], [4] * 3)
    assert all(np.array_equal(x, y) for x, y in zip(a["labels"], b["labels"])) and np.allclose(a["C"][2], b["C"][2])


def test_float32_stays_float32_and_gives_the_same_clusters():
    graphs, truth = generate_syn_fix(100, T=3, edges="keep")
    for variant in ("full", "no_seu"):
        a, b = (DyGMF(seed=0, r=32, n_subsets=2, br="subset_c", variant=variant, dtype=d).fit_predict(graphs, [4] * 3) for d in (np.float64, np.float32))
        assert b["C"][2].dtype == b["H"][2].dtype == np.float32
        assert all(nmi(x, y) > 0.95 for x, y in zip(a["labels"], b["labels"]))


def test_largest_eigenvalue_is_a_safe_bound_on_large_matrices():
    K = np.random.default_rng(0).random((1600, 60))
    S = K @ K.T
    top = np.linalg.eigvalsh(S)[-1]
    assert top <= dygmf._largest_eigenvalue(S) <= 1.02 * top


def test_compact_start_has_low_rank_until_dynamic_landmarks_restart():
    graphs, truth = generate_syn_var(100, edges="keep")
    ks = [len(np.unique(y)) for y in truth]
    out = DyGMF(r=16, beta=0.0, init="compact", variant="oracle_seu").fit_predict(graphs[:3], ks[:3], truth)
    assert np.ptp(out["C"][0][:, ks[0]:], axis=1).max() < 1e-12  # cac cot du giong het nhau
    assert np.linalg.matrix_rank(out["C"][0]) <= ks[0] + 1 < np.linalg.matrix_rank(out["C"][1])
    assert np.allclose(out["C"][1].sum(axis=1), 1)


def test_restart_changes_only_the_given_nodes(fix):
    model = DyGMF(r=8, init="compact")
    model.rng = np.random.default_rng(0)
    C, H = np.full((6, 8), 1 / 8), np.ones((8, 6))
    C2, H2 = model._restart(C, H, np.array([1, 4]), 1.0)
    changed = np.array([False, True, False, False, True, False])
    assert ((C2 != C).any(axis=1) == changed).all() and ((H2 != H).any(axis=0) == changed).all()
    assert np.allclose(C2.sum(axis=1), 1) and (C == 1 / 8).all()


def test_ppmi_space_scores_the_ppmi_matrices(fix):
    graphs, _, _ = fix
    out = DyGMF(r=8, beta=0.0, seu_space="ppmi").fit_predict(graphs[:3], [4] * 3)
    M = [compute_ppmi(A) for A in graphs[:3]]
    parts = [select_landmarks(M[t], M[t - 1] if t else None, 4, 64)[1] for t in range(3)]
    assert (out["dynamic"][1] == top_dynamic(dynamic_scores(M, parts, 1), 0.16)).all()


def test_bad_options_are_rejected():
    for bad in ({"seu_space": "x"}, {"init": "x"}, {"readout": "x"}, {"init": "compact", "variant": "no_seu"}):
        with pytest.raises(ValueError):
            DyGMF(**bad)
