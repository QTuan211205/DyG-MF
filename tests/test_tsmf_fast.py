import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.metrics import normalized_mutual_info_score as nmi

from reproduction.dataset import generate_syn_fix, generate_syn_var
from reproduction.dygmf import DyGMF, biclustering, project_simplex
from reproduction.landmarks import dynamic_scores, pick_landmarks, select_landmarks
from reproduction.metrics import evaluate_clustering
from reproduction.models import StandardMF, compute_ppmi, compute_ppmi_sparse
from reproduction.tsmf_block import BlockSparseTSMF, peak_ram_mb


def test_project_simplex_preserves_float32():
    X64 = np.random.default_rng(0).normal(size=(40, 9)) * 3.0
    P64 = project_simplex(X64)
    P32 = project_simplex(X64.astype(np.float32))
    assert P32.dtype == np.float32
    assert (P32 >= 0).all() and np.allclose(P32.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(P32, P64, atol=1e-5)


def test_compute_ppmi_sparse_matches_dense():
    graphs, _ = generate_syn_fix(100, T=1)
    A = graphs[0].copy()
    A[5] = 0.0
    A[:, 5] = 0.0
    M_dense = compute_ppmi(A)
    M_sp = compute_ppmi_sparse(csr_matrix(A), dtype=np.float32)
    assert M_sp.dtype == np.float32
    assert np.allclose(M_sp.toarray(), M_dense, atol=1e-5)
    empty = compute_ppmi_sparse(np.zeros((10, 10)), dtype=np.float32)
    assert empty.nnz == 0 and np.isfinite(empty.toarray()).all()


def test_select_landmarks_sparse_matches_dense():
    graphs, _ = generate_syn_fix(100, T=2)
    A0, A1 = graphs[0].copy(), graphs[1].copy()
    A0[3] = A0[:, 3] = 0.0
    A1[3] = A1[:, 3] = 0.0
    active = np.where(A1.sum(axis=1) > 0)[0]
    M0_d, M1_d = compute_ppmi(A0), compute_ppmi(A1)
    M0_s, M1_s = compute_ppmi_sparse(A0, dtype=np.float64), compute_ppmi_sparse(A1, dtype=np.float64)
    marks_d, part_d = select_landmarks(M1_d, M0_d, 4, 60, lam=0.2, seed=0, active=active)
    marks_s, part_s = select_landmarks(M1_s, M0_s, 4, 60, lam=0.2, seed=0, active=active)
    assert len(np.unique(marks_s)) == 60
    assert 3 not in marks_s and part_s[3] == -1
    assert np.bincount(part_s[marks_s]).tolist() == [15] * 4
    assert nmi(part_d[active], part_s[active]) >= 0.99


def test_pick_landmarks_matches_select_landmarks():
    from sklearn.cluster import KMeans
    graphs, _ = generate_syn_fix(100, T=1)
    A = graphs[0].copy()
    A[2] = A[:, 2] = 0.0
    active = np.where(A.sum(axis=1) > 0)[0]
    M = compute_ppmi(A)
    X = M[np.ix_(active, active)]
    km = KMeans(n_clusters=4, random_state=0, n_init=10).fit(X)
    own = km.transform(X)[np.arange(len(active)), km.labels_]
    for count in (12, 30, 60, len(active)):
        marks_ref, part_ref = select_landmarks(M, None, 4, count, lam=0.2, seed=0, active=active, n_init=10)
        marks_got = active[pick_landmarks(km.labels_, own, 4, count)]
        assert np.array_equal(marks_got, marks_ref)
        assert np.array_equal(part_ref[active], km.labels_)
    marks_one, part_one = select_landmarks(M, None, 4, 30, lam=0.2, seed=0, active=active, n_init=1)
    assert len(np.unique(marks_one)) == 30 and part_one[2] == -1


def test_dynamic_scores_sparse_matches_dense():
    graphs, _ = generate_syn_fix(100, T=3)
    parts = [select_landmarks(compute_ppmi(A), None, 4, 64)[1] for A in graphs]
    sp_graphs = [csr_matrix(A) for A in graphs]
    for structure in (True, False):
        for normalize in (False, True):
            d = dynamic_scores(graphs, parts, 1, structure=structure, normalize=normalize)
            s = dynamic_scores(sp_graphs, parts, 1, structure=structure, normalize=normalize)
            assert np.allclose(s, d, atol=1e-5)


def test_exact_eig_biclustering_matches_svd():
    C = project_simplex(np.random.default_rng(7).random((24, 6)))
    X_svd, _ = biclustering(C, 4, br_solver="svd")
    X_eig, _ = biclustering(C, 4, br_solver="exact_eig")
    trace_svd = (C * X_svd).sum()
    trace_eig = (C * X_eig).sum()
    assert np.isclose(trace_eig, trace_svd, rtol=1e-4)
    assert np.allclose(X_eig, X_svd, atol=1e-4)


@pytest.mark.parametrize("solver,inner,n_jobs,dtype", [
    ("pgd", 1, 1, np.float32),
    ("pgd", 5, 1, np.float64),
    ("pgd", 1, 2, np.float32),
    ("mu", 1, 1, np.float32),
    ("mu", 1, 2, np.float64),
])
def test_rank_r_constraints_and_objective_decrease(solver, inner, n_jobs, dtype):
    graphs, truth = generate_syn_fix(100, T=2, edges="keep")
    M0 = compute_ppmi(graphs[0]).astype(dtype)
    model = DyGMF(r=16, beta=20.0, br="subset_c", n_subsets=4, n_iter=20, inner_steps=inner,
                  tsmf_mode="rank_r", solver=solver, n_jobs_subsets=n_jobs, dtype=dtype, seed=0)
    rng0 = np.random.default_rng(0)
    C0 = rng0.dirichlet(np.ones(16), len(M0)).astype(dtype)
    H0 = (rng0.random((16, len(M0))) * 2.0 * float(M0.mean())).astype(dtype)
    err0 = np.linalg.norm(M0 - C0 @ H0)
    out = model.fit_predict(graphs, [4, 4], truth)
    for t in range(2):
        C, H = out["C"][t], out["H"][t]
        assert C.dtype == dtype and H.dtype == dtype
        assert (C >= 0).all() and (H >= 0).all()
        assert np.allclose(C.sum(axis=1), 1.0, atol=1e-5)
    err1 = np.linalg.norm(M0 - out["C"][0] @ out["H"][0])
    assert err1 < err0


def test_rank_r_validation_nmi_matches_default():
    for make in (lambda s: generate_syn_fix(s, edges="keep")[:2], lambda s: generate_syn_var(s, edges="keep")):
        data = [(g[:5], y[:5]) for g, y in (make(s) for s in (100, 101, 102))]

        def mean_nmi(**kw):
            scores = []
            for s, (graphs, truth) in zip((100, 101, 102), data):
                ks = [len(np.unique(y)) for y in truth]
                out = DyGMF(r=32, beta=20.0, br="subset_c", n_subsets=2, seed=s, **kw).fit_predict(graphs, ks, truth)
                scores.append(np.mean([evaluate_clustering(y, p)["NMI"] for y, p in zip(truth, out["labels"])]))
            return float(np.mean(scores))

        base_full = mean_nmi(variant="full", tsmf_mode="paper", solver="pgd", inner_steps=5)
        for kw in (
            dict(tsmf_mode="rank_r", solver="pgd", inner_steps=1, n_jobs_subsets=1),
            dict(tsmf_mode="rank_r", solver="pgd", inner_steps=1, n_jobs_subsets=2),
            dict(tsmf_mode="rank_r", solver="mu", inner_steps=3, n_jobs_subsets=1),
        ):
            assert mean_nmi(variant="full", **kw) >= base_full - 0.005
            assert mean_nmi(variant="no_seu", **kw) >= 0.95


def test_standard_mf_rank_and_sparse():
    graphs, truth = generate_syn_fix(100, T=2, edges="keep")
    dense_out = StandardMF(rank=16, sparse=False, dtype=np.float64, seed=0).fit_predict(graphs, [4, 4])
    sparse_out = StandardMF(rank=16, sparse=True, dtype=np.float32, seed=0).fit_predict([csr_matrix(A) for A in graphs], [4, 4])
    for t in range(2):
        assert nmi(truth[t], dense_out["labels"][t]) >= 0.95
        assert nmi(truth[t], sparse_out["labels"][t]) >= 0.95
    assert len(sparse_out["factorize_times"]) == 2


@pytest.mark.parametrize("variant,solver", [
    ("full", "mu"),
    ("no_seu", "mu"),
    ("no_tsmf", "mu"),
    ("no_seu", "pgd"),
    ("no_tsmf", "pgd"),
])
def test_block_sparse_tsmf_matches_dense_rank_r(variant, solver):
    graphs, truth = generate_syn_fix(100, n=256, T=2, edges="keep")
    graphs = [A.copy() for A in graphs]
    truth = [y.copy() for y in truth]
    for A, y in zip(graphs, truth):
        A[:4] = 0.0
        A[:, :4] = 0.0
        y[:4] = -1
    sp_graphs = [csr_matrix(A) for A in graphs]
    model = BlockSparseTSMF(r=16, beta=20.0, br="subset_c", n_subsets=4, n_iter=30,
                            variant=variant, solver=solver, dtype=np.float32, seed=0)
    out = model.fit_predict(sp_graphs, [4, 4])
    for t in range(2):
        C, H = out["C"][t], out["H"][t]
        assert C.dtype == np.float32 and H.dtype == np.float32
        assert (C >= 0).all() and (H >= 0).all()
        assert np.allclose(C.sum(axis=1), 1.0, atol=1e-5)
    if variant in ("no_seu", "no_tsmf"):
        assert np.mean([evaluate_clustering(y, p)["NMI"] for y, p in zip(truth, out["labels"])]) >= 0.95
    assert peak_ram_mb() > 0


def test_timing_accounting_multi_snapshot():
    graphs, _ = generate_syn_fix(100, n=128, T=4, edges="keep")
    sp_graphs = [csr_matrix(A) for A in graphs]
    models = [
        (DyGMF(r=16, beta=20.0, br="subset_c", n_subsets=2, n_iter=5, tsmf_mode="paper", seed=0), graphs),
        (DyGMF(r=16, beta=20.0, br="subset_c", n_subsets=2, n_iter=5, inner_steps=1, tsmf_mode="rank_r", seed=0), graphs),
        (BlockSparseTSMF(r=16, beta=20.0, br="subset_c", n_subsets=2, n_iter=5, inner_steps=1, seed=0), sp_graphs),
    ]
    for model, data in models:
        out = model.fit_predict(data, [4, 4, 4, 4])
        assert len(out["factorize_profiles"]) == 4
        for t in range(4):
            parts = [out[k][t] for k in ("ppmi_times", "landmark_times", "seu_times", "factorize_times", "readout_times")]
            assert all(v >= 0.0 for v in parts)
            accounted = 100.0 * sum(parts) / max(out["times"][t], 1e-12)
            assert 95.0 <= accounted <= 100.5


def test_invalid_new_options_rejected():
    for bad in ({"tsmf_mode": "x"}, {"solver": "x"}, {"br_solver": "x"}, {"n_jobs_subsets": 0}):
        with pytest.raises(ValueError):
            DyGMF(**bad)
    for bad in ({"variant": "x"}, {"solver": "x"}, {"br": "x"}, {"n_jobs_subsets": 0}):
        with pytest.raises(ValueError):
            BlockSparseTSMF(**bad)
