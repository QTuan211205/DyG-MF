import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, issparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from reproduction.landmarks import dynamic_scores, select_landmarks, top_dynamic
from reproduction.models import compute_ppmi, compute_ppmi_sparse

EPS = 1e-12
VARIANTS = ("full", "no_tsmf", "no_br", "no_seu", "random_seu", "oracle_seu", "prev_seu", "norm_seu")


def project_simplex(X):
    dt = X.dtype
    S = -np.sort(-X, axis=1)
    css = np.cumsum(S, axis=1, dtype=dt) - dt.type(1.0)
    rho = (S - css / np.arange(1, X.shape[1] + 1, dtype=dt) > dt.type(0.0)).sum(axis=1)
    theta = css[np.arange(len(X)), rho - 1] / rho.astype(dt)
    return np.maximum(X - theta[:, None], dt.type(0.0)).astype(dt, copy=False)


def _largest_eigenvalue(S):
    if len(S) <= 1500:
        return np.linalg.eigvalsh(S)[-1]
    return 1.01 * eigsh(S, k=1, which="LA", tol=1e-3, v0=np.ones(len(S), dtype=S.dtype), return_eigenvectors=False)[0]


def _top_singular(B, k):
    k = min(k, min(B.shape))
    if min(B.shape) <= 64:
        U, _, Vt = np.linalg.svd(B, full_matrices=False)
        return U[:, :k], Vt[:k]
    wide = B.shape[0] <= B.shape[1]
    G = B @ B.T if wide else B.T @ B
    w, X = eigh(G, subset_by_index=(len(G) - k, len(G) - 1))
    X, s = X[:, ::-1], np.sqrt(np.maximum(w[::-1], EPS))
    return (X, (B.T @ X / s).T) if wide else (B @ X / s, X.T)


def _biclustering_exact_eig(C, k):
    dt = C.dtype
    m, r = C.shape
    C64 = np.asarray(C, dtype=np.float64)
    k = min(k, m + r)
    S = np.zeros((m + r, m + r), dtype=np.float64)
    S[:m, m:] = C64
    S[m:, :m] = C64.T
    d = np.sqrt(np.maximum(S.sum(axis=1), EPS))
    L = np.eye(m + r, dtype=np.float64) - S / np.outer(d, d)
    _, vecs = eigh(L)
    F = vecs[:m, :k] / d[:m, None]
    G = vecs[m:, :k] / d[m:, None]
    X = (F ** 2).sum(1)[:, None] + (G ** 2).sum(1)[None] - 2.0 * (F @ G.T)
    return np.maximum(X, 0.0).astype(dt, copy=False), vecs[:m, :k].astype(dt, copy=False)


def biclustering(C, k, br_solver="svd"):
    if br_solver == "exact_eig":
        return _biclustering_exact_eig(C, k)
    if br_solver != "svd":
        raise ValueError(f"br_solver khong hop le: {br_solver}")
    dt = C.dtype
    d = np.sqrt(np.maximum(C.sum(axis=0), dt.type(EPS)))
    U, Vt = _top_singular(C / d, k)
    F, G = U / dt.type(np.sqrt(2.0)), Vt.T / dt.type(np.sqrt(2.0)) / d[:, None]
    X = (F ** 2).sum(1)[:, None] + (G ** 2).sum(1)[None] - dt.type(2.0) * (F @ G.T)
    return np.maximum(X, dt.type(0.0)).astype(dt, copy=False), U


def read_clusters(C, k, seed=0, readout="spectral"):
    if readout == "kmeans":
        return KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(C)
    n, r = C.shape
    rows, cols = np.where(C > 1e-6)
    graph = coo_matrix((np.ones(len(rows)), (rows, n + cols)), shape=(n + r, n + r))
    labels = np.unique(connected_components(graph, directed=False)[1][:n], return_inverse=True)[1]
    if labels.max() + 1 == k:
        return labels
    U = biclustering(C, k)[1]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), EPS)
    return KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(U)


def quadratic_gradient(Z, B, Y, linear, alpha=0.0, A=None, anchor=None):
    grad = 2.0 * (Z @ (B @ B.T) - Y @ B.T) + linear
    if alpha > 0:
        grad += 2.0 * alpha * (Z @ A - anchor) @ A.T
    return grad


def _descend(Z, B, Y, project, steps, linear=0.0, alpha=0.0, A=None, anchor=None):
    if len(Z) == 0:
        return Z
    dt = Z.dtype
    two = dt.type(2.0)
    BB, YB = B @ B.T, Y @ B.T
    if alpha > 0:
        a = dt.type(alpha)
        BB, YB = BB + a * (A @ A.T), YB + a * (anchor @ A.T)
    step = dt.type(1.0 / (2.0 * float(np.linalg.norm(BB, 2)) + EPS))
    for _ in range(steps):
        Z = project(Z - step * (two * (Z @ BB - YB) + linear))
    return Z


def _nonneg(Z):
    return np.maximum(Z, Z.dtype.type(0.0))


def _flush_subnormals(X):
    if X.dtype == np.float32:
        return np.where(X > np.float32(1e-20), X, np.float32(0.0))
    return X


def _row_normalize(X):
    dt = X.dtype
    s = X.sum(axis=1, keepdims=True)
    bad = s[:, 0] <= dt.type(EPS)
    out = np.divide(X, np.maximum(s, dt.type(EPS)))
    if bad.any():
        out[bad] = dt.type(1.0 / X.shape[1])
    return out.astype(dt, copy=False)


def _slice_matrix(M, rows, cols, M_T=None):
    if issparse(M):
        return M[rows][:, cols].toarray()
    return M[np.ix_(rows, cols)]


def _spmm(M, rows, cols, B, M_T=None, transpose=False):
    if issparse(M):
        if transpose:
            base = M_T if M_T is not None else M.T.tocsr()
            return (base[cols][:, rows] @ B).T
        return M[rows][:, cols] @ B
    if transpose:
        return B.T @ M[np.ix_(rows, cols)]
    return M[np.ix_(rows, cols)] @ B


class DyGMF:
    def __init__(self, r=16, beta=20.0, alpha=1.0, lam=0.2, landmark_frac=0.5, dynamic_frac=0.16,
                 n_subsets=1, n_iter=50, inner_steps=5, window=2, variant="full", seed=0,
                 seu_window=(-1, 0, 1), seu_structure=True, br="subset", dtype=np.float64,
                 seu_space="adj", init="dense", readout="spectral",
                 tsmf_mode="paper", solver="pgd", br_solver="svd", n_jobs_subsets=1, sparse_ppmi=False):
        if variant not in VARIANTS:
            raise ValueError(f"variant khong hop le: {variant}")
        if br not in ("subset", "subset_c", "full"):
            raise ValueError(f"br khong hop le: {br}")
        if seu_space not in ("adj", "ppmi") or init not in ("dense", "compact") or readout not in ("spectral", "kmeans"):
            raise ValueError(f"tuy chon khong hop le: {seu_space}, {init}, {readout}")
        if init == "compact" and variant == "no_seu":
            raise ValueError("init='compact' can SEU")
        if tsmf_mode not in ("paper", "rank_r"):
            raise ValueError(f"tsmf_mode khong hop le: {tsmf_mode}")
        if solver not in ("pgd", "mu"):
            raise ValueError(f"solver khong hop le: {solver}")
        if br_solver not in ("svd", "exact_eig"):
            raise ValueError(f"br_solver khong hop le: {br_solver}")
        if n_jobs_subsets < 1:
            raise ValueError(f"n_jobs_subsets khong hop le: {n_jobs_subsets}")
        self.seu_space, self.init, self.readout = seu_space, init, readout
        self.tsmf_mode, self.solver, self.br_solver = tsmf_mode, solver, br_solver
        self.n_jobs_subsets, self.sparse_ppmi = int(n_jobs_subsets), bool(sparse_ppmi)
        self.br = "full" if variant == "no_tsmf" else br
        self.r, self.alpha, self.lam = r, alpha, lam
        self.beta = 0.0 if variant == "no_br" else beta
        self.landmark_frac = 1.0 if variant == "no_tsmf" else landmark_frac
        self.dynamic_frac, self.n_subsets = dynamic_frac, n_subsets
        self.n_iter, self.inner_steps, self.window = n_iter, inner_steps, window
        self.variant, self.seed, self.dtype = variant, seed, dtype
        self.seu_window, self.seu_structure = ((-1, 0), False) if variant == "prev_seu" else (tuple(seu_window), seu_structure)
        self._last_profile = {}

    def fit_predict(self, graphs, ks, truth=None):
        if max(ks) > self.r:
            raise ValueError("r phai >= so cum lon nhat")
        self.rng = np.random.default_rng(self.seed)
        n, T = graphs[0].shape[0], len(graphs)
        active = [
            np.where(np.asarray(A.sum(axis=1)).ravel() > 0)[0] if issparse(A) else np.where(A.sum(axis=1) > 0)[0]
            for A in graphs
        ]
        M, selected = {}, {}
        step_prep = [0.0, 0.0]

        def prepare(t):
            if t < T and t not in selected:
                t0 = time.perf_counter()
                if self.sparse_ppmi:
                    M[t] = compute_ppmi_sparse(graphs[t], self.window, dtype=self.dtype)
                else:
                    A_d = graphs[t].toarray() if issparse(graphs[t]) else graphs[t]
                    M[t] = compute_ppmi(A_d.astype(np.float64), self.window).astype(self.dtype, copy=False)
                t1 = time.perf_counter()
                selected[t] = select_landmarks(M[t], M.get(t - 1), ks[t], round(self.landmark_frac * len(active[t])),
                                               self.lam, self.seed, active[t])
                t2 = time.perf_counter()
                step_prep[0] += t1 - t0
                step_prep[1] += t2 - t1
                return t2 - t0
            return 0.0

        out = {key: [] for key in ("labels", "times", "dynamic", "landmarks", "C", "H",
                                   "ppmi_times", "landmark_times", "seu_times", "factorize_times", "readout_times",
                                   "factorize_profiles")}
        C = self.rng.dirichlet(np.ones(self.r), n).astype(self.dtype)
        H = None
        for t in range(T):
            step_prep[0] = 0.0
            step_prep[1] = 0.0
            start = time.perf_counter()
            prepare(t)
            seu_start = time.perf_counter()
            prep_next_s = 0.0
            if H is None:
                m_mean = float(M[t].sum()) / float(M[t].shape[0] * M[t].shape[1]) if issparse(M[t]) else float(M[t].mean())
                H = (self.rng.random((self.r, n)) * 2.0 * m_mean).astype(self.dtype)
                if self.init == "compact":
                    C, H = self._compact_start(H, ks[0])
            if t == 0 or self.variant == "no_seu":
                dynamic = active[t]
            elif self.variant == "random_seu":
                dynamic = active[t][top_dynamic(self.rng.random(len(active[t])), self.dynamic_frac)]
            elif self.variant == "oracle_seu":
                dynamic = np.intersect1d(np.where(truth[t] != truth[t - 1])[0], active[t])
            else:
                if 1 in self.seu_window:
                    prep_next_s = prepare(t + 1)
                source = graphs if self.seu_space == "adj" else [M.get(s) for s in range(T)]
                scores = dynamic_scores(source, {s: selected[s][1] for s in selected}, t, self.seu_window, self.seu_structure,
                                        normalize=self.variant == "norm_seu")
                dynamic = active[t][top_dynamic(scores[active[t]], self.dynamic_frac)]
            alpha = self.alpha if (self.variant == "no_seu" and t > 0) else 0.0
            landmarks = selected[t][0]
            if self.init == "compact" and t > 0:
                m_mean = float(M[t].sum()) / float(M[t].shape[0] * M[t].shape[1]) if issparse(M[t]) else float(M[t].mean())
                C, H = self._restart(C, H, np.intersect1d(dynamic, landmarks), 2.0 * m_mean)
            seu_s = time.perf_counter() - seu_start - prep_next_s
            fac_start = time.perf_counter()
            M_fac = M[t].toarray() if (issparse(M[t]) and self.tsmf_mode == "paper") else M[t]
            C, H = self._factorize(M_fac, C, H, landmarks, dynamic, ks[t], alpha, first=t == 0, nodes=active[t])
            fac_s = time.perf_counter() - fac_start
            ro_start = time.perf_counter()
            labels = np.full(n, -1)
            labels[active[t]] = read_clusters(C[active[t]], ks[t], self.seed, self.readout)
            ro_s = time.perf_counter() - ro_start
            out["times"].append(time.perf_counter() - start)
            out["ppmi_times"].append(step_prep[0])
            out["landmark_times"].append(step_prep[1])
            out["seu_times"].append(seu_s)
            out["factorize_times"].append(fac_s)
            out["readout_times"].append(ro_s)
            out["factorize_profiles"].append(dict(self._last_profile))
            for key, value in (("labels", labels), ("dynamic", dynamic), ("landmarks", landmarks), ("C", C), ("H", H)):
                out[key].append(value)
            M.pop(t - 1, None)
        return out

    def _compact_start(self, H, k):
        C = np.zeros(H.T.shape, self.dtype)
        C[:, :k] = self.rng.dirichlet(np.ones(k), len(C))
        H = H.copy()
        H[k:] = 0.0
        return C, H

    def _restart(self, C, H, nodes, scale):
        C, H = C.copy(), H.copy()
        C[nodes] = self.rng.dirichlet(np.ones(self.r), len(nodes))
        H[:, nodes] = self.rng.random((self.r, len(nodes))) * scale
        return C, H

    def _factorize_landmarks(self, M00, C, H, C_prev, U, du, k, alpha, first, nodes):
        dt = np.dtype(self.dtype)
        eps = dt.type(EPS)
        pos = np.searchsorted(U, du)
        M00_c = np.ascontiguousarray(M00[:, pos].T)
        M00_r = np.ascontiguousarray(M00[pos])
        eye_r = np.eye(self.r, dtype=dt)
        if self.solver == "mu":
            a = dt.type(alpha)
            Hd = np.ascontiguousarray(H[:, du])
            Cd = np.ascontiguousarray(C[du])
            for _ in range(self.n_iter):
                CU = C[U]
                num_h = CU.T @ M00_c.T
                CC = CU.T @ CU
                for _ in range(self.inner_steps):
                    Hd = _flush_subnormals(Hd * (num_h / (CC @ Hd + eps)))
                H[:, du] = Hd
                HU = H[:, U]
                num = M00_r @ HU.T
                HH = HU @ HU.T
                if alpha > 0:
                    num = num + a * C_prev[du]
                    HH = HH + a * eye_r
                br_add = dt.type(0.0)
                if self.beta and self.br == "full":
                    placed = U if first else nodes
                    C[du] = Cd
                    br_add = dt.type(0.5 * self.beta) * biclustering(C[placed], k, self.br_solver)[0][np.searchsorted(placed, du)]
                for _ in range(self.inner_steps):
                    Cd = _flush_subnormals(_row_normalize(Cd * (num / (Cd @ HH + br_add + eps))))
                C[du] = Cd
            return
        for _ in range(self.n_iter):
            H[:, du] = _descend(H[:, du].T, C[U].T, M00_c, _nonneg, self.inner_steps).T.astype(dt, copy=False)
            linear = dt.type(0.0)
            if self.beta and self.br == "full":
                placed = U if first else nodes
                linear = dt.type(self.beta) * biclustering(C[placed], k, self.br_solver)[0][np.searchsorted(placed, du)]
            C[du] = _descend(C[du], H[:, U], M00_r, project_simplex, self.inner_steps,
                             linear, alpha, eye_r, C_prev[du]).astype(dt, copy=False)

    def _factorize(self, M, C, H, U, dynamic, k, alpha, first=False, nodes=None):
        nodes = np.arange(len(C)) if nodes is None else nodes
        C_prev, C, H = C, C.copy(), H.copy()
        is_dynamic = np.zeros(len(C), dtype=bool)
        is_dynamic[dynamic] = True

        t0 = time.perf_counter()
        du = U[is_dynamic[U]]
        M00 = M[U][:, U].toarray() if issparse(M) else M[np.ix_(U, U)]
        if len(du):
            self._factorize_landmarks(M00, C, H, C_prev, U, du, k, alpha, first, nodes)
        lm_fac_s = time.perf_counter() - t0

        others = np.setdiff1d(nodes, U)
        if len(others) == 0:
            self._last_profile = {"landmark_mf_s": lm_fac_s, "subset_prep_s": 0.0, "subset_iter_s": 0.0}
            return C, H

        if self.tsmf_mode == "rank_r":
            prep_s, iter_s = self._factorize_subsets_rank_r(M, C, H, C_prev, U, others, is_dynamic, k, alpha, first, nodes)
            self._last_profile = {"landmark_mf_s": lm_fac_s, "subset_prep_s": prep_s, "subset_iter_s": iter_s}
            return C, H

        Phi, Psi = C[U].copy(), H[:, U].copy()
        subsets = np.array_split(self.rng.permutation(others), self.n_subsets)
        right, left = np.zeros((len(U), len(C)), self.dtype), np.zeros((len(C), len(U)), self.dtype)
        if self.n_subsets > 1:
            fixed = others[~is_dynamic[others]] if first else others
            right[:, fixed], left[fixed] = Phi @ H[:, fixed], C[fixed] @ Psi
        done = [] if first else [others]
        prep_total = iter_total = 0.0
        for idx in subsets:
            idx = np.sort(idx)
            dyn = idx[is_dynamic[idx]]
            if len(dyn):
                known = np.setdiff1d(np.concatenate(done), idx) if done else np.array([], dtype=int)
                P, Q, ps, is_ = self._factorize_subset(M, C, H, C_prev, U, idx, dyn, known, Phi, Psi, right, left, k, alpha, first, nodes)
                prep_total += ps
                iter_total += is_
                if self.n_subsets > 1:
                    right[:, dyn], left[dyn] = M00 @ Q, P @ M00
            if first:
                done.append(idx)
        self._last_profile = {"landmark_mf_s": lm_fac_s, "subset_prep_s": prep_total, "subset_iter_s": iter_total}
        return C, H

    def _factorize_subset(self, M, C, H, C_prev, U, idx, dyn, known, Phi, Psi, right, left, k, alpha, first, nodes):
        t_prep = time.perf_counter()
        dt = np.dtype(self.dtype)
        PhiPhi, PsiPsi = Phi.T @ Phi, Psi @ Psi.T
        K, T = right[:, known], left[known]
        KK, TT = K @ K.T, T.T @ T
        KY, TY = M[np.ix_(dyn, known)] @ K.T, T.T @ M[np.ix_(known, dyn)]
        lip_K, lip_T = (_largest_eigenvalue(KK), _largest_eigenvalue(TT)) if len(known) else (0.0, 0.0)
        M_dU, M_Ud, M_di, M_id = M[np.ix_(dyn, U)], M[np.ix_(U, dyn)], M[np.ix_(dyn, idx)], M[np.ix_(idx, dyn)]
        MPsi, PhiM = M_dU @ Psi.T, Phi.T @ M_Ud

        def update_P(P, G, Y, steps, linear=0.0):
            step = dt.type(1.0 / (2.0 * (float(np.linalg.eigvals(G @ PhiPhi).real.max()) + float(lip_K)) + EPS))
            two = dt.type(2.0)
            for _ in range(steps):
                grad = ((P @ Phi) @ G - Y) @ Phi.T + linear
                P = project_simplex(P - two * step * (grad + P @ KK - KY if len(known) else grad))
            return P

        def update_Q(Q, G, Y, steps):
            step = dt.type(1.0 / (2.0 * (float(np.linalg.eigvals(G @ PsiPsi).real.max()) + float(lip_T)) + EPS))
            two = dt.type(2.0)
            for _ in range(steps):
                grad = Psi.T @ (G @ (Psi @ Q) - Y)
                Q = _nonneg(Q - two * step * (grad + TT @ Q - TY if len(known) else grad))
            return Q

        P = update_P(np.full((len(dyn), len(U)), 1.0 / len(U), dt), PsiPsi, MPsi, self.inner_steps * 4)
        Q = update_Q(np.zeros((len(U), len(dyn)), dt), PhiPhi, PhiM, self.inner_steps * 4)
        C[dyn], H[:, dyn] = P @ Phi, Psi @ Q
        placed = np.concatenate([U, idx]) if first else nodes
        prep_s = time.perf_counter() - t_prep
        t_iter = time.perf_counter()
        eye_r = np.eye(self.r, dtype=dt)
        a = dt.type(alpha)
        half_beta = dt.type(0.5 * self.beta)
        for _ in range(self.n_iter):
            G = PsiPsi + H[:, idx] @ H[:, idx].T + a * eye_r
            Y = MPsi + M_di @ H[:, idx].T + a * C_prev[dyn]
            linear = dt.type(0.0)
            if self.beta and self.br == "full":
                cost = np.zeros_like(C)
                cost[placed] = biclustering(C[placed], k, self.br_solver)[0]
                Y = Y - half_beta * cost[dyn]
            elif self.beta and self.br == "subset_c":
                Y = Y - half_beta * biclustering(C[idx], k, self.br_solver)[0][np.searchsorted(idx, dyn)]
            elif self.beta:
                linear = half_beta * biclustering(P, k, self.br_solver)[0]
            P = update_P(P, G, Y, self.inner_steps, linear)
            C[dyn] = P @ Phi
            Q = update_Q(Q, PhiPhi + C[idx].T @ C[idx], PhiM + C[idx].T @ M_id, self.inner_steps)
            H[:, dyn] = Psi @ Q
        iter_s = time.perf_counter() - t_iter
        return P, Q, prep_s, iter_s

    def _factorize_subsets_rank_r(self, M, C, H, C_prev, U, others, is_dynamic, k, alpha, first, nodes):
        if self.n_jobs_subsets > 1 and self.br == "full" and self.beta:
            raise ValueError("br='full' khong ho tro n_jobs_subsets > 1")
        dt = np.dtype(self.dtype)
        eps = dt.type(EPS)
        two = dt.type(2.0)
        a = dt.type(alpha)
        half_beta = dt.type(0.5 * self.beta)
        eye_r = np.eye(self.r, dtype=dt)
        Phi, Psi = C[U].copy(), H[:, U].copy()
        PhiPhi, PsiPsi = Phi.T @ Phi, Psi @ Psi.T
        M_T = M.T.tocsr() if issparse(M) else None
        subsets = [np.sort(s) for s in np.array_split(self.rng.permutation(others), self.n_subsets)]
        parallel = self.n_jobs_subsets > 1 and len(subsets) > 1
        C_snap, H_snap = C.copy(), H.copy()
        m_mean = float(M.sum()) / float(M.shape[0] * M.shape[1]) if issparse(M) else float(M.mean())
        q_init_val = dt.type(max(m_mean / max(len(U), 1), 1e-3))

        def solve_one(idx, ext, C_ref, H_ref, placed):
            dyn = idx[is_dynamic[idx]]
            if len(dyn) == 0:
                return None
            t_prep = time.perf_counter()
            pos = np.searchsorted(idx, dyn)
            H_ext = H_ref[:, ext]
            C_ext = C_ref[ext]
            HH_ext = H_ext @ H_ext.T
            CC_ext = C_ext.T @ C_ext
            Y_ext = _spmm(M, dyn, ext, H_ext.T, M_T, transpose=False)
            YQ_ext = _spmm(M, ext, dyn, C_ext, M_T, transpose=True)
            M_di = _slice_matrix(M, dyn, idx, M_T)
            M_id = _slice_matrix(M, idx, dyn, M_T)
            C_idx = C_ref[idx].copy()
            H_idx = H_ref[:, idx].copy()
            P = np.full((len(dyn), len(U)), 1.0 / len(U), dtype=dt)
            if self.solver == "mu":
                Q = np.full((len(U), len(dyn)), q_init_val, dtype=dt)
            else:
                Q = np.zeros((len(U), len(dyn)), dtype=dt)
            C_d = P @ Phi
            H_d = Psi @ Q
            C_idx[pos], H_idx[:, pos] = C_d, H_d
            prep_s = time.perf_counter() - t_prep

            t_iter = time.perf_counter()
            for _ in range(self.n_iter):
                G = HH_ext + H_idx @ H_idx.T
                Y = Y_ext + M_di @ H_idx.T
                if alpha > 0:
                    G = G + a * eye_r
                    Y = Y + a * C_prev[dyn]
                cost_c = None
                cost_p = None
                if self.beta:
                    if self.br == "full":
                        cost = np.zeros_like(C_ref)
                        C_ref[dyn] = C_d
                        cost[placed] = biclustering(C_ref[placed], k, self.br_solver)[0]
                        cost_c = cost[dyn]
                    elif self.br == "subset_c":
                        cost_c = biclustering(C_idx, k, self.br_solver)[0][pos]
                    else:
                        cost_p = biclustering(P, k, self.br_solver)[0]
                if self.solver == "mu":
                    num_p = Y @ Phi.T
                    if cost_c is not None:
                        den_p = (C_d @ G + half_beta * cost_c) @ Phi.T + eps
                    elif cost_p is not None:
                        den_p = (C_d @ G) @ Phi.T + half_beta * cost_p + eps
                    else:
                        den_p = (C_d @ G) @ Phi.T + eps
                    P = _flush_subnormals(_row_normalize(P * (num_p / den_p)))
                    C_d = P @ Phi
                    C_idx[pos] = C_d
                    GQ = CC_ext + C_idx.T @ C_idx
                    YQ = YQ_ext + C_idx.T @ M_id
                    num_q = Psi.T @ YQ
                    den_q = Psi.T @ (GQ @ H_d) + eps
                    Q = _flush_subnormals(np.maximum(Q * (num_q / den_q), dt.type(0.0)).astype(dt, copy=False))
                    H_d = Psi @ Q
                    H_idx[:, pos] = H_d
                else:
                    Y_eff = Y - half_beta * cost_c if cost_c is not None else Y
                    linear_p = half_beta * cost_p if cost_p is not None else dt.type(0.0)
                    step_p = dt.type(1.0 / (2.0 * float(np.linalg.eigvals(G @ PhiPhi).real.max()) + EPS))
                    for _ in range(self.inner_steps):
                        grad_p = (C_d @ G - Y_eff) @ Phi.T + linear_p
                        P = project_simplex(P - two * step_p * grad_p)
                        C_d = P @ Phi
                    C_idx[pos] = C_d
                    GQ = CC_ext + C_idx.T @ C_idx
                    YQ = YQ_ext + C_idx.T @ M_id
                    step_q = dt.type(1.0 / (2.0 * float(np.linalg.eigvals(GQ @ PsiPsi).real.max()) + EPS))
                    for _ in range(self.inner_steps):
                        grad_q = Psi.T @ (GQ @ H_d - YQ)
                        Q = _nonneg(Q - two * step_q * grad_q)
                        H_d = Psi @ Q
                    H_idx[:, pos] = H_d
            iter_s = time.perf_counter() - t_iter
            return dyn, C_d, H_d, prep_s, iter_s

        if parallel:
            t_wall = time.perf_counter()
            if first:
                tasks = [(idx, U, C_snap, H_snap, np.concatenate([U, idx])) for idx in subsets]
            else:
                tasks = [(idx, np.setdiff1d(nodes, idx), C_snap, H_snap, nodes) for idx in subsets]
            with threadpool_limits(limits=1):
                with ThreadPoolExecutor(max_workers=self.n_jobs_subsets) as ex:
                    results = list(ex.map(lambda args: solve_one(*args), tasks))
            for item in results:
                if item is not None:
                    dyn, C_d, H_d, _, _ = item
                    C[dyn], H[:, dyn] = C_d, H_d
            wall_s = time.perf_counter() - t_wall
            return 0.0, wall_s

        prep_total = iter_total = 0.0
        done = [] if first else [others]
        for idx in subsets:
            known = np.setdiff1d(np.concatenate(done), idx) if done else np.array([], dtype=int)
            ext = np.concatenate([U, known]) if len(known) else U
            placed = np.concatenate([U, idx]) if first else nodes
            item = solve_one(idx, ext, C, H, placed)
            if item is not None:
                dyn, C_d, H_d, ps, is_ = item
                C[dyn], H[:, dyn] = C_d, H_d
                prep_total += ps
                iter_total += is_
            if first:
                done.append(idx)
        return prep_total, iter_total
