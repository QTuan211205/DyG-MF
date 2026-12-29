import ctypes
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.sparse import csr_matrix, issparse
from threadpoolctl import threadpool_limits

from reproduction.dygmf import EPS, _flush_subnormals, _nonneg, _row_normalize, biclustering, project_simplex, read_clusters
from reproduction.landmarks import dynamic_scores, select_landmarks, top_dynamic
from reproduction.models import compute_ppmi_sparse


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_ram_mb():
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return float(line.split()[1]) / 1024.0
        except OSError:
            pass
        try:
            import resource
            return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        except ImportError:
            return 0.0
    if os.name == "nt":
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_ulong]
        fn.restype = ctypes.c_int
        if fn(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 ** 2)
    return 0.0


class BlockSparseTSMF:
    def __init__(self, r=32, beta=20.0, alpha=0.1, lam=0.2, landmark_frac=0.5, dynamic_frac=0.16,
                 n_subsets=10, n_iter=50, inner_steps=1, window=2, variant="full", seed=0,
                 seu_window=(-1, 0, 1), seu_structure=True, br="subset_c", dtype=np.float32,
                 seu_space="adj", readout="spectral", solver="mu", n_jobs_subsets=1, landmark_n_init=10):
        if variant not in ("full", "no_tsmf", "no_br", "no_seu", "prev_seu"):
            raise ValueError(f"variant khong hop le: {variant}")
        if solver not in ("mu", "pgd"):
            raise ValueError(f"solver khong hop le: {solver}")
        if br not in ("subset", "subset_c", "full"):
            raise ValueError(f"br khong hop le: {br}")
        if n_jobs_subsets < 1:
            raise ValueError(f"n_jobs_subsets khong hop le: {n_jobs_subsets}")
        if landmark_n_init < 1:
            raise ValueError(f"landmark_n_init khong hop le: {landmark_n_init}")
        if seu_space not in ("adj", "ppmi") or readout not in ("spectral", "kmeans"):
            raise ValueError(f"tuy chon khong hop le: {seu_space}, {readout}")
        self.r, self.alpha, self.lam = r, alpha, lam
        self.beta = 0.0 if variant == "no_br" else beta
        self.landmark_frac = 1.0 if variant == "no_tsmf" else landmark_frac
        self.dynamic_frac, self.n_subsets = dynamic_frac, n_subsets
        self.n_iter, self.inner_steps, self.window = n_iter, inner_steps, window
        self.variant, self.seed, self.dtype = variant, seed, np.dtype(dtype)
        self.br = "full" if variant == "no_tsmf" else br
        self.seu_space, self.readout, self.solver = seu_space, readout, solver
        self.n_jobs_subsets = int(n_jobs_subsets)
        self.landmark_n_init = int(landmark_n_init)
        self.seu_window, self.seu_structure = ((-1, 0), False) if variant == "prev_seu" else (tuple(seu_window), seu_structure)

    def fit_predict(self, graphs, ks, truth=None):
        if max(ks) > self.r:
            raise ValueError("r phai >= so cum lon nhat")
        self.rng = np.random.default_rng(self.seed)
        sparse_graphs = [A.tocsr().astype(self.dtype, copy=False) if issparse(A) else csr_matrix(A, dtype=self.dtype) for A in graphs]
        n, T = sparse_graphs[0].shape[0], len(sparse_graphs)
        active = [np.where(np.asarray(A.sum(axis=1)).ravel() > 0)[0] for A in sparse_graphs]
        M, selected, step_prep = {}, {}, [0.0, 0.0]

        def prepare(t):
            if t < T and t not in selected:
                t0 = time.perf_counter()
                M[t] = compute_ppmi_sparse(sparse_graphs[t], self.window, dtype=self.dtype)
                t1 = time.perf_counter()
                selected[t] = select_landmarks(M[t], M.get(t - 1), ks[t], round(self.landmark_frac * len(active[t])),
                                               self.lam, self.seed, active[t], n_init=self.landmark_n_init)
                t2 = time.perf_counter()
                step_prep[0] += t1 - t0
                step_prep[1] += t2 - t1
                return t2 - t0
            return 0.0

        out = {key: [] for key in ("labels", "times", "dynamic", "landmarks", "C", "H",
                                   "ppmi_times", "landmark_times", "seu_times", "factorize_times", "readout_times",
                                   "factorize_profiles", "peak_ram_mb")}
        C = self.rng.dirichlet(np.ones(self.r), n).astype(self.dtype)
        H = None
        for t in range(T):
            step_prep[0] = 0.0
            step_prep[1] = 0.0
            start = time.perf_counter()
            prepare(t)
            seu_start = time.perf_counter()
            prep_next_s = 0.0
            m_mean = float(M[t].sum()) / float(n * n)
            if H is None:
                H = (self.rng.random((self.r, n)) * 2.0 * m_mean).astype(self.dtype)
            if t == 0 or self.variant == "no_seu":
                dynamic = active[t]
            else:
                if 1 in self.seu_window:
                    prep_next_s = prepare(t + 1)
                source = sparse_graphs if self.seu_space == "adj" else [M.get(s) for s in range(T)]
                scores = dynamic_scores(source, {s: selected[s][1] for s in selected}, t, self.seu_window, self.seu_structure)
                dynamic = active[t][top_dynamic(scores[active[t]], self.dynamic_frac)]
            alpha = self.alpha if (self.variant == "no_seu" and t > 0) else 0.0
            landmarks = selected[t][0]
            seu_s = time.perf_counter() - seu_start - prep_next_s

            fac_start = time.perf_counter()
            if self.variant == "no_tsmf":
                C, H = self._factorize_full_sparse(M[t], C, H, dynamic, ks[t], alpha, active[t])
                profile = {"landmark_mf_s": 0.0, "subset_prep_s": 0.0, "subset_iter_s": 0.0}
            else:
                C, H = self._factorize_blocks_sparse(M[t], C, H, landmarks, dynamic, ks[t], alpha, t == 0, active[t], m_mean)
                profile = {"landmark_mf_s": 0.0, "subset_prep_s": 0.0, "subset_iter_s": 0.0}
            fac_s = time.perf_counter() - fac_start
            profile["landmark_mf_s"] = fac_s if self.variant == "no_tsmf" else profile["landmark_mf_s"]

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
            out["factorize_profiles"].append(profile)
            out["peak_ram_mb"].append(peak_ram_mb())
            for key, value in (("labels", labels), ("dynamic", dynamic), ("landmarks", landmarks), ("C", C), ("H", H)):
                out[key].append(value)
            M.pop(t - 1, None)
        return out

    def _factorize_full_sparse(self, M_sp, C, H, dynamic, k, alpha, nodes):
        dt = self.dtype
        eps = dt.type(EPS)
        two = dt.type(2.0)
        a = dt.type(alpha)
        half_beta = dt.type(0.5 * self.beta)
        eye_r = np.eye(self.r, dtype=dt)
        C_prev, C, H = C, C.copy(), H.copy()
        M_d = M_sp[dynamic][:, nodes]
        pos_in_nodes = np.searchsorted(nodes, dynamic)
        for _ in range(self.n_iter):
            C_nodes = C[nodes]
            MH_t = M_d @ C_nodes
            CC = C_nodes.T @ C_nodes
            if self.solver == "mu":
                Hd = np.ascontiguousarray(H[:, dynamic])
                for _ in range(self.inner_steps):
                    Hd = _flush_subnormals(np.maximum(Hd * (MH_t.T / (CC @ Hd + eps)), dt.type(0.0)).astype(dt, copy=False))
                H[:, dynamic] = Hd
                H_nodes = H[:, nodes]
                num = M_d @ H_nodes.T
                HH = H_nodes @ H_nodes.T
                if alpha > 0:
                    num = num + a * C_prev[dynamic]
                    HH = HH + a * eye_r
                br_add = half_beta * biclustering(C[nodes], k)[0][pos_in_nodes] if self.beta else dt.type(0.0)
                Cd = np.ascontiguousarray(C[dynamic])
                for _ in range(self.inner_steps):
                    Cd = _flush_subnormals(_row_normalize(Cd * (num / (Cd @ HH + br_add + eps))))
                C[dynamic] = Cd
            else:
                step_h = dt.type(1.0 / (2.0 * float(np.linalg.norm(CC, 2)) + EPS))
                for _ in range(self.inner_steps):
                    H[:, dynamic] = _nonneg(H[:, dynamic] - two * step_h * (CC @ H[:, dynamic] - MH_t.T))
                HH = H[:, nodes] @ H[:, nodes].T
                YC = M_d @ H[:, nodes].T
                if alpha > 0:
                    HH = HH + a * eye_r
                    YC = YC + a * C_prev[dynamic]
                linear = dt.type(self.beta) * biclustering(C[nodes], k)[0][pos_in_nodes] if self.beta else dt.type(0.0)
                step_c = dt.type(1.0 / (2.0 * float(np.linalg.norm(HH, 2)) + EPS))
                for _ in range(self.inner_steps):
                    C[dynamic] = project_simplex(C[dynamic] - two * step_c * (C[dynamic] @ HH - YC + dt.type(0.5) * linear))
        return C, H

    def _factorize_blocks_sparse(self, M_sp, C, H, U, dynamic, k, alpha, first, nodes, m_mean):
        dt = self.dtype
        eps = dt.type(EPS)
        two = dt.type(2.0)
        a = dt.type(alpha)
        half_beta = dt.type(0.5 * self.beta)
        eye_r = np.eye(self.r, dtype=dt)
        C_prev, C, H = C, C.copy(), H.copy()
        is_dynamic = np.zeros(len(C), dtype=bool)
        is_dynamic[dynamic] = True

        du = U[is_dynamic[U]]
        if len(du):
            pos = np.searchsorted(U, du)
            M00 = M_sp[U][:, U].tocsr()
            M00_r = M00[pos]
            if self.solver == "mu":
                Hd = np.ascontiguousarray(H[:, du])
                Cd = np.ascontiguousarray(C[du])
                for _ in range(self.n_iter):
                    CU = C[U]
                    CC = CU.T @ CU
                    num_h = (M00_r @ CU).T
                    for _ in range(self.inner_steps):
                        Hd = _flush_subnormals(np.maximum(Hd * (num_h / (CC @ Hd + eps)), dt.type(0.0)).astype(dt, copy=False))
                    H[:, du] = Hd
                    HU = H[:, U]
                    HH = HU @ HU.T
                    num_c = M00_r @ HU.T
                    if alpha > 0:
                        HH = HH + a * eye_r
                        num_c = num_c + a * C_prev[du]
                    br_cost = dt.type(0.0)
                    if self.beta and self.br == "full":
                        placed = U if first else nodes
                        C[du] = Cd
                        br_cost = half_beta * biclustering(C[placed], k)[0][np.searchsorted(placed, du)]
                    for _ in range(self.inner_steps):
                        Cd = _flush_subnormals(_row_normalize(Cd * (num_c / (Cd @ HH + br_cost + eps))))
                    C[du] = Cd
            else:
                for _ in range(self.n_iter):
                    CU = C[U]
                    CC = CU.T @ CU
                    num_h = (M00_r @ CU).T
                    step_h = dt.type(1.0 / (2.0 * float(np.linalg.norm(CC, 2)) + EPS))
                    for _ in range(self.inner_steps):
                        H[:, du] = _nonneg(H[:, du] - two * step_h * (CC @ H[:, du] - num_h))
                    HU = H[:, U]
                    HH = HU @ HU.T
                    num_c = M00_r @ HU.T
                    if alpha > 0:
                        HH = HH + a * eye_r
                        num_c = num_c + a * C_prev[du]
                    br_cost = dt.type(0.0)
                    if self.beta and self.br == "full":
                        placed = U if first else nodes
                        br_cost = half_beta * biclustering(C[placed], k)[0][np.searchsorted(placed, du)]
                    step_c = dt.type(1.0 / (2.0 * float(np.linalg.norm(HH, 2)) + EPS))
                    for _ in range(self.inner_steps):
                        C[du] = project_simplex(C[du] - two * step_c * (C[du] @ HH - num_c + br_cost))

        others = np.setdiff1d(nodes, U)
        if len(others) == 0:
            return C, H

        if self.n_jobs_subsets > 1 and self.br == "full" and self.beta:
            raise ValueError("br='full' khong ho tro n_jobs_subsets > 1")

        Phi, Psi = C[U].copy(), H[:, U].copy()
        PhiPhi, PsiPsi = Phi.T @ Phi, Psi @ Psi.T
        subsets = [np.sort(s) for s in np.array_split(self.rng.permutation(others), self.n_subsets)]
        C_snap, H_snap = C.copy(), H.copy()
        q_init_val = dt.type(max(m_mean / max(len(U), 1), 1e-3))

        def solve_one(idx, ext, C_ref, H_ref, placed):
            dyn = idx[is_dynamic[idx]]
            if len(dyn) == 0:
                return None
            pos = np.searchsorted(idx, dyn)
            H_ext = H_ref[:, ext]
            C_ext = C_ref[ext]
            HH_ext = H_ext @ H_ext.T
            CC_ext = C_ext.T @ C_ext
            M_di_sp = M_sp[dyn][:, idx]
            M_dext = M_sp[dyn][:, ext]
            Y_ext = M_dext @ H_ext.T
            YQ_ext = (M_dext @ C_ext).T
            C_idx = C_ref[idx].copy()
            H_idx = H_ref[:, idx].copy()
            P = np.full((len(dyn), len(U)), 1.0 / len(U), dtype=dt)
            Q = np.full((len(U), len(dyn)), q_init_val, dtype=dt) if self.solver == "mu" else np.zeros((len(U), len(dyn)), dtype=dt)
            C_d = P @ Phi
            H_d = Psi @ Q
            C_idx[pos], H_idx[:, pos] = C_d, H_d
            for _ in range(self.n_iter):
                G = HH_ext + H_idx @ H_idx.T
                Y = Y_ext + M_di_sp @ H_idx.T
                if alpha > 0:
                    G = G + a * eye_r
                    Y = Y + a * C_prev[dyn]
                cost_c = cost_p = None
                if self.beta:
                    if self.br == "full":
                        cost = np.zeros_like(C_ref)
                        C_ref[dyn] = C_d
                        cost[placed] = biclustering(C_ref[placed], k)[0]
                        cost_c = cost[dyn]
                    elif self.br == "subset_c":
                        cost_c = biclustering(C_idx, k)[0][pos]
                    else:
                        cost_p = biclustering(P, k)[0]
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
                    YQ = YQ_ext + (M_di_sp @ C_idx).T
                    Q = _flush_subnormals(np.maximum(Q * ((Psi.T @ YQ) / (Psi.T @ (GQ @ H_d) + eps)), dt.type(0.0)).astype(dt, copy=False))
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
                    YQ = YQ_ext + (M_di_sp @ C_idx).T
                    step_q = dt.type(1.0 / (2.0 * float(np.linalg.eigvals(GQ @ PsiPsi).real.max()) + EPS))
                    for _ in range(self.inner_steps):
                        grad_q = Psi.T @ (GQ @ H_d - YQ)
                        Q = _nonneg(Q - two * step_q * grad_q)
                        H_d = Psi @ Q
                    H_idx[:, pos] = H_d
            return dyn, C_d, H_d

        if self.n_jobs_subsets > 1 and len(subsets) > 1:
            if first:
                tasks = [(idx, U, C_snap, H_snap, np.concatenate([U, idx])) for idx in subsets]
            else:
                tasks = [(idx, np.setdiff1d(nodes, idx), C_snap, H_snap, nodes) for idx in subsets]
            with threadpool_limits(limits=1):
                with ThreadPoolExecutor(max_workers=self.n_jobs_subsets) as ex:
                    results = list(ex.map(lambda args: solve_one(*args), tasks))
            for item in results:
                if item is not None:
                    dyn, C_d, H_d = item
                    C[dyn], H[:, dyn] = C_d, H_d
            return C, H

        done = [] if first else [others]
        for idx in subsets:
            known = np.setdiff1d(np.concatenate(done), idx) if done else np.array([], dtype=int)
            ext = np.concatenate([U, known]) if len(known) else U
            placed = np.concatenate([U, idx]) if first else nodes
            item = solve_one(idx, ext, C, H, placed)
            if item is not None:
                dyn, C_d, H_d = item
                C[dyn], H[:, dyn] = C_d, H_d
            if first:
                done.append(idx)
        return C, H
