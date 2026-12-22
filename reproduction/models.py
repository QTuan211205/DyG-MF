import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import numpy as np
import time
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags, issparse
from sklearn.cluster import KMeans


def compute_ppmi(A, window_size=2, b=1.0):
    n = A.shape[0]
    deg = np.sum(A, axis=1)
    deg[deg == 0] = 1e-12
    vol = np.sum(deg)

    inv_D = 1.0 / deg
    P = A * inv_D[:, np.newaxis]

    accum = np.zeros((n, n), dtype=np.float64)
    P_power = np.copy(P)
    for r in range(1, window_size + 1):
        accum += P_power * inv_D[np.newaxis, :]
        if r < window_size:
            P_power = np.dot(P_power, P)

    accum = accum / window_size
    val = (vol / b) * accum
    val[val <= 1e-12] = 1e-12
    M = np.log(val) - np.log(b)
    M = np.maximum(M, 0)
    M = (M + M.T) / 2.0
    return M


def compute_ppmi_sparse(A, window_size=2, b=1.0, dtype=np.float32):
    dt = np.dtype(dtype)
    As = csr_matrix(A, dtype=dt)
    n = As.shape[0]
    deg = np.asarray(As.sum(axis=1)).ravel().astype(dt, copy=False)
    vol = float(deg.sum())
    if vol <= 0.0:
        return csr_matrix((n, n), dtype=dt)
    deg_safe = np.where(deg > 0, deg, dt.type(1e-12)).astype(dt, copy=False)
    inv_D = diags(dt.type(1.0) / deg_safe, format="csr", dtype=dt)
    P = (inv_D @ As).tocsr()
    accum = None
    P_power = P
    for step in range(1, window_size + 1):
        term = (P_power @ inv_D).tocsr()
        accum = term if accum is None else (accum + term).tocsr()
        if step < window_size:
            P_power = (P_power @ P).tocsr()
    if accum is None or accum.nnz == 0:
        return csr_matrix((n, n), dtype=dt)
    scale = dt.type(vol / (b * window_size))
    log_b = dt.type(np.log(b))
    accum.data = np.maximum(np.log(np.maximum(accum.data * scale, dt.type(1e-12))) - log_b, dt.type(0.0)).astype(dt, copy=False)
    M = ((accum + accum.T) * dt.type(0.5)).tocsr()
    M.eliminate_zeros()
    return M


def on_connected(cluster, A, k):
    if issparse(A):
        As = csr_matrix(A)
        n = As.shape[0]
        nodes = np.where(np.asarray(As.sum(axis=1)).ravel() > 0)[0]
        labels = np.full(n, -1)
        if len(nodes):
            labels[nodes] = cluster(As[nodes][:, nodes], k)
        return labels
    nodes = np.where(A.sum(axis=1) > 0)[0]
    labels = np.full(len(A), -1)
    if len(nodes):
        labels[nodes] = cluster(A[np.ix_(nodes, nodes)], k)
    return labels


class StandardMF:

    def __init__(self, max_iter=30, seed=0, rank=None, sparse=False, dtype=np.float64):
        self.max_iter, self.seed = max_iter, seed
        self.rank, self.sparse, self.dtype = rank, sparse, dtype

    def fit_predict(self, graphs, ks):
        rng = np.random.default_rng(self.seed)
        dt = np.dtype(self.dtype)
        eps = dt.type(1e-10)
        timings = {"ppmi": 0.0, "factorize": 0.0, "readout": 0.0}

        def cluster(A, k):
            t0 = time.perf_counter()
            if self.sparse:
                M = compute_ppmi_sparse(A, dtype=dt)
            else:
                A_dense = A.toarray() if issparse(A) else A
                M = compute_ppmi(A_dense).astype(dt, copy=False)
            t1 = time.perf_counter()
            dim = k if self.rank is None else self.rank
            H = rng.uniform(0.1, 1.0, (M.shape[0], dim)).astype(dt)
            for _ in range(self.max_iter):
                H *= (M @ H) / (H @ (H.T @ H) + eps)
            t2 = time.perf_counter()
            H /= np.maximum(H.sum(axis=1, keepdims=True), eps)
            pred = KMeans(n_clusters=k, random_state=self.seed, n_init=10).fit_predict(H)
            t3 = time.perf_counter()
            timings["ppmi"] = t1 - t0
            timings["factorize"] = t2 - t1
            timings["readout"] = t3 - t2
            return pred

        out = {"labels": [], "times": [], "ppmi_times": [], "factorize_times": [], "readout_times": []}
        for A, k in zip(graphs, ks):
            timings["ppmi"] = timings["factorize"] = timings["readout"] = 0.0
            start = time.perf_counter()
            out["labels"].append(on_connected(cluster, A, k))
            out["times"].append(time.perf_counter() - start)
            out["ppmi_times"].append(timings["ppmi"])
            out["factorize_times"].append(timings["factorize"])
            out["readout_times"].append(timings["readout"])
        return out


def spectral_clustering(A, n_clusters, seed=0):
    deg = np.maximum(A.sum(axis=1), 1e-12)
    _, vecs = eigh(A / np.sqrt(deg[:, None] * deg[None, :]))
    U = vecs[:, -n_clusters:]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(U)
