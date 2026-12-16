import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import numpy as np
import time
from scipy.linalg import eigh
from sklearn.cluster import KMeans

def compute_ppmi(A, window_size=2, b=1.0):
    """
    Compute Positive Pointwise Mutual Information (PPMI) matrix (NetMF style).
    A: Adjacency matrix (n x n)
    """
    n = A.shape[0]
    deg = np.sum(A, axis=1)
    deg[deg == 0] = 1e-12
    vol = np.sum(deg)
    
    # Transition probability matrix P = D^-1 * A
    inv_D = 1.0 / deg
    P = A * inv_D[:, np.newaxis]
    
    # Accumulate sum_{r=1}^T P^r * D^-1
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
    # Symmetrize
    M = (M + M.T) / 2.0
    return M


def on_connected(cluster, A, k):
    """Phan cum cac nut co canh bang cluster(A, k); nut khong co canh nhan -1."""
    nodes = np.where(A.sum(axis=1) > 0)[0]
    labels = np.full(len(A), -1)
    labels[nodes] = cluster(A[np.ix_(nodes, nodes)], k)
    return labels


class StandardMF:
    """MF thuong: NMF doi xung tren toan bo PPMI cua tung snapshot roi K-means, khong dung thong tin thoi gian."""

    def __init__(self, max_iter=30, seed=0):
        self.max_iter, self.seed = max_iter, seed

    def fit_predict(self, graphs, ks):
        rng = np.random.default_rng(self.seed)

        def cluster(A, k):
            M = compute_ppmi(A)
            H = rng.uniform(0.1, 1.0, (len(A), k))
            for _ in range(self.max_iter):
                H *= (M @ H) / (H @ (H.T @ H) + 1e-10)
            H /= np.maximum(H.sum(axis=1, keepdims=True), 1e-10)
            return KMeans(n_clusters=k, random_state=self.seed, n_init=10).fit_predict(H)

        out = {"labels": [], "times": []}
        for A, k in zip(graphs, ks):
            start = time.perf_counter()
            out["labels"].append(on_connected(cluster, A, k))
            out["times"].append(time.perf_counter() - start)
        return out


def spectral_clustering(A, n_clusters, seed=0):
    """Spectral clustering tung snapshot: moc do do kho cua du lieu, khong dung thong tin thoi gian."""
    deg = np.maximum(A.sum(axis=1), 1e-12)
    _, vecs = eigh(A / np.sqrt(deg[:, None] * deg[None, :]))
    U = vecs[:, -n_clusters:]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(U)
