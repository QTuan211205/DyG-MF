"""Chon landmark theo thoi gian (Eq. 6-7) va nut dong cho SEU (Eq. 14)."""
import math

import numpy as np
from sklearn.cluster import KMeans


def select_landmarks(M, M_prev, n_clusters, n_landmarks, lam=0.2, seed=0):
    """
    Eq. 6: min sum ||m_t - theta||^2 + lam * ||m_{t-1} - theta||^2. Khai trien ra thi bang K-means thuong
    tren (m_t + lam * m_{t-1}) / (1 + lam), cong mot hang so. Tra ve (landmark da sap xep, phan cum K-means).
    """
    X = M if M_prev is None else (M + lam * M_prev) / (1.0 + lam)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(X)
    dist = km.transform(X)
    own = dist[np.arange(len(X)), km.labels_]

    quota = n_landmarks // n_clusters
    chosen = []
    for c in range(n_clusters):
        nodes = np.where(km.labels_ == c)[0]
        chosen.extend(nodes[np.argsort(own[nodes], kind="stable")][:quota])
    # Cum nho hon han muc, hoac chia khong het: bu bang cac nut gan tam cua chung nhat.
    rest = np.setdiff1d(np.arange(len(X)), chosen)
    chosen.extend(rest[np.argsort(own[rest], kind="stable")][: n_landmarks - len(chosen)])
    return np.sort(np.array(chosen, dtype=int)), km.labels_


def _nearest_centers(W, partition):
    """Tam cum (trung binh hang cua W theo phan cum) ung voi tung nut."""
    centers = np.stack([W[partition == c].mean(axis=0) for c in range(partition.max() + 1)])
    return centers[partition]


def dynamic_scores(graphs, partitions, t, window=(-1, 0, 1), structure=True):
    """
    Eq. 14: ||w - w_mean||^2 + ||(w - theta) - (w - theta_mean)||^2, trung binh tren cac snapshot t-1, t, t+1 co that.
    So hang thu hai rut gon thanh ||theta - theta_mean||^2.
    Bien the cua nhom: window=(-1, 0) khong nhin t+1; structure=False bo so hang thu nhat.
    """
    steps = [t + d for d in window if 0 <= t + d < len(graphs)]
    centers = {s: _nearest_centers(graphs[s], partitions[s]) for s in steps}
    score = ((centers[t] - sum(centers.values()) / len(steps)) ** 2).sum(axis=1)
    if structure:
        score = score + ((graphs[t] - sum(graphs[s] for s in steps) / len(steps)) ** 2).sum(axis=1)
    return score


def top_dynamic(scores, fraction):
    """Lay fraction nut co diem cao nhat (lam tron len)."""
    return np.sort(np.argsort(-scores, kind="stable")[: math.ceil(fraction * len(scores))])
