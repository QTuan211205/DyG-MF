import math

import numpy as np
from sklearn.cluster import KMeans


def select_landmarks(M, M_prev, n_clusters, n_landmarks, lam=0.2, seed=0, active=None):
    if active is not None and len(active) < len(M):
        marks, part = select_landmarks(M[active], None if M_prev is None else M_prev[active], n_clusters, n_landmarks, lam, seed)
        full = np.full(len(M), -1)
        full[active] = part
        return active[marks], full
    X = M if M_prev is None else (M + lam * M_prev) / (1.0 + lam)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(X)
    dist = km.transform(X)
    own = dist[np.arange(len(X)), km.labels_]

    quota = n_landmarks // n_clusters
    chosen = []
    for c in range(n_clusters):
        nodes = np.where(km.labels_ == c)[0]
        chosen.extend(nodes[np.argsort(own[nodes], kind="stable")][:quota])
    rest = np.setdiff1d(np.arange(len(X)), chosen)
    chosen.extend(rest[np.argsort(own[rest], kind="stable")][: n_landmarks - len(chosen)])
    return np.sort(np.array(chosen, dtype=int)), km.labels_


def _nearest_centers(W, partition):
    centers = np.stack([W[partition == c].mean(axis=0) for c in range(partition.max() + 1)] + [np.zeros(W.shape[1])])
    return centers[partition]


def dynamic_scores(graphs, partitions, t, window=(-1, 0, 1), structure=True, normalize=False):
    steps = [t + d for d in window if 0 <= t + d < len(graphs)]
    centers = {s: _nearest_centers(graphs[s], partitions[s]) for s in steps}
    scale = (lambda x: x / max(x.mean(), 1e-12)) if normalize else (lambda x: x)
    score = scale(((centers[t] - sum(centers.values()) / len(steps)) ** 2).sum(axis=1))
    if structure:
        score = score + scale(((graphs[t] - sum(graphs[s] for s in steps) / len(steps)) ** 2).sum(axis=1))
    return score


def top_dynamic(scores, fraction):
    return np.sort(np.argsort(-scores, kind="stable")[: math.ceil(fraction * len(scores))])
