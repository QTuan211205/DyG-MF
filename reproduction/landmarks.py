import math

import numpy as np
from scipy.sparse import issparse
from sklearn.cluster import KMeans


def pick_landmarks(labels, own, n_clusters, n_landmarks):
    quota = n_landmarks // n_clusters
    chosen = []
    for c in range(n_clusters):
        nodes = np.where(labels == c)[0]
        chosen.extend(nodes[np.argsort(own[nodes], kind="stable")][:quota])
    rest = np.setdiff1d(np.arange(len(labels)), chosen)
    chosen.extend(rest[np.argsort(own[rest], kind="stable")][: n_landmarks - len(chosen)])
    return np.sort(np.array(chosen, dtype=int))


def select_landmarks(M, M_prev, n_clusters, n_landmarks, lam=0.2, seed=0, active=None, n_init=10):
    sparse_input = issparse(M)
    if sparse_input:
        M = M.tocsr()
        if M_prev is not None and issparse(M_prev):
            M_prev = M_prev.tocsr()
    n = M.shape[0]
    if active is not None and len(active) < n:
        M_sub = M[active]
        M_prev_sub = None if M_prev is None else M_prev[active]
        marks, part = select_landmarks(M_sub, M_prev_sub, n_clusters, n_landmarks, lam, seed, n_init=n_init)
        full = np.full(n, -1)
        full[active] = part
        return active[marks], full
    if M_prev is None:
        X = M
    elif sparse_input:
        dt = M.dtype
        X = ((M + M_prev.multiply(dt.type(lam))) * dt.type(1.0 / (1.0 + lam))).tocsr()
    else:
        dt = M.dtype
        if dt == np.float64:
            X = (M + lam * M_prev) / (1.0 + lam)
        else:
            X = (M + dt.type(lam) * M_prev) * dt.type(1.0 / (1.0 + lam))
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=n_init).fit(X)
    dist = km.transform(X)
    own = dist[np.arange(X.shape[0]), km.labels_]
    return pick_landmarks(km.labels_, own, n_clusters, n_landmarks), km.labels_


def _nearest_centers(W, partition):
    centers = np.stack([W[partition == c].mean(axis=0) for c in range(partition.max() + 1)] + [np.zeros(W.shape[1])])
    return centers[partition]


def _cluster_means_sparse(W, partition, n_centers):
    n_cols = W.shape[1]
    dt = W.dtype
    out = np.zeros((n_centers + 1, n_cols), dtype=dt)
    for c in range(n_centers):
        rows = np.where(partition == c)[0]
        if len(rows):
            out[c] = np.asarray(W[rows].mean(axis=0), dtype=dt).ravel()
    return out


def _dynamic_scores_sparse(graphs, partitions, t, steps, structure, normalize):
    n = graphs[t].shape[0]
    dt = np.dtype(graphs[t].dtype)
    if dt.kind not in ("f",):
        dt = np.float64
    ws = [graphs[s].tocsr().astype(dt, copy=False) for s in steps]
    t_idx = steps.index(t)
    w_t = ws[t_idx]
    n_centers = max(int(partitions[s].max()) + 1 for s in steps)
    means = [_cluster_means_sparse(w, partitions[s], n_centers) for w, s in zip(ws, steps)]
    k_steps = float(len(steps))
    shift = np.zeros(n, dtype=np.float64)
    chunk = 512
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        c_t = means[t_idx][partitions[t][start:stop]]
        c_bar = sum(m[partitions[s][start:stop]] for m, s in zip(means, steps)) / k_steps
        shift[start:stop] = ((c_t - c_bar) ** 2).sum(axis=1, dtype=np.float64)
    scale = (lambda x: x / max(float(x.mean()), 1e-12)) if normalize else (lambda x: x)
    score = scale(shift)
    if structure:
        avg_w = ws[0]
        for w in ws[1:]:
            avg_w = avg_w + w
        diff = (w_t - avg_w.multiply(1.0 / k_steps)).tocsr()
        struct = np.asarray(diff.power(2).sum(axis=1), dtype=np.float64).ravel()
        score = score + scale(struct)
    return score


def dynamic_scores(graphs, partitions, t, window=(-1, 0, 1), structure=True, normalize=False):
    steps = [t + d for d in window if 0 <= t + d < len(graphs)]
    if issparse(graphs[t]):
        return _dynamic_scores_sparse(graphs, partitions, t, steps, structure, normalize)
    centers = {s: _nearest_centers(graphs[s], partitions[s]) for s in steps}
    scale = (lambda x: x / max(x.mean(), 1e-12)) if normalize else (lambda x: x)
    score = scale(((centers[t] - sum(centers.values()) / len(steps)) ** 2).sum(axis=1))
    if structure:
        score = score + scale(((graphs[t] - sum(graphs[s] for s in steps) / len(steps)) ** 2).sum(axis=1))
    return score


def top_dynamic(scores, fraction):
    return np.sort(np.argsort(-scores, kind="stable")[: math.ceil(fraction * len(scores))])
