import argparse
import sys
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans

from reproduction import dygmf, landmarks
from reproduction.dygmf import DyGMF
from reproduction.metrics import evaluate_clustering
from reproduction.models import StandardMF, compute_ppmi
from reproduction.noise import add_active_noise_edges
from reproduction.real_dataset import aggregate_graph, choose_r, load_dublin, louvain_labels, structure_stats
from reproduction.runlog import data_hash
from scripts.run_real import KMEANS_ROW, score

T, WIDTH, STEP, DAY = 5, 0.40, 0.15, 86400
PARAMS = dict(beta=20.0, alpha=0.1, dynamic_frac=0.16, n_subsets=10, br="subset_c", dtype=np.float32)
CORE = {
    "DyG-MF": {},
    "w/o BR": {"variant": "no_br"},
    "w/o SEU": {"variant": "no_seu"},
    "w/o SEU, w/o BR": {"variant": "no_seu", "beta": 0.0},
    "MF thuong": None,
}
EXTRA = {"PPMI, bo t+1": {"seu_space": "ppmi", "seu_window": (-1, 0)}, "w/o TSMF": {"variant": "no_tsmf"}}
METHODS = {**CORE, **EXTRA}
NOISE_LEVELS = (0.30, 0.0)
ORACLE_ROWS = ("Thanh phan lien thong", "Louvain")


class SparseKMeans(KMeans):
    def fit(self, X, *args, **kwargs):
        return super().fit(csr_matrix(X), *args, **kwargs)

    def transform(self, X):
        return super().transform(csr_matrix(X))


def ppmi_on_active(A, window=2):
    active = np.where(A.any(axis=1))[0]
    M = np.zeros(A.shape, np.float32)
    M[np.ix_(active, active)] = compute_ppmi(A[np.ix_(active, active)].astype(np.float64), window)
    return M


def cut_each_day(raw, static_nodes, labels, weighted=False):
    u = np.searchsorted(static_nodes, raw["u"].to_numpy())
    v = np.searchsorted(static_nodes, raw["v"].to_numpy())
    rank = raw["t"].groupby(raw["t"] // DAY).rank(pct=True).to_numpy()
    n, graphs, truth = len(static_nodes), [], []
    for s in range(T):
        keep = (rank >= s * STEP) & (rank <= s * STEP + WIDTH)
        if weighted:
            A = np.zeros((n, n), np.float32)
            np.add.at(A, (u[keep], v[keep]), 1.0)
            np.add.at(A, (v[keep], u[keep]), 1.0)
            np.fill_diagonal(A, 0.0)
        else:
            A = np.zeros((n, n), np.uint8)
            A[u[keep], v[keep]] = A[v[keep], u[keep]] = 1
        graphs.append(A)
        truth.append(np.where(A.any(axis=1), labels, -1))
    return graphs, truth


def load(path):
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".edges"))
            path = Path(archive.extract(name, path.parent / "dublin_raw"))
    raw = load_dublin(path)
    G = aggregate_graph(raw)
    found, _, _ = louvain_labels(G, max_size=np.inf, resolutions=(1.0,))
    nodes = np.array(sorted(G.nodes()))
    return cut_each_day(raw, nodes, np.array([found[int(v)] for v in nodes]))


class SharedPreparation:
    def __init__(self):
        self.ppmi, self.marks, self.seconds = {}, {}, {}
        self.computed = 0.0

    def _once(self, store, key, function):
        if key not in store:
            start = time.perf_counter()
            store[key] = function()
            self.seconds[key] = time.perf_counter() - start
            self.computed += self.seconds[key]
        return store[key]

    @contextmanager
    def patched(self, graphs, noise, seed):
        original = dygmf.compute_ppmi, dygmf.select_landmarks, landmarks.KMeans
        select, calls = original[1], {"ppmi": 0, "marks": 0}

        def shared_ppmi(A, window=2, *args):
            t, calls["ppmi"] = calls["ppmi"], calls["ppmi"] + 1
            return self._once(self.ppmi, ("ppmi", noise, t), lambda: ppmi_on_active(graphs[t], window))

        def shared_marks(M, M_prev, k, count, lam, model_seed, active):
            t, calls["marks"] = calls["marks"], calls["marks"] + 1
            half = round(0.5 * len(active))
            marks, part = self._once(self.marks, ("marks", noise, seed, t),
                                     lambda: select(M, M_prev, k, half, lam, model_seed, active))
            if count == half:
                return marks, part
            if count == len(active):
                return active, part
            raise ValueError(f"so landmark khong ho tro: {count}")

        dygmf.compute_ppmi, dygmf.select_landmarks, landmarks.KMeans = shared_ppmi, shared_marks, SparseKMeans
        try:
            yield self
        finally:
            dygmf.compute_ppmi, dygmf.select_landmarks, landmarks.KMeans = original

    def cost(self, noise, seed, t):
        return self.seconds[("ppmi", noise, t)] + self.seconds[("marks", noise, seed, t)]


def run_one(graphs, truth, method, noise, seed, shared, params, clock):
    ks = [len(np.unique(y[y >= 0])) for y in truth]
    start, state, kmeans, prepared = time.perf_counter(), [0], [], []
    original = dygmf.read_clusters

    def logged(C, k, *args):
        labels, t = original(C, k, *args), state[0]
        prepared.append(shared.computed)
        if method == "w/o BR":
            kmeans.append(original(C, k, seed, "kmeans"))
        nmi = evaluate_clustering(truth[t][truth[t] >= 0], labels)["NMI"]
        print(f"n={noise:.2f} s{seed} {method} t{t + 1}: NMI {100 * nmi:.1f} | "
              f"{time.perf_counter() - start:.0f}s | tong {(time.perf_counter() - clock) / 3600:.2f}h", flush=True)
        state[0] += 1
        return labels

    before = shared.computed
    if METHODS[method] is None:
        result = StandardMF(seed=seed).fit_predict(graphs, ks)
        seconds = result["times"]
    else:
        dygmf.read_clusters = logged
        try:
            with shared.patched(graphs, noise, seed):
                result = DyGMF(**{**params, "seed": seed, **METHODS[method]}).fit_predict(graphs, ks)
        finally:
            dygmf.read_clusters = original
        spent = np.diff([before, *prepared])
        seconds = [total - extra + shared.cost(noise, seed, t) for t, (total, extra) in enumerate(zip(result["times"], spent))]

    rows, seen = [], np.zeros(len(truth[0]), bool)
    for t, (A, y, labels) in enumerate(zip(graphs, truth, result["labels"])):
        base = {"Noise": noise, "Seed": seed, "r": params["r"] if METHODS[method] is not None else np.nan}
        dynamic = result["dynamic"][t] if "dynamic" in result else None
        rows.append({**base, **score(method, t, A, y, labels, seconds[t], seen, dynamic)})
        if kmeans:
            full = np.full(len(y), -1)
            full[y >= 0] = kmeans[t]
            rows.append({**base, **score(KMEANS_ROW, t, A, y, full, seconds[t], seen)})
        seen |= y >= 0
    return rows


def snapshot_partition(part):
    labels = np.zeros(part.shape[0], int)
    for c, members in enumerate(nx.community.louvain_communities(nx.from_scipy_sparse_array(part), seed=0)):
        labels[list(members)] = c
    return labels


def reference_rows(graphs, truth, noise):
    rows, seen = [], np.zeros(len(truth[0]), bool)
    for t, (A, y) in enumerate(zip(graphs, truth)):
        active = np.where(y >= 0)[0]
        part = csr_matrix(A[np.ix_(active, active)])
        parts = [connected_components(part, directed=False)[1], snapshot_partition(part)]
        for name, found in zip(ORACLE_ROWS, parts):
            full = np.full(len(y), -1)
            full[active] = found
            rows.append({"Noise": noise, "Seed": 0, "r": np.nan, **score(name, t, A, y, full, np.nan, seen)})
        seen |= y >= 0
    return rows


def plan(seeds, noise_levels=NOISE_LEVELS):
    core = [(noise, seed, method) for seed in seeds for noise in noise_levels for method in CORE]
    extra = [(noise, seed, method) for seed in seeds for noise in noise_levels for method in EXTRA]
    first = seeds[0]
    return ([job for job in core if job[1] == first] + [job for job in extra if job[1] == first]
            + [job for job in core if job[1] != first] + [job for job in extra if job[1] != first])


def done_jobs(path):
    if path is None:
        return set()
    table = pd.read_csv(path)
    table = table[table["Method"].isin(METHODS)]
    return {(float(n), int(s), m) for n, s, m in table[["Noise", "Seed", "Method"]].drop_duplicates().itertuples(index=False)}


def run(graphs, truth, out, seeds, hours, params, noise_levels=NOISE_LEVELS, done=frozenset()):
    clock, out = time.perf_counter(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    noisy = {noise: add_active_noise_edges(graphs, noise, 0) for noise in noise_levels}
    rows, longest, shared = [], {}, SharedPreparation()
    for noise in noise_levels:
        rows += reference_rows(noisy[noise], truth, noise)
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    print(pd.DataFrame(rows).groupby(["Noise", "Method"])[["NMI", "Modularity"]].mean().round(4), flush=True)
    skipped = []
    for noise, seed, method in plan(seeds, noise_levels):
        if (noise, seed, method) in done:
            continue
        start = time.perf_counter()
        expected = longest.get(method, max(longest.values(), default=0.0))
        if (start - clock + 1.15 * expected) / 3600 > hours:
            skipped.append((noise, seed, method))
            continue
        rows += run_one(noisy[noise], truth, method, noise, seed, shared, params, clock)
        longest[method] = max(longest.get(method, 0.0), time.perf_counter() - start)
        pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
    print("BO QUA VI HET GIO", skipped, flush=True)
    table = pd.DataFrame(rows)
    print((table.groupby(["Noise", "Method"])[["NMI", "NF1", "Modularity", "Time_s"]].mean()).round(4).to_string(), flush=True)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "real" / "raw" / "ia-contacts_dublin.zip"))
    parser.add_argument("--out", default=str(ROOT / "results" / "real" / "dublin_full"))
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--hours", type=float, default=11.0)
    parser.add_argument("--noise", type=float, action="append")
    parser.add_argument("--done")
    args = parser.parse_args()
    graphs, truth = load(args.data)
    stats = structure_stats(graphs, truth)
    params = {**PARAMS, "r": choose_r(stats["k"])}
    print("Data_hash", data_hash([(graphs, truth)]), flush=True)
    print({k: np.round(v, 3).tolist() for k, v in stats.items()}, params, flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"label": np.max(truth, axis=0)}).to_csv(Path(args.out) / "labels.csv", index_label="node")
    run(graphs, truth, args.out, args.seed or [0, 1, 2], args.hours, params,
        tuple(args.noise or NOISE_LEVELS), done_jobs(args.done))


if __name__ == "__main__":
    main()
