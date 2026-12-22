import json
import os
import sys
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from reproduction.dataset import generate_syn_fix, generate_syn_var
from reproduction.dygmf import DyGMF
from reproduction.metrics import evaluate_clustering
from reproduction.models import StandardMF

SEEDS = tuple(range(300, 310))
LEVELS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
HIGH = (0.20, 0.25, 0.30)
MIN_WINS = 9
DATASETS = {
    "SYN-FIX": lambda s: generate_syn_fix(s, edges="keep"),
    "SYN-VAR": lambda s: generate_syn_var(s, edges="keep"),
    "SYN-FIX (gen_syn2)": lambda s: generate_syn_fix(s, "gen_syn2", edges="keep"),
}
METHODS = {
    "DyG-MF": {},
    "w/o BR": {"variant": "no_br"},
    "w/o SEU": {"variant": "no_seu"},
    "w/o SEU, w/o BR": {"variant": "no_seu", "beta": 0.0},
    "MF thuong": None,
}
PAIRS = (("DyG-MF", "w/o BR"), ("w/o SEU", "w/o SEU, w/o BR"))


def add_noise_edges(graphs, fraction, seed):
    out = []
    for t, A in enumerate(graphs):
        u, v = np.where(np.triu(A == 0, 1))
        pick = np.random.default_rng([seed, t]).permutation(len(u))[:round(fraction * np.count_nonzero(A) / 2)]
        B = A.copy()
        B[u[pick], v[pick]] = B[v[pick], u[pick]] = 1.0
        out.append(B)
    return out


def add_active_noise_edges(graphs, fraction, seed):
    if fraction <= 0:
        return [A.copy() for A in graphs]
    out = []
    batch = 65536
    for t, A in enumerate(graphs):
        B = A.copy()
        active = np.where(A.any(axis=1))[0]
        n_act = len(active)
        if n_act < 2:
            out.append(B)
            continue
        m = np.count_nonzero(A) // 2
        max_pairs = n_act * (n_act - 1) // 2
        n_add = min(round(fraction * m), max_pairs - m)
        if n_add <= 0:
            out.append(B)
            continue
        rng = np.random.default_rng([seed, t])
        one = B.dtype.type(1)
        if n_act <= 1000 or m + n_add > max_pairs // 2:
            sub = A[np.ix_(active, active)]
            iu, iv = np.where(np.triu(sub == 0, 1))
            pick = rng.permutation(len(iu))[:n_add]
            u, v = active[iu[pick]], active[iv[pick]]
            B[u, v] = B[v, u] = one
        else:
            added = 0
            while added < n_add:
                i = rng.integers(0, n_act, size=batch)
                j = rng.integers(0, n_act, size=batch)
                diff = i != j
                a = np.minimum(i[diff], j[diff])
                b = np.maximum(i[diff], j[diff])
                ua, ub = active[a], active[b]
                free = B[ua, ub] == 0
                a, b = a[free], b[free]
                if len(a) == 0:
                    continue
                keys = a.astype(np.int64) * n_act + b.astype(np.int64)
                _, first = np.unique(keys, return_index=True)
                first.sort()
                take = first[: n_add - added]
                u, v = active[a[take]], active[b[take]]
                B[u, v] = B[v, u] = one
                added += len(take)
        out.append(B)
    return out


def _job(make, dataset, level, method, seed, config):
    graphs, truth = make(seed)
    graphs, ks = add_noise_edges(graphs, level, seed), [len(np.unique(y)) for y in truth]
    model = StandardMF(seed=seed) if METHODS[method] is None else DyGMF(seed=seed, **{**config, **METHODS[method]})
    start = time.perf_counter()
    labels = model.fit_predict(graphs, ks)["labels"]
    seconds = time.perf_counter() - start
    scores = pd.DataFrame([evaluate_clustering(y, p) for y, p in zip(truth, labels)]).mean()
    return {"Dataset": dataset, "Noise": level, "Method": method, "Seed": seed, "NMI": scores["NMI"], "NF1": scores["NF1"], "Time_s": seconds}


def compare(table):
    high = table[table["Noise"].isin(HIGH)].groupby(["Dataset", "Method", "Seed"], sort=False)["NMI"].mean()
    rows = []
    for dataset in dict.fromkeys(table["Dataset"]):
        for with_br, without in PAIRS:
            diff = high[dataset, with_br] - high[dataset, without]
            rows.append({"Dataset": dataset, "Co BR": with_br, "Khong BR": without, "Chenh NMI": 100 * diff.mean(),
                         "Thang": int((diff > 1e-9).sum()), "Thua": int((diff < -1e-9).sum()), "So seed": len(diff)})
    return pd.DataFrame(rows)


def h8_holds(comparison):
    main = comparison[comparison["Dataset"].isin(("SYN-FIX", "SYN-VAR")) & (comparison["Co BR"] == "DyG-MF")]
    return len(main) == 2 and bool((main["Thang"] >= MIN_WINS).all())


def run(config, results, seeds=SEEDS, n_jobs=None):
    from joblib import Parallel, delayed
    jobs = [(make, name, level, method, seed, config) for name, make in DATASETS.items() for level in LEVELS for method in METHODS for seed in seeds]
    table = pd.DataFrame(Parallel(n_jobs=n_jobs or os.cpu_count())(delayed(_job)(*job) for job in jobs))
    Path(results).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(results) / "noise.csv", index=False)
    print((table.groupby(["Dataset", "Method", "Noise"], sort=False)["NMI"].mean().unstack() * 100).round(1).to_string())
    comparison = compare(table)
    print(comparison.round(2).to_string(index=False))
    print("H8:", "DAT" if h8_holds(comparison) else "KHONG DAT", flush=True)
    return table


if __name__ == "__main__":
    run(json.loads((ROOT / "results" / "config.json").read_text(encoding="utf-8")), ROOT / "results")
