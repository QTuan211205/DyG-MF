import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from reproduction import dygmf
from reproduction.dygmf import DyGMF
from reproduction.metrics import evaluate_clustering
from reproduction.models import StandardMF
from reproduction.noise import add_active_noise_edges
from scripts.run_real import KMEANS_ROW, load, score

PARAMS = dict(r=16, beta=20.0, alpha=0.1, dynamic_frac=0.16, n_subsets=1, br="subset_c", dtype=np.float64)
ABLATION_METHODS = {
    "DyG-MF": {},
    "w/o TSMF": {"variant": "no_tsmf"},
    "w/o BR": {"variant": "no_br"},
    "w/o SEU": {"variant": "no_seu"},
    "PPMI, bo t+1": {"seu_space": "ppmi", "seu_window": (-1, 0)},
    "SEU so voi t-1": {"variant": "prev_seu"},
    "MF thuong": None,
}
NOISE_METHODS = {
    "DyG-MF": {},
    "w/o BR": {"variant": "no_br"},
    "w/o SEU": {"variant": "no_seu"},
    "w/o SEU, w/o BR": {"variant": "no_seu", "beta": 0.0},
    "MF thuong": None,
}
ALL_METHODS = {**ABLATION_METHODS, **NOISE_METHODS}
NOISE_LEVELS = (0.0, 0.10, 0.20, 0.30)
DEFAULT_MODES = ("disjoint", "overlap")
DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def discover_days(data_dir):
    data_dir = Path(data_dir)
    summary_path = data_dir / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))["days"]
    return sorted(p.name for p in data_dir.iterdir() if p.is_dir())


def run_one(folder, day, mode, method, seed, noise=0.0, params=None):
    graphs, truth = load(folder)
    if noise > 0:
        graphs = add_active_noise_edges(graphs, noise, seed)
    ks = [len(np.unique(y[y >= 0])) for y in truth]
    spec = ALL_METHODS[method]
    cfg = {**(PARAMS if params is None else params), "seed": seed}
    start, step, kmeans = time.perf_counter(), [0], []
    original = dygmf.read_clusters

    def logged(C, k, *args):
        labels, t = original(C, k, *args), step[0]
        if method == "w/o BR":
            kmeans.append(original(C, k, seed, "kmeans"))
        active = graphs[t].any(axis=1)
        print(f"{day} {mode} n={noise:.2f} {method} s{seed} t{t + 1}: "
              f"NMI {100 * evaluate_clustering(truth[t][active], labels)['NMI']:.1f} | "
              f"{time.perf_counter() - start:.1f}s", flush=True)
        step[0] += 1
        return labels

    if spec is None:
        result = StandardMF(seed=seed).fit_predict([A.astype(np.float64) for A in graphs], ks)
    else:
        dygmf.read_clusters = logged
        try:
            result = DyGMF(**{**cfg, **spec}).fit_predict(graphs, ks)
        finally:
            dygmf.read_clusters = original

    rows, seen = [], np.zeros(len(truth[0]), bool)
    for t, (A, y, labels, seconds) in enumerate(zip(graphs, truth, result["labels"], result["times"])):
        dynamic = result["dynamic"][t] if "dynamic" in result else None
        base = {"Day": day, "Mode": mode, "Noise": noise, "Seed": seed, "r": cfg["r"] if spec is not None else np.nan}
        rows.append({**base, **score(method, t, A, y, labels, seconds, seen, dynamic)})
        if kmeans:
            full = np.full(len(y), -1)
            full[A.any(axis=1)] = kmeans[t]
            rows.append({**base, **score(KMEANS_ROW, t, A, y, full, seconds, seen)})
        seen |= y >= 0
    return rows


def run_suite(data_dir, out_dir, task="all", days=None, modes=None, methods=None, noise_levels=None, seeds=None):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    days = days or discover_days(data_dir)
    modes = modes or list(DEFAULT_MODES)
    seeds = seeds or list(DEFAULT_SEEDS)
    noise_levels = noise_levels or list(NOISE_LEVELS)

    if task in ("ablation", "all"):
        chosen = [m for m in ABLATION_METHODS if not methods or m in methods]
        ablation_rows = []
        for day in days:
            for mode in modes:
                folder = data_dir / day / mode
                for method in chosen:
                    for seed in seeds:
                        ablation_rows.extend(run_one(folder, day, mode, method, seed, noise=0.0))
            pd.DataFrame(ablation_rows).to_csv(out_dir / "ablation.csv", index=False)

    if task in ("noise", "all"):
        chosen = [m for m in NOISE_METHODS if not methods or m in methods]
        noise_rows = []
        for day in days:
            for mode in modes:
                folder = data_dir / day / mode
                for level in noise_levels:
                    for method in chosen:
                        for seed in seeds:
                            noise_rows.extend(run_one(folder, day, mode, method, seed, noise=level))
            pd.DataFrame(noise_rows).to_csv(out_dir / "noise.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "real" / "dublin_days"))
    parser.add_argument("--out", default=str(ROOT / "results" / "real" / "dublin_days"))
    parser.add_argument("--day", action="append")
    parser.add_argument("--mode", choices=DEFAULT_MODES, action="append")
    parser.add_argument("--task", choices=("ablation", "noise", "all"), default="all")
    parser.add_argument("--method", choices=list(ALL_METHODS), action="append")
    parser.add_argument("--noise", type=float, action="append")
    parser.add_argument("--seed", type=int, action="append")
    args = parser.parse_args()
    run_suite(args.data, args.out, task=args.task, days=args.day, modes=args.mode,
              methods=args.method, noise_levels=args.noise, seeds=args.seed)


if __name__ == "__main__":
    main()
