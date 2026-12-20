"""
Chay tren bo Birth-Death 8000 nut sinh bang data/birthdeath_100k/bench_birthdeath (chi chay tren Linux).
Bo sinh nay KHONG phai cua tac gia DyG-MF: do la ban build Linux cua bo sinh do thi dong cua Derek Greene
("Dynamic Benchmark Network Generator - Non-Overlapping Version", goi gen-dynamic-20161220 tai http://mlg.ucd.ie/dynamic/,
GPL v2), viet dua tren bo sinh LFR cua Lancichinetti va Fortunato. Trich dan: Greene, Doyle, Cunningham, ASONAM 2010.
Tac gia DyG-MF chi de san file chay nay trong repo cua ho.

Tham so theo mo ta Birth-30K trong paper, thu nho con 8000 nut: 40 cong dong, bac trung binh 100, toi da 200, 20% canh ra ngoai cum,
moi buoc 5% cong dong sinh va 5% mat, khong co nut tu doi cum (p=0).

    python scripts/run_birthdeath_8k.py --generate DIR --seed 1   # sinh du lieu
    python scripts/run_birthdeath_8k.py --data DIR --out OUT --method "DyG-MF"
"""
import argparse
import os
import subprocess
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

GENERATOR = ROOT / "data" / "birthdeath_100k" / "bench_birthdeath"
FLAGS = "-N 8000 -k 100 -maxk 200 -muw 0.2 -s 10 -minc 165 -maxc 240 -birth 2 -death 2 -p 0".split()
# Chot truoc khi xem ket qua: r la luy thua cua 2 nho nhat >= 39 cum, beta va cach tinh BR theo paper, mu = 16%.
PARAMS = dict(r=64, beta=20.0, alpha=0.1, dynamic_frac=0.16, n_subsets=10, br="subset_c", dtype=np.float32, seed=0)
METHODS = {"DyG-MF": {}, "w/o SEU": {"variant": "no_seu"}, "SEU so voi t-1": {"variant": "prev_seu"},
           "PPMI, bo t+1": {"seu_space": "ppmi", "seu_window": (-1, 0)}, "MF thuong": None}
FILES = {"DyG-MF": "full", "w/o SEU": "no_seu", "SEU so voi t-1": "prev_seu", "PPMI, bo t+1": "ppmi_past", "MF thuong": "standard_mf"}


def load(folder, T=10):
    """Doc *.timeline, *.comm, *.edges. Nhan la cong dong theo suot thoi gian; -1 la nut khong thuoc cong dong nao."""
    folder = Path(folder)
    history = []
    for line in (folder / "birthdeath.timeline").read_text().splitlines():
        if line.strip():
            history.append({int(a): int(b) for a, b in (x.split("=") for x in line.split(":")[1].strip().strip(",").split(","))})
    edges = [pd.read_csv(folder / f"birthdeath.t{t:02d}.edges", sep=r"\s+", header=None).to_numpy()[:, :2].astype(int) for t in range(1, T + 1)]
    members = [[np.array(line.split(), int) for line in open(folder / f"birthdeath.t{t:02d}.comm") if line.strip()] for t in range(1, T + 1)]
    n = max(max(e.max() for e in edges), max(m.max() for step in members for m in step))
    graphs, truth = [], []
    for t in range(T):
        A = np.zeros((n, n), np.uint8)
        u, v = edges[t].T - 1
        A[u, v] = A[v, u] = 1
        np.fill_diagonal(A, 0)
        y = np.full(n, -1)
        for label, steps in enumerate(history):
            if t + 1 in steps:
                y[members[t][steps[t + 1] - 1] - 1] = label
        graphs.append(A)
        truth.append(y)
    return graphs, truth


def run(folder, method, out):
    graphs, truth = load(folder)
    ks = [len(np.unique(y[y >= 0])) for y in truth]
    slug = FILES[method]
    start, step = time.perf_counter(), [0]
    original = dygmf.read_clusters

    def logged(C, k, *args):
        # In diem ngay sau moi snapshot, de phien bi dung giua chung van con ket qua.
        labels, t = original(C, k, *args), step[0]
        active = graphs[t].any(axis=1)
        nmi = evaluate_clustering(truth[t][active], labels)["NMI"]
        print(f"{method} t{t + 1}: NMI {100 * nmi:.1f} | {time.perf_counter() - start:.0f}s", flush=True)
        step[0] += 1
        return labels

    if METHODS[method] is None:
        result = StandardMF(seed=0).fit_predict([A.astype(np.float64) for A in graphs], ks)
    else:
        dygmf.read_clusters = logged
        try:
            result = DyGMF(**{**PARAMS, **METHODS[method]}).fit_predict(graphs, ks)
        finally:
            dygmf.read_clusters = original

    rows = []
    for t, (y, labels, seconds) in enumerate(zip(truth, result["labels"], result["times"])):
        row = {"Method": method, "Snapshot": t, **evaluate_clustering(y, labels), "Time_s": seconds}
        if t and "dynamic" in result:
            moved = np.where((y != truth[t - 1]) & (y >= 0))[0]
            picked = np.isin(moved, result["dynamic"][t])
            stay = np.setdiff1d(np.where(y >= 0)[0], moved)
            row.update(Moved=len(moved), Dynamic=len(result["dynamic"][t]), Recall=picked.mean(),
                       NMI_moved=evaluate_clustering(y[moved], labels[moved])["NMI"], NMI_stay=evaluate_clustering(y[stay], labels[stay])["NMI"])
        rows.append(row)
    Path(out).mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(Path(out) / f"{slug}.csv", index=False)
    np.savez_compressed(Path(out) / f"{slug}_labels.npz", labels=np.array(result["labels"]), truth=np.array(truth))
    print(table.round(4).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--data")
    parser.add_argument("--out", default=str(ROOT / "results" / "birthdeath_8k"))
    parser.add_argument("--method", choices=list(METHODS), action="append")
    args = parser.parse_args()
    if args.generate:
        os.makedirs(args.generate, exist_ok=True)
        subprocess.run([str(GENERATOR), *FLAGS, "-seed", str(args.seed)], cwd=args.generate, check=True, stdout=subprocess.DEVNULL)
    for method in args.method or []:
        run(args.data or args.generate, method, args.out)


if __name__ == "__main__":
    main()
