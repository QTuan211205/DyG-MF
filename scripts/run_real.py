"""
Buoc 3-4 cua plan docs/superpowers/plans/2026-12-18-real-datasets.md: chay mot phuong phap, mot seed mo hinh, tren
do thi thuc da chuan bi boi scripts/prepare_real.py (edges.csv: t,u,v; nodes.csv: node,label).

    python scripts/run_real.py --data data/real/wiki_elec_full --method "DyG-MF" --seed 0
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from reproduction import dygmf
from reproduction.dygmf import DyGMF
from reproduction.metrics import compute_modularity, evaluate_clustering
from reproduction.models import StandardMF
from reproduction.real_dataset import choose_r

# Chot truoc khi xem diem: nhu Birth-Death 8K, r theo quy tac choose_r tren so cum lon nhat.
PARAMS = dict(beta=20.0, alpha=0.1, dynamic_frac=0.16, n_subsets=10, br="subset_c", dtype=np.float32)
METHODS = {"DyG-MF": {}, "w/o TSMF": {"variant": "no_tsmf"}, "w/o BR": {"variant": "no_br"}, "w/o SEU": {"variant": "no_seu"},
           "PPMI, bo t+1": {"seu_space": "ppmi", "seu_window": (-1, 0)}, "SEU so voi t-1": {"variant": "prev_seu"},
           "MF thuong": None}
FILES = {"DyG-MF": "full", "w/o TSMF": "no_tsmf", "w/o BR": "no_br", "w/o SEU": "no_seu", "PPMI, bo t+1": "ppmi_past",
         "SEU so voi t-1": "prev_seu", "MF thuong": "standard_mf"}
KMEANS_ROW = "w/o BR (K-means)"


def load(folder):
    """Snapshot khong cong don; nhan tinh cua nut, -1 neu nut khong co canh o snapshot do."""
    folder = Path(folder)
    edges = pd.read_csv(folder / "edges.csv")
    static = pd.read_csv(folder / "nodes.csv")["label"].to_numpy()
    graphs, truth = [], []
    for t in range(edges["t"].max() + 1):
        e = edges[edges["t"] == t]
        A = np.zeros((len(static), len(static)), np.uint8)
        A[e["u"], e["v"]] = A[e["v"], e["u"]] = 1
        np.fill_diagonal(A, 0)
        graphs.append(A)
        truth.append(np.where(A.any(axis=1), static, -1))
    return graphs, truth


def score(method, t, A, y, labels, seconds, seen, dynamic=None):
    row = {"Method": method, "Snapshot": t, **evaluate_clustering(y, labels), "Modularity": compute_modularity(A.astype(np.float64), labels),
           "Time_s": seconds}
    active = y >= 0
    new = np.where(active & ~seen)[0]
    old = np.where(active & seen)[0]
    row.update(Active=int(active.sum()), New=len(new))
    if t and len(new):
        row["NMI_new"] = evaluate_clustering(y[new], labels[new])["NMI"]
    if t and len(old):
        row["NMI_seen"] = evaluate_clustering(y[old], labels[old])["NMI"]
    if t and dynamic is not None:
        row.update(Dynamic=len(dynamic), New_selected=float(np.isin(new, dynamic).mean()) if len(new) else np.nan)
    return row


def run(folder, method, seed, out):
    graphs, truth = load(folder)
    ks = [len(np.unique(y[y >= 0])) for y in truth]
    params = {**PARAMS, "r": choose_r(ks), "seed": seed}
    start, step, kmeans = time.perf_counter(), [0], []
    original = dygmf.read_clusters

    def logged(C, k, *args):
        # In diem ngay sau moi snapshot, de phien bi dung giua chung van con ket qua.
        labels, t = original(C, k, *args), step[0]
        if method == "w/o BR":
            kmeans.append(original(C, k, seed, "kmeans"))
        active = graphs[t].any(axis=1)
        print(f"{method} s{seed} t{t + 1}: NMI {100 * evaluate_clustering(truth[t][active], labels)['NMI']:.1f} | "
              f"{time.perf_counter() - start:.0f}s", flush=True)
        step[0] += 1
        return labels

    if METHODS[method] is None:
        result = StandardMF(seed=seed).fit_predict([A.astype(np.float64) for A in graphs], ks)
    else:
        dygmf.read_clusters = logged
        try:
            result = DyGMF(**{**params, **METHODS[method]}).fit_predict(graphs, ks)
        finally:
            dygmf.read_clusters = original

    rows, seen = [], np.zeros(len(truth[0]), bool)
    for t, (A, y, labels, seconds) in enumerate(zip(graphs, truth, result["labels"], result["times"])):
        dynamic = result["dynamic"][t] if "dynamic" in result else None
        rows.append(score(method, t, A, y, labels, seconds, seen, dynamic))
        if kmeans:
            full = np.full(len(y), -1)
            full[y >= 0] = kmeans[t]
            rows.append(score(KMEANS_ROW, t, A, y, full, seconds, seen))
        seen |= y >= 0
    table = pd.DataFrame(rows)
    table.insert(1, "Seed", seed)
    table.insert(2, "r", params["r"] if METHODS[method] is not None else np.nan)
    Path(out).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(out) / f"{FILES[method]}_s{seed}.csv", index=False)
    print(table.round(4).to_string(index=False), flush=True)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default=str(ROOT / "results" / "real"))
    parser.add_argument("--method", choices=list(METHODS), action="append", required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    args = parser.parse_args()
    for seed in args.seed:
        for method in args.method:
            run(args.data, method, seed, args.out)


if __name__ == "__main__":
    main()
