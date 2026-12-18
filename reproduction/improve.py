"""
Kiem chung cac cai tien cua nhom cho SEU (buoc 3 cua docs/superpowers/plans/2026-12-17-close-gap-to-paper.md). Khong phai phuong phap cua paper.

    python reproduction/improve.py --only syn|readout|birthdeath    # dung results/config.json, ghi results/improve_*.csv

Thiet ke chon tren seed 100-102. Nguong chot truoc khi chay: thang it nhat 9/10 seed tren MOI bo ghi trong CLAIMS, hoa khong tinh la thang.
"gon": snapshot dau phan ra voi hang nhieu nhat k + 1, landmark dong khoi tao lai o moi buoc (DyGMF init="compact").
"""
import argparse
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

from reproduction.dataset import generate_syn_fix, generate_syn_var, load_birthdeath
from reproduction.dygmf import DyGMF
from reproduction.metrics import evaluate_clustering, seu_recall
from reproduction.models import StandardMF
from reproduction.noise import add_noise_edges

SYN_SEEDS, READOUT_SEEDS, BIRTH_SEEDS = tuple(range(300, 310)), tuple(range(310, 320)), (300, 301, 302)
MIN_WINS = 9
FIX, VAR, HARD = "SYN-FIX", "SYN-VAR", "SYN-FIX (gen_syn2)"
FIX_REGEN, VAR_REGEN, HARD_REGEN = "SYN-FIX (sinh lai canh)", "SYN-VAR (sinh lai canh)", "SYN-FIX (gen_syn2, sinh lai canh)"
BIRTH = "Birth-Death"
DATASETS = {
    FIX: lambda s: generate_syn_fix(s, edges="keep"),
    VAR: lambda s: generate_syn_var(s, edges="keep"),
    HARD: lambda s: generate_syn_fix(s, "gen_syn2", edges="keep"),
    FIX_REGEN: lambda s: generate_syn_fix(s),
    VAR_REGEN: lambda s: generate_syn_var(s),
    HARD_REGEN: lambda s: generate_syn_fix(s, "gen_syn2"),
    BIRTH: lambda s: load_birthdeath(),
}
COMPACT, PPMI, PPMI_PAST = {"init": "compact"}, {"seu_space": "ppmi"}, {"seu_space": "ppmi", "seu_window": (-1, 0)}
PREV, ORACLE = {"variant": "prev_seu"}, {"variant": "oracle_seu"}
SYN_METHODS = {
    "DyG-MF": {}, "DyG-MF, gon": COMPACT,
    "Eq. 14 tren PPMI": PPMI, "Eq. 14 tren PPMI, gon": {**PPMI, **COMPACT},
    "PPMI, bo t+1": PPMI_PAST, "PPMI, bo t+1, gon": {**PPMI_PAST, **COMPACT},
    "SEU so voi t-1": PREV, "SEU so voi t-1, gon": {**PREV, **COMPACT},
    "SEU biet truoc dap an": ORACLE, "SEU biet truoc dap an, gon": {**ORACLE, **COMPACT},
    "w/o SEU": {"variant": "no_seu"}, "MF thuong": None,
}
BIRTH_METHODS = {name: SYN_METHODS[name] for name in ("DyG-MF", "DyG-MF, gon", "Eq. 14 tren PPMI", "PPMI, bo t+1", "PPMI, bo t+1, gon",
                                                      "SEU so voi t-1", "SEU so voi t-1, gon", "MF thuong")}
NO_BR, KMEANS = {"beta": 0.0}, {"readout": "kmeans"}
READOUT_METHODS = {name + suffix: {**variant, **change}
                   for name, variant in (("DyG-MF", {}), ("w/o SEU", {"variant": "no_seu"}))
                   for suffix, change in (("", {}), (", tat BR", NO_BR), (", doc bang K-means", KMEANS), (", tat BR, doc bang K-means", {**NO_BR, **KMEANS}))}
NOISE_LEVELS = (0.20, 0.25, 0.30)
# (gia thuyet, phuong phap duoc cho la tot hon, phuong phap doi chung, cac bo phai thang)
CLAIMS = {
    "syn": (("H9", "Eq. 14 tren PPMI", "DyG-MF", (FIX_REGEN, VAR_REGEN)),
            ("H10", "PPMI, bo t+1", "SEU so voi t-1", (VAR, VAR_REGEN)),
            ("H11", "SEU biet truoc dap an, gon", "SEU biet truoc dap an", (VAR,)),
            ("H11b", "SEU so voi t-1, gon", "SEU so voi t-1", (VAR, VAR_REGEN)),
            ("H13", "SEU so voi t-1, gon", "w/o SEU", (HARD, HARD_REGEN))),
    "readout": (("H12", "DyG-MF", "DyG-MF, tat BR, doc bang K-means", (FIX, VAR, HARD)),),
    "birthdeath": (),
}


def _job(make, dataset, level, method, change, seed, config):
    graphs, truth = make(seed)
    if level:
        graphs = add_noise_edges(graphs, level, seed)
    ks = [len(np.unique(y[y >= 0])) for y in truth]
    model = StandardMF(seed=seed) if change is None else DyGMF(seed=seed, **{**config, **({"n_subsets": 10} if dataset == BIRTH else {}), **change})
    start = time.perf_counter()
    out = model.fit_predict(graphs, ks) if change is None else model.fit_predict(graphs, ks, truth)
    seconds = time.perf_counter() - start
    scores = pd.DataFrame([evaluate_clustering(y, p) for y, p in zip(truth, out["labels"])])
    row = {"Dataset": dataset, "Noise": level, "Method": method, "Seed": seed, "NMI": scores["NMI"].mean(), "NF1": scores["NF1"].mean(),
           "Recall": seu_recall(out["dynamic"], truth) if "dynamic" in out else np.nan, "Time_s": seconds}
    if dataset == BIRTH:
        print(method, seed, f"NMI {100 * row['NMI']:.1f} recall {row['Recall']:.2f} | {seconds:.0f}s | theo snapshot",
              *(100 * scores["NMI"]).round(1), flush=True)
    return row


def wide(table, metric, methods, datasets):
    """Khong dung unstack(sort=False): pandas tren Kaggle gan sai nhan hang va cot."""
    return table.pivot_table(index="Method", columns="Dataset", values=metric, dropna=False).reindex(index=list(methods), columns=list(datasets))


def check(table, claims):
    """Thang/thua theo tung seed; nhieu muc nhieu thi lay trung binh cac muc truoc."""
    mean = table.groupby(["Dataset", "Method", "Seed"], sort=False)["NMI"].mean().sort_index()
    rows = []
    for name, better, base, datasets in claims:
        for dataset in datasets:
            diff = mean[dataset, better] - mean[dataset, base]
            rows.append({"Gia thuyet": name, "Dataset": dataset, "Tot hon": better, "Doi chung": base, "Chenh NMI": 100 * diff.mean(),
                         "Thang": int((diff > 1e-9).sum()), "Thua": int((diff < -1e-9).sum())})
    result = pd.DataFrame(rows, columns=["Gia thuyet", "Dataset", "Tot hon", "Doi chung", "Chenh NMI", "Thang", "Thua"])
    return result, {name: bool((group["Thang"] >= MIN_WINS).all()) for name, group in result.groupby("Gia thuyet", sort=False)}


PARTS = {
    "syn": ((FIX, VAR, HARD, FIX_REGEN, VAR_REGEN, HARD_REGEN), (0.0,), SYN_METHODS, SYN_SEEDS),
    "readout": ((FIX, VAR, HARD), NOISE_LEVELS, READOUT_METHODS, READOUT_SEEDS),
    "birthdeath": ((BIRTH,), (0.0,), BIRTH_METHODS, BIRTH_SEEDS),
}


def run(part, config, results, n_jobs=None):
    from joblib import Parallel, delayed
    datasets, levels, methods, seeds = PARTS[part]
    jobs = [(DATASETS[d], d, level, m, change, s, config) for s in seeds for d in datasets for level in levels for m, change in methods.items()]
    table = pd.DataFrame(Parallel(n_jobs=n_jobs or os.cpu_count())(delayed(_job)(*job) for job in jobs))
    Path(results).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(results) / f"improve_{part}.csv", index=False)
    for metric in ("NMI", "Recall"):
        print(metric)
        print((wide(table, metric, methods, datasets) * 100).round(1).to_string())
    result, verdicts = check(table, CLAIMS[part])
    print(result.round(2).to_string(index=False))
    print({name: "DAT" if ok else "KHONG DAT" for name, ok in verdicts.items()}, flush=True)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=list(PARTS), action="append")
    args = parser.parse_args()
    locked = json.loads((ROOT / "results" / "config.json").read_text(encoding="utf-8"))
    for name in args.only or PARTS:
        run(name, locked, ROOT / "results")
