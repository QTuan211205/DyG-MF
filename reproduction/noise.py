"""
Them canh nhieu (paper Sec. 5.3, Fig. 6) de kiem tra tac dung cua BR.

    python reproduction/noise.py    # seed 300-309, dung results/config.json, ghi results/noise.csv

H8, chot truoc khi chay: lay NMI trung binh o muc nhieu 20, 25, 30% cho tung seed. Dat khi DyG-MF thang w/o BR it nhat 9/10 seed
tren ca SYN-FIX va SYN-VAR. Cap bo SEU va bo gen_syn2 chi bao cao them.
"""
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
    """Moi snapshot them round(fraction * so canh) canh ngau nhien vao cac cap chua noi. Cung seed thi muc cao chua toan bo canh cua muc thap."""
    out = []
    for t, A in enumerate(graphs):
        u, v = np.where(np.triu(A == 0, 1))
        pick = np.random.default_rng([seed, t]).permutation(len(u))[:round(fraction * np.count_nonzero(A) / 2)]
        B = A.copy()
        B[u[pick], v[pick]] = B[v[pick], u[pick]] = 1.0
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
    """So co BR voi khong BR o muc nhieu cao, theo tung seed; hoa khong tinh la thang."""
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
