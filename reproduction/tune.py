"""
Chon r tren seed validation. beta va cach tinh BR lay theo paper, khong chon (docs/superpowers/plans/2026-12-17-close-gap-to-paper.md, buoc 1).

Quy tac chot truoc khi chay: lay r co NMI trung binh cua DyG-MF tren SYN-FIX + SYN-VAR cao nhat, chenh duoi 0.5 diem thi lay r nho hon.
Sua sau khi xem ket qua validation (chua chay seed test): chi nhan r nho hon so landmark cua moi bo SYN. Khi r xap xi so landmark, w/o SEU tren
gen_syn2 rot tu 84.8 xuong 62.5. Quy tac goc chon r = 64, quy tac moi chon r = 32.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from reproduction.dygmf import DyGMF
from reproduction.metrics import evaluate_clustering

VALIDATION_SEEDS = (100, 101, 102)
MAIN = ("SYN-FIX", "SYN-VAR")
R_GRID = (32, 64, 128)
MARGIN = 0.005
N_LANDMARKS = 64  # 50% cua 128 nut, bo SYN nho nhat
# beta = 20 va mu = 16% nhu paper; BR tren C^i nhu Theorem 2-3. Paper khong ghi alpha: giu gia tri da chon truoc do.
BASE = {"beta": 20.0, "alpha": 0.1, "dynamic_frac": 0.16, "br": "subset_c"}
METHODS = {"DyG-MF": "full", "w/o SEU": "no_seu"}
# Chi de bao cao anh huong cua viec doi beta va BR, khong dung de chon.
BR_SETUPS = {"cu: beta 0.1, BR tren P": {"beta": 0.1, "br": "subset"}, "beta 20, BR tren P": {"br": "subset"}, "tat BR": {"beta": 0.0}}


def pick_r(table):
    """r nho nhat co NMI kem muc cao nhat duoi MARGIN, trong cac r nho hon so landmark."""
    chosen = table[(table["Setup"] == "chon r") & (table["Method"] == "DyG-MF") & table["Dataset"].isin(MAIN) & (table["r"] < N_LANDMARKS)]
    mean = chosen.groupby("r")["NMI"].mean()
    return int(mean.index[mean > mean.max() - MARGIN].min())


def _job(make, dataset, setup, method, seed, params):
    graphs, truth = make(seed)
    start = time.perf_counter()
    labels = DyGMF(seed=seed, variant=METHODS[method], **params).fit_predict(graphs, [len(np.unique(y)) for y in truth])["labels"]
    seconds = time.perf_counter() - start
    scores = pd.DataFrame([evaluate_clustering(y, p) for y, p in zip(truth, labels)]).mean()
    return {"Dataset": dataset, "Setup": setup, "Method": method, "r": params["r"], "beta": params["beta"], "br": params["br"], "Seed": seed,
            "NMI": scores["NMI"], "NF1": scores["NF1"], "Time_s": seconds}


def tune(datasets, results, n_jobs=None):
    """datasets: {ten: ham seed -> (graphs, truth)}, can co MAIN. Ghi tuning.csv va config.json vao results."""
    from joblib import Parallel, delayed
    setups = [("chon r", {**BASE, "r": r}) for r in R_GRID] + [(name, {**BASE, "r": R_GRID[0], **change}) for name, change in BR_SETUPS.items()]
    jobs = [(make, name, setup, method, seed, params) for name, make in datasets.items() for setup, params in setups
            for method in METHODS for seed in VALIDATION_SEEDS]
    table = pd.DataFrame(Parallel(n_jobs=n_jobs or os.cpu_count())(delayed(_job)(*job) for job in jobs))
    config = {"r": pick_r(table), **BASE}
    Path(results).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(results) / "tuning.csv", index=False)
    (Path(results) / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    print((table.groupby(["Setup", "r", "Method", "Dataset"], sort=False)["NMI"].mean().unstack() * 100).round(2).to_string())
    print("[KHOA] config.json:", config, flush=True)
    return config
