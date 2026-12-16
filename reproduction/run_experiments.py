"""
Chay lai cac thi nghiem DyG-MF.

    python reproduction/run_experiments.py --tune   # chinh r, beta, alpha tren seed validation, ghi results/config.json
    python reproduction/run_experiments.py          # dung config da khoa, chay tren seed test, ghi CSV va bao cao
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from reproduction.dataset import generate_syn_fix, generate_syn_var, load_birthdeath
from reproduction.dygmf import DyGMF
from reproduction.metrics import evaluate_clustering
from reproduction.models import StandardMF, on_connected, spectral_clustering
from reproduction.report import write_report

RESULTS = ROOT / "results"
VALIDATION_SEEDS = (100, 101, 102)
TEST_SEEDS = (0, 1, 2, 3, 4)
N_JOBS = min(os.cpu_count() or 1, 6)
DYNAMIC_FRAC = 0.16  # gia tri paper chon; dau tren cua khoang 16-20% la mot dong rieng trong bao cao
GRID = {"r": (8, 16, 32), "beta": (0.1, 1.0, 20.0, 100.0), "alpha": (0.1, 1.0, 10.0), "beta_other": (0.0, 0.1, 1.0, 20.0, 100.0)}
HARD = "SYN-FIX (gen_syn2)"
HARD_REGEN = "SYN-FIX (gen_syn2, sinh lai canh)"  # dung thiet lap SYN-FIX cua Tuan
BIRTH = "Birth-Death"
BIRTH_SUBSETS = 10

DATASETS = {
    "SYN-FIX": lambda s: generate_syn_fix(s, edges="keep"),
    "SYN-VAR": lambda s: generate_syn_var(s, edges="keep"),
    BIRTH: lambda s: load_birthdeath(),  # du lieu co dinh, seed chi doi khoi tao mo hinh
    HARD: lambda s: generate_syn_fix(s, "gen_syn2", edges="keep"),
    "SYN-FIX (sinh lai canh)": lambda s: generate_syn_fix(s),
    "SYN-VAR (sinh lai canh)": lambda s: generate_syn_var(s),
    HARD_REGEN: lambda s: generate_syn_fix(s, "gen_syn2"),
}
# Ten trong bao cao -> tham so khac voi cau hinh chinh.
METHODS = {
    "DyG-MF": {},
    "DyG-MF (mu=20%)": {"dynamic_frac": 0.20},
    "w/o TSMF": {"variant": "no_tsmf"},
    "w/o BR": {"variant": "no_br"},
    "w/o SEU": {"variant": "no_seu"},
    "SEU ngau nhien": {"variant": "random_seu"},
    "Eq. 14 chuan hoa": {"variant": "norm_seu"},
    "SEU so voi t-1": {"variant": "prev_seu"},
    "SEU biet truoc dap an": {"variant": "oracle_seu"},
    "BR tren toan bo C": {"br": "full"},
}


def params_for(config, dataset):
    """Tham so DyGMF cho mot dataset: gen_syn2 va Birth-Death dung beta rieng, Birth-Death chia 10 tap con."""
    params = {k: v for k, v in config.items() if k not in ("beta_hard", "beta_birth")}
    if dataset in (HARD, HARD_REGEN):
        return {**params, "beta": config["beta_hard"]}
    if dataset == BIRTH:
        return {**params, "beta": config["beta_birth"], "n_subsets": BIRTH_SUBSETS}
    return params


def parallel(function, jobs):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=N_JOBS)(delayed(function)(*job) for job in jobs)


def cluster_counts(truth):
    return [len(np.unique(y[y >= 0])) for y in truth]


def score_run(labels, truth, times=None, **info):
    """Mot dong cho moi snapshot."""
    times = times if times is not None else [np.nan] * len(labels)
    return [{**info, "Snapshot": t, **evaluate_clustering(y, p), "Time_s": s}
            for t, (y, p, s) in enumerate(zip(truth, labels, times))]


def seu_recall(dynamic, truth):
    """Ti le nut doi cum (ke ca landmark va nut moi co nhan) nam trong tap nut dong, trung binh tren cac buoc co nut doi cum."""
    hits = []
    for t in range(1, len(truth)):
        moved = np.where((truth[t] != truth[t - 1]) & (truth[t] >= 0))[0]
        if len(moved):
            hits.append(np.isin(moved, dynamic[t]).mean())
    return float(np.mean(hits))


def _validation_nmi(dataset, seed, params, snapshots=None):
    graphs, truth = DATASETS[dataset](seed)
    graphs, truth = graphs[:snapshots], truth[:snapshots]
    labels = DyGMF(seed=seed, **params).fit_predict(graphs, cluster_counts(truth))["labels"]
    return float(np.mean([evaluate_clustering(y, p)["NMI"] for y, p in zip(truth, labels)]))


def _grid_search(datasets, grid, snapshots=None):
    """NMI trung binh tren dataset va seed validation; hoa thi lay cau hinh dung truoc. Tra ve (cau hinh tot nhat, cac dong bang)."""
    jobs = [(d, s, p, snapshots) for p in grid for d in datasets for s in VALIDATION_SEEDS]
    scores = np.array(parallel(_validation_nmi, jobs)).reshape(len(grid), -1).mean(axis=1)
    rows = [{"Dataset": " + ".join(datasets), **p, "Validation_NMI": v} for p, v in zip(grid, scores)]
    return grid[int(np.argmax(scores))], rows


def tune():
    base = {"dynamic_frac": DYNAMIC_FRAC}
    main = ("SYN-FIX", "SYN-VAR")
    best, rows = _grid_search(main, [{"variant": "full", "r": r, "beta": b, **base} for r in GRID["r"] for b in GRID["beta"]])
    best, more = _grid_search(main, [{**best, "variant": "no_seu", "alpha": a} for a in GRID["alpha"]])
    rows += more
    config = {k: v for k, v in best.items() if k != "variant"}
    # gen_syn2: chi chon lai beta, tren ban w/o SEU de loi chon nut khong lan vao.
    hard, more = _grid_search((HARD,), [{**config, "variant": "no_seu", "beta": b} for b in GRID["beta_other"]])
    rows += more
    # Birth-Death chi co mot do thi: chon beta tren snapshot dau tien nhu Sec. 5.5 cua paper (chua dung den SEU).
    birth, more = _grid_search((BIRTH,), [{**config, "variant": "full", "n_subsets": BIRTH_SUBSETS, "beta": b} for b in GRID["beta_other"]], 1)
    rows += more
    config = {**config, "beta_hard": hard["beta"], "beta_birth": birth["beta"]}
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "tuning.csv", index=False)
    (RESULTS / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print("[KHOA] results/config.json:", config)


def _ablation_job(dataset, method, seed, config):
    graphs, truth = DATASETS[dataset](seed)
    out = DyGMF(seed=seed, **{**params_for(config, dataset), **METHODS[method]}).fit_predict(graphs, cluster_counts(truth), truth)
    rows = score_run(out["labels"], truth, out["times"], Dataset=dataset, Method=method, Seed=seed)
    return rows, {"Dataset": dataset, "Method": method, "Seed": seed, "Recall": seu_recall(out["dynamic"], truth)}


def experiment_1_and_3(config, datasets=None):
    """Reproduce theo snapshot va ablation: cung mot lan chay cho moi bien the. Thoi gian o day do khi chay song song, khong dung de so sanh."""
    done = parallel(_ablation_job, [(d, m, s, config) for d in (datasets or DATASETS) for m in METHODS for s in TEST_SEEDS])
    print("[exp1+3] xong", flush=True)
    return pd.DataFrame([r for rows, _ in done for r in rows]), pd.DataFrame([r for _, r in done])


def _baseline_job(dataset, seed):
    graphs, truth = DATASETS[dataset](seed)
    ks = cluster_counts(truth)
    mf = StandardMF(seed=seed).fit_predict(graphs, ks)
    spectral = [on_connected(lambda B, c: spectral_clustering(B, c, seed), A, k) for A, k in zip(graphs, ks)]
    return (score_run(mf["labels"], truth, mf["times"], Dataset=dataset, Method="MF thuong", Seed=seed)
            + score_run(spectral, truth, Dataset=dataset, Method="Spectral", Seed=seed))


def experiment_2():
    """Cac moc so sanh: MF thuong va spectral tung snapshot."""
    done = parallel(_baseline_job, [(d, s) for d in DATASETS for s in TEST_SEEDS])
    print("[exp2] xong cac moc so sanh", flush=True)
    return pd.DataFrame([r for rows in done for r in rows])


def experiment_scaling(config, sizes=(128, 512, 2048), T=3, repeats=3):
    """Thoi gian moi buoc theo N, trung vi cua cac lan do (khong tinh snapshot dau, vi buoc dau moi phuong phap deu cap nhat moi nut)."""
    rows = []
    config = params_for(config, "SYN-FIX")
    for n in sizes:
        graphs, truth = generate_syn_fix(0, n=n, T=T, edges="keep")
        ks = cluster_counts(truth)
        models = {"DyG-MF": DyGMF(seed=0, **config), "DyG-MF (s=8)": DyGMF(seed=0, n_subsets=8, **config),
                  "w/o TSMF": DyGMF(variant="no_tsmf", seed=0, **config),
                  "w/o SEU": DyGMF(variant="no_seu", seed=0, **config), "MF thuong": StandardMF(seed=0)}
        for method, model in models.items():
            runs = [model.fit_predict(graphs, ks) for _ in range(repeats)]
            out, times = runs[0], np.array([r["times"] for r in runs])
            rows.append({"N": n, "Method": method, "First_s": float(np.median(times[:, 0])), "Step_s": float(np.median(times[:, 1:].mean(axis=1))),
                         "NMI": float(np.mean([evaluate_clustering(y, p)["NMI"] for y, p in zip(truth, out["labels"])]))})
        print(f"[exp2] xong N={n}", flush=True)
    return pd.DataFrame(rows)


TSMF_SETUPS = {"TSMF": {}, "TSMF (s=8)": {"n_subsets": 8}, "MF toan ma tran": {"landmark_frac": 1.0}}


def _tsmf_job(dataset, method, seed, config):
    graphs, truth = DATASETS[dataset](seed)
    params = {**params_for(config, dataset), "beta": 0.0, "alpha": 0.0, "variant": "no_seu", **TSMF_SETUPS[method]}
    out = DyGMF(seed=seed, **params).fit_predict(graphs, cluster_counts(truth))
    return score_run(out["labels"], truth, out["times"], Dataset=dataset, Method=method, Seed=seed)


def experiment_tsmf_only(config):
    """
    TSMF so voi MF toan ma tran: cung ham muc tieu va cung cach giai, tat SEU, BR va lam muot, nen chi con khac buoc chia khoi.
    Thoi gian do rieng o H7 (hypotheses.py).
    """
    done = parallel(_tsmf_job, [(d, m, s, config) for d in DATASETS for m in TSMF_SETUPS for s in TEST_SEEDS])
    print("[exp2] xong TSMF rieng", flush=True)
    return pd.DataFrame([r for rows in done for r in rows])


SENSITIVITY = {"PMI window 1": {"window": 1},
               **{f"Eq. 14, nut dong {f:.0%}": {"dynamic_frac": f} for f in (0.16, 0.20, 0.25, 0.30)},
               **{f"SEU so voi t-1, nut dong {f:.0%}": {"variant": "prev_seu", "dynamic_frac": f} for f in (0.10, 0.13, 0.16, 0.20)}}


def _sensitivity_job(dataset, label, seed, config):
    graphs, truth = DATASETS[dataset](seed)
    out = DyGMF(seed=seed, **{**params_for(config, dataset), **SENSITIVITY[label]}).fit_predict(graphs, cluster_counts(truth))
    scores = [evaluate_clustering(y, p) for y, p in zip(truth, out["labels"])]
    return {"Dataset": dataset, "Setting": label, "Seed": seed, "NMI": np.mean([x["NMI"] for x in scores]),
            "NF1": np.mean([x["NF1"] for x in scores]), "Recall": seu_recall(out["dynamic"], truth)}


def experiment_sensitivity(config):
    """Do nhay, KHONG dung de chon cau hinh: ti le nut dong, cua so t+1 cua SEU, cua so PMI."""
    rows = parallel(_sensitivity_job, [(d, l, s, config) for d in ("SYN-FIX", "SYN-VAR", BIRTH) for l in SENSITIVITY for s in TEST_SEEDS])
    print("[exp3] xong do nhay", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="chinh tham so tren seed validation roi dung")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.tune:
        return tune()

    config = json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
    print("Cau hinh da khoa:", config)
    ours, recall = experiment_1_and_3(config)
    baselines = experiment_2()
    main_method = ours["Method"] == "DyG-MF"
    ours[main_method].to_csv(RESULTS / "exp1_reproduce.csv", index=False)
    baselines.to_csv(RESULTS / "exp2_mf_comparison.csv", index=False)
    ours.to_csv(RESULTS / "exp3_ablation_seu.csv", index=False)
    recall.to_csv(RESULTS / "exp3_seu_recall.csv", index=False)
    experiment_scaling(config).to_csv(RESULTS / "exp2_scaling.csv", index=False)
    experiment_sensitivity(config).to_csv(RESULTS / "exp3_sensitivity.csv", index=False)
    experiment_tsmf_only(config).to_csv(RESULTS / "exp2_tsmf_only.csv", index=False)
    write_report(RESULTS)
    print("[HOAN TAT] results/summary_report.md")


if __name__ == "__main__":
    main()
