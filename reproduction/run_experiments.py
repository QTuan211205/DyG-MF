"""
Chay lai cac thi nghiem DyG-MF.

    python reproduction/run_experiments.py --tune   # chon r tren seed validation (tune.py), ghi results/config.json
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

from reproduction import runlog
from reproduction.dataset import generate_syn_fix, generate_syn_var, load_birthdeath
from reproduction.dygmf import DyGMF
from reproduction.metrics import evaluate_clustering, seu_recall
from reproduction.models import StandardMF, on_connected, spectral_clustering
from reproduction.report import write_report
from reproduction.tune import tune

RESULTS = ROOT / "results"
TEST_SEEDS = (0, 1, 2, 3, 4)
N_JOBS = min(os.cpu_count() or 1, 6)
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
# Nguon va cach sinh/cat tung bo, ghi vao results/runs.csv. Doi DATASETS thi doi ca o day.
KEEP, REGEN = "giu canh cua nut khong doi cum", "sinh lai moi canh o moi snapshot"
NEWMAN, GEN_SYN2 = "tu sinh, Appendix C", "tu sinh, theo gen_syn2.m"
DATA_NOTES = {
    "SYN-FIX": (NEWMAN, KEEP), "SYN-VAR": (NEWMAN, KEEP), HARD: (GEN_SYN2, KEEP),
    "SYN-FIX (sinh lai canh)": (NEWMAN, REGEN), "SYN-VAR (sinh lai canh)": (NEWMAN, REGEN), HARD_REGEN: (GEN_SYN2, REGEN),
    BIRTH: ("mau cat tu ban 100K cua tac gia", None),  # cach cat doc tu file di kem mau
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
    """Tham so DyGMF cho mot dataset: moi bo dung chung cau hinh, rieng Birth-Death chia 10 tap con."""
    return {**config, "n_subsets": BIRTH_SUBSETS} if dataset == BIRTH else dict(config)


def model_for(config, dataset, method, seed=0):
    return DyGMF(seed=seed, **{**params_for(config, dataset), **METHODS[method]})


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


def _ablation_job(dataset, method, seed, config):
    graphs, truth = DATASETS[dataset](seed)
    out = model_for(config, dataset, method, seed).fit_predict(graphs, cluster_counts(truth), truth)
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


def log_run(config, ours, baselines, version=None, note="", path=runlog.RUNS):
    """Ghi lan chay vao results/runs.csv: version, du lieu, tham so va diem cua tung dataset x phuong phap."""
    where = runlog.environment()
    rows = []
    for dataset in dict.fromkeys(ours["Dataset"]):
        seeds = (0,) if dataset == BIRTH else TEST_SEEDS
        source, split = DATA_NOTES[dataset]
        data = runlog.describe_data([DATASETS[dataset](s) for s in seeds], dataset, source, split or runlog.birthdeath_split(),
                                    "co dinh" if dataset == BIRTH else " ".join(map(str, seeds)))
        for table, described in ((ours, True), (baselines, False)):
            for method, group in table[table["Dataset"] == dataset].groupby("Method", sort=False):
                model = runlog.describe_model(model_for(config, dataset, method)) if described else {"Variant": "moc so sanh"}
                rows.append({"Version": version or where["Commit"], **where, **data, "Method": method, **model,
                             **runlog.summarize(group), "Note": note})
    runlog.append(rows, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="chon r tren seed validation roi dung")
    parser.add_argument("--version", help="ten version ghi vao results/runs.csv (mac dinh: commit hien tai)")
    parser.add_argument("--note", default="", help="ghi chu cho lan chay nay")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.tune:
        return tune({name: DATASETS[name] for name in ("SYN-FIX", "SYN-VAR", HARD)}, RESULTS, N_JOBS)

    config = json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
    print("Cau hinh da khoa:", config)
    ours, recall = experiment_1_and_3(config)
    baselines = experiment_2()
    main_method = ours["Method"] == "DyG-MF"
    ours[main_method].to_csv(RESULTS / "exp1_reproduce.csv", index=False)
    baselines.to_csv(RESULTS / "exp2_mf_comparison.csv", index=False)
    ours.to_csv(RESULTS / "exp3_ablation_seu.csv", index=False)
    recall.to_csv(RESULTS / "exp3_seu_recall.csv", index=False)
    log_run(config, ours, baselines, args.version, args.note)
    experiment_scaling(config).to_csv(RESULTS / "exp2_scaling.csv", index=False)
    experiment_sensitivity(config).to_csv(RESULTS / "exp3_sensitivity.csv", index=False)
    experiment_tsmf_only(config).to_csv(RESULTS / "exp2_tsmf_only.csv", index=False)
    write_report(RESULTS)
    print("[HOAN TAT] results/summary_report.md, da ghi them vao results/runs.csv")


if __name__ == "__main__":
    main()
