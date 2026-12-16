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
    os.environ.setdefault(_name, "8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from reproduction.dataset import generate_syn_fix, generate_syn_var
from reproduction.dygmf import DyGMF
from reproduction.metrics import evaluate_clustering
from reproduction.models import StandardMF, spectral_clustering
from reproduction.report import write_report

RESULTS = ROOT / "results"
VALIDATION_SEEDS = (100, 101, 102)
TEST_SEEDS = (0, 1, 2, 3, 4)
DYNAMIC_FRAC = 0.20  # dau tren cua khoang 16-20% trong paper; du cho cho nut doi cum o t va t+1 cua SYN-FIX (H2)
GRID = {"r": (8, 16, 32), "beta": (0.1, 1.0, 20.0, 100.0), "alpha": (0.1, 1.0, 10.0), "beta_hard": (0.0, 0.1, 1.0, 20.0, 100.0)}
HARD = "SYN-FIX (gen_syn2)"

DATASETS = {
    "SYN-FIX": lambda s: generate_syn_fix(s, edges="keep"),
    "SYN-VAR": lambda s: generate_syn_var(s, edges="keep"),
    HARD: lambda s: generate_syn_fix(s, "gen_syn2", edges="keep"),
    "SYN-FIX (sinh lai canh)": lambda s: generate_syn_fix(s),
    "SYN-VAR (sinh lai canh)": lambda s: generate_syn_var(s),
}


def params_for(config, dataset):
    """Tham so DyGMF cho mot dataset: muc kho (gen_syn2) dung beta rieng."""
    params = {k: v for k, v in config.items() if k != "beta_hard"}
    return {**params, "beta": config["beta_hard"]} if dataset == HARD else params


def cluster_counts(truth):
    return [len(np.unique(y)) for y in truth]


def score_run(labels, truth, times=None, **info):
    """Mot dong cho moi snapshot."""
    times = times if times is not None else [np.nan] * len(labels)
    return [{**info, "Snapshot": t, **evaluate_clustering(y, p), "Time_s": s}
            for t, (y, p, s) in enumerate(zip(truth, labels, times))]


def seu_recall(dynamic, truth):
    """Ti le nut doi cum (ke ca landmark) nam trong tap nut dong, trung binh tren cac buoc co nut doi cum."""
    hits = []
    for t in range(1, len(truth)):
        moved = np.where(truth[t] != truth[t - 1])[0]
        if len(moved):
            hits.append(np.isin(moved, dynamic[t]).mean())
    return float(np.mean(hits))


def tune():
    from joblib import Parallel, delayed

    data = {(name, s): DATASETS[name](s) for name in ("SYN-FIX", "SYN-VAR", HARD) for s in VALIDATION_SEEDS}

    def mean_nmi(variant, params, names=("SYN-FIX", "SYN-VAR")):
        scores = []
        for (name, s), (graphs, truth) in data.items():
            if name not in names:
                continue
            labels = DyGMF(variant=variant, seed=s, **params).fit_predict(graphs, cluster_counts(truth))["labels"]
            scores.append(np.mean([evaluate_clustering(y, p)["NMI"] for y, p in zip(truth, labels)]))
        return float(np.mean(scores))

    grid = [("full", {"r": r, "beta": b, "dynamic_frac": DYNAMIC_FRAC}) for r in GRID["r"] for b in GRID["beta"]]
    scores = Parallel(n_jobs=6)(delayed(mean_nmi)(*g) for g in grid)
    best = grid[int(np.argmax(scores))][1]
    grid_alpha = [("no_seu", {**best, "alpha": a}) for a in GRID["alpha"]]
    scores_alpha = Parallel(n_jobs=3)(delayed(mean_nmi)(*g) for g in grid_alpha)
    config = grid_alpha[int(np.argmax(scores_alpha))][1]
    # Muc kho: chi chon lai beta, tren ban w/o SEU de loi chon nut khong lan vao; hoa thi lay beta nho hon.
    grid_hard = [("no_seu", {**config, "beta": b}, (HARD,)) for b in GRID["beta_hard"]]
    scores_hard = Parallel(n_jobs=5)(delayed(mean_nmi)(*g) for g in grid_hard)
    config = {**config, "beta_hard": GRID["beta_hard"][int(np.argmax(scores_hard))]}

    rows = [{"Dataset": "SYN-FIX + SYN-VAR", "Variant": v, **p, "Validation_NMI": s} for (v, p), s in zip(grid + grid_alpha, scores + scores_alpha)]
    rows += [{"Dataset": HARD, "Variant": v, **p, "Validation_NMI": s} for (v, p, _), s in zip(grid_hard, scores_hard)]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "tuning.csv", index=False)
    (RESULTS / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print("[KHOA] results/config.json:", config)


def experiment_1_and_3(config):
    """Reproduce theo snapshot va ablation: cung mot lan chay cho moi bien the."""
    rows, recall = [], []
    names = {"full": "DyG-MF", "no_tsmf": "w/o TSMF", "no_br": "w/o BR", "no_seu": "w/o SEU",
             "random_seu": "SEU ngau nhien", "prev_seu": "SEU so voi t-1", "oracle_seu": "SEU biet truoc dap an"}
    for dataset, make in DATASETS.items():
        for seed in TEST_SEEDS:
            graphs, truth = make(seed)
            ks = cluster_counts(truth)
            for variant, method in names.items():
                out = DyGMF(variant=variant, seed=seed, **params_for(config, dataset)).fit_predict(graphs, ks, truth)
                rows += score_run(out["labels"], truth, out["times"], Dataset=dataset, Method=method, Seed=seed)
                if variant in ("full", "random_seu", "prev_seu"):
                    recall.append({"Dataset": dataset, "Method": method, "Seed": seed, "Recall": seu_recall(out["dynamic"], truth)})
        print(f"[exp1+3] xong {dataset}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(recall)


def experiment_2():
    """Cac moc so sanh: MF thuong va spectral tung snapshot."""
    rows = []
    for dataset, make in DATASETS.items():
        for seed in TEST_SEEDS:
            graphs, truth = make(seed)
            ks = cluster_counts(truth)
            mf = StandardMF(seed=seed).fit_predict(graphs, ks)
            rows += score_run(mf["labels"], truth, mf["times"], Dataset=dataset, Method="MF thuong", Seed=seed)
            rows += score_run([spectral_clustering(A, k, seed) for A, k in zip(graphs, ks)], truth,
                              Dataset=dataset, Method="Spectral", Seed=seed)
    print("[exp2] xong cac moc so sanh", flush=True)
    return pd.DataFrame(rows)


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


def experiment_tsmf_only(config):
    """
    TSMF so voi MF toan ma tran: cung ham muc tieu va cung cach giai, tat SEU, BR va lam muot, nen chi con khac buoc chia khoi.
    Thoi gian do rieng o H7 (hypotheses.py).
    """
    plain = {**params_for(config, "SYN-FIX"), "beta": 0.0, "alpha": 0.0, "variant": "no_seu"}
    setups = {"TSMF": {}, "TSMF (s=8)": {"n_subsets": 8}, "MF toan ma tran": {"landmark_frac": 1.0}}
    rows = []
    for dataset, make in DATASETS.items():
        for seed in TEST_SEEDS:
            graphs, truth = make(seed)
            for method, extra in setups.items():
                out = DyGMF(seed=seed, **plain, **extra).fit_predict(graphs, cluster_counts(truth))
                rows += score_run(out["labels"], truth, out["times"], Dataset=dataset, Method=method, Seed=seed)
    print("[exp2] xong TSMF rieng", flush=True)
    return pd.DataFrame(rows)


def experiment_sensitivity(config):
    """Do nhay, KHONG dung de chon cau hinh: ti le nut dong, cua so t+1 cua SEU, cua so PMI."""
    settings = [("Mac dinh", {}), ("PMI window 1", {"window": 1})]
    settings += [(f"Nut dong {f:.0%}", {"dynamic_frac": f}) for f in (0.16, 0.25, 0.30)]
    settings += [(f"SEU so voi t-1, nut dong {f:.0%}", {"variant": "prev_seu", "dynamic_frac": f}) for f in (0.10, 0.13, 0.16)]
    rows = []
    for dataset in ("SYN-FIX", "SYN-VAR"):
        for label, extra in settings:
            for seed in TEST_SEEDS:
                graphs, truth = DATASETS[dataset](seed)
                out = DyGMF(seed=seed, **{**params_for(config, dataset), **extra}).fit_predict(graphs, cluster_counts(truth))
                scores = [evaluate_clustering(y, p) for y, p in zip(truth, out["labels"])]
                rows.append({"Dataset": dataset, "Setting": label, "Seed": seed, "NMI": np.mean([s["NMI"] for s in scores]),
                             "NF1": np.mean([s["NF1"] for s in scores]), "Recall": seu_recall(out["dynamic"], truth)})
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
