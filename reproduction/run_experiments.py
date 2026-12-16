"""
Chay lai cac thi nghiem DyG-MF.

    python reproduction/run_experiments.py --tune   # chinh r, beta, alpha tren seed validation, ghi results/config.json
    python reproduction/run_experiments.py --followup  # chi chay so sanh TSMF rieng va SEU so voi t-1, roi ghi lai bao cao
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

from reproduction.dataset import generate_syn_fix, generate_syn_var, keep_static_edges
from reproduction.dygmf import DyGMF
from reproduction.metrics import evaluate_clustering
from reproduction.models import StandardMF, spectral_clustering
from reproduction.report import write_report

RESULTS = ROOT / "results"
VALIDATION_SEEDS = (100, 101, 102)
TEST_SEEDS = (0, 1, 2, 3, 4)
GRID = {"r": (8, 16, 32), "beta": (0.1, 1.0, 20.0, 100.0), "alpha": (0.1, 1.0, 10.0)}

DATASETS = {
    "SYN-FIX": lambda s: generate_syn_fix(s),
    "SYN-VAR": lambda s: generate_syn_var(s),
    "SYN-FIX (gen_syn2)": lambda s: generate_syn_fix(s, "gen_syn2"),
}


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

    data = {(name, s): DATASETS[name](s) for name in ("SYN-FIX", "SYN-VAR") for s in VALIDATION_SEEDS}

    def mean_nmi(variant, params):
        scores = []
        for (_, s), (graphs, truth) in data.items():
            labels = DyGMF(variant=variant, seed=s, **params).fit_predict(graphs, cluster_counts(truth))["labels"]
            scores.append(np.mean([evaluate_clustering(y, p)["NMI"] for y, p in zip(truth, labels)]))
        return float(np.mean(scores))

    grid = [("full", {"r": r, "beta": b}) for r in GRID["r"] for b in GRID["beta"]]
    scores = Parallel(n_jobs=6)(delayed(mean_nmi)(*g) for g in grid)
    best = grid[int(np.argmax(scores))][1]
    grid_alpha = [("no_seu", {**best, "alpha": a}) for a in GRID["alpha"]]
    scores_alpha = Parallel(n_jobs=3)(delayed(mean_nmi)(*g) for g in grid_alpha)
    config = grid_alpha[int(np.argmax(scores_alpha))][1]

    rows = [{"Variant": v, **p, "Validation_NMI": s} for (v, p), s in zip(grid + grid_alpha, scores + scores_alpha)]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "tuning.csv", index=False)
    (RESULTS / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print("[KHOA] results/config.json:", config)


def experiment_1_and_3(config):
    """Reproduce theo snapshot va ablation: cung mot lan chay cho moi bien the."""
    rows, recall = [], []
    names = {"full": "DyG-MF", "no_tsmf": "w/o TSMF", "no_br": "w/o BR", "no_seu": "w/o SEU",
             "random_seu": "SEU ngau nhien", "oracle_seu": "SEU biet truoc dap an"}
    for dataset, make in DATASETS.items():
        for seed in TEST_SEEDS:
            graphs, truth = make(seed)
            ks = cluster_counts(truth)
            for variant, method in names.items():
                out = DyGMF(variant=variant, seed=seed, **config).fit_predict(graphs, ks, truth)
                rows += score_run(out["labels"], truth, out["times"], Dataset=dataset, Method=method, Seed=seed)
                if variant in ("full", "random_seu"):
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


def experiment_scaling(config, sizes=(128, 512, 2048), T=3):
    """Thoi gian moi buoc theo N (khong tinh snapshot dau, vi buoc dau moi phuong phap deu cap nhat moi nut)."""
    rows = []
    for n in sizes:
        graphs, truth = generate_syn_fix(0, n=n, T=T)
        ks = cluster_counts(truth)
        models = {"DyG-MF": DyGMF(seed=0, **config), "DyG-MF (s=8)": DyGMF(seed=0, n_subsets=8, **config),
                  "w/o TSMF": DyGMF(variant="no_tsmf", seed=0, **config),
                  "w/o SEU": DyGMF(variant="no_seu", seed=0, **config), "MF thuong": StandardMF(seed=0)}
        for method, model in models.items():
            out = model.fit_predict(graphs, ks)
            rows.append({"N": n, "Method": method, "First_s": out["times"][0], "Step_s": float(np.mean(out["times"][1:])),
                         "NMI": float(np.mean([evaluate_clustering(y, p)["NMI"] for y, p in zip(truth, out["labels"])]))})
        print(f"[exp2] xong N={n}", flush=True)
    return pd.DataFrame(rows)


def experiment_tsmf_only(config, sizes=(128, 512, 2048)):
    """
    TSMF so voi MF toan ma tran: cung ham muc tieu va cung cach giai, tat SEU, BR va lam muot, nen chi con khac buoc chia khoi.
    Tra ve (chat luong tren seed test, thoi gian theo N).
    """
    plain = {**config, "beta": 0.0, "alpha": 0.0, "variant": "no_seu"}
    setups = {"TSMF": {}, "TSMF (s=8)": {"n_subsets": 8}, "MF toan ma tran": {"landmark_frac": 1.0}}
    rows, timing = [], []
    for dataset, make in DATASETS.items():
        for seed in TEST_SEEDS:
            graphs, truth = make(seed)
            for method, extra in setups.items():
                out = DyGMF(seed=seed, **plain, **extra).fit_predict(graphs, cluster_counts(truth))
                rows += score_run(out["labels"], truth, out["times"], Dataset=dataset, Method=method, Seed=seed)
    for n in sizes:
        graphs, truth = generate_syn_fix(0, n=n, T=3)
        for method, extra in setups.items():
            out = DyGMF(seed=0, **plain, **extra).fit_predict(graphs, cluster_counts(truth))
            timing.append({"N": n, "Method": method, "Step_s": float(np.mean(out["times"][1:])),
                           "NMI": float(np.mean([evaluate_clustering(y, p)["NMI"] for y, p in zip(truth, out["labels"])]))})
    print("[exp2] xong TSMF rieng", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(timing)


def experiment_prev_seu(config):
    """Ablation SEU: bien the cua nhom, chon nut dong bang do dich tam cum so voi t-1 (khong phai Eq. 14)."""
    rows, recall = [], []
    for dataset, make in DATASETS.items():
        for seed in TEST_SEEDS:
            graphs, truth = make(seed)
            out = DyGMF(variant="prev_seu", seed=seed, **config).fit_predict(graphs, cluster_counts(truth))
            rows += score_run(out["labels"], truth, out["times"], Dataset=dataset, Method="SEU so voi t-1", Seed=seed)
            recall.append({"Dataset": dataset, "Method": "SEU so voi t-1", "Seed": seed, "Recall": seu_recall(out["dynamic"], truth)})
    print("[exp3] xong SEU so voi t-1", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(recall)


def followup(config):
    quality, timing = experiment_tsmf_only(config)
    quality.to_csv(RESULTS / "exp2_tsmf_only.csv", index=False)
    timing.to_csv(RESULTS / "exp2_tsmf_only_scaling.csv", index=False)
    rows, recall = experiment_prev_seu(config)
    rows.to_csv(RESULTS / "exp3_prev_seu.csv", index=False)
    recall.to_csv(RESULTS / "exp3_prev_seu_recall.csv", index=False)


def experiment_sensitivity(config):
    """
    Do nhay, KHONG dung de chon cau hinh: ti le nut dong, cua so PMI, va cach sinh canh.
    Bien the 'giu canh' duoc them SAU khi thay SEU kem tren validation, nen chi de giai thich.
    """
    settings = [("Mac dinh", {}, False)]
    settings += [(f"Nut dong {int(f * 100)}%", {"dynamic_frac": f}, False) for f in (0.3, 0.5)]
    settings += [("PMI window 1", {"window": 1}, False), ("Giu canh cua nut khong doi cum", {}, True)]
    rows = []
    for dataset in ("SYN-FIX", "SYN-VAR"):
        for label, extra, keep in settings:
            for seed in TEST_SEEDS:
                graphs, truth = DATASETS[dataset](seed)
                graphs = keep_static_edges(graphs, truth) if keep else graphs
                out = DyGMF(seed=seed, **config, **extra).fit_predict(graphs, cluster_counts(truth))
                scores = [evaluate_clustering(y, p) for y, p in zip(truth, out["labels"])]
                rows.append({"Dataset": dataset, "Setting": label, "Seed": seed, "NMI": np.mean([s["NMI"] for s in scores]),
                             "NF1": np.mean([s["NF1"] for s in scores]), "Recall": seu_recall(out["dynamic"], truth)})
    print("[exp3] xong do nhay", flush=True)
    return pd.DataFrame(rows)


def experiment_beta(config, betas=(0.0, 1.0, 20.0, 100.0)):
    """Chan doan tren seed VALIDATION: beta anh huong the nao khi du lieu nhieu hon. Khong dung de doi cau hinh da khoa."""
    rows = []
    for dataset in ("SYN-FIX", "SYN-FIX (gen_syn2)"):
        for beta in betas:
            for seed in VALIDATION_SEEDS:
                graphs, truth = DATASETS[dataset](seed)
                out = DyGMF(variant="no_seu", seed=seed, **{**config, "beta": beta}).fit_predict(graphs, cluster_counts(truth))
                nmi = [evaluate_clustering(y, p)["NMI"] for y, p in zip(truth, out["labels"])]
                rows.append({"Dataset": dataset, "beta": beta, "Seed": seed, "NMI_first": nmi[0], "NMI": np.mean(nmi)})
    print("[chan doan] xong beta", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="chinh tham so tren seed validation roi dung")
    parser.add_argument("--followup", action="store_true", help="chi chay cac thi nghiem bo sung roi ghi lai bao cao")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.tune:
        return tune()

    config = json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
    print("Cau hinh da khoa:", config)
    if args.followup:
        followup(config)
        return write_report(RESULTS)
    ours, recall = experiment_1_and_3(config)
    baselines = experiment_2()
    main_method = ours["Method"] == "DyG-MF"
    ours[main_method].to_csv(RESULTS / "exp1_reproduce.csv", index=False)
    baselines.to_csv(RESULTS / "exp2_mf_comparison.csv", index=False)
    ours.to_csv(RESULTS / "exp3_ablation_seu.csv", index=False)
    recall.to_csv(RESULTS / "exp3_seu_recall.csv", index=False)
    experiment_scaling(config).to_csv(RESULTS / "exp2_scaling.csv", index=False)
    experiment_sensitivity(config).to_csv(RESULTS / "exp3_sensitivity.csv", index=False)
    experiment_beta(config).to_csv(RESULTS / "diagnostic_beta.csv", index=False)
    followup(config)
    write_report(RESULTS)
    print("[HOAN TAT] results/summary_report.md")


if __name__ == "__main__":
    main()
