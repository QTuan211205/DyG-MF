"""
Kiem chung cac gia thuyet H1-H7, nguong chot truoc trong docs/superpowers/plans/2026-12-16-hypothesis-validation.md.

    python reproduction/hypotheses.py                               # chay het
    python reproduction/hypotheses.py --only seu|beta|speed|report  # chay tung phan
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from reproduction.dataset import generate_syn_fix, generate_syn_var, internal_external_degree
from reproduction.dygmf import DyGMF
from reproduction.landmarks import select_landmarks
from reproduction.metrics import evaluate_clustering
from reproduction.models import compute_ppmi, spectral_clustering

OUT = ROOT / "results" / "hypotheses"
TUNE_SEEDS = (100, 101, 102)
CONFIRM_SEEDS = tuple(range(200, 210))
MIN_WINS = 9
BETAS = (0.0, 0.1, 1.0, 20.0, 100.0)
SYMMETRIC, PAST = "t-1,t,t+1", "t-1,t"
WINDOWS = {SYMMETRIC: (-1, 0, 1), PAST: (-1, 0)}


def load_config():
    """Cau hinh da khoa luc kiem chung; khong doc results/config.json de ket qua chay lai khong doi theo cau hinh moi."""
    return {"r": 32, "beta": 100.0, "alpha": 10.0, "br": "full"}


def needed(truth, t):
    """So nut doi cum o buoc t hoac t+1: cac nut ma cua so t-1, t, t+1 cua Eq. 14 deu cham diem cao."""
    moved = truth[t] != truth[t - 1]
    if t + 1 < len(truth):
        moved = moved | (truth[t + 1] != truth[t])
    return int(moved.sum())


def step_recall(dynamic, truth):
    """Recall tung buoc; bo cac buoc khong co nut doi cum."""
    rows = []
    for t in range(1, len(truth)):
        moved = np.where(truth[t] != truth[t - 1])[0]
        if len(moved):
            rows.append({"t": t, "need": needed(truth, t), "budget": len(dynamic[t]), "recall": float(np.isin(moved, dynamic[t]).mean())})
    return rows


def wins(df, better, worse, metric="NMI"):
    """So seed ma `better` > `worse` (hoa khong tinh). `better`, `worse` la dict cot -> gia tri."""
    pick = lambda cond: df[np.logical_and.reduce([df[c] == v for c, v in cond.items()])].set_index("Seed")[metric]
    a, b = pick(better), pick(worse)
    if not (a.index.is_unique and b.index.is_unique and set(a.index) == set(b.index) and len(a)):
        raise ValueError("hai nhom phai co cung tap seed, moi seed mot dong")
    return int((a > b.loc[a.index]).sum())


def make_data(dataset, seed, edges, level="newman", moves=1):
    if dataset == "SYN-FIX":
        return generate_syn_fix(seed, level, edges=edges, moves=moves)
    return generate_syn_var(seed, level=level, edges=edges)


def evaluate(graphs, truth, seed, **params):
    out = DyGMF(seed=seed, **params).fit_predict(graphs, [len(np.unique(y)) for y in truth], truth)
    nmi = [evaluate_clustering(y, p)["NMI"] for y, p in zip(truth, out["labels"])]
    return {"NMI": float(np.mean(nmi)), "NMI_first": nmi[0]}, step_recall(out["dynamic"], truth)


def parallel(function, jobs):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=8)(delayed(function)(*job) for job in jobs)


# ---------------------------------------------------------------- H1-H4

def seu_settings():
    """(dataset, moves, edges, mu, window, structure), khong trung."""
    both = ("SYN-FIX", "SYN-VAR")
    grid = [(d, 1, e, mu, SYMMETRIC, True) for d in both for e in ("regen", "keep") for mu in (0.16, 0.20)]
    grid += [(d, 1, "keep", mu, SYMMETRIC, True) for d in both for mu in (0.16, 0.18, 0.1875, 0.20, 0.23, 0.25, 0.30)]
    grid += [("SYN-FIX", 2, "keep", mu, SYMMETRIC, True) for mu in (0.20, 0.30, 0.375, 0.45)]
    grid += [(d, 1, e, 0.16, w, s) for d in both for e in ("regen", "keep") for w in WINDOWS for s in (True, False)]
    return list(dict.fromkeys(grid))


def _seu_job(dataset, moves, edges, mu, window, structure, seed, config):
    graphs, truth = make_data(dataset, seed, edges, moves=moves)
    score, steps = evaluate(graphs, truth, seed, **config, dynamic_frac=mu, seu_window=WINDOWS[window], seu_structure=structure)
    key = {"Dataset": dataset, "Moves": moves, "Edges": edges, "mu": mu, "Window": window, "Structure": structure, "Seed": seed}
    degree = np.mean([internal_external_degree(A, y) for A, y in zip(graphs, truth)], axis=0)
    spectral = np.mean([evaluate_clustering(y, spectral_clustering(A, len(np.unique(y)), seed))["NMI"] for A, y in zip(graphs, truth)])
    row = {**key, **score, "Recall": np.mean([s["recall"] for s in steps]), "Deg_in": degree[0], "Deg_out": degree[1], "Spectral": spectral}
    return row, [{**key, **s} for s in steps]


def run_seu_grid():
    config = load_config()
    done = parallel(_seu_job, [(*s, seed, config) for s in seu_settings() for seed in CONFIRM_SEEDS])
    grid = pd.DataFrame([row for row, _ in done])
    grid.to_csv(OUT / "seu_grid.csv", index=False)
    pd.DataFrame([s for _, steps in done for s in steps]).to_csv(OUT / "seu_steps.csv", index=False)
    return grid


# ---------------------------------------------------------------- H5-H6

def _hard_job(edges, beta, variant, mu, seed, config):
    graphs, truth = make_data("SYN-FIX", seed, edges, "gen_syn2")
    score, steps = evaluate(graphs, truth, seed, **{**config, "beta": beta}, variant=variant, dynamic_frac=mu)
    return {"Edges": edges, "beta": beta, "Variant": variant, "mu": mu, "Seed": seed, **score, "Recall": np.mean([s["recall"] for s in steps])}


def pick_beta(table):
    """NMI trung binh cao nhat; hoa thi lay beta nho hon."""
    mean = table.groupby("beta")["NMI"].mean().sort_index()
    return float(mean.index[int(np.argmax(mean.to_numpy()))])


def choose_beta():
    config = load_config()
    table = pd.DataFrame(parallel(_hard_job, [("keep", b, "no_seu", 0.16, s, config) for b in BETAS for s in TUNE_SEEDS]))
    table.to_csv(OUT / "beta_tuning.csv", index=False)
    return pick_beta(table)


def run_hard():
    config, chosen = load_config(), choose_beta()
    variants = (("full", 0.20), ("prev_seu", 0.16), ("oracle_seu", 0.16), ("no_seu", 0.16), ("no_br", 0.20))
    jobs = [(e, b, v, mu, s, config) for e in ("keep", "regen") for b in sorted({chosen, 100.0}) for v, mu in variants for s in CONFIRM_SEEDS]
    table = pd.DataFrame(parallel(_hard_job, jobs))
    table.to_csv(OUT / "hard.csv", index=False)
    return table


# ---------------------------------------------------------------- H7

def run_speed(sizes=(512, 1024, 2048, 4096), fractions=(0.05, 0.10, 0.25, 0.50, 1.0), repeats=5):
    """Chi bam gio phan phan ra mot snapshot (PPMI va K-means giong nhau o moi cau hinh). Ty le 1.0 = MF toan ma tran."""
    from threadpoolctl import threadpool_limits
    plain, rows = {**load_config(), "beta": 0.0, "alpha": 0.0}, []

    def factorize(M, truth, frac, n_iter, seed):
        n = len(M)
        marks = select_landmarks(M, None, 4, round(frac * n), seed=0)[0]
        model = DyGMF(seed=seed, n_iter=n_iter, **plain)
        model.rng = np.random.default_rng(seed)
        C, H = model.rng.dirichlet(np.ones(model.r), n), model.rng.random((model.r, n)) * 2.0 * M.mean()
        start = time.perf_counter()
        C, _ = model._factorize(M, C, H, marks, np.arange(n), 4, 0.0, first=True)
        return time.perf_counter() - start, C

    from reproduction.dygmf import read_clusters
    for n in sizes:
        graphs, truth = generate_syn_fix(0, n=n, T=1)
        M = compute_ppmi(graphs[0])
        for frac in fractions:
            nmi = np.nan
            if n == 2048:
                nmi = evaluate_clustering(truth[0], read_clusters(factorize(M, truth, frac, 50, 0)[1], 4))["NMI"]
            with threadpool_limits(1):
                for rep in range(repeats):
                    rows.append({"N": n, "landmark_frac": frac, "rep": rep, "Time_s": factorize(M, truth, frac, 10, rep)[0], "NMI": nmi})
            pd.DataFrame(rows).to_csv(OUT / "speed.csv", index=False)
        print(f"[H7] xong N={n}", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Ket luan

def _budget_rule(steps):
    enough = steps["budget"] >= steps["need"]
    full, short = steps[enough]["recall"], steps[~enough]["recall"]
    ok = len(full) > 0 and len(short) > 0 and bool((full == 1).all()) and short.mean() < 1
    return ok, f"du cho: {int((full == 1).sum())}/{len(full)} buoc dat 100%; thieu cho: recall trung binh {short.mean() * 100:.1f}%"


def verdicts(seu, steps, hard, chosen_beta, speed):
    """Moi gia thuyet mot dong (ID, gia thuyet, so do, ket luan), tinh theo nguong trong plan."""
    rows, both = [], ("SYN-FIX", "SYN-VAR")
    add = lambda i, text, ok, measured: rows.append({"ID": i, "Gia thuyet": text, "So do": measured, "Ket luan": "XAC NHAN" if ok else "BAC BO"})
    base = {"Moves": 1, "Window": SYMMETRIC, "Structure": True}
    sel = lambda df, **c: df[np.logical_and.reduce([df[k] == v for k, v in c.items()])]

    w = {d: wins(seu, {**base, "Dataset": d, "mu": 0.20, "Edges": "keep"}, {**base, "Dataset": d, "mu": 0.20, "Edges": "regen"}) for d in both}
    nmi = {d: sel(seu, **base, Dataset=d, mu=0.20, Edges="keep")["NMI"].mean() * 100 for d in both}
    add("H1", "Sinh lai canh gay lech", min(w.values()) >= MIN_WINS and nmi["SYN-FIX"] >= 99,
        "; ".join(f"{d}: thang {w[d]}/10, NMI {nmi[d]:.1f}" for d in both))

    main = sel(steps, **{**base, "Edges": "keep"})
    add("H2", "mu phai du cho nut doi o t va t+1", *_budget_rule(main))
    add("H2b", "H2 dung khi gap doi so nut chuyen", *_budget_rule(sel(steps, **{**base, "Edges": "keep", "Moves": 2})))

    past = {"Moves": 1, "Window": PAST, "mu": 0.16}
    recall = {d: sel(seu, **past, Structure=True, Edges="keep", Dataset=d)["Recall"].mean() * 100 for d in both}
    add("H3", "Bo t+1 thi mu=16% da du", min(recall.values()) >= 99, "; ".join(f"{d}: recall {recall[d]:.1f}%" for d in both))

    w = {d: wins(seu, {**past, "Dataset": d, "Edges": "regen", "Structure": False}, {**past, "Dataset": d, "Edges": "regen", "Structure": True}) for d in both}
    gap = {d: (sel(seu, **past, Dataset=d, Edges="keep", Structure=False)["NMI"].mean() - sel(seu, **past, Dataset=d, Edges="keep", Structure=True)["NMI"].mean()) * 100 for d in both}
    add("H4", "So hang cau truc chi hai khi sinh lai canh", min(w.values()) >= MIN_WINS and max(map(abs, gap.values())) < 1,
        "; ".join(f"{d}: sinh lai thang {w[d]}/10, giu canh lech {gap[d]:+.1f}" for d in both))

    keep = hard[hard["Edges"] == "keep"]
    first = sel(keep, beta=chosen_beta, Variant="no_seu")["NMI_first"].mean() * 100
    w = 0 if chosen_beta == 100 else wins(keep, {"beta": chosen_beta, "Variant": "oracle_seu"}, {"beta": 100.0, "Variant": "oracle_seu"})
    add("H5", "Du lieu kho: loi do beta=100", first >= 85 and w >= MIN_WINS, f"beta chon lai = {chosen_beta:g}; snapshot 0 NMI {first:.1f}; oracle thang {w}/10")

    w = wins(keep, {"beta": chosen_beta, "Variant": "prev_seu"}, {"beta": chosen_beta, "Variant": "no_seu"})
    m = {v: sel(keep, beta=chosen_beta, Variant=v)["NMI"].mean() * 100 for v in ("prev_seu", "no_seu")}
    add("H6", "SEU tang do chinh xac", w >= MIN_WINS, f"thang {w}/10; SEU so voi t-1 {m['prev_seu']:.1f}, khong SEU {m['no_seu']:.1f}")

    t = speed[speed["N"] == speed["N"].max()].groupby("landmark_frac")["Time_s"].median()
    add("H7", "TSMF cham vi landmark 50%", t[0.05] < t[1.0] < t[0.50], f"N={speed['N'].max()}: landmark 5% {t[0.05]:.2f}s, 50% {t[0.50]:.2f}s, MF toan ma tran {t[1.0]:.2f}s")
    return pd.DataFrame(rows)


def write_hypothesis_report():
    read = lambda name: pd.read_csv(OUT / f"{name}.csv")
    seu, steps, hard, speed, beta = (read(n) for n in ("seu_grid", "seu_steps", "hard", "speed", "beta_tuning"))
    table = lambda df: df.to_markdown(index=False, disable_numparse=True)
    pct = lambda df, keys, cols: df.groupby(keys, sort=False)[cols].agg(lambda x: f"{x.mean() * 100:.1f} +/- {x.std() * 100:.1f}").reset_index()
    result = verdicts(seu, steps, hard, pick_beta(beta), speed)
    result.to_csv(OUT / "verdicts.csv", index=False)
    degree = seu.groupby(["Dataset", "Moves", "Edges"], sort=False)[["Deg_in", "Deg_out", "Spectral"]].mean()
    degree["Spectral"] *= 100
    time_s = speed.groupby(["N", "landmark_frac"])["Time_s"].median().unstack().map("{:.3f}".format)
    time_s.columns = ["MF toan ma tran" if c == 1 else f"landmark {c:.0%}" for c in time_s.columns]
    nmi = (speed.dropna(subset=["NMI"]).groupby("landmark_frac")["NMI"].first() * 100).map("{:.1f}".format).reset_index()
    L = ["# KIEM CHUNG GIA THUYET", "", "Nguong chot truoc khi chay: `docs/superpowers/plans/2026-12-16-hypothesis-validation.md`. "
         "Seed xac nhan 200-209 (H7: mot do thi, 5 lan do).", "", table(result), "",
         "## H1-H4: luoi SEU", "", table(pct(seu, ["Dataset", "Moves", "Edges", "mu", "Window", "Structure"], ["NMI", "Recall"])), "",
         "### Du lieu", "", table(degree.map("{:.1f}".format).reset_index()), "",
         "## H5-H6: du lieu kho (SYN-FIX, gen_syn2)", "", "Chon beta tren seed 100-102:", "", table(pct(beta, ["beta"], ["NMI", "NMI_first"])), "",
         table(pct(hard, ["Edges", "beta", "Variant", "mu"], ["NMI", "NMI_first", "Recall"])), "",
         "## H7: thoi gian phan ra (giay, trung vi)", "", table(time_s.reset_index()), "", "NMI voi N=2048, 50 vong lap:", "", table(nmi), ""]
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(table(result))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("seu", "beta", "speed", "report"))
    only = parser.parse_args().only
    OUT.mkdir(parents=True, exist_ok=True)
    for name, function in (("seu", run_seu_grid), ("beta", run_hard), ("speed", run_speed), ("report", write_hypothesis_report)):
        if only in (None, name):
            function()
            print(f"[XONG] {name}", flush=True)


if __name__ == "__main__":
    main()
